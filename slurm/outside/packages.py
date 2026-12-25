"""Which packages the sent code imports, at the versions the job's Python has here, for a machine that is new each time (`packages_there.py` adds
what it lacks). Asked of that Python itself, so what is named is what the job was tried with."""

from __future__ import annotations

import ast
import configparser
import contextlib
import functools
import json
import os
import re
import shlex
import subprocess
import sys
import tomllib
from collections.abc import Callable, Collection, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

import command_words
import gpu_jobs
import remote

#: The indexes whose packages pip there gets from PyPI under the same name: PyPI, and PyTorch's own builds.
PUBLIC = frozenset({"pypi.org", "files.pythonhosted.org", "download.pytorch.org"})
#: Where pip and uv read their indexes from (pip.pypa.io, "Configuration"; docs.astral.sh/uv, "Configuration files" and "Environment variables").
INDEX_VARIABLES = ("PIP_INDEX_URL", "PIP_EXTRA_INDEX_URL", "UV_INDEX", "UV_DEFAULT_INDEX", "UV_INDEX_URL", "UV_EXTRA_INDEX_URL")
PIP_FILES, UV_FILE = (Path("/etc/pip.conf"), Path("~/.pip/pip.conf"), Path("~/.config/pip/pip.conf")), Path("~/.config/uv/uv.toml")
THERE = Path(__file__).resolve().parent / "packages_there.py"
#: The longest the step may take there (`packages_timeout_s` of the site here): the machine may cost credit meanwhile.
ADD_S = round(gpu_jobs.TUNING.packages_timeout_s)
#: Reading what is installed takes under a second; a Python that hangs keeps no submission.
ASK_S = 60
#: Run by the job's Python: each name with the packages that bring it, their versions, and where they came from when that was not an index (PEP 610).
_ASK = """
import importlib.metadata as m, importlib.util as u, json, sys
sys.path[:] = [path for path in sys.path if path]  # not the folder it stands in, whose folders may have the name of a package
brings, found = m.packages_distributions(), {}
for name in json.loads(sys.argv[1]):
    for one in dict.fromkeys(brings.get(name, ())):
        try:
            bring = (one, m.version(one), json.loads(m.distribution(one).read_text("direct_url.json") or "null"))
            if bring[1]:
                found.setdefault(name, []).append(bring)
        except (m.PackageNotFoundError, ValueError):  # half removed, say: it keeps none of the others away
            pass
    if name not in brings and (at := u.find_spec(name)) and at.origin:  # an editable install names no module: only the import finds it
        found[name] = []
print(json.dumps(found))
"""


@dataclass(frozen=True)
class Packages:
    needs: tuple[tuple[str, str], ...] = ()  # `Work.packages`
    only_here: tuple[str, ...] = ()  # names whose package was installed here from a place no other machine can read


def imported(repo: Path, files: Collection[str], roots: Iterable[str]) -> list[str]:
    """The top-level names these files import, anywhere in them, less Python's own and those the project itself holds."""
    names: set[str] = set()
    for file in files:
        if not file.endswith(".py"):
            continue
        try:
            tree = ast.parse((repo / file).read_bytes())
        except (OSError, SyntaxError, ValueError):  # a template, say: it is sent all the same
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names |= {alias.name.partition(".")[0] for alias in node.names}
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                names.add(node.module.partition(".")[0])
    return sorted(names - sys.stdlib_module_names - _own(files, roots))


def _own(files: Iterable[str], roots: Iterable[str]) -> set[str]:
    """The top-level names the sent code has under any root. By its files and not the folders: a package may write its logs to a folder of its name."""
    below = [Path(root) for root in roots]
    return {Path(file).relative_to(root).parts[0].removesuffix(".py") for file in files if file.endswith(".py") for root in below if Path(file).is_relative_to(root)}


def _public(address: str) -> bool:
    return urlsplit(address).hostname in PUBLIC


def _set_indexes(repo: Path) -> list[str]:
    """The package indexes this user has set for pip or uv, by variable, by file, or in the project."""
    found = [word for name in INDEX_VARIABLES for word in os.environ.get(name, "").split()]
    for file in PIP_FILES:
        settings = configparser.RawConfigParser(strict=False)
        with contextlib.suppress(configparser.Error, UnicodeDecodeError):
            settings.read(file.expanduser(), encoding="utf-8")
            found += [word for part in settings.sections() for key in ("index-url", "extra-index-url") for word in settings.get(part, key, fallback="").split()]
    for file, keys in ((repo / "pyproject.toml", ("tool", "uv")), (repo / "uv.toml", ()), (UV_FILE.expanduser(), ())):
        for key, value in functools.reduce(lambda table, key: table.get(key, {}), keys, _toml(file)).items():
            if key == "index":
                found += [str(one.get("url", "")) for one in value]
            elif key in ("index-url", "extra-index-url"):
                found += [value] if isinstance(value, str) else value
    return [word.rpartition("=")[2] if "=" in word.partition("://")[0] else word for word in found]  # uv: `name=https://...`


def _toml(file: Path) -> dict:
    try:
        return tomllib.loads(file.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError):
        return {}


def private(repo: Path) -> Callable[[str], bool]:
    """Whether a package that came from an index may be one PyPI does not have: whoever took its name there would run code beside the job's.
    What is installed does not say from which index it came; the project's `uv.lock` does, and for others the indexes that are set."""
    locked = {_plain(one["name"]): str(one.get("source", {}).get("registry", "")) for one in _toml(repo / "uv.lock").get("package", ()) if "name" in one}
    doubtful = not all(map(_public, _set_indexes(repo)))
    return lambda name: not _public(at) if (at := locked.get(_plain(name))) else doubtful


def _plain(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def requirement(name: str, version: str, source: Mapping[str, object] | None) -> str:
    """What pip is asked for to get the same package elsewhere; "" when it came from a place only this machine or this user can read."""
    if source is None:  # from an index; a build for one machine (`2.9.0+cu128`) is known there by its plain version
        return f"{name}=={version.partition('+')[0]}"
    at = urlsplit(str(source.get("url", "")))
    if at.scheme != "https" or "@" in at.netloc or at.query:  # a folder here, or an address with somebody's sign-in in it, which goes nowhere
        return ""
    below = f"#subdirectory={source['subdirectory']}" if source.get("subdirectory") else ""
    git = source.get("vcs_info")
    if isinstance(git, dict):
        return f"{name} @ git+{at.geturl()}@{git['commit_id']}{below}" if git.get("vcs") == "git" else ""
    return f"{name} @ {at.geturl()}{below}"


@functools.lru_cache  # one submission asks for each machine it may go to
def of(repo: Path, files: tuple[str, ...], roots: tuple[str, ...], command: tuple[str, ...], workdir: Path) -> Packages:
    """Empty when the command starts no Python, or that Python cannot say: then the job's own check tells, as for a package that is not installed here."""
    try:
        python = command[:command_words.program_index(command) + 1]
    except ValueError:
        return Packages()
    names = imported(repo, files, roots) if Path(python[-1]).name.startswith(remote.INTERPRETER_PREFIX) else []
    if not names:
        return Packages()
    try:
        said = subprocess.run([*python, "-c", _ASK, json.dumps(names)], cwd=workdir, stdin=subprocess.DEVNULL, capture_output=True, timeout=ASK_S, check=True).stdout
        own_index = private(repo)
        found = {name: ["" if source is None and own_index(one) else requirement(one, version, source) for one, version, source in brings] for name, brings in json.loads(said).items()}
    except (OSError, subprocess.SubprocessError, ValueError, KeyError, TypeError):
        return Packages()
    return Packages(tuple((name, each) for name, brings in found.items() for each in brings if each), tuple(name for name, brings in found.items() if not any(brings)))


def line(python: Iterable[str], needs: Iterable[tuple[str, str]], *, program: Path | None = None) -> str:
    """The shell line that runs `packages_there.py`, from the file `program` there or else from its standard input. It never fails: the checks
    after it decide whether the job can run."""
    source = f" < {shlex.quote(str(program))}" if program else ""
    return f"{shlex.join(['timeout', str(ADD_S), *python, '-', json.dumps(list(needs))])}{source} || echo \"packages: not all could be added there (exit $?)\""
