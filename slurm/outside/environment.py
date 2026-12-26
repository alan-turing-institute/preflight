"""What a job's environment is on another machine: its project's `uv.lock`, whole (D98). Here is read what of it the job needs, `environment_there.py`
builds it there. The lock file holds for every system and processor (docs.astral.sh/uv, "Universal resolution"), so each machine gets the
versions of this one, and nothing installed on it matters."""

from __future__ import annotations

import ast
import functools
import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import tomllib
from collections.abc import Collection, Iterable, Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path

import command_words
import gpu_jobs
import remote
from site_config import Runs

from outside import environment_there
from outside.provider import Refused

PROJECT_FILE, LOCK = "pyproject.toml", "uv.lock"
#: What uv reads beside `pyproject.toml` (docs.astral.sh/uv, "Python versions" and "Configuration files").
READS = (LOCK, ".python-version", "uv.toml")
#: The environment's folder in the project there; the digest of what it is made of follows, so no job changes another's.
FOLDER, DIGEST = ".gpujobs-env-", 12
THERE = Path(environment_there.__file__).resolve()
#: The longest the build may take there (`environment_timeout_s` of the site here): the machine may cost credit meanwhile.
BUILD_S = round(gpu_jobs.TUNING.environment_timeout_s)
#: Reading what is installed, or asking uv, takes about a second; one that hangs keeps no submission.
ASK_S = 60
#: Run by the job's Python: the packages that bring each of the names its argument lists; none for one found without them, as an editable install.
_ASK = """
import importlib.metadata as m, importlib.util as u, json, sys
sys.path[:] = [path for path in sys.path if path]  # not the folder it stands in, whose folders may have the name of a package
brings = m.packages_distributions()
print(json.dumps({name: sorted(set(brings.get(name, ()))) for name in json.loads(sys.argv[1]) if name in brings or ((at := u.find_spec(name)) and at.origin)}))
"""
#: The index of a PyTorch build: its address ends in what the build is for.
_BUILD = re.compile(r"/whl/(cu\d+|cpu|xpu)/?")
#: Where a lock file's package lies in a folder (docs.astral.sh/uv, "Dependency sources").
_FOLDERS = ("editable", "virtual", "directory", "path")
#: The newest system of each kind, as uv names it: only the processor decides whether a package has a build.
PLATFORMS = {"x86_64-linux": "x86_64-manylinux_2_40", "aarch64-linux": "aarch64-manylinux_2_40", "aarch64-darwin": "aarch64-apple-darwin", "x86_64-darwin": "x86_64-apple-darwin"}
_NEWEST_MAC = {"MACOSX_DEPLOYMENT_TARGET": "99.0"}
_NO_BUILD = re.compile(r"Distribution `([^`@]+?) @[^`]*` can't be installed because it doesn't have a source distribution or wheel")

#: An option of `uv sync` and its value, twice over for one that takes several.
Words = tuple[str, ...]


@dataclass(frozen=True)
class Recipe:
    """The environment of one job, for any machine."""

    folder: str  # in the project there
    files: tuple[str, ...]  # what uv reads of the project
    words: Words  # the extras and groups, as options of `uv sync`
    builds: tuple[tuple[str, ...], ...] = ()  # one for each PyTorch build the project offers: its tag, then the options that choose it
    not_locked: tuple[str, ...] = ()  # packages the code imports that are installed here, and not in the lock file
    uv: str = ""  # the version here, "" without one
    git: bool = False  # whether a package of the lock file comes from a repository
    away: tuple[str, ...] = ()  # packages the lock file takes from a folder outside the repository, which no other machine has: left out there

    def text(self, runs: Runs) -> str:
        """What `environment_there.py` is told, for a machine whose accelerator runs that."""
        return json.dumps({"folder": self.folder_for(runs), "words": self.words, "builds": self.builds, "uv": self.uv, "git": self.git, "away": self.away, "runs": runs, "within_s": BUILD_S, "prefix": FOLDER,
                           "keep_days": gpu_jobs.TUNING.environment_keep_days})

    def folder_for(self, runs: Runs) -> str:
        """Another one for each kind of PyTorch: a job on the cores of a machine must not change that of one on its GPU."""
        return f"{self.folder}-{runs}" if self.builds else self.folder

    def python(self, repo: Path, workdir: Path, runs: Runs) -> str:
        """Its Python, from the job's folder there."""
        return os.path.relpath(repo / self.folder_for(runs) / "bin" / "python", workdir)


def line(python: str, text: str, root: str, *, program: Path | None = None) -> str:
    """The shell line that builds it in the project folder `root` there, by `environment_there.py` from the file `program` or else its standard input."""
    return shlex.join([python, str(program) if program else "-", text, root])


# -- what the job imports ------------------------------------------------------------------------------------------------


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


@functools.lru_cache  # one submission asks for each machine it may go to
def _installed(names: tuple[str, ...], command: tuple[str, ...], workdir: Path) -> dict[str, list[str]]:
    """Those of the names that the job's Python finds here, each with the packages that bring it. Empty when the command starts no Python, or that
    Python cannot say: then the check there tells."""
    try:
        python = command[:command_words.program_index(command) + 1]
        if not names or not Path(python[-1]).name.startswith(remote.INTERPRETER_PREFIX):
            return {}
        done = subprocess.run([*python, "-c", _ASK, json.dumps(names)], cwd=workdir, stdin=subprocess.DEVNULL, capture_output=True, timeout=ASK_S, check=True)
        return json.loads(done.stdout)
    except (OSError, subprocess.SubprocessError, ValueError):
        return {}


def _plain(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


# -- the lock file -------------------------------------------------------------------------------------------------------


class _Lock:
    """The packages of a lock file and what each brings along. Which system a line is for is left out: what holds on one is enough to know here."""

    def __init__(self, text: str) -> None:
        read = tomllib.loads(text)
        self.packages: list[dict] = read.get("package", [])
        #: The extras and groups of which only one can be had at a time: so a project offers the PyTorch of each kind of machine.
        self.apart = {("--extra", one["extra"]) if "extra" in one else ("--group", one.get("group", "")) for some in read.get("conflicts", ()) for one in some}
        self._named: dict[str, list[dict]] = {}
        for package in self.packages:
            self._named.setdefault(package["name"], []).append(package)
        self.project = next((one for one in self.packages if folder_of(one) == "."), {})
        self.names = frozenset(self._named)

    def brings(self, needs: Iterable[Mapping]) -> frozenset[str]:
        """The names of all that these dependencies of a package bring, themselves included."""
        waiting, seen = [(need["name"], extra, need.get("version")) for need in needs for extra in ("", *need.get("extra", ()))], set()
        while waiting:
            if (one := waiting.pop()) in seen:
                continue
            seen.add(one)
            name, extra, version = one
            for package in self._named.get(name, ()):
                if version in (None, package.get("version")):
                    more = package.get("optional-dependencies", {}).get(extra, ()) if extra else package.get("dependencies", ())
                    waiting += [(need["name"], each, need.get("version")) for need in more for each in ("", *need.get("extra", ()))]
        return frozenset(name for name, _, _ in seen)

    def choices(self) -> Iterator[tuple[Words, list[dict]]]:
        """The project's extras and groups, each with the option that adds it and its dependencies."""
        for option, table in (("--extra", "optional-dependencies"), ("--group", "dev-dependencies")):
            for name, needs in self.project.get(table, {}).items():
                yield (option, name), needs


def folder_of(package: Mapping) -> str | None:
    """The folder a package of the lock file lies in, None for one from an index or a repository."""
    source = package.get("source", {})
    return next((source[kind] for kind in _FOLDERS if kind in source), None)


def _tag(needs: Iterable[Mapping]) -> str:
    """What the PyTorch build is for that these dependencies choose, "" when they choose none."""
    found = (_BUILD.search(need.get("source", {}).get("registry", "")) for need in needs)
    return next((one[1] for one in found if one), "")


def _choose(lock: _Lock, wanted: Collection[str]) -> tuple[Words, tuple[tuple[str, ...], ...]]:
    """The options for the extras and groups that bring the packages `wanted`, as few as do; and the PyTorch builds, when the job has PyTorch."""
    choices = list(lock.choices())
    builds = {}
    for option, needs in choices:
        tag = _tag(needs) if option in lock.apart else ""
        if tag and (tag not in builds or len(lock.brings(needs) & set(wanted)) > len(lock.brings(builds[tag][1]) & set(wanted))):
            builds[tag] = (option, needs)
    of_builds = {need["name"] for _, needs in builds.values() for need in needs if _tag([need])}
    from_builds = frozenset().union(*(lock.brings(needs) for _, needs in builds.values()))
    have, words = lock.brings(lock.project.get("dependencies", ())), []
    left = [(option, lock.brings(needs)) for option, needs in choices if not (option in lock.apart and _tag(needs))]
    missing = set(wanted) & lock.names - have - from_builds
    while missing and left:
        option, brings = max(left, key=lambda one: (len(missing & one[1]), -len(one[1])))
        if not missing & brings:
            break
        words += option
        have, missing = have | brings, missing - brings
        left.remove((option, brings))
    has = of_builds & have or set(wanted) & from_builds - have
    return tuple(words), tuple((tag, *option) for tag, (option, _) in builds.items()) if has else ()


def project_files(repo: Path) -> list[str]:
    """What uv reads of the project, and the texts that building it needs; of the other packages the repository holds, too."""
    folders = ["."]
    if (repo / LOCK).is_file():
        for package in _lock(repo).packages:
            if (at := folder_of(package)) is not None and _inside(repo, at) and (repo / at).is_dir():
                folders.append(at)
    found = [name for name in READS if (repo / name).is_file()]
    for folder in dict.fromkeys(folders):
        try:
            project = tomllib.loads((repo / folder / PROJECT_FILE).read_text(encoding="utf-8")).get("project", {})
        except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as error:
            raise Refused(f"uv needs a {PROJECT_FILE} in {repo / folder}: {error}") from None
        texts = [said.get("file") if isinstance(said, dict) else said if key == "readme" else None for key in ("readme", "license") for said in (project.get(key),)]
        found += [os.path.normpath(Path(folder, name)) for name in (PROJECT_FILE, *texts) if isinstance(name, str) and (repo / folder / name).is_file()]
    return list(dict.fromkeys(found))


def _inside(repo: Path, at: str) -> bool:
    return (repo / at).resolve().is_relative_to(repo.resolve())


def _lock(repo: Path) -> _Lock:
    try:
        return _Lock((repo / LOCK).read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError, KeyError) as error:
        raise Refused(f"{repo / LOCK} cannot be read: {error}") from None


def of(repo: Path, files: tuple[str, ...], roots: tuple[str, ...], command: tuple[str, ...], workdir: Path) -> Recipe | None:
    """None for a job whose code imports no package: any Python runs it. Raises `Refused` when only what is installed here would run it."""
    names = tuple(imported(repo, files, roots))
    brings = _installed(names, command, workdir)
    if not (repo / LOCK).is_file():
        if brings:
            raise Refused(f"{repo} has no {LOCK}, so another machine cannot be given the packages the code imports ({', '.join(brings)}). List them in {PROJECT_FILE} and run "
                          "`uv lock`; or name a Python that has them there with --remote-python, or bring them with --setup")
        return None
    lock = _lock(repo)
    wanted = {_plain(one) for name in names for one in brings.get(name) or [name]}
    if not brings and not wanted & lock.names:
        return None
    away = tuple(one["name"] for one in lock.packages if (at := folder_of(one)) is not None and not _inside(repo, at))
    words, builds = _choose(lock, wanted)
    not_locked = tuple(sorted({one for some in brings.values() for one in some if _plain(one) not in lock.names}))
    read = tuple(project_files(repo))
    digest = hashlib.sha256(json.dumps([words, builds]).encode())
    for name in read:
        digest.update((repo / name).read_bytes())
    return Recipe(FOLDER + digest.hexdigest()[:DIGEST], read, words, builds, not_locked, _uv_here(), any("git" in one.get("source", {}) for one in lock.packages), away)


def _uv_here() -> str:
    return ".".join(map(str, environment_there.numbers(environment_there.said(["uv", "--version"]))))


@functools.lru_cache
def without_build(recipe: Recipe, repo: Path, system: str, runs: Runs) -> str:
    """The package that has no build for a machine of that system and processor (`specs.Facts.system`), "" when all have, or it cannot be told here."""
    if system not in PLATFORMS or not recipe.uv:
        return ""
    fit = environment_there.fitting([tag for tag, *_ in recipe.builds], runs, None)
    options, missing = {tag: tuple(option) for tag, *option in recipe.builds}, ""
    with tempfile.TemporaryDirectory() as folder:
        for name in recipe.files:
            Path(folder, name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(repo / name, Path(folder, name))
        for tag in fit or [""]:
            argv = ["uv", "sync", "--dry-run", "--quiet", "--frozen", "--offline", "--no-default-groups", "--no-install-local", "--python-platform", PLATFORMS[system],
                    "--project", folder, *options.get(tag, ()), *recipe.words, *environment_there.without(recipe.away)]
            try:
                done = subprocess.run(argv, env={**environment_there.plain_env(), **_NEWEST_MAC}, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=ASK_S, check=False)
            except (OSError, subprocess.SubprocessError):
                return ""
            if not (found := _NO_BUILD.search(done.stderr)):
                return ""
            missing = missing or found[1]
    return missing
