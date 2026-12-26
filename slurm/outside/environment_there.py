"""Runs ON another machine, by any Python there: builds the environment of the job's project from its `uv.lock`, in a folder of the project, so
that nothing installed on that machine is used (`environment.py` says what to build, D98).

Arguments: `Recipe.text()`, and the project's folder. It ends well only when the environment stands. Standard library only, Python 3.8.
"""

from __future__ import annotations

import fcntl
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import time
from collections.abc import Callable, Collection, Mapping
from pathlib import Path

#: uv's own installer, of one version or of the newest (docs.astral.sh/uv, "Installing uv").
INSTALLER = "https://astral.sh/uv/{}install.sh"
#: Conda's small installer brings a program the machine lacks, with no rights there (mamba.readthedocs.io, "Micromamba installation").
MICROMAMBA = "https://github.com/mamba-org/micromamba-releases/releases/latest/download/micromamba-{}"
CONDA_SYSTEMS = {("Linux", "x86_64"): "linux-64", ("Linux", "aarch64"): "linux-aarch64", ("Darwin", "arm64"): "osx-arm64", ("Darwin", "x86_64"): "osx-64"}
#: The variable that names a compiler, and the programs looked for without it (triton/runtime/build.py; PyTorch's _inductor/cpp_builder.py reads CXX).
COMPILERS = {"CC": ("gcc", "clang"), "CXX": ("g++", "clang++")}
#: Python runs a line that begins with `import` in such a file at every start (docs.python.org, "site").
COMPILERS_FILE = "gpujobs-compilers.pth"
#: Where uv is when the PATH of a login without a shell does not name it.
PLACES = ("~/.local/bin", "~/.cargo/bin", "/opt/homebrew/bin", "/usr/local/bin")
#: Of the machine's own settings of uv only these count: where it keeps its files, and the sign-in to an index.
KEPT = ("UV_CACHE_DIR", "UV_PYTHON_INSTALL_DIR", "UV_INDEX_")
#: What else would bring packages of the machine into the environment.
LEAKS = ("VIRTUAL_ENV", "PYTHONPATH", "PYTHONHOME", "CONDA_PREFIX")
#: A folder that no machine has.
NOWHERE = "/nonexistent"
#: The end of what a failed step said, and how long a program may take to name its version.
TAIL, ASK_S = 700, 60
DAY_S = 86400
#: The last word of a PyTorch index's address, for CUDA: `cu132` is 13.2.
CUDA_TAG = re.compile(r"cu(\d+)(\d)")
#: As `nvidia-smi` prints it at the top of its table; newer ones say "CUDA UMD Version".
DRIVER = re.compile(r"CUDA (?:UMD )?Version\s*:\s*(\d+)")


class CannotBuild(Exception):
    pass


def plain_env() -> dict[str, str]:
    """This process's variables without what would let the machine, or its user's settings of uv, change what is installed: one may have a package
    compiled there. uv looks for those settings in the folders these two name (docs.astral.sh/uv, "Configuration files")."""
    env = {name: value for name, value in os.environ.items() if name not in LEAKS and (not name.startswith("UV_") or name.startswith(KEPT))}
    return {**env, "XDG_CONFIG_HOME": NOWHERE, "XDG_CONFIG_DIRS": NOWHERE}


def fitting(tags: Collection[str], runs: str, driver: int | None) -> list[str]:
    """Those of the project's PyTorch builds, by tag, that run on this kind of machine (`site_config.Runs`), the best first. A CUDA build needs a
    driver of its major version or a newer one (docs.nvidia.com, "CUDA Compatibility"); `driver` None: not known."""
    cuda = sorted(((*map(int, found.groups()), found[0]) for found in map(CUDA_TAG.fullmatch, tags) if found), reverse=True)
    if runs == "cuda":
        return [tag for major, _, tag in cuda if driver is None or major <= driver]
    return [*(tag for tag in ("xpu", "cpu") if tag in tags and tag in ("cpu", runs)), *(tag for *_, tag in cuda)]


def said(argv: list[str]) -> str:
    """What a short command prints, "" when it cannot."""
    try:
        return subprocess.run(argv, stdin=subprocess.DEVNULL, capture_output=True, text=True, errors="replace", timeout=ASK_S, check=True).stdout
    except (OSError, subprocess.SubprocessError):
        return ""


def driver_there() -> int | None:
    found = DRIVER.search(said(["nvidia-smi"]))
    return int(found[1]) if found else None


def numbers(text: str) -> tuple[int, ...]:
    """The version in `uv 0.14.0 (...)` or `0.14.0`, () when there is none."""
    found = re.search(r"\d+(?:\.\d+)+", text)
    return tuple(map(int, found[0].split("."))) if found else ()


def run(argv: list[str], env: Mapping[str, str], left: Callable[[], float]) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(argv, env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True, errors="replace", timeout=max(left(), 1), check=False)
    except subprocess.TimeoutExpired:
        raise CannotBuild("it took longer than environment_timeout_s allows") from None


def tail(done: subprocess.CompletedProcess[str]) -> str:
    return (done.stderr or done.stdout).strip()[-TAIL:]


def without(packages: Collection[str]) -> list[str]:
    """The options that leave these packages out."""
    return [word for package in packages for word in ("--no-install-package", package)]


def ours() -> Path:
    """Where this script keeps its own programs."""
    return Path(os.environ.get("XDG_CACHE_HOME") or "~/.cache").expanduser()


def download(address: str) -> str:
    """The shell line that prints what is at an address."""
    return f"{{ if command -v curl >/dev/null; then curl -LsSf --connect-timeout {ASK_S} {address}; else wget -T {ASK_S} -qO- {address}; fi; }}"


def bring(package: str, program: str, left: Callable[[], float]) -> str:
    """The folder of a program of ours, fetched once with conda's small installer, which needs no rights on the machine."""
    own = ours() / f"gpujobs-{package}"
    folder = own / package / "bin"
    own.mkdir(parents=True, exist_ok=True)
    with open(own / ".lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)  # several jobs may begin at once
        if not said([str(folder / program), "--version"]):
            system = CONDA_SYSTEMS.get((platform.system(), platform.machine()))
            if system is None:
                raise CannotBuild(f"there is no {program} there, and none is known for its system")
            done = run(["sh", "-c", (f'cd "$1" && rm -rf "$2" && {download(MICROMAMBA.format(system))} > micromamba && chmod +x micromamba && '
                        './micromamba create -y -q --no-rc -r "$1/root" -p "$1/$2" --override-channels -c conda-forge "$2" && rm -rf root micromamba'), "sh", str(own), package], os.environ, left)
            if done.returncode:
                raise CannotBuild(f"there is no {program} there, and it could not be fetched: {tail(done)}")
    return str(folder)


def find_git(left: Callable[[], float]) -> str:
    """The folder of a git of ours, "" when the machine has one."""
    return "" if shutil.which("git") else bring("git", "git", left)


def find_compilers(environ: Mapping[str, str], left: Callable[[], float]) -> dict[str, str]:
    """The variables that name a compiler of ours, for each kind the machine lacks; empty when it lacks none."""
    lacks = {name: programs[0] for name, programs in COMPILERS.items()
             if not environ.get(name) and not any(shutil.which(program, path=environ.get("PATH")) for program in programs)}
    folder = bring("gxx", "g++", left) if lacks else ""
    return {name: os.path.join(folder, program) for name, program in lacks.items()}


def give_compilers(packages: Path, left: Callable[[], float]) -> str:
    """Where PyTorch is among these installed packages and the machine lacks a compiler, any Python of that environment names ours from its start; what to
    say of it. PyTorch needs one while it runs, compiled or not: 2.14 gives ordinary operations to Triton, which builds a C file."""
    note = packages / COMPILERS_FILE
    if not (packages / "torch").is_dir():
        return ""
    try:
        ours = find_compilers(os.environ, left)
    except (CannotBuild, OSError) as error:
        return f"; PyTorch may ask for a C compiler: {error}"
    if not ours:
        note.unlink(missing_ok=True)
        return ""
    note.write_text(f"import os; [os.environ.setdefault(*one) for one in {list(ours.items())!r}]\n", encoding="utf-8")
    return "; the C compiler is ours, the machine has none"


def find_uv(wanted: str, left: Callable[[], float]) -> str:
    """A uv at least as new as the one the job was handed in with, which reads the lock file; else a copy of that one, in a folder of ours."""
    own = ours() / "gpujobs-uv" / (wanted or "newest") / "uv"
    for one in (shutil.which("uv"), *(str(Path(place, "uv").expanduser()) for place in PLACES), str(own)):
        if one and (found := numbers(said([one, "--version"]))) and found >= numbers(wanted):
            return one
    # plain_env: a machine's own UV_INSTALL_DIR, as Kaggle's, would go before our folder
    done = run(["sh", "-c", f"{download(INSTALLER.format(f'{wanted}/' if wanted else ''))} | sh"],
               {**plain_env(), "UV_UNMANAGED_INSTALL": str(own.parent)}, left)
    if not numbers(said([str(own), "--version"])):
        raise CannotBuild(f"uv could not be installed: {tail(done)}")
    return str(own)


def clear(root: Path, recipe: Mapping) -> None:
    """Delete the environments of other lock files that no job has asked for in a long time."""
    (root / recipe["folder"]).touch()
    for old in root.glob(f"{recipe['prefix']}*"):
        if time.time() - old.stat().st_mtime > recipe["keep_days"] * DAY_S:
            shutil.rmtree(old, ignore_errors=True)


def build(recipe: Mapping, root: Path) -> str:
    """What to say of the environment made in `root`, the project's folder there."""
    began = time.monotonic()

    def left() -> float:
        return recipe["within_s"] - (time.monotonic() - began)

    chosen, builds = [], {tag: words for tag, *words in recipe["builds"]}
    if builds:
        driver = driver_there()
        if fit := fitting(builds, recipe["runs"], driver):
            chosen = builds[fit[0]]
        elif any(map(CUDA_TAG.fullmatch, builds)):
            raise CannotBuild(f"the driver is for CUDA {driver}, and the project has PyTorch only as {', '.join(builds)}")
    none = f"; none of the project's PyTorch builds ({', '.join(builds)}) is for this machine" if builds and not chosen else ""
    words, uv = [*chosen, *recipe["words"]], find_uv(recipe["uv"], left)
    env = {**plain_env(), "UV_PROJECT_ENVIRONMENT": str(root / recipe["folder"]), "GIT_TERMINAL_PROMPT": "0"}  # no question is ever asked there
    if recipe["git"] and (folder := find_git(left)):
        env["PATH"] = f"{env.get('PATH', os.defpath)}{os.pathsep}{folder}"
    sync = [uv, "sync", "--quiet", "--frozen", "--no-default-groups", "--project", str(root), *words, *without(recipe["away"])]
    done = run([*sync, "--no-install-local", "--inexact"], env, left)  # inexact: else it takes the project out from under a job that uses this environment
    if done.returncode:
        raise CannotBuild(tail(done))
    # the project itself last: its build may ask for a file that no program imports, which was not sent. The import check tells whether its code is found
    done = run(sync, env, left)
    clear(root, recipe)
    note = "".join(give_compilers(packages, left) for packages in (root / recipe["folder"]).glob("lib/python*/site-packages"))
    names = ", ".join(word for word in words if not word.startswith("--"))
    line = f"environment built there from uv.lock in {time.monotonic() - began:.0f} s{f' ({names})' if names else ''}{none}{note}"
    return f"{line}; the project itself could not be installed in it: {tail(done)}" if done.returncode else line


if __name__ == "__main__":
    try:
        print(build(json.loads(sys.argv[1]), Path(sys.argv[2]).resolve()), flush=True)
    except (CannotBuild, OSError) as error:
        sys.exit(f"the environment could not be built there from uv.lock: {error}")
