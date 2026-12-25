"""Folders of this machine that go with a job and lie outside its repository, and what the job's command calls them there.

Such a folder keeps its whole path, below one folder of the project there: `/home/me/cache/x` is `PROJECT/.from-here/home/me/cache/x`. So a
parent named in the command finds every one of them below it. Where the project is on a machine, only that machine knows: the command holds
the marks `PROJECT` and `DATA`, and `Work.at` puts the folders in when the work starts.
"""

from __future__ import annotations

import os
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

from access import git
from portability import SYSTEM_ROOTS

from outside.provider import DATA, PROJECT, Refused

FROM_HERE = ".from-here"
#: Every machine has its own; a file named there is looked at (`_missing`), for one of ours does not travel.
SCRATCH = ("/tmp", "/var/tmp", "/dev/shm")
_KERNEL = ("/dev", "/proc", "/sys", "/etc", *SYSTEM_ROOTS)
#: Where a path begins in a word or a shell line: with it, after `=` and its like, after a one-letter option (`-o/x`), or in a URL of a file.
_BEGINS = r"(?:(?<![\w./~$}-])|(?<=^-[A-Za-z])|(?<=\s-[A-Za-z])|(?<=:///)|(?<=:/{2}))"
_ENDS = r"""[^\s'"`,:;=()\[\]{}|&<>]"""
#: The user's home, as a shell or a program that knows `~` reads it.
_HOME = r"(?:~|\$HOME|\$\{HOME\})(?=/)"
_PATH = re.compile(rf"{_BEGINS}(?:{_HOME}/{_ENDS}+|/(?!/){_ENDS}+)")
#: The same from the user's home alone, in a file.
_FROM_HOME = re.compile(rf"""(?<![\w./~@-])~/(?:(?!#){_ENDS})+""")
_IS_HOME = re.compile(_HOME)


def _whole(word: str) -> Path:
    """The path a word names, `~` read as this user's home and links left as they are."""
    return Path(os.path.normpath(_IS_HOME.sub(lambda _: str(Path.home()), word, count=1)))


def _only_here(path: Path) -> bool:
    """The job wrapper's memory guard, which a command may name on its PYTHONPATH (there are several copies of it): it is for this machine only."""
    return (path / "hostguard.py").is_file()


def landing(folder: Path) -> str:
    """Where a folder of this machine is in the project there."""
    return f"{FROM_HERE}{folder}"


def sent_whole(folder: Path) -> tuple[str, str, str]:
    """`Work.carried` for a folder outside the repository."""
    return FROM_HERE, "/", str(folder).lstrip("/")


def sent_through_a_link(repo: Path, inside: str) -> tuple[str, str, str]:
    """`Work.carried` for a folder the repository holds only as a link, or below one: a plain folder of that name there."""
    return ".", str(repo), inside


def _below(path: Path, folders: Iterable[Path]) -> bool:
    return any(path.is_relative_to(folder) for folder in folders)


def refuse_written(folder: Path) -> None:
    """A machine that is not ours writes into this folder here: only one that holds nothing but results."""
    real, home = folder.resolve(), Path.home().resolve()
    where = f"--fetch-back {folder}"
    if real.exists() and not real.is_dir():
        raise Refused(f"{where}: not a folder")
    if home.is_relative_to(real) or (real.is_relative_to(home) and any(part.startswith(".") for part in real.relative_to(home).parts)):
        raise Refused(f"{where}: the results need a folder of their own, not your home folder or a hidden one in it")
    programs = [Path(entry).resolve() for entry in os.environ.get("PATH", "").split(os.pathsep) if entry]
    if _below(real, programs) or any(program.is_relative_to(real) for program in programs):
        raise Refused(f"{where}: programs are started from it; write the results to a folder of their own")
    standing = next(parent for parent in (real, *real.parents) if parent.exists())
    if not os.access(standing, os.W_OK):
        raise Refused(f"{where}: you may not write there")
    if standing == real and (tracked := git(real, "ls-files", "--", ".").splitlines()):
        raise Refused(f"{where}: it holds source files ({tracked[0]}), which that machine could then overwrite here")


@dataclass(frozen=True)
class Places:
    """What of this machine the job finds there."""

    repo: Path
    alias: Path  # the repository as it was named, which may be through a link
    folders: tuple[Path, ...] = ()  # outside the repository, by their whole path
    base: Path | None = None  # --data-base
    based: tuple[str, ...] = ()  # the data folders below it
    sent: tuple[str, ...] = ()  # the files and folders of the repository that go

    def there(self, path: Path) -> str | None:
        """What a path of this machine is called there, with the marks; None when it is not sent."""
        for repo in (self.repo, self.alias):
            if path.is_relative_to(repo):
                return _joined(PROJECT, path.relative_to(repo))
        if self.base and (path == self.base or _below(path, (self.base / name for name in self.based))):
            return _joined(DATA, path.relative_to(self.base))
        if _below(path, self.folders) or (str(path) not in SCRATCH and any(folder.is_relative_to(path) for folder in self.folders)):
            return f"{PROJECT}/{landing(path)}"
        return None

    def translate(self, text: str) -> str:
        """`text` with every path of this machine as it is there; one that is not sent stays as it is (`refuse_left`)."""
        return self._pattern.sub(lambda found: self._one(found[0]), text)

    @cached_property
    def _pattern(self) -> re.Pattern[str]:
        """The folders that go, looked for before any path: their names may hold what ends one elsewhere (`noise=0.1`)."""
        known = sorted({str(path) for path in (self.repo, self.alias, *self.folders, *((self.base / name) for name in self.based if self.base))}, key=len, reverse=True)
        return re.compile(rf"{_BEGINS}(?:{'|'.join(map(re.escape, known))})(?![\w.-])(?:/{_ENDS}*)?|{_PATH.pattern}")

    def _one(self, word: str) -> str:
        there = None if _only_here(path := _whole(word)) else self.there(path)
        return word if there is None else there + ("/" if word.endswith("/") else "")

    def word(self, text: str, workdir: Path) -> str:
        """`translate` for one word of a command, which may also be a path as a whole, or one that leaves the repository (`../far`)."""
        name, equals, value = text.partition("=")
        for before, path in (("", text), (f"{name}=", value) if equals else ("", "")):
            leaves = path.startswith("../") or "/../" in path
            if path.startswith(("/", "~/")) or leaves:
                here = _whole(path) if not leaves else Path(os.path.normpath(workdir / path))
                if not _only_here(here) and (there := self.there(here)) is not None and "\n" not in path and " " not in path:
                    return f"{before}{there}{'/' if path.endswith('/') else ''}"
        return self.translate(text)

    def refuse_left(self, texts: Sequence[str], workdir: Path) -> None:
        """Refuse a command that names paths of this machine which are not sent; all of them at once."""
        left = {path: None for text in texts for path in self._left_outside(text, workdir)}
        if left := [*left, *self._left_in_repo(texts, workdir)]:
            raise Refused(f"the command names {', '.join(left)}, not sent there: name each folder with --fetch-back (the job writes it) or --data (it only reads it), "
                          "a file of the repository with --also")

    def _left_outside(self, text: str, workdir: Path) -> list[str]:
        for value in (text, text.partition("=")[2]):  # a whole word that is a path, whatever its name holds
            if value.startswith(("/", "~/", "../")) and _exists(path := Path(os.path.normpath(workdir / _whole(value) if value[0] != "." else workdir / value))):
                return [] if self.there(path) is not None or path.is_relative_to(self.repo) or _only_here(path) or not _missing(path) else [str(path)]
        rest = self._pattern.sub(lambda found: "" if self.there(_whole(found[0])) is not None else found[0], text)
        return outside_folders([rest], self.repo)

    def _left_in_repo(self, texts: Iterable[str], workdir: Path) -> list[str]:
        """What stands in the repository here and is named, but does not go. A word without a `/` may be no path at all, unless a file is called that."""
        found = {}
        for text in texts:
            for word in (text, text.partition("=")[2], *_PATH.findall(text)):
                path = self._in_repo(workdir, word)
                if path is not None and ("/" in word or path.is_file()) and not any(
                        path.is_relative_to(self.repo / name) or (self.repo / name).is_relative_to(path) for name in self.sent):
                    found[str(path)] = None
        return list(found)

    def _in_repo(self, workdir: Path, word: str) -> Path | None:
        """The file or folder of the repository a word names, None when it names none."""
        try:
            path = Path(os.path.normpath(workdir / word)) if word and "\n" not in word else None
            path = self.repo / path.relative_to(self.alias) if path and path.is_relative_to(self.alias) else path
            return path if path and path.is_relative_to(self.repo) and path.exists() else None
        except OSError:  # a list longer than any file name
            return None


def _exists(path: Path) -> bool:
    try:
        return path.exists()
    except OSError:  # a list longer than any file name
        return False


def _joined(mark: str, rest: Path) -> str:
    return mark if rest == Path() else f"{mark}/{rest}"


def _missing(path: Path) -> bool:
    """Whether the job would miss this path on another machine. `/s0/` in a list of names is no path: nothing here has that name."""
    if _below(path, map(Path, _KERNEL)) and not _below(path, map(Path, SCRATCH)):
        return False
    if _below(path, map(Path, SCRATCH)):
        return path.exists() and str(path) not in SCRATCH
    return len(path.parts) > 1 and Path(*path.parts[:2]).exists()  # `//` is a division


def outside_folders(texts: Iterable[str], repo: Path) -> list[str]:
    """The paths of this machine that a command names outside its repository, for the reader who has to say what they are."""
    found = {}
    for text in texts:
        for word in _PATH.findall(text):
            path = _whole(word)
            if not path.is_relative_to(repo) and not _only_here(path) and _missing(path):
                found[str(path)] = None
    return list(found)


def named_in_files(places: Places, files: Iterable[str], *, same_home: bool) -> dict[str, str]:
    """The paths of this machine that the job's own files name and that will not be found elsewhere, each with a file that names it. Files are
    sent as they are: `~/x` is found there only with `--same-home`, and only when it is sent; a whole path never is."""
    found: dict[str, str] = {}
    for name in files:
        try:
            text = (places.repo / name).read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        for word in _FROM_HOME.findall(text):
            path = _whole(word)
            if path != Path.home() and path.exists() and not (same_home and places.there(path)):
                found.setdefault(word, name)
        if Path(name).suffix != ".py":  # in a program an absolute path is as often an example
            for path in outside_folders([_FROM_HOME.sub("", line.partition("#")[0]) for line in text.splitlines()], places.repo):
                found.setdefault(path, name)
    return found


def also(repo: Path, given: Sequence[str]) -> list[str]:
    """`--also`: files relative to the repository; of a folder, those git tracks."""
    names: dict[str, None] = {}
    for text in given:
        path = (repo / text).resolve()
        if not path.is_relative_to(repo) or not path.exists():
            raise Refused(f"--also {text}: a file or folder inside --repo {repo}")
        inside = str(path.relative_to(repo))
        tracked = git(repo, "ls-files", "--", inside).splitlines() if path.is_dir() else [inside]
        if not tracked:
            raise Refused(f"--also {text}: git tracks no file in it")
        names |= dict.fromkeys(name for name in tracked if (repo / name).is_file())
    return list(names)


def named_files(words: Iterable[str], repo: Path, workdir: Path) -> list[str]:
    """The files git tracks that the command names (`conf/a.yaml`, `--config=conf/a.yaml`): sent without being asked."""
    here = Places(repo, repo)
    named = {str(path.relative_to(repo)): None for word in words for text in (word, word.partition("=")[2]) if (path := here._in_repo(workdir, text)) and path.is_file()}
    return git(repo, "ls-files", "--", *(f":(literal){name}" for name in named)).splitlines() if named else []


def entry_of(command: Sequence[str], at: int, workdir: Path, roots: Iterable[Path]) -> tuple[Path, bool] | None:
    """The file the Python at word `at` runs, and whether as a module (`-m`), whose own folder Python then does not search but the working folder."""
    rest = list(command[at + 1:])
    while rest and rest[0].startswith("-") and rest[0] != "-m":
        if rest[0] in ("-c", "-"):
            return None
        rest = rest[2:] if rest[0] in ("-W", "-X") else rest[1:]
    if rest[:1] != ["-m"]:
        script = workdir / rest[0] if rest else None
        return (script, False) if script and script.is_file() else None
    if len(rest) == 1:
        return None
    parts = rest[1].split(".")
    for root in (workdir, *roots):
        for path in (root.joinpath(*parts).with_suffix(".py"), root.joinpath(*parts, "__main__.py")):
            if path.is_file():
                return path, True
    return None
