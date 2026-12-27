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

from access import tracked
from portability import SYSTEM_ROOTS

from outside.arrivals import refuse_programs
from outside.provider import DATA, PROJECT, Refused

FROM_HERE = ".from-here"
#: Every machine has its own; a file named there is looked at (`_missing`), for one of ours does not travel.
SCRATCH = ("/tmp", "/var/tmp", "/dev/shm")
#: A larger file is data, and is not searched for paths.
READ_MAX = 10**6
_KERNEL = ("/dev", "/proc", "/sys", "/etc", *SYSTEM_ROOTS)
#: Where a path begins in a word or a shell line: with it, after `=` and its like, after a one-letter option (`-o/x`), or in a URL of a file.
_BEGINS = r"(?:(?<![\w./~$}-])|(?<=^-[A-Za-z])|(?<=\s-[A-Za-z])|(?<=:///)|(?<=:/{2}))"
_ENDS = r"""[^\s'"`,:;=()\[\]{}|&<>]"""
#: The user's home, as a shell or a program that knows `~` reads it.
_HOME = r"(?:~|\$HOME|\$\{HOME\})(?=/)"
#: A path as a whole, from the user's home, or out of the working folder.
_PATH = re.compile(rf"{_BEGINS}(?:(?:{_HOME}|\.\.)/{_ENDS}+|/(?!/){_ENDS}+)")
#: The same from the user's home alone, in a file.
_FROM_HOME = re.compile(rf"""(?<![\w./~@-])~/(?:(?!#){_ENDS})+""")
_IS_HOME = re.compile(_HOME)
#: What a word that is one path would hardly hold: it may be a list of paths, or a shell line.
_SEVERAL = re.compile(r"[\s:,;]")
#: What stands between the words of a shell line or a list.
_BETWEEN = re.compile(r"""[\s:,;'"()|&<>]+""")


def _whole(word: str, workdir: Path = Path("/")) -> Path:
    """The path a word names from the working folder, `~` read as this user's home and links left as they are."""
    return Path(os.path.normpath(workdir / _IS_HOME.sub(lambda _: str(Path.home()), word, count=1)))


def _only_here(path: Path) -> bool:
    """The job wrapper's memory guard, which a command may name on its PYTHONPATH (there are several copies of it): it is for this machine only."""
    return _exists(path / "hostguard.py")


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
    refuse_programs(folder)
    standing = next(parent for parent in (real, *real.parents) if parent.exists())
    if not os.access(standing, os.W_OK):
        raise Refused(f"{where}: you may not write there")
    if standing == real and (code := tracked(real, ".")):
        raise Refused(f"{where}: it holds source files ({code[0]}), which that machine could then overwrite here")


@dataclass(frozen=True)
class Places:
    """What of this machine the job finds there."""

    repo: Path
    alias: Path  # the repository as it was named, which may be through a link
    folders: tuple[Path, ...] = ()  # that go and are outside the repository, by their whole path
    base: Path | None = None  # --data-base
    based: tuple[str, ...] = ()  # the data folders below it
    sent: tuple[str, ...] = ()  # the files and folders of the repository that go
    workdir: Path = Path("/")
    real: tuple[tuple[Path, str], ...] = ()  # each folder that goes by its real path, and what it is called there

    def there(self, path: Path) -> str | None:
        """What a path of this machine is called there, with the marks; None when it is not sent."""
        for repo in (self.repo, self.alias):
            if path.is_relative_to(repo) and (self._goes(inside := self._in_place(path.relative_to(repo))) or not self._led_out(self.repo / inside)):
                return _joined(PROJECT, inside)
        if self.base and (path == self.base or _below(path, (self.base / name for name in self.based))):
            return _joined(DATA, path.relative_to(self.base))
        if _below(path, self.folders) or (str(path) not in ("/", *SCRATCH) and any(folder.is_relative_to(path) for folder in self.folders)):
            return f"{PROJECT}/{landing(path)}"
        real = path.resolve()  # the same folder under another name
        if found := next((_joined(name, real.relative_to(folder)) for folder, name in self.real if real.is_relative_to(folder)), None):
            return found
        if real.is_relative_to(top := self.repo.resolve()) and not path.is_relative_to(self.repo):  # by a link to the checkout
            return self.there(self.repo / real.relative_to(top))
        return None

    def found_from_home(self, word: str) -> bool:
        """Whether `~/x` in a file of the job is found there once `~` means this home (`--same-home`): only what lies there by its whole path."""
        return word.startswith("~/") and self.there(path := _whole(word)) == f"{PROJECT}/{landing(path)}"

    def _goes(self, inside: Path) -> bool:
        """Whether a place of the repository goes, or something below it."""
        return any(inside.is_relative_to(name) or Path(name).is_relative_to(inside) for name in self.sent)

    def _in_place(self, inside: Path) -> Path:
        """A place of the repository by the name under which it goes: of `latest/x`, with `latest` a link to `runs/7` that does not go itself, `runs/7/x`."""
        real, top = (self.repo / inside).resolve(), self.repo.resolve()
        return found if not self._goes(inside) and real.is_relative_to(top) and self._goes(found := real.relative_to(top)) else inside

    def _led_out(self, path: Path) -> bool:
        """Whether a path of the repository leads out of it, through a link."""
        return not path.resolve().is_relative_to(self.repo.resolve())

    def translate(self, text: str) -> str:
        """`text` with every path of this machine as it is there; one that is not sent stays as it is (`refuse_left`)."""
        return self._pattern.sub(lambda found: self._one(found[0]), text)

    @cached_property
    def _pattern(self) -> re.Pattern[str]:
        """The folders that go, looked for before any path: their names may hold what ends one elsewhere (`noise=0.1`)."""
        named = (self.repo / there.removeprefix(f"{PROJECT}/") for _, there in self.real)
        known = sorted({str(path) for path in (self.repo, self.alias, *self.folders, *named, *(folder for folder, _ in self.real), *((self.base / name) for name in self.based if self.base))}, key=len, reverse=True)
        return re.compile(rf"{_BEGINS}(?:{'|'.join(map(re.escape, known))})(?![\w.-])(?:/{_ENDS}*)?|{_PATH.pattern}")

    def _one(self, word: str) -> str:
        path = _whole(word, self.workdir)
        if word.startswith("../") and path.is_relative_to(self.repo) and not self._by_link(path):
            return word  # the same there, from whatever folder the shell line has gone to
        there = None if _only_here(path) else self.there(path)
        return word if there is None else there + ("/" if word.endswith("/") else "")

    def word(self, text: str) -> str:
        """`translate` for one word of a command, which may also be a path as a whole, whatever its name holds."""
        before, path = _path_in(text, self.workdir)
        if not self._told_anew(path):
            return self.translate(text)
        here = _whole(path, self.workdir)
        # with a space it may be a shell line that begins with a path: that has no folder
        if not _only_here(here) and (there := self.there(here)) is not None and (not re.search(r"\s", path) or _exists(here.parent)):
            return f"{before}{there}{'/' if path.endswith('/') else ''}"
        return self.translate(text)

    def _told_anew(self, path: str) -> bool:
        """Whether the word is one path that is another one there. One that stays below the working folder is the same there, but for a link."""
        if (len(_PATH.findall(path)) > 1 or (".." in path.split("/") and _SEVERAL.search(path))) and not _exists(_whole(path, self.workdir)):  # `/a:/b`, `cd x/../y; python z`
            return False
        if path.startswith(("/", "~/")) or ".." in path.split("/"):
            return True
        here = _whole(path, self.workdir)
        if not here.is_relative_to(self.repo) or self._goes(inside := here.relative_to(self.repo)):
            return False
        return self._by_link(here)

    def _by_link(self, path: Path) -> bool:
        """Whether a path of the repository is another one there, for a link on its way."""
        return self._led_out(path) or self._in_place(inside := path.relative_to(self.repo)) != inside

    def refuse_left(self, texts: Sequence[str]) -> None:
        """Refuse a command that names paths of this machine which are not sent; all of them at once."""
        left = {path: None for text in texts for path in self._left_outside(text)}
        if left := [*left, *self._left_in_repo(texts)]:
            raise Refused(f"the command names {', '.join(left)}, not sent there: name each folder with --fetch-back (the job writes it) or --data (it only reads it), "
                          "a file of the repository with --also")
        if odd := next((path for text in texts if not _exists(_whole(path_in(text, self.workdir), self.workdir)) for word in words_within(text)
                         if not (path := path_in(word, self.workdir)).startswith(("/", "~/")) and (here := _whole(path, self.workdir)).is_relative_to(self.repo)
                         and not self._goes(here.relative_to(self.repo)) and self._by_link(here)), None):
            raise Refused(f"{odd}: in a shell line or a list, this leads through a link that is not there: give its whole path")

    def _left_outside(self, text: str) -> list[str]:
        _, named = _path_in(text, self.workdir)
        whole = named.startswith(("/", "~/"))
        if self._told_anew(named) and (_exists(path := _whole(named, self.workdir)) or not whole):  # a word that is one path, whatever its name holds
            # `../x` that does not stand here yet would be written beside the project's folder there, and stay there
            return [] if self.there(path) is not None or _only_here(path) or (whole and not _missing(path)) else [str(path)]
        rest = self._pattern.sub(lambda found: "" if self.there(_whole(found[0], self.workdir)) is not None else found[0], text)
        return outside_folders([rest], self.repo, self.workdir)

    def _left_in_repo(self, texts: Iterable[str]) -> list[str]:
        """What stands in the repository here and is named, but does not go. A word without a `/` may be no path at all (`folders_named`), unless a file is called that."""
        found = {}
        for text in texts:
            for word in (_path_in(text, self.workdir)[1], *_PATH.findall(text)):
                path = self._in_repo(word)
                if path is not None and ("/" in word or path.is_file()) and not self._goes(self._in_place(path.relative_to(self.repo))) and not (self._led_out(path) and self.there(path)):
                    found[str(path)] = None
        return list(found)

    def folders_named(self, texts: Iterable[str]) -> list[str]:
        """The folders of the repository that do not go and whose name stands in the command as a word: it may mean one, or something else (`train`)."""
        paths = {word: self._in_repo(word) for text in texts if "/" not in (word := _path_in(text, self.workdir)[1])}
        return [word for word, path in paths.items() if path is not None and path.is_dir() and path != self.repo and not self._goes(self._in_place(path.relative_to(self.repo)))]

    def folders_in_part(self, texts: Iterable[str]) -> dict[str, str]:
        """The folders of the repository named in the command of which only some files go (what git tracks), each with a file that does not."""
        found = {}
        for word in dict.fromkeys(_path_in(text, self.workdir)[1] for text in texts):
            path = self._in_repo(word)
            if path is None or path == self.repo or not path.is_dir() or any(path.is_relative_to(self.repo / name) for name in self.sent) or not self._goes(path.relative_to(self.repo)):
                continue
            files = (Path(at, name) for at, folders, names in os.walk(path) if not _skip(folders) for name in names)
            if left := next((file for file in files if not self._goes(file.relative_to(self.repo))), None):
                found[word] = str(left.relative_to(path))
        return found

    def _in_repo(self, word: str) -> Path | None:
        """The file or folder of the repository a word names, None when it names none."""
        try:
            path = _whole(word, self.workdir) if word and "\n" not in word else None
            path = self.repo / path.relative_to(self.alias) if path and path.is_relative_to(self.alias) else path
            return path if path and path.is_relative_to(self.repo) and path.exists() else None
        except OSError:  # a list longer than any file name
            return None


def _skip(folders: list[str]) -> bool:
    """Take what Python writes by itself out of a walk."""
    folders[:] = [name for name in folders if name != "__pycache__"]
    return False


def words_within(text: str) -> list[str]:
    """The words of a shell line or a list that is one word of a command (`sh -c "..."`, `A=x:y`); [] for any other word."""
    words = [word for word in _BETWEEN.split(text) if word]
    return words if len(words) > 1 else []


def path_in(word: str, workdir: Path) -> str:
    """The path a word of a command may be, without what stands before it."""
    return _path_in(word, workdir)[1]


def _path_in(text: str, workdir: Path) -> tuple[str, str]:
    """What stands before the path in a word (`--x=`, "" for none) and the path; a path may hold a `=` itself (`runs/noise=0.1`)."""
    name, equals, value = text.partition("=")
    return ("", text) if not equals or "/" in name or _exists(_whole(text, workdir)) else (f"{name}=", value)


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
        return _exists(path) and str(path) not in SCRATCH
    return len(path.parts) > 1 and Path(*path.parts[:2]).exists()  # `//` is a division


def outside_folders(texts: Iterable[str], repo: Path, workdir: Path = Path("/")) -> list[str]:
    """The paths of this machine that a command names outside its repository, for the reader who has to say what they are."""
    found = {}
    for text in texts:
        for word in _PATH.findall(text):
            path = _whole(word, workdir)
            if not path.is_relative_to(repo) and not _only_here(path) and _missing(path):
                found[str(path)] = None
    return list(found)


def named_in_files(places: Places, files: Iterable[str]) -> dict[str, str]:
    """The paths of this machine that the job's own files name, each with a file that names it. Files are sent as they are, so none is found
    elsewhere, but for `~/x` when `~` means this home there (`Places.found_from_home`)."""
    found: dict[str, str] = {}
    for name in files:
        try:
            text = (places.repo / name).read_text(encoding="utf-8") if (places.repo / name).stat().st_size <= READ_MAX else ""
        except (OSError, UnicodeDecodeError):
            continue
        for word in _FROM_HOME.findall(text):
            path = _whole(word)
            if path != Path.home() and _exists(path):
                found.setdefault(word, name)
        if Path(name).suffix != ".py":  # in a program an absolute path is as often an example
            for path in outside_folders([_FROM_HOME.sub("", line.partition("#")[0]) for line in text.splitlines()], places.repo):
                found.setdefault(path, name)
    return found


def also(repo: Path, given: Sequence[str]) -> list[str]:
    """`--also`: files relative to the repository; of a folder, those git tracks."""
    names: dict[str, None] = {}
    for text in given:
        path = Path(os.path.normpath(repo / text))  # a link keeps its name
        if not path.is_relative_to(repo) or not path.resolve().is_relative_to(repo) or not path.exists():
            raise Refused(f"--also {text}: a file or folder inside --repo {repo}")
        inside = str(path.relative_to(repo))
        found = tracked(repo, inside) if path.is_dir() else [inside]
        if not found:
            raise Refused(f"--also {text}: git tracks no file in it")
        names |= dict.fromkeys(_files_of(repo, found))
    return list(names)


def _files_of(repo: Path, names: Iterable[str]) -> list[str]:
    """Those that are files of the repository itself: a link in it may name any file of this machine, and what it names would be sent."""
    return [name for name in names if (path := (repo / name).resolve()).is_file() and path.is_relative_to(repo)]


def named_files(words: Iterable[str], repo: Path, workdir: Path) -> list[str]:
    """The files git tracks that the command names (`conf/a.yaml`, `--config=conf/a.yaml`), or that are in a folder it names: sent without being asked."""
    here = Places(repo, repo, workdir=workdir)
    named = {str(path.relative_to(repo)): None for word in words if (path := here._in_repo(_path_in(word, workdir)[1])) and path != repo}
    return _files_of(repo, tracked(repo, *named))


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
