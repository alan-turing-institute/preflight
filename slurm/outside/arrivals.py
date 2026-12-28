"""What may be overwritten here when a job's results come home.

A result folder may be shared: another job adds a row to the same table, or has made a link or a checkout in it. A file there is overwritten
only when it is still as it was when the results were sent to the machine, or as this job itself brought it. Everything else is put beside, in a folder
of this job's own below `ASIDE`, with a line in the job's log: nothing is lost and nothing of somebody else's is replaced. Only what lies in a `.git`,
and a file called `HEAD`, is not taken at all: git would run what stands beside it.

Times are those of the folder's own file system (a disk of another machine has another clock), read from a file made there for that.
"""

from __future__ import annotations

import contextlib
import os
import re
import shutil
import tempfile
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

import gpu_jobs
import remote

from outside import files
from outside.provider import Refused, Work

ASIDE, PARTS = ".from-there", ".gpujobs-partial"
RECORD = "arrivals.json"
#: Beside the job's frozen code, which its work at every machine shares: the files it ever brought, and which of them it has deleted since.
DELETED = "deleted.json"
GIT = ".git"
#: Without a file of this name git takes no folder for a repository (gitrepository-layout(5)), so it runs nothing that stands in one.
HEAD = "HEAD"
#: The mark of a Python environment, whose programs are run here (`python -m venv`).
ENVIRONMENT = "pyvenv.cfg"
#: How many names one line of the log shows.
SHOWN = 3


def unfit(results: Iterable[Path]) -> str:
    """Why a results folder cannot be sent to another machine as it is, "" when it can."""
    for folder in results:
        if links := remote.stray_links(folder):
            return f"{folder} holds a link that would lead nowhere there ({links[0]}): replace it by what it names, or give the job a results folder of its own"
        if inside := next((at for at, _, names in os.walk(folder) if Path(at) != folder and (".git" in names or os.path.isdir(f"{at}/.git"))), None):
            return f"{folder} holds a checkout ({inside}), which would go along: give the job a results folder of its own"
    return ""


def refuse_programs(folder: Path) -> None:
    """A machine that is not ours writes into this folder here: nothing that is run here may lie in it or around it."""
    real = folder.resolve()
    programs = [Path(entry).resolve() for entry in os.environ.get("PATH", "").split(os.pathsep) if entry]
    if GIT in real.parts or any((at / ENVIRONMENT).exists() for at in (real, *real.parents)) or any(real.is_relative_to(at) or at.is_relative_to(real) for at in programs):
        raise Refused(f"--fetch-back {folder}: programs are started from it; write the results to a folder of their own")


def _now_there(folder: Path) -> int | None:
    """The time by the clock of the disk a folder is on; None when nothing can be written there."""
    try:
        with tempfile.TemporaryFile(dir=folder) as probe:
            return os.fstat(probe.fileno()).st_ctime_ns
    except OSError:
        return None


@dataclass(frozen=True)
class Arrivals:
    """The results of one piece of work. Its record: for each result folder here, when it was sent, and each file brought since with its change time."""

    record: Path
    run: str  # its name, for folders of its own in a result folder that others use too
    job: Path  # `DELETED` of its job
    out: Callable[[str], None] = print

    @classmethod
    def of(cls, work: Work) -> Arrivals:
        return cls(files.folder_of(work) / RECORD, work.id, work.code.parent / DELETED)

    @property
    def beside(self) -> str:
        """Where in a result folder that goes which may not replace what is there."""
        return f"{ASIDE}/{self.run}"

    def _read(self) -> dict[str, dict[str, object]]:
        return gpu_jobs.read_json(self.record) or {}

    def note_sent(self, folders: Iterable[Path]) -> None:
        """Before the results go to a machine: what is in them now is what its files go on from. Where one does not stand yet, the job may make a
        file of that name: so the folder around it is noted too. Refused when they cannot go as they are now: the job, or another, may have
        changed them since it was handed in."""
        folders = list(folders)
        if why := unfit(folders):
            raise Refused(why)
        self.record.parent.mkdir(parents=True, exist_ok=True)
        noted = dict.fromkeys(each for folder in folders for each in ((folder,) if folder.is_dir() else (folder, folder.parent)))
        gpu_jobs.write_json(self.record, {str(folder): {"sent": _now_there(folder) if folder.is_dir() else 0, "ours": {}, "aside": []} for folder in noted})

    def brought(self) -> set[Path] | None:
        """The files this work brought since its results were last sent; None when nothing was noted."""
        return None if not self.record.exists() else {Path(folder, name) for folder, kept in self._read().items() for name in _ours(Path(folder), kept)}

    def known(self, folder: Path) -> list[str]:
        """All files this job ever brought into a result folder."""
        noted = (gpu_jobs.read_json(self.job) or {}).get(str(folder), {"brought": {}})
        return sorted({*noted["brought"], *_ours(folder, self._read().get(str(folder), {"ours": {}}))})

    def note_deleted(self, folder: Path, missing: Iterable[str]) -> None:
        """Note which of these files its machine did not have any more, once all that it had then is here. Here they stay; the next machine does not
        get them (`left_out`)."""
        noted = gpu_jobs.read_json(self.job) or {}
        before = noted.get(str(folder), {"brought": {}, "gone": []})
        brought = {**before["brought"], **_ours(folder, self._read().get(str(folder), {"ours": {}}))}
        now = {"brought": brought, "gone": sorted(missing)}
        if now != before:
            gpu_jobs.write_json(self.job, {**noted, str(folder): now})

    def left_out(self, folder: Path) -> list[str]:
        """The files of a result folder that no machine gets any more: this job brought them, has deleted them since, nobody has changed them here, and one
        at least as new of the same name but for its numbers has come home too. So the last checkpoint always goes, whatever the job deleted."""
        noted = (gpu_jobs.read_json(self.job) or {}).get(str(folder), {"brought": {}, "gone": []})
        gone, newest = set(noted["gone"]), {}
        for name in noted["brought"].keys() - gone:
            newest[_kind(name)] = max(newest.get(_kind(name), 0), _written(folder / name))
        return sorted(name for name in gone if _change_time(folder / name) == noted["brought"].get(name, 0) and _written(folder / name) <= newest.get(_kind(name), 0))

    def parts(self, folder: Path) -> Path:
        """Where the files of this run for a result folder are put together: on its disk, and no other run's."""
        return folder / PARTS / self.run

    def put(self, folder: Path, parts: Path, names: Iterable[str]) -> None:
        """Each of these files of `parts`, a folder on the same disk, whole to its place in `folder`, or beside. One that is not in `parts` is here as it is.
        One that cannot be put stops no other: the `OSError` comes at the end."""
        everything = self._read()
        kept = everything.get(str(folder))
        come = [name for name in dict.fromkeys(map(os.path.normpath, names)) if os.path.lexists(parts / name)]
        if gits := [name for name in come if {GIT, HEAD} & {*Path(name).parts}]:
            self._tell(kept, f"{folder}: what lies in a {GIT} there, or is called {HEAD}, is not taken ({gits[0]})", GIT)
            come = [name for name in come if name not in gits]
        if kept is not None:  # first: a run that is cut short leaves files here that nobody noted
            kept["ours"], kept["coming"] = _ours(folder, kept), {name: _same(parts / name) for name in come}
            gpu_jobs.write_json(self.record, everything)
        ways: dict[Path, bool] = {}
        beside, failed = [], []
        try:
            for name in come:
                try:
                    theirs = _led_away(folder, Path(name).parent, ways) or (folder / name).is_dir() or (kept is not None and _changed_since(folder / name, kept, name))  # asked for each at its turn
                    target = folder / self.beside / name if theirs else folder / name
                    if theirs:
                        _make_way(folder / self.beside, Path(name))
                    target.parent.mkdir(parents=True, exist_ok=True)
                    os.replace(parts / name, target)
                except OSError as error:
                    failed.append(f"{name}: {error.strerror}")
                    continue
                if theirs:
                    beside.append(name)
                if kept is not None:
                    del kept["coming"][name]
                    if not theirs:  # at once: another job may add to it while the rest is put
                        kept["ours"][name] = _change_time(target)
        finally:
            if kept is not None:
                kept["ours"], kept["coming"] = _ours(folder, kept), {}
                if new := sorted({*beside} - {*kept["aside"]}):
                    kept["aside"] = sorted({*kept["aside"], *new})
                    self.out(f"[outside] {folder} was changed here meanwhile, or leads elsewhere: {', '.join(new[:SHOWN])}"
                             f"{f' and {len(new) - SHOWN} more' if len(new) > SHOWN else ''} from that machine went to {folder / self.beside}")
                gpu_jobs.write_json(self.record, everything)
        if failed:
            raise OSError(f"{', '.join(failed[:SHOWN])}{f' and {len(failed) - SHOWN} more' if len(failed) > SHOWN else ''}")

    def clear(self, folder: Path) -> None:
        """What `parts` still holds goes; it is left where a copy failed, for the next one goes on from it."""
        shutil.rmtree(self.parts(folder), ignore_errors=True)
        with contextlib.suppress(OSError):  # another run's are in it
            (folder / PARTS).rmdir()

    def _tell(self, kept: dict[str, object] | None, line: str, key: str) -> None:
        """A line for the job's log, once for each folder of a run."""
        if kept is None or key not in kept.setdefault("told", []):
            self.out(f"[outside] {line}")
        if kept is not None:
            kept["told"] = sorted({*kept["told"], key})


def _ours(folder: Path, kept: dict[str, object]) -> dict[str, int]:
    """The files of a folder this work brought, each with its change time; those too that had just been put when a copy was cut short."""
    return {**kept["ours"], **{name: _change_time(folder / name) for name, was in kept.get("coming", {}).items() if was and _same(folder / name) == was}}


def _same(path: Path) -> list[int] | None:
    """What a file keeps when it is moved on its disk, and loses when somebody writes it."""
    try:
        found = path.lstat()
    except OSError:
        return None
    return [found.st_ino, found.st_mtime_ns]


def _make_way(ours: Path, name: Path) -> None:
    """In the folder of this run alone: a file where one of its folders comes now, or the reverse, is an older state of the same results."""
    for way in reversed(name.parents):
        if (ours / way).is_file():
            (ours / way).unlink()
    if (ours / name).is_dir():
        shutil.rmtree(ours / name)


def _kind(name: str) -> str:
    """What the checkpoints of one row have in common: `best-0137.ckpt`, or `step200/model.pt`, without the numbers."""
    return re.sub(r"\d+", "", name)


def _written(path: Path) -> int:
    try:
        return path.lstat().st_mtime_ns
    except OSError:
        return 0


def _change_time(path: Path) -> int | None:
    try:
        return path.lstat().st_ctime_ns
    except OSError:
        return None


def _changed_since(path: Path, kept: dict[str, object], name: str) -> bool:
    """Whether somebody else wrote the file since (no program can set its change time), or has a folder of that name."""
    with contextlib.suppress(OSError):  # of a network disk only an open asks the server whether another machine wrote it (nfs(5), close-to-open)
        os.close(os.open(path, os.O_RDONLY | os.O_NONBLOCK))
    now, sent = _change_time(path), kept["sent"]
    return now is not None and now != kept["ours"].get(name) and (sent is None or now > sent or path.is_symlink() or path.is_dir())


def _led_away(folder: Path, way: Path, known: dict[Path, bool]) -> bool:
    """Whether the way to a file leaves the folder through a link, goes through a file, or into a checkout or a Python environment, whose code is run here."""
    if way == Path():
        return False
    if way not in known:
        here = folder / way
        known[way] = _led_away(folder, way.parent, known) or here.is_symlink() or here.is_file() or (here / GIT).exists() or (here / ENVIRONMENT).exists()
    return known[way]
