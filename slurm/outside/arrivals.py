"""What may be overwritten here when a job's results come home.

A result folder may be shared: another job adds a row to the same table, or has made a link or a checkout in it. A file there is overwritten
only when it is still as it was when the results were sent to the machine, or as this job itself brought it. Everything else is put beside, in a folder
of this job's own below `ASIDE`, with a line in the job's log: nothing is lost and nothing of somebody else's is replaced. Only what lies in a `.git`
is not taken at all: git would run what stands in it.

Times are those of the folder's own file system (a disk of another machine has another clock), read from a file made there for that.
"""

from __future__ import annotations

import contextlib
import os
import shutil
import tempfile
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

import gpu_jobs

from outside import files
from outside.provider import Refused, Work

ASIDE, PARTS = ".from-there", ".gpujobs-partial"
RECORD = "arrivals.json"
GIT = ".git"
#: The mark of a Python environment, whose programs are run here (`python -m venv`).
ENVIRONMENT = "pyvenv.cfg"
#: How many names one line of the log shows.
SHOWN = 3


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
    out: Callable[[str], None] = print

    @classmethod
    def of(cls, work: Work) -> Arrivals:
        return cls(files.folder_of(work) / RECORD, work.id)

    @property
    def beside(self) -> str:
        """Where in a result folder that goes which may not replace what is there."""
        return f"{ASIDE}/{self.run}"

    def _read(self) -> dict[str, dict[str, object]]:
        return gpu_jobs.read_json(self.record) or {}

    def note_sent(self, folders: Iterable[Path]) -> None:
        """Before the results go to a machine: what is in them now is what its files go on from. Where one does not stand yet, the job may make a
        file of that name: so the folder around it is noted too."""
        self.record.parent.mkdir(parents=True, exist_ok=True)
        noted = dict.fromkeys(each for folder in folders for each in ((folder,) if folder.is_dir() else (folder, folder.parent)))
        gpu_jobs.write_json(self.record, {str(folder): {"sent": _now_there(folder) if folder.is_dir() else 0, "ours": {}, "aside": []} for folder in noted})

    def brought(self) -> set[Path] | None:
        """The files this work brought since its results were last sent; None when nothing was noted."""
        return None if not self.record.exists() else {Path(folder, name) for folder, kept in self._read().items() for name in _ours(Path(folder), kept)}

    def parts(self, folder: Path) -> Path:
        """Where the files of this run for a result folder are put together: on its disk, and no other run's."""
        return folder / PARTS / self.run

    def put(self, folder: Path, parts: Path, names: Iterable[str]) -> None:
        """Each of these files of `parts`, a folder on the same disk, whole to its place in `folder`, or beside. One that is not in `parts` is here as it is."""
        everything = self._read()
        kept = everything.get(str(folder))
        come = [name for name in dict.fromkeys(map(os.path.normpath, names)) if os.path.lexists(parts / name)]
        if gits := [name for name in come if GIT in Path(name).parts]:
            self._tell(kept, f"{folder}: what lies in a {GIT} there is not taken ({gits[0]})", GIT)
            come = [name for name in come if GIT not in Path(name).parts]
        if kept is not None:  # first: a run that is cut short leaves files here that nobody noted
            kept["ours"], kept["coming"] = _ours(folder, kept), {name: _change_time(folder / name) for name in come}
            gpu_jobs.write_json(self.record, everything)
        ways: dict[Path, bool] = {}
        beside = []
        try:
            for name in come:
                theirs = _led_away(folder, Path(name).parent, ways) or (kept is not None and _changed_since(folder / name, kept, name))  # asked for each at its turn
                target = folder / self.beside / name if theirs else folder / name
                target.parent.mkdir(parents=True, exist_ok=True)
                os.replace(parts / name, target)
                if theirs:
                    beside.append(name)
                    if kept is not None:
                        del kept["coming"][name]
        finally:
            if kept is not None:
                kept["ours"], kept["coming"] = _ours(folder, kept), {}
                if new := sorted({*beside} - {*kept["aside"]}):
                    kept["aside"] = sorted({*kept["aside"], *new})
                    self.out(f"[outside] {folder} was changed here meanwhile, or leads elsewhere: {', '.join(new[:SHOWN])}"
                             f"{f' and {len(new) - SHOWN} more' if len(new) > SHOWN else ''} from that machine went to {folder / self.beside}")
                gpu_jobs.write_json(self.record, everything)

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
    """The files of a folder this work brought, each with its change time; those too that were coming when a copy was cut short, once they changed."""
    came = {name: now for name, was in kept.get("coming", {}).items() if (now := _change_time(folder / name)) is not None and now != was}
    return {**kept["ours"], **came}


def _change_time(path: Path) -> int | None:
    try:
        return path.lstat().st_ctime_ns
    except OSError:
        return None


def _changed_since(path: Path, kept: dict[str, object], name: str) -> bool:
    """Whether somebody else wrote the file since (no program can set its change time), or has a folder of that name."""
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
