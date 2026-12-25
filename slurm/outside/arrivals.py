"""What may be overwritten here when a job's results come home.

A result folder may be shared: another job adds a row to the same table, or has made a link or a checkout in it. A file there is overwritten
only when it is still as it was when the results were sent to the machine, or as this job itself brought it. Everything else is put beside, in a folder
of this job's own below `ASIDE`, with a line in the job's log: nothing is lost and nothing of somebody else's is replaced.

Times are those of the folder's own file system (a disk of another machine has another clock), read from a file made there for that.
"""

from __future__ import annotations

import os
import tempfile
from collections.abc import Callable, Iterable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import gpu_jobs

from outside import files
from outside.provider import Refused, Work

ASIDE = ".from-there"
RECORD = "arrivals.json"
#: The mark of a Python environment, whose programs are run here (`python -m venv`).
ENVIRONMENT = "pyvenv.cfg"
#: How many names one line of the log shows.
SHOWN = 3


def refuse_programs(folder: Path) -> None:
    """A machine that is not ours writes into this folder here: nothing that is run here may lie in it or around it."""
    real = folder.resolve()
    programs = [Path(entry).resolve() for entry in os.environ.get("PATH", "").split(os.pathsep) if entry]
    if ".git" in real.parts or any((at / ENVIRONMENT).exists() for at in (real, *real.parents)) or any(real.is_relative_to(at) or at.is_relative_to(real) for at in programs):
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
    beside: str  # where in a result folder the rest goes: two jobs that share it must not replace each other's there either
    out: Callable[[str], None] = print

    @classmethod
    def of(cls, work: Work) -> Arrivals:
        return cls(files.folder_of(work) / RECORD, f"{ASIDE}/{work.id}")

    def _read(self) -> dict[str, dict[str, object]]:
        return gpu_jobs.read_json(self.record) or {}

    def note_sent(self, folders: Iterable[Path]) -> None:
        """Before the results go to a machine: what is in them now is what its files go on from."""
        self.record.parent.mkdir(parents=True, exist_ok=True)
        gpu_jobs.write_json(self.record, {str(folder): {"sent": _now_there(folder) if folder.is_dir() else 0, "ours": {}, "aside": []} for folder in folders})

    def brought(self) -> set[Path] | None:
        """The files this work brought since its results were last sent; None when nothing was noted."""
        return None if not self.record.exists() else {Path(folder, name) for folder, kept in self._read().items() for name in kept["ours"]}

    @contextmanager
    def taking(self, folder: Path, names: Sequence[str]) -> Iterator[tuple[list[str], list[str]]]:
        """(those that go to their place in `folder`, those that go beside), and remembers what was written, also when it was cut short."""
        everything = self._read()
        kept = everything.get(str(folder))
        ways: dict[Path, bool] = {}
        place, beside = [], []
        for name in names:
            theirs = _led_away(folder, Path(name).parent, ways) or (kept is not None and _changed_since(folder / name, kept, os.path.normpath(name)))
            (beside if theirs else place).append(name)
        before = {name: _change_time(folder / name) for name in place}
        try:
            yield place, beside
        finally:
            if kept is not None:
                kept["ours"] |= {os.path.normpath(name): now for name, was in before.items() if (now := _change_time(folder / name)) != was and now is not None}
                if new := sorted({os.path.normpath(name) for name in beside} - set(kept["aside"])):
                    kept["aside"] = sorted({*kept["aside"], *new})
                    self.out(f"[outside] {folder} was changed here meanwhile, or leads elsewhere: {', '.join(new[:SHOWN])}"
                             f"{f' and {len(new) - SHOWN} more' if len(new) > SHOWN else ''} from that machine went to {folder / self.beside}")
                gpu_jobs.write_json(self.record, everything)


def _change_time(path: Path) -> int | None:
    try:
        return path.lstat().st_ctime_ns
    except OSError:
        return None


def _changed_since(path: Path, kept: dict[str, object], name: str) -> bool:
    """Whether somebody else wrote the file since: no program can set its change time."""
    now, sent = _change_time(path), kept["sent"]
    return now is not None and now != kept["ours"].get(name) and (sent is None or now > sent or path.is_symlink())


def _led_away(folder: Path, way: Path, known: dict[Path, bool]) -> bool:
    """Whether the way to a file leaves the folder through a link, or goes into a checkout or a Python environment, whose code is run here."""
    if way == Path():
        return False
    if way not in known:
        here = folder / way
        known[way] = _led_away(folder, way.parent, known) or here.is_symlink() or way.name == ".git" or (here / ".git").exists() or (here / ENVIRONMENT).exists()
    return known[way]
