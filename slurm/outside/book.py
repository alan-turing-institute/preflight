"""The account book of one outside site: which job used how much of its credit.

The service's own balance is the truth about what is left; the book says who used it, and what jobs here may still use.
One JSON line per reading of a machine, appended, so a crash loses at most the time since the last one; the newest line of
a machine counts. It is private to its user, whose credit it is. `locked` is held around "read the balance, compare,
record": two jobs that start together cannot both count on the same credit.

Work is named by its submission (`Entry.work`), never by its job number, which slurm may give out again.
"""

from __future__ import annotations

import contextlib
import functools
import dataclasses
import fcntl
import json
import os
import sys
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path

import fetch_record
import gpu_jobs

from outside import borrowed

#: Below the user's state folder; one file per site.
STORE = borrowed.STORE
HOUR_S = 3600
#: How an entry ends for which the service gave no machine (`driver.End`).
NOT_OPENED = "not opened"


@dataclass(frozen=True)
class Entry:
    """One reading of one machine. Its use is its rate times the time since it was opened."""

    machine: str  # the name it was opened under, unique
    work: str
    job: str
    project: str
    accelerator: str
    opened_at: float
    at: float
    rate: float = 0.0  # units an hour
    measured: bool = False  # the rate is the service's own figure, not the site file's
    ended: str = ""  # how it ended, for a reader (`driver.End`); "" while it is open
    user: str = ""  # whose job it was, when the account was lent to them; "": the account's own user

    @property
    def used(self) -> float:
        if self.ended == NOT_OPENED and not self.measured:  # the time it took to be told that none is free, which no service charges
            return 0.0
        return self.rate * max(self.at - self.opened_at, 0.0) / HOUR_S


def path_of(site: str, env: Mapping[str, str] = os.environ) -> Path:
    return fetch_record.user_state_home(env) / STORE / f"{site}.jsonl"


@contextlib.contextmanager
def locked(path: Path) -> Iterator[None]:
    """One process of this user at a time. The lock is a file beside the book, so a reader never waits."""
    path.parent.mkdir(parents=True, exist_ok=True, mode=fetch_record.PRIVATE_DIR)
    with open(os.open(path.with_suffix(".lock"), os.O_WRONLY | os.O_CREAT, fetch_record.PRIVATE_FILE), "w", encoding="ascii") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        yield


def write(path: Path, entry: Entry) -> None:
    """Append one line, in one write to a file opened for appending, so two writers never mix theirs."""
    path.parent.mkdir(parents=True, exist_ok=True, mode=fetch_record.PRIVATE_DIR)
    handle = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, fetch_record.PRIVATE_FILE)
    try:
        os.write(handle, (json.dumps(dataclasses.asdict(entry)) + "\n").encode())
    finally:
        os.close(handle)


def read(path: Path) -> dict[str, Entry]:
    """The newest entry of each machine, in the order they were opened. A line that cannot be read (a write cut by a
    crash) is named and skipped: the machine's line before it still counts."""
    try:
        now = path.stat()
    except FileNotFoundError:
        return {}
    return dict(_read(path, now.st_mtime_ns, now.st_size))


@functools.lru_cache(maxsize=32)
def _read(path: Path, _changed: int, _size: int) -> dict[str, Entry]:
    """A page reads every book several times over; one that has not changed is read once."""
    found: dict[str, Entry] = {}
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    for number, line in enumerate(lines, 1):
        try:
            entry = gpu_jobs.typed(Entry(**json.loads(line)))
        except (ValueError, TypeError) as error:
            print(f"[outside] skipping line {number} of {path}: {error}", file=sys.stderr)
            continue
        found[entry.machine] = entry
    return found


def used_by(entries: Iterable[Entry], work: str) -> float:
    return sum(entry.used for entry in entries if entry.work == work)


def promised(entries: Iterable[Entry], caps: Mapping[str, float]) -> float:
    """What the queued and running work of `caps` (work -> the most it may use) may still take from the balance."""
    entries = list(entries)
    return sum(max(cap - used_by(entries, work), 0.0) for work, cap in caps.items())


def rate(entries: Iterable[Entry], accelerator: str) -> float | None:
    """Units an hour of an accelerator as the service last gave it, None when it never did."""
    return next((e.rate for e in reversed(list(entries)) if e.accelerator == accelerator and e.measured), None)


def by_project(entries: Iterable[Entry], since: float) -> dict[str, float]:
    """Use of each project's machines read since then, the largest first."""
    total: dict[str, float] = {}
    for entry in entries:
        if entry.at >= since:
            total[entry.project] = total.get(entry.project, 0.0) + entry.used
    return dict(sorted(total.items(), key=lambda item: -item[1]))
