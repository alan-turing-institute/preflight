"""The machines opened on this user's account for somebody it is lent to: one record each, `<user state>/gpujobs/outside/<site>/lent/RUN.json`,
private to the lender and written by their side only (`lending.py`, `guard.py`). While one may be open it takes a place of the account and
a part of its credit, like a machine of the lender's own jobs."""

from __future__ import annotations

import contextlib
import dataclasses
import json
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import fetch_record
import gpu_jobs
from site_config import Outside

from outside import book, files
from outside.driver import End, Spell

FOLDER = "lent"
#: What reading a record that is damaged, or of another version of these tools, may raise.
DAMAGED = (OSError, ValueError)
#: Beside a record: the key its user goes there with.
WAY = ".pub"


@dataclass(frozen=True)
class LentRun:
    user: str  # whose job it is
    job: str  # its number in this slurm
    project: str
    spell: Spell
    cap: float | None = None  # the most credit its job may use (`--spend`); None: none was asked for
    hours: float | None = None  # ... and the most time; None: no limit
    opened: bool = False  # the service was seen to have it: its name is then never given out again

    @property
    def work(self) -> str:
        """Its name among all of the account's work: no job of the lender's own can have it."""
        return f"{self.user}/{self.spell.name}"

    @property
    def open(self) -> bool:
        return not self.spell.ended

    def used(self, now: float) -> tuple[float, float]:
        """Credit and hours so far."""
        time_h = max((self.spell.over or now) - self.spell.opened_at, 0.0) / book.HOUR_S if self.opened else 0.0
        return self.spell.rate * time_h, time_h

    @property
    def most(self) -> tuple[float, float]:
        """The most it may use of each: at its price, as it is known now, the one bounds the other."""
        rate, cap, hours = self.spell.rate, self.cap, self.hours
        by_hours = hours * rate if hours is not None else None
        by_cap = cap / rate if cap is not None and rate else None
        return min((each for each in (cap, by_hours) if each is not None), default=0.0), min((each for each in (hours, by_cap) if each is not None), default=0.0)

    def promised(self, now: float) -> tuple[float, float]:
        """What it may still use of each."""
        (credit, hours), (most, most_hours) = self.used(now), self.most
        return max(most - credit, 0.0), max(most_hours - hours, 0.0)

    def over_by_s(self, now: float) -> float:
        """How long ago it had used all it may; 0 or less: not yet."""
        credit, hours = self.used(now)
        late = [(hours - self.hours) * book.HOUR_S] if self.hours is not None else []
        if self.cap is not None and self.spell.rate:
            late.append((credit - self.cap) / self.spell.rate * book.HOUR_S)
        return max(late, default=0.0)


def folder(site: str) -> Path:
    return files.site_dir(site) / FOLDER


def load(site: str, run: str) -> LentRun | None:
    path = folder(site) / f"{run}.json"
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return LentRun(**{**raw, "spell": files.spell_of(raw["spell"])})
    except FileNotFoundError:
        return None
    except (ValueError, TypeError, KeyError) as error:
        raise ValueError(f"{path} cannot be read ({type(error).__name__}: {error})") from None


@contextlib.contextmanager
def turn(site: str, run: str) -> Iterator[None]:
    """One opening or closing of that machine at a time. Taken before the lock of the account's book, never after."""
    with book.locked(folder(site) / f"{run}.json"):
        yield


def every(site: str) -> list[LentRun]:
    """Raises one of `DAMAGED` for a record that cannot be read: a machine may be open under it."""
    return [run for path in sorted(folder(site).glob("*.json")) if (run := load(site, path.stem))]


def still_open(site: str) -> list[LentRun]:
    return [run for run in every(site) if run.open]


def keep(site: str, run: LentRun, at: float) -> LentRun:
    """Save its newest state, here and in the account book: all of its time, for nobody makes a borrower stop when the service's own limit is near."""
    folder(site).mkdir(parents=True, exist_ok=True, mode=fetch_record.PRIVATE_DIR)
    path = folder(site) / f"{run.spell.name}.json"
    gpu_jobs.write_json(path, dataclasses.asdict(run))
    path.chmod(fetch_record.PRIVATE_FILE)
    spell = run.spell
    until = min(at, spell.over or at) if run.opened else spell.opened_at
    book.write(book.path_of(site), book.Entry(spell.name, run.work, run.job, run.project, spell.accelerator, spell.opened_at, until, spell.rate, spell.measured,
                                              str(spell.ended), run.user))
    return run


def gone_at(site: str, there: Outside, run: LentRun, now: float) -> float:
    """When one that is gone counts as ended, which nobody knows: a while after the book's last reading of it, as long as one may go unwatched. So
    ending it from inside between two readings saves nothing, and days in which this machine was off are not charged."""
    entry = book.read(book.path_of(site)).get(run.spell.name)
    return min(now, max(entry.at if entry else 0.0, run.spell.opened_at) + there.unwatched_s)


def ended(run: LentRun, how: End, at: float) -> LentRun:
    """The record of one that has been given back, or is gone."""
    return dataclasses.replace(run, spell=dataclasses.replace(run.spell, ended=how if run.opened else End.NOT_OPENED, over=run.spell.over or at))


def prune(site: str, keep_days: float, now: float) -> None:
    """Delete the records of machines given back over `keep_days` ago; the account book keeps their use."""
    for path in folder(site).glob("*.json"):
        run = load(site, path.stem)
        if run and not run.open and now - path.stat().st_mtime > keep_days * 24 * book.HOUR_S:
            for file in (path, path.with_suffix(WAY), path.with_suffix(".lock")):
                file.unlink(missing_ok=True)
