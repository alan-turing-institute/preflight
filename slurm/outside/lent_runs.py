"""The machines opened on this user's account for somebody it is lent to: one record each, `<user state>/gpujobs/outside/<site>/lent/RUN.json`,
private to the lender and written by their side only (`lending.py`, `guard.py`). While one may be open it takes a place of the account and
a part of its credit, like a machine of the lender's own jobs."""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path

import fetch_record
import gpu_jobs
from site_config import Outside

from outside import book, files
from outside.driver import End, Spell

FOLDER = "lent"


@dataclass(frozen=True)
class LentRun:
    user: str  # whose job it is
    job: str  # its number in this slurm
    project: str
    spell: Spell
    cap: float | None = None  # the most credit this machine may use; None: none was asked for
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

    def promised(self, now: float) -> tuple[float, float]:
        """What it may still use of each."""
        credit, hours = self.used(now)
        return max((self.cap or 0.0) - credit, 0.0), max((self.hours or 0.0) - hours, 0.0)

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
    except FileNotFoundError:
        return None
    return LentRun(**{**raw, "spell": files.spell_of(raw["spell"])})


def every(site: str) -> list[LentRun]:
    """Raises `ValueError`, `KeyError` or `TypeError` for a record that cannot be read: a machine may be open under it."""
    return [run for path in sorted(folder(site).glob("*.json")) if (run := load(site, path.stem))]


def still_open(site: str) -> list[LentRun]:
    return [run for run in every(site) if run.open]


def keep(site: str, there: Outside, run: LentRun, at: float) -> LentRun:
    """Save its newest state, here and in the account book."""
    folder(site).mkdir(parents=True, exist_ok=True, mode=fetch_record.PRIVATE_DIR)
    path = folder(site) / f"{run.spell.name}.json"
    gpu_jobs.write_json(path, dataclasses.asdict(run))
    path.chmod(fetch_record.PRIVATE_FILE)
    spell = run.spell
    until = min(at, spell.over or at, spell.opened_at + there.session_max_h * book.HOUR_S) if run.opened else spell.opened_at
    book.write(book.path_of(site), book.Entry(spell.name, run.work, run.job, run.project, spell.accelerator, spell.opened_at, until, spell.rate, spell.measured,
                                              str(spell.ended), run.user))
    return run


def ended(run: LentRun, how: End, at: float) -> LentRun:
    """The record of one that has been given back, or is gone."""
    return dataclasses.replace(run, spell=dataclasses.replace(run.spell, ended=how if run.opened else End.NOT_OPENED, over=run.spell.over or at))


def after_state(run: LentRun, said: Mapping[str, object], now: float) -> LentRun:
    """With the times a service that takes a run whole gives for it (`kaggle_tool.py state`): the wait in its queue is no use."""
    phase, outcome = said.get("phase"), said.get("outcome")
    spell = run.spell
    if phase == "waits":
        spell = dataclasses.replace(spell, opened_at=now)
    elif phase == "over" and not spell.over:
        began, over = (outcome or {}).get("began"), (outcome or {}).get("over")
        spell = dataclasses.replace(spell, opened_at=began or spell.opened_at, over=over or now)
    return dataclasses.replace(run, spell=spell)


def prune(site: str, keep_days: float, now: float, gone: Callable[[Path], None] = Path.unlink) -> None:
    """Delete the records of machines given back over `keep_days` ago; the account book keeps their use."""
    for path in folder(site).glob("*.json"):
        run = load(site, path.stem)
        if run and not run.open and now - path.stat().st_mtime > keep_days * 24 * book.HOUR_S:
            gone(path)
