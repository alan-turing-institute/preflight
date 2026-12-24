"""What a user has lent to whom, with the limits they set, and how much of it is used (`gpujobs-pool lend`).

One file a loan, `${XDG_CONFIG_HOME:-~/.config}/gpujobs/loans/MACHINE@USER.json`, private to the lender. The borrower never reads it: their
tools ask the lender's side (`lending.py`), which judges every opening by it again.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from enum import StrEnum
from pathlib import Path

import fetch_record
import gpu_jobs
import jobs_view
import machines
import site_config
from outside.book import HOUR_S, Entry

FOLDER = "loans"


class Every(StrEnum):
    """How long a limit holds before it starts anew."""

    TOTAL = "total"
    WEEK = "week"  # on Monday
    MONTH = "month"  # on the 1st


@dataclass(frozen=True)
class Limit:
    most: float
    every: Every = Every.TOTAL

    def start(self, lent_at: float, now: float) -> float:
        """Since when use counts against it."""
        today = datetime.fromtimestamp(now).replace(hour=0, minute=0, second=0, microsecond=0)  # noqa: DTZ005, DTZ006 - a week begins where the people are
        if self.every is Every.TOTAL:
            return lent_at
        first = today - timedelta(days=today.weekday()) if self.every is Every.WEEK else today.replace(day=1)
        return max(lent_at, first.timestamp())

    @property
    def said(self) -> str:
        return "" if self.every is Every.TOTAL else f" a {self.every}"


@dataclass(frozen=True)
class Loan:
    machine: str  # as the lender calls it
    to: str  # a Unix user of this machine
    since: float
    credit: Limit | None = None  # of the account's unit
    hours: Limit | None = None  # of machine time
    at_once: int = 0  # machines open at the same time; 0: as many as the account allows
    until: str = ""  # the last day it holds, ISO; "": no end
    projects: tuple[str, ...] = ()
    ended: float = 0.0  # when it was taken back; the file stays while a machine opened under it may be open

    def over(self, now: float) -> str:
        """Why nothing new may start under it, "" while it stands."""
        if self.ended:
            return "it was taken back"
        if self.until and date.fromtimestamp(now) > date.fromisoformat(self.until):
            return f"it was lent until {self.until}"
        return ""

    def limits(self, unit: str) -> list[str]:
        """Its limits, for a reader; `unit`: what the account counts its credit in."""
        found = [f"at most {limit.most:g} {of}{limit.said}" for limit, of in ((self.credit, unit), (self.hours, "hours")) if limit]
        return [*found, *([f"{self.at_once} at once"] if self.at_once else []), *([f"until {self.until}"] if self.until else []),
                *([f"only projects {', '.join(self.projects)}"] if self.projects else [])]


@dataclass(frozen=True)
class Left:
    """What a loan still allows; None: no limit of that kind."""

    credit: float | None = None
    hours: float | None = None

    def said(self, unit: str) -> list[str]:
        """For a reader, as `Loan.limits`."""
        return [f"{amount:.2f} {of} left" for amount, of in ((self.credit, unit), (self.hours, "hours")) if amount is not None]


def spent(entries: Iterable[Entry], start: float) -> tuple[float, float]:
    """The credit and the hours machines used since `start`: of one opened before it, the part that came after."""
    credit = hours = 0.0
    for entry in entries:
        time_h = max(entry.at - max(entry.opened_at, start), 0.0) / HOUR_S
        credit, hours = credit + entry.rate * time_h, hours + time_h
    return credit, hours


def left(loan: Loan, entries: Iterable[Entry], now: float) -> Left:
    """By the lender's account book, whose lines name the borrower."""
    theirs = [entry for entry in entries if entry.user == loan.to]
    return Left(loan.credit and max(loan.credit.most - spent(theirs, loan.credit.start(loan.since, now))[0], 0.0),
                loan.hours and max(loan.hours.most - spent(theirs, loan.hours.start(loan.since, now))[1], 0.0))


def on_node(loan: Loan, site: site_config.Site, now: float) -> list[Entry]:
    """The borrower's jobs on a node of this slurm, as the account book would hold them, by slurm's records; none when no limit counts them."""
    if not loan.hours or not any(node.name == loan.machine for node in site.nodes):
        return []
    since = datetime.fromtimestamp(loan.hours.start(loan.since, now)).isoformat(timespec="seconds")  # noqa: DTZ006 - local, as sacct reads it
    rows = jobs_view.legs(since, user=loan.to)
    return [Entry(row.job_id, row.job_id, row.job_id, row.project, "", row.start.timestamp(), row.start.timestamp() + row.elapsed_s, user=loan.to)
            for row in rows if row.start and loan.machine in (gpu_jobs.hostnames(row.node) or [row.node])]


def limit(text: str) -> Limit:
    """`20`, `20/week` or `20/month`."""
    number, slash, every = text.partition("/")
    try:
        found = Limit(float(number), Every(every) if slash else Every.TOTAL)
    except ValueError:
        found = Limit(0.0)
    if not 0 < found.most < float("inf"):
        raise ValueError(f"{text}: a number above 0, alone or with /{Every.WEEK} or /{Every.MONTH}")
    return found


# -- the files ----------------------------------------------------------------------------------------------------------


def folder() -> Path:
    return machines.folder().parent / FOLDER


def path_of(machine: str, to: str) -> Path:
    return folder() / f"{machine}@{to}.json"


def save(loan: Loan) -> None:
    folder().mkdir(parents=True, exist_ok=True, mode=fetch_record.PRIVATE_DIR)
    path = path_of(loan.machine, loan.to)
    gpu_jobs.write_json(path, dataclasses.asdict(loan))
    path.chmod(fetch_record.PRIVATE_FILE)


def forget(loan: Loan) -> None:
    path_of(loan.machine, loan.to).unlink(missing_ok=True)


def _limit(raw: dict[str, object] | None) -> Limit | None:
    return gpu_jobs.typed(Limit(float(raw["most"]), Every(raw["every"]))) if raw else None


def load(machine: str, to: str) -> Loan | None:
    """None when there is none. One that cannot be read raises `ValueError`: it is never taken for a loan without limits."""
    path = path_of(machine, to)
    if not path.exists():
        return None
    raw = gpu_jobs.read_json(path)
    try:
        return gpu_jobs.typed(Loan(**{**raw, "credit": _limit(raw["credit"]), "hours": _limit(raw["hours"]), "projects": tuple(raw["projects"])}))
    except (TypeError, KeyError) as error:
        raise ValueError(f"{path} cannot be read ({error}): lend it again") from None


def every(machine: str = "", to: str = "") -> Iterator[Loan]:
    """The user's loans, of one machine or to one person when named."""
    for path in sorted(folder().glob("*@*.json")):
        name, _, user = path.stem.partition("@")
        if machine in ("", name) and to in ("", user) and (loan := load(name, user)):
            yield loan

