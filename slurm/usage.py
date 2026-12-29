#!/usr/bin/env python3
"""What was used, and by whom: hours by person, machine, project and kind of GPU, over this slurm, your own accounts at
services, and your jobs on other slurms.

    slurm/usage.py [--since 2026-03-01] [--until 2026-04-01] [--by person|machine|project|kind]... [--csv]

Without dates, the last 30 days, today included; `--until` is the first day not counted. Hours are what was held, not what was
busy. This slurm's come from its accounting, an account's from your own account book (`outside/book.py`), another slurm's from
what `sites_view.py` keeps of your jobs there, so both stay counted when a machine is gone.
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from collections.abc import Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from datetime import date, datetime, timedelta
from enum import StrEnum
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import fetch_record
import gpu_jobs
import jobs_view
import machines
import site_config
import sites_view
from outside import book, lenders
from placement import record as placed

DEFAULT_DAYS = 30
SLURM_TIME = "%Y-%m-%dT%H:%M:%S"
#: A kind of machine with one of these names has no GPU, when the site file no longer says so.
CPU_KINDS = frozenset({"CPU", lenders.CORES})
NOT_IN_IT = "Other people's own accounts at a service are private to them and not in this."


class By(StrEnum):
    PERSON = "person"
    MACHINE = "machine"
    PROJECT = "project"
    KIND = "kind"


class Bucket(StrEnum):
    """How `by_period` groups time."""

    DAY = "day"
    WEEK = "week"


#: The tables shown when none is asked for.
TABLES = (By.PERSON, By.MACHINE, By.PROJECT)


@dataclass(frozen=True)
class Use:
    person: str
    project: str
    machine: str  # as commands name it
    kind: str  # of GPU, as the site file or the service names it; "" without one
    gpu_hours: float
    core_hours: float
    credit: float = 0.0
    unit: str = ""
    ended_core_hours: float = 0.0  # of `core_hours`, those of runs that have ended here: what `spent_core_hours` is a share of
    spent_core_hours: float = 0.0  # the processor time those runs really used; slurm fills it in when a run ends
    start: float = 0.0  # the part of it that lies in the window
    end: float = 0.0


@dataclass(frozen=True)
class Period:
    """What a project held in a day or a week."""

    first: date  # the day, or the Monday of the week
    project: str
    gpu_hours: float = 0.0
    core_hours: float = 0.0
    ended_core_hours: float = 0.0
    spent_core_hours: float = 0.0


#: The figures `Use` and `Period` share.
FIGURES = tuple(name for name in Period.__dataclass_fields__ if name.endswith("_hours"))


@dataclass(frozen=True)
class Total:
    key: tuple[str, ...]
    gpu_hours: float
    core_hours: float
    credit: dict[str, float]  # by unit


@dataclass(frozen=True)
class Waited:
    """What a project's jobs waited for this machine while their launcher had offered them another that was free."""

    project: str
    hours: float
    jobs: int


def _inside(start: float, end: float, since: datetime, until: datetime) -> tuple[float, float, float]:
    """The part of [start, end] that lies in the window: its share, its start and its end."""
    first, last = max(start, since.timestamp()), min(end, until.timestamp())
    return ((last - first) / (end - start), first, last) if last > first else (0.0, 0.0, 0.0)


def _card(node: site_config.Node | None) -> tuple[str, int]:
    """The node's kind of GPU, "" when it has none or several, and the shards one of its cards is cut into."""
    kinds = {gpu.type for gpu in node.gpus} if node else set()
    return (kinds.pop() if len(kinds) == 1 else ""), (node.gpus[0].shards if node and node.gpus else 0)


def here(site: site_config.Site, since: datetime, until: datetime, now: float, runner: jobs_view.Runner = jobs_view.run_command) -> list[Use]:
    """This slurm: every leg of every job (`-D`: a requeued job has one for each time it ran), cut to the window."""
    nodes = {node.name: node for node in site.nodes}
    found = []
    window = ("-D", "-S", since.strftime(SLURM_TIME), "-E", until.strftime(SLURM_TIME))
    with ThreadPoolExecutor(1) as beside:  # the steps are nine tenths of the answer, and only the processor time needs them
        cpu = beside.submit(jobs_view.cpu_times, runner, *window)
        jobs = jobs_view.sacct(runner, "-X", *window)
    for job in jobs:
        times = job.get("time")
        times = times if isinstance(times, dict) else {}
        start, end, elapsed = times.get("start"), times.get("end") or now, times.get("elapsed")
        where = str(job.get("nodes") or "")
        if not (start and elapsed) or where == jobs_view.NO_NODE:
            continue
        if jobs_view.suspended(job):  # it ran first and stands still since, as far as slurm says
            end = start + elapsed
        share, first, last = _inside(start, end, since, until)
        hours = elapsed * share / jobs_view.SECONDS_PER_HOUR  # elapsed leaves out the time it was suspended
        if not hours:
            continue
        had, names, spent = jobs_view.held(job), gpu_jobs.hostnames(where) or [where], jobs_view.spent_s(job, cpu.result())
        for name in names:
            kind, per_card = _card(nodes.get(name))
            gpus = had.get(("gres", "gpu"), 0) / len(names) + (had.get(("gres", "shard"), 0) / len(names) / per_card if per_card else 0.0)
            cores = had.get(("cpu", ""), 0) / len(names) * hours
            found.append(Use(str(job.get("user", "")), jobs_view.project_of(str(job.get("name", ""))), name, kind if gpus else "", gpus * hours, cores,
                             ended_core_hours=0.0 if spent is None else cores, spent_core_hours=(spent or 0.0) / len(names) * share / jobs_view.SECONDS_PER_HOUR,
                             start=first, end=last))
    return found


def _books() -> Iterable[Path]:
    return sorted((fetch_record.user_state_home() / book.STORE).glob("*.jsonl"))


def accounts(site: site_config.Site, user: str, since: datetime, until: datetime) -> list[Use]:
    """The user's own accounts at services, from their books, those of sites that are gone too; a borrower's job is theirs."""
    found = []
    for path in _books():
        name = path.stem
        there = site.outside.get(name)
        view = sites_view.saved(name, sites_view.identity(there)) if there else sites_view.View()
        balance = view.good.credit if isinstance(view.good, sites_view.Balance) else None
        for entry in book.read(path).values():
            share, first, last = _inside(entry.opened_at, entry.at, since, until)
            hours = (last - first) / book.HOUR_S
            if not share:
                continue
            kind = next((a for a in there.accelerators if a.name == entry.accelerator), None) if there else None
            if kind:
                gpus, cores = 0 if kind.runs is site_config.Runs.CPU else kind.count, kind.cores
            else:
                gpus, cores = int(entry.accelerator not in CPU_KINDS), 0
                if name in site.remotes:  # another slurm of ours: the job asked for its cores itself
                    asked = placed.asked_by(gpu_jobs.read_sidecar(entry.job, entry.user or user) or {})
                    cores = asked.cpus if asked else 0
            credit = 0.0 if balance and balance.free else hours * entry.rate
            found.append(Use(entry.user or user, entry.project, name, entry.accelerator if gpus else "", gpus * hours, cores * hours,
                             credit, (balance.unit if balance else sites_view.UNIT) if credit else "", start=first, end=last))
    return found


def elsewhere(site: site_config.Site, user: str, since: datetime, until: datetime, now: float) -> list[Use]:
    """The user's jobs on other slurms: those kept as ended, and those still running in the last saved reading, counted up to when
    that was read. One that an account book holds (a run placed there from here) is `accounts`' to count."""
    found = []
    for name in sorted({*sites_view.used_names(), *site.remotes}):
        there = site.remotes.get(name)
        view = sites_view.saved(name, there.host) if there else sites_view.View()
        reading = view.good if isinstance(view.good, sites_view.Reading) else None
        cards = {card.name for card in reading.cards} if reading else set()
        kind = cards.pop() if len(cards) == 1 else ""
        booked = {entry.machine for entry in book.read(book.path_of(name)).values()}
        legs = [(job.name, job.gpus, job.cpus, job.started, job.ended, job.elapsed_s) for job in sites_view.used(name)]
        if reading:
            until_read = min(now, reading.at)
            legs += [(job.name, job.gpus, job.cpus, job.started, until_read, until_read - job.started)
                     for job in reading.jobs if job.state in gpu_jobs.ACTIVE_STATES]
        for job_name, gpus, cpus, start, end, elapsed in legs:
            if not start or job_name.rpartition(":")[2].partition(".")[0] in booked:
                continue
            share, first, last = _inside(start, end, since, until)
            hours = elapsed * share / jobs_view.SECONDS_PER_HOUR
            if hours > 0:
                found.append(Use(user, jobs_view.project_of(job_name), name, kind if gpus else "", gpus * hours, cpus * hours, start=first, end=last))
    return found


def of(site: site_config.Site, user: str, since: datetime, until: datetime, now: float, runner: jobs_view.Runner = jobs_view.run_command) -> list[Use]:
    """All of it, as far as `user` may see it."""
    return [*here(site, since, until, now, runner), *accounts(site, user, since, until), *elsewhere(site, user, since, until, now)]


def kept_by_choice(record: Mapping[str, object]) -> list[str]:
    """The machines that were free when the job was kept here all the same; [] for no such job or a note that cannot be read."""
    stayed = record.get(gpu_jobs.STAYED)
    free = stayed.get("free") if isinstance(stayed, dict) else None
    return free if isinstance(free, list) and all(isinstance(name, str) and name for name in free) else []


def _waited_until(job: Mapping[str, object], now: float) -> float | None:
    """By accounting, when a job with no run in its record stopped waiting: its start, else its cancelling; `now` while it waits."""
    times, state = job.get("time"), job.get("state")
    times = times if isinstance(times, dict) else {}
    if str(job.get("nodes") or "") not in ("", jobs_view.NO_NODE) and times.get("start"):  # before that, `start` is a guess or a filler
        return float(times["start"])
    if isinstance(state, dict) and gpu_jobs.State.PENDING in (state.get("current") or ()):
        return now
    return float(times["end"]) if times.get("end") else None


def waited(since: datetime, until: datetime, now: float, runner: jobs_view.Runner = jobs_view.run_command) -> list[Waited]:
    """By project, the hours in the window from hand-in to first start of the jobs kept here by choice, the most first. From the
    user's own job records; accounting is asked only for those that hold no run yet."""
    records = list(gpu_jobs.own_records_where(lambda record: bool(kept_by_choice(record))))
    started = {str(record.get("job_id")): min((float(leg["started_at"]) for leg in gpu_jobs.legs_here(record) if leg.get("started_at")), default=None)
               for record in records}
    unstarted = sorted(job for job, start in started.items() if start is None)
    for job in jobs_view.sacct(runner, "-X", "-j", ",".join(unstarted)) if unstarted else []:
        started[str(job.get("job_id"))] = _waited_until(job, now)
    found: dict[str, tuple[float, int]] = {}
    for record in records:
        handed_in, start = record.get("submitted_at"), started[str(record.get("job_id"))]
        if not (isinstance(handed_in, int | float) and start):
            continue
        share, first, last = _inside(handed_in, start, since, until)
        if share:
            project = str(record.get("project") or "")
            hours, jobs = found.get(project, (0.0, 0))
            found[project] = hours + (last - first) / jobs_view.SECONDS_PER_HOUR, jobs + 1
    return [Waited(project, hours, jobs) for project, (hours, jobs) in sorted(found.items(), key=lambda item: (-item[1][0], item[0]))]


def recorded_since(outside: str) -> float | None:
    """From when on it is known what was used on a machine outside this slurm, by its first entry kept; "": in this slurm, by its first job.
    None: nothing is known. What lies before is not "nothing used"."""
    if not outside:
        return jobs_view.first_job()
    entries = [entry.opened_at for entry in book.read(book.path_of(outside)).values()]
    return min(entries + [entry.started or entry.ended for entry in sites_view.used(outside)], default=None)


def totals(uses: Iterable[Use], by: Sequence[By]) -> list[Total]:
    """Summed over those columns, the most GPU hours first."""
    found: dict[tuple[str, ...], tuple[list[float], dict[str, float]]] = {}
    for use in uses:
        hours, credit = found.setdefault(tuple(str(getattr(use, column.value)) for column in by), ([0.0, 0.0], {}))
        hours[0] += use.gpu_hours
        hours[1] += use.core_hours
        if use.credit:
            credit[use.unit] = credit.get(use.unit, 0.0) + use.credit
    out = [Total(key, hours[0], hours[1], credit) for key, (hours, credit) in found.items()]
    return sorted(out, key=lambda total: (-total.gpu_hours, -total.core_hours, total.key))


def cut(uses: Iterable[Use], since: datetime, until: datetime) -> list[Use]:
    """The part of each use that lies in the window."""
    found = []
    for use in uses:
        share, first, last = _inside(use.start, use.end, since, until)
        if share:
            found.append(replace(use, start=first, end=last, credit=use.credit * share, **{name: share * getattr(use, name) for name in FIGURES}))
    return found


def covered_hours(uses: Iterable[Use], since: datetime, until: datetime) -> float:
    """How long at least one of them went on: two jobs that share a GPU for an hour cover one hour."""
    total, reached = 0.0, since.timestamp()
    for use in sorted(uses, key=lambda use: use.start):
        end = min(use.end, until.timestamp())
        total += max(0.0, end - max(use.start, reached))
        reached = max(reached, end)
    return total / jobs_view.SECONDS_PER_HOUR


def by_period(uses: Iterable[Use], bucket: Bucket) -> list[Period]:
    """What each project held in each day or week, by date. A use over several counts in each for the time it spent there."""
    found: dict[tuple[date, str], Period] = {}
    for use in uses:
        day = datetime.fromtimestamp(use.start).replace(hour=0, minute=0, second=0, microsecond=0)  # noqa: DTZ006 - days as the user and slurm count them
        while day.timestamp() < use.end:
            share, _, _ = _inside(use.start, use.end, day, day + timedelta(days=1))
            first = day.date() - timedelta(days=day.weekday() if bucket is Bucket.WEEK else 0)
            so_far = found.get((first, use.project), Period(first, use.project))
            found[first, use.project] = replace(so_far, **{name: getattr(so_far, name) + share * getattr(use, name) for name in FIGURES})
            day += timedelta(days=1)
    return [found[key] for key in sorted(found)]


def _number(value: float) -> str:
    return f"{value:.0f}" if value >= 10 else f"{value:.1f}"  # from two figures on, the decimal says nothing


def _table(uses: Sequence[Use], by: Sequence[By]) -> str:
    rows = [[*(column.value for column in by), "GPU hours", "core hours", "credit"]]
    for total in totals(uses, by):
        credit = " + ".join(f"{_number(amount)} {unit}" for unit, amount in sorted(total.credit.items()))
        rows.append([*(gpu_jobs.printable(word) or "-" for word in total.key), _number(total.gpu_hours), _number(total.core_hours), credit])
    widths = [max(map(len, column)) for column in zip(*rows, strict=True)]
    return "\n".join("  ".join(cell.ljust(width) if i < len(by) else cell.rjust(width) for i, (cell, width) in enumerate(zip(row, widths, strict=True))).rstrip()
                     for row in rows)


def _csv(uses: Sequence[Use], by: Sequence[By]) -> None:
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow([*(column.value for column in by), "gpu_hours", "core_hours", "credit", "unit"])
    for total in totals(uses, by):
        for unit, amount in sorted(total.credit.items()) or [("", 0.0)]:
            first = unit == min(total.credit, default="")  # hours are not repeated for a second unit
            out.writerow([*total.key, round(total.gpu_hours, 3) if first else 0, round(total.core_hours, 3) if first else 0, round(amount, 3), unit])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--since", type=date.fromisoformat, help="first day counted (YYYY-MM-DD)")
    parser.add_argument("--until", type=date.fromisoformat, help="first day not counted (YYYY-MM-DD)")
    parser.add_argument("--by", type=By, action="append", choices=list(By), help="one table by these columns; may be given several times")
    parser.add_argument("--csv", action="store_true", help="every row, plain numbers")
    args = parser.parse_args(argv)
    until = args.until or date.today() + timedelta(days=1)  # noqa: DTZ011  days as the user and slurm count them
    since = args.since or until - timedelta(days=DEFAULT_DAYS)
    if since >= until:
        parser.error("--since must be before --until")
    start, end = (datetime.combine(day, datetime.min.time()) for day in (since, until))
    uses = of(machines.mine(gpu_jobs.load_site()).site, gpu_jobs.current_user(), start, end, time.time())
    if args.csv:
        _csv(uses, args.by or list(By))
        return 0
    print(f"Used from {since} up to, not including, {until}.")
    for by in [args.by] if args.by else [[column] for column in TABLES]:
        print(f"\n{_table(uses, by)}" if uses else "\nNothing.")
    print(f"\n{NOT_IN_IT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
