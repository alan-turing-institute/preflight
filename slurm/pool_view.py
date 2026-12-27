"""Every machine a user may use, as facts: what it is, whether it is free, how fast it is, what it costs and who may use it.

The jobs page draws them (`/machines`, `/specifications`); `pool.py list` and `credit.py` print from the same functions, so they
agree. Nothing here waits for another machine or a service: what they said last is kept by `sites_view.py`, with its time, and
what was measured there by `specs.py`.
"""

from __future__ import annotations

import math
import re
import time
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date
from enum import StrEnum

import gpu_jobs
import jobs_view
import lend
import machines
import measuring
import node_check
import site_config
import sites_view
import specs
from outside import (
    balances,
    book,
    files,
    guard,
    lenders,
    lent_runs,
    slurm_job,
    submission,
)
from outside.bucket import Bucket
from outside.provider import Credit, Refused, Unreadable
from placement import record as placed

#: The size in a GPU's name ("A100 80GB PCIe") counts in units of 2^30; every size shown here is decimal, so it is left out.
SIZE = re.compile(r"[ -]\d+GB\b")


class State(StrEnum):
    FREE = "free"  # a job could start there now
    BUSY = "busy"
    CLOSED = "closed"  # it takes no new job
    SILENT = "silent"  # no answer to the last question; what is shown is older
    OLD = "old"  # nobody looked for a while: it is being asked, and what is shown is no news
    UNREAD = "unread"  # never asked yet


@dataclass(frozen=True)
class Terms:
    """What it is called, who may send jobs there, and until when."""

    title: str
    people: str
    projects: tuple[str, ...] = ()  # empty: every project
    ends: date | None = None
    leaving: bool = False  # its owner is removing it: no new jobs
    loans: tuple[str, ...] = ()  # to whom the viewer lends it and what is left of that, or who lends it to them


@dataclass(frozen=True)
class Spec:
    """What a machine is made of and how fast it is. Times of a machine that was not timed itself are those of one with the same GPU, or
    the same processor."""

    facts: specs.Facts | None = None
    gpu: specs.OnGpu | None = None
    gpu_on: str = ""  # that other machine; "": it was timed itself
    cores: specs.OnCores | None = None
    copy_gb_s: float | None = None  # what `cores` of its cores read and write in memory a second
    cores_on: str = ""
    own: specs.Record | None = None
    note: str = ""  # how far its timing is, or why a part is missing


@dataclass(frozen=True)
class Holder:
    """A job of ours that holds a GPU, or a machine at a service."""

    job: str
    label: str  # its project and name
    here: bool  # it is in this slurm, so it has a page


@dataclass(frozen=True)
class Spender:
    """A queued or running job of ours that uses an account's credit."""

    holder: Holder
    used: float  # of the account's unit, so far
    why: str = ""  # of a placed job: why it is where it is
    paid_why: str = ""  # ... and what waits for its result


@dataclass(frozen=True)
class Placement:
    """Where a placed job is, and why."""

    where: str
    why: str
    ask: str = ""  # why its owner is asked before it uses credit
    paid_why: str = ""  # what waits for its result


@dataclass(frozen=True)
class Machine:
    """A machine of this slurm, another slurm reached over ssh, or one that calls here for its jobs."""

    name: str
    terms: Terms
    state: State
    label: str
    host: str = ""  # of another slurm: how ssh reaches it
    accel: str = ""  # of a machine that calls here for its jobs: what `--accel` calls it
    lent: bool = False  # somebody's own computer, which lends jobs a part of itself
    gpus: int = 0
    gpus_free: int = 0  # of them, those nothing holds
    gpu: str = ""
    gpu_gb: float | None = None  # each GPU's own memory; None: not known, or it has none of its own
    unified: bool = False  # the GPU works in the machine's memory
    cores: int = 0  # what jobs may have
    cores_free: int = 0
    memory_gb: float = 0.0
    memory_free_gb: float = 0.0
    spec: Spec = Spec()
    ours: tuple[Holder, ...] = ()
    others: int = 0  # GPUs that others hold there
    waiting: int = 0  # jobs in its queue, everybody's
    ours_waiting: int = 0  # of them ours, at another slurm
    note: str = ""
    read_at: float | None = None  # when it was asked; None: just now


@dataclass(frozen=True)
class Offer:
    """One kind of machine a service lends."""

    name: str
    runs: str
    memory_gb: float
    cores: int
    ram_gb: float
    rate: float  # of the account's unit an hour; 0: no cost listed
    measured: bool  # by the service itself when a job had one, else as listed
    spec: Spec = Spec()
    ours: tuple[Holder, ...] = ()
    count: int = 1  # accelerators in the machine, each with `memory_gb`
    lent: tuple[str, ...] = ()  # for whom one is open that the account is lent to


@dataclass(frozen=True)
class Account:
    """A user's own account at a service that lends machines."""

    name: str
    kind: str
    terms: Terms
    offers: tuple[Offer, ...]
    places: int  # machines our jobs may have open at once
    open_here: int  # of them, those that may be open
    capped: bool = True  # a job must say the most it may use (`--spend`)
    used: Mapping[str, float] = field(default_factory=dict)  # by project
    days: float = 0.0  # over which `used` counts
    credit: Credit | None = None
    renews: date | None = None  # the next day the credit renews; None: nobody has said
    rose: float | None = None  # when the balance was last seen to go up, by a renewal or a purchase
    promised: float | None = None  # to jobs already queued; None: not known, `promised_why`
    promised_why: str = ""
    read_at: float | None = None
    failure: str = ""
    old: bool = False  # what it said is no news any more; it is being asked
    spenders: tuple[Spender, ...] = ()
    lasts_days: float | None = None  # what is left, at the rate of the last `rate_days`; None: not paid with, or nothing was used
    rate_days: float = 0.0
    open_lent: int = 0  # machines open for people the account is lent to; each takes a place too
    asked_here: int = 0  # of `open_here`, those the service has not given yet
    lapses: date | None = None  # the day what is left now is lost, as the account's owner knows it; None: nobody has said

    @property
    def queues(self) -> bool:
        """Whether it is somebody else's cluster: a job waits for its turn there, and its hours do not renew."""
        return self.kind == site_config.OutsideKind.CLUSTER

    @property
    def free(self) -> bool:
        """Whether the service gives its hours for nothing."""
        return self.credit is not None and self.credit.free

    @property
    def endless(self) -> bool:
        return self.credit is not None and math.isinf(self.credit.left)

    @property
    def left(self) -> float | None:
        """The credit no queued job is promised; None: not known now."""
        known = self.credit is not None and self.promised is not None and not self.failure and not self.old
        return max(self.credit.left - self.promised, 0.0) if known else None

    @property
    def now(self) -> tuple[State, str]:
        """Whether a job could open a machine there now, in words too."""
        if self.failure:
            return State.SILENT, "No answer"
        if self.old:
            return State.OLD, "Being asked"
        if self.credit is None:
            return State.UNREAD, "Not read yet"
        if self.open_here + self.open_lent >= self.places:
            return State.BUSY, "In use"
        if self.left == 0:
            return State.CLOSED, "Credit used up"
        return State.FREE, "Opens for a job"


@dataclass(frozen=True)
class Pool:
    machines: tuple[Machine, ...] = ()
    accounts: tuple[Account, ...] = ()
    problems: tuple[str, ...] = ()  # files of the user's own machines that could not be used
    ends_warn_days: float = 0.0
    storages: tuple[str, ...] = ()  # a line for each object storage results cross through


# -- who ----------------------------------------------------------------------------------------------------------------


def _calls_here(machine: site_config.Node | machines.Machine) -> bool:
    return isinstance(machine, site_config.Outside) and machine.kind is site_config.OutsideKind.PULL


def _lent(machine: site_config.Node | machines.Machine) -> bool:
    return isinstance(machine, site_config.Node) and machine.part_time


def may_use(site: site_config.Site, machine: site_config.Node | machines.Machine, user: str) -> bool:
    return machine.access.admits(user) and (not _lent(machine) or site_config.may_use_part_time(site, user))


def people(site: site_config.Site, machine: site_config.Node | machines.Machine) -> str:
    """Who may send jobs there, in words."""
    access = machine.access
    if access.users:
        return ", ".join(dict.fromkeys(filter(None, (access.owner, *access.users))))
    if _lent(machine) and site.part_time_group:
        return f"the group {site.part_time_group} and the admins"
    return "everyone, each with their own account" if isinstance(machine, site_config.Outside) else "everyone"


def _terms(mine: machines.Mine, machine: site_config.Node | machines.Machine, name: str) -> Terms:
    return Terms(machine.access.title or name, people(mine.site, machine), machine.access.projects, machine.access.ends, name in mine.leaving,
                 tuple(lend.of(mine, name, time.time())))


# -- how fast -----------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Measured:
    """What the store holds, and what each machine in it is called for this viewer."""

    records: tuple[specs.Record, ...] = ()
    under_way: Mapping[str, measuring.UnderWay] = field(default_factory=dict)
    queue: Sequence[gpu_jobs.QueuedJob] = ()
    titles: Mapping[str, str] = field(default_factory=dict)
    may_time: Callable[[measuring.Target], bool] = lambda _: False

    @classmethod
    def of(cls, mine: machines.Mine, user: str, queue: Sequence[gpu_jobs.QueuedJob]) -> Measured:
        titles = {}
        for name, machine in visible(mine, user):
            title = machine.access.title or name
            kinds = machine.accelerators if isinstance(machine, site_config.Outside) else ()
            titles |= {specs.key(name, machine, kind.name): title if _calls_here(machine) else f"{title} {kind.name}" for kind in kinds} or {name: title}
        return cls(specs.load(), measuring.under_way(), queue, titles, lambda target: measuring.may_time(mine.site, target.machine, user))

    def spec(self, target: measuring.Target, known: specs.Facts | None = None, *, gpus: bool = True) -> Spec:
        """What is known of a machine; `known`: its facts, when they were read without a job."""
        found = specs.figures(self.records, target.key, target.identity, known, gpus=gpus)

        def elsewhere(record: specs.Record | None) -> str:
            """A machine this viewer may not use is not named."""
            return "" if record is None or record is found.own else self.titles.get(record.machine, "another machine")

        going = self.under_way.get(target.key)
        note = (measuring.said(going, target.machine, self.queue, again=found.own is not None) if going else found.own.problem if found.own
                else f"timing it costs a little credit: `gpujobs-pool measure {target.name} --accel {target.accelerator}`" if isinstance(target.machine, site_config.Outside) and target.machine.spend_required and self.may_time(target) else "")
        return Spec(found.facts, found.gpu.gpu if found.gpu else None, elsewhere(found.gpu), found.cores.cores if found.cores else None,
                    found.cores.copy_gb_s if found.cores else found.own.copy_gb_s if found.own else None, elsewhere(found.cores), found.own, note)


def placement(mine: machines.Mine, job: gpu_jobs.QueuedJob, record: Mapping[str, object]) -> Placement | None:
    """Of a placed job; None for any other, and when its folder, which is private to its user, says nothing."""
    folder = placed.of_job(record)
    state = placed.load_state(folder) if folder else placed.State()
    if not (state.why or state.ask or state.paid_why):
        return None
    there = {**mine.site.remotes, **mine.site.outside}.get(job.outside)
    running_here = job.state == gpu_jobs.State.RUNNING and not job.outside and not job.nowhere
    where = (there.access.title or job.outside) if there else job.outside or ("this machine" if running_here else "no machine yet")
    return Placement(where, state.why, state.ask, state.paid_why)


# -- machines with a slurm ----------------------------------------------------------------------------------------------


def _gb(slurm_mb: int) -> float:
    return slurm_mb / site_config.SLURM_MB_PER_GB


def _label(name: str) -> str:
    """A job's project and name, from the name slurm knows it by (project:class:name)."""
    return ": ".join(dict.fromkeys((jobs_view.project_of(name), name.rsplit(":", 1)[-1])))


def _gpus_label(free: int, gpus: int) -> str:
    if gpus == 1:
        return "GPU free" if free else "GPU in use"
    return f"{free} of {gpus} GPUs free" if free else f"All {gpus} GPUs in use"


def _busy(gpus: int, gpus_free: int, cores_free: int) -> tuple[State, str]:
    if gpus:
        if gpus_free and not cores_free:  # a job needs a core as well as the GPU
            return State.BUSY, "All cores taken"
        return State.FREE if gpus_free else State.BUSY, _gpus_label(gpus_free, gpus)
    return (State.FREE, "Free") if cores_free else (State.BUSY, "In use")


def gpu_name(name: str) -> str:
    """What a machine calls its GPU, without NVIDIA's name, its size and the marks of a trade name."""
    return SIZE.sub("", name.removeprefix("NVIDIA ")).replace("(R)", "").replace("(TM)", "")


def _cards(cards: Sequence[gpu_jobs.Card]) -> dict[str, object]:
    """The fields of a `Machine` that its GPUs' names give."""
    names = Counter(card.name for card in cards)
    first = cards[0]
    alike = len(names) == 1
    return {"gpu": ", ".join(map(gpu_name, names)), "gpu_gb": first.memory_gb if alike else None, "unified": alike and first.memory_gb is None}


def _types(node: site_config.Node) -> str:
    """The node's kinds of GPU as the site file names them."""
    return ", ".join(dict.fromkeys(gpu.type.upper() for gpu in node.gpus))


def _node(node: site_config.Node, row: Mapping[str, int | str] | None, queue: Sequence[gpu_jobs.QueuedJob], mine: machines.Mine,
          measured: Measured) -> Machine:
    terms, target = _terms(mine, node, node.name), measuring.Target(node.name, node)
    spec = measured.spec(target, gpus=bool(node.gpus))
    if row is None:
        return Machine(node.name, terms, State.SILENT, "No answer", note="slurm does not answer for this machine", lent=node.part_time, gpus=len(node.gpus),
                       gpu=_types(node), spec=spec)
    gpus, cores_free = int(row["gpus"]), int(row["cpus"]) - int(row["cpus_used"])
    here = gpu_jobs.cards() if row["here"] and gpus else ()
    kind = _cards(here) if gpus and len(here) == gpus else {
        "gpu": _types(node), "unified": bool(gpus) and mine.site.unified_memory}
    holders = [job for job in queue if job.uses_card and job.active
               and node.name in (gpu_jobs.hostnames(job.node) or [job.node])]
    free, note = gpu_jobs.whole_cards_free(row), ""
    if gpus and not holders:
        reading = gpu_jobs.CardReading.from_fields(node_check.read_comment(row["comment"])) or (gpu_jobs.card_reading() if row["here"] else None)
        if gpu_jobs.card_state(reading, 0) is gpu_jobs.CardState.HELD:
            free, note = 0 if gpus == 1 else free, "a program or a service outside slurm uses the GPU"
    state, label = _busy(gpus, free, cores_free) if gpu_jobs.takes_jobs(row) else (State.CLOSED, "Closed")
    partitions = set(str(row["partitions"]).split(","))
    return Machine(
        node.name, terms, state, label, lent=node.part_time, spec=spec, gpus=gpus, gpus_free=free, cores=int(row["cpus"]), cores_free=cores_free, memory_gb=_gb(int(row["mem_mb"])),
        memory_free_gb=_gb(int(row["mem_mb"]) - int(row["mem_used_mb"])), ours=tuple(Holder(job.job_id, _label(job.name), True) for job in holders),
        waiting=sum(job.state == gpu_jobs.State.PENDING and bool(partitions & set(job.partition.split(","))) for job in queue),
        note=note or (str(row["reason"]).removeprefix(node_check.REASON_PREFIX).strip() or "slurm gives no reason") if state is State.CLOSED else note, **kind)


def _silence(failure: sites_view.Failure | None) -> str:
    return f"No answer since {sites_view.clock(failure.since)}: {failure.why}" if failure else ""


def _old(site: site_config.Site, there: machines.Machine, at: float, now: float) -> bool:
    """Whether what was read then is no news any more: nobody looked since, or the asking died."""
    return now - at > site.tuning.stale_after * sites_view.every_s(site.tuning, there)


def _on_the_way(name: str, good: sites_view.Reading, queue: Sequence[gpu_jobs.QueuedJob]) -> tuple[Holder, ...]:
    """Our jobs with a GPU that were sent there and that its last answer cannot tell of: their files are still being copied, or they were
    handed in after it was asked. Each has a place there, so nothing else of ours is sent to that GPU."""
    found = []
    for job, folder in slurm_job.submissions(queue, name):
        try:
            opened = files.spells(folder)[1] if folder else []
        except (OSError, ValueError, TypeError, KeyError):  # its own driver tells of a damaged record
            continue
        if any(not one.ended and one.accelerator != lenders.CORES and (not one.begun or one.begun > good.at) for one in opened):
            found.append(Holder(job.job_id, _label(job.name), True))
    return tuple(found)


def _remote(name: str, there: site_config.Remote, mine: machines.Mine, measured: Measured, now: float) -> Machine:
    view, terms = sites_view.saved(name, sites_view.identity(there)), _terms(mine, there, name)
    good, failure = view.good, view.failure
    silent = _silence(failure)
    spec = measured.spec(measuring.Target(name, there), good.facts if good else None, gpus=not good or bool(good.gpus))
    if not good:
        return Machine(name, terms, State.SILENT if failure else State.UNREAD, "No answer" if failure else "Not read yet", host=there.host, note=silent, spec=spec,
                       read_at=failure.at if failure else None)
    held = [job for job in good.jobs if (job.gpus or job.shards) and job.state in gpu_jobs.ACTIVE_STATES]
    coming = _on_the_way(name, good, measured.queue)
    gpus_free = max(0, good.gpus_free - len(coming))
    state, label = _busy(good.gpus, gpus_free, good.cpus_free)
    if good.all_closed:
        state, label = State.CLOSED, "Closed"
    if _old(mine.site, there, good.at, now):
        state, label = State.OLD, "Being asked"
    if failure:
        state, label = State.SILENT, "No answer"
    return Machine(
        name, terms, state, label, host=there.host, spec=spec, gpus=good.gpus, gpus_free=gpus_free, cores=good.cpus, cores_free=good.cpus_free, memory_gb=_gb(good.mem_mb),
        memory_free_gb=_gb(good.mem_free_mb), ours=(*(Holder(job.job, _label(job.name), False) for job in held), *coming), others=good.gpus_others,
        waiting=good.waiting_others + (mine_waiting := sum(job.state == gpu_jobs.State.PENDING for job in good.jobs)), ours_waiting=mine_waiting,
        note=silent or (f"closed there: {', '.join(good.closed)}" if good.closed else ""), read_at=good.at,
        **(_cards(good.cards) if good.cards else {}))


# -- a machine that calls here --------------------------------------------------------------------------------------------


def _ours(entries: Iterable[book.Entry], opened: Iterable[str], kind: str) -> tuple[Holder, ...]:
    return tuple(Holder(entry.job, entry.project, True) for entry in entries if entry.accelerator == kind and entry.machine in opened)


def _caller(name: str, there: site_config.Outside, mine: machines.Mine, measured: Measured, now: float) -> Machine:
    """A machine whose worker fetches its jobs: what it last said lies here. A job has all of it."""
    kind, away = there.accelerators[0], lenders.away(name, there, now)
    opened, terms = guard.left_open(name, there.access.file), _terms(mine, there, name)
    spec, gpus = measured.spec(measuring.Target(name, there, kind.name)), 0 if kind.runs is site_config.Runs.CPU else kind.count
    state, label = (State.CLOSED, "Away") if away else _busy(gpus, 0 if opened else gpus, 0 if opened else kind.cores)
    return Machine(
        name, terms, state, label, accel=kind.name, spec=spec, gpus=gpus, gpus_free=0 if opened else gpus, gpu=gpu_name(spec.gpu.name) if spec.gpu and not spec.gpu_on else kind.name,
        gpu_gb=kind.memory_gb or None, unified=kind.runs in {site_config.Runs.MPS, site_config.Runs.XPU}, cores=kind.cores, cores_free=0 if opened else kind.cores,
        memory_gb=kind.ram_gb, memory_free_gb=0.0 if opened else kind.ram_gb,
        ours=_ours(book.read(book.path_of(name)).values(), opened, kind.name), note=f"{away}; a job sent there waits for it" if away else "")


# -- accounts at a service ----------------------------------------------------------------------------------------------


def _promised(name: str) -> tuple[float | None, str]:
    try:
        return submission.promised(name), ""
    except Unreadable as error:
        return None, str(error)


def renews(there: site_config.Outside, credit: Credit | None, now: float) -> date | None:
    """The next day the credit renews: as the service says, else from the day of the month its owner gave (`renews_day`)."""
    if credit and credit.refreshes_at:
        return date.fromtimestamp(credit.refreshes_at)
    return there.renewal(date.fromtimestamp(now))


def _spenders(name: str, queue: Sequence[gpu_jobs.QueuedJob], entries: Sequence[book.Entry]) -> tuple[Spender, ...]:
    """Our queued and running jobs that drive a machine of this account, and the placed ones that have used some of its credit."""
    ours = {one.job.job_id: one for one in placed.queued(queue)}
    found = {job.job_id: (job, folder.name if folder else "") for job, folder in slurm_job.submissions(queue, name)}
    for job_id, one in ours.items():
        if name in one.asked.works and (job_id in found or book.used_by(entries, one.asked.id)):
            found[job_id] = (one.job, one.asked.id)
    states = {job_id: one.state for job_id, one in ours.items()}
    return tuple(Spender(Holder(job_id, _label(job.name), True), book.used_by(entries, work), states.get(job_id, placed.State()).why,
                         states.get(job_id, placed.State()).paid_why) for job_id, (job, work) in found.items())


def _lasts_days(credit: Credit | None, entries: Sequence[book.Entry], rate_days: float, now: float) -> float | None:
    """How long what is left lasts at the rate of the last `rate_days`, as `placement.rules.must_ask` counts it."""
    used = sum(book.by_project(entries, now - rate_days * guard.DAY_S).values())
    if credit is None or credit.free or math.isinf(credit.left) or used <= 0:
        return None
    return credit.left / (used / rate_days)


def _open_for_others(name: str) -> list[lent_runs.LentRun]:
    """What is open on the account for people it is lent to. A record that cannot be read is the leak guard's to tell."""
    try:
        return lent_runs.still_open(name)
    except lent_runs.DAMAGED:
        return []


def storage_lines(storages: Iterable[site_config.Storage]) -> tuple[str, ...]:
    """A line for each storage, from this user's own record of it: no call to the service is made."""
    lines = []
    for storage in storages:
        try:
            use = Bucket(storage).use()
        except (Refused, Unreadable, OSError) as error:
            lines.append(f"storage {storage.name}: {error}")
            continue
        lines.append(f"storage {storage.name}: {use.held / site_config.GB:.2f} of {use.hold_max / site_config.GB:g} GB held; this month "
                     f"{use.writes} of {use.writes_max} writes and {use.reads} of {use.reads_max} reads used; costs nothing")
    return tuple(lines)


def account(mine: machines.Mine, name: str, there: site_config.Outside, view: sites_view.View, *, days: float, now: float,
            measured: Measured | None = None) -> Account:
    """The account as `view` (what the service last said) and this user's own book show it."""
    entries, measured = list(book.read(book.path_of(name)).values()), measured or Measured()

    def offer(kind: site_config.Accelerator) -> Offer:
        rate = book.rate(entries, kind.name)
        return Offer(kind.name, kind.runs, kind.memory_gb, kind.cores, kind.ram_gb, kind.rate if rate is None else rate, rate is not None,
                     measured.spec(measuring.Target(name, there, kind.name)),
                     _ours(entries, set(opened) - set(asked), kind.name), kind.count, tuple(run.user for run in others if run.spell.accelerator == kind.name))

    opened, asked, others = guard.left_open(name, there.access.file), guard.not_given(name, there.access.file), _open_for_others(name)
    promised, why = _promised(name)
    good, failure = view.good, view.failure
    rate_days = mine.site.tuning.credit_rate_days
    return Account(
        name, there.kind, _terms(mine, there, name), tuple(map(offer, there.accelerators)), there.max_open, len(opened), there.spend_required,
        book.by_project(entries, now - days * guard.DAY_S), days, good.credit if good else None, renews(there, good.credit if good else None, now),
        balances.last_rise(balances.read(name, there.access.file)), promised, why,
        good.at if good else None, _silence(failure),
        bool(good) and _old(mine.site, there, good.at, now),
        _spenders(name, measured.queue, entries), _lasts_days(good.credit if good else None, entries, rate_days, now), rate_days, len(others), len(asked),
        lapses=there.lapse(date.fromtimestamp(now)))


# -- all of it ----------------------------------------------------------------------------------------------------------


def visible(mine: machines.Mine, user: str) -> Iterator[tuple[str, site_config.Node | machines.Machine]]:
    """Every machine this user may use: those of this slurm, the other slurms, the services."""
    site = mine.site
    named: Iterable[tuple[str, site_config.Node | machines.Machine]] = (
        *((node.name, node) for node in site.nodes), *site.remotes.items(), *site.outside.items())
    return ((name, machine) for name, machine in named if may_use(site, machine, user))


def pool(mine: machines.Mine, user: str, queue: Sequence[gpu_jobs.QueuedJob], *, now: float) -> Pool:
    """What the page shows. A site that only gives back results (no `submit_command`) takes no job, so it is left out."""
    rows, measured = {str(row["name"]): row for row in gpu_jobs.node_capacity() or []}, Measured.of(mine, user, queue)
    found: list[Machine] = []
    accounts: list[Account] = []
    for name, machine in visible(mine, user):
        if isinstance(machine, site_config.Node):
            found.append(_node(machine, rows.get(name), queue, mine, measured))
        elif _calls_here(machine):
            found.append(_caller(name, machine, mine, measured, now))
        elif isinstance(machine, site_config.Outside):
            view = sites_view.saved(name, sites_view.identity(machine))
            accounts.append(account(mine, name, machine, view, days=mine.site.tuning.credit_use_days, now=now, measured=measured))
        elif machine.submit_command:
            found.append(_remote(name, machine, mine, measured, now))
    return Pool(tuple(found), tuple(accounts), mine.problems, mine.site.tuning.ends_warn_days, storage_lines(mine.site.storages.values()))
