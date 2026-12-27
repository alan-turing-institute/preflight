"""What the jobs page and `status.py` show about a job: plain-language reasons, chains, efficiency, history, use.

Design: `plan notes` section 3.4. Pure functions over what slurm
printed (`squeue --json`, `sacct --json`) and the records `gpu_jobs` reads; every slurm call goes through a `runner`
argument so a test feeds recorded text. Nothing here writes, escalates or guesses a runtime.

Stdlib only: the OOD app and the system `python3` tools import it.
"""

from __future__ import annotations

import json
import os
import re
import stat
import subprocess
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum

import card_room
import gpu_jobs
import levels
import pauses
import site_config
from gpu_jobs import Event, EventAction, QueuedJob, Reason, State, fast_cores_held

#: Runs a command line and returns what it printed; "" when slurm does not answer.
Runner = Callable[[list[str]], str]

OTHER_PROJECT = "(other)"
SECONDS_PER_HOUR = 3600
MAX_CHAIN_DEPTH = 100  # the walk and the page's recursion over it stay far from Python's recursion limit
CLASS_AND_NAME = 2  # fields after the project in `P:class:name`
NO_PERMISSION = "no permission to read this log"
NO_LOG = "no log yet"
#: How much of a log is read, from its end.
LOG_END_BYTES = 2**18
#: slurm's [DD-[HH:]]MM:SS[.mmm] (sacct(1), TotalCPU).
_CPU_TIME = re.compile(r"(?:(?:(\d+)-)?(\d+):)?(\d+):(\d+(?:\.\d+)?)")
#: What the wrapper writes first of each run of a job; several jobs may be told to write to one file.
_RUN_BEGINS = re.compile(r"^\[job\] (\d+) leg \d+:")
ERROR_LINE = re.compile(r"(?i)(?:error|exception|traceback|warning|\bkilled|\bout of memory|\boom)\b")  # "TypeError" too

_NEVER = 2**32 - 2  # sacct's start time for a job that never started


def requested_mem_mb(job: QueuedJob | None, record: Mapping[str, object]) -> int | None:
    """The memory a job holds or waits for, in MB (0: the whole node): slurm's request as it stands, so a later
    `scontrol update MinMemoryNode=` shows; else the `--mem` submit.py recorded. None when neither says."""
    if job is not None and job.mem_mb is not None:
        return job.mem_mb
    return gpu_jobs.mem_mb_or_none(str(record["mem"])) if record.get("mem") else None


def memory_text(mb: int) -> str:
    """A slurm memory request (MB of 2^20 bytes; 0 is slurm's "all of the node's memory") in decimal GB."""
    return "all of the box's" if mb == 0 else f"{mb * 1024**2 / gpu_jobs.GB:.1f} GB"


# -- room: what a job needs, what each node has free, and who holds the rest (D48 Part A) ---------------------------

#: Running jobs named per resource a waiting job lacks, largest first (the agent's idle findings and the room text).
HOLDERS_NAMED = 3
#: Partitions whose `resume` jobs are requeued without losing work; a `cpu` (restart) job is never moved.
MOVABLE_PARTITIONS = frozenset({gpu_jobs.Partition.NORMAL, gpu_jobs.Partition.CPU_FILL, gpu_jobs.Partition.PART_TIME})
SECONDS_PER_MINUTE = 60


@dataclass
class Holder:
    """A running job holding what a waiting job lacks. The agent keeps its findings' holders with `dataclasses.asdict`."""

    job: str
    project: str
    amount: str  # with its unit: "24.0 GB", "8 cores", "1 GPU"
    job_class: str
    movable: bool  # a resume job in a partition whose jobs are requeued without losing work
    running_s: int = 0  # how long it has run; 0 when not known
    leaves: bool = False  # the agent puts it back in the line for a job of a higher level (D103)
    slurm_moves_it: bool | None = None  # slurm pre-empts it for the waiting job; None when not judged

    @property
    def text(self) -> str:
        return (f"#{self.job} {self.project} holds {self.amount} "
                f"({self.job_class}, {'can be moved' if self.movable else 'cannot be moved'})")


def holder(job: QueuedJob, amount: str, now: float = 0.0, tiers: Mapping[str, gpu_jobs.PartitionTier] | None = None,
           for_partitions: str = "", *, leaves: bool = False) -> Holder:
    """`job` as a holder of `amount`. With `tiers`: whether slurm pre-empts it for a job waiting in `for_partitions`
    (its partition requeues and one of those partitions has a higher `PriorityTier`)."""
    cls = job.job_class
    movable = cls is gpu_jobs.JobClass.RESUME and job.partition in MOVABLE_PARTITIONS
    running = max(0, int(now - job.start)) if now and job.start else 0
    moves = None
    if tiers is not None:
        own = tiers.get(job.partition)
        moves = bool(own and own.requeues and any(p in tiers and tiers[p].tier > own.tier for p in for_partitions.split(",")))
    return Holder(job.job_id, project_of(job.name), amount, cls.value if cls else "unknown class", movable, running, leaves, moves)


def counted(number: int, noun: str) -> str:
    """'1 job', '3 jobs'."""
    return f"{number:,} {noun}{'' if number == 1 else 's'}"


def pauses_for(job: QueuedJob, site: site_config.Site) -> str:
    """For `status.py` and the jobs page: "pauses for higher-level jobs" (or "... or priority jobs" when a priority floor
    lies above it) for a running CPU-only job the agent may pause on a site with `pause_lower_levels` (D59), and "goes back in
    the line for ..." for a GPU job it may requeue (D103), so a full
    machine does not read as taken; "" for any other job. Judged on the level the job asked for, which the page shows,
    never on its user's floor: the marks then name no priority user (whose own job may read as giving way when its
    floor keeps it)."""
    leaves = card_room.may_leave(job, job.level)
    if (not site.pause_lower_levels or job.state != State.RUNNING or (job.uses_card and not leaves)
            or not (leaves or job.partition in gpu_jobs.PAUSABLE_PARTITIONS) or job.node not in {"", *(node.name for node in site.full_nodes)}):
        return ""
    if not any(levels.above(other, job.level) for other in levels.Level):
        return ""  # nothing ranks above it
    above = any(levels.above(floor, job.level) for floor in site.priority_users.values())
    return f"{'goes back in the line' if leaves else 'pauses'} for higher-level{' or priority' if above else ''} jobs"


def free_fast_cores(queue: Iterable[QueuedJob], node: site_config.Node) -> int:
    """The fast cores (D46) of `node` no job on cores holds: what a job bound to them can start on."""
    return node.fast_cores - sum(fast_cores_held(job, node) for job in queue if job.state in gpu_jobs.ON_CORES)


class Lack(StrEnum):
    """What a job needs that a node has too little of now, in the order the room text names them."""

    MEMORY = "memory"
    CORES = "cores"
    PARTITION_CORES = "cores under the partition's cap"
    FAST_CORES = "fast cores"
    GPUS = "GPUs"
    SHARDS = "shards"

    @property
    def unit(self) -> str:
        """What an amount of it is counted in."""
        return "cores" if self is Lack.PARTITION_CORES else self.value


@dataclass(frozen=True)
class Need:
    """What one job asks for."""

    mem_mb: int | None  # slurm MB; 0 = the whole node; None = unknown (slurm applies its default)
    cpus: int
    gpus: int = 0
    shards: int = 0
    fast: bool = False  # bound to the fast cores (D46)
    partitions: str = ""  # comma-separated, as a job's partition field reads
    excluded: frozenset[str] = frozenset()  # nodes barred with --exclude (D25 A9)

    @classmethod
    def of_job(cls, job: QueuedJob, record: Mapping[str, object]) -> Need:
        """A queued job's need from slurm's live request (its record only where slurm gives no memory)."""
        names = gpu_jobs.hostnames(job.excluded)
        return cls(requested_mem_mb(job, record), job.cpus, job.gpus, job.shards, job.bound, job.partition,
                   frozenset(names if names is not None else [job.excluded]))


@dataclass(frozen=True)
class NodeRoom:
    """One node's room for a `Need`: what it has free now, what the need lacks there, and who holds it."""

    node: str
    jobs_mb: int  # what slurm may give jobs on the node (RealMemory less MemSpecLimit)
    free_mb: int
    cpus: int
    free_cpus: int
    free_gpus: int
    free_shards: int
    free_fast: int | None  # only for a bound need on a node with fast_cpus
    free_partition_cores: int | None  # only for a need in one partition with a core cap
    lacks: tuple[Lack, ...]  # empty: the figures show room on this node
    holders: tuple[Holder, ...]


def _caps(site: site_config.Site) -> dict[str, int]:
    """The partitions with a per-node core cap (slurm's MaxCPUsPerNode) and the cap, from the site file."""
    caps = {gpu_jobs.Partition.CPU.value: site.cpu_job_cap}
    if site.service is not None:
        caps[gpu_jobs.Partition.SERVICE.value] = site.service.cores
    return {partition: cap for partition, cap in caps.items() if cap}


def room(need: Need, queue: Mapping[str, QueuedJob], rows: list[dict[str, int | str]], site: site_config.Site,
         tiers: Mapping[str, gpu_jobs.PartitionTier] | None = None, now: float = 0.0) -> list[NodeRoom]:
    """The room for `need` on each node that can start a job in one of its partitions (`starts_jobs_in`; a down,
    draining, excluded or other-partition node is none), never summed: a job needs one node with room.

    Free memory and cores are slurm's own (`node_capacity` rows: AllocMem, CPUAlloc, MemSpecLimit already taken off), so
    a suspended job's memory counts as held and its cores do not (D20). A card in shards is not free for a whole-card job
    (`gpu_jobs.whole_cards_free`), and a whole-card job's card has no shards to give. Holders are the active jobs on the node holding the first
    resource the need lacks, largest first; a whole-box job (`--mem 0`) holds the node's jobs memory."""
    wanted = [p for p in need.partitions.split(",") if p]
    capped = _caps(site).get(wanted[0]) if len(wanted) == 1 else None
    nodes = {node.name: node for node in site.nodes}
    active = [job for job in queue.values() if job.active]
    placed = {job.job_id: set(gpu_jobs.hostnames(job.node) or [job.node]) for job in active}
    out = []
    for row in rows:
        name = str(row["name"])
        if name in need.excluded or not any(gpu_jobs.starts_jobs_in(row, p) for p in wanted):
            continue
        here = [job for job in active if name in placed[job.job_id]]
        on_cores = [job for job in here if job.state in gpu_jobs.ON_CORES]
        jobs_mb, gpus, shards = int(row["mem_mb"]), int(row["gpus"]), int(row["shards"])
        per_card = shards // gpus if gpus else 0
        free_mb = max(0, jobs_mb - int(row["mem_used_mb"]))
        free_cpus = int(row["cpus"]) - int(row["cpus_used"])
        free_gpus = gpu_jobs.whole_cards_free(row)
        free_shards = shards - int(row["shards_used"]) - int(row["gpus_used"]) * per_card
        node = nodes.get(name)
        free_fast = free_fast_cores(on_cores, node) if need.fast and node is not None and node.fast_cpus else None
        free_capped = None if capped is None else capped - sum(job.cpus for job in on_cores if job.partition == wanted[0])
        need_mb = _on_node(need.mem_mb, jobs_mb)
        lacks = tuple(lack for lack, short in (
            (Lack.MEMORY, need_mb is not None and need_mb > free_mb),
            (Lack.CORES, need.cpus > free_cpus),
            (Lack.PARTITION_CORES, free_capped is not None and need.cpus > free_capped),
            (Lack.FAST_CORES, free_fast is not None and need.cpus > free_fast),
            (Lack.GPUS, need.gpus > free_gpus),
            (Lack.SHARDS, need.shards > free_shards),
        ) if short)
        holders: tuple[Holder, ...] = ()
        if lacks:
            held = [(amount, text, job) for job in here
                    for amount, text in [_held(job, lacks[0], jobs_mb, per_card, node, wanted)] if amount > 0]
            holders = tuple(holder(job, text, now, tiers, need.partitions, leaves=(need.gpus or need.shards) > 0 and site.pause_lower_levels and card_room.may_leave(job, job.level))
                            for _, text, job in sorted(held, key=lambda h: -h[0])[:HOLDERS_NAMED])
        out.append(NodeRoom(name, jobs_mb, free_mb, int(row["cpus"]), free_cpus, free_gpus, free_shards, free_fast,
                            free_capped, lacks, holders))
    return out


def in_the_way(job: QueuedJob, *, gpu: bool, short: bool = False, whole_box: bool = False) -> bool:
    """`job` stands in the way of an urgent job that wants a GPU (`gpu`), more memory or cores than are free (`short`), or everything (`whole_box`)."""
    wanted = whole_box or short or (gpu and job.uses_card)
    if not wanted or not (job.active or job.partition == gpu_jobs.Partition.URGENT):
        return False
    if job.outside and not whole_box:
        return False  # it drives a machine elsewhere, which would be given back unwatched; here it holds next to nothing
    return job.partition != gpu_jobs.Partition.PART_TIME  # on another machine: it holds none of the cores, memory or card wanted here


Rooms = Callable[[Need], list[NodeRoom]]


def rooms_now(queue: Mapping[str, QueuedJob], site: site_config.Site) -> Rooms | None:
    """`room` over slurm's node figures and partition tiers read once now, for any number of needs; None when slurm
    does not answer."""
    rows = gpu_jobs.node_capacity()
    if rows is None:
        return None
    tiers, now = gpu_jobs.partition_tiers(), time.time()
    return lambda need: room(need, queue, rows, site, tiers, now)


def _on_node(mb: int | None, jobs_mb: int) -> int | None:
    """A memory request on a node: the whole box (0) is the node's jobs memory."""
    return jobs_mb if mb == 0 else mb


def _count(n: int, unit: str) -> str:
    return f"{n} {unit}" if n != 1 or not unit.endswith("s") else f"1 {unit[:-1]}"


def _held(job: QueuedJob, lack: Lack, jobs_mb: int, per_card: int, node: site_config.Node | None,
          wanted: list[str]) -> tuple[int, str]:
    """How much of `lack` `job` holds on the node, as (amount to order by, text with its unit); (0, "") for none."""
    if lack is Lack.MEMORY:
        mb = _on_node(job.mem_mb, jobs_mb) or 0
        return mb, memory_text(mb)
    if lack in {Lack.CORES, Lack.PARTITION_CORES}:
        holds = job.state in gpu_jobs.ON_CORES and (lack is Lack.CORES or job.partition == wanted[0])
        return (job.cpus, _count(job.cpus, lack.unit)) if holds else (0, "")
    if lack is Lack.FAST_CORES:
        n = fast_cores_held(job, node) if node is not None and job.state in gpu_jobs.ON_CORES else 0
        return n, _count(n, lack.unit)
    if job.gpus:  # GPUs or shards: a whole card blocks either
        return job.gpus * max(per_card, 1), _count(job.gpus, Lack.GPUS.unit)
    return job.shards, _count(job.shards, Lack.SHARDS.unit)


def _lacking(need: Need, r: NodeRoom, lack: Lack) -> str:
    """How much of `lack` the need is short of on the node, with its unit."""
    if lack is Lack.MEMORY:
        return f"{memory_text((_on_node(need.mem_mb, r.jobs_mb) or 0) - r.free_mb)} memory"
    short = {Lack.CORES: need.cpus - r.free_cpus, Lack.PARTITION_CORES: need.cpus - (r.free_partition_cores or 0),
             Lack.FAST_CORES: need.cpus - (r.free_fast or 0), Lack.GPUS: need.gpus - r.free_gpus,
             Lack.SHARDS: need.shards - r.free_shards}[lack]
    return _count(short, lack.unit) + (" under the partition's cap" if lack is Lack.PARTITION_CORES else "")


def _holder_text(h: Holder) -> str:
    parts = [h.job_class]
    if h.running_s:
        hours, minutes = divmod(h.running_s // SECONDS_PER_MINUTE, SECONDS_PER_MINUTE)
        parts.append(f"running {hours} h {minutes} min" if hours else f"running {minutes} min")
    if h.leaves and not h.slurm_moves_it:
        parts.append("goes back in the line for a higher level")
    elif h.slurm_moves_it is not None:
        parts.append("slurm pre-empts it for this job" if h.slurm_moves_it else "only its owner or an admin can move it")
    return f"#{h.job} {h.project} {h.amount} ({', '.join(parts)})"


def room_text(rooms: list[NodeRoom], need: Need, *, queued: bool) -> list[str]:
    """One plain sentence per node for `room`'s answer, decimal GB. `queued`: the job is already waiting in slurm (when
    the figures show room, slurm waits for a limit they do not show); otherwise it is about to be submitted."""
    if not rooms:
        return [f"no node in {need.partitions or 'its partitions'} can take it now (down, draining or excluded)"]
    default = " (its memory is slurm's default, not counted here)" if need.mem_mb is None else ""
    out = []
    for r in rooms:
        if not r.lacks:
            out.append((f"the figures show room on {r.node}, yet slurm has not started it: it waits for a limit they "
                        "do not show" if queued else f"fits now on {r.node}") + default)
            continue
        lacking = " and ".join(_lacking(need, r, lack) for lack in r.lacks)
        held = ", ".join(_holder_text(h) for h in r.holders) or "no running job"
        out.append(f"{r.node}: {memory_text(r.free_mb) if r.free_mb else '0 GB'} of {memory_text(r.jobs_mb)} and "
                   f"{r.free_cpus} of {r.cpus} cores free; it lacks {lacking}, held by {held}{default}")
    return out


_PAUSE_ACTIONS = {EventAction.PAUSE, EventAction.URGENT_HOLD}
_HOLD_ACTIONS = _PAUSE_ACTIONS | {EventAction.RESUME, EventAction.RELEASE}  # the newest says whether a hold is urgent's
#: How the agent holds a job for the pause rule (D59): held, or requeued and held (`scontrol requeuehold`).
_ROOM_HOLDS = frozenset({gpu_jobs.GaveWay.HELD, gpu_jobs.GaveWay.REQUEUED})


def _held_for_room(event: Event) -> bool:
    """An agent-written `gave_way` event that holds the job (anyone else's is a forgery: `is_agent_notice`)."""
    return (gpu_jobs.is_agent_notice(event, frozenset({EventAction.GAVE_WAY}))
            and event.fields.get("how") in _ROOM_HOLDS)


def pause_in_force(job_id: str, events: Iterable[Event]) -> Event | None:
    """The pause that holds the job now; None when the newest hold or release is not one (one released since is not this hold)."""
    since = [e for e in events if e.job == job_id and e.action in _HOLD_ACTIONS]
    return since[-1] if since and since[-1].action in _PAUSE_ACTIONS else None


def run_there(job: QueuedJob, events: Iterable[Event]) -> gpu_jobs.RunThere | None:
    """The run of a job on another machine, as the job told of it when it last held itself; None for any other job, once somebody paused it, and once
    it was let go for more than a look (the agent's release says so): the run has then ended, or is about to. The folder of the events is
    open to everybody: only pauses by the job's own user or an admin count."""
    if not job.outside:
        return None

    def counts(event: Event) -> bool:
        if event.job != job.job_id:
            return False
        if event.action == EventAction.RELEASE:
            return event.actor in {gpu_jobs.SLURM_USER, "root"}
        return event.action in _PAUSE_ACTIONS and (event.actor == job.user or pauses.is_admin(event.actor, gpu_jobs.load_site()))

    newest = max(filter(counts, events), key=lambda event: event.at, default=None)
    return gpu_jobs.RunThere.parse(newest.fields.get(gpu_jobs.RUN)) if newest and newest.actor == job.user else None


def own_wait(job: QueuedJob, events: Iterable[Event]) -> tuple[pauses.PauseEnd, str] | None:
    """When a job that holds itself tries again by itself, and why it waits; None when somebody paused it, or nothing holds it."""
    held = pause_in_force(job.job_id, events) if job.reason in {Reason.HELD_USER, Reason.HELD_REQUEUE} else None
    end = pauses.PauseEnd.parse(held.fields.get("until")) if held and held.actor == job.user else None
    return (end, str(held.fields.get("reason") or "")) if held and end and end.own else None


def room_hold(job_id: str, events: Iterable[Event]) -> Event | None:
    """The agent's hold that keeps room for a higher job, while that is the job's newest hold, release or resume."""
    held = [e for e in events if e.job == job_id and (e.action in _HOLD_ACTIONS or _held_for_room(e))]
    return held[-1] if held and _held_for_room(held[-1]) else None


def urgent_hold(job_id: str, events: Iterable[Event]) -> Event | None:
    """The hold urgent work put on a job, while that is its newest hold, release or resume (a hold that keeps room for a
    higher job counts as one)."""
    held = [e for e in events if e.job == job_id and (e.action in _HOLD_ACTIONS or _held_for_room(e))]
    return held[-1] if held and held[-1].action == EventAction.URGENT_HOLD else None


@dataclass(frozen=True)
class ChainNode:
    """A job with the jobs it waits for (`before`) or that wait for it (`after`); only one side is filled per node."""

    job_id: str
    name: str = ""
    state: str = ""
    before: tuple[ChainNode, ...] = ()
    after: tuple[ChainNode, ...] = ()


@dataclass(frozen=True)
class Efficiency:
    """Asked against used. None means slurm or the job's record does not say."""

    job_id: str
    req_mem_bytes: int | None
    peak_cpu_mem_bytes: int | None
    peak_gpu_mib: float | None
    cpu_use: float | None  # TotalCPU / (Elapsed * NCPUS), 0..1 and above when threads oversubscribe


@dataclass(frozen=True)
class HistoryRow:
    job_id: str
    name: str
    project: str
    user: str
    partition: str
    state: str  # first word: "CANCELLED by 1000" is CANCELLED
    exit_code: str
    submit: datetime | None
    start: datetime | None
    end: datetime | None
    elapsed_s: int
    gpus: int
    req_mem_bytes: int | None
    max_rss_bytes: int | None = None
    node: str = ""  # where it ran (sacct's `nodes`); "" if it never started
    avg_rss_bytes: int | None = None  # average memory over its steps' samples (sacct's AveRSS)
    cpus: int | None = None  # cores it was given
    cpu_s: float | None = None  # CPU seconds it used (sacct's TotalCPU)
    level: str = ""  # slurm's QOS: its place in the line


def run_command(argv: list[str]) -> str:
    """The default runner: stdout, or "" if the command is missing, slow or fails."""
    try:
        done = subprocess.run(argv, capture_output=True, text=True, timeout=60, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return ""
    return done.stdout if done.returncode == 0 else ""


def project_of(job_name: str) -> str:
    """The first field of a `P:class:name` job name; anything else is `(other)`."""
    project, *rest = job_name.split(":", 2)
    return project if project and len(rest) == CLASS_AND_NAME else OTHER_PROJECT


def _when(ns: int) -> str:
    return datetime.fromtimestamp(ns / 1e9, tz=UTC).strftime("%Y-%m-%d %H:%M UTC")


def _describe(job_id: str, queue: Mapping[str, QueuedJob], records: Mapping[str, Mapping[str, object]]) -> str:
    known = queue.get(job_id)
    name = known.name if known else str(records.get(job_id, {}).get("name") or "")
    return f"job {job_id} ({name})" if name else f"job {job_id}"


def _queued_ahead(job: QueuedJob, queue: Mapping[str, QueuedJob]) -> int:
    """Waiting jobs that start before this one: higher priority, or equal priority and submitted earlier."""
    def key(other: QueuedJob) -> tuple[int, int]:
        return other.priority, -int(other.job_id) if other.job_id.isdigit() else 0

    return sum(
        1
        for other in queue.values()
        if other.job_id != job.job_id
        and other.waiting
        and other.reason != Reason.DEPENDENCY
        and key(other) > key(job)
    )


def waiting_reason(
    job: QueuedJob,
    queue: Mapping[str, QueuedJob],
    records: Mapping[str, Mapping[str, object]],
    events: Sequence[Event],
    rooms: Callable[[Need], list[NodeRoom]] | None = None,
) -> str:
    """A plain sentence for why a queued job is not running, "" when nothing holds it. With `rooms` (the caller's
    `room` over slurm's node figures), a job waiting for resources gets the per-node explanation of `room_text`."""
    reason = job.reason
    if reason in {Reason.NONE, ""}:
        return ""
    if job.state == State.PENDING and (run := run_there(job, events)):
        there = f"its run works on that machine by itself since {_when(int(run.since * 1e9))}" if run.works else "its run waits on that machine and goes on there by itself"
        end = pauses.PauseEnd.parse(paused.fields.get("until")) if job.held and (paused := pause_in_force(job.job_id, events)) else None
        looks = f"looks at it {end.text()}, or sooner when it ends" if end else "is about to look at it"
        return f"{there}; the job here keeps no core meanwhile and {looks}"
    if reason == Reason.DEPENDENCY:
        waits = " and ".join(_describe(dep, queue, records) for dep in job.depends_on)
        begins = job.dependency.startswith("after:")  # it keeps its turn: the first in line for the card goes before it
        return f"waits for {waits} to {'start' if begins else 'finish'}" if waits else "waits for a job it depends on"
    if reason in {Reason.HELD_REQUEUE, Reason.HELD_ADMIN} and (room_kept := room_hold(job.job_id, events)):
        return (f"held since {_when(room_kept.at)} so a job that ranks above it keeps the room made for it (levels pause "
                "lower CPU jobs); released automatically")
    if wait := own_wait(job, events):
        return f"tries again {wait[0].text()}" + (f"; {wait[1]}" if wait[1] else "")
    if reason in {Reason.HELD_USER, Reason.HELD_REQUEUE}:
        paused = pause_in_force(job.job_id, events)
        by = f" by {paused.actor} at {_when(paused.at)}" if paused else ""
        until = paused.fields.get("until") if paused else None
        end = pauses.PauseEnd.parse(until)
        if end is None:
            return f"paused{by}; resume: resume.py {job.job_id}"
        if end.open_ended:
            return f"paused{by} with no end set ({paused.fields.get('reason')}); resume: resume.py {job.job_id}"
        return f"paused{by}; starts again by itself {end.text()}; sooner: resume.py {job.job_id}"
    if reason == Reason.HELD_ADMIN:
        hold = urgent_hold(job.job_id, events)
        if hold is not None:
            urgent = str(hold.fields.get("urgent") or "").split(": ", 1)[0]  # older holds also carry its description
            work = f" ({urgent})" if urgent else ""
            return (f"held since {_when(hold.at)} until the jobs that urgent work{work} pushed out have started again; "
                    "released automatically")
        return "held by an admin (requeue limit or admin hold)"
    if reason == Reason.RESOURCES and rooms is not None:
        need = Need.of_job(job, records.get(job.job_id, {}))
        return "; ".join(room_text(rooms(need), need, queued=True))
    if reason == Reason.RESOURCES:
        needs = [counted(job.gpus, "GPU")] if job.gpus else []
        mb = requested_mem_mb(job, records.get(job.job_id, {}))
        if mb is not None:  # --mem=0 is slurm's "all of the node's memory"
            needs.append(f"{memory_text(mb)} memory")
        return f"waiting for {' / '.join(needs)} to free" if needs else "waiting for resources to free"
    if reason == Reason.PRIORITY:
        return f"queued behind {counted(_queued_ahead(job, queue), 'job')}"
    if reason == Reason.BEGIN_TIME:
        return "back in the queue; slurm offers it again in a moment"
    if reason in {Reason.PARTITION_CONFIG, Reason.ACCOUNT_NOT_ALLOWED}:
        return f"not allowed in partition {job.partition}"
    return f"slurm reason: {reason}"


def chain(
    job_id: str, queue: Mapping[str, QueuedJob], records: Mapping[str, Mapping[str, object]]
) -> ChainNode:
    """Upstream jobs (from squeue's dependency, else the record's `after`) and downstream (records' `after`)."""

    def after_of(other: str) -> tuple[str, ...]:
        recorded = records.get(other, {}).get("after")
        return tuple(str(item) for item in recorded) if isinstance(recorded, list) else ()

    def upstream_ids(other: str) -> tuple[str, ...]:
        queued = queue.get(other)
        return queued.depends_on if queued and queued.depends_on else after_of(other)

    def downstream_ids(other: str) -> tuple[str, ...]:
        ids = {j.job_id for j in queue.values() if other in j.depends_on}
        ids |= {j for j in records if other in after_of(j)}
        return tuple(sorted(ids, key=lambda i: (len(i), i)))

    def node(
        other: str, ids_of: Callable[[str], tuple[str, ...]], seen: set[str], depth: int = 0, *, up: bool
    ) -> ChainNode:
        seen.add(other)  # shared by the whole walk: a job shows once, so cycles and diamonds stay small
        queued = queue.get(other)
        name = queued.name if queued else str(records.get(other, {}).get("name") or "")
        links = (
            tuple(node(i, ids_of, seen, depth + 1, up=up) for i in ids_of(other) if i not in seen)
            if depth < MAX_CHAIN_DEPTH
            else ()
        )
        return ChainNode(other, name, queued.state if queued else "", links if up else (), () if up else links)

    root = node(job_id, upstream_ids, set(), up=True)
    below = node(job_id, downstream_ids, set(), up=False)
    return ChainNode(root.job_id, root.name, root.state, root.before, below.after)


def _field(record: object, *path: str) -> object:
    """`record[path[0]][path[1]]...`, None when any step is missing or not a mapping."""
    for key in path:
        record = record.get(key) if isinstance(record, dict) else None
    return record


def _tres_count(tres: object, kind: str, name: str = "") -> int | None:
    """The count of the first `{type, name, count}` entry of kind (and name, `gpu:a100` counting as `gpu`)."""
    for entry in tres if isinstance(tres, list) else ():
        if _field(entry, "type") == kind and str(_field(entry, "name")).split(":")[0] == name:
            count = _field(entry, "count")
            return count if isinstance(count, int) else None
    return None


def _tres(tres: object) -> dict[tuple[str, str], int]:
    """A TRES list as (type, name) -> count, the first entry of each counting, as in `_tres_count`."""
    entries = tres if isinstance(tres, list) else []
    keys = [(str(_field(e, "type")), str(_field(e, "name") or "").split(":")[0]) for e in entries]
    return {key: _tres_count(tres, *key) for key in keys if _tres_count(tres, *key) is not None}


def held(job: Mapping[str, object]) -> dict[tuple[str, str], int]:
    """What one leg held, by (type, name): the allocated TRES. Those of a job that had ended when slurmctld started without its accounting
    may lack the node and the GPU (`install/templates/slurm/20-after-accounting.conf`); where they name no node, the requested ones fill
    in what they lack. A job that never ran held only what they say."""
    allocated = _tres(_field(job, "tres", "allocated"))
    if not allocated or ("node", "") in allocated or str(job.get("nodes") or "") == NO_NODE:
        return allocated
    return {**_tres(_field(job, "tres", "requested")), **allocated}


def _time(epoch: object) -> datetime | None:
    """Slurm's epoch seconds as the local time its text output printed; 0 and the never-started marker are None."""
    return datetime.fromtimestamp(epoch) if isinstance(epoch, int) and 0 < epoch < _NEVER else None  # noqa: DTZ006 - local, as sacct printed


def sacct(runner: Runner, *selection: str) -> list[dict[str, object]]:
    """The job records of `sacct --json -a <selection>`, steps nested in each; [] when slurm does not answer."""
    return _accounted(runner, *selection) or []


def _accounted(runner: Runner, *selection: str) -> list[dict[str, object]] | None:
    """`sacct`'s records; None when slurm does not answer.

    JSON, not `-P` text: a job name may hold `|` and newlines, which in text shift columns or forge rows.
    """
    try:
        jobs = json.loads(runner(["sacct", "--json", "-a", *selection]))["jobs"]
    except (ValueError, KeyError, TypeError):
        return None
    return [job for job in jobs if isinstance(job, dict)] if isinstance(jobs, list) else None


def _peak_rss(job: Mapping[str, object]) -> int | None:
    """Largest max-RSS (bytes) over the job's steps; None when no step reports one."""
    steps = job.get("steps")
    peaks = [_tres_count(_field(step, "tres", "requested", "max"), "mem") for step in steps or () if isinstance(step, dict)]
    return max((peak for peak in peaks if peak), default=None)


def _avg_rss(job: Mapping[str, object]) -> int | None:
    """Largest average-RSS (bytes) over the job's steps; None when no step reports one."""
    steps = job.get("steps")
    means = [_tres_count(_field(step, "tres", "requested", "average"), "mem") for step in steps or () if isinstance(step, dict)]
    return max((mean for mean in means if mean), default=None)


def _mib(mebibytes: int | None) -> int | None:
    return mebibytes * 1024**2 if mebibytes else None


#: What sacct gives as the node list of a job that never ran; it is no node, so nothing is shown for it.
NO_NODE = "None assigned"


def _row(job: Mapping[str, object]) -> HistoryRow:
    name = str(job.get("name", ""))
    states = _field(job, "state", "current")
    elapsed = _field(job, "time", "elapsed")
    had = held(job)
    return HistoryRow(
        job_id=str(job.get("job_id", "")),
        name=name,
        project=project_of(name),
        user=str(job.get("user", "")),
        partition=str(job.get("partition", "")),
        state=str(states[0]) if isinstance(states, list) and states else "UNKNOWN",
        exit_code=f"{_field(job, 'exit_code', 'return_code', 'number') or 0}:"
        f"{_field(job, 'exit_code', 'signal', 'id', 'number') or 0}",
        submit=_time(_field(job, "time", "submission")),
        start=_time(_field(job, "time", "start")),
        end=_time(_field(job, "time", "end")),
        elapsed_s=elapsed if isinstance(elapsed, int) else 0,
        gpus=had.get(("gres", "gpu"), 0),
        req_mem_bytes=_mib(_tres_count(_field(job, "tres", "requested"), "mem")),
        max_rss_bytes=_peak_rss(job),
        node="" if str(job.get("nodes") or "") == NO_NODE else str(job.get("nodes") or ""),
        avg_rss_bytes=_avg_rss(job),
        cpus=had.get(("cpu", "")),
        cpu_s=_cpu_seconds(job),
        level=str(job.get("qos") or ""),
    )


def suspended(job: Mapping[str, object]) -> bool:
    states = _field(job, "state", "current")
    return isinstance(states, list) and State.SUSPENDED in states


def spent_s(job: Mapping[str, object], known: Mapping[tuple[str, str], float] | None = None) -> float | None:
    """The processor time a run used, None while it goes on or is suspended: slurm fills it in at the end. `known`: `cpu_times`, for a record without steps."""
    start = _time(_field(job, "time", "start"))
    if not _time(_field(job, "time", "end")):
        return None
    return (known or {}).get((str(job.get("job_id")), start.isoformat() if start else ""), _cpu_seconds(job))


def cpu_times(runner: Runner, *selection: str) -> dict[tuple[str, str], float]:
    """The processor seconds of each run, by job and start. Text: no field in it is anybody's to write, and it is a hundredth of the JSON."""
    found = {}
    for line in runner(["sacct", "-a", "-n", "-P", "-o", "JobIDRaw,Start,TotalCPU", *selection]).splitlines():
        job, _, rest = line.partition("|")
        start, _, spent = rest.partition("|")
        clock = _CPU_TIME.fullmatch(spent)
        if job.isdigit() and clock:
            days, hours, minutes, seconds = (float(part or 0) for part in clock.groups())
            found[job, start] = ((days * 24 + hours) * 60 + minutes) * 60 + seconds
    return found


def _cpu_seconds(job: Mapping[str, object]) -> float | None:
    seconds, micros = _field(job, "time", "total", "seconds"), _field(job, "time", "total", "microseconds")
    return seconds + (micros if isinstance(micros, int) else 0) / 1e6 if isinstance(seconds, int) else None


def first_job(runner: Runner = run_command) -> float | None:
    """When the oldest job slurm has a record of was sent, None without any: before that nothing was recorded."""
    # an ISO time, so the least is the first; slurm itself is of 2002
    sent = [line for line in runner(["sacct", "-X", "-n", "-P", "-a", "-S", "2002-01-01", "-o", "Submit"]).split() if line[:1].isdigit()]
    return datetime.fromisoformat(min(sent)).timestamp() if sent else None


def finished_job(job_id: str, runner: Runner = run_command) -> HistoryRow | None:
    """Slurm's accounting record of one job (finished or not), None when slurm has none."""
    return next((_row(j) for j in sacct(runner, "-j", job_id) if str(j.get("job_id")) == job_id), None)


def history(
    since: str,
    until: str | None = None,
    user: str | None = None,
    project: str | None = None,
    state: str | None = None,
    runner: Runner = run_command,
) -> list[HistoryRow] | None:
    """Finished and running jobs in the window (`YYYY-MM-DD[THH:MM:SS]`), filtered, with their peak CPU memory; None when slurm does not answer."""
    jobs = _accounted(runner, "-S", since, *(["-E", until] if until else []))
    return None if jobs is None else [
        row
        for row in map(_row, jobs)
        if (user is None or row.user == user)
        and (project is None or row.project == project)
        and (state is None or row.state == state.upper())
    ]


def legs(since: str, user: str, runner: Runner = run_command) -> list[HistoryRow]:
    """Every leg of this user's jobs since then, those that ended in a requeue too."""
    return [row for row in map(_row, sacct(runner, "-D", "-S", since)) if row.user == user]


def efficiency(
    job_id: str,
    runner: Runner = run_command,
    record: Mapping[str, object] | None = None,
) -> Efficiency:
    """Memory asked against peak used, and CPU time against CPU time available.

    Peak GPU memory comes from the job's record (the wrapper's footprint samples), max over its legs.
    """
    job = next((j for j in sacct(runner, "-j", job_id) if str(j.get("job_id")) == job_id), {})
    elapsed = _field(job, "time", "elapsed")
    cpus = held(job).get(("cpu", ""))
    cpu_seconds = _field(job, "time", "total", "seconds")
    cpu_micros = _field(job, "time", "total", "microseconds")
    available = elapsed * cpus if isinstance(elapsed, int) and cpus else 0
    used = cpu_seconds + (cpu_micros if isinstance(cpu_micros, int) else 0) / 1e6 if isinstance(cpu_seconds, int) else None
    owner = job.get("user") if isinstance(job.get("user"), str) else None  # a record someone else left is not read
    stored = record if record is not None else gpu_jobs.read_sidecar(job_id, owner or None) or {}
    legs = [leg for leg in (stored.get("legs") or [stored.get("last_leg")]) if isinstance(leg, dict)]
    gpu = [float(leg["peak_gpu_mib"]) for leg in legs if "peak_gpu_mib" in leg]
    return Efficiency(
        job_id,
        _mib(_tres_count(_field(job, "tres", "requested"), "mem")),
        peak_memory(stored) or _peak_rss(job),
        max(gpu) if gpu else None,
        used / available if used is not None and available else None,
    )


def log_tail(path: str, max_bytes: int = LOG_END_BYTES, text: str | None = None, errors_only: bool = False) -> str:
    """The last `max_bytes` of a log, optionally only lines containing `text` and/or looking like errors."""
    try:
        # O_NONBLOCK: opening a FIFO for reading would otherwise wait for a writer, hanging the caller
        with os.fdopen(os.open(path, os.O_RDONLY | os.O_NONBLOCK), "rb") as handle:
            if not stat.S_ISREG(os.fstat(handle.fileno()).st_mode):
                return NO_LOG
            size = handle.seek(0, 2)
            handle.seek(max(0, size - max_bytes))
            data = handle.read()
            cut = size > max_bytes
    except PermissionError:
        return NO_PERMISSION
    except OSError:
        return NO_LOG
    lines = data.decode("utf-8", errors="replace").splitlines()
    if cut:
        lines = lines[1:]  # the first line began before the window
    return kept_lines("\n".join(lines), text, errors_only=errors_only)


def kept_lines(log: str, text: str | None, *, errors_only: bool) -> str:
    """The lines that hold `text`, and only those that look like errors."""
    needle = (text or "").lower()
    return "\n".join(line for line in log.splitlines() if needle in line.lower() and (not errors_only or ERROR_LINE.search(line)))


def own_log(log: str, job_id: str) -> tuple[str, str]:
    """What this job wrote of a file that several were told to write to, and, when nothing of it is left, whose log it is now."""
    lines = log.splitlines()
    begins = [(i, found[1]) for i, line in enumerate(lines) if (found := _RUN_BEGINS.match(line))]
    if all(who == job_id for _i, who in begins):
        return log, ""
    ends = [i for i, _who in begins[1:]] + [len(lines)]
    own = [line for (i, who), end in zip(begins, ends, strict=True) if who == job_id for line in lines[i:end]] or lines[: begins[0][0]]  # a cut file may have lost where it began
    return "\n".join(own), "" if own else begins[-1][1]


def peak_memory(record: Mapping[str, object]) -> int | None:
    """The peak its own last run measured, which its log tells too: with the GPU's part where the two share a memory, and between slurm's samples."""
    legs = record.get("legs")
    last = legs[-1] if isinstance(legs, list) and legs else record.get("last_leg")
    used = last.get("usage") if isinstance(last, dict) else None
    peak = used.get("mem_peak_bytes") if isinstance(used, dict) else None
    return peak if isinstance(peak, int) and peak > 0 else None


def ran_outside(record: Mapping[str, object]) -> str:
    """The machine outside this slurm that a job's last run drove; "" for none, and for a job that has not run."""
    legs = record.get("legs")
    last = legs[-1] if isinstance(legs, list) and legs else None
    return str(last.get(gpu_jobs.OUTSIDE) or "") if isinstance(last, dict) else ""


def accelerators(record: Mapping[str, object]) -> list[str]:
    """The kinds of machine a job for an outside machine asked for."""
    kinds = _field(record, gpu_jobs.OUTSIDE, "accelerators")
    return [str(kind) for kind in kinds] if isinstance(kinds, list) else []


def can_act(job: QueuedJob, user: str, admin: bool) -> bool:
    """Owner or admin. A hint for the UI; slurm enforces."""
    return admin or bool(user) and job.user == user
