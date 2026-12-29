"""Shared pieces of the GPU-job tools: where their state lives, and what slurm says.

Design: `design notes` (revision 2). Every GPU job on the
machine goes through slurm; each submission leaves a SIDECAR record (project, class, GPU or not, command),
because slurm's own completion records carry no GPU field, no project and no comment (review finding 15).
The lease keeper, the in-job wrapper, `status.py` and `wait.py` read the same files through this module.

Stdlib only: every tool here runs under the system `python3`, except the keeper, which runs under the site's
`[lease] python` so it can use the lease protocol's one implementation (localmodels).
"""

from __future__ import annotations

import contextlib
import errno
import itertools
import json
import math
import os
import pwd
import re
import socket
import stat
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Hashable, Iterable, Iterator, Mapping
from dataclasses import dataclass, field, replace
from datetime import datetime
from enum import StrEnum
from pathlib import Path
from types import UnionType
from typing import get_args, get_origin, get_type_hints

import levels
import measure
import site_config
from host_memory import KB_BYTES, MEMINFO, SLURM_MB, meminfo, meminfo_text, unaccounted  # noqa: F401 - re-exported for the tools
from levels import Level, level_of  # noqa: F401 - re-exported for the tools


def load_site() -> site_config.Site:
    """The site file. Without a usable one the tool stops here with the reason, not a traceback: there is no
    fallback, every machine gets its site file from the installer."""
    try:
        return site_config.load()
    except site_config.SiteError as error:
        sys.exit(f"[gpujobs] REFUSED: {error}")


def _site_dirs(site: site_config.Site) -> tuple[Path, Path | None]:
    """(state dir, lease dir), each from its environment variable, else from the site file, which is read on import
    either way: no tool runs without one."""
    state, lease = os.environ.get("SLURM_GPU_STATE_DIR"), os.environ.get("GPU_LEASE_DIR")
    lease_dir = Path(lease) if lease else site.lease.lease_dir if site.lease else None
    return Path(state or site.state_dir).expanduser(), lease_dir.expanduser() if lease_dir else None


_SITE = load_site()
_STATE, _LEASE = _site_dirs(_SITE)
KEEPER_USER: str | None = _SITE.lease.keeper_user if _SITE.lease else None  # who owns the keeper's state file
#: The site's tunable numbers (`[tuning]`), read once on import like the folders: every sizing figure below comes from it.
TUNING = _SITE.tuning
#: Where the tools keep their records (sidecars, events, footprints, the keeper's state). Overridable for tests.
STATE_DIR = _STATE
#: The cross-project GPU lease directory (service-c's protocol document); same override as localmodels. None for a
#: site without a `[lease]` table.
LEASE_DIR = _LEASE
#: The project name slurm's keeper holds the lease under.
LEASE_PROJECT = "slurm"
#: The variables by which the CUDA and ROCm runtimes choose devices (a fact of those runtimes): set empty, a process
#: sees no GPU. A convention, not a wall (`docker run --gpus` ignores it): slurm's device confinement is the wall at a
#: site that turns it on, and the audit's report of GPU work outside slurm finds a breach.
GPU_VISIBILITY_VARS = ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES")
#: A slurm job id (an array task as `<job>_<task>`). Files in the shared sticky directories are named by whoever made
#: them, so a tool acts on or prints only names that match this.
JOB_ID = re.compile(r"\d+(?:_\d+)?", re.ASCII)


class Partition(StrEnum):
    """The partitions of the rendered `slurm.conf` (`slurm/install/templates/slurm/slurm.conf`)."""

    NORMAL = "normal"  # resumes from its own checkpoint; pre-emptable
    STEADY = "steady"  # cannot resume; never pre-empted
    CPU = "cpu"  # a `restart` job without GPUs: kept off the cores held for GPU jobs; slurm never pre-empts it
    CPU_FILL = "cpu_fill"  # a `resume` job without GPUs: no core cap, so it fills idle cores; GPU jobs pre-empt it (D23)
    URGENT = "urgent"  # urgent.py only; pre-empts `normal`
    SERVICE = "service"  # submit.py --service only (D20): a service's CPU stand-in; suspends `cpu` jobs to start
    PART_TIME = "part_time"  # the part-time machines (someone's own, lent when idle); a portable CPU `resume` job reaches it (any such job with `--anywhere`)


class JobClass(StrEnum):
    """How a job pauses: the closed set `submit.py` accepts."""

    RESUME = "resume"
    RESTART = "restart"


def class_of(name: str) -> JobClass | None:
    """The class `submit.py` put in a job name (`project:class:name`); None for a job it did not submit."""
    try:
        _, label, _ = name.split(":", 2)
    except ValueError:
        return None
    return JobClass(label) if label in set(JobClass) else None


#: What a job allowed on a part-time machine asks slurm for: it starts in whichever of the two has room first. Once
#: running, squeue names the one it got, so a running job is only ever shown in `cpu_fill` or `part_time`; a waiting
#: one lists both, in an order slurm chooses: compare them as a set.
ANYWHERE_PARTITIONS = f"{Partition.CPU_FILL},{Partition.PART_TIME}"


def part_time_eligible(job_class: JobClass, gpus: int, *, service: bool = False, no_anywhere: bool = False) -> bool:
    """Whether a job may go to a part-time machine at all: a `resume` job (only that class survives being pushed back
    when the owner takes the machine) without GPUs, not a service, not opted out with `--no-anywhere`."""
    return job_class is JobClass.RESUME and not gpus and not service and not no_anywhere


def partition_for(job_class: JobClass, gpus: int, *, service: bool = False, part_time: bool = False) -> str:
    """The partition a job runs in: a service's stand-in in `service`; one without GPUs by its class: `restart` in `cpu`
    (capped by MaxCPUsPerNode, kept off the cores held for GPU jobs), `resume` in `cpu_fill` (no cap; GPU jobs requeue it);
    otherwise `normal` or `steady` by its class.
    `part_time` (the caller found a part-time node the job may use) adds the part-time machines to an eligible job's
    list: `ANYWHERE_PARTITIONS`. An ineligible job (`part_time_eligible`) never gets them, whatever the caller says."""
    if service:
        return Partition.SERVICE
    if part_time and part_time_eligible(job_class, gpus):
        return ANYWHERE_PARTITIONS
    if not gpus:
        return Partition.CPU_FILL if job_class is JobClass.RESUME else Partition.CPU
    return Partition.NORMAL if job_class is JobClass.RESUME else Partition.STEADY


class State(StrEnum):
    """The squeue job states these tools act on (`man squeue`, JOB STATE CODES)."""

    PENDING = "PENDING"
    RUNNING = "RUNNING"
    CONFIGURING = "CONFIGURING"
    COMPLETING = "COMPLETING"
    SUSPENDED = "SUSPENDED"


class Reason(StrEnum):
    """The squeue pending reasons these tools and the jobs pages act on (`man squeue`, JOB REASON CODES)."""

    NONE = "None"
    DEPENDENCY = "Dependency"
    DEPENDENCY_NEVER = "DependencyNeverSatisfied"
    HELD_USER = "JobHeldUser"
    HELD_REQUEUE = "job requeued in held state"  # squeue's %r after `scontrol requeuehold` (stage C test 9)
    HELD_ADMIN = "JobHeldAdmin"
    RESOURCES = "Resources"
    PRIORITY = "Priority"
    BEGIN_TIME = "BeginTime"
    PARTITION_CONFIG = "PartitionConfig"
    ACCOUNT_NOT_ALLOWED = "AccountNotAllowed"


#: States in which a job holds (or is about to hold) its resources.
ACTIVE_STATES = frozenset({State.RUNNING, State.CONFIGURING, State.COMPLETING, State.SUSPENDED})
#: Pending reasons meaning a person or the requeue limit holds the job: it will not start by itself.
HELD_REASONS = frozenset({Reason.HELD_USER, Reason.HELD_ADMIN, Reason.DEPENDENCY_NEVER, Reason.HELD_REQUEUE})


def printable(text: str) -> str:
    """`text` with every character a terminal acts on (escape sequences, newlines, direction overrides) as `?`.

    Job names and descriptions are whatever their submitter typed, and they reach admins' terminals and the site's
    notify command.
    """
    return "".join(c if c.isprintable() else "?" for c in text)

#: Explicit, because with MinJobAge a day slurm keeps finished jobs listable; these tools want unfinished ones only.
_UNFINISHED = ",".join(state.lower() for state in State)


@dataclass(frozen=True)
class QueuedJob:
    """One row of `squeue`."""

    job_id: str
    partition: str
    state: str
    reason: str
    name: str
    dependency: str = ""  # squeue's %E, e.g. "afterok:65(unfulfilled)"; "(null)" or "" for none
    user: str = ""
    priority: int = 0
    gpus: int = 0
    shards: int = 0  # shards of a shared card it holds (`gres/shard`); 0 for a job on a whole card or no card
    cpus: int = 0  # cores slurm gave it (asked, while it waits)
    level: Level = Level.NORMAL
    mem_mb: int | None = None  # slurm's memory request now (MB per node; 0 is the whole node), None when it gave none
    cores: frozenset[str] = frozenset()  # "node:socket:core" slurm gave it; a suspended job keeps them for its resume
    submitted: int = 0  # epoch seconds it last entered the queue (a requeue resets it, measured); 0 when unknown
    node: str = ""  # the node a running job is on (squeue's `nodes`); "" while it waits
    sluid: str = ""  # 26.05 names the job's cgroup by this (`step_id.sluid`) instead of `job_<id>`; "" on 23.11
    start: int = 0  # epoch seconds slurm started the running job (`start_time`); 0 when it has not started
    bound: bool = False  # slurm enforces the job's GPU binding (`--gres-flags=enforce-binding`): its cores must be the card's
    excluded: str = ""  # the raw `excluded_nodes` host list (`--exclude`); "" for none
    outside: str = ""  # the `[outside.NAME]` whose machine it drives (`site_config.outside_mark`); "" for any other job
    gpus_total: int = 0  # GPUs on all its nodes together (`gpus`: on each); 0 as well where slurm's accounting counts none
    nowhere: bool = False  # it may run on several machines and has none yet (`site_config.NOWHERE`)

    @property
    def pausable(self) -> bool:
        """A running CPU job the agent may suspend. One that drives a machine outside this node is none: that machine goes on
        (and may cost money) while nobody watches it."""
        return self.partition in PAUSABLE_PARTITIONS and self.state == State.RUNNING and not self.uses_card and not self.outside
    gpu_indices: frozenset[int] = frozenset()  # the GPU numbers slurm gave it (`gres_detail`, "gpu:1(IDX:2)"), or of the card whose shards it holds; empty when not listed
    folder: str = ""  # where it runs (its working folder)
    comment: str = ""  # what its submission said it is for

    @property
    def uses_card(self) -> bool:
        """Holds a GPU or shards of one: shard use is not GPU use in slurm, so both count."""
        return self.gpus > 0 or self.shards > 0

    @property
    def job_class(self) -> JobClass | None:
        return class_of(self.name)

    @property
    def restarts(self) -> bool:
        """A requeue loses its run: a `steady` job, or a `cpu` job not known to resume from a checkpoint."""
        return self.partition == Partition.STEADY or (
            self.partition == Partition.CPU and self.job_class is not JobClass.RESUME
        )

    @property
    def depends_on(self) -> tuple[str, ...]:
        """The ids of the jobs this one still waits for."""
        return tuple(re.findall(r":(\d+)", self.dependency))

    @property
    def free_of_others(self) -> bool:
        """It waits for no other job, by number or otherwise (`singleton` names none)."""
        return self.dependency in ("", "(null)")

    @property
    def keeps_turn(self) -> bool:
        """It wants the card and waits only for the first in line for it to start (`busy.behind`)."""
        return self.uses_card and self.dependency.startswith("after:") and len(self.depends_on) == 1

    @property
    def held(self) -> bool:
        """Pending and held: it will not start until a person (or the requeue limit) releases it."""
        return self.state == State.PENDING and self.reason in HELD_REASONS

    @property
    def active(self) -> bool:
        return self.state in ACTIVE_STATES

    @property
    def partitions(self) -> frozenset[str]:
        """The partitions it may run in (squeue lists a waiting job's as `a,b`)."""
        return frozenset(self.partition.split(","))

    @property
    def waiting(self) -> bool:
        """Pending and able to start by itself (not held)."""
        return self.state == State.PENDING and self.reason not in HELD_REASONS


def parse_gpus(gres: str) -> int:
    """GPUs in squeue's `%b`: `gres/gpu:2`, `gpu:gb10:2`, `gres/gpu:gb10:2`; `gres/gpu` alone is 1; `N/A` is 0."""
    total = 0
    for item in gres.split(","):
        match = re.fullmatch(r"(?:gres/)?gpu(?::[A-Za-z][\w.-]*)?(?::(\d+))?(?:\(.*\))?", item.strip())
        if match:
            total += int(match[1] or 1)
    return total


def parse_shards(gres: str) -> int:
    """Shards in squeue's `%b`: `gres/shard:4`, `shard:gb10:4`; `gres/shard` alone is 1. `parse_gpus` ignores them."""
    total = 0
    for item in gres.split(","):
        match = re.fullmatch(r"(?:gres/)?shard(?::[A-Za-z][\w.-]*)?(?::(\d+))?(?:\(.*\))?", item.strip())
        if match:
            total += int(match[1] or 1)
    return total


def card_tres(gpus: int, shards: int = 0) -> str:
    """What `scontrol update TresPerNode=` is told for whole GPUs or, with `shards`, for that share of one; "" for neither."""
    return f"gres/shard:{shards}" if shards else f"gres/gpu:{gpus}" if gpus else ""


def core_words(cpus: int) -> list[str]:
    """What `scontrol update` is told to give a waiting job of one task this many cores. All three: slurm keeps the least a node must have from
    the submission, so a job given fewer cores by the other two alone still waits for the old number (jobs 1551 and 5256)."""
    return [f"NumCPUs={cpus}", f"CPUsPerTask={cpus}", f"MinCPUsNode={cpus}"]


def tres_count(tres: str, name: str) -> int:
    """The count of `gres/NAME` in a list as slurm's accounting writes it (`cpu=4,mem=8G,gres/gpu=2,gres/gpu:a100=2`), its types left out."""
    found = re.search(rf"(?:^|,)gres/{name}=(\d+)", tres)
    return int(found[1]) if found else 0


def mem_mb(text: str) -> int:
    """slurm memory notation (`24G`, `512M`, plain megabytes) in megabytes."""
    scale = {"K": 1 / 1024, "M": 1, "G": 1024, "T": 1024 * 1024}
    unit = text[-1].upper()
    return int(float(text[:-1]) * scale[unit]) if unit in scale else int(text)


def mem_mb_or_none(text: str | None) -> int | None:
    """`mem_mb`, or None when there is no text or it is not slurm notation (sbatch reports that itself)."""
    try:
        return None if text is None else mem_mb(text)
    except (ValueError, IndexError):
        return None


def _number(value: object) -> int | None:
    """A slurm JSON number (`{"set": true, "number": N}`); None when it is not set."""
    return int(value.get("number") or 0) if isinstance(value, dict) and value.get("set") else None


def _memory_mb(raw: dict[str, object], cpus: int) -> int | None:
    """The job's memory request as slurm holds it now, so a later `scontrol update MinMemoryNode=` shows."""
    per_node, per_cpu = _number(raw.get("memory_per_node")), _number(raw.get("memory_per_cpu"))
    if per_node is not None:
        return per_node
    return per_cpu * cpus if per_cpu is not None else None


#: The `flags` entry of `squeue --json` that marks a job submitted with `--gres-flags=enforce-binding`.
BINDING_FLAG = "GRES_BINDING_ENFORCED"


def parse_squeue(text: str) -> list[QueuedJob]:
    """The unfinished jobs in `squeue --json` output; raises ValueError when it is not that.

    JSON, never a `-o` text format: slurm keeps a newline (or a form feed, NEL, ...) in a job name, and an owner may
    rename their job at any time, so a name could forge whole rows, and the agent acts on rows as an operator
    (measured on 23.11.4, review R). `-t` was not applied with --json there either (finished jobs came back), so
    the states are filtered here.
    """
    jobs = []
    for raw in json.loads(text)["jobs"]:
        states = raw.get("job_state") or [""]
        states = states if isinstance(states, list) else [str(states)]
        # The base state comes first and flags follow (23.11.4 `parsers.c`, JOB_STATE). COMPLETING and CONFIGURING
        # are flags there, and win over the base state as in slurm's text output (`job_state_string`): a cancelled
        # or requeued job still holds its GPU while it saves and stops, so it must stay active.
        state = next((flag for flag in (State.COMPLETING, State.CONFIGURING) if flag in states), states[0])
        if state not in set(State):
            continue
        priority = raw.get("priority") or {}
        submitted = raw.get("submit_time") or {}
        cpus = int((raw.get("cpus") or {}).get("number") or 0)
        # `--gres` stands in tres_per_node; for `--gpus`, `--gpus-per-task` and the like only the job's totals tell
        per_node, total = raw.get("tres_per_node") or "", raw.get("tres_alloc_str") or raw.get("tres_req_str") or ""
        gpus, shards = parse_gpus(per_node), parse_shards(per_node)
        if not gpus and not shards:
            gpus, shards = tres_count(total, "gpu"), tres_count(total, "shard")
        driven = _marked(raw)
        jobs.append(
            QueuedJob(
                str(raw["job_id"]), raw.get("partition", ""), state, raw.get("state_reason", ""), raw.get("name", ""),
                raw.get("dependency", ""), raw.get("user_name", ""),
                int(priority.get("number", 0)) if priority.get("set") else 0, gpus, shards,
                cpus, level_of(str(raw.get("qos") or "")), _memory_mb(raw, cpus), _cores(raw),
                int(submitted.get("number", 0)) if submitted.get("set") else 0,
                str(raw.get("nodes") or ""), _sluid(raw),
                _number(raw.get("start_time")) or 0 if state in ACTIVE_STATES else 0,
                BINDING_FLAG in (raw.get("flags") or []), str(raw.get("excluded_nodes") or ""),
                "" if driven == site_config.NOWHERE else driven, tres_count(total, "gpu"), driven == site_config.NOWHERE,
                _gpu_indices(raw), str(raw.get("current_working_directory") or ""), str(raw.get("comment") or ""),
            )
        )
    return jobs


def _marked(raw: dict) -> str:
    """The name in the mark of a job that drives a machine, "" for any other job."""
    extra = str(raw.get("extra") or "")
    return extra.removeprefix(site_config.OUTSIDE_MARK) if extra.startswith(site_config.OUTSIDE_MARK) else ""


#: `gres_detail` is a list with one string per node, from slurm's gres_stepmgr.c: `gpu:<type>:<count>(IDX:<bit list>)`.
_GPU_IDX = re.compile(r"\bgpu(?::[^:(),]+)?:\d+\(IDX:([0-9,\-]+)\)")
#: Shards are listed as held/all for each card in turn: `shard:2(0/0,0/0,0/0,2/6)`.
_SHARD_CARDS = re.compile(r"\bshard(?::[^:(),]+)?:\d+\(([0-9/,]+)\)")


def _gpu_indices(raw: dict) -> frozenset[int]:
    """The GPU numbers slurm gave a job, from its `gres_detail`; empty when the job lists none."""
    found: set[int] = set()
    for detail in raw.get("gres_detail") or []:
        for spec in _GPU_IDX.findall(str(detail)):
            found.update(site_config.cpu_ids(spec))
        for cards in _SHARD_CARDS.findall(str(detail)):
            found.update(at for at, held in enumerate(cards.split(",")) if int(held.partition("/")[0]))
    return frozenset(found)


def _sluid(raw: dict) -> str:
    step = raw.get("step_id")
    return str(step.get("sluid") or "") if isinstance(step, dict) else ""


def _cores(raw: dict) -> frozenset[str]:
    """The cores slurm gave a job, as `node:socket:core`.

    23.11 --json: `job_resources.allocated_nodes[].sockets.<s>.cores.<c>`; 26.05: `job_resources.nodes.allocation[]`
    with every core of the node listed under `sockets[].cores[]` and the held ones marked `ALLOCATED` in `status`.
    """
    resources = raw.get("job_resources") or {}
    found = set()
    for node in resources.get("allocated_nodes") or []:
        for board_socket, entry in (node.get("sockets") or {}).items():
            found.update(f"{node.get('nodename')}:{board_socket}:{core}" for core in (entry.get("cores") or {}))
    nodes = resources.get("nodes")  # 23.11 gives the node list as a string here, 26.05 a table
    for node in (nodes.get("allocation") if isinstance(nodes, dict) else None) or []:
        for board_socket in node.get("sockets") or []:
            found.update(
                f"{node.get('name')}:{board_socket.get('index')}:{core.get('index')}"
                for core in board_socket.get("cores") or []
                if "ALLOCATED" in (core.get("status") or [])
            )
    return frozenset(found)


def held_back(job: QueuedJob, jobs: dict[str, QueuedJob], _seen: frozenset[str] = frozenset()) -> bool:
    """Pending only on jobs that are held, directly or down a chain: it cannot start until someone releases them.

    A dependency no longer in the queue has just finished, so the job may be about to start: not held back.
    """
    if job.reason != Reason.DEPENDENCY or not job.depends_on or job.job_id in _seen:
        return False
    before = [jobs.get(job_id) for job_id in job.depends_on]
    return all(
        other is not None and (other.held or held_back(other, jobs, _seen | {job.job_id})) for other in before
    )


def read_queue() -> list[QueuedJob] | None:
    """Every job slurm knows that has not finished, or None when slurm does not answer."""
    try:
        done = subprocess.run(
            ["squeue", "--json", "-t", _UNFINISHED],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if done.returncode != 0:
        return None
    try:
        return parse_squeue(done.stdout)
    except (ValueError, KeyError, TypeError, AttributeError):
        return None


def write_json(path: Path, payload: dict[str, object]) -> None:
    """Write atomically (temp file, then rename), so a reader never sees half a record, readable by everyone.

    The state directories are shared and each file belongs to its writer (plan 3.3, mode 0644): another user's
    status, the web app and the agent (a different user) must be able to read a record or a request they did not write.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        os.fchmod(fd, 0o644)  # mkstemp creates 0600
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=1, sort_keys=True)
        Path(temp).replace(path)
    except OSError as error:
        remove_quietly(Path(temp))
        if not os.path.lexists(path):
            raise
        # In a sticky directory a rename over another user's file is refused: say whose file is in the way.
        msg = f"{path} exists and belongs to {_owner(path)}; it cannot be replaced ({error.strerror})"
        raise OSError(error.errno, msg) from error


#: How many numbered names `write_new` tries after the first (`NAME-2.sbatch`, ...).
NEW_NAME_TRIES = 99


def write_new(path: Path, text: str) -> Path:
    """Create a new file holding `text` at `path`, or at the first free `<stem>-2<suffix>`, `-3`, ...; the path used.

    The scripts and logs directories are shared by every user and the names are predictable on purpose, so a file
    (or link) already under a name is never written into or through: a batch script written into another user's file
    could be changed by them before sbatch reads it. A name taken by the same user's earlier submission in the same
    second just moves on to the next number. FileExistsError when every name is taken.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    for n in range(1, NEW_NAME_TRIES + 2):
        candidate = path if n == 1 else path.with_name(f"{path.stem}-{n}{path.suffix}")
        try:
            fd = os.open(candidate, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o644)
        except FileExistsError:
            continue
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
        return candidate
    msg = f"{path} and its {NEW_NAME_TRIES} numbered names already exist; nothing was written"
    raise FileExistsError(errno.EEXIST, msg)


#: A record is a few kilobytes; a bigger file is not one.
MAX_RECORD_BYTES = 1 << 20


def typed[T](record: T) -> T:
    """`record`, a dataclass filled from a file, when each field holds what its type says; raises TypeError otherwise. A field that
    holds records is only looked at as a tuple: each of them is checked where it is made."""
    for name, kind in get_type_hints(type(record)).items():
        kinds = tuple(get_origin(one) or one for one in (get_args(kind) if isinstance(kind, UnionType) else (kind,)))
        if not isinstance(getattr(record, name), (*kinds, int) if float in kinds else kinds):
            raise TypeError(f"{type(record).__name__}.{name} is no {kind}")
    return record


def read_json(path: Path, user: str | None = None) -> dict[str, object] | None:
    """The JSON object in `path`, or None for anything else, whatever the file is.

    The state directories are sticky and writable by everyone, so any user can leave a FIFO, a symlink, a huge or
    hostile file under a name another user's job will use. It is opened without blocking or following a link, and
    only a regular file of at most `MAX_RECORD_BYTES` is read. With `user`, a file that user does not own is
    ignored too: the owner is the identity, never the content (plan 3.3).
    """
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW)
    except OSError:
        return None
    try:
        status = os.fstat(fd)
        if not stat.S_ISREG(status.st_mode):
            return None
        if user and _user_name(status.st_uid) != user:
            return None
        with os.fdopen(fd, "rb", closefd=False) as handle:
            raw = handle.read(MAX_RECORD_BYTES + 1)  # never more, whatever the file's size or growth
        data = json.loads(raw.decode("utf-8")) if len(raw) <= MAX_RECORD_BYTES else None
    except (OSError, ValueError, RecursionError):  # ValueError: bad JSON or bad UTF-8
        return None
    finally:
        os.close(fd)
    return data if isinstance(data, dict) else None


class Phase(StrEnum):
    """Where the keeper is in taking the GPU lease for slurm (`keeper.json`'s `phase`; written by gpu_lease_keeper.py)."""

    NONE = "none"
    WAITING = "waiting"
    ADMITTED = "admitted"


def keeper_state_path() -> Path:
    """The lease keeper's state and heartbeat, in a directory of its own: the keeper runs as the site's keeper user, and
    the state directory itself is root's (the lease component makes `keeper/` that user's)."""
    return STATE_DIR / "keeper" / "keeper.json"


#: The agent steps every 5 seconds: one not heard of for this long is not running (a fact of its loop, not tuning).
AGENT_SILENT_S = 60


def agent_beat(now: float) -> dict[str, object] | None:
    """The agent's last heartbeat; None when no agent runs here, so that nothing would act on a request left for it."""
    beat = read_json(STATE_DIR / "agent" / "agent.json") or {}
    updated = beat.get("updated")
    return beat if isinstance(updated, int) and now - updated <= AGENT_SILENT_S else None


def oom_kill_path(job_id: str, state_dir: Path | None = None) -> Path:
    """The agent's record of the host's OOM guard killing a process of this job (agent/ is the agent's alone, D11's
    reason: a record any user could write could end any job)."""
    return (state_dir or STATE_DIR) / "agent" / "oom_kills" / f"job_{job_id}.json"


def job_of_cgroup(cgroup: str) -> str | None:
    """The slurm job a cgroup path belongs to (its `job_<id>` component), None for one outside every job."""
    match = re.search(r"/job_(\d+)(?:/|$)", cgroup)
    return match[1] if match else None


def sidecar_path(job_id: str) -> Path:
    return STATE_DIR / "jobs" / f"{job_id}.json"


#: Where the agent copies each part-time machine's state directory: `STATE_DIR/remote/<node>/` (plan B5b).
REMOTE_DIR = "remote"
_FILE_JOB = re.compile(r"(\d+(?:_\d+)?)(?=[.-])", re.ASCII)  # the job id a state file's name starts with


def state_dirs(sub: str) -> list[Path]:
    """`STATE_DIR/<sub>` and each part-time machine's copy of it, `STATE_DIR/remote/<node>/<sub>`."""
    return [STATE_DIR / sub, *sorted((STATE_DIR / REMOTE_DIR).glob(f"*/{sub}"))]


def _ran_on(job_ids: Iterable[str]) -> dict[str, dict[str, str]]:
    """`{job id: {node: user}}` from sacct, over every leg of a requeued job (`-D`); {} when sacct does not answer."""
    ids = sorted(set(job_ids))
    jobs = _sacct_jobs("-D", "-j", ",".join(ids)) if ids else None
    out: dict[str, dict[str, str]] = {}
    for job in jobs or []:
        user = job.get("user")
        for node in str(job.get("nodes") or "").split(","):
            if node and isinstance(user, str):
                out.setdefault(str(job.get("job_id")), {})[node] = user
    return out


#: SlurmUser: the agent copies part-time machines' state as this user, so only its files count under `remote/`.
#: Equal to `render.SLURM_USER` (the install-only module cannot be imported here).
SLURM_USER = "slurm"
MANIFEST = "owners/manifest.json"  # written on each part-time machine by node_check.py (root): relative path -> owner uid


def _manifest(node_dir: Path) -> dict[str, int]:
    """The copied-back owner manifest of one part-time machine (`{relative path: uid}`); {} when absent or not SlurmUser's."""
    record = read_json(node_dir / MANIFEST, SLURM_USER) or {}
    files = record.get("files")
    return {k: v for k, v in files.items() if isinstance(v, int) and not isinstance(v, bool)} if isinstance(files, dict) else {}


def _copier_uid() -> int | None:
    try:
        return pwd.getpwnam(SLURM_USER).pw_uid
    except KeyError:
        return None


def _copied(path: Path) -> bool:
    """A regular file (never a link) that SlurmUser's copy made: anything else under `remote/` is not from the copy."""
    try:
        status = path.lstat()
    except OSError:
        return False
    return stat.S_ISREG(status.st_mode) and status.st_uid == _copier_uid()


def _written_by(path: Path, node_dir: Path, manifest: Mapping[str, int], user: str) -> bool:
    """The node's own manifest lists the file with `user`'s uid: root there saw who owned it, and a copy loses that."""
    try:
        return manifest.get(path.relative_to(node_dir).as_posix()) == pwd.getpwnam(user).pw_uid
    except (KeyError, ValueError):
        return False


def remote_files(sub: str, pattern: str = "*") -> list[tuple[Path, str, str]]:
    """`(path, job id, user)` of each copied-back file in `remote/<node>/<sub>` for a job that sacct says ran on `<node>`.

    The trust rule: copied files lose their owner, so nothing in a file or its name says who made it. A file counts
    only when it is a regular file SlurmUser's copy made, for the job id its name starts with when slurm's accounting
    puts that job on the node the file came from, and the node's manifest lists it with the uid of the user accounting
    gives that job. A file for any other job, or one the manifest does not list, is ignored.
    """
    found = []
    for directory in state_dirs(sub)[1:]:
        for path in directory.glob(pattern):
            match = _FILE_JOB.match(path.name)
            if match and _copied(path):
                found.append((path, match[1], directory.parent))
    ran = _ran_on(job_id for _, job_id, _ in found)
    manifests: dict[Path, dict[str, int]] = {}
    out = []
    for path, job_id, node_dir in found:
        user = ran.get(job_id, {}).get(node_dir.name)
        if user and _written_by(path, node_dir, manifests.setdefault(node_dir, _manifest(node_dir)), user):
            out.append((path, job_id, user))
    return out


def record_legs(record: Mapping[str, object]) -> list[dict[str, object]]:
    legs = record.get("legs")
    return [leg for leg in (legs if isinstance(legs, list) else [record.get("last_leg")]) if isinstance(leg, dict)]


def legs_here(record: Mapping[str, object]) -> list[dict[str, object]]:
    """The runs that show what the work needs: not those in which the job only drove a machine elsewhere."""
    return [leg for leg in record_legs(record) if OUTSIDE not in leg]


def merge_remote(record: dict[str, object] | None, remote: Mapping[str, object]) -> dict[str, object]:
    """`record` with a part-time machine's legs added (its `legs`/`last_leg`, oldest first, none twice)."""
    out = dict(record or {})
    legs = list({(leg.get("leg"), leg.get("started_at"), leg.get("ended_at")): leg
                 for leg in (*record_legs(out), *record_legs(remote))}.values())
    if legs:
        legs.sort(key=lambda leg: leg.get("ended_at") if isinstance(leg.get("ended_at"), int) else 0)
        out.update(legs=legs, last_leg=legs[-1])
    return out


def remote_log(job_id: str, log: str, user: str | None = None) -> Path | None:
    """The copied-back log `remote/<node>/logs/<basename of log>` of a job that ran on that node, None for none.
    The same trust rule as `remote_files`. With `user`, a job accounting gives to someone else is not shown."""
    name = Path(log).name
    for directory in state_dirs("logs")[1:]:
        candidate = directory / name
        if _copied(candidate):
            owner = _ran_on([job_id]).get(job_id, {}).get(directory.parent.name)
            if owner and user in (None, owner) and _written_by(candidate, directory.parent, _manifest(directory.parent), owner):
                return candidate
    return None


#: Job states that hold their cores (a SUSPENDED job keeps only its memory and GPUs, and its cores for its resume).
ON_CORES = frozenset({State.RUNNING, State.CONFIGURING, State.COMPLETING})


def free_room(queue: list[QueuedJob], cpus: int, memory_mb: int) -> tuple[int, int | None]:
    """(free cores, free memory MB) on a one-node site, from what its jobs hold. Memory is None (unknown) when a job's
    is unknown or the whole node; a suspended job keeps its memory but not its cores."""
    active = [job for job in queue if job.active]
    sizes = [job.mem_mb for job in active]
    free_mb = None if None in sizes or 0 in sizes else memory_mb - sum(s for s in sizes if s)
    return cpus - sum(job.cpus for job in active if job.state in ON_CORES), free_mb


def fast_cores_held(job: QueuedJob, node: site_config.Node) -> int:
    """How many of `node`'s fast cores (D46) `job` holds; 0 on a node without `fast_cpus`, whose sockets are alike."""
    if not node.fast_cpus:
        return 0
    fast = f"{node.name}:{node.fast_socket}:"
    return sum(1 for core in job.cores if core.startswith(fast))


@dataclass(frozen=True)
class RoomRules:
    """What `plan_room` needs to know of the site: the one full node and the switches that shape the plan."""

    node: site_config.Node
    service_cores: int = 0  # `[service]` cores; 0: no service partition
    pause_lower: bool = False  # the site's `pause_lower_levels`
    cpu_cap: int | None = None  # the `cpu` partition's MaxCPUsPerNode (`Site.cpu_job_cap`)
    floors: Mapping[str, Level] = field(default_factory=dict)  # the site's `priority_users`
    briefly: frozenset[str] = frozenset()  # the machines elsewhere whose jobs need a core here for minutes only (`Site.driven_briefly`)


@dataclass(frozen=True)
class Room:
    """What `plan_room` decides: jobs to suspend (pause) or requeue for `helping`, suspended jobs to resume.

    `level` is the helped job's effective level (None for a service job); `fits` names a beneficiary that already fits the
    free room and waits for slurm; `unhelped` lists (job, cause in plain words) for each level beneficiary looked at
    this step and not helped."""

    suspend: tuple[str, ...] = ()
    resume: tuple[str, ...] = ()
    helping: str | None = None
    requeue: tuple[str, ...] = ()
    level: Level | None = None
    fits: str | None = None
    unhelped: tuple[tuple[str, str], ...] = ()
    memory_short: int = 0  # MB of memory the requeued jobs make room for, for the log line


@dataclass(frozen=True)
class Underway:
    """What the agent is in the middle of, for `plan_room`: the jobs room was made for (`helping`), the rank waiting
    CPU jobs are held below (`held_below`, as `levels.rank` gives it; None: nothing is held), and the jobs the memory
    guard is stopping (`stopping`: never paused or requeued, since the guard counts a job no longer running as ended)."""

    helping: frozenset[str] = frozenset()
    held_below: int | None = None
    stopping: frozenset[str] = frozenset()
    looking: frozenset[str] = frozenset()  # jobs whose work elsewhere is looked after without a core (`outside/without_core.py`), or soon will be: nothing makes way for that
    rested: frozenset[str] = frozenset()  # running jobs that went on only lately after such a pause: not paused for one again yet


#: Partitions a level beneficiary may wait in, and whose running jobs a higher level may pause (a fact of the design:
#: GPU, urgent, service, steady and part-time jobs are never touched).
PAUSABLE_PARTITIONS = frozenset({Partition.CPU, Partition.CPU_FILL})


#: The pause rule tries at most this many sets of jobs of one size (site file `[tuning]`): every set is tried below it,
#: the largest first above it, as slurm bounds its own victim search (`PreemptParameters=reorder_count`).
ROOM_SEARCH_SETS = TUNING.room_search_sets


def fewest_jobs(
    pool: list[QueuedJob], amount: Callable[[QueuedJob], int], need: int, covers: Callable[[tuple[QueuedJob, ...]], bool],
    shape: Callable[[QueuedJob], Hashable], prefer: Callable[[tuple[QueuedJob, ...]], int],
) -> tuple[QueuedJob, ...] | None:
    """The set of `pool` that `covers` the need with the fewest jobs; among those the highest `prefer`, then the least
    `amount` freed, then the newest jobs. Sets are tried by size, from the fewest jobs whose `amount` could add up to
    `need` (the biggest first), to the first size with any set that covers.

    Jobs of one `shape` are alike to `covers`, `prefer` and `amount`, so of each shape only its newest n are tried: they win
    the last tie-break against any other n of that shape. The search then grows with the ways to split a count over the
    shapes, not with the sets of jobs (20 one-core jobs of which 10 are needed: 184,756 sets, measured 26 s, where an
    agent step is 5 s). Jobs whose shapes all differ (each asked its own memory) still give that many, so at most
    `ROOM_SEARCH_SETS` sets of one size are tried, those holding the most `amount` first: the first is then the biggest
    jobs, which cover a need of `amount` alone whenever any set of that size does."""
    if not covers(tuple(pool)):
        return None
    kinds: dict[Hashable, list[QueuedJob]] = {}
    for job in sorted(pool, key=lambda j: (-amount(j), -int(j.job_id))):
        kinds.setdefault(shape(job), []).append(job)
    total, fewest = 0, 0
    for size in sorted((amount(j) for j in pool), reverse=True):
        if total >= need:
            break
        total, fewest = total + size, fewest + 1
    groups = list(kinds.values())
    for count in range(max(fewest, 1), len(pool) + 1):
        found = [c for c in itertools.islice(_picks(groups, count), ROOM_SEARCH_SETS) if covers(c)]
        if found:
            return min(found, key=lambda c: (-prefer(c), sum(amount(j) for j in c), _newest(c)))
    return None


def _picks(kinds: list[list[QueuedJob]], count: int) -> Iterator[tuple[QueuedJob, ...]]:
    """Every way to take `count` jobs from `kinds`, the first n of each, taking the most of the earlier kinds first."""
    left = sum(len(kind) for kind in kinds)
    if count > left:
        return
    if not kinds:
        yield ()
        return
    first, rest = kinds[0], kinds[1:]
    for taken in range(min(count, len(first)), max(0, count - (left - len(first))) - 1, -1):
        for tail in _picks(rest, count - taken):
            yield (*first[:taken], *tail)


def _newest(jobs: tuple[QueuedJob, ...]) -> tuple[int, ...]:
    """Sort key putting the set holding the newest jobs first."""
    return tuple(sorted(-int(j.job_id) for j in jobs))


def _service_room(
    here: list[QueuedJob], rules: RoomRules, free_cores: int, free_mb: int | None, allowed: Mapping[str, frozenset[str] | None],
    given_up: frozenset[str], stopping: frozenset[str],
) -> Room | None:
    """Room for the first waiting service job (D20): from running `cpu` jobs its owner agreed to, newest first, only when
    they cover the whole shortfall. None when there is no such job or it cannot be helped."""
    service = Partition.SERVICE
    service_free = rules.service_cores - sum(j.cpus for j in here if j.partition == service and j.state in ON_CORES)
    waiting = sorted(
        (j for j in here if j.partition == service and j.waiting and j.reason == Reason.RESOURCES
         and j.job_id not in given_up and j.cpus <= service_free
         and free_mb is not None and j.mem_mb and j.mem_mb <= free_mb),
        key=lambda j: (-j.priority, int(j.job_id)),
    )
    if not waiting:
        return None
    job = waiting[0]
    short = job.cpus - free_cores
    if short <= 0:
        return Room(fits=job.job_id)  # it fits: slurm starts it
    consent = allowed.get(job.job_id)
    running = sorted((j for j in here if j.partition == Partition.CPU and j.pausable
                      and j.job_id not in stopping and (consent is None or j.job_id in consent)),
                     key=lambda j: int(j.job_id), reverse=True)
    picked, freed = [], 0
    for victim in running:
        if freed >= short:
            break
        picked.append(victim.job_id)
        freed += victim.cpus
    return Room(suspend=tuple(picked), helping=job.job_id) if freed >= short else None


def makes_way_for_driver(job: QueuedJob, level: Level, floors: Mapping[str, Level]) -> bool:
    """Whether a running job may be paused for some minutes for one of `level` that only begins or ends its work on another machine: also at the
    same level, for it loses nothing, and a whole machine would stand idle for want of one core here."""
    return job.pausable and not levels.above(levels.effective(job.level, job.user, floors), level)


def _driver_room(here: list[QueuedJob], suspended: set[str], rules: RoomRules, free_cores: int, free_mb: int | None, given_up: frozenset[str],
                 now: Underway) -> Room | None:
    """Room for the jobs that drive a machine elsewhere: ONE running CPU job is paused, the smallest that has cores for them all, else the one
    with the most. Never a second while any is paused. None when no such job waits, or nothing may make way."""
    if not rules.pause_lower or free_mb is None:
        return None
    drivers = sorted((j for j in here if j.outside in rules.briefly and j.waiting and j.reason in {Reason.RESOURCES, Reason.PRIORITY}
                      and j.partition == Partition.CPU and not j.uses_card and j.job_id not in given_up | now.looking and (j.mem_mb or 0) <= free_mb),
                     key=lambda j: (-levels.BAND[levels.effective(j.level, j.user, rules.floors)], int(j.job_id)))
    if not drivers:
        return None
    first = drivers[0]
    short = _shortfall(first, here, rules, free_cores, free_mb)
    if not short:
        return Room(fits=first.job_id)
    if suspended:
        return None
    level, wanted = levels.effective(first.level, first.user, rules.floors), sum(j.cpus for j in drivers) - free_cores
    pool = [j for j in here if makes_way_for_driver(j, level, rules.floors) and j.job_id not in now.stopping | now.rested and j.cpus >= max(short.cores, short.cap)
            and (not short.cap or j.partition == Partition.CPU)]
    if not pool:
        return None
    victim = min(pool, key=lambda j: (-min(j.cpus, wanted), j.cpus, -int(j.job_id)))
    return Room(suspend=(victim.job_id,), helping=first.job_id)


def _level_beneficiaries(
    here: list[QueuedJob], rules: RoomRules, given_up: frozenset[str], held_below: int | None,
) -> list[tuple[QueuedJob, Level]]:
    """The waiting jobs a higher level may make room for (plan D59, Decision 3), best first: waiting for `Resources`, no
    GPU or shards, listing `cpu` or `cpu_fill`, neither driving an outside machine nor waiting to be given one (its core
    only waits: no work here makes way for that), not given up, a memory ask known, above 0 and within the node's, and not
    below `held_below` (such a job is held, not helped: Decision 7). The lowest level is left out: nothing runs below
    it."""
    ranked = [
        (j, levels.effective(j.level, j.user, rules.floors)) for j in here
        if j.waiting and j.reason == Reason.RESOURCES and not j.uses_card and not (j.outside or j.nowhere) and j.job_id not in given_up
        and PAUSABLE_PARTITIONS & j.partitions and j.mem_mb and j.mem_mb <= rules.node.jobs_mb
    ]
    return sorted((r for r in ranked if levels.has_lower(r[1]) and (held_below is None or levels.rank(r[1]) >= held_below)),
                  key=lambda r: (-levels.BAND[r[1]], int(r[0].job_id)))


@dataclass(frozen=True)
class Shortfall:
    """What a beneficiary lacks on the node now: cores, room under the `cpu` partition's cap, memory in MB."""

    cores: int
    cap: int
    memory: int

    def __bool__(self) -> bool:
        return bool(self.cores or self.cap or self.memory)


def _shortfall(job: QueuedJob, here: list[QueuedJob], rules: RoomRules, free_cores: int, free_mb: int) -> Shortfall:
    """The cores, cap room (only for a job that may run in `cpu`; a suspended job is not counted against the cap: slurm
    26.05 `select_cons_tres.c`, see the plan) and memory `job` lacks."""
    cap_room = None if rules.cpu_cap is None else rules.cpu_cap - sum(
        j.cpus for j in here if j.partition == Partition.CPU and j.state in ON_CORES)
    cap = max(0, job.cpus - cap_room) if cap_room is not None and Partition.CPU in job.partitions else 0
    return Shortfall(max(0, job.cpus - free_cores), cap, max(0, (job.mem_mb or 0) - free_mb))


def _level_room(
    job: QueuedJob, level: Level, here: list[QueuedJob], rules: RoomRules, short: Shortfall, stopping: frozenset[str],
) -> Room | str:
    """Room for one level beneficiary from running CPU jobs of a lower level (Decisions 4-6): first the memory short,
    by requeueing the fewest `resume`-class `cpu_fill` jobs, then the cores still short (and the `cpu` cap's, when the job
    may run in `cpu`), by pausing the fewest jobs, the most fast cores among them. The cause in words when it cannot."""
    node = rules.node
    lower = [j for j in here if j.pausable
             and j.job_id not in stopping and levels.above(level, levels.effective(j.level, j.user, rules.floors))]
    if not lower:
        return "no lower-level CPU job runs"
    core_short, cap_short, mem_short = short.cores, short.cap, short.memory

    def fast(jobs: tuple[QueuedJob, ...]) -> int:  # fast cores a set frees, up to what the beneficiary can use
        return min(sum(fast_cores_held(j, node) for j in jobs), job.cpus)

    requeued: tuple[QueuedJob, ...] = ()
    if mem_short:
        pool = [j for j in lower if j.partition == Partition.CPU_FILL and j.job_class is JobClass.RESUME and j.mem_mb]
        found = fewest_jobs(
            pool, lambda j: j.mem_mb or 0, mem_short, lambda c: sum(j.mem_mb or 0 for j in c) >= mem_short,
            lambda j: (j.mem_mb, fast_cores_held(j, node)), fast)
        if found is None:
            return f"no resume-class lower-level job frees {mem_short} MB"
        requeued, core_short = found, max(0, core_short - sum(j.cpus for j in found))
    paused: tuple[QueuedJob, ...] = ()
    if core_short or cap_short:
        pool = [j for j in lower if j not in requeued]
        found = fewest_jobs(
            pool, lambda j: j.cpus, max(core_short, cap_short),
            lambda c: sum(j.cpus for j in c) >= core_short
            and sum(j.cpus for j in c if j.partition == Partition.CPU) >= cap_short,
            lambda j: (j.cpus, j.partition, fast_cores_held(j, node)), fast)
        if found is None:
            return f"lower-level CPU jobs cannot free {max(core_short, cap_short)} cores"
        paused = found
    return Room(suspend=tuple(j.job_id for j in paused), requeue=tuple(j.job_id for j in requeued),
                helping=job.job_id, level=level, memory_short=mem_short)


def _resume_room(
    here: list[QueuedJob], suspended: set[str], rules: RoomRules, paused_level: Mapping[str, Level | None],
) -> Room:
    """Suspended jobs to resume: highest level first, then the one paused for the higher level, then oldest, each once none of ITS
    cores is held by another job: slurm resumes a job on the cores it had and does not check them (23.11
    `_job_resume_test`; `job_resources.c`: "resumed and it's allocated resources are already in use by some other job");
    while a running job's cores are unknown nothing is resumed. A `cpu` job is resumed only within the partition's core
    cap, which slurm does not test on a resume either (26.05.6 `job_mgr.c` checks core specialisation only)."""
    on_cores = [j for j in here if j.state in ON_CORES]
    if any(not j.cores for j in on_cores):
        return Room()  # whose cores a running job holds is unknown: resuming could land on them
    busy = set().union(*(j.cores for j in on_cores))

    def order(j: QueuedJob) -> tuple[int, int, int]:
        asked = paused_level.get(j.job_id)  # None: a service job, or unknown: it outranks every level
        return (-levels.BAND[levels.effective(j.level, j.user, rules.floors)], -levels.rank(asked), int(j.job_id))

    cap_left = None if rules.cpu_cap is None else rules.cpu_cap - sum(j.cpus for j in on_cores if j.partition == Partition.CPU)
    resume = []
    for job in sorted((j for j in here if j.job_id in suspended), key=order):
        in_cap = job.partition != Partition.CPU or cap_left is None or job.cpus <= cap_left
        if job.cores and not job.cores & busy and in_cap:
            resume.append(job.job_id)
            busy |= job.cores
            if job.partition == Partition.CPU and cap_left is not None:
                cap_left -= job.cpus
    return Room(resume=tuple(resume))


def plan_room(
    queue: list[QueuedJob], suspended: set[str], rules: RoomRules,
    may_suspend: Mapping[str, frozenset[str] | None] | None = None, given_up: frozenset[str] = frozenset(),
    paused_level: Mapping[str, Level | None] | None = None, underway: Underway | None = None,
) -> Room:
    """Room for a waiting job on the one full node (D20 service jobs; D59 higher levels; the agent's step 3b, and
    `submit.py --service --dry-run`).

    Nothing new is planned, and nothing resumed, while a job room was made for still waits (Decision 8: its room goes
    back only when it is given up) or a job on the node is completing: a requeued job keeps its cores and memory while
    it saves (up to KillWait), and planning on would requeue or pause more jobs for the same need.

    Only jobs pending, or active on `rules.node` (or where slurm names no node), count: a job on a part-time machine
    holds none of this node's cores or memory. Beneficiaries are looked at in order, and the first that can be helped is:
    the first service job (by priority, then id) waiting for `Resources` only (another reason, such as a drained node or
    a limit, is not cores), not in `given_up`, that fits in the free memory and in `service_cores` (room from the `cpu`
    jobs `may_suspend[job]` allows: absent or None: any; empty: none, the owner's consent, D9; suspending frees no
    memory); then, when `rules.pause_lower`, the level beneficiaries (`_level_beneficiaries`) by effective level then id.
    Last come the jobs that begin or end work on another machine (`_driver_room`).
    A beneficiary that already fits is `Room.fits`: slurm starts it. With nobody to help, suspended jobs are resumed
    (`_resume_room`). With memory unknown nobody is given room. `paused_level[job]` is the level a suspended job was
    paused for (None: a service job, or unknown)."""
    now = underway or Underway()
    here = [j for j in queue if j.state == State.PENDING or (j.active and j.node in {rules.node.name, ""})]
    if any((j.state == State.PENDING and j.job_id in now.helping) or j.state == State.COMPLETING for j in here):
        return Room()
    free_cores, free_mb = free_room(here, rules.node.cpus, rules.node.jobs_mb)
    room = _service_room(here, rules, free_cores, free_mb, may_suspend or {}, given_up, now.stopping)
    if room is not None:
        return room
    unhelped: list[tuple[str, str]] = []
    for job, level in _level_beneficiaries(here, rules, given_up, now.held_below) if rules.pause_lower else []:
        if free_mb is None:
            unhelped.append((job.job_id, "memory in use is unknown"))
            continue
        short = _shortfall(job, here, rules, free_cores, free_mb)
        if not short:
            return Room(fits=job.job_id, unhelped=tuple(unhelped))
        made = _level_room(job, level, here, rules, short, now.stopping)
        if isinstance(made, Room):
            return replace(made, unhelped=tuple(unhelped))
        unhelped.append((job.job_id, made))
    if (room := _driver_room(here, suspended, rules, free_cores, free_mb, given_up, now)) is not None:
        return replace(room, unhelped=tuple(unhelped))
    return replace(_resume_room(here, suspended, rules, paused_level or {}), unhelped=tuple(unhelped))


def read_sidecar(job_id: str, user: str | None = None) -> dict[str, object] | None:
    """The job's record. Pass the job's slurm `user` whenever it is known: a record some other user wrote (anyone can
    create `jobs/<id>.json` for an id not yet issued) is then ignored. Legs a part-time machine ran are merged in
    (`remote_files`: only for a job accounting says ran there)."""
    record = read_json(sidecar_path(job_id), user)
    for path, _, owner in remote_files("jobs", f"{job_id}.json"):
        if user in (None, owner) and (remote := read_json(path)):
            record = merge_remote(record, remote)
    return record


@dataclass(frozen=True)
class Packing:
    """What `plan_packing` decides: copies of the job per card, the shards and cores to ask for (0 and 0: the whole
    card, with the cores the caller would give a whole-card job), and the line to print ("" when nothing is shared)."""

    level: int = 1
    shards: int = 0
    cores: int = 0
    line: str = ""
    bound: bool = False  # its cores are the fast ones only, as a whole-card job's (D46)


def plan_packing(
    *, gpu: site_config.Gpu, node: site_config.Node, record: Mapping[str, object] | None, peak_bytes: int | None,
    fraction: float | None, cpus_asked: int | None, explicit_level: int | None, margin: float,
) -> Packing:
    """How many copies of a named job share one card, and the shards and cores each asks for (D27-D30).

    level_compute: the level `sharing.py measure` recorded, when it was measured on this card type, node memory and
    shard count (else 1); `explicit_level` (`--max-jobs`) replaces it. level_memory: the node's jobs memory (times the
    site's `sharing_memory_fraction`, else 1) over the job's measured peak plus `margin`; peak unknown: 1.
    level_cores: the cores held for the card over `cpus_asked`, when given. The level is the smallest, at least 1;
    shards are `ceil(gpu.shards / level)`, so at most `level` copies fit, and cores follow one to one.
    """
    if not gpu.shards:
        return Packing()
    matches = record is not None and (
        record.get("gpu_type"), record.get("node_memory_mb"), record.get("shards")) == (gpu.type, node.real_memory_mb, gpu.shards)
    measured = int(record.get("level") or 1) if record is not None and matches else 1
    compute = explicit_level or measured
    memory = 1 if not peak_bytes else int((fraction or 1) * node.jobs_mb * 1048576 / (peak_bytes * (1 + margin)))
    held = node.cores_per_gpu or max(1, node.cpus // max(1, len(node.gpus)))
    cores_level = held // cpus_asked if cpus_asked else compute
    level = max(1, min(compute, memory, cores_level))
    if level <= 1:
        if explicit_level and explicit_level > 1:  # asked for sharing and not given it: say why, never fall back silently
            return Packing(line=f"asked {explicit_level} copies, but memory allows {memory if peak_bytes else 'unknown'} and "
                                f"cores allow {cores_level if cpus_asked else 'any'} -> the whole card")
        return Packing()
    shards = -(-gpu.shards // level)
    cores = -(-held * shards // gpu.shards)
    source = f"asked {explicit_level}" if explicit_level else f"measured {measured}"
    line = (f"level {level} ({source}; memory allows {memory if peak_bytes else 'unknown'}; "
            f"cores allow {cores_level if cpus_asked else 'any'}) -> --gres=shard:{shards} of {gpu.shards}, {cores} cores")
    return Packing(level, shards, cores, line)


def update_sidecar(job_id: str, **fields: object) -> None:
    """Merge fields into a job's sidecar (read, update, atomic write). Only this user's own record is merged into."""
    record = read_json(sidecar_path(job_id), current_user()) or {"job_id": job_id}  # not the copied-back legs
    record.update(fields)
    write_json(sidecar_path(job_id), record)


def record_queued_job(job_id: str, tool: str, **fields: object) -> None:
    """`update_sidecar` for a job `sbatch` has just queued: the job is real whatever happens here, so a record that
    cannot be written (another user's file in the way, a full disk) is a warning that names the job, not a crash."""
    try:
        update_sidecar(job_id, **fields)
    except OSError as error:
        print(f"[{tool}] WARNING: job {job_id} is queued but its record was not written ({error}); "
              "it runs, without a record", file=sys.stderr)


def needs_the_card(job: QueuedJob) -> bool:
    """A job the background services must step aside for: one that holds GPUs or shards of one, or any urgent job (design 3.2).

    Decided from what slurm says (`gres`), never from the job's sidecar: any user can leave a record under an id.
    """
    return job.partition == Partition.URGENT or job.uses_card


def pid_alive(pid: object) -> bool:
    if not isinstance(pid, int) or isinstance(pid, bool) or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except (ProcessLookupError, OverflowError):
        return False
    except PermissionError:  # alive, another user's
        return True
    return True


def lease_pids(lease_dir: Path, *, holding: bool = False) -> dict[int, str]:
    """Live lease records' pids and projects; `holding` leaves out waiters (a record with `requested_at`), which the
    lease protocol has not admitted yet. A folder this user cannot read holds no record it can see: {}."""
    pids: dict[int, str] = {}
    if not lease_folder_readable(lease_dir):
        return pids
    for path in lease_dir.glob("*.json"):
        record = read_json(path) or {}
        pid = record.get("pid")
        if pid_alive(pid) and not (holding and record.get("requested_at") is not None):
            pids[int(pid)] = str(record.get("project") or path.stem)
    return pids


def lease_folder_readable(lease_dir: Path) -> bool:
    """Whether this process can list the lease folder. A folder that does not exist is readable (nothing in it); one
    this user cannot search, or whose parent it cannot search (the lease folder in a home directory of mode 750), is
    not: the lease protocol's files cannot be seen from here at all."""
    try:
        with os.scandir(lease_dir):
            return True
    except PermissionError:
        return False
    except OSError:
        return True


def lease_source(lease_dir: Path | None = None) -> str:
    """Where `slurm_lease_admitted` reads the lease from, for the job log and the waiting reason."""
    lease_dir = lease_dir or LEASE_DIR
    if not lease_dir or lease_folder_readable(lease_dir):
        return "the lease file"
    return f"the keeper's state ({keeper_state_path()}): the lease folder {lease_dir} is not readable by {current_user()}"


def lease_visible(lease_dir: Path | None = None) -> bool:
    """Whether this user can tell if slurm holds the GPU lease: no lease on this site, a lease folder it can read, or
    the keeper's own state readable and written by the keeper's user (`slurm_lease_admitted` reads one of the two)."""
    lease_dir = lease_dir or LEASE_DIR
    if not lease_dir or lease_folder_readable(lease_dir):
        return True
    return bool(KEEPER_USER) and read_json(keeper_state_path(), user=KEEPER_USER) is not None


def slurm_lease_admitted(lease_dir: Path | None = None) -> bool:
    """Whether the keeper holds the GPU lease for slurm: a live pid and no outstanding request.

    Read from the lease file; a user who cannot search the lease folder reads the keeper's own state instead (its
    phase is admitted and its pid lives), a file only the site's keeper user may have written."""
    lease_dir = lease_dir or LEASE_DIR
    if not lease_dir:
        return False
    if lease_folder_readable(lease_dir):
        record = read_json(lease_dir / f"{LEASE_PROJECT}.json")
        return bool(record) and record.get("requested_at") is None and pid_alive(record.get("pid"))
    state = read_json(keeper_state_path(), user=KEEPER_USER) if KEEPER_USER else None
    return bool(state) and state.get("phase") == Phase.ADMITTED and pid_alive(state.get("keeper_pid"))


def boot_time() -> float:
    """When this boot began (`btime` in /proc/stat)."""
    for line in Path("/proc/stat").read_text(encoding="utf-8").splitlines():
        if line.startswith("btime "):
            return float(line.split()[1])
    return 0.0


def remove_quietly(path: Path) -> None:
    with contextlib.suppress(OSError):
        path.unlink(missing_ok=True)


#: How long `submit.py` waits for accounting before it sizes without history: a submission must not stall on slurmdbd.
SUBMIT_SACCT_S = 10


def _sacct_jobs(*selection: str, flags: tuple[str, ...] = ("-X", "-a"), timeout: float = 60) -> list[dict[str, object]] | None:
    """`sacct --json` records; `flags` default to one allocation record per job, every user's. None when sacct fails."""
    try:
        done = subprocess.run(["sacct", "--json", *flags, *selection], capture_output=True, text=True, timeout=timeout,
                              check=False)
        return json.loads(done.stdout)["jobs"] if done.returncode == 0 else None
    except (OSError, subprocess.TimeoutExpired, ValueError, KeyError, TypeError):
        return None


def completion_records(job_ids: Iterable[str] | None = None) -> dict[str, dict[str, str]] | None:
    """The latest accounting record of each job, `{id: {"JobId", "JobState", "Name", "UserId"}}`; without ids, every
    job of the last day. None when sacct does not answer (never mistaken for "no jobs ended").

    From `sacct --json`. These tools read slurm's jobcomp/filetxt log before, which writes a job name unescaped, so a
    name with a newline forged whole records (another user's job "FAILED"; measured on 23.11.4, review R). A time
    window alone can return an earlier leg of a requeued job (measured), so it only gives the ids, and `-j` their
    latest records. The keys keep the log's field names.
    """
    ids = sorted(set(job_ids)) if job_ids is not None else None
    if ids is None:
        recent = _sacct_jobs("-S", "now-1days")
        if recent is None:
            return None
        ids = sorted({str(job["job_id"]) for job in recent})
    if not ids:
        return {}
    latest = _sacct_jobs("-j", ",".join(ids))
    if latest is None:
        return None
    records: dict[str, dict[str, str]] = {}
    for job in latest:
        states = job.get("state", {}).get("current") or [""]
        records[str(job["job_id"])] = {"JobId": str(job["job_id"]), "JobState": states[0],
                                       "Name": str(job.get("name", "")), "UserId": str(job.get("user", ""))}
    return records


#: An unclean leg (crashed or pre-empted) counts towards `measured_peak_bytes(..., clean=False)` only after this long:
#: one that died while loading has not reached its working size.
UNCLEAN_MIN_S = TUNING.unclean_min_s


#: A sidecar `kind` for a sharing measurement's own jobs (`sharing.py`): never a real run.
SHARING_PROBE = "sharing_probe"


def own_records_where(match: Callable[[Mapping[str, object]], bool]) -> Iterator[dict[str, object]]:
    """This user's sidecar records that satisfy `match`, legs copied back from part-time machines merged in. Another
    user's file is ignored (it could understate a peak or forge a sharing level)."""
    me = current_user()
    remote = {job_id: path for path, job_id, owner in remote_files("jobs", "*.json") if owner == me}
    for path in (STATE_DIR / "jobs").glob("*.json"):
        record = read_json(path, me) or {}
        if not match(record):
            continue
        if path.stem in remote and (copied := read_json(remote[path.stem])):
            record = merge_remote(record, copied)
        yield record


#: The field of a job that stayed here though another machine was free (`staying.py`): {"free": [those machines], "at": when it was handed in}.
STAYED = "stayed"
#: The field of a job's record that says it drives an outside machine (`outside/files.py`).
OUTSIDE = "outside"
#: The field that says it may run on several machines, with its folder (`placement/record.py`).
PLACED = "placed"


def own_records(name: str) -> Iterable[dict[str, object]]:
    """This user's sidecar records of jobs called `name` (see `own_records_where`)."""
    return own_records_where(lambda record: record.get("name") == name)


def measured_sharing(name: str) -> dict[str, object] | None:
    """The `sharing` mapping of this user's newest record called `name` that has one (`sharing.py measure`), else None."""
    found = [r for r in own_records(name) if isinstance(r.get("sharing"), dict)]
    newest = max(found, key=lambda r: int(r["sharing"].get("measured_at") or r.get("submitted_at") or 0), default=None)
    return None if newest is None else newest["sharing"]


#: Memory and cores from history (D35): the highest of this many newest clean runs, so one light run cannot shrink the next.
HISTORY_RUNS = TUNING.history_runs


def _clean(leg: Mapping[str, object]) -> bool:
    return leg.get("exit") == 0 and not leg.get("signals")


def measured_peak_bytes(name: str, *, clean: bool = True) -> int | None:
    """The HIGHEST footprint (GPU plus CPU side) of the `HISTORY_RUNS` newest runs called `name` that finished cleanly
    (exit 0, no signal), as Kubernetes' Vertical Pod Autoscaler sizes from a high percentile of history, not the
    latest sample (D35): with the newest run alone, a light run (a short test, an easy input) sized the next full one.

    Only this user's own sidecars count: another user's file with the name could understate the peak, and a crashed
    or pre-empted leg stopped early, so its peak is too low to size the next run on. With `clean=False` (used only when
    no clean run exists) it is instead the LARGEST peak of any leg that ran `UNCLEAN_MIN_S` or longer: a lower bound,
    but far closer than the whole box a re-queued job otherwise asks for (2026-10-25: a re-queue after a crash asked
    for the whole box and sat idle beside a 27 GB job with 75 GB free).
    """
    peaks = run_peaks(own_records(name), clean=clean)
    return max((peak.total for peak in (newest_peaks(peaks) if clean else peaks)), default=None)


def newest_peaks(peaks: Iterable[RunPeak]) -> list[RunPeak]:
    """The `HISTORY_RUNS` newest runs (ties broken by the larger peak): the window a size is judged on (D35)."""
    return sorted(peaks, key=lambda peak: (peak.ended, peak.total), reverse=True)[:HISTORY_RUNS]


@dataclass(frozen=True)
class RunPeak:
    """One run's (clean) or one leg's (unclean) footprint: when it ended, GPU plus CPU side bytes, and its record."""

    ended: int
    total: int
    record: Mapping[str, object]


def run_peaks(records: Iterable[Mapping[str, object]], *, clean: bool) -> list[RunPeak]:
    """The footprints in `records`, as `measured_peak_bytes` reads them: a sharing probe is skipped (its total is over
    several copies at once and must never size a real job); with `clean` one per record, the highest total and latest
    end of its clean legs (a job requeued after one clean leg is still one run); otherwise one per leg that ran
    `UNCLEAN_MIN_S` or longer."""
    found: list[RunPeak] = []
    for record in records:
        if record.get("kind") == SHARING_PROBE:
            continue
        legs: list[tuple[int, int]] = []
        for leg in legs_here(record):
            if "peak_gpu_mib" not in leg or (clean and not _clean(leg)):
                continue
            try:
                total = int(float(leg["peak_gpu_mib"]) * 1024 * 1024) + int(leg.get("peak_mem_bytes") or 0)
                ended = int(leg.get("ended_at") or 0)
                started = leg.get("started_at")
                ran = ended - (ended if started is None else int(started))
            except (TypeError, ValueError):
                continue
            if clean or ran >= UNCLEAN_MIN_S:
                legs.append((ended, total))
        if clean and legs:
            legs = [(max(e for e, _ in legs), max(total for _, total in legs))]
        found += [RunPeak(e, total, record) for e, total in legs]
    return found


@dataclass(frozen=True)
class MemoryKill:
    """A run killed for memory: slurm's OUT_OF_MEMORY, or the host's OOM guard (`killed_by` in its leg)."""

    job_id: str
    asked_mb: int | None  # the memory it was given, in slurm MB (2^20 bytes); 0: the whole box (`--mem 0`); None: unknown
    by: str  # what killed it, for the line `submit.py` prints
    used_mb: int | None = None  # what it held when the stop-gap stopped it, in slurm MB; None for any other kill
    count: float | None = None  # the killed run's `size.count` (its declared size) when its record has one


class MemoryStopEnd(StrEnum):
    """How a memory stop ended the job (the `ended` field of a MEMORY_STOP event)."""

    BY_WRAPPER = "by_wrapper"
    BY_SCANCEL = "by_scancel"
    NOT_ENDED = "not_ended"


def memory_kill(name: str) -> MemoryKill | None:
    """The newest run called `name` killed for memory (see `memory_kill_in`)."""
    return memory_kill_in(list(own_records(name)))


def memory_kill_in(records: list[Mapping[str, object]]) -> MemoryKill | None:
    """The newest run among `records` killed for memory, when no clean run of the name ended after it (D35: the next ask
    is then bumped above what it was given); None otherwise. Only this user's own records count, as for
    `measured_peak_bytes`. The newest kill decides, whatever it was given: an older kill with less never stands in.

    The guard's kills are in the job's legs; slurm's own (the job's memory limit) only in accounting, asked once for
    the runs that ended after the newest clean one and did not finish cleanly. What it was given is the record's
    what accounting says slurm allocated, else the record's `--mem`. A whole-box job (`--mem 0`) therefore reads as the
    node's memory that slurm allocated, not 0, so `resolve_mem`'s whole-box branch no longer fires for a kill (harmless:
    the ask is bumped from the real figure)."""
    records = [r for r in records if r.get("kind") != SHARING_PROBE and r.get("job_id")]

    def ended(record: Mapping[str, object]) -> int:
        times = [leg.get("ended_at") for leg in record_legs(record)] + [record.get("submitted_at")]
        return max((int(t) for t in times if isinstance(t, int | float)), default=0)

    newest_clean = max((ended(r) for r in records if any(_clean(leg) for leg in record_legs(r))), default=0)
    unclean = {str(r["job_id"]): r for r in records if ended(r) > newest_clean and not any(_clean(leg) for leg in record_legs(r))}
    if not unclean:
        return None
    accounting = {str(job.get("job_id")): job
                  for job in _sacct_jobs("-j", ",".join(sorted(unclean)), timeout=SUBMIT_SACCT_S) or []}
    kills: list[tuple[int, str, str, int | None]] = []  # (ended, job id, by, used_mb)
    for job_id, record in unclean.items():
        job = accounting.get(job_id, {})
        stop = next((e for e in reversed(agent_notices(job_id, frozenset({EventAction.MEMORY_STOP})))
                     if e.at // 10**9 >= newest_clean and isinstance(e.fields.get("total"), int | float)), None)
        if stop is not None:
            kills.append((ended(record), job_id, "the memory stop-gap", math.ceil(float(stop.fields["total"]) / SLURM_MB)))
            continue
        guard = next((leg["killed_by"] for leg in record_legs(record) if isinstance(leg.get("killed_by"), dict)), None)
        if guard is not None:
            by = f"the host's OOM guard ({guard.get('guard') or 'earlyoom'})"
        elif "OUT_OF_MEMORY" in (job.get("state", {}).get("current") or []):
            by = "slurm (OUT_OF_MEMORY: it passed its memory limit)"
        else:
            continue
        kills.append((ended(record), job_id, by, None))
    if not kills:
        return None
    _, job_id, by, used_mb = max(kills, key=lambda kill: kill[:2])
    record, job = unclean[job_id], accounting.get(job_id, {})
    allocated = next((t.get("count") for t in job.get("tres", {}).get("allocated", []) if t.get("type") == "mem"), None)
    try:
        asked_mb = int(allocated) if allocated is not None else mem_mb(str(record["mem"])) if record.get("mem") is not None else None
    except (ValueError, KeyError, TypeError):
        asked_mb = None  # not slurm notation, or accounting does not say
    size = record.get("size")
    count = size.get("count") if isinstance(size, dict) else None
    return MemoryKill(job_id, asked_mb, by, used_mb, float(count) if isinstance(count, int | float) else None)


#: Scaling a peak in proportion to a declared size bounds it only when memory grows no faster than linearly with the
#: size; beyond twice the largest measured size that is too much to assume, so no figure is given (D48).
SIZE_EXTRAPOLATION_LIMIT = TUNING.size_extrapolation_limit


@dataclass(frozen=True)
class SizeFigure:
    """Memory from a declared size (D48): the peak to size from (None: no figure), how it was found, and the newest
    memory kill at the size or above with no clean run since (its bump applies, as `memory_kill`'s does by name)."""

    base_bytes: int | None
    line: str
    kill: MemoryKill | None = None


def declared_size(record: Mapping[str, object]) -> tuple[float, str] | None:
    """A record's `--size` (count, unit), None when it has none or it is malformed."""
    size = record.get("size")
    if not isinstance(size, dict):
        return None
    count, unit = size.get("count"), size.get("unit")
    if isinstance(count, int | float) and math.isfinite(count) and count > 0 and isinstance(unit, str) and unit:
        return float(count), unit
    return None


def record_uses_card(record: Mapping[str, object]) -> bool:
    """Whether a record's job used a card (a shard job is recorded with `gpus` 1)."""
    gpus = record.get("gpus")
    return isinstance(gpus, int) and gpus > 0


def size_memory(project: str, unit: str, card: bool, count: float) -> SizeFigure | None:
    """D48: the peak a job of `project` declaring `count` of `unit` should be sized from, from this user's clean runs of
    the same project, unit and card use (the project declares them comparable; nothing is inferred from names).

    P(c) is the highest peak of the `HISTORY_RUNS` newest runs at count c. When a measured count c* >= `count` exists
    (the smallest such), the base is the highest P(c) for c <= c*: an upper bound when peak does not fall as the count
    grows, and never below a smaller measured count when the data say otherwise. Above every measured count, within
    `SIZE_EXTRAPOLATION_LIMIT` times the largest (cmax), it is max(P(cmax) * count / cmax, every P): an upper bound when
    peak(c) = a + b*c with a, b >= 0. Beyond that, no figure. None when no run of the unit is known at all.

    `kill` is the newest run of the unit killed for memory at a count at most `count`, with no clean run of the unit
    ended since: when peak does not fall as the count grows, a run killed at c says peak(n) passed its ask for every
    n >= c, and says nothing for a smaller n (D48, kill rule corrected by the owner 2026-11-12)."""
    records = list(own_records_where(lambda r: r.get("project") == project and record_uses_card(r) == card
                                     and (declared_size(r) or (0.0, ""))[1] == unit))
    if not records:
        return None
    by_count: dict[float, list[RunPeak]] = {}
    for peak in run_peaks(records, clean=True):
        size = declared_size(peak.record)
        if size is not None:
            by_count.setdefault(size[0], []).append(peak)
    highest = {c: max(p.total for p in newest_peaks(peaks)) for c, peaks in by_count.items()}
    kill = memory_kill_in([r for r in records if any(_clean(leg) for leg in record_legs(r))  # every clean run counts
                           or (declared_size(r) or (math.inf, ""))[0] <= count])  # against a kill at a count <= n
    said = f"{project} {unit!r} runs"
    if not highest:
        return SizeFigure(None, f"no clean {said} yet", kill)
    above = [c for c in highest if c >= count]
    if above:
        at = min(above)
        base = max(total for c, total in highest.items() if c <= at)
        return SizeFigure(base, f"{count:g} {unit}; {said}: {at:g} -> {highest[at] / GB:.1f} GB peak", kill)
    largest = max(highest)
    if count > SIZE_EXTRAPOLATION_LIMIT * largest:
        return SizeFigure(None, f"{count:g} {unit} is more than {SIZE_EXTRAPOLATION_LIMIT:g} times the largest of the "
                                f"{said} ({largest:g}), too far to scale", kill)
    base = max(math.ceil(highest[largest] * count / largest), *highest.values())
    return SizeFigure(base, f"{count:g} {unit}, scaled from {said}: {largest:g} -> {highest[largest] / GB:.1f} GB peak", kill)


#: The earliest start time sacct accepts: its window bounds which jobs are searched, and history is wanted whole.
_SACCT_EPOCH = "1970-01-01T00:00:00"


def measured_cores(job_name: str) -> tuple[float, int] | None:
    """(the HIGHEST average cores in use, how many runs) over this user's `HISTORY_RUNS` newest COMPLETED jobs called
    `job_name` (slurm's whole name, `project:class:name`); None when accounting does not answer or none completed with
    a wall time. Average cores = core time over wall time.

    Asked of sacct WITHOUT `-X`: the allocation-only record reports no core time at all (TotalCPU 0 for job 1717 with
    `-X`, 6,775 s without; slurm 26.05.5, 2026-11-07); the job's record then sums its steps'. With `-s` sacct needs both
    ends of the window, or it reports nothing."""
    jobs = _sacct_jobs("-u", current_user(), "--name", job_name, "-s", "CD", "-S", _SACCT_EPOCH, "-E", "now", flags=(),
                       timeout=SUBMIT_SACCT_S)
    runs: list[tuple[int, float]] = []
    for job in jobs or []:
        try:
            times = job["time"]
            elapsed, total = int(times["elapsed"]), times["total"]
            core_s = int(total["seconds"]) + int(total["microseconds"]) / 1e6
            end = int(times["end"])
        except (KeyError, TypeError, ValueError):
            continue
        if job.get("name") == job_name and elapsed > 0:
            runs.append((end, core_s / elapsed))
    newest = sorted(runs, reverse=True)[:HISTORY_RUNS]
    return (max(average for _, average in newest), len(newest)) if newest else None


def measured_run_cores(name: str) -> tuple[float, int] | None:
    """(the HIGHEST average cores in use, how many runs) over this user's `HISTORY_RUNS` newest clean runs called `name`,
    from the job wrapper's own report (D37 `usage.cores_avg`, timed around the command alone). For GPU jobs (D46):
    slurm's elapsed time also holds the in-job wait for the card, which `measured_cores` would count as idle cores."""
    found: list[tuple[int, float]] = []
    for record in own_records(name):
        if record.get("kind") == SHARING_PROBE:
            continue
        legs = []
        for leg in legs_here(record):
            usage = leg.get("usage")
            if not _clean(leg) or not isinstance(usage, dict) or usage.get("cores_avg") is None:
                continue
            try:
                legs.append((int(leg.get("ended_at") or 0), float(usage["cores_avg"])))
            except (TypeError, ValueError):
                continue
        if legs:  # one run, however many legs
            found.append((max(e for e, _ in legs), max(c for _, c in legs)))
    newest = sorted(found, reverse=True)[:HISTORY_RUNS]
    return (max(c for _, c in newest), len(newest)) if newest else None


def run_slurm(command: list[str]) -> int:
    """Run a slurm command; on failure print slurm's own message. Returns its exit status."""
    done = subprocess.run(command, capture_output=True, text=True, check=False)
    if done.returncode != 0:
        print(done.stderr.strip() or done.stdout.strip() or f"{command[0]} failed", file=sys.stderr)
    return done.returncode


def node_state() -> str:
    """The full node's state and reason (`ReturnToService=1` leaves it DOWN after a reboot); a part-time machine is not it."""
    try:
        full = ",".join(node.name for node in site_config.load().full_nodes)
    except site_config.SiteError:
        full = ""
    done = subprocess.run(["sinfo", "-h", "-N", *(["-n", full] if full else []), "-o", "%T|%E"],
                          capture_output=True, text=True, check=False)
    return done.stdout.splitlines()[0] if done.returncode == 0 and done.stdout else "unknown (sinfo failed)"


class EventAction(StrEnum):
    """What happened to a job, as recorded in `STATE_DIR/events/`."""

    PAUSE = "pause"
    RESUME = "resume"
    KILL = "kill"
    URGENT_HOLD = "urgent_hold"
    RELEASE = "release"
    FAILED = "failed"
    PUSH_BACK = "push_back"  # node_check.py requeued a job to free memory on a part-time machine
    LAUNCH_REFUSED = "launch_refused"  # the wrapper found a part-time machine unfit for the job at launch and requeued it
    IDLE = "idle"  # the agent found this job on one side of a waste finding (D40): waiting beside, or holding what is needed
    OVER_ASK = "over_ask"  # the agent found this job holding more memory than it asked for
    MEMORY_STOP = "memory_stop"  # the agent stopped this job because the host was out of memory
    GAVE_WAY = "gave_way"  # the agent paused, requeued or resumed this job for a higher-level one (D59)


class GaveWay(StrEnum):
    """How a job gave way (the `how` field of a `gave_way` event)."""

    PAUSED = "paused"
    REQUEUED = "requeued"  # requeued and held (`scontrol requeuehold`), released once nothing waits above it
    RESUMED = "resumed"
    HELD = "held"  # held while a job that ranks above it waits for room or keeps it


@dataclass(frozen=True)
class Event:
    """One event file. `actor` is the file's owner, read from `stat`, never from the content."""

    job: str
    action: str
    actor: str
    at: int  # time_ns, from the file name
    fields: dict[str, object] = field(default_factory=dict)


AGENT_NOTICES = frozenset({EventAction.IDLE, EventAction.OVER_ASK, EventAction.MEMORY_STOP, EventAction.GAVE_WAY})


def is_agent_notice(event: Event, kinds: frozenset[EventAction]) -> bool:
    """A finding of one of `kinds` the agent recorded (D41). The events folder is open to every user, so only a file
    the agent's own user (or root) wrote counts: anyone else's is a forgery and is ignored."""
    return (event.action in kinds and event.actor in {SLURM_USER, "root"}
            and isinstance(event.fields.get("message"), str))


def agent_notices(job_id: str, kinds: frozenset[EventAction]) -> list[Event]:
    """The findings of `kinds` the agent recorded on a job, oldest first."""
    return [e for e in events(job_id) if is_agent_notice(e, kinds)]


def write_event(job_id: str, action: EventAction, **fields: object) -> Path:
    """Record an event as `events/<job>-<time_ns>-<action>.json` (0644; the directory is sticky and shared)."""
    at = time.time_ns()
    path = STATE_DIR / "events" / f"{job_id}-{at}-{action}.json"
    write_json(path, {"job": job_id, "action": str(action), "at": at, **fields})
    return path


#: The field of a job's own pause that tells of its run on another machine (`RunThere`), which goes on without it.
RUN = "run"


@dataclass(frozen=True)
class RunThere:
    """What everybody may know of a run on another machine that nobody here watches while its job holds itself."""

    since: float  # when it began to work there, or to wait in that machine's own queue
    works: bool  # at the last look; False: it waited there, or its machine was away
    stays: bool  # a pause of the job does not end it: its results come only at its own end

    @classmethod
    def parse(cls, raw: object) -> RunThere | None:
        if not isinstance(raw, dict) or not isinstance(raw.get("since"), int | float):
            return None
        return cls(float(raw["since"]), raw.get("works") is True, raw.get("stays") is True)


def forget_looks(job_id: str, *, but: Path) -> None:
    """Delete this user's earlier pauses of the job that tell of a run left alone (`RUN`); `but`: the newest."""
    for path in (STATE_DIR / "events").glob(f"{job_id}-*-{EventAction.PAUSE}.json"):
        if path != but and RUN in (read_json(path, current_user()) or {}):
            remove_quietly(path)


def _user_name(uid: int) -> str:
    try:
        return pwd.getpwuid(uid).pw_name
    except KeyError:
        return str(uid)


def current_user() -> str:
    return _user_name(os.getuid())


def _owner(path: Path) -> str:
    return _user_name(path.lstat().st_uid)  # a symlink is its creator's, never its target's owner's


def events(job_id: str | None = None) -> list[Event]:
    """Every event (of one job, if given), oldest first. Who did it comes from file ownership alone; for a file copied
    back from a part-time machine, from the user accounting gives that job (`remote_files`)."""
    pattern = "*.json" if job_id is None else f"{job_id}-*.json"
    candidates = [(path, None) for path in (STATE_DIR / "events").glob(pattern)]
    candidates += [(path, owner) for path, _, owner in remote_files("events", pattern)]
    found = []
    for path, copied_owner in candidates:
        match = re.fullmatch(r"(.+)-(\d+)-([a-z_]+)\.json", path.name)
        if not match or (job_id is not None and match[1] != job_id):
            continue  # judged by the name before the file is opened
        record = read_json(path)
        if record is None:
            continue
        extra = {k: v for k, v in record.items() if k not in {"job", "action", "at"}}
        try:
            found.append(Event(match[1], match[3], copied_owner or _owner(path), int(match[2]), extra))
        except OSError:
            continue
    return sorted(found, key=lambda event: event.at)


#: A container's labels never change, so each is asked of docker once (the job wrapper asks every sample).
_LABELS: dict[tuple[str, str], str] = {}


#: Where a docker daemon listens by default; a user who cannot open either is not using docker.
DOCKER_SOCKETS = (Path("/var/run/docker.sock"), Path("/run/docker.sock"))
DOCKER_TIMEOUT_S = 5  # a hung docker daemon must not hold the agent's step; `container_label` answers "" then


def _docker_label(container_id: str, label: str) -> str:
    if (container_id, label) in _LABELS:
        return _LABELS[container_id, label]
    done = subprocess.run(
        ["docker", "inspect", "-f", f'{{{{index .Config.Labels "{label}"}}}}', container_id],
        capture_output=True,
        text=True,
        timeout=DOCKER_TIMEOUT_S,
        check=False,
    )
    if done.returncode != 0:  # docker down or the container gone: not remembered, asked again next time
        return ""
    _LABELS[container_id, label] = value = done.stdout.strip()
    return value


_DOCKER_SCOPE = re.compile(r"/docker-([0-9a-f]{64})\.scope$")


def container_label(cgroup: str, label: str, runner: Callable[[str, str], str] = _docker_label) -> str:
    """The `label` of the docker container whose scope ends `cgroup`; "" if it is not one or docker fails."""
    match = _DOCKER_SCOPE.search(cgroup)
    if not match:
        return ""
    try:
        return runner(match[1], label)
    except (OSError, subprocess.SubprocessError):
        return ""


CGROUP_ROOT = Path("/sys/fs/cgroup")
#: The docker label a job's containers carry (`slurm-job=<SLURM_JOB_ID>`): counted with the job, excused by the audit
#: while it runs, removed by slurm's Epilog when its allocation is released (README "A job's docker containers").
JOB_LABEL = "slurm-job"
_CONTAINER_ID = re.compile(r"[0-9a-f]{64}")
_DIGITS = re.compile(r"[0-9]+")  # ASCII only: str.isdigit() accepts "²", which int() refuses
#: The id docker shows in `docker ps`, and every log line here names a container by.
SHORT_ID = 12


class MemoryFile(StrEnum):
    """The cgroup v2 memory files read for a container."""

    CURRENT = "memory.current"
    PEAK = "memory.peak"


@dataclass(frozen=True)
class JobContainer:
    """A docker container labelled `slurm-job=<job id>`."""

    id: str  # 64 hex digits
    job_id: str
    created: float  # epoch seconds
    cgroup: str  # its main process's cgroup as /proc/<pid>/cgroup names it; "" when it is not running

    @property
    def short(self) -> str:
        return self.id[:SHORT_ID]

    def of_run(self, job: QueuedJob) -> bool:
        """It belongs to `job`'s current run: labelled with the job and made at or after slurm's start of the run (one
        left by an earlier run of the same id, after a requeue, is not this run's)."""
        return self.job_id == job.job_id and self.created >= job.start


def container_runtime(site: site_config.Site | None = None) -> site_config.ContainerRuntime:
    """The runtime that lists this machine's job containers: docker, or the account's own podman in a user-mode install
    (rootless podman containers are the account's, so only that account sees them); docker when no site file is found."""
    try:
        site = site or site_config.load()
    except site_config.SiteError:
        return site_config.ContainerRuntime.DOCKER
    return site.job_container_runtime


def _created_epoch(text: str) -> float:
    """A container's creation time: epoch seconds (podman's `.Created.Unix`) or docker's ISO 8601 text."""
    try:
        return float(text)
    except ValueError:
        return datetime.fromisoformat(text).timestamp()


def job_containers(job_id: str | None = None, *, since: float = 0.0, run: Callable[..., subprocess.CompletedProcess] | None = None,
                   proc: Path = Path("/proc"), runtime: site_config.ContainerRuntime | None = None) -> list[JobContainer] | None:
    """The containers labelled `slurm-job` (`= job_id` when given) created at or after `since`; None when the runtime is
    absent, refuses (no permission) or does not answer, so a caller counts and excuses nothing rather than guess."""
    run = run or subprocess.run
    runtime = runtime or container_runtime()
    label = JOB_LABEL if job_id is None else f"{JOB_LABEL}={job_id}"
    # the labels come last and as JSON: their values are whatever the container's creator chose, and JSON escapes a
    # newline or "|" that would otherwise forge a line for another container
    fmt = "{{.Id}}|{{.Created}}|{{.State.Pid}}|{{json .Config.Labels}}"
    if runtime is site_config.ContainerRuntime.PODMAN:  # podman's .Created is a Go time, which prints in no ISO form; its Unix method is a number
        fmt = fmt.replace("{{.Created}}", "{{.Created.Unix}}")
    try:
        listed = run([runtime, "ps", "-aq", "--no-trunc", "--filter", f"label={label}"], capture_output=True, text=True,
                     timeout=DOCKER_TIMEOUT_S, check=False)
        if listed.returncode != 0:
            return None
        ids = [i for i in listed.stdout.split() if _CONTAINER_ID.fullmatch(i)]
        if not ids:
            return []
        # every line inspect prints counts even when it exits 1: a container gone between the two calls is just absent
        shown = run([runtime, "inspect", "-f", fmt, *ids], capture_output=True, text=True, timeout=DOCKER_TIMEOUT_S, check=False)
    except (OSError, subprocess.SubprocessError):
        return None
    if shown.returncode != 0 and not (shown.stdout or "").strip():
        return None  # inspect failed as a whole: not "no containers"
    found, wanted = [], set(ids)
    for line in (shown.stdout or "").splitlines():
        cid, created, pid, labels = (line.split("|", 3) + ["", "", ""])[:4]
        try:
            when, owner = _created_epoch(created), json.loads(labels).get(JOB_LABEL)
        except (ValueError, AttributeError):
            continue
        if cid not in wanted or not isinstance(owner, str) or not _DIGITS.fullmatch(owner) or not _DIGITS.fullmatch(pid) \
                or when < since:
            continue
        wanted.discard(cid)  # one record per id that `docker ps` listed, never more
        found.append(JobContainer(cid, owner, when, cgroup_of(int(pid), proc) if int(pid) else ""))
    return found


def this_host() -> str:
    """This machine's short host name, which the site file's node names are (D2)."""
    return socket.gethostname().split(".")[0]


def within(cgroup: str, scope: str) -> bool:
    """`cgroup` is `scope` or below it (a container that makes sub-cgroups puts its processes one level down)."""
    return bool(scope) and (cgroup == scope or cgroup.startswith(f"{scope}/"))


#: The labelled containers of this node, written by the root health check (`node_check.py`) each run, for readers that
#: cannot ask docker themselves (the agent runs as SlurmUser; a job's user may be outside the docker group).
CONTAINER_MAP = Path("/run/gpujobs/containers.json")
#: A map older than this is not used: the health check that writes it has stopped.
CONTAINER_MAP_MAX_AGE_S = 600


def node_containers(path: Path | None = None, owner: str = "root", now: Callable[[], float] = time.time) -> list[JobContainer] | None:
    """The containers in the health check's map, when it is `owner`'s and fresh; None otherwise (no health check here,
    or it stopped), so the caller falls back to docker or counts nothing."""
    raw = read_json(path or CONTAINER_MAP, owner)
    at, entries = (raw or {}).get("at"), (raw or {}).get("containers")
    if not isinstance(at, int) or not isinstance(entries, list) or not 0 <= now() - at <= CONTAINER_MAP_MAX_AGE_S:
        return None
    found = []
    for e in entries:
        try:
            container = JobContainer(str(e["id"]), str(e["job_id"]), float(e["created"]), str(e["cgroup"]))
        except (TypeError, KeyError, ValueError):
            continue
        if _CONTAINER_ID.fullmatch(container.id) and _DIGITS.fullmatch(container.job_id):
            found.append(container)
    return found


def known_containers() -> list[JobContainer] | None:
    """This node's labelled containers: the root health check's map when fresh, else docker itself (None when neither
    answers)."""
    mapped = node_containers()
    return mapped if mapped is not None else job_containers()


def cgroup_of(pid: int, proc: Path = Path("/proc")) -> str:
    """The cgroup v2 path a process is in (`/proc/<pid>/cgroup`), "" when it cannot be read."""
    try:
        return (proc / str(pid) / "cgroup").read_text(encoding="utf-8").strip().split("::", 1)[-1]
    except OSError:
        return ""


def cgroup_pids(cgroup: Path) -> set[int]:
    pids: set[int] = set()
    for procs in cgroup.rglob("cgroup.procs"):
        try:
            pids |= {int(pid) for pid in procs.read_text(encoding="utf-8").split()}
        except (OSError, ValueError):
            continue
    return pids


def read_int(path: Path) -> int | None:
    try:
        return int(path.read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        return None


def flat_key(path: Path, key: str) -> int | None:
    """One value of a flat-keyed cgroup file (`cpu.stat` usage_usec, `memory.events` oom_kill); None when unreadable."""
    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            name, _, value = line.partition(" ")
            if name == key:
                return int(value)
    except (OSError, ValueError):
        pass
    return None


class Stall(StrEnum):
    """A line of a cgroup's pressure stall file (`memory.pressure`, the kernel's PSI): time in which some of its tasks
    waited for the resource, or all of its non-idle tasks at once."""

    SOME = "some"
    FULL = "full"


def stall_usec(path: Path, line: Stall) -> int | None:
    """Total microseconds of one line of a pressure stall file (`some avg10=0.00 avg60=0.00 avg300=0.00 total=N`);
    None when unreadable, as on a kernel without PSI."""
    try:
        for row in path.read_text(encoding="utf-8").splitlines():
            name, *fields = row.split()
            if name == line:
                return int(dict(f.split("=", 1) for f in fields)["total"])
    except (OSError, ValueError, KeyError):
        pass
    return None


GB, MB = 10**9, 10**6  # decimal, as every size shown to people


def size_text(n_bytes: float) -> str:
    """A size for people: decimal GB, or MB below one GB."""
    return f"{n_bytes / GB:.1f} GB" if n_bytes >= GB else f"{n_bytes / MB:.0f} MB"


def held_bytes(cgroup: Path) -> int | None:
    """What a cgroup holds that the host cannot take back: `memory.current` less the page cache it could drop
    (`file` less `shmem`, which is cache but not droppable), floored at 0; None when either file cannot be read."""
    current = read_int(cgroup / "memory.current")
    cache, shmem = flat_key(cgroup / "memory.stat", "file"), flat_key(cgroup / "memory.stat", "shmem")
    if current is None or cache is None or shmem is None:
        return None
    return max(0, current - (cache - shmem))


def card_bytes(usage: Mapping[int, float], pids: Iterable[int]) -> int:
    """GPU memory (bytes) of `pids`, from `gpu_usage()`'s MiB per pid; a pid not on the card adds nothing."""
    return int(sum(usage[pid] for pid in set(pids) if pid in usage) * SLURM_MB)


def job_cgroup(job: QueuedJob, cgroup_root: Path = CGROUP_ROOT) -> Path | None:
    """The job's cgroup under slurm's scope: `job_<id>` in `<node>_slurmstepd.scope` (23.11), its SLUID in
    `slurmstepd.scope` (26.05); None on another node."""
    names = [f"job_{job.job_id}", *([job.sluid] if job.sluid else [])]
    return next((path for name in names for path in cgroup_root.glob(f"system.slice/*slurmstepd.scope/{name}")), None)


@dataclass(frozen=True)
class JobMemory:
    """What one running job takes from the host: memory its cgroup holds plus the card memory of its own processes."""

    job_id: str
    user: str
    name: str
    start: int  # slurm's start time of the run (epoch s)
    held: int  # bytes (`held_bytes`)
    card: int  # bytes (`card_bytes`)
    ask: int  # bytes the job asked for (its `memory.max`; the jobs' share when that is unlimited)
    estimated: bool = False  # `card` was worked out while nvidia-smi was silent (`memory_guard.with_driver_growth`)

    @property
    def total(self) -> int:
        return self.held + self.card

    @property
    def excess(self) -> int:
        return self.total - self.ask

    @classmethod
    def measure(cls, job: QueuedJob, cgroup: Path, usage: Mapping[int, float], jobs_memory: int) -> JobMemory | None:
        """None when the cgroup's memory cannot be read. Card memory counts the cgroup's own processes only: a docker
        label is set by the job's user, so a forged one would put another job's card memory on this one."""
        held = held_bytes(cgroup)
        if held is None:
            return None
        ask = read_int(cgroup / "memory.max")  # the literal `max` (no limit) does not parse
        return cls(job.job_id, job.user, job.name, job.start, held, card_bytes(usage, cgroup_pids(cgroup)),
                   jobs_memory if ask is None else ask)


# Sizing arithmetic shared by `submit.py` (--mem auto, cores from history) and the job wrapper's end-of-run advice
# (D37), so the two cannot drift apart. Here, not in submit.py: the wrapper must not import submit (submit imports
# audit, which imports the wrapper).

#: --mem auto: the measured peak, plus this share, rounded up to whole G.
AUTO_MARGIN = TUNING.auto_margin
#: After a run killed for memory (D35): the next ask is at least this many times what it was given ...
OOM_BUMP_RATIO = TUNING.oom_bump_ratio
#: ... and at least this many slurm MB (2^20 bytes) more: the Vertical Pod Autoscaler's OOMBumpUpRatio and OOMMinBumpUp.
OOM_MIN_BUMP_MB = TUNING.oom_min_bump_mb
#: Cores from a job's use (D35, D37): the average in use, times this, rounded up.
CORES_MARGIN = TUNING.cores_margin
#: Slurm's G is 1024 of its MB.
MB_PER_G = 1024


def bumped_mem_mb(asked_mb: float, used_mb: float | None = None) -> float:
    """The least a run killed for memory with `asked_mb` slurm MB given should ask for next time (D35), and never below
    what it was measured to use plus `AUTO_MARGIN` when that is known (a stop-gap stop counts host + card, D44)."""
    return max(asked_mb + OOM_MIN_BUMP_MB, asked_mb * OOM_BUMP_RATIO, (used_mb or 0) * (1 + AUTO_MARGIN))


def mem_option(mb: float, most_mb: int | None) -> str:
    """`--mem` for `mb` slurm MB, rounded up to whole G; "0" (the whole box) when that is more than any node gives jobs
    (`most_mb`, None when unknown), which slurm would refuse."""
    whole_g = max(1, math.ceil(mb / MB_PER_G))  # never "0G": slurm reads --mem 0 as the whole box
    return "0" if most_mb is not None and whole_g * MB_PER_G > most_mb else f"{whole_g}G"


def nvidia_smi(*arguments: str, timeout: float) -> str | None:
    """What `nvidia-smi` printed; None when it is missing, fails or does not answer in `timeout` seconds.

    `subprocess.run(timeout=...)` is not enough: after its limit it kills the child and then waits for it without one,
    and a process held inside a stuck driver cannot die. 2026-12-23: the driver stopped answering as memory ran out, the
    memory guard's call never returned, and the guard said and did nothing while the box went down. So a child that
    outlives its limit is killed and left; Python collects it at a later `Popen`, once it has gone."""
    try:
        child = subprocess.Popen(["nvidia-smi", *arguments], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
    except OSError:
        return None
    try:
        out, _ = child.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        child.kill()
        if child.stdout is not None:
            child.stdout.close()
        return None
    return out if child.returncode == 0 else None


def gpu_usage(timeout: float = 30.0) -> dict[int, float] | None:
    """GPU memory (MiB) per pid, summed over every GPU the pid uses; None when `nvidia-smi` does not answer."""
    out = nvidia_smi("--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits", timeout=timeout)
    if out is None:
        return None
    usage: dict[int, float] = {}
    for line in out.splitlines():
        pid, _, mib = line.partition(",")
        try:
            usage[int(pid)] = usage.get(int(pid), 0.0) + float(mib)
        except ValueError:
            continue
    return usage


@dataclass(frozen=True)
class Card:
    """One GPU as `nvidia-smi` names it."""

    name: str
    memory_gb: float | None  # its own memory; None: it has none of its own, as on a GB10
    driver: str = ""


#: How long asking for the GPUs' names may take: a driver that hangs must cost neither a page nor a reading.
CARDS_WAIT_S = 5


def parse_cards(text: str) -> tuple[Card, ...]:
    """What `nvidia-smi` printed for `measure.CARDS_QUERY` (MiB)."""
    found = []
    for line in text.splitlines():
        name, comma, rest = line.partition(",")
        memory, _, driver = (word.strip() for word in rest.partition(","))
        if comma:
            found.append(Card(name.strip(), float(memory) / site_config.SLURM_MB_PER_GB if memory.isdigit() else None, driver))
    return tuple(found)


def cards() -> tuple[Card, ...]:
    """This machine's GPUs; empty when `nvidia-smi` does not answer."""
    return parse_cards(nvidia_smi(*measure.CARDS_QUERY, timeout=CARDS_WAIT_S) or "")


def cuda_visible_items(environ: Mapping[str, str]) -> list[str]:
    """The entries of `CUDA_VISIBLE_DEVICES` (slurm sets it to a job's GPUs, as indices or uuids); empty when unset or blank.
    The one parse of that variable: `held_gpu_uuids` and `gpu_container.held_gpus` each map the entries as they need."""
    return [item.strip() for item in environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if item.strip()]


def held_gpu_uuids(environ: Mapping[str, str], listing: str | None = None) -> set[str] | None:
    """The uuids of the GPUs `CUDA_VISIBLE_DEVICES` names (slurm sets it to the job's GPUs, by index or by uuid); None
    when it is unset or empty, or when nvidia-smi does not list the cards. Where no cgroup fences the devices (a user-mode
    install, `constrain_devices = false`) `nvidia-smi` shows every job's processes, and this is how a job finds its own."""
    wanted = cuda_visible_items(environ)
    if not wanted:
        return None
    if listing is None:
        listing = nvidia_smi("--query-gpu=index,uuid", "--format=csv,noheader", timeout=30)
        if listing is None:
            return None
    listed = [tuple(part.strip() for part in line.split(",", 1)) for line in listing.splitlines() if "," in line]
    by_index = dict(listed)
    held = {by_index.get(item, item) for item in wanted if item in by_index or item.startswith("GPU-")}
    return held or None


def gpu_numbers(field_name: str, timeout: float = 10.0) -> list[float] | None:
    """One `nvidia-smi --query-gpu` number per GPU; None when it does not answer, or when any GPU gives no number
    (`[N/A]`): a figure over only the GPUs that did answer would misstate the box."""
    out = nvidia_smi(f"--query-gpu={field_name}", "--format=csv,noheader,nounits", timeout=timeout)
    lines = [line.strip() for line in (out or "").splitlines() if line.strip()]
    try:
        return [float(line) for line in lines] or None
    except ValueError:
        return None


class CardState(StrEnum):
    FREE = "free"
    HELD = "held"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class CardReading:
    """What holds this machine's card outside slurm's own bookkeeping, as `nvidia-smi` and the GPU lease folder show it.
    Never `utilization.gpu` (GPU-Util): it reads about 96% on an idle GB10, and sessions read that as a busy card."""

    processes: int  # compute processes on the machine's cards, slurm jobs' included
    leases: int  # GPU leases services hold (admitted, not waiting); the keeper's own stands for slurm's jobs: left out
    watts: float | None  # power drawn by the machine's cards; None when any card gives no number

    def fields(self) -> dict[str, float]:
        """The reading as a node comment carries it (`node_check.report_free` writes it, the page reads it)."""
        return {CardKey.PROCESSES: self.processes, CardKey.LEASES: self.leases,
                **({CardKey.WATTS: self.watts} if self.watts is not None else {})}

    @classmethod
    def from_fields(cls, found: Mapping[str, float]) -> CardReading | None:
        """The reading in a node comment's fields; None when the machine's check gave none."""
        if CardKey.PROCESSES not in found or CardKey.LEASES not in found:
            return None
        return cls(int(found[CardKey.PROCESSES]), int(found[CardKey.LEASES]), found.get(CardKey.WATTS))


class CardKey(StrEnum):
    """The node-comment keys a `CardReading` travels in."""

    PROCESSES = "gpu_procs"
    LEASES = "gpu_leases"
    WATTS = "gpu_watts"


def card_state(reading: CardReading | None, slurm_jobs: int) -> CardState:
    """The one free-or-held rule (status.py and the page): held when a slurm job on the machine holds a GPU or shards
    (`slurm_jobs`, suspended ones included), or a compute process or a service's lease does; unknown with no reading
    and no such job; never from GPU-Util."""
    if slurm_jobs:
        return CardState.HELD
    if reading is None:
        return CardState.UNKNOWN
    return CardState.HELD if reading.processes or reading.leases else CardState.FREE


def card_reading(lease_dir: Path | None = None, timeout: float = 10.0) -> CardReading | None:
    """This machine's `CardReading`; None when `nvidia-smi` does not answer (no card, or one hidden from this process).
    `timeout` bounds each of its two `nvidia-smi` calls (the health check passes its own, shorter)."""
    usage = gpu_usage(timeout)
    if usage is None:
        return None
    lease_dir = lease_dir or LEASE_DIR
    services = set(lease_pids(lease_dir, holding=True).values()) - {LEASE_PROJECT} if lease_dir else set()  # {} if unreadable
    watts = gpu_numbers("power.draw", timeout)
    return CardReading(len(usage), len(services), sum(watts) if watts else None)


def parse_compute_apps(output: str) -> dict[int, frozenset[str]]:
    """{pid: the uuids of the cards it computes on} from `nvidia-smi --query-compute-apps=pid,gpu_uuid --format=csv,noheader`."""
    found: dict[int, set[str]] = {}
    for line in output.splitlines():
        pid, _, uuid = line.partition(",")
        if _DIGITS.fullmatch(pid.strip()) and uuid.strip():
            found.setdefault(int(pid), set()).add(uuid.strip())
    return {pid: frozenset(uuids) for pid, uuids in found.items()}


def gpu_cards_by_pid() -> dict[int, frozenset[str]] | None:
    """Which cards each compute process is on; None when nvidia-smi does not answer (an unknown card is never a free one)."""
    try:
        done = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,gpu_uuid", "--format=csv,noheader"], capture_output=True,
                              text=True, timeout=30, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return parse_compute_apps(done.stdout) if done.returncode == 0 else None


def gpu_mib_by_pid() -> dict[int, float]:
    """`gpu_usage`, with {} for an unanswered `nvidia-smi`."""
    return gpu_usage() or {}


def job_pids(cgroup: Path | None, fallback_pids: set[int], gpu_pids: set[int], containers: Iterable[JobContainer] = (),
             proc: Path = Path("/proc")) -> set[int]:
    """The cgroup's pids plus those of `gpu_pids` running in one of `containers` (the run's, `job_containers`)."""
    pids = cgroup_pids(cgroup) if cgroup else set(fallback_pids)
    scopes = {c.cgroup for c in containers if c.cgroup}
    for pid in gpu_pids - pids if scopes else ():
        if any(within(cgroup_of(pid, proc), scope) for scope in scopes):
            pids.add(pid)
    return pids


def run_containers(containers: Iterable[JobContainer], job: QueuedJob) -> list[JobContainer]:
    """The containers of `job`'s current run (`JobContainer.of_run`)."""
    return [c for c in containers if c.of_run(job)]


def container_bytes(containers: Iterable[JobContainer], name: MemoryFile, cgroup_root: Path | None = None) -> int:
    """The sum of one memory file (`memory.current`, `memory.peak`) over the containers' own cgroups; 0 for each one
    whose file cannot be read (it has just ended)."""
    root = cgroup_root or CGROUP_ROOT
    return sum(read_int(root / c.cgroup.lstrip("/") / name) or 0 for c in containers if c.cgroup)


def container_memory(containers: Iterable[JobContainer], usage: Mapping[int, float],
                     cgroup_root: Path | None = None) -> tuple[int, int]:
    """(held, card) bytes of the containers: what their own cgroups hold (`held_bytes`) and their processes' card memory."""
    live, root = [c for c in containers if c.cgroup], cgroup_root or CGROUP_ROOT
    held = sum(held_bytes(root / c.cgroup.lstrip("/")) or 0 for c in live)
    return held, card_bytes(usage, job_pids(None, set(), set(usage), live))


class NodeFlag(StrEnum):
    """The parts of a node's `State=` (`scontrol show nodes -o`, joined by "+", e.g. `DOWN+NOT_RESPONDING`) that stop it
    starting a new job (slurm 26.05.5 `node_state_string_complete`, `src/common/slurm_protocol_defs.c`)."""

    DOWN = "DOWN"
    FUTURE = "FUTURE"
    DRAIN = "DRAIN"
    FAIL = "FAIL"
    NOT_RESPONDING = "NOT_RESPONDING"
    INVALID_REG = "INVALID_REG"


def takes_jobs(node: Mapping[str, int | str]) -> bool:
    """Whether a `node_capacity` row is of a node that can start a new job."""
    return not set(str(node["state"]).split("+")) & set(NodeFlag)


def starts_jobs_in(node: Mapping[str, int | str], partition: str) -> bool:
    """Whether a `node_capacity` row is in `partition` and can start a new job: a down or draining node, or one only
    another partition reaches, has no room to give it however many cores it lists."""
    return partition in str(node["partitions"]).split(",") and takes_jobs(node)


#: How long a read-only `scontrol` query may take before slurm counts as not answering.
SLURM_QUERY_S = 30


def drain_reason(line: str) -> str:
    """Why a node takes no job, from its line of `scontrol show node -o`, without who said so and when; "" when none is given. What may follow it is as slurm 26.11 prints it (`src/api/node_info.c`)."""
    found = re.search(r"\bReason=(.*?)(?: \[[^\]\s]+@[^\]\s]+\]| (?:Comment|KV|Extra|InstanceId|InstanceType|ReservationName)=|$)", line)
    return found[1] if found else ""


def node_capacity(
    runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> list[dict[str, int | str]] | None:
    """Each node's cores, memory (MB) and GPUs slurm has to give, and how much of each it has given to jobs
    (`scontrol show nodes -o`), with `here` = 1 for this host, its `state`, its `partitions` (comma-separated) and the `reason` it is closed for.
    What a node keeps for its owner (`CPUSpecList`, `MemSpecLimit`: a part-time machine) is not counted as theirs to
    give. None when slurm does not answer."""
    try:
        done = runner(["scontrol", "show", "nodes", "-o"], capture_output=True, text=True, timeout=30, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if done.returncode != 0:
        return None
    host = os.uname().nodename.split(".")[0]
    found: list[dict[str, int | str]] = []
    for line in done.stdout.splitlines():
        fields = dict(part.split("=", 1) for part in line.split() if "=" in part)
        gpus = [re.search(r"gres/gpu=(\d+)", fields.get(key, "")) for key in ("CfgTRES", "AllocTRES")]
        shards = [re.search(r"gres/shard=(\d+)", fields.get(key, "")) for key in ("CfgTRES", "AllocTRES")]
        node: dict[str, int | str] = {"name": fields.get("NodeName", ""), "here": int(host in {fields.get("NodeName"), fields.get("NodeHostName")}),
                                        "comment": fields.get("Comment", ""), "state": fields.get("State", ""),
                                        "partitions": fields.get("Partitions", ""), "reason": drain_reason(line)}
        for key, value in (("cpus", fields.get("CPUEfctv") or fields.get("CPUTot")), ("cpus_used", fields.get("CPUAlloc")),
                           ("mem_mb", fields.get("RealMemory")), ("mem_used_mb", fields.get("AllocMem")),
                           ("gpus", gpus[0] and gpus[0][1]), ("gpus_used", gpus[1] and gpus[1][1]),
                           ("shards", shards[0] and shards[0][1]), ("shards_used", shards[1] and shards[1][1])):
            node[key] = int(value) if value and str(value).isdigit() else 0
        held = fields.get("MemSpecLimit", "")
        node["mem_mb"] = int(node["mem_mb"]) - (int(held) if held.isdigit() else 0)
        found.append(node)
    return found


def whole_cards_free(row: Mapping[str, int | str]) -> int:
    """How many GPUs of a `node_capacity` row a whole-card job could have. One card is a GPU or shards, never both (slurm's gres
    guide, Sharding), and `AllocTRES` counts a card in shards as no GPU: one any shard of which is out is not free."""
    gpus, shards_used = int(row["gpus"]), int(row.get("shards_used", 0))
    per_card = int(row.get("shards", 0)) // gpus if gpus else 0
    return gpus - int(row["gpus_used"]) - (math.ceil(shards_used / per_card) if per_card else 0)


def hostnames(hostlist: str, run: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run) -> list[str] | None:
    """The node names in a slurm host list (`n[1-2],x`): [] for "", the name itself when it has no range or comma
    (nothing is run), else `scontrol show hostnames`. None when slurm does not answer."""
    if not hostlist:
        return []
    if "[" not in hostlist and "," not in hostlist:
        return [hostlist]
    try:
        done = run(["scontrol", "show", "hostnames", hostlist], capture_output=True, text=True, timeout=SLURM_QUERY_S, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return done.stdout.split() if done.returncode == 0 else None


@dataclass(frozen=True)
class PartitionTier:
    """A partition's `PriorityTier` and whether jobs pre-empted in it are requeued (`PreemptMode` has REQUEUE)."""

    tier: int
    requeues: bool


def partition_tiers(
    run: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> dict[str, PartitionTier] | None:
    """Each partition's `PartitionTier` (`scontrol show partition -o`); None when slurm does not answer."""
    try:
        done = run(["scontrol", "show", "partition", "-o"], capture_output=True, text=True, timeout=SLURM_QUERY_S, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if done.returncode != 0:
        return None
    found: dict[str, PartitionTier] = {}
    for line in done.stdout.splitlines():
        fields = dict(part.split("=", 1) for part in line.split() if "=" in part)
        tier = fields.get("PriorityTier", "")
        if fields.get("PartitionName") and tier.isdigit():
            found[fields["PartitionName"]] = PartitionTier(int(tier), "REQUEUE" in fields.get("PreemptMode", ""))
    return found


def capacity(
    runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run, partition: str | None = None,
) -> dict[str, int]:
    """`node_capacity` summed over every node (with `partition`: over the nodes that can start a job in it, see
    `starts_jobs_in`), with the number of nodes counted and how many of them are this host. {} when slurm does not
    answer."""
    found = node_capacity(runner)
    if found is None:
        return {}
    if partition is not None:
        found = [node for node in found if starts_jobs_in(node, partition)]
    return total_capacity(found)


def total_capacity(found: list[dict[str, int | str]]) -> dict[str, int]:
    """`node_capacity` rows added up, with how many there are."""
    total = dict.fromkeys(("cpus", "cpus_used", "mem_mb", "mem_used_mb", "gpus", "gpus_used", "shards", "shards_used", "here"), 0)
    for node in found:
        for key in total:
            total[key] += int(node[key])
    return {**total, "nodes": len(found)}


def usable_capacity(found: list[dict[str, int | str]], partitions: str | None = None) -> dict[str, int]:
    """`node_capacity` rows summed over the nodes that can start a job in one of `partitions` (comma-separated, as a job's
    partition field reads; None: in any partition). A down or draining node, or one only another partition reaches, has
    room no waiting job can use, so it is not counted."""
    wanted = [name for name in (partitions or "").split(",") if name]
    return total_capacity([
        node for node in found
        if (any(starts_jobs_in(node, name) for name in wanted) if wanted
            else takes_jobs(node))
    ])


#: Positions in /proc/stat's first line after the "cpu" label: user nice system idle iowait ...
_STAT_IDLE, _STAT_IOWAIT = 3, 4


def _cpu_ticks(stat_text: str) -> tuple[int, int]:
    """(busy, total) jiffies over all cores, from /proc/stat's first line (idle and iowait are not busy)."""
    values = [int(v) for v in stat_text.splitlines()[0].split()[1:]]
    idle = values[_STAT_IDLE] + (values[_STAT_IOWAIT] if len(values) > _STAT_IOWAIT else 0)
    return sum(values) - idle, sum(values)


def machine_use(
    read: Callable[[str], str] = lambda path: Path(path).read_text(encoding="ascii"),
    sleep: Callable[[float], None] = time.sleep,
    interval_s: float = 0.2,
) -> dict[str, float]:
    """What this host is really using, slurm or not: memory in use (MemTotal - MemAvailable, bytes, as `free`'s
    "available") and how many cores were busy over `interval_s` (/proc/stat). {} when /proc cannot be read."""
    try:
        memory = meminfo_text(read("/proc/meminfo"))
        total, available = memory["MemTotal"], memory["MemAvailable"]
        before = _cpu_ticks(read("/proc/stat"))
        sleep(interval_s)
        after = _cpu_ticks(read("/proc/stat"))
    except (OSError, ValueError, IndexError, KeyError):
        return {}
    cores, ticks = os.cpu_count() or 0, after[1] - before[1]
    busy = cores * (after[0] - before[0]) / ticks if ticks > 0 else 0.0
    return {"mem_total": total, "mem_used": total - available, "cores": cores, "cores_busy": busy}


def nodes(runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run) -> list[str]:
    """Node names slurm knows (`scontrol show nodes -o`); [] when slurm does not answer."""
    try:
        done = runner(["scontrol", "show", "nodes", "-o"], capture_output=True, text=True, timeout=30, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return []
    if done.returncode != 0:
        return []
    return [m[1] for line in done.stdout.splitlines() if (m := re.search(r"(?:^|\s)NodeName=(\S+)", line))]
