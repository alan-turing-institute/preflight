"""How much of the time a program keeps the card busy, and the share of the card a job asks for because of it (D82).

Jobs that share a card through slurm's `shard` take turns on it, so what decides whether two fit is the card's busy time, not its
memory or power: a job's shards are its program's busy share in its last runs, and jobs join while the shards add up to the card. The
program is what the command runs (`program_of`), as most jobs carry a name of their own: over 360 GPU jobs in 30 days the program was
known from an earlier run for 241, the name for 92. A program with no earlier run has the whole card; the run saves its figure once it
has `[tuning] busy_after_s` of samples (20 minutes told the whole run within 10 points for 92 of 102 jobs of an hour or more), and the
waiting jobs of the same program then ask for their share (`tell_waiting`). What a running job holds cannot be lowered in slurm.

Only a run with the card to itself is measured: beside another job its own work takes longer, which would read as a smaller share, and the
next run would ask for less and less.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import PurePath

import gpu_jobs
import site_config

#: The field of a job's record, and of a leg, with what was measured.
BUSY = "gpu_busy"
#: The field of a waiting job's record that lets it be given a share once its program is known: the cores it was given by `--cpus`, or None.
OPEN = "share_when_known"
_MODULE = re.compile(r"(?:^|\s)-m\s+([\w.]+)(?:\s+(\w[\w-]*)(?=\s|$))?")
#: A shell line: its last program is the work, those before it prepare it.
_SHELL = re.compile(r"(?:^|\s)-l?c\s")
#: Modules that start, install for or test another program (facts of Python's and torch's own tools).
_NOT_THE_PROGRAM = frozenset({"pip", "venv", "pytest", "torch.distributed.run", "torch.distributed.launch", "accelerate.commands.launch"})
_SCRIPT = re.compile(r"[^\s'\";|&]+\.(?:py|sh)\b")
_WHOLE = 100.0  # percent


def program_of(command: Sequence[str]) -> str:
    """The last module after `-m` with its subcommand, tools that only start or prepare another program left out, else the last script's
    file name; "" when the command names neither."""
    text = " ".join(command)
    modules = [found for found in _MODULE.finditer(text) if found[1] not in _NOT_THE_PROGRAM]
    if modules:
        return " ".join(word for word in modules[-1].groups() if word)
    scripts = _SCRIPT.findall(text)
    return PurePath(scripts[-1] if _SHELL.search(text) else scripts[0]).name if scripts else ""


class Meter:
    """The card's busy share over one run, from samples taken while the job had the card to itself."""

    def __init__(self, tuning: site_config.Tuning) -> None:
        self.tuning, self.total, self.seconds, self.last = tuning, 0.0, 0.0, 0.0

    def add(self, ran_s: float, percent: float | None, *, alone: bool) -> None:
        """One sample `ran_s` seconds into the run. The start (loading, compiling) is left out."""
        since, self.last = ran_s - self.last, ran_s
        if percent is not None and alone and ran_s >= self.tuning.busy_skip_s:
            self.total, self.seconds = self.total + percent * since, self.seconds + since

    @property
    def settled(self) -> bool:
        return self.seconds >= self.tuning.busy_after_s

    def figure(self, *, finished: bool = False) -> dict[str, float] | None:
        """What is kept, None while too little was seen; a run that finished cleanly counts once it has shown as much as its start."""
        if not (self.settled or (finished and self.seconds >= self.tuning.busy_skip_s)):
            return None
        return {"percent": round(self.total / self.seconds, 1), "seconds": round(self.seconds)}


def _percent(field: object) -> float | None:
    value = field.get("percent") if isinstance(field, Mapping) else None
    return float(value) if isinstance(value, int | float) and not isinstance(value, bool) and 0 <= value <= _WHOLE else None


def _run(record: Mapping[str, object]) -> tuple[float, float] | None:
    """(when, percent) of the newest figure of one job, a running one's included."""
    found = [(float(leg.get("ended_at") or 0), percent) for leg in gpu_jobs.legs_here(record) if (percent := _percent(leg.get(BUSY))) is not None]
    if (now := _percent(record.get(BUSY))) is not None:
        found.append((float(record[BUSY].get("at") or 0), now))  # type: ignore[attr-defined]
    return max(found, default=None)


@dataclass(frozen=True)
class Known:
    percent: float  # the highest of the runs
    runs: int


def known(project: str, program: str, records: Iterable[Mapping[str, object]]) -> Known | None:
    """The highest busy share of the program's newest `history_runs` runs in this project: another project's
    `train.py` is another program."""
    found = [run for record in records if program and record.get("project") == project
             and program_of([str(word) for word in record.get("command") or []]) == program and (run := _run(record))]
    newest = sorted(found, reverse=True)[:gpu_jobs.HISTORY_RUNS]
    return Known(max(percent for _, percent in newest), len(newest)) if newest else None


def _has_figure(record: Mapping[str, object]) -> bool:
    return record.get("kind") != gpu_jobs.SHARING_PROBE and (BUSY in record or any(BUSY in leg for leg in gpu_jobs.legs_here(record)))


def look_up(project: str, command: Sequence[str]) -> Known | None:
    program = program_of(command)
    return known(project, program, gpu_jobs.own_records_where(_has_figure)) if program else None


def packing(found: Known, node: site_config.Node, cpus_asked: int | None) -> gpu_jobs.Packing:
    """The shards and cores for a job of a program this busy; the whole card when it leaves too little of it. The cores default to the same
    share of the fast ones, rounded down, so that jobs which fill the card together also fit on those."""
    card, fast = node.gpus[0].shards, node.fast_cores or node.gpu_cores
    shards = max(1, math.ceil(found.percent / _WHOLE * card))
    said = f"its program kept the card busy {found.percent:.0f}% of the time in its last {found.runs} run(s)"
    if shards >= card:
        return gpu_jobs.Packing(cores=cpus_asked or fast, line=f"{said} -> the whole card")
    cores = cpus_asked or max(1, fast * shards // card)
    return gpu_jobs.Packing(1, shards, cores, f"{said} -> {shards} of its {card} parts, {cores} cores; --max-jobs 1 asks for the card alone", bound=True)


def applies(site: site_config.Site) -> bool:
    """Whether jobs here ask for shares: only where `--mem` covers the GPU's memory too, as slurm watches none of a card of its own."""
    return site.unified_memory and site.sharing_from_history is site_config.Policy.ENFORCE


def tell_waiting(project: str, command: Sequence[str], site: site_config.Site, *, queue: Sequence[gpu_jobs.QueuedJob] | None = None,
                 run: Callable[[list[str]], int] = gpu_jobs.run_slurm) -> list[str]:
    """Give this user's waiting jobs of the same program their share as it is known now, the whole card again when that is what it takes;
    the ids changed. A job that was handed in for several machines has what it asks for here in its own file, which is changed too."""
    node, program, me = site_config.gpu_node(site), program_of(command), gpu_jobs.current_user()
    if not applies(site) or node is None or not node.gpus[0].shards or not program or (found := look_up(project, command)) is None:
        return []
    changed = []
    for job in (gpu_jobs.read_queue() if queue is None else queue) or []:
        if job.user != me or job.state != gpu_jobs.State.PENDING:
            continue
        record = gpu_jobs.read_sidecar(job.job_id, me) or {}
        if OPEN not in record or record.get("project") != project or program_of([str(word) for word in record.get("command") or []]) != program:
            continue
        asked = record[OPEN]
        try:
            share = packing(found, node, asked if isinstance(asked, int) else None)
            if _reshape(job, record, share, run):
                gpu_jobs.update_sidecar(job.job_id, shards=share.shards)
                changed.append(job.job_id)
        except (OSError, ValueError, TypeError, KeyError) as error:  # one job's damaged file is not the others'
            print(f"[job] job {job.job_id} keeps what it asked for: {type(error).__name__}: {error}", flush=True)
    return changed


def _reshape(job: gpu_jobs.QueuedJob, record: Mapping[str, object], share: gpu_jobs.Packing, run: Callable[[list[str]], int]) -> bool:
    from placement import (
        record as placed,  # only here: the package reads much that a job on this machine does not need
    )

    folder = placed.of_job(record)
    if folder is None:
        return job.uses_card and job.shards != share.shards and _ask(job.job_id, share, run)
    with placed.alone(wait=True):  # the placer reads the file and gives the job its shape by it
        asked = placed.load_asked(folder)
        now = next((other for other in gpu_jobs.read_queue() or [] if other.job_id == job.job_id), None)
        if asked.here.shards == share.shards or now is None or now.state != gpu_jobs.State.PENDING or (now.uses_card and not _ask(job.job_id, share, run)):
            return False
        placed.save_asked(folder, replace(asked, here=replace(asked.here, shards=share.shards, cpus=share.cores)))
    return True


def _ask(job_id: str, share: gpu_jobs.Packing, run: Callable[[list[str]], int]) -> bool:
    """Slurm refuses the change once the job has started."""
    return run(["scontrol", "update", f"JobId={job_id}", f"TresPerNode={gpu_jobs.card_tres(1, share.shards)}",
                *gpu_jobs.core_words(share.cores)]) == 0


def in_line(job: gpu_jobs.QueuedJob, behind: str = "") -> bool:
    """Whether slurm starts the waiting job by itself once there is room; `behind`: the one job it may wait for all the same."""
    return job.waiting and job.priority > 0 and set(job.depends_on) <= {behind}


#: Why a job waits when it is only short of room, or slurm has not looked at it yet.
_FOR_ROOM = (gpu_jobs.Reason.RESOURCES, gpu_jobs.Reason.PRIORITY)
_NOT_YET = (gpu_jobs.Reason.NONE, gpu_jobs.Reason.BEGIN_TIME)


def parts_per_card(node: site_config.Node) -> int:
    """What a whole card counts as: a node may cut only some of its cards into shards."""
    return max(gpu.shards for gpu in node.gpus) or 1


def _line(queue: Sequence[gpu_jobs.QueuedJob], order: Callable[[gpu_jobs.QueuedJob], tuple[object, ...]], ours: Mapping[str, str]) -> list[gpu_jobs.QueuedJob]:
    mine = [job for job in queue if job.uses_card and job.partition != gpu_jobs.Partition.URGENT]
    return sorted((job for job in mine if in_line(job, ours.get(job.job_id, "")) and (job.reason in _FOR_ROOM + _NOT_YET or job.depends_on)), key=order)


def first_in_line(queue: Sequence[gpu_jobs.QueuedJob], order: Callable[[gpu_jobs.QueuedJob], tuple[object, ...]], ours: Mapping[str, str]) -> gpu_jobs.QueuedJob | None:
    """The job the others wait for (`behind`, whose arguments these are)."""
    return next((job for job in _line(queue, order, ours) if not job.depends_on), None)


def behind(queue: Sequence[gpu_jobs.QueuedJob], node: site_config.Node, order: Callable[[gpu_jobs.QueuedJob], tuple[object, ...]],
           ours: Mapping[str, str]) -> dict[str, str]:
    """The waiting jobs that want the card and must not start yet, each with the job it waits for: the first in line. Slurm lets a later
    small job into the parts the first one is waiting for, again and again. One may pass only when the first still fits beside it, and
    beside all that passed already, once the jobs before them end. `order`: the smaller the earlier. `ours`: what this said last time, which
    stands while slurm has not looked at the first one. Urgent jobs are nobody's to hold, and a job that cannot start for another reason
    than room holds nobody."""
    per_card = parts_per_card(node)

    def size(job: gpu_jobs.QueuedJob) -> tuple[int, int, int]:
        return job.shards or job.gpus * per_card, job.cpus, node.jobs_mb if job.mem_mb in (None, 0) else job.mem_mb

    mine = [job for job in queue if job.uses_card and job.partition != gpu_jobs.Partition.URGENT]
    line, first = _line(queue, order, ours), first_in_line(queue, order, ours)
    if first is None:
        return {}
    if first.reason in _NOT_YET:
        waiting = {job.job_id for job in line}
        return {job_id: other for job_id, other in ours.items() if job_id in waiting and job_id != first.job_id and other in waiting}
    room = (len(node.gpus) * per_card, node.cpus, node.jobs_mb)
    passed = [size(job) for job in mine if job.active and order(job) > order(first)]
    left = [have - used - sum(other[at] for other in passed) for at, (have, used) in enumerate(zip(room, size(first), strict=True))]
    found = {}
    for job in line:
        if order(job) <= order(first):
            continue
        if all(need <= free for need, free in zip(size(job), left, strict=True)):
            left = [free - need for need, free in zip(size(job), left, strict=True)]
        else:
            found[job.job_id] = first.job_id
    return found
