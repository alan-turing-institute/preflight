"""Room on the GPUs for the first job in line for them, from running jobs of the lowest level (D103; the agent's step 3b).

A job of the lowest level that goes on from its checkpoint is put back in the line when that lets a waiting job of a higher level start.
Jobs of the other levels are never moved for one another: the first in line waits for them to end, and `busy.behind` keeps later ones
from passing it. Slurm's partition tiers cannot do this: they know no levels, and a lower tier would give way to every job.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence

import busy
import gpu_jobs
import levels
import site_config
from gpu_jobs import JobClass, Partition, QueuedJob, Reason, Room, State

#: Partitions whose waiting jobs get room: an urgent job has slurm's own pre-emption.
_HELPED = frozenset({Partition.NORMAL, Partition.STEADY})


def may_leave(job: QueuedJob, level: levels.Level) -> bool:
    """Whether a running job counted at `level` goes back in the line for one of a higher level."""
    return (job.state == State.RUNNING and job.uses_card and job.partition == Partition.NORMAL and job.job_class is JobClass.RESUME
            and not job.outside and not levels.has_lower(level))


def _fits(job: QueuedJob, staying: Sequence[QueuedJob], node: site_config.Node) -> bool:
    """Whether slurm could start `job` beside `staying`. Running `cpu_fill` jobs are not in its way: slurm puts them back for a GPU job
    by itself (D23)."""
    kept = [other for other in staying if not (other.partition == Partition.CPU_FILL and other.state == State.RUNNING)]
    on_cores = [other for other in kept if other.state in gpu_jobs.ON_CORES]
    if (job.mem_mb or node.jobs_mb) + sum(other.mem_mb or node.jobs_mb for other in kept) > node.jobs_mb:  # 0 is the whole node, and so counts one not known
        return False
    if job.cpus + sum(other.cpus for other in on_cores) > node.cpus:
        return False
    if job.bound and node.fast_cpus and job.cpus + sum(gpu_jobs.fast_cores_held(other, node) for other in on_cores) > node.fast_cores:
        return False
    return _card_fits(job, [other for other in kept if other.uses_card], node)


def _card_fits(job: QueuedJob, holders: Sequence[QueuedJob], node: site_config.Node) -> bool:
    """Whether one card has the shards `job` asks for, or enough cards are wholly free."""
    whole = busy.parts_per_card(node)
    free = dict.fromkeys(range(len(node.gpus)), whole)
    for other in holders:
        cards = other.gpu_indices if len(free) > 1 else frozenset(free)
        if not cards or not cards <= free.keys():
            return False
        for card in cards:
            free[card] -= other.shards or whole
    if job.shards:
        return any(gpu.shards and left >= job.shards for gpu, left in zip(node.gpus, free.values(), strict=True))
    return sum(left == whole for left in free.values()) >= job.gpus


def plan(queue: Sequence[QueuedJob], rules: gpu_jobs.RoomRules, order: Callable[[QueuedJob], tuple[object, ...]], turns: Mapping[str, str],
         underway: gpu_jobs.Underway, given_up: frozenset[str], rests: Callable[[QueuedJob], bool]) -> Room:
    """The jobs to put back for the first in line for the GPUs: the fewest that let it start, and of those the ones that ran the shortest.
    Nothing while room made earlier is still being taken. `order` and `turns`: as `busy.behind` has them; `rests`: whether a job was
    moved lately and is left alone for now."""
    node = rules.node
    here = [job for job in queue if job.active and job.node in {node.name, ""}]
    waiting = [job for job in queue if job.state == State.PENDING]
    if (not rules.pause_lower or any(job.state == State.COMPLETING for job in here)
            or any(job.job_id in underway.helping or (job.partition == Partition.URGENT and job.waiting) for job in waiting)):
        return Room()
    first = busy.first_in_line(queue, order, turns)
    if first is None or first.reason != Reason.RESOURCES or first.partition not in _HELPED or first.job_id in given_up:
        return Room()

    def level_of(job: QueuedJob) -> levels.Level:
        return levels.effective(job.level, job.user, rules.floors)

    level = level_of(first)
    low = [job for job in here if may_leave(job, level_of(job)) and levels.above(level, level_of(job))]
    if not low or _fits(first, here, node):  # it fits: slurm starts it
        return Room()
    pool = [job for job in low if job.job_id not in underway.stopping and not rests(job)]
    whole = busy.parts_per_card(node)

    def parts(job: QueuedJob) -> int:
        return job.shards or job.gpus * whole

    short = parts(first) - (len(node.gpus) * whole - sum(parts(job) for job in here))
    found = gpu_jobs.fewest_jobs(
        pool, parts, short, lambda chosen: _fits(first, [job for job in here if job not in chosen], node),
        lambda job: job.job_id, lambda chosen: sum(job.start for job in chosen))
    if found is None:
        resting = _fits(first, [job for job in here if job not in low], node)
        return Room(unhelped=((first.job_id, "a low job in its way was moved before and is left alone for now" if resting
                               else "the low jobs on the GPU do not hold all it lacks"),))
    return Room(requeue=tuple(job.job_id for job in found), helping=first.job_id, level=level)
