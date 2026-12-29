"""A short job that something waits for does not stand in the line (site file `[short_jobs]`).

Only the launcher knows both halves: how long a job takes (`reading.expected_s`: its `--expect` or its longest finished run) and
whether it starts now. A job of at most `under_minutes` that would wait is refused with the `urgent.py` command that runs it now. Where urgent
work would be stopped by a job that cannot be paused, the front of the line (`--level high`) is what is left, and it is asked for instead.
`--can-wait 'why'` queues it as it is, and the reason is kept in the job's record.

Not asked: a job after another one, one with `--service`, `--anywhere` or `--site`, one that runs on another machine or waits for one, a user who may not
submit urgent work, and what `leave_out` names. Every decision goes to `short_jobs.log` in the user's cache. Stdlib only.
"""

from __future__ import annotations

import argparse
import fnmatch
import shlex
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from enum import StrEnum

import gpu_jobs
import jobs_view
from levels import Level
from site_config import ShortJobs

URGENT_COMMAND = "gpujobs-urgent"  # as installed (README quick start)
LOG = "short_jobs.log"


class Verdict(StrEnum):
    NOT_ASKED = "not asked"
    STARTS_NOW = "starts now"
    NOT_KNOWN = "time or room not known"
    LONG = "not short"
    CAN_WAIT = "can wait"
    IN_FRONT = "in front of the line, and what is in its way cannot be paused"
    GO_URGENT = "refused: urgent.py runs it now"
    GO_IN_FRONT = "refused: belongs in front of the line"


REFUSALS = frozenset({Verdict.GO_URGENT, Verdict.GO_IN_FRONT})


@dataclass(frozen=True)
class Decision:
    verdict: Verdict
    minutes: float = 0.0
    blockers: tuple[str, ...] = ()  # the jobs in its way that cannot be paused


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--can-wait", default=None, metavar="TEXT", help="why a short job may stand in the line, e.g. nobody needs it before tomorrow; kept in the job's record (README, 'A short job does not wait')")


def cannot_be_paused(queue: Mapping[str, gpu_jobs.QueuedJob], need: jobs_view.Need, rooms: list[jobs_view.NodeRoom]) -> tuple[str, ...]:
    """The jobs that would stop `urgent.py`, by its own rule of what is in the way."""
    short = any({jobs_view.Lack.MEMORY, jobs_view.Lack.CORES, jobs_view.Lack.FAST_CORES} & set(room.lacks) for room in rooms)
    return tuple(job.job_id for job in queue.values()
                 if jobs_view.in_the_way(job, gpu=bool(need.gpus or need.shards), short=short, whole_box=need.mem_mb == 0) and (job.restarts or job.partition == gpu_jobs.Partition.URGENT))


def decide(arguments: argparse.Namespace, settings: ShortJobs, *, may_be_urgent: bool, elsewhere: bool, need: jobs_view.Need,
           rooms: list[jobs_view.NodeRoom] | None, queue: Mapping[str, gpu_jobs.QueuedJob], expected_s: Callable[[], float]) -> Decision:
    """The rule. `elsewhere`: it runs on another machine or waits for one. `expected_s` reads every job record, so it is asked last."""
    who = f"{arguments.project}:{arguments.name}"
    if elsewhere or not may_be_urgent or arguments.after or arguments.service or arguments.anywhere or any(fnmatch.fnmatchcase(who, p) for p in settings.leave_out):
        return Decision(Verdict.NOT_ASKED)
    if any(not room.lacks for room in rooms or ()):
        return Decision(Verdict.STARTS_NOW)
    minutes = expected_s() / 60
    if not rooms or not minutes:
        return Decision(Verdict.NOT_KNOWN, minutes)
    if minutes > settings.under_minutes:
        return Decision(Verdict.LONG, minutes)
    if (arguments.can_wait or "").strip():
        return Decision(Verdict.CAN_WAIT, minutes)
    blockers = cannot_be_paused(queue, need, rooms)
    if not blockers:
        return Decision(Verdict.GO_URGENT, minutes)
    return Decision(Verdict.IN_FRONT if arguments.level == Level.HIGH else Verdict.GO_IN_FRONT, minutes, blockers)


def urgent_command(arguments: argparse.Namespace, *, mem: str | None, name: str | None, limit_minutes: float) -> str:
    """The same job as urgent work. `mem` None: the whole machine, as `urgent.py` reads a job without it."""
    single = {"--project": arguments.project, "--what": arguments.what, "--time": f"{limit_minutes:.0f}", "--name": name, "--mem": mem, "--cpus": arguments.cpus,
              "--gpus": arguments.gpus or None, "--entry": arguments.entry, "--repo": arguments.repo and arguments.repo.resolve(), "--log": arguments.log and arguments.log.resolve(),
              "--workdir": arguments.workdir.resolve(), "--wait-limit": arguments.wait_limit,
              "--check": arguments.check, "--no-check": arguments.no_check, "--expect": arguments.expect, "--only": arguments.only or None,
              "--same-as": arguments.same_as}
    several = {"--search": arguments.search, "--fetch-back": arguments.fetch_back, "--spend": arguments.spend}
    words = [word for flag, value in single.items() if value is not None for word in (flag, str(value))]
    words += [word for flag, values in several.items() for value in values for word in (flag, str(value))]
    return shlex.join([URGENT_COMMAND, *words, "--", *arguments.command])


def refusal(decision: Decision, command: str) -> str:
    """What the submitter is told."""
    if decision.verdict is Verdict.GO_IN_FRONT:
        way = f"Job {', '.join(decision.blockers)} is in its way and cannot be paused, so urgent work would wait too. Put it in front of the line: add --level high."
    else:
        way = f"Run it now as urgent work, which pauses only jobs that go on from a checkpoint:\n  {command}"
    return (f"this job takes about {decision.minutes:.0f} minutes and would wait in the line. {way}\n"
            "If nothing waits for its result, or urgent work is stopped by what cannot be paused, say so with --can-wait 'why', and it is queued with that reason. If it takes longer than that, say how long with --expect.")
