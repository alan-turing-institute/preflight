#!/usr/bin/env python3
"""Submit one job to slurm: the one command every project uses for GPU work on this machine.

Design 3.3 (`design notes`).

    slurm/submit.py --project P --what 'one line' --class resume|restart [--mem 24G|auto] [--gpu|--gpus N] \
        [--entry script.py --repo DIR] [--after JOBID]... [--cpus N] [--name NAME] [--log FILE] \
        [--workdir DIR] [--wait-limit 1h] [--resume-ok] [--level low|normal|high] [--service] [--anywhere|--no-anywhere] -- <command...>

PART-TIME MACHINES (D25): a CPU-only `resume` job (no GPUs, not `--service`) is submitted to `cpu_fill,part_time`, so it
may start on a part-time machine (someone's own, lent to the cluster while idle) as well as on the main node, when a
part-time node passes the checks below. Only `resume`, because the health check requeues such a job whenever the
machine's owner needs the memory back, and the job then continues from its checkpoint elsewhere. Per node, in order:
size (the cores and memory it lends), ssh reachability, then the named paths (`portability.py`): the working folder on
storage both machines see, the program built for the node's architecture, every other named path shared or a system
file. A node that fails is left out with `--exclude`, and each decision is printed (`[submit] part_time NODE: included`
or `excluded: why`, with `--dry-run` too) and kept in the job's record. At launch the wrapper checks the same things
again on the node and requeues the job elsewhere if they no longer hold. `--no-anywhere` keeps the job off them.
`--anywhere` is the submitter's word that the job is fit for them: the path checks are skipped (the size check
is not), and it is refused if no part-time node can take the job. A node with `default_jobs = false` takes only such jobs.

SERVICE (D20, sites with `[service]`): `--service` runs a background service's CPU stand-in in the `service` partition
(`--mem` required). When cores are short the agent suspends CPU-only jobs for it within seconds (they keep their memory,
lose nothing and are resumed when it has gone); it never touches a GPU job, never waits for the card, and waits when
memory is short. Which jobs it may suspend is its owner's consent (D9): `--suspend J[,J]` only those, `--no-suspend`
none, neither any. With `--dry-run` it prints one stdout line `[submit] service room: {json}` (find it by that
prefix; other `[submit]` lines come before it): `starts` (`now`, `after_suspending` or `waits`), `suspends` ([{job,
user, name, what}]) and `why`. Only the site's service group and
admins may use it.

MEMORY: `--mem` is optional. Without it (or with `auto`) a job given `--name` asks for the highest peak of that name's
3 newest clean runs plus 10%; with no measured run (or no `--name`) a GPU job asks for the whole box, a CPU job for
slurm's default. After a run of the name was killed for memory (slurm's OUT_OF_MEMORY or the host's OOM guard) and no
clean run has ended since, it asks for at least 1.2 times what that run was given, and 105 MB more at least (D35, the
Vertical Pod Autoscaler's rule), and prints `[submit] memory: ...` saying so.

CORES (D35, site field `cpus_from_history`): a CPU-only job given `--name` and no `--cpus` is offered the cores its
3 newest completed runs of the same `project:class:name` used: the highest average (core time over wall time) times
1.25, rounded up, within the cores the job may have. The line `[submit] cores: ...` shows it; `recommend` (the
default) only prints it, `enforce` asks for it. A `--cpus` above twice it warns. On a GPU node with `fast_cpus`
(D46) a whole-card GPU job is offered its cores the same way, and a GPU or shard job that fits in the fast cores is
held to them (`--ntasks=1 --gres-flags=enforce-binding`); a larger one gets the fast cores first and slow ones after.
On a site with `fill_fast_cores` a `cpu_fill` job (a `resume` job without GPUs) asks for a resource slurm binds to
those fast cores: it gets fast cores while they are free and slow ones when not, never waiting for them, and a GPU job
that needs them requeues it as before. `cpu` (restart) jobs, and fill jobs also offered the part-time machines, do not
ask: they keep slow cores first.

LEVEL (D18): where the job waits among the others, `normal` by default; `high` goes ahead of normal and low, `low`
behind them. Open to everyone. It orders the waiting line; on a site with `pause_lower_levels` (D59) a waiting CPU-only
job also pauses running CPU-only jobs of a lower level (they keep their memory and resume when it ends), and the
site's `priority_users` count as at least the level it gives them. A waiting GPU job of a higher level sends running GPU
jobs of level `low` and class `resume` back in the line when that lets it start (D103); no other GPU job is moved for it.
The job is submitted with that level as its QOS; it waits behind every placed job until the agent gives it its
place, at most 5 s later.

REFUSES: a class outside
the closed set; a `resume` job without `--resume-ok` (the caller's statement that running the command
again continues from its latest checkpoint); `--after` on a job slurm no longer knows; `--gpu` together with `--gpus`; any submission
while the lease keeper is not running (checked only when the site file declares a lease).

AT SUBMISSION, before anything is queued (a fault must surface before the queue wait, not after it):
with `--entry` (and a site with `dgx_gate`), the DGX gate in check-only mode against this box (code parity, the entry script's
import, the host memory guard), its GPU leg deferred to launch, where the job wrapper runs it; the
manifest it writes is copied per job, so two queued jobs with one entry script cannot overwrite each
other's. Then `audit.py`, and the job's sidecar record.

TURING FIRST (site field `idle_alternative`, `turing_first.py`): a local GPU submission (`--gpu` or `--gpus`, no `--site`,
no `--after`: a dependency does not cross boxes) that cannot start now on this box, by the room figures printed as `[submit] room:`, is REFUSED while the site's idle
alternative (a `[remote.NAME]`) is idle: its node idle and its card free, read with the code `status.py --site NAME`
uses, within that remote's `status_timeout_s`. The refusal prints the user's own arguments with `--site NAME` put first,
and what to add for a remote job (`--repo` and `--entry`, `--data`, `--remote-python`). `--only here` keeps the
job here. A remote that does not answer, or whose output is not understood, allows the job (fail open) and says so. Every
decision, a `--dry-run` too, prints one `[submit] turing-first: ...` line. Nothing is moved by itself.

SAY WHERE (site field `say_where`): a job that could run on another machine of its user names its results folder (`--fetch-back`, see below), stays
on this machine (`--only here`, no reason asked), or names its machine (`--site`, `--node`). One that does none of these is told so (`recommend`), refused when it has a GPU
and would wait here (`waiting`), or always refused (`enforce`). Not asked: more than one GPU, `--service`, `--anywhere`, a user with no other machine.
One with `--only here` that would wait while another machine could start it now is asked back once (`staying.py`).

SHORT JOBS (site table `[short_jobs]`, `short_jobs.py`): a job of a few minutes that would wait here is refused with the `urgent.py` command that runs it
now, or, where what is in its way cannot be paused, sent to the front of the line; `--can-wait 'why'` queues it as it is.

THE BEST MACHINE (`placement/`): a job with one GPU or none that names its results folder (`--fetch-back`) and no `--site` runs on the best
machine that can take it, here or elsewhere. One with a GPU may move while it runs; one without goes to another slurm only when it would wait here. It stays one job of this slurm: what it asks for changes. The
places are printed as a table (folders outside `--repo` go too, `outside/carried.py`), with what each costs and why one is left out (README, section 7).

CHECK IN A DRY RUN: `--dry-run` only prints the job's `--check`. With `--run-check` (valid only with `--dry-run`, and not
with `--site`) the dry run runs it as a real submission does, in `checks.settle`: the same time limit, folder, hidden GPU
and pass cache, so the real submission right after reuses the pass. A failing check is refused as it is at the queue, so
a caller dry-running a chain of jobs first sees every job's check fail before any job is queued.

Every job gets `--requeue` (a `steady` job is protected by its partition's `PreemptMode=OFF`, not by
`--no-requeue`, which would also stop recovery after a node failure) and `--open-mode=append` (a
requeued job keeps its first leg's log). The job name is `P:class:NAME`.
"""

from __future__ import annotations

import argparse
import contextlib
import itertools
import json
import math
import os
import pwd
import re
import shlex
import shutil
import subprocess
import sys
import time
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import audit  # noqa: E402 - path set just above
import busy
import checks
import cores
import fetch_back
import gpu_jobs  # noqa: E402
import jobs_view
import lend
import machines
import portability
import reading
import remote
import short_jobs
import site_config
import sites_view
import staying
import turing_first
import wait
from access import TOOLS_PROJECT, Access
from gpu_jobs import (  # shared with the job wrapper's advice (D37)
    AUTO_MARGIN,
    CORES_MARGIN,
    MB_PER_G,
    OOM_BUMP_RATIO,
)
from outside import borrowed, carried, guard, submission
from outside import provider as outside_provider
from placement import hand_in
from placement import record as placement_record
from placement.placer import TIMER as PLACE_TIMER

HERE = Path(__file__).resolve().parent
GATE = HERE.parent / "dgx" / "dgx_submit.sh"
KEEPER_UNIT = "slurm-gpu-lease-keeper"
#: The keeper rewrites its state every 5 s (`gpu_lease_keeper.py --interval`); a heartbeat older than this means it is down.
KEEPER_STALE_S = 60
#: Longest `--comment` we write: our choice (it keeps `squeue` output readable), not a slurm limit.
COMMENT_MAX = 200
#: --mem auto with no clean run: the largest peak of the crashed or pre-empted runs (a lower bound), plus this share.
UNCLEAN_MARGIN = gpu_jobs.TUNING.unclean_margin  # site file [tuning]
#: --mem with no measured run, for a GPU job: slurm's "all of the memory on each node".
WHOLE_BOX = "0"
DEFAULT_CPUS = 4  # a CPU-only job, or any job on a site whose nodes have no GPUs
#: A hand-set --cpus more than this many times the cores from history warns (never a refusal, as for memory).
CORES_OVER_ASK = gpu_jobs.TUNING.cores_over_ask  # site file [tuning]
_DURATION = re.compile(r"^(\d+(?:\.\d+)?)([smh]?)$")
_UNIT_S = {"": 1, "s": 1, "m": 60, "h": 3600}


class Refused(Exception):
    """A submission this tool will not make; the message says why."""


def seconds(text: str) -> float:
    match = _DURATION.match(text.strip())
    if not match:
        msg = f"not a duration: {text!r} (use 90, 30m or 2h)"
        raise Refused(msg)
    return float(match.group(1)) * _UNIT_S[match.group(2)]


def resolve_mem(mem: str | None, name: str | None, gpu: bool) -> str | None:
    """The `--mem` to ask slurm for. A stated figure is used as given; none (or `auto`) is the highest peak of the 3
    newest clean runs of `name` plus `AUTO_MARGIN`, only for a job given `--name` (the default name, the command's
    first word such as `python`, is shared by unrelated jobs); with no clean run, the largest peak of its crashed or
    pre-empted runs plus `UNCLEAN_MARGIN`; with no measured run at all, the whole box for a GPU job (`0`: slurm grants
    every byte it hands out) and slurm's own default for a CPU job. The wrapper measures every run, so only a
    named job's first run takes the whole box.

    After a run of the name was killed for memory, with no clean run since (`gpu_jobs.memory_kill`), the ask is at
    least `gpu_jobs.bumped_mem_mb` of what that run was given, never below the history's ask,
    and the whole box when that is more than any node gives jobs (D35)."""
    if mem not in (None, "auto"):
        return mem
    if name is None:
        return WHOLE_BOX if gpu else None
    history = None  # GiB
    for clean, margin in ((True, AUTO_MARGIN), (False, UNCLEAN_MARGIN)):
        if (peak := gpu_jobs.measured_peak_bytes(name, clean=clean)) is not None:
            history = math.ceil(peak * (1 + margin) / 1024**3)
            break
    if (kill := gpu_jobs.memory_kill(name)) is not None:
        said = f"run {kill.job_id} of {name!r} was killed by {kill.by}"
        if kill.asked_mb is None:
            warn(f"{said}, but what it was given is unknown (no --mem, and accounting does not say); sized from its "
                 "history instead")
        elif kill.asked_mb == 0:
            warn(f"{said} with the whole box given; it asks for the whole box again")
            return WHOLE_BOX
        else:
            # a stop-gap stop measured what the run held (host + card, D44): never ask below that plus the margin
            ask = math.ceil(max(gpu_jobs.bumped_mem_mb(kill.asked_mb, kill.used_mb), (history or 0) * MB_PER_G) / MB_PER_G)
            most_mb = max((node.jobs_mb for node in gpu_jobs.load_site().nodes), default=None)
            said += f" with {_gb(kill.asked_mb)} given"
            rule = f"at least {OOM_BUMP_RATIO:g} times that (D35)"
            if kill.used_mb is not None:
                said += f" and {_gb(kill.used_mb)} measured in use (memory + card)"
                rule = f"at least {OOM_BUMP_RATIO:g} times what it was given and what it used plus {AUTO_MARGIN:.0%} (D35, D44)"
            if most_mb is not None and ask * MB_PER_G > most_mb:
                warn(f"{said}; that is more than any node gives jobs, so it asks for the whole box")
                return WHOLE_BOX
            print(f"[submit] memory: {said}; asking {ask}G, {rule}")
            return f"{ask}G"
    if history is not None:
        return f"{history}G"
    if gpu:
        warn(f"no measured run called {name!r}: it asks for the whole box and waits for every other job; "
             "pass --mem from a similar job's footprint (slurm/footprint.py NAME) to let it start beside them")
        return WHOLE_BOX
    return None


def warn(text: str) -> None:
    print(f"[submit] warning: {text}", file=sys.stderr)


def _gb(megabytes: float) -> str:
    return f"{megabytes * 1024**2 / 1e9:.1f} GB"


_UNIT = re.compile(r"[\w-]+")


def parse_size(raw: list[str] | None) -> tuple[float, str] | None:
    """`--size COUNT UNIT` as (count, unit): a finite count above 0, one word for the unit (case folded)."""
    if raw is None:
        return None
    count_text, unit = raw[0], raw[1].strip().casefold()
    try:
        count = float(count_text)
    except ValueError:
        count = math.nan
    if not (math.isfinite(count) and count > 0):
        msg = f"--size {count_text!r} {raw[1]!r}: the count must be a number above 0"
        raise Refused(msg)
    if not _UNIT.fullmatch(unit):
        msg = f"--size {count_text} {raw[1]!r}: the unit must be one word (letters, digits, - or _)"
        raise Refused(msg)
    return count, unit


def memory_from_size(project: str, size: tuple[float, str], mem: str | None, resolved: str | None, gpu: bool,
                     site: site_config.Site, name: str | None = None) -> tuple[str | None, dict[str, object]]:
    """D48: the `--mem` to ask for a job declaring `size`, and what is kept in its record. `mem` is what was typed,
    `resolved` what `resolve_mem` made of it. `recommend` prints the figure and asks as before; `enforce` asks the larger
    of it and the name's own measured figure, unless `--mem` was typed (which only warns when below the size's peak) or
    the figure is the whole box (printed, never applied: it would wait for every other job); `off` says nothing."""
    policy = site.memory_from_size
    record: dict[str, object] = {"policy": str(policy), "figure": None, "applied": False}
    if policy is site_config.Policy.OFF:
        return resolved, record
    count, unit = size
    figure = gpu_jobs.size_memory(project, unit, gpu, count)
    if figure is None:
        print(f"[submit] memory from size: no earlier run of {project} declared {unit!r}; asking as before")
        return resolved, record
    kill = figure.kill
    bump_mb = gpu_jobs.bumped_mem_mb(kill.asked_mb, kill.used_mb) if kill is not None and kill.asked_mb else 0.0
    if figure.base_bytes is None and not bump_mb:
        print(f"[submit] memory from size: {figure.line}; asking as before")
        return resolved, record
    want_mb = max((figure.base_bytes or 0) * (1 + AUTO_MARGIN) / gpu_jobs.SLURM_MB, bump_mb)
    option = gpu_jobs.mem_option(want_mb, max((node.jobs_mb for node in site.nodes), default=None))
    record["figure"] = option
    said = figure.line + (f"; run {kill.job_id} at {kill.count:g} {unit} was killed for memory" if bump_mb else "")
    if mem not in (None, "auto"):
        typed_mb = gpu_jobs.mem_mb_or_none(mem)
        if figure.base_bytes and typed_mb and typed_mb * gpu_jobs.SLURM_MB < figure.base_bytes:
            warn(f"--mem {mem} is below the {figure.base_bytes / gpu_jobs.GB:.1f} GB peak of {said}")
        return resolved, record
    whole = option == WHOLE_BOX
    named_mb = None if resolved in (None, WHOLE_BOX) else gpu_jobs.mem_mb(resolved)  # the whole box is no measurement
    if policy is site_config.Policy.ENFORCE and resolved == WHOLE_BOX and name and gpu_jobs.memory_kill(name):
        # here the whole box is the name's own kill bump (more than any node lends), the larger figure: it stands
        print(f"[submit] memory from size: {option} ({said}); asking the whole box: {name!r}'s last run was killed "
              "for memory and needs more than any node gives jobs")
        return resolved, record
    if policy is site_config.Policy.ENFORCE and not whole:
        chosen = option if named_mb is None or gpu_jobs.mem_mb(option) >= named_mb else resolved
        record["applied"] = chosen == option
        print(f"[submit] memory from size: asking {chosen} ({said})" if chosen == option else
              f"[submit] memory from size: {option} ({said}); asking {chosen}, the name's own measured figure, larger")
        return chosen, record
    print(f"[submit] memory from size: would ask {option} ({said})"
          + ("; the whole box is never applied from a size" if whole else ""))
    return resolved, record


def warn_memory(mem: str | None, name: str | None, gpu: bool) -> None:
    """C1: a job named `name` with a measured footprint that states `--mem` by hand warns when it is below the peak (the
    memory floor may kill it) or `0` (the whole box: it waits for every other job). Warnings only, never a refusal."""
    peak = None if name is None or mem in (None, "auto") else gpu_jobs.measured_peak_bytes(name)
    if peak is None:
        return
    asked_mb = gpu_jobs.mem_mb_or_none(mem)
    if asked_mb is None:
        return  # not slurm notation: sbatch reports it
    if asked_mb == 0:
        auto = resolve_mem(None, name, gpu)
        warn(f"--mem 0 asks for the whole box, so the job waits for every other job; {name!r} peaked at "
             f"{peak / 1e9:.1f} GB, and --mem auto would ask for {_gb(gpu_jobs.mem_mb(auto))}")
    elif asked_mb * 1024**2 < peak:
        warn(f"--mem {mem} ({_gb(asked_mb)}) is below the {peak / 1e9:.1f} GB {name!r} peaked at on one of its last "
             f"{gpu_jobs.HISTORY_RUNS} clean runs; the memory floor may kill the job")


def settle_check(arguments: argparse.Namespace, site: site_config.Site, *, dry_run: bool,
                 said: str = "[submit]") -> checks.Outcome:
    """D47: the submission's check, settled under the site's `require_check`, its lines printed; `Refused` when it
    fails or the policy refuses (nothing is queued)."""
    try:
        outcome = checks.settle(arguments.check, arguments.no_check, site.require_check, arguments.workdir, dry_run=dry_run)
    except checks.CheckRefused as refusal:
        raise Refused(str(refusal)) from None
    for line in outcome.lines:
        print(f"{said} check: {line}", file=sys.stderr if line.startswith("warning:") else sys.stdout)
    if told := checks.hint(site.gpu_check_hint, arguments.check, gpu=arguments.gpu):
        print(f"{said} check: note: {told}", file=sys.stderr)
    return outcome


def refuse_no_resume(arguments: argparse.Namespace) -> None:
    if getattr(arguments, "job_class", None) == gpu_jobs.JobClass.RESUME and not arguments.resume_ok:  # an urgent job has no class yet
        raise Refused("a resume job needs --resume-ok: running its command again must continue from its latest checkpoint")


def settle_reading(arguments: argparse.Namespace, site: site_config.Site, said: str = "[submit]") -> None:
    """A long job is read by somebody else first (`reading.py`); `Refused` when it may not go."""
    if arguments.dry_run:
        return

    def before() -> None:
        refuse_no_resume(arguments)
        if getattr(arguments, "site", None) not in site.remotes:  # another slurm settles the check itself, by its own policy
            try:
                checks.settle(arguments.check, arguments.no_check, site.require_check, arguments.workdir, dry_run=True)
            except checks.CheckRefused as refusal:
                raise Refused(str(refusal)) from None
        print(f"{said} reading: somebody else reads this job now, 2 to 3 minutes and at most {site.reading.wait_minutes:g}; "
              "do not cut this command off", flush=True)

    try:
        lines = reading.settle(arguments, site.reading, seconds, before=before)
    except reading.ReadingRefused as refusal:
        raise Refused(str(refusal)) from None
    for line in lines:
        print(gpu_jobs.printable(f"{said} reading: {line}"))


def room_for(need: jobs_view.Need, site: site_config.Site,
             queue: list[gpu_jobs.QueuedJob] | None) -> list[jobs_view.NodeRoom] | None:
    """D48: what `need` has free on each node it may use now (`jobs_view.room`); None when slurm does not answer."""
    rooms = None if queue is None else jobs_view.rooms_now({job.job_id: job for job in queue}, site)
    return None if rooms is None else rooms(need)


def print_room(need: jobs_view.Need, rooms: list[jobs_view.NodeRoom] | None) -> None:
    """D48: what the job needs against what each node it may use has free now, and which running jobs hold the rest.
    Information only; nothing when slurm does not answer."""
    if rooms is None:
        return
    for line in jobs_view.room_text(rooms, need, queued=False):
        print(gpu_jobs.printable(f"[submit] room: {line}"))  # names and projects are what their submitters typed


#: How the line of `tell_unshared` begins; tools that try a job first look for it.
WHOLE_FOR_A_SHARE = "waits for the whole card though it asked for a share"


def tell_unshared(name: str | None, rooms: list[jobs_view.NodeRoom] | None, queue: list[gpu_jobs.QueuedJob] | None) -> None:
    """For a job whose `--max-jobs` got it no share: say so where it was never measured and waits only because others share the card now."""
    measured = name and (gpu_jobs.measured_peak_bytes(name) or gpu_jobs.measured_peak_bytes(name, clean=False))
    sharing = any(job.shards and job.state == gpu_jobs.State.RUNNING for job in queue or ())
    if not measured and sharing and rooms and all(jobs_view.Lack.GPUS in room.lacks for room in rooms):
        print(f"[submit] {WHOLE_FOR_A_SHARE}: no run of it was measured, so it gets all of the card, which other jobs share now. With --fetch-back RESULTS it may run on "
              "another machine; without --max-jobs its share comes from how busy its program kept the card in earlier runs")


def silent(arguments: argparse.Namespace, site: site_config.Site, gpus: int) -> list[str]:
    """The user's other machines that this job could run on, when it does not say where it may run (the module docstring's SAY WHERE); else none."""
    said = ("site", "fetch_back", "only", "node", "service", "anywhere", "sent_here")
    if site.say_where is site_config.SayWhere.OFF or gpus > 1 or any(getattr(arguments, name, None) for name in said):
        return []
    return hand_in.others(machines.mine(site), arguments.project, _place(arguments), gpu=bool(gpus))


def say_where(arguments: argparse.Namespace, site: site_config.Site, others: list[str], then: str = turing_first.ON_THE_BEST) -> str:
    """What such a job is told."""
    repo = arguments.repo or hand_in.top_of(arguments.workdir) or arguments.workdir
    folders = carried.outside_folders(hand_in.words_to_find(arguments.command), repo.resolve())
    without = "--max-jobs" if (arguments.max_jobs or 1) > 1 else "--size" if getattr(arguments, "size", None) else ""
    kept = hand_in.hours_unsaid(arguments.project, time.time())
    past = f"\n  In the last week {kept:.1f} hours of this project's jobs stayed on this machine because they said neither." if kept >= 0.1 else ""
    return turing_first.both_ways(others, folders, pays=hand_in.that_cost(site, others, time.time()), then=then, without=without) + past


def settle_turing_first(argv: list[str], arguments: argparse.Namespace, site: site_config.Site,
                        rooms: list[jobs_view.NodeRoom] | None, unsaid: str) -> turing_first.Decision:
    """The module docstring's TURING FIRST, and SAY WHERE for a job that would wait: print the decision line (a dry run too), `Refused` when it is a
    refusal. `unsaid`: what `say_where` tells a job that is refused when it would wait, "" for any other."""
    there = site.remotes.get(site.idle_alternative)
    closed = there.access.refusal(site.idle_alternative, gpu_jobs.current_user(), arguments.project, _place(arguments)) if there else ""
    decision = turing_first.decide(
        alternative=site.idle_alternative, closed=closed, asks=bool(unsaid), gpus=arguments.gpus, via_site=bool(arguments.site), after=arguments.after,
        local=turing_first.local_verdict(rooms), stays=bool(staying.is_kept(arguments) or arguments.node or arguments.sent_here),
        read_remote=lambda: turing_first.read(site, site.idle_alternative))
    print(gpu_jobs.printable(decision.line(site.idle_alternative)))
    if decision.verdict is turing_first.Verdict.REFUSED:
        raise Refused(turing_first.remedy(argv, site.idle_alternative, arguments))
    if decision.verdict is turing_first.Verdict.UNSAID:
        raise Refused(unsaid)
    return decision


def runs_elsewhere(arguments: argparse.Namespace, site: site_config.Site, outside: submission.Prepared | None, handed: hand_in.Handed | None) -> bool:
    """It starts on another machine or waits for one: urgent work here would be another job."""
    named_there = arguments.node and arguments.node not in {node.name for node in site.full_nodes}
    return bool(outside or named_there or (handed and not (handed.choice.to and handed.choice.to.place.here)))


def settle_short(arguments: argparse.Namespace, site: site_config.Site, *, named: str | None, mem: str | None, need: jobs_view.Need,
                 rooms: list[jobs_view.NodeRoom] | None, queue: list[gpu_jobs.QueuedJob] | None, elsewhere: bool) -> None:
    """A short job that would wait runs now as urgent work, or says why it can wait (`short_jobs.py`); `Refused` when it does neither."""
    settings = site.short_jobs
    if settings is None or settings.policy is site_config.Policy.OFF:
        return
    decision = short_jobs.decide(
        arguments, settings, may_be_urgent=site_config.is_admin(site, gpu_jobs.current_user()), elsewhere=elsewhere, need=need, rooms=rooms,
        queue={job.job_id: job for job in queue or ()}, expected_s=lambda: reading.expected_s(arguments, named, seconds))
    reading.log(short_jobs.LOG, f"{decision.verdict} | {arguments.project}:{arguments.name} | {decision.minutes:.0f} min | {', '.join(decision.blockers) or '-'}"
                f" | {arguments.can_wait or '-'}{' | dry run' if arguments.dry_run else ''}", time.time())
    if decision.verdict not in short_jobs.REFUSALS:
        return
    asked = None if mem == WHOLE_BOX else mem or (None if arguments.gpus else str(site.default_mem_mb))
    told = short_jobs.refusal(decision, short_jobs.urgent_command(
        arguments, mem=asked, name=named, limit_minutes=settings.limit_minutes))
    if settings.policy is site_config.Policy.ENFORCE:
        raise Refused(told)
    warn(told)


def warn_device(arguments: argparse.Namespace, queue: list[gpu_jobs.QueuedJob] | None) -> None:
    """C4: a CPU-only job told `--device cpu` while no GPU job runs or waits: the GPU is free and may finish it far sooner."""
    command = arguments.command
    on_cpu = "--device=cpu" in command or any(a == "--device" and b == "cpu" for a, b in itertools.pairwise(command))
    if arguments.gpus or not on_cpu or queue is None:
        return
    reserved = any(j.uses_card and j.state in (gpu_jobs.State.RUNNING, gpu_jobs.State.PENDING) for j in queue)
    if not reserved:
        warn("the command says --device cpu but no GPU job is running or waiting: the GPU is free, and the work may "
             "finish far sooner there (resubmit with --gpu)")


#: Same-shape chained steps at which `--after` warns (D48 Part D): the proposal that asked for it named "2-3", and over
#: 14 days 76 of 1,216 submissions reached 3, so the warning stays rare enough to be read.
CHAIN_WARN = 3
#: Upstream ids the chain warning names; a longer chain shows its first step and an ellipsis, so the line stays one line.
CHAIN_IDS_SHOWN = 3

Shape = tuple[str, str, int, int]


def step_shape(job_id: str, queue: Mapping[str, gpu_jobs.QueuedJob], records: Mapping[str, Mapping[str, object]]) -> Shape | None:
    """(project, class, GPUs, shards) of a chained step: slurm's view while it is queued, else its record (where a shard
    job counts `gpus` 1 and keeps `shards`, so it reads as slurm shows it); None when neither says."""
    job = queue.get(job_id)
    if job is not None:
        return jobs_view.project_of(job.name), str(job.job_class or ""), job.gpus, job.shards
    record = records.get(job_id)
    if not record:
        return None
    gpus, shards = record.get("gpus"), record.get("shards")
    shards = shards if isinstance(shards, int) else 0
    return (str(record.get("project") or ""), str(record.get("job_class") or ""),
            0 if shards or not isinstance(gpus, int) else gpus, shards)


def chain_warning(after: list[str], shape: Shape, queue: Mapping[str, gpu_jobs.QueuedJob],
                  records: Mapping[str, Mapping[str, object]]) -> str | None:
    """D48 Part D: the warning for a job that is step `CHAIN_WARN` or later of consecutive same-shape steps, walking
    the first `--after` job's upstream side (`jobs_view.chain`: queue first, then the records' `after`). None below it."""
    steps: list[str] = []  # nearest first
    node = jobs_view.chain(after[0], queue, records) if after else None
    while node is not None and step_shape(node.job_id, queue, records) == shape:
        steps.append(node.job_id)
        node = node.before[0] if node.before else None
    if len(steps) + 1 < CHAIN_WARN:
        return None
    shown = [f"#{j}" for j in reversed(steps[:CHAIN_IDS_SHOWN])]
    ids = " -> ".join([f"#{steps[-1]}", "...", *shown] if len(steps) > CHAIN_IDS_SHOWN else shown)
    return (f"this is step {len(steps) + 1} of a chain of same-shape jobs ({ids} -> this): each step waits in the queue "
            "again and is sized alone; one job running the steps in order usually holds memory once and fails in one "
            "place (README, 'Chains')")


def warn_chain(arguments: argparse.Namespace, card_gpus: int, shards: int, queue: list[gpu_jobs.QueuedJob] | None) -> None:
    """Print `chain_warning` for this submission; nothing without `--after` or when slurm does not answer."""
    if not arguments.after or queue is None:
        return
    by_id = {job.job_id: job for job in queue}
    records = wait.all_sidecars({job.job_id: job.user for job in queue})  # a queued job's record counts only from its user
    shape = (arguments.project, arguments.job_class, card_gpus, shards)
    line = chain_warning(arguments.after, shape, by_id, records)
    if line:
        warn(gpu_jobs.printable(line))


def comment(what: str) -> str:
    """The `--what` text as a one-line slurm comment, cut to `COMMENT_MAX` characters."""
    return what.replace("\r", " ").replace("\n", " ")[:COMMENT_MAX]


def keeper_running(now: float | None = None) -> bool:
    """Whether the keeper's heartbeat is fresh. Read from its state file, not `systemctl --user`: the keeper is a user
    unit of the site's keeper user, which another submitter's systemd cannot see (found in the container cluster, F1)."""
    state = gpu_jobs.read_json(gpu_jobs.keeper_state_path()) or {}
    updated = state.get("updated_at")
    if not isinstance(updated, (int, float)):
        return False
    return (time.time() if now is None else now) - updated < KEEPER_STALE_S


def require_keeper(site: site_config.Site) -> None:
    """Refuse when the site has a lease and the keeper's heartbeat is stale."""
    if site.lease and not keeper_running():
        msg = f"the lease keeper ({KEEPER_UNIT}) is not running; start it before submitting"
        raise Refused(msg)


def known_to_slurm(job_id: str) -> bool:
    done = subprocess.run(["scontrol", "show", "job", job_id], capture_output=True, text=True, check=False)
    return done.returncode == 0


def run_gate(repo: Path, entry: str, command: list[str], manifest_copy: Path | None, searches: list[str] = ()) -> None:
    """`manifest_copy`: where the job reads what was verified; None for a trial, which queues no job and leaves nothing in the project."""
    stage = Path("outputs", "dgx_gate", Path(entry).stem if manifest_copy else f"trial-{os.getpid()}")
    made = [folder for folder in (repo / stage.parent, repo / stage.parent.parent) if not folder.exists()]
    env = dict(os.environ, AUTOCAST_DGX_GATE_CHECK_ONLY="1", AUTOCAST_DGX_HOST="localhost", AUTOCAST_DGX_ROOT=str(repo), AUTOCAST_DGX_STAGE=str(stage))
    try:
        done = subprocess.run(
            [
                "bash", str(GATE), "--repo", str(repo), "--entry", entry,
                *(arg for root in searches for arg in ("--search", root)),
                "--gpu-leg-at-launch", "slurm: the job wrapper checks the card when the job starts",
                "--", *command,
            ],
            env=env,
            check=False,
        )
    finally:
        if manifest_copy is None:
            shutil.rmtree(repo / stage, ignore_errors=True)
            for folder in made:
                with contextlib.suppress(OSError):  # another trial is in it
                    folder.rmdir()
    if done.returncode != 0:
        msg = f"the DGX gate refused (exit {done.returncode}); nothing was queued"
        raise Refused(msg)
    if manifest_copy is not None:
        manifest_copy.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(repo / stage / "manifest.json", manifest_copy)


def sbatch_script(
    arguments: argparse.Namespace,
    *,
    mem: str | None,
    log: Path,
    manifest: Path | None,
    partition: str | None = None,
    extra: tuple[str, ...] = (),
    needs_lease: bool | None = None,
    node_python: str | None = None,
    requirements: tuple[tuple[str, str, str], ...] = (),
    shards: int = 0,
    placed: Path | None = None,
    asks: placement_record.Shape | None = None,
    part_time: bool | None = None,
) -> str:
    """The job script: directives, then one line running the wrapper. `shards` > 0 asks for that many shards of a
    shared card instead of the GPU (the wrapper then tells it is a shard job from slurm's environment). `urgent.py` passes its own partition and no
    level (its partition goes first whatever the level). A job that may land in `part_time` runs the wrapper with
    `node_python` (the site's interpreter there), never the submitter's own, whose venv path that machine lacks; it is also handed `requirements` (what
    `portability.decide` checked) to check again when it starts there. A job that may run on several machines has its folder in `placed`,
    and `asks` for what its first one needs; the wrapper's own line is the same wherever it runs, so `part_time` says whether it may ever
    land there (None: as `partition` says)."""
    label = arguments.job_class
    level = getattr(arguments, "level", None) or gpu_jobs.Level.NORMAL
    partition = partition or gpu_jobs.partition_for(
        gpu_jobs.JobClass(label), arguments.gpus, service=getattr(arguments, "service", False)
    )
    lines = [
        "#!/bin/bash",
        f"#SBATCH --partition={partition}",
        f"#SBATCH --job-name={arguments.project}:{label}:{arguments.name}",
        f"#SBATCH --cpus-per-task={asks.cpus if asks else arguments.cpus}",
        f"#SBATCH --qos={level}",
        "#SBATCH --requeue",
        "#SBATCH --open-mode=append",
        f"#SBATCH --output={log}",
        f"#SBATCH --chdir={arguments.workdir}",
    ]
    if asks:
        lines.append(f"#SBATCH --mem={asks.mem_mb}")
    elif mem:
        lines.append(f"#SBATCH --mem={mem}")
    gpus = asks.gpus if asks else arguments.gpus or int(arguments.gpu)
    if shards:
        lines.append(f"#SBATCH --gres=shard:{shards}")
    elif gpus:
        lines.append(f"#SBATCH --gres=gpu:{gpus}")
    if getattr(arguments, "what", None):
        lines.append(f"#SBATCH --comment={shlex.quote(comment(arguments.what))}")
    if arguments.after:
        lines.append(f"#SBATCH --dependency=afterok:{':'.join(arguments.after)}")
    lines += [f"#SBATCH {directive}" for directive in extra]
    on_part_time = gpu_jobs.Partition.PART_TIME in partition.split(",") if part_time is None else part_time
    wrapper = [node_python if on_part_time and node_python else sys.executable, str(HERE / "job_wrapper.py"), "--wait-limit", str(seconds(arguments.wait_limit))]
    if arguments.gpu if needs_lease is None else needs_lease:
        wrapper.append("--needs-lease")
    if arguments.gpu:
        wrapper.append("--needs-card")
    if arguments.max_jobs != 1 and not shards:
        wrapper += ["--max-jobs", str(arguments.max_jobs)]
    if on_part_time and requirements:
        wrapper += ["--require", json.dumps(requirements)]
    if manifest:
        wrapper += ["--manifest", str(manifest), "--repo", str(arguments.repo)]
    if placed:
        wrapper += ["--placed", str(placed)]
    lines.append(f"exec {shlex.join([*wrapper, '--', *arguments.command])}")
    return "\n".join(lines) + "\n"


def _place(arguments: argparse.Namespace) -> Path:
    """Where the project's code is, for a machine open to the projects of one folder."""
    return arguments.repo or arguments.workdir


def own_machine(site: site_config.Site, name: str) -> site_config.Site:
    """The site with this user's own machine `name` in it, when the site file has none of that name (`machines.py`)."""
    if name in site.remotes or name in site.outside:
        return site
    mine = machines.mine(site)
    if borrowed.AT in name and (name not in mine.lent or mine.lent[name].closed) and machines.choose(name):  # asked again: it may be lent since
        mine = machines.mine(site)
    if name in mine.lent and mine.lent[name].closed:
        raise Refused(f"--site {name}: {mine.lent[name].owner} lends it to you no more ({mine.lent[name].closed})")
    if borrowed.AT in name and name not in mine.lent:
        machine, _, owner = name.partition(borrowed.AT)
        raise Refused(f"--site {name}: {owner} lends you nothing called {machine} (`gpujobs-pool list` shows what is lent to you)")
    if name in mine.leaving:
        raise Refused(f"--site {name}: it is being removed and takes no new job (`gpujobs-pool list`)")
    if why := mine.problem(name):
        raise Refused(f"--site {name}: {why}")
    return mine.site


def refuse_by_access(arguments: argparse.Namespace, site: site_config.Site, said: str = "[submit]") -> frozenset[str]:
    """The one place that asks who and which project a machine is open to (`access.py`): refuses for the machine that
    `--site` names; without one, the names of the nodes here that do not take the job, each with a line. Timing a
    machine (`measure.py`, under `TOOLS_PROJECT`) is no project of anybody's, so a machine's list of projects does not stop its owner."""
    user, project = gpu_jobs.current_user(), arguments.project

    timing = project == TOOLS_PROJECT and HERE / "measure.py" in {(arguments.workdir / word).resolve() for word in arguments.command}

    def refusal(name: str, access: Access) -> str:
        errand = timing and (user == access.owner or site_config.is_admin(site, user))
        return (replace(access, projects=()) if errand else access).refusal(name, user, project, _place(arguments))

    named = getattr(arguments, "site", None)
    if named:
        machine = site.remotes.get(named) or site.outside.get(named)
        if machine and (why := refusal(named, machine.access)):
            raise Refused(why)
        return frozenset()
    closed = {node.name: why for node in site.nodes if (why := refusal(node.name, node.access))}
    for why in closed.values():
        print(gpu_jobs.printable(f"{said} left out: {why}"))
    return frozenset(closed)


def others_than(name: str, site: site_config.Site) -> frozenset[str]:
    """The machines of this slurm that a job for `--node NAME` must stay off."""
    known = {node.name for node in site.nodes}
    if name not in known:
        raise Refused(f"--node {name}: this slurm has {', '.join(sorted(known))}")
    return frozenset(known - {name})


def refuse_without_node(site: site_config.Site, closed: frozenset[str]) -> None:
    """Refuse a job for the full machines when `refuse_by_access` closed every one of them."""
    if closed.issuperset(node.name for node in site.full_nodes):
        raise Refused("no machine of this site takes the job: see the lines above for who and which projects each is open to")


def beyond_loan(project: str, user: str, site: site_config.Site) -> frozenset[str]:
    """The part-time nodes lent to this user with limits that this job would pass, each with a line. Slurm keeps who may run there; the limits
    are kept here."""
    lent = machines.mine(site).nodes
    queue = gpu_jobs.read_queue() if lent else None
    closed = {name: why for name, theirs in lent.items() if not site_config.is_admin(site, user)
              for terms in theirs if (why := lend.node_refusal(terms, user, project, queue))}
    for name, why in closed.items():
        print(gpu_jobs.printable(f"[submit] part_time: {name} is left out: {why}"))
    return frozenset(closed)


def place_on_part_time(arguments: argparse.Namespace, site: site_config.Site, mem: str | None,
                       closed: frozenset[str] = frozenset()) -> portability.Decision | None:
    """The part-time nodes this job may use, `closed` ones aside, and why not the others (printed, one line each); None when the job is not
    offered to any (not an eligible job, or the site has no node that takes unasked jobs, or `--mem` is not slurm's
    notation, which sbatch reports). `--anywhere` is a vouching: size is still checked, the paths are not."""
    if not gpu_jobs.part_time_eligible(gpu_jobs.JobClass(arguments.job_class), arguments.gpus, service=arguments.service,
                                       no_anywhere=arguments.no_anywhere):
        return None
    user = pwd.getpwuid(os.getuid()).pw_name
    if not site_config.may_use_part_time(site, user):
        if arguments.anywhere:
            raise Refused(f"--anywhere: only members of {site.part_time_group} may use the part-time machines; an admin adds you "
                          "with: sudo slurm/install/install.py part-time-user add USER, and you need an account with the same "
                          "user id on those machines")
        print(f"[submit] part_time: {user} is not in group {site.part_time_group}, so this job stays on the full machines")
        return None
    nodes = [n for n in site.part_time_nodes if (arguments.anywhere or n.default_jobs) and n.name not in closed | beyond_loan(arguments.project, user, site)]
    try:
        memory_mb = None if mem is None else gpu_jobs.mem_mb(mem)
    except (ValueError, IndexError):
        return None
    if not nodes:
        return None
    try:
        named = portability.named_paths(arguments.command, arguments.workdir, arguments.repo)
    except ValueError as exc:  # the program cannot be told from the words (env -S): its paths cannot be checked
        if not arguments.anywhere:
            print(gpu_jobs.printable(f"[submit] part_time: {exc}; this job stays on the full machines"))
            return None
        named = []  # vouched for: the paths are not checked
    top = Path(arguments.repo or arguments.workdir).resolve()  # what is in the repository goes with it
    carried = [Path(os.path.normpath(top / Path(given).expanduser())) for given in (*(arguments.data or ()), *(arguments.fetch_back or ()))]
    named += [portability.Need(portability.Role.FILE, str(path)) for path in carried if not path.resolve().is_relative_to(top)]
    decision = portability.decide(
        nodes, cpus=arguments.cpus, memory_mb=memory_mb, check_paths=not arguments.anywhere, python=site.node_python,
        needs=[*named, portability.Need(portability.Role.TOOLS, str(HERE.resolve()))],  # the script runs the wrapper from here
    )
    print("\n".join(v.line() for v in decision.verdicts))
    if arguments.anywhere:
        print("[submit] part_time: the submitter vouches for this job, so the path checks were skipped (size was checked)")
        if not decision.included:
            why = "; ".join(f"{v.node}: {v.reason}" for v in decision.verdicts)
            msg = f"no part-time machine can take this job ({why}); ask for what the machine lends, or leave the request out"
            raise Refused(msg)
    return decision


def priority_line(site: site_config.Site, user: str, *, cpu_only: bool) -> str | None:
    """For a submitter the site lists in `priority_users` (D59): what that means for this job, in one line; None for
    anyone else."""
    floor = site.priority_users.get(user)
    if floor is None:
        return None
    line = f"[submit] priority user: this job counts as at least {floor} in the waiting line, whatever --level says"
    if not site.pause_lower_levels:
        return line
    if cpu_only:
        return line + ("; it pauses running CPU-only jobs of a lower level and starts within about a minute when they hold "
                       "the room it needs, on fast cores where it can")
    return line + "; running low-level GPU jobs that continue from a checkpoint make way for it, others do not"


def share_by_busy_time(arguments: argparse.Namespace, asked: int | None, mem: str | None, site: site_config.Site, node: site_config.Node) -> gpu_jobs.Packing | None:
    """D82: the share of the card a job asks for from how busy its program kept it in earlier runs (`busy.py`); None when that says
    nothing (`off`, the number of jobs was stated, no earlier run). Prints the decision. A job that asks for all the memory leaves none
    for another, so it has the whole card."""
    if site.sharing_from_history is site_config.Policy.OFF or asked is not None or not site.unified_memory:
        return None
    if (found := busy.look_up(arguments.project, arguments.command)) is None:
        return None
    share = busy.packing(found, node, arguments.cpus)
    if share.shards and mem in (None, WHOLE_BOX):
        share = gpu_jobs.Packing(line="its program leaves the card room for others, but it asks for all the memory -> the whole card")
    print(gpu_jobs.printable(f"[submit] card: {'' if busy.applies(site) else 'would share: '}{share.line}"))
    return share if busy.applies(site) else None


def resolve_packing(arguments: argparse.Namespace, named: str | None, site: site_config.Site, mem: str | None) -> gpu_jobs.Packing:
    """Share the card with other copies of a named job, as far as its measurements allow (D27-D30). Only one card of a
    site whose card has shards is ever shared (`--gpus` above 1 never is), and only a job given `--name`: the default
    name is shared by unrelated jobs. Prints the decision, and a warning when the job has outgrown its measurement.
    Without a `--max-jobs` or a measurement the program's own busy time decides (`share_by_busy_time`)."""
    node = site_config.gpu_node(site)
    if arguments.gpus != 1 or node is None or not node.gpus[0].shards:
        return gpu_jobs.Packing()
    asked, arguments.max_jobs = arguments.max_jobs, 1  # the level is settled here: the wrapper's declared-sharing flag is for sites without shards
    record = gpu_jobs.measured_sharing(named) if named else None
    if record is None and (share := share_by_busy_time(arguments, asked, mem, site, node)):
        return share
    if named is None:
        if asked and asked > 1:
            warn(f"--max-jobs {asked} needs --name (the default name is shared by unrelated jobs): the whole card")
        return gpu_jobs.Packing()
    peak = gpu_jobs.measured_peak_bytes(named) or gpu_jobs.measured_peak_bytes(named, clean=False)
    packing = gpu_jobs.plan_packing(
        gpu=node.gpus[0], node=node, record=record, peak_bytes=peak, fraction=site.sharing_memory_fraction,
        cpus_asked=arguments.cpus, explicit_level=asked, margin=AUTO_MARGIN,
    )
    if packing.line:
        print(f"[submit] sharing {named}: {packing.line}")
    measured = int((record or {}).get("peak_bytes") or 0)
    if peak and measured and peak > measured * (1 + AUTO_MARGIN):
        warn(f"{named!r} peaked at {peak / 1e9:.1f} GB on its last clean run, above the {measured / 1e9:.1f} GB its "
             "sharing level was measured at: re-measure (slurm/sharing.py measure)")
    return packing


def resolve_cpus(asked: int | None, gpus: int, site: site_config.Site, shared_cores: int = 0,
                 speeds: cores.CoreSpeeds | None = None) -> int:
    """`--cpus`, else for a GPU job the cores the site holds for its GPUs (`cores_per_gpu`) or, unset, its GPUs'
    share of the GPU node's cores, else DEFAULT_CPUS. On a host whose cores differ (`speeds`) and whose GPU node has no
    `fast_cpus`, a whole-card GPU job is raised to the fewest cores that always include a fast one (D33); with
    `fast_cpus` slurm binds it to the fast cores instead (`binding`, D46), so it keeps what it asked for.

    A GPU job given the old flat 4 cores was CPU-bound: the same inference timing ran 2-14x slower than with all 20
    (slurm jobs 254 and 258, 2026-10-19), while the other cores sat idle behind the one GPU.
    """
    cpus = asked if asked is not None else _default_cpus(gpus, site, shared_cores)
    node = site_config.gpu_node(site)
    if not gpus or shared_cores or node is None or node.fast_cpus or speeds is None or len(speeds.khz) != node.cpus:
        return cpus  # no GPU, a shard job (its share of the held cores is fixed), bound to the fast cores, or speeds not this node's
    floor = min(speeds.fast_core_floor(), node.cpus)
    if cpus < floor:
        warn(f"a GPU job with {cpus} cores can run every one of them on this host's {node.cpus - floor + 1} slower cores, "
             f"which starves the GPU (measured 2026-11-04: 4 slow cores kept it 45% busy, 12 cores 86-92%); using {floor}, "
             "the fewest that always include a fast core")
        return floor
    return cpus


def _default_cpus(gpus: int, site: site_config.Site, shared_cores: int) -> int:
    if shared_cores:
        return shared_cores  # a shard job: its share of the cores held for the card
    node = site_config.gpu_node(site)
    if not gpus or node is None:
        return min(DEFAULT_CPUS, site.cpu_job_cap or DEFAULT_CPUS)  # a CPU-only job's default fits under the cap
    if node.cores_per_gpu:
        return node.cores_per_gpu * min(gpus, len(node.gpus))
    return max(1, node.cpus * min(gpus, len(node.gpus)) // len(node.gpus))


#: The directives that hold a GPU job to the fast cores its card is bound to (D46). Without `--ntasks` slurm 26.05.5
#: gave a 1- or 2-core job every core of the bound socket (private proof, 2026-11-09).
FAST_CORE_BINDING = ("--ntasks=1", "--gres-flags=enforce-binding")


def binding(cpus: int, gpus: int, shards: int, site: site_config.Site, said: str = "[submit]", *, strict: bool = False) -> tuple[str, ...]:
    """The directives for a GPU or shard job on a GPU node with `fast_cpus` (D46): `FAST_CORE_BINDING` when its cores
    fit in the fast ones, so it gets only fast cores (and waits for them, or pre-empts a `cpu_fill` job holding them);
    none above that, or for a shard job when the cores held for the card (which its copies share) exceed the fast
    ones: slurm then hands it the fast cores first and slow ones after (`strict`: its cores are its own, not a part of those held). Prints which.

    Strict binding can wait behind a `cpu` or `service` job that started on fast cores while the slow ones were full
    (slurm never pre-empts those). Accepted (D46): such `cpu` jobs ran 3.6 min at the median, 36 min at the 90th
    percentile over 14 days, while a GPU job left on slow cores is slow for its whole run."""
    node = site_config.gpu_node(site)
    if not (gpus or shards) or node is None or not node.fast_cpus:
        return ()
    if shards and not strict and node.gpu_cores > node.fast_cores:  # copies sharing a card hold its cores together: each bound alone,
        print(f"{said} cores: {cpus}, fast cores first (copies sharing the card hold {node.gpu_cores} cores together, "
              f"more than its {node.fast_cores} fast ones, so the binding cannot be strict)")  # the last would wait
        return ()
    if cpus <= node.fast_cores:
        print(f"{said} cores: {cpus} fast cores, bound to the GPU (D46)")
        return FAST_CORE_BINDING
    print(f"{said} cores: {cpus}; the GPU's {node.fast_cores} fast cores first, the rest may be slow (above "
          f"{node.fast_cores} the binding cannot be strict)")
    return ()


def fill_request(partition: str, site: site_config.Site, said: str = "[submit]") -> tuple[str, ...]:
    """The directive for a job in `cpu_fill` alone on a site with `fill_fast_cores`: the fill resource, which slurm binds
    to the full node's fast cores (a soft binding: free fast cores first, slow ones when not, no waiting). None for any
    other job, and none for one also offered the part-time machines: they do not carry the resource (gres.conf(5): a
    resource with device files needs them on every node that has it), and asking would close them to the job."""
    if not site.fill_fast_cores or gpu_jobs.Partition.CPU_FILL not in partition.split(","):
        return ()
    if partition != gpu_jobs.Partition.CPU_FILL:
        print(f"{said} cores: no fast-core request, as the part-time machines are offered too and do not carry it")
        return ()
    print(f"{said} cores: fast cores first while free (a fill job; a GPU job that needs them requeues it)")
    return (f"--gres={site_config.FILL_GRES_REQUEST}",)


def cores_from_history(arguments: argparse.Namespace, named: str | None, hand_set: bool,
                       site: site_config.Site, shards: int = 0) -> dict[str, object] | None:
    """D35: the cores a CPU-only job given `--name` would ask for from its own completed runs (`gpu_jobs.measured_cores`
    of `project:class:name`): the highest average in use times `CORES_MARGIN`, rounded up, from 1 to the cores the job
    may have. Prints the line; under `enforce` a job without `--cpus` asks for them; a `--cpus` more than
    `CORES_OVER_ASK` times them warns. A whole-card GPU job is included when the GPU node has `fast_cpus` (D46: its
    cores are then fast whatever their number); a shard job never is (its cores are its shards). Returns what is kept
    in the job's record (for comparing proposals with use before `enforce`), None when nothing was proposed (`off`, a
    GPU job elsewhere, no `--name`, no completed run)."""
    mode = site.cpus_from_history
    node = site_config.gpu_node(site)
    gpu_sized = bool(arguments.gpus) and node is not None and bool(node.fast_cpus) and not shards
    if mode is site_config.Policy.OFF or (arguments.gpus and not gpu_sized) or named is None:
        return None
    measured = (gpu_jobs.measured_run_cores(named) if gpu_sized
                else gpu_jobs.measured_cores(f"{arguments.project}:{arguments.job_class}:{named}"))
    if measured is None:
        return None
    average, runs = measured
    if gpu_sized:
        cap = node.cpus
    else:
        cap = site.service.cores if arguments.service else site.cpu_job_cap or max((n.cpus for n in site.nodes), default=None)
    proposal = max(1, math.ceil(average * CORES_MARGIN))
    proposal = min(proposal, cap) if cap else proposal
    asking = arguments.cpus
    applied = mode is site_config.Policy.ENFORCE and not hand_set
    if applied:
        arguments.cpus = proposal
    said = f"[submit] cores: measured {average:.1f} avg over {runs} completed runs; "
    print(said + (f"asking {proposal} (was {asking})" if applied else
                  f"would ask {proposal} (asking {asking} now{', set by --cpus' if hand_set else ''})"))
    if hand_set and asking > CORES_OVER_ASK * proposal:
        warn(f"--cpus {asking} is more than {CORES_OVER_ASK:g} times the {proposal} cores {named!r} would ask for from its "
             f"last {runs} completed runs ({average:.1f} in use on average at most); the idle cores are held from other jobs")
    return {"mode": str(mode), "average": round(average, 2), "runs": runs, "proposal": proposal, "asked": arguments.cpus}


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--project", required=True)
    p.add_argument("--what", required=True, help="one line: what the job is")
    p.add_argument("--class", dest="job_class", required=True, choices=[c.value for c in gpu_jobs.JobClass])
    p.add_argument("--mem", default=None,
                   help="e.g. 24G; default auto: the highest peak of the 3 newest clean runs of --name plus 10%%, "
                        "else the whole box (GPU)")
    gpu = p.add_mutually_exclusive_group()
    gpu.add_argument("--gpu", action="store_true", help="one GPU (same as --gpus 1)")
    gpu.add_argument("--gpus", type=int, default=None, metavar="N", help="N GPUs, N >= 1")
    p.add_argument("--entry", default=None, help="the Python entry script, relative to --repo (runs the gate)")
    p.add_argument("--repo", type=Path, default=None)
    p.add_argument("--search", action="append", default=[], metavar="DIR",
                   help="an import root the gate's code-parity leg also walks, relative to --repo (repeatable)")
    p.add_argument("--also", action="append", default=[], metavar="PATH",
                   help="a file inside --repo that is no Python (settings), or a folder of such files, sent with the code (repeatable); for a job that may run on several "
                        "machines, a tracked file the command names goes by itself")
    p.add_argument("--after", action="append", default=[], metavar="JOBID")
    p.add_argument("--cpus", type=int, default=None,
                   help=f"default: a GPU job gets the cores the site holds per GPU (cores_per_gpu), else its GPUs' share "
                        f"of the GPU node's cores; other jobs {DEFAULT_CPUS}")
    p.add_argument("--name", default=None)
    p.add_argument("--log", type=Path, default=None)
    p.add_argument("--workdir", type=Path, default=Path.cwd())
    p.add_argument("--wait-limit", default="1h", help="how long the job waits in-job for the card")
    p.add_argument("--resume-ok", action="store_true", help="running the command again resumes it")
    p.add_argument("--level", choices=[level.value for level in gpu_jobs.Level], default=gpu_jobs.Level.NORMAL.value,
                   help="where it waits among the others (default normal); where the site pauses lower levels (pause_lower_levels), "
                        "a waiting CPU-only job also pauses running CPU-only jobs of a lower level, and a running GPU job of level low and class "
                        "resume goes back in the line for a waiting GPU job of a higher level")
    p.add_argument(
        "--max-jobs",
        type=int,
        default=None,
        help="GPU jobs allowed on the card, this one included: the level to share it at; 1 is the whole card, for a job that "
             "times itself. Default: the level `sharing.py measure` recorded for --name, else, where the site has "
             "sharing_from_history, the share its program kept busy in earlier runs, else 1",
    )
    p.add_argument("--service", action="store_true",
                   help="a background service's CPU stand-in: starts at once by suspending CPU-only jobs (D20)")
    consent = p.add_mutually_exclusive_group()
    consent.add_argument("--suspend", default=None, metavar="J[,J]",
                         help="with --service: the only jobs it may suspend (their owner's consent, D9)")
    consent.add_argument("--no-suspend", action="store_true", help="with --service: suspend nothing; wait instead")
    anywhere = p.add_mutually_exclusive_group()
    anywhere.add_argument("--anywhere", action="store_true",
                          help="vouch that this CPU-only resume job may run on a part-time machine: skips the path checks")
    anywhere.add_argument("--no-anywhere", action="store_true",
                          help="keep this job off the part-time machines, which a portable CPU-only resume job otherwise uses")
    p.add_argument("--node", default=None, metavar="NAME", help="run on this machine of this slurm only (`scontrol show nodes` names them)")
    p.add_argument("--site", default=None, metavar="NAME",
                   help="send the job to another site's slurm ([remote.NAME] in the site file): syncs --entry's import "
                        "closure and --data by checksum, then submits there with that site's own submit.py. Or to an outside "
                        "machine ([outside.NAME]): a small job here drives it (--accel, --spend, --setup)")
    p.add_argument("--data", action="append", default=[], metavar="DIR",
                   help="with --site or --fetch-back: a folder the job reads, synced by checksum (repeatable). For a job that may run on several "
                        "machines it may lie outside --repo; the command's paths to it are changed for the machine it runs on")
    p.add_argument("--data-base", type=Path, default=None, metavar="DIR",
                   help="with --site: the folder an outside-the-repo --data path is taken relative to, so "
                        "DIR/gpe/x lands at data_root/gpe/x there (default: its own name)")
    p.add_argument("--data-env", default=None, metavar="NAME",
                   help="with --site: run the command with NAME set to the site's data_root (e.g. AUTOCAST_DATASETS)")
    p.add_argument("--fetch-back", action="append", default=[], metavar="PATH",
                   help="with --site: a folder inside --repo to bring home when the job ends (repeatable; D52). Without --site, for a "
                        "job with one GPU: it runs on the best machine that can take it, and this folder, which may then lie outside --repo, comes home while it runs")
    p.add_argument("--fetch-to", action="append", default=[], metavar="DIR",
                   help="with --fetch-back: where that folder lands here instead (absolute; one per --fetch-back, in order)")
    fetch_back.add_fetch_arguments(p)
    submission.add_arguments(p)
    hand_in.add_arguments(p)
    p.add_argument("--remote-python", action="append", default=[], metavar="PATH|NAME=PATH",
                   help="with --site: the Python the job runs there (relative to --workdir), used to check that its imports "
                        "load from the synced folder; default: the command's first word when it is a Python. For a job that may run on "
                        "several machines: NAME=PATH, the Python it runs with on that one (repeatable)")
    p.add_argument("--size", nargs=2, default=None, metavar=("COUNT", "UNIT"),
                   help="the job's size in a unit of the project's choosing (e.g. 30 detectors): memory is then sized from "
                        "earlier runs of this project that declared the same unit (D48, site field memory_from_size)")
    p.add_argument("--sent-here", action="store_true",
                   help="written by `--site` at another cluster, whose user has chosen this machine: nothing is asked about where it runs (older tools write --local-reason)")
    staying.add_arguments(p)
    checks.add_arguments(p)
    reading.add_arguments(p)
    short_jobs.add_arguments(p)
    p.add_argument("--dry-run", action="store_true", help="print the sbatch script and submit nothing")
    p.add_argument("command", nargs=argparse.REMAINDER)
    return p


def submit(argv: list[str]) -> str:
    arguments = parser().parse_args(argv)
    try:
        checks.refuse_nested()
    except checks.CheckRefused as refusal:
        raise Refused(str(refusal)) from None
    arguments.command = arguments.command[1:] if arguments.command[:1] == ["--"] else arguments.command
    if not arguments.command:
        msg = "no command after --"
        raise Refused(msg)
    try:
        checks.refuse_run_check_without_dry_run(arguments.run_check, arguments.dry_run)
    except checks.CheckRefused as refusal:
        raise Refused(str(refusal)) from None
    if ":" in arguments.project:
        # the job name is project:class:name, and tools read the class back from it (QueuedJob.job_class): a ':' here
        # could make a restart job read as one that resumes, and urgent.py would then requeue it and lose its run
        msg = f"--project {arguments.project!r}: no ':' in a project name"
        raise Refused(msg)
    if arguments.gpus is not None and arguments.gpus < 1:
        msg = f"--gpus {arguments.gpus}: ask for at least one GPU, or leave it out for a CPU job"
        raise Refused(msg)
    staying.settle_spelling(arguments)
    kept = staying.is_kept(arguments)
    arguments.no_anywhere = arguments.no_anywhere or arguments.same_as is not None or (kept and not arguments.anywhere)  # nor on a machine that is lent
    arguments.gpus = 1 if arguments.gpu else arguments.gpus or 0
    arguments.gpu = arguments.gpus > 0
    placing = bool(arguments.fetch_back) and not arguments.site
    if placing and arguments.repo is None:
        arguments.repo = hand_in.top_of(arguments.workdir)
        if arguments.repo is None:
            raise Refused(f"--workdir {arguments.workdir} is in no git checkout: name the project's folder with --repo")
    if arguments.also:
        if arguments.repo is None or not (arguments.site or placing):
            raise Refused("--also goes with --repo, and with --site or --fetch-back: it says what else is sent with the code")
        try:
            arguments.also = carried.also(arguments.repo.resolve(), arguments.also)
        except outside_provider.Refused as refusal:
            raise Refused(str(refusal)) from None
    arguments.site, _, arguments.onward = (arguments.site or "").partition("/")  # an account of the other site's, which that site's tools know
    arguments.site = arguments.site or None
    if arguments.site:
        arguments.remote_python = arguments.remote_python[-1] if arguments.remote_python else None
    if placing:
        try:
            hand_in.refuse(arguments)
        except outside_provider.Refused as refusal:
            raise Refused(str(refusal)) from None
    elif (only := hand_in.given_only_here(arguments)) and not (kept and list(only) == ["--only"] and not arguments.site):
        raise Refused(f"{', '.join(only)}: for a job that may run on several machines (--fetch-back, no --site)")
    if (arguments.data or arguments.data_base or arguments.data_env or arguments.remote_python) and not (arguments.site or placing):
        msg = "--data, --data-base, --data-env and --remote-python go with --site (they say what to sync to that site and how to check it)"
        raise Refused(msg)
    fetching = (arguments.fetch_to or arguments.fetch_filters or arguments.fetch_then or arguments.fetch_max_size
                or arguments.fetch_on or arguments.fetch_existing
                or arguments.fetch_keep_free is not None or arguments.fetch_wait is not None)
    if fetching and not arguments.fetch_back:
        msg = "the other --fetch-* options go with --fetch-back"
        raise Refused(msg)
    site = gpu_jobs.load_site()
    try:
        ruled = checks.refuse_by_site_rule(site.refuse_jobs, arguments.project, arguments.name, arguments.what)
    except checks.CheckRefused as refusal:
        raise Refused(str(refusal)) from None
    if ruled:
        print(gpu_jobs.printable(f"[submit] {ruled}"), file=sys.stderr)
    here = site
    if arguments.site:
        site = own_machine(site, arguments.site)
    closed = refuse_by_access(arguments, site)
    others = silent(arguments, here, arguments.gpus)
    unsaid = say_where(arguments, here, others) if others else ""
    if unsaid and here.say_where is site_config.SayWhere.ENFORCE:  # before its reader and its check, which take minutes
        raise Refused(unsaid)
    settle_reading(arguments, here)
    outside = drive_outside(arguments, site) if arguments.site in site.outside else None
    if arguments.onward and arguments.site not in site.remotes:
        raise Refused(f"--site {arguments.site}/{arguments.onward}: {arguments.site} is no other slurm ([remote.{arguments.site}])")
    if (arguments.accel or arguments.spend or arguments.setup) and not (placing or arguments.onward):
        msg = f"--accel, --spend and --setup go with --site and an outside machine (this site has: {', '.join(sorted(site.outside)) or 'none'})"
        raise Refused(msg)
    if arguments.site and arguments.run_check:  # an outside machine's job is checked here, like any local one
        msg = ("--run-check does not go with --site NAME of another slurm: that site runs the check after the sync, which a dry "
               "run does not do; run the dry run on that site's own submit.py, or leave --run-check out")
        raise Refused(msg)
    if arguments.site:
        print(turing_first.Decision(turing_first.Verdict.NOT_APPLICABLE, "--site given").line(arguments.site))
        arguments.name = arguments.name or Path(arguments.command[0]).name
        began = time.time()
        try:  # the check runs on that site, after the sync and before the job is queued there (D47)
            pairs = remote.fetch_pairs(arguments, remote.pick(site, arguments.site)) if arguments.fetch_back else []
            if arguments.onward and arguments.repo:  # the tools there build it on the last machine, from the files that go with the code
                arguments.also = list(dict.fromkeys([*arguments.also, *submission.uv_files("", arguments.repo.resolve())]))
            if built := submission.build_for(arguments, site):
                arguments.command, arguments.also = list(built.words.command), list(dict.fromkeys([*arguments.also, *built.files]))
                arguments.check = built.words.check or arguments.check
                print("\n".join(["[environment] built there from uv.lock before the job is queued", *(f"[environment] {line}" for line in built.lines)]))
            out = remote.submit(arguments, site, built and (built.line, built.program))
        except outside_provider.Refused as refusal:
            raise Refused(str(refusal)) from None
        except remote.RemoteRefused as error:
            if isinstance(error, remote.AnswerLost):
                note_sent(arguments, site, "", began)
            raise Refused(str(error)) from None
        if not arguments.dry_run:
            note_sent(arguments, site, out, began)
        if pairs and arguments.dry_run:
            print(f"[fetch] dry run: would bring home {', '.join(f'{there} -> {here}' for there, here in pairs)}")
        elif pairs:  # printed before the remote's output, whose last line stays the job id
            print(fetch_back.record_after_submit(arguments, site, out, pairs))
        return out
    named = arguments.name
    arguments.name = arguments.name or Path(arguments.command[0]).name
    refuse_no_resume(arguments)
    if arguments.entry and arguments.repo is None:
        msg = "--entry needs --repo (the project checkout)"
        raise Refused(msg)
    seconds(arguments.wait_limit)
    mem = resolve_mem(arguments.mem, named, arguments.gpu)
    warn_memory(arguments.mem, named, arguments.gpu)
    size = parse_size(arguments.size)
    sized = None
    if size is not None:
        mem, sized = memory_from_size(arguments.project, size, arguments.mem, mem, arguments.gpu, site, named)
    named_cpus = arguments.cpus
    alone, shares_by_hand = arguments.max_jobs is not None, (arguments.max_jobs or 1) > 1
    packing = resolve_packing(arguments, named, site, mem)
    arguments.max_jobs = arguments.max_jobs or 1  # from here on: the level asked for, 1 when none
    arguments.cpus = resolve_cpus(arguments.cpus, arguments.gpus, site, packing.cores, cores.CoreSpeeds.read())
    if arguments.anywhere:
        if not gpu_jobs.part_time_eligible(gpu_jobs.JobClass(arguments.job_class), arguments.gpus, service=arguments.service):
            msg = ("--anywhere needs --class resume with no GPUs and no --service: the owner of a part-time machine "
                   "can take it back at any moment, which requeues the job, and only a job that continues from its "
                   "checkpoint loses nothing")
            raise Refused(msg)
        if not site.part_time_nodes:
            msg = "--anywhere: this site has no part-time node (part_time = true on a node in the site file)"
            raise Refused(msg)
    if arguments.service:
        if arguments.gpus:
            msg = "--service runs a CPU stand-in: no --gpu or --gpus"
            raise Refused(msg)
        if site.service is None:
            msg = "--service: this site has no service partition (no [service] table in the site file)"
            raise Refused(msg)
        if arguments.mem in (None, "auto"):
            msg = "--service needs --mem: whether it fits beside what runs is judged by it (suspending frees no memory)"
            raise Refused(msg)
        if not site_config.may_submit_service(site, pwd.getpwuid(os.getuid()).pw_name):
            msg = (f"--service: only members of {site.service.group} may use it (slurm would hold the job forever); "
                   "an admin adds you with: sudo slurm/install/install.py service add USER")
            raise Refused(msg)
        if named_cpus is None:  # the default fits under the cap, as a CPU-only job's does
            arguments.cpus = min(DEFAULT_CPUS, site.service.cores)
        if arguments.cpus > site.service.cores:
            msg = f"--cpus {arguments.cpus}: a service job may use at most {site.service.cores} cores here"
            raise Refused(msg)
    elif arguments.suspend is not None or arguments.no_suspend:
        msg = "--suspend and --no-suspend go with --service only"
        raise Refused(msg)
    elif not arguments.gpus and site.cpu_job_cap and arguments.cpus > site.cpu_job_cap:
        msg = (f"--cpus {arguments.cpus}: a job without GPUs may use at most {site.cpu_job_cap} cores here; the rest "
               "are held for GPU jobs (cores_per_gpu in the site file)")
        raise Refused(msg)
    history_cores = cores_from_history(arguments, named, named_cpus is not None, site, packing.shards)
    bound = binding(arguments.cpus, arguments.gpus, packing.shards, site, strict=packing.bound)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    log = arguments.log or gpu_jobs.STATE_DIR / "logs" / f"{arguments.name}-{stamp}.log"
    gated = bool(arguments.entry) and site.dgx_gate
    manifest = gpu_jobs.STATE_DIR / "manifests" / f"{arguments.name}-{stamp}.json" if gated else None
    consent = may_suspend(arguments) if arguments.service else None
    placed = None if outside else place_on_part_time(arguments, site, mem, closed)
    included = bool(placed and placed.included)
    # of the machines the job's partitions reach, the ones it must not start on: one kept for `--anywhere` jobs is among them
    excluded = {*placed.excluded, *(n.name for n in site.part_time_nodes if n.name not in placed.included)} if included else set()
    if closed:
        if not included:
            refuse_without_node(site, closed)
        excluded |= closed & {node.name for node in site.full_nodes}
    if arguments.node:
        excluded |= others_than(arguments.node, site)
        if arguments.node in excluded or (not included and arguments.node in {n.name for n in site.part_time_nodes}):
            raise Refused(f"--node {arguments.node} does not take this job: see the lines above"
                          + ("" if included else "; a machine that is lent takes only --class resume jobs without a GPU"))
    partition = gpu_jobs.partition_for(
        gpu_jobs.JobClass(arguments.job_class), arguments.gpus, service=arguments.service, part_time=included
    )
    queue = gpu_jobs.read_queue()  # once: the places, room, device and chain lines all describe the same moment
    fill = () if outside else fill_request(partition, site)
    # a shape names a figure for memory: where the job names none, the one slurm would give it
    handed = place(arguments, site, placement_record.Shape(partition, arguments.cpus, gpu_jobs.mem_mb(mem or WHOLE_BOX) if mem or arguments.gpus else site.default_mem_mb, arguments.gpus, packing.shards, bool(fill)), named=named,
                   bound=bool(bound), excluded=excluded, log=log, mem=mem, named_cpus=named_cpus, queue=queue) if placing else None
    if outside:  # never requeued to make room: the machine there goes on meanwhile
        partition = gpu_jobs.Partition.CPU
    told = None if arguments.service else priority_line(site, pwd.getpwuid(os.getuid()).pw_name, cpu_only=not arguments.gpus)
    if told:
        print(told)
    barred = (f"--exclude={','.join(sorted(excluded))}",) if excluded else ()
    barred += bound + (fill if handed is None or handed.shape.fills else ())
    if driven := outside.work.site if outside else handed.mark if handed else "":
        barred += (f"--extra={site_config.outside_mark(driven)}",)
    script = sbatch_script(
        arguments, mem=mem, log=log, manifest=manifest, node_python=site.node_python, partition=handed.shape.partition if handed else partition,
        extra=barred, requirements=placed.requirements if included else (), shards=handed.shape.shards if handed else packing.shards,
        placed=handed.folder if handed else None, asks=handed.shape if handed else None, part_time=included,
    )
    card_gpus = 0 if packing.shards else arguments.gpus  # a shard job holds shards of a card, no whole GPU
    need = jobs_view.Need(gpu_jobs.mem_mb_or_none(mem), arguments.cpus, card_gpus, packing.shards, bool(bound),
                          partition, frozenset(excluded))
    rooms = room_for(need, site, queue)
    print_room(need, rooms)
    if shares_by_hand and card_gpus:
        tell_unshared(named, rooms, queue)
    if handed:  # it goes to the idle one by itself
        first = turing_first.Decision(turing_first.Verdict.NOT_APPLICABLE, "it may run on any machine")
    else:
        first = settle_turing_first(argv, arguments, site, rooms, unsaid if site.say_where is site_config.SayWhere.WAITING and not shares_by_hand else "")
        if unsaid:
            warn(unsaid)
        # one that asks for a machine or a share of the card by name has chosen
        chosen = outside or arguments.node or shares_by_hand or kept or arguments.after
        if arguments.gpus == 1 and not chosen and turing_first.local_verdict(rooms) is turing_first.Local.WAITS:
            total_gb = need.mem_mb * gpu_jobs.SLURM_MB / gpu_jobs.GB if need.mem_mb else None  # None or 0: the whole machine
            for line in hand_in.another_gpu(machines.mine(site), arguments.project, _place(arguments), total_gb, queue, time.time(), more=", with --fetch-back RESULTS"):
                print(gpu_jobs.printable(f"[submit] {line}"))
    warn_device(arguments, queue)
    warn_chain(arguments, card_gpus, packing.shards, queue)
    settle_short(arguments, site, named=named, mem=mem, need=need, rooms=rooms, queue=queue, elsewhere=runs_elsewhere(arguments, site, outside, handed))
    stayed, asked_back = ({}, "") if site.say_where is site_config.SayWhere.OFF else staying.settle(
        arguments, site, rooms=rooms, expected_s=lambda: reading.expected_s(arguments, named, seconds),
        free=lambda: staying.free_elsewhere(machines.mine(site), arguments, placement_record.Shape(
            partition, arguments.cpus, gpu_jobs.mem_mb_or_none(mem) or site.default_mem_mb, arguments.gpus), _place(arguments), queue or [], time.time(), named=named))
    if asked_back:
        raise Refused(asked_back)
    if arguments.dry_run:
        settle_check(arguments, site, dry_run=not arguments.run_check)  # --run-check: the check runs, its pass is kept
        if gated and arguments.run_check:  # all that a real submission tries before it queues
            run_gate(arguments.repo.resolve(), arguments.entry, arguments.command, None, arguments.search)
        if arguments.service:
            print(f"[submit] service room: {json.dumps(service_room(site, arguments.cpus, gpu_jobs.mem_mb(mem), consent))}")
        return script
    require_keeper(site)
    for job_id in arguments.after:
        if not known_to_slurm(job_id):
            msg = f"--after {job_id}: slurm no longer knows that job (finished over a day ago, or never existed)"
            raise Refused(msg)
    checked = settle_check(arguments, site, dry_run=False)  # after the cheap refusals, before the gate and the queue
    if gated:
        run_gate(arguments.repo.resolve(), arguments.entry, arguments.command, manifest, arguments.search)
    print("\n".join(audit.report(audit.unregistered())))
    path = gpu_jobs.STATE_DIR / "scripts" / f"{arguments.name}-{stamp}.sbatch"
    log.parent.mkdir(parents=True, exist_ok=True)
    try:
        path = gpu_jobs.write_new(path, script)
    except FileExistsError as error:
        raise Refused(f"the batch script {error.strerror}") from None
    if handed:
        handed.freeze()  # before the job is queued: it may start at once
        for timer in (guard.TIMER, PLACE_TIMER):
            if why := guard.switch_on(timer=timer):
                warn(f"{timer} did not start ({why}): the job stays where it is until it does. Start it with `systemctl --user enable --now {timer}`")
    done = subprocess.run(["sbatch", "--parsable", str(path)], capture_output=True, text=True, check=False)
    if done.returncode != 0:
        msg = f"sbatch refused: {done.stderr.strip()}"
        raise Refused(msg)
    job_id = done.stdout.strip().split(";")[0]
    gpu_jobs.record_queued_job(
        job_id,
        "submit",
        project=arguments.project,
        what=arguments.what,
        job_class=arguments.job_class,
        name=arguments.name,
        gpu=arguments.gpu,
        gpus=arguments.gpus,
        mem=mem,
        command=arguments.command,
        log=str(log),
        script=str(path),
        entry=arguments.entry,
        manifest=str(manifest) if manifest else None,
        after=arguments.after,
        max_jobs=arguments.max_jobs,
        **({busy.OPEN: named_cpus} if not (alone or outside or (named and gpu_jobs.measured_sharing(named))) and arguments.gpus == 1 and mem not in (None, WHOLE_BOX) else {}),
        **({"shards": packing.shards} if packing.shards else {}),  # a chain's later step reads its shape (D48)
        submitted_at=int(time.time()),
        **({"may_suspend": None if consent is None else sorted(consent)} if arguments.service else {}),
        **({"part_time": {v.node: v.reason or "included" for v in placed.verdicts}} if placed else {}),
        **({"cores_from_history": history_cores} if history_cores else {}),
        check=checked.record,
        **({gpu_jobs.OUTSIDE: {"site": outside.work.site, "folder": str(outside.folder), "work": outside.work.id,
                        "accelerators": outside.work.accelerators, "spend": outside.work.spend}} if outside else {}),
        **(handed.fields() if handed else {}),
        **({"turing_first": {"verdict": str(first.verdict), "alternative": site.idle_alternative}}
           if first.verdict is not turing_first.Verdict.NOT_APPLICABLE else {}),
        **({"only_here": True} if kept else {}),
        **stayed,
        **({"asked_node": arguments.node} if arguments.node else {}),
        **({"anywhere": True} if arguments.anywhere else {}),
        **({"can_wait": arguments.can_wait} if arguments.can_wait else {}),
        **({"size": {"count": size[0], "unit": size[1]}, "size_memory": sized} if size else {}),
    )
    pauses = {
        gpu_jobs.ANYWHERE_PARTITIONS: "requeued for urgent work or when a part-time machine's owner needs it back; "
                                      "resumed from its checkpoint",
        gpu_jobs.Partition.NORMAL: "pre-empted and resumed from its checkpoint",
        gpu_jobs.Partition.STEADY: "never pre-empted",
        gpu_jobs.Partition.CPU_FILL: "fills idle cores; requeued for GPU or urgent work and resumed from its checkpoint",
        gpu_jobs.Partition.SERVICE: "the agent suspends CPU-only jobs it may to make room; requeued for urgent work",
    }.get(partition) or (
        "requeued for urgent work and resumed from its checkpoint" if arguments.job_class == gpu_jobs.JobClass.RESUME
        else "never pre-empted"
    )
    if handed:
        print(f"[submit] job {job_id} starts at {handed.choice.to.place.title if handed.choice.to else 'no machine yet'}; log {log}")
    else:
        print(f"[submit] job {job_id} ({partition}: {pauses}); log {log}")
    return job_id


def place(arguments: argparse.Namespace, site: site_config.Site, here: placement_record.Shape, *, queue: list[gpu_jobs.QueuedJob] | None, named: str | None,
          **more: object) -> hand_in.Handed:
    """Judge every machine for a job that may run on several, and print the table."""
    if not site.places_jobs:
        raise Refused("--fetch-back without --site: this install, made without admin rights, has nothing that moves a job between machines. "
                      "Name the machine with --site, or leave --fetch-back out to run here")
    refuse_no_resume(arguments)
    try:
        handed = hand_in.prepare(arguments, machines.mine(site), here, name=named, queue=queue, now=time.time(), seconds=seconds, **more)
    except outside_provider.Refused as refusal:
        raise Refused(str(refusal)) from None
    for line in handed.lines:
        print(gpu_jobs.printable(f"[submit] place: {line}"))
    return handed


def note_sent(arguments: argparse.Namespace, site: site_config.Site, output: str, began: float) -> None:
    """Keep what was sent to another slurm, for our view of it (`sites_view.py`). The number is the last line that site's
    `submit.py` printed; without one the next reading looks for the job by its name and time. The job is queued either way."""
    number = output.strip().splitlines()[-1].strip() if output.strip() else ""
    told = bool(gpu_jobs.JOB_ID.fullmatch(number))
    entry = sites_view.Sent(number if told else "", remote.pick(site, arguments.site).host, f"{arguments.project}:{arguments.job_class}:{arguments.name}",
                            arguments.what, arguments.gpus, began, 0.0 if told else time.time())
    try:
        sites_view.note(arguments.site, entry)
    except OSError as error:
        warn(f"this job will not show among ours at {arguments.site}: {error}")


def drive_outside(arguments: argparse.Namespace, site: site_config.Site) -> submission.Prepared:
    """Freeze the work for the outside machine and make `arguments` those of the local job that drives it."""
    if arguments.job_class == gpu_jobs.JobClass.RESUME and not arguments.resume_ok:
        msg = "a resume job needs --resume-ok: running its command again must continue from the results already brought home"
        raise Refused(msg)
    arguments.name = arguments.name or Path(arguments.command[0]).name
    try:
        prepared = submission.prepare(arguments, site, dry_run=arguments.dry_run)
    except outside_provider.Refused as error:
        raise Refused(str(error)) from None
    for line in prepared.lines:
        print(f"[submit] {arguments.site}: {line}")
    if not arguments.dry_run and (why := guard.switch_on()):
        warn(f"the leak guard's timer did not start ({why}): a machine whose job was killed would stay open until {arguments.site} "
             "ends it. Start it with `gpujobs-credit enable`, or run `gpujobs-credit guard` from cron every 5 minutes")
    if not arguments.dry_run and arguments.site in site.driven_briefly and (why := guard.switch_on(timer=PLACE_TIMER)):
        warn(f"{PLACE_TIMER} did not start ({why}): while every core here is taken, the job waits for one before its work is sent")
    # a name of its own: this small job's memory and cores must never size the user's local jobs of that name
    arguments.name = f"{arguments.name}@{arguments.site}"
    arguments.command, arguments.cpus, arguments.mem = prepared.command, submission.DRIVER_CPUS, submission.DRIVER_MEM
    arguments.site = arguments.entry = arguments.accel = arguments.data_base = arguments.data_env = None
    arguments.setup, arguments.data, arguments.fetch_back, arguments.fetch_to, arguments.spend = "", [], [], [], []
    return prepared


def may_suspend(arguments: argparse.Namespace) -> frozenset[str] | None:
    """The jobs a service job may suspend: `--suspend`'s, none for `--no-suspend`, any (None) without either."""
    if arguments.no_suspend:
        return frozenset()
    if arguments.suspend is None:
        return None
    ids = [j.strip() for j in arguments.suspend.split(",") if j.strip()]
    if not ids or not all(j.isdigit() for j in ids):
        msg = f"--suspend {arguments.suspend!r}: job ids, comma-separated"
        raise Refused(msg)
    return frozenset(ids)


#: The id `service_room` gives the job it is asked about: past any real one, so it is judged last among equals.
_ASKING = "999999999"


def service_room(site: site_config.Site, cpus: int, memory_mb: int, consent: frozenset[str] | None) -> dict[str, object]:
    """What a `--service` job submitted now would meet (D20; the agent decides with the same `gpu_jobs.plan_room`).
    The queue moves on: a submission made later may meet another, which `consent` bounds."""
    queue = gpu_jobs.read_queue()
    if queue is None:
        return {"starts": "waits", "suspends": [], "why": "slurm does not answer"}
    node, service = site.nodes[0], site.service
    asking = gpu_jobs.QueuedJob(_ASKING, gpu_jobs.Partition.SERVICE, gpu_jobs.State.PENDING, gpu_jobs.Reason.RESOURCES,
                                "asking", priority=2**32, cpus=cpus, mem_mb=memory_mb)
    room = gpu_jobs.plan_room([*queue, asking], set(), gpu_jobs.RoomRules(node, service.cores), {_ASKING: consent})
    by_id = {job.job_id: job for job in queue}
    if room.helping == _ASKING:
        return {"starts": "after_suspending", "why": "cores are short; these cpu jobs are suspended until it has gone",
                "suspends": [{"job": j, "user": by_id[j].user, "name": by_id[j].name,
                              "what": str((gpu_jobs.read_sidecar(j, by_id[j].user) or {}).get("what") or "")}
                             for j in room.suspend]}
    free_cores, free_mb = gpu_jobs.free_room(queue, node.cpus, node.jobs_mb)
    service_free = service.cores - sum(j.cpus for j in queue
                                       if j.partition == gpu_jobs.Partition.SERVICE and j.state in gpu_jobs.ON_CORES)
    if free_mb is None:
        why = "a job holds the whole machine's memory (or one of unknown size runs); suspending frees no memory"
    elif memory_mb > free_mb:
        rooms = jobs_view.rooms_now(by_id, site)  # D48: the shared per-node sentence, naming who holds the memory
        need = jobs_view.Need(memory_mb, cpus, partitions=gpu_jobs.Partition.SERVICE.value)
        held = (jobs_view.room_text(rooms(need), need, queued=False) if rooms
                else [f"it needs {memory_mb} MB and {free_mb} MB are free"])
        why = f"memory: {'; '.join(held)}; suspending frees no memory"
    elif cpus > service_free:
        why = f"other service jobs use {service.cores - service_free} of the service partition's {service.cores} cores"
    elif cpus > free_cores:
        why = f"cores: {free_cores} free, and the cpu jobs it may suspend cannot free the other {cpus - free_cores}"
    else:
        return {"starts": "now", "suspends": [], "why": "it fits beside what runs"}
    return {"starts": "waits", "suspends": [], "why": why}


def main() -> int:
    try:
        out = submit(sys.argv[1:])
    except Refused as refusal:
        print(f"[submit] REFUSED: {refusal}", file=sys.stderr)
        return 1
    print(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
