#!/usr/bin/env python3
"""Pause a slurm job by hand, with what ends the pause: the job then starts again by itself (design 3.7, D62).

    slurm/pause.py JOBID --until-done WORK [--until-done WORK ...] [--until-time WHEN] [--settle 5m]
    slurm/pause.py JOBID --until-time WHEN
    slurm/pause.py JOBID --dry-run

Every pause says what ends it, and the agent releases the job then, with no session left to remember it:

- `--until-done WORK`: once that work is done. WORK is `PROJECT` or `PROJECT:NAME`, with `*` and `?` (quote it), as
  `status.py` shows a job's name without its class. A job number in the queue is read as its `PROJECT:NAME`, because a run
  that fails is sent again under a new number. Work is done once none of it has been in the queue for `--settle`
  (the site's `[tuning] pause_settle_s` unless given). A job of it that is itself held does not count.
- `--until-time WHEN`: at that time (`14:30`, `2026-12-21 09:00`, this machine's clock) or after `+90m`, `+2h`. With
  `--until-done` too, the first to come ends the pause.
- `--open-ended`, only for a wait on something no job and no clock can name, such as a decision: it needs `--reason`,
  which is recorded and shown beside the job until someone runs `slurm/resume.py JOBID`.

Pausing a paused job again changes its end. `slurm/resume.py JOBID` ends any pause at once.

`scontrol requeuehold` requeues and holds in one step (a separate requeue then hold could start the job again
in between). A `normal` job resumes from its last checkpoint when released; a
`steady` job cannot resume, so pausing one needs `--lose-progress`. A pending job (not running) loses nothing:
slurm refuses to requeue a pending job (`ESLURM_JOB_PENDING`), so it gets `scontrol uhold`, a hold its owner may
release even when an admin set it. Its dependents keep waiting. `--dry-run`
prints only what the pause would lose and acts on nothing. Who may pause is slurm's rule (owner or admin):
its refusal is printed as it is. A successful pause is recorded as a PAUSE event.
"""

from __future__ import annotations

import argparse
import sys
import time
from collections.abc import Sequence
from datetime import datetime, timedelta
from datetime import time as clock_time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import gpu_jobs  # noqa: E402 - path set just above
import jobs_view
import pauses
import site_config
import submit
from urgent import elapsed  # noqa: E402

#: The agent steps every 5 seconds: one not heard of for this long is not running (a fact of its loop, not tuning).
AGENT_SILENT_S = 60


def moment(text: str, now: datetime) -> int:
    """`--until-time` as epoch seconds: `+2h`, the next `14:30`, or a date and time, on this machine's clock."""
    if text.startswith("+"):
        return int(now.timestamp() + submit.seconds(text[1:]))
    try:
        hour = clock_time.fromisoformat(text)
    except ValueError:
        hour = None
    try:
        when = datetime.combine(now.date(), hour) if hour else datetime.fromisoformat(text)
    except ValueError:
        msg = f"not a time: {text!r} (use +90m, +2h, 14:30 or '2026-12-21 09:00')"
        raise submit.Refused(msg) from None
    if hour and when.timestamp() <= now.timestamp():
        when += timedelta(days=1)
    if when.timestamp() <= now.timestamp():
        msg = f"--until-time {text} has passed"
        raise submit.Refused(msg)
    return int(when.timestamp())


def work(text: str, job_id: str, queue: Sequence[gpu_jobs.QueuedJob]) -> str:
    """One `--until-done`: a job number becomes the work it runs, so that the same work sent again still counts."""
    if not gpu_jobs.JOB_ID.fullmatch(text):
        return text
    job = next((j for j in queue if j.job_id == text), None)
    if job is None:
        msg = f"job {text} is not in the queue: name its work instead, --until-done PROJECT:NAME"
        raise submit.Refused(msg)
    if job.job_id == job_id:
        msg = f"job {text} cannot wait for itself: name the work it makes way for"
        raise submit.Refused(msg)
    return pauses.work_of(job.name)


def end_of(arguments: argparse.Namespace, queue: Sequence[gpu_jobs.QueuedJob], now: datetime) -> pauses.PauseEnd:
    """The end the command line names; raises `submit.Refused`, naming what to add, when it names none."""
    until = [work(text, arguments.job_id, queue) for text in arguments.until_done if text.strip()]
    if arguments.open_ended:
        if until or arguments.until_time:
            raise submit.Refused("--open-ended means nothing ends the pause by itself: leave out --until-done and --until-time")
        if not arguments.reason.strip():
            raise submit.Refused("--open-ended needs --reason: what the job waits for, and who will resume it")
        return pauses.PauseEnd()
    if not until and not arguments.until_time:
        raise submit.Refused(
            "say what ends this pause, so that the job starts again by itself: --until-done PROJECT:NAME for the work it makes "
            "way for (a job number works too; a resubmission still counts), or --until-time +2h. If neither can say it, see --help"
        )
    settle = submit.seconds(arguments.settle) if arguments.settle else gpu_jobs.TUNING.pause_settle_s
    end = pauses.PauseEnd(tuple(until), moment(arguments.until_time, now) if arguments.until_time else None, settle)
    if pauses.PauseEnd.parse(end.saved()) is None:  # the agent would ignore it
        raise submit.Refused(f"at most {pauses.MAX_WORK} --until-done of {pauses.MAX_WORK_CHARS} characters, and a --settle of a year")
    return end


def agent_missing(now: float) -> str:
    """Why nothing would end the pause, "" when the agent runs and ends pauses (one from before D62 does not say it does)."""
    beat = gpu_jobs.read_json(gpu_jobs.STATE_DIR / "agent" / "agent.json") or {}
    updated = beat.get("updated")
    if not isinstance(updated, int) or now - updated > AGENT_SILENT_S:
        return "the agent, which would end it, is not running: sudo systemctl start gpujobs-agent"
    if "pauses" not in beat:
        return "the agent running here is too old to end it: install the new one (install.py apply --component agent)"
    return ""


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("job_id")
    parser.add_argument("--until-done", action="append", default=[], metavar="WORK",
                        help="start it again once this work is done: PROJECT, PROJECT:NAME (* and ? allowed) or a job number; repeat for more")
    parser.add_argument("--until-time", default="", metavar="WHEN", help="start it again then: +90m, +2h, 14:30 or a date and time")
    parser.add_argument("--settle", default="", metavar="TIME",
                        help="work is done once none of it was in the queue for this long (default: the site's pause_settle_s)")
    parser.add_argument("--open-ended", action="store_true", help="nothing ends it but resume.py; needs --reason, which is shown with the job")
    parser.add_argument("--lose-progress", action="store_true", help="allow pausing a job that cannot resume")
    parser.add_argument("--dry-run", action="store_true", help="print only what the pause would lose; do nothing")
    parser.add_argument("--reason", default="", help="why, recorded with the event")
    arguments = parser.parse_args()
    queue = gpu_jobs.read_queue()
    if queue is None:
        print("[pause] slurm does not answer (controller down); see slurm/status.py", file=sys.stderr)
        return 1
    job = next((j for j in queue if j.job_id == arguments.job_id), None)
    if job is None:
        print(f"[pause] job {arguments.job_id} is not in the queue", file=sys.stderr)
        return 1
    pending = job.state == gpu_jobs.State.PENDING
    run = jobs_view.run_there(job, gpu_jobs.events(job.job_id))  # it goes on elsewhere while the job here holds itself, and may have begun since the last look
    steady = job.restarts and (not run.stays if run else not pending)
    if run and run.stays:
        loss = "[pause] its run on the other machine goes on to its end, for stopping it would lose all it did; the job finds it when released (slurm/resume.py)"
    elif run and pending and not steady:
        within = site_config.guard_every_s(gpu_jobs.load_site().outside) // 60  # the leak guard stops a run that nobody watches
        loss = f"[pause] its run on the other machine is stopped within {within} minutes and its results come home; it resumes from them when released (slurm/resume.py)"
    elif pending and not steady:
        loss = "[pause] it is not running, so a pause loses nothing; it waits held until released (slurm/resume.py)"
    elif steady:
        loss = "[pause] a steady job cannot resume: a pause loses everything it has done so far"
    else:
        loss = "[pause] it resumes from its last checkpoint when released (slurm/resume.py)"
    if arguments.dry_run:
        print(loss)
        return 0
    try:
        end = end_of(arguments, queue, datetime.now())  # this machine's clock, as its user reads it
        if not end.open_ended and (why := agent_missing(time.time())):
            raise submit.Refused(why)
    except submit.Refused as error:
        print(gpu_jobs.printable(f"[pause] REFUSED, nothing paused: {error}"), file=sys.stderr)
        return 1
    record = gpu_jobs.read_sidecar(job.job_id, job.user) or {}
    print(gpu_jobs.printable(f"[pause] {job.job_id} {job.name} ({record.get('what', 'no sidecar')}), {job.state}, run {elapsed(job.job_id)}"))
    print(loss)
    if steady and not arguments.lose_progress:
        print("[pause] STOPPED: pass --lose-progress to pause it anyway", file=sys.stderr)
        return 1
    try:  # first: a job paused with no record of its end would stay paused
        armed = pauses.arm(job.job_id, end)
    except OSError as error:
        print(f"[pause] REFUSED, nothing paused: could not record what ends it ({error})", file=sys.stderr)
        return 1
    status = gpu_jobs.run_slurm(["scontrol", "uhold" if pending else "requeuehold", job.job_id])
    if status and end.open_ended:  # no end to lose, and a record left behind could hold the job for ever
        gpu_jobs.remove_quietly(armed)
        return status
    if status:  # a call that timed out may have worked: its end stays, and the agent drops it if the job was never paused
        print(f"[pause] slurm reported an error (above). If it paused the job all the same, the pause still ends as asked; "
              f"see slurm/status.py, and slurm/resume.py {job.job_id} ends it now", file=sys.stderr)
        return status
    gpu_jobs.write_event(job.job_id, gpu_jobs.EventAction.PAUSE, reason=arguments.reason, until=end.saved())
    print(gpu_jobs.printable(f"[pause] {told(end, job.job_id, queue)}"))
    return 0


def told(end: pauses.PauseEnd, job_id: str, queue: Sequence[gpu_jobs.QueuedJob]) -> str:
    """What happens next, with the jobs waited for: a mistyped name shows as none."""
    if end.open_ended:
        return f"paused until someone resumes it: slurm/resume.py {job_id}"
    line = f"paused; it starts again by itself {end.text()}"
    if not end.work:
        return line
    waits = [f"{j.job_id} {pauses.work_of(j.name)}" for j in end.unfinished(job_id, queue, pauses.own_ends(pauses.read(pauses.folder())))]
    if waits:
        return f"{line}; now waiting for {', '.join(waits)}"
    return f"{line}; NOTHING in the queue matches now, so it starts again in {end.settle_s:.0f} s unless some of it is queued by then"


if __name__ == "__main__":
    sys.exit(main())
