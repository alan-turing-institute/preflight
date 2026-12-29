"""Begin, or look after, a job's work on another machine while slurm has no core here for the job that does it.

That work is copying and waiting, so it needs no core of slurm's count: where the run there then goes on alone (`Site.driven_briefly`), the
job's driver runs in a small service of its user instead, and the job stays held meanwhile, as it does between two looks. Only the end is
left to slurm: a job has to run to end with its command's code, which takes seconds.

`start` is called at every pass of the placer; `look_after` is what the service runs (`outside_run.py`). Until the service has the job held,
nothing has changed, so a service that does not start costs nothing: the job waits for its core as before.
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import fetch_record
import gpu_jobs
import jobs_view
import levels
import pauses
import site_config
import sites_view

from outside import slurm_job
from outside.driver import Why
from outside.provider import Work
from outside.slurm_job import ENDS, PARKED, SlurmJob, own_pause, submissions
from outside.submission import DRIVER_MEM, RUNNER

UNIT = "gpujobs-drive-"
WITHOUT_CORE = "--without-core"
#: As long as slurm gives a stopped job here (KillWait), which `driver.STOP_COPY_UNTIL_S` counts on.
STOP_S = 120
#: It leaves the cores to slurm's jobs, and has the memory that slurm would have given it.
OPTIONS = ("--nice=10", "--property=CPUWeight=20", f"--property=MemoryMax={DRIVER_MEM}", "--property=KillMode=mixed", f"--property=TimeoutStopSec={STOP_S}")
SYSTEMCTL_S = 20


@dataclass(frozen=True)
class HeldJob(SlurmJob):
    """The job of a driver that runs outside slurm: it is held already, so nothing has to stop it."""

    def _shown(self) -> gpu_jobs.QueuedJob | None:
        return next((job for job in gpu_jobs.read_queue() or [] if job.job_id == self.id), None)

    def take(self) -> bool:
        """Hold the job, unless it has started or is no longer waiting for a core."""
        job = self._shown()
        if job is None or job.outside != self.site or not waits_for_core(job, self.folder):
            return False
        run = jobs_view.run_there(job, gpu_jobs.events(self.id))
        until = time.time() + site_config.Outside.retry_no_credit_s  # longer than any copy; should the service die, the placer or the leak guard ends it
        held = self.park(until, "no core is free here, so its work there is looked after without one", left=run)
        return held and (now := self._shown()) is not None and now.held and now.outside == self.site

    def park(self, until: float, why: str, *, places: int | None = None, left: gpu_jobs.RunThere | None = None) -> bool:
        if pauses.by_hand(self.id, gpu_jobs.current_user()):
            return True  # the leak guard sees to its run
        return super().park(until, why, places=places, left=left)

    def _hold(self) -> bool:
        queue = gpu_jobs.read_queue()
        job = next((job for job in queue or [] if job.job_id == self.id), None)
        if queue is not None and (job is None or not job.waiting):
            return True  # cancelled: the leak guard ends its run; held; or slurm has started it: then its own driver goes on once this one is done
        return gpu_jobs.run_slurm(["scontrol", "uhold", self.id]) == 0

    def begin(self) -> None:
        """Its pause stays: the job is in it while its driver works."""
        (self.folder / slurm_job.OVER).unlink(missing_ok=True)

    def why_stopped(self) -> Why:
        """Slurm tells this driver nothing: `start` stops the service of a job that was cancelled or paused by hand, else the machine goes down."""
        queue = gpu_jobs.read_queue()
        if queue is not None and all(job.job_id != self.id for job in queue):
            return Why.CANCELLED
        return Why.HELD if pauses.by_hand(self.id, gpu_jobs.current_user()) else Why.AGAIN


def waits_for_core(job: gpu_jobs.QueuedJob, folder: Path) -> bool:
    return (job.waiting and job.reason in {gpu_jobs.Reason.RESOURCES, gpu_jobs.Reason.PRIORITY} and job.partition == gpu_jobs.Partition.CPU
            and not job.uses_card and not (folder / ENDS).exists())


def look_after(job_id: str, folder: Path, work: Work, drive: Callable[[SlurmJob, Work], int]) -> int:
    """One start of the job's driver. Unless the job then holds itself for its run there, it is let go, and slurm ends it."""
    with fetch_record.alone_in(folder, wait=False) as free:
        job = HeldJob(job_id, folder, work.site, work.placed)
        if not free or not job.take():
            return 0
        mine = (gpu_jobs.read_json(folder / PARKED) or {}).get("pause")
        try:
            return drive(job, work)
        finally:
            found = own_pause(job_id, folder)
            if found and str(found[0]) == mine:
                gpu_jobs.write_json(folder / ENDS, {"at": time.time()})
                slurm_job.end_pause(job_id, folder)


def _systemctl(*words: str) -> str | None:
    """What the user's systemd answers; None when it does not."""
    try:
        done = subprocess.run(["systemctl", "--user", *words], capture_output=True, text=True, check=False, timeout=SYSTEMCTL_S)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return None if done.returncode else done.stdout


def _at_work() -> set[str] | None:
    """The jobs whose service runs; None when that is not known."""
    said = _systemctl("list-units", "--plain", "--no-legend", f"{UNIT}*")
    return None if said is None else {line.split()[0].removeprefix(UNIT).removesuffix(".service") for line in said.splitlines() if line.strip()}


def _stop(job_id: str) -> None:
    _systemctl("stop", "--no-block", f"{UNIT}{job_id}.service")


def busy(folder: Path) -> bool:
    """Whether some driver, or the leak guard, works on this job now."""
    with fetch_record.alone_in(folder, wait=False) as free:
        return not free


def start(site: site_config.Site, queue: Sequence[gpu_jobs.QueuedJob], *, at_work: Callable[[], set[str] | None] = _at_work,
          run: Callable[..., bool] = sites_view.start_apart, stop: Callable[[str], None] = _stop, out: Callable[[str], None] = print) -> None:
    """A service for each job of this user that waits for a core only to begin, or look after, its work elsewhere; the service of one that was
    cancelled or paused by hand is told to stop, as slurm would tell the job."""
    if (running := at_work()) is None:
        return
    user, there = gpu_jobs.current_user(), {job.job_id for job in queue}
    for job_id in running:
        if job_id not in there or pauses.by_hand(job_id, user):
            stop(job_id)
    waiting = [(job, name, folder) for name in site.driven_briefly for job, folder in submissions(queue, name)
               if folder is not None and waits_for_core(job, folder) and not busy(folder)]
    waiting.sort(key=lambda found: (-levels.rank(levels.effective(found[0].level, found[0].user, site.priority_users)), int(found[0].job_id)))
    for job, name, folder in waiting[:max(site.tuning.drivers_without_core - len(running), 0)]:
        log = (gpu_jobs.read_sidecar(job.job_id, job.user) or {}).get("log")
        options = [f"--unit={UNIT}{job.job_id}", *OPTIONS, *([f"--property=StandardOutput=append:{os.path.normpath(log)}"] if isinstance(log, str) and log else [])]
        if run([sys.executable, str(RUNNER), str(folder / "work.json"), WITHOUT_CORE, job.job_id], *options):
            out(f"[place] job {job.job_id}: no core is free here, so its work at {name} is looked after without one")
