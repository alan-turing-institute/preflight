"""The driver's own job, as slurm and this user's files know it (`driver.Job`)."""

from __future__ import annotations

import json
import subprocess
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

import gpu_jobs
import pauses
import site_config

from outside import files
from outside.driver import Rival, Spell, Why
from outside.provider import Unreadable

SHOW_TIMEOUT_S = 20


@dataclass(frozen=True)
class SlurmJob:
    id: str
    folder: Path  # `files.folder_of` its work
    site: str

    def spells(self) -> list[Spell]:
        return files.spells(self.folder)[1]

    def keep(self, spells: list[Spell]) -> None:
        files.save_spells(self.folder, self.id, spells)

    def rivals(self) -> list[Rival]:
        """This user's other jobs of the site: the credit is this user's, so another user's jobs draw on another's."""
        queue = gpu_jobs.read_queue()
        if queue is None:
            raise Unreadable("slurm does not answer, so what other jobs may still use is unknown")
        found = []
        for job, folder in submissions(queue, self.site):
            if job.job_id == self.id or folder is None:
                continue
            try:
                work = files.load_work(folder / "work.json")
                machines = files.spells(folder)[1]
            except (OSError, ValueError, TypeError, KeyError) as error:
                raise Unreadable(f"what job {job.job_id} may still use cannot be read ({error})") from None
            if work.spend is not None:
                found.append(Rival(work.id, int(job.job_id), work.spend, bool(machines) and not machines[-1].ended))
        return found

    def park(self, until: float, why: str) -> bool:
        """The record of the pause's end goes first (`pause.py`): a job held without one would stay held."""
        try:
            pauses.arm(self.id, pauses.PauseEnd(at=int(until) + 1))
        except OSError as error:
            print(f"[outside] could not record when to try again: {error}", flush=True)
            return False
        gpu_jobs.write_event(self.id, gpu_jobs.EventAction.PAUSE, reason=why, until=pauses.PauseEnd(at=int(until) + 1).saved())
        return gpu_jobs.run_slurm(["scontrol", "requeuehold", self.id]) == 0

    def why_stopped(self) -> Why:
        """Measured on slurm 23.11.4 inside a job that had just been told to stop: cancelled gives CANCELLED; a requeue gives
        PENDING; a requeue with a hold gives PENDING and `hold` true."""
        try:
            done = subprocess.run(["scontrol", "show", "job", self.id, "--json"], capture_output=True, text=True, check=False,
                                  timeout=SHOW_TIMEOUT_S)
            job = json.loads(done.stdout)["jobs"][0]
        except (OSError, subprocess.TimeoutExpired, ValueError, KeyError, IndexError):
            return Why.AGAIN
        return Why.CANCELLED if "CANCELLED" in (job.get("job_state") or []) else Why.HELD if job.get("hold") is True else Why.AGAIN


def submissions(queue: Iterable[gpu_jobs.QueuedJob], site: str) -> Iterator[tuple[gpu_jobs.QueuedJob, Path | None]]:
    """This user's unfinished jobs for the site, each with its folder (None when its record does not name one)."""
    me = gpu_jobs.current_user()
    for job in queue:
        if job.user == me and holds(job, site):
            yield job, files.of_job(gpu_jobs.read_sidecar(job.job_id, me))


def holds(job: gpu_jobs.QueuedJob, site: str) -> bool:
    """Whether the job asks for this site's licence (`name:count`, several split by commas)."""
    return site_config.licence(site) in {entry.partition(":")[0] for entry in job.licences.split(",")}
