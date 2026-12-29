#!/usr/bin/env python3
"""What a job sent to an outside machine runs here (`submit.py --site NAME`, `[outside.NAME]`): `outside_run.py WORK.json`.

`--without-core JOB` after it: outside slurm, for a job that slurm has no core for (`outside/without_core.py`)."""

from __future__ import annotations

import os
import signal
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import fetch_record
import gpu_jobs
import machines
from outside import book, borrowed, files, lenders, without_core
from outside.driver import PREFIX, Driver, Exit
from outside.provider import Refused, Work
from outside.slurm_job import SlurmJob
from site_config import Outside, SiteError


def wait_for_settings(job: SlurmJob, why: str) -> int:
    """The machine's settings were good when the job was sent and are not now (a typing mistake in the user's own file): the job
    waits for them, sooner when a machine may be open, before the leak guard would give that back."""
    pause = Outside.unwatched_s // 3 if any(not spell.ended for spell in job.spells()) else Outside.retry_no_machine_s
    print(f"{PREFIX} waiting: {why}; it tries again in {pause // 60} minutes", file=sys.stderr, flush=True)
    return 0 if job.park(time.time() + pause, why) else Exit.NOT_PARKED


def _terms(work: Work) -> Outside:
    return lenders.terms(machines.table_for(gpu_jobs.load_site(), machines.Machine, work.site, work.machine_file))


def refused(job: SlurmJob, work: Work, why: str) -> int:
    """The account is lent to this user no more, and its owner's side says so only once no machine of theirs is open there. A placed job runs
    elsewhere, unless its work would start from nothing."""
    print(f"{PREFIX} REFUSED: {why}", file=sys.stderr, flush=True)
    if not work.placed or not (work.resumes or not any(spell.worked for spell in job.spells())):
        return Exit.REFUSED
    job.leave(why)
    return 0 if job.park(time.time() + Outside.retry_no_machine_s, why) else Exit.NOT_PARKED


def main(argv: list[str]) -> int:
    work_file = Path(argv[1])
    work = files.load_work(work_file)
    if argv[2:3] == [without_core.WITHOUT_CORE]:
        return without_core.look_after(argv[3], work_file.parent, work, drive)
    job = SlurmJob(os.environ["SLURM_JOB_ID"], work_file.parent, work.site, work.placed)
    with fetch_record.alone_in(job.folder, wait=False) as free:
        if free:
            return drive(job, work)
    print(f"{PREFIX} the leak guard is bringing results of this job home: it goes on after that", flush=True)
    with fetch_record.alone_in(job.folder, wait=True):
        return drive(job, work)


def drive(job: SlurmJob, work: Work) -> int:
    """With the job's folder to itself: the leak guard touches no machine of a job whose driver has it."""
    job.begin()
    try:
        site = _terms(work)
        provider = lenders.lender(work.site, site, work)
    except machines.NotLent as error:
        return refused(job, work, str(error))
    except (SiteError, Refused) as error:
        return wait_for_settings(job, str(error))
    driver = Driver(work, site, provider, job, book.path_of(work.site), terms=(lambda: _terms(work)) if borrowed.owner_of(work.machine_file) else None)
    signal.signal(signal.SIGTERM, driver.on_signal)
    return driver.run()


if __name__ == "__main__":
    sys.exit(main(sys.argv))
