#!/usr/bin/env python3
"""What a job sent to an outside machine runs here (`submit.py --site NAME`, `[outside.NAME]`): `outside_run.py WORK.json`."""

from __future__ import annotations

import os
import signal
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import gpu_jobs
from outside import book, files, lenders
from outside.driver import PREFIX, Driver, Exit
from outside.provider import Refused
from outside.slurm_job import SlurmJob


def main(argv: list[str]) -> int:
    work_file = Path(argv[1])
    work = files.load_work(work_file)
    site = gpu_jobs.load_site().outside.get(work.site)
    if site is None:
        print(f"{PREFIX} REFUSED: the site file no longer has [outside.{work.site}]", file=sys.stderr, flush=True)
        return Exit.REFUSED
    try:
        provider = lenders.lender(work.site, site)
    except Refused as error:
        print(f"{PREFIX} REFUSED: {error}", file=sys.stderr, flush=True)
        return Exit.REFUSED
    job = SlurmJob(os.environ["SLURM_JOB_ID"], work_file.parent, work.site)
    job.begin()
    driver = Driver(work, site, provider, job, book.path_of(work.site))
    signal.signal(signal.SIGTERM, driver.on_signal)
    return driver.run()


if __name__ == "__main__":
    sys.exit(main(sys.argv))
