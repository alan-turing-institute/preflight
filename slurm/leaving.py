"""When a user's own machine may go: a file in `machines.py`'s folder that is marked `leaving` is deleted once nothing needs it.

What needs it is a job sent there that may not have ended, a machine a service has lent and that may be open, and results still
to be brought home. The leak guard's and the fetch-back's timers and every `gpujobs-pool` command look.
"""

from __future__ import annotations

import time
from collections.abc import Callable

import fetch_record
import gpu_jobs
import machines
import outside_door
import site_config
import sites_view
from outside import files, guard, lent_runs, slurm_job


def sent_and_open(site: site_config.Site, name: str) -> list[sites_view.Job]:
    """The jobs this user sent to that slurm that may not have ended, as far as the last reading knows; one sent since then may not.
    One that is no longer asked about (`sent_days`) has ended unless the queue still showed it."""
    there = site.remotes[name]
    seen = sites_view.saved(name, there.host).good
    known = {(job.job, job.name): job for job in seen.jobs} if seen else {}  # both: a number may be somebody else's by now
    noted = [e for e in sites_view.sent(name, there.host)
             if e.job and ((e.job, e.name) in known or e.at > time.time() - site.tuning.sent_days * sites_view.DAY_S)]
    jobs = [known.get((e.job, e.name)) or sites_view.Job(e.job, e.name, "UNKNOWN", what=e.what, submitted=e.at) for e in noted]
    return [job for job in jobs if not job.over]


def driving(name: str) -> list[str]:
    """This user's jobs here that drive, or wait for, a machine lent under the user's own file for `name`."""
    queue = gpu_jobs.read_queue()
    if queue is None:
        raise site_config.SiteError("slurm does not answer, so whether a job here needs the machine is not known")
    file = str(machines.path_of(name))
    return [job.job_id for job, folder in slurm_job.submissions(queue, name)
            if folder is None or files.load_work(folder / "work.json").machine_file == file]


def fetches(name: str) -> list[fetch_record.Record]:
    """The unfinished records of results to bring home from there."""
    file = str(machines.path_of(name))
    return [r for r in fetch_record.load_all(fetch_record.store_dir(name)) if r.machine_file == file and not fetch_record.is_final(r)]


def needed_by(site: site_config.Site, name: str) -> list[str]:
    """What still needs the user's own machine `name`, a line each; empty when its file may go."""
    if name in site.outside:
        lines = [f"job {job} here drives a machine there, or waits for one" for job in driving(name)]
        return lines + [f"machine {machine} may still be open" for machine in (
            *guard.left_open(name, str(machines.path_of(name))), *(f"{run.spell.name}, lent to {run.user}," for run in lent_runs.still_open(name)))]
    lines = [f"job {job.job} there ({job.name}) has not ended, as far as is known" for job in sent_and_open(site, name)]
    return lines + [f"the results of job {', '.join(r.jobs)} are still to be brought home ({', '.join(p.local for p in r.paths)})" for r in fetches(name)]


def gone(name: str) -> None:
    """Delete the user's file for the machine, and the entry of its worker's key, if it has one."""
    outside_door.let_in(name, "")
    machines.path_of(name).unlink(missing_ok=True)


def settle(mine: machines.Mine, out: Callable[[str], None] = print) -> None:
    """Delete the files of the machines that are leaving and that nothing needs any more."""
    leaving = [name for name in mine.leaving & mine.own if name in mine.site.outside or name in mine.site.remotes]
    if stale := [name for name in sites_view.due(mine.site, time.time()) if name in leaving]:
        sites_view.refresh(mine.site, stale)
    for name in leaving:
        try:
            if needed_by(mine.site, name):
                continue
        except (site_config.SiteError, OSError, ValueError, TypeError, KeyError) as error:
            out(f"[pool] {name} stays for now: {error}")
            continue
        gone(name)
        out(f"[pool] {name}: its last job there has ended, so it is gone from your machines")
