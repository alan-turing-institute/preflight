"""The leak guard: a machine whose job no longer looks after it is given back (`credit.py guard`, run by a user timer).

A job's driver gives its machine back itself. This is for the driver that could not: killed too soon, or a box that stayed
down. A machine is given back once its job has had no driver running for `grace_s`: long enough for a job to start again
after a reboot and take its machine up again. A job that is only paused counts as having no driver. When slurm does not
answer, nothing is given back. Machines opened elsewhere (a browser) are reported, never touched.

What is still on the machine comes home into `<folder>.recovered-<job>` beside the result folder, never into it: the work
may have been sent again under a new number and be writing there.

It also deletes what old submissions left on this machine (`prune`), and `switch_on` starts its timer.
"""

from __future__ import annotations

import dataclasses
import json
import shutil
import subprocess
import time
from collections.abc import Callable, Sequence
from pathlib import Path

import gpu_jobs

from outside import book, files
from outside.driver import STOP_GRACE_S, Spell
from outside.provider import Machine, Provider, Refused, Unreachable, Unreadable, Work
from outside.slurm_job import submissions

SEEN = "guard.json"
TIMER = "gpujobs-outside.timer"
DAY_S = 86400


def switch_on(run: Callable[..., subprocess.CompletedProcess] = subprocess.run) -> str:
    """Start this user's timer, now and at every start of the machine; why not, "" when it runs. Safe to repeat."""
    done = run(["systemctl", "--user", "enable", "--now", TIMER], capture_output=True, text=True, check=False)
    return (done.stderr.strip()[-300:] or f"systemctl ended with {done.returncode}") if done.returncode else ""


def recovered(work: Work, job: str) -> Work:
    return dataclasses.replace(work, fetch=tuple((inside, f"{here.rstrip('/')}.recovered-{job}") for inside, here in work.fetch))


def _save_last(machine: Machine, work: Work, job: str, spell: Spell, out: Callable[[str], None]) -> None:
    try:
        machine.stop(STOP_GRACE_S)
        machine.fetch(recovered(work, job), ended=True)
        folder = files.folder_of(work)
        (folder / f"{spell.name}.log").write_bytes(machine.log(spell.log_offset))
        out(f"[guard] {spell.name}: its last results are in {', '.join(here for _, here in recovered(work, job).fetch)}")
    except (Unreachable, Refused, OSError) as error:
        out(f"[guard] {spell.name}: its last results did not come home ({error})")


def step(site: str, provider: Provider, queue: Sequence[gpu_jobs.QueuedJob] | None, *, grace_s: float, clock: Callable[[], float] = time.time,
         out: Callable[[str], None] = print) -> int:
    """One pass over this user's submissions to `site`; how many machines it gave back."""
    if queue is None:
        out(f"[guard] slurm does not answer: nothing is given back at {site}")
        return 0
    driven = {job.job_id for job in queue if job.active}
    base, now, closed = files.site_dir(site), clock(), 0
    before = _seen(base)
    alone: dict[str, float] = {}
    for folder, work in files.works(site):
        job, spells = files.spells(folder)
        if not spells or spells[-1].ended or job in driven:
            continue
        spell = spells[-1]
        alone[spell.name] = before.get(spell.name, now)
        if now - alone[spell.name] < grace_s:
            continue
        try:
            machine = provider.attach(spell.name, spell.accelerator)
            if machine:
                if not provider.results_while_running and machine.poll().phase == "running":
                    out(f"[guard] {spell.name}: its run ends by itself and its results come only then")
                    continue
                _save_last(machine, work, job, spell, out)
            provider.close(spell.name, spell.accelerator)
        except (Unreachable, Unreadable, Refused) as error:
            out(f"[guard] {spell.name} could not be given back, tried again next time: {error}")
            continue
        how = "given back by the guard" if machine else "lost"
        files.save_spells(folder, job, [*spells[:-1], dataclasses.replace(spell, ended=how)])
        book.write(book.path_of(site), book.Entry(spell.name, work.id, job, work.project, spell.accelerator, spell.opened_at, now if machine else
                                                  alone[spell.name], spell.rate, spell.measured, how))
        alone.pop(spell.name)
        closed += bool(machine)
        out(f"[guard] {spell.name} of job {job} ({work.project}): {how}")
    if base.is_dir():
        gpu_jobs.write_json(base / SEEN, alone)
    return closed


def prune(site: str, queue: Sequence[gpu_jobs.QueuedJob] | None, *, keep_days: float, now: float, out: Callable[[str], None] = print) -> int:
    """Delete the folders (frozen code, record) of submissions that ended over `keep_days` ago; how many. The account book
    keeps their use. Nothing goes while slurm is silent, a queued job's folder is unknown, or a machine may be open."""
    if queue is None:
        return 0
    live = [folder for _, folder in submissions(queue, site)]
    if None in live:
        return 0
    gone = 0
    for folder, _ in files.works(site):
        machines = files.spells(folder)[1]
        newest = max(path.stat().st_mtime for path in (folder / "work.json", folder / "machines.json") if path.exists())
        if folder in live or (machines and not machines[-1].ended) or now - newest < keep_days * DAY_S:
            continue
        shutil.rmtree(folder)
        gone += 1
    if gone:
        out(f"[guard] {site}: deleted what {gone} submission(s) that ended over {keep_days:g} days ago had left here")
    return gone


def _seen(base: Path) -> dict[str, float]:
    """Since when each machine has had no driver, as the last pass left it."""
    try:
        raw = json.loads((base / SEEN).read_text(encoding="utf-8"))
        return {str(name): float(at) for name, at in raw.items()}
    except (OSError, ValueError, TypeError, AttributeError):
        return {}


def strangers(site: str, provider: Provider) -> list[str]:
    """Open machines of the account that no submission here knows, by the name they have ("" for one opened elsewhere)."""
    mine = {spell.name for folder, _ in files.works(site) for spell in files.spells(folder)[1]}
    return [name for name in provider.names() if name not in mine]
