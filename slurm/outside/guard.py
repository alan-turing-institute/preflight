"""The leak guard: a machine whose job no longer looks after it is given back (`credit.py guard`, run by a user timer).

A job's driver gives its machine back itself. This is for the driver that could not: killed too soon, or a box that stayed
down. A machine is given back once its job has had no driver running for `grace_s`: long enough for a job to start again
after a reboot and take its machine up again. A job that is only paused counts as having no driver. When slurm does not
answer, nothing is given back. Machines opened elsewhere (a browser) are reported, never touched.

A run that goes on alone (`Provider.goes_on_alone`) has no driver most of the time, so it is looked at in every pass: its job is let go once it has
ended, and it is stopped once its job was cancelled or, where its results can come home then, paused by hand.

What is still on the machine comes home into the result folder while the job is in the queue, which then goes on from it, at once if it held itself. For
a job that is gone it is `<folder>.recovered-<job>` beside it: the work may have been sent again and be writing there.

It also deletes what old submissions left on this machine (`prune`), and `switch_on` starts its timer.
"""

from __future__ import annotations

import dataclasses
import json
import shutil
import subprocess
import time
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import fetch_record
import gpu_jobs
import machines
import pauses
from site_config import Outside

from outside import book, files, lent_runs
from outside.driver import (
    End,
    Spell,
    end_of,
    reading,
    rest_of_log,
    told_to_stop,
)
from outside.provider import (
    Machine,
    Phase,
    Provider,
    Refused,
    Unreachable,
    Unreadable,
    Work,
)
from outside.slurm_job import (
    end_pause,
    left_alone,
    let_next,
    submissions,
    was_cancelled,
)

SEEN, ELSEWHERE, LENT_SEEN = "guard.json", "elsewhere.json", "guard-lent.json"
#: A borrower's job ends by itself when it has used what it may; one that has not so long after is ended by the lender's guard.
LENT_LATE_S = 900
TIMER = "gpujobs-outside.timer"
DAY_S = 86400


def switch_on(run: Callable[..., subprocess.CompletedProcess] = subprocess.run, timer: str = TIMER) -> str:
    """Start this user's timer, now and at every start of the machine; why not, "" when it runs. Safe to repeat."""
    done = run(["systemctl", "--user", "enable", "--now", timer], capture_output=True, text=True, check=False)
    return (done.stderr.strip()[-300:] or f"systemctl ended with {done.returncode}") if done.returncode else ""


def recovered(work: Work, job: str) -> Work:
    return dataclasses.replace(work, fetch=tuple((inside, f"{here.rstrip('/')}.recovered-{job}") for inside, here in work.fetch))


def _save_last(machine: Machine, target: Work, spell: Spell, why: End, now: float, keep: Callable[[Spell], None], out: Callable[[str], None]) -> tuple[Spell, bool]:
    """Stop the command, for `why`, and bring home what it left. The machine's record, with the command's own code if it had ended, and
    whether the results came home."""
    try:
        spell = told_to_stop(machine, spell, why, now, keep)
        machine.fetch(target, ended=True)
        with (files.folder_of(target) / f"{spell.name}.log").open("wb") as log:
            log.writelines(rest_of_log(machine, spell.log_offset))
        out(f"[guard] {spell.name}: its last results are in {', '.join(here for _, here in target.fetch)}")
    except Exception as error:  # noqa: BLE001  whatever goes wrong here, this machine is still given back, and the ones after it looked at
        out(f"[guard] {spell.name}: its last results did not come home ({type(error).__name__}: {error})")
        return spell, False
    return spell, True


def accounts(sites: Mapping[str, Outside]) -> list[tuple[str, str]]:
    """What a pass has to look at: each site whose account book shows that this user opened a machine there, and each submission's
    own, which may no longer be among `sites`; with the user's file it stands in ("": the site file)."""
    known = {(name, site.access.file) for name, site in sites.items() if book.path_of(name).exists()}
    known |= {(name, work.machine_file) for name in files.sites() for _, work in files.works(name)}
    named = {name for name, _ in known}
    return sorted(known | {(name, str(machines.path_of(name))) for name in files.sites() if name not in named and _may_be_lent_out(name)})


def _may_be_lent_out(name: str) -> bool:
    """Whether a machine may be open there for a borrower: also of an account whose settings are gone or have a mistake."""
    try:
        return bool(lent_runs.still_open(name))
    except lent_runs.DAMAGED:
        return True


def forget_lost(name: str, machine_file: str, queue: Sequence[gpu_jobs.QueuedJob] | None) -> None:
    """The owner of a lent account has said that it is lent to this user no more, which they say only once no machine of theirs is open there:
    their records say so too, but those of a job whose driver still runs."""
    if queue is None:
        return
    driven = {folder for job, folder in submissions(queue, name) if job.active}
    for folder, work in files.works(name):
        if folder in driven or work.machine_file != machine_file:
            continue
        job, spells = files.spells(folder)
        for spell in (spell for spell in spells if not spell.ended):
            files.save_spell(folder, job, dataclasses.replace(spell, ended=end_of(spell, End.LOST)))
            if entry := book.read(book.path_of(name)).get(spell.name):
                book.write(book.path_of(name), dataclasses.replace(entry, ended=str(End.LOST)))


def left_open(name: str, machine_file: str) -> list[str]:
    """The machines that may be open for submissions sent under that file."""
    return [spell.name for folder, work in files.works(name) if work.machine_file == machine_file for spell in files.spells(folder)[1] if not spell.ended]


def not_given(name: str, machine_file: str) -> list[str]:
    """Of `left_open`, those the service has not given yet: nothing was started there, or it waits in the service's own line."""
    return [spell.name for folder, work in files.works(name) if work.machine_file == machine_file for spell in files.spells(folder)[1] if not spell.ended and (spell.queued or not spell.begun)]


def step(name: str, site: Outside, provider: Provider, queue: Sequence[gpu_jobs.QueuedJob] | None, *, clock: Callable[[], float] = time.time,
         out: Callable[[str], None] = print, cancelled: Callable[[str], bool] = was_cancelled) -> int:
    """One pass over this user's submissions to the site called `name`; how many machines it gave back."""
    if queue is None:
        out(f"[guard] slurm does not answer: nothing is given back at {name}")
        return 0
    mine = list(submissions(queue, name))
    # by folder: a job that may run on several machines may be at work somewhere else by now, or here
    places, driven = {folder: job for job, folder in mine}, {folder for job, folder in mine if job.active}
    unknown, queued = {job.job_id: job.active for job, folder in mine if folder is None}, {job.job_id for job in queue}
    base, now, closed = files.site_dir(name), clock(), 0
    before = _seen(base)
    alone: dict[str, float] = {}

    def looked_after(folder: Path, work: Work, job: str, spell: Spell) -> bool:
        """One machine whose job has no driver; whether it was given back."""
        late = now - alone[spell.name] >= site.unwatched_s
        if not (late or provider.goes_on_alone):
            return False
        waiting, home, unsent = places.get(folder), True, False
        gone = provider.goes_on_alone and waiting is None and job not in queued and cancelled(job)
        by_hand = waiting is not None and provider.goes_on_alone and provider.results_while_running and waiting.held and pauses.by_hand(job, waiting.user)
        how = End.HELD if by_hand else End.GUARD
        machine = provider.attach(spell.name, spell.accelerator)
        if machine:
            phase = machine.poll().phase if provider.goes_on_alone else None
            at_work = phase in (Phase.QUEUED, Phase.RUNNING)
            if at_work and not (gone or by_hand):
                if late:
                    out(f"[guard] {spell.name}: its run ends by itself, and then its results come")
                return False
            unsent = phase is Phase.UNSTARTED  # the way there was cut before the work was handed in: the job tries again
            if waiting and ((phase is Phase.ENDED and left_alone(job, folder)) or (late and (unsent or phase is Phase.ENDED))) and end_pause(job, folder):
                alone[spell.name] = now  # it has as long to start again as after a reboot, before its results are brought home without it
                out(f"[guard] {spell.name}: " + ("its work never got there, and its job is let go to send it" if unsent else "its run has ended, and its job is let go to bring the results home"))
                return False
            if not (late or gone or by_hand):
                return False
            spell, home = _save_last(machine, work if waiting or job in unknown else recovered(work, job), spell, how, now,
                                     lambda s: files.save_spell(folder, job, s), out)
            kept = provider.goes_on_alone and not home and (by_hand or not at_work)
            if kept and now - (spell.over or alone[spell.name]) < site.keep_work_days * DAY_S:
                return False  # the service keeps them, and an ended run there uses nothing: tried again next time
        elif not late:
            return False
        provider.close(spell.name, spell.accelerator)
        why = End.NOT_OPENED if not spell.until or unsent else how if machine else End.LOST  # without work there: no loss for the job
        # an ended command is only done with its results at home
        spell = dataclasses.replace(spell, ended=End.NOT_HOME if spell.exit is not None and not home else end_of(spell, why))
        files.save_spell(folder, job, spell)
        book.write(book.path_of(name), reading(work, job, spell, now if machine else alone[spell.name], site))
        if waiting:
            end_pause(job, folder)  # it held itself until the next look: there is nothing more to wait for
        alone.pop(spell.name)
        out(f"[guard] {spell.name} of job {job} ({work.project}) {'given back' if machine else 'is gone'}: {spell.ended}")
        return bool(machine)

    for folder, work in files.works(name):
        if folder in driven or unknown.get(files.spells(folder)[0]):
            continue
        with fetch_record.alone_in(folder, wait=False) as free:
            if not free:  # its driver has started since the queue was read
                continue
            job, spells = files.spells(folder)
            for spell in [spell for spell in spells if not spell.ended]:
                if work.machine_file != site.access.file:  # of another account that has, or had, the same name here: its own pass judges it
                    alone |= {spell.name: before[spell.name]} if spell.name in before else {}
                    continue
                alone[spell.name] = before.get(spell.name, now)
                try:
                    closed += looked_after(folder, work, job, spell)
                except (Unreachable, Unreadable, Refused) as error:
                    out(f"[guard] {spell.name} could not be looked after, tried again next time: {error}")
    if base.is_dir():
        gpu_jobs.write_json(base / SEEN, alone)
        with book.locked(book.path_of(name)):  # each time: also for a driver that ended too suddenly to say so
            let_next(name, site.max_open, queue)
    return closed


# -- machines opened for somebody the account is lent to ----------------------------------------------------------------


def give_back(name: str, site: Outside, provider: Provider, run: lent_runs.LentRun, how: End, now: float) -> None:
    """Close it, write its use down, and let the lender's own jobs that wait for a place know. Whoever calls has its `lent_runs.turn`."""
    provider.close(run.spell.name, run.spell.accelerator)
    with book.locked(book.path_of(name)):
        lent_runs.keep(name, lent_runs.ended(run, how, lent_runs.gone_at(name, site, run, now) if how is End.LOST else now), now)
        if (queue := gpu_jobs.read_queue()) is not None:
            let_next(name, site.max_open, queue)


def end_lent(name: str, site: Outside, provider: Provider, run: lent_runs.LentRun, how: End, clock: Callable[[], float] = time.time) -> None:
    """Give it back, after an opening of it that is under way."""
    with lent_runs.turn(name, run.spell.name):
        now = lent_runs.load(name, run.spell.name)
        if now and now.open:
            give_back(name, site, provider, now, how, clock())


def _with_job(run: lent_runs.LentRun, queue: Sequence[gpu_jobs.QueuedJob]) -> bool:
    return any(job.job_id == run.job and job.user == run.user and job.active for job in queue)


def lent(name: str, site: Outside, provider: Provider, queue: Sequence[gpu_jobs.QueuedJob] | None, *, clock: Callable[[], float] = time.time,
         out: Callable[[str], None] = print) -> int:
    """One pass over the machines open for borrowers: note what they use, and give back those that have used all they may, or that nobody looks
    after any more (while slurm is silent, none counts as that). The borrower's own guard comes first, at `unwatched_s`, and brings their results
    home. How many were given back."""
    now, closed = clock(), 0
    seen = files.site_dir(name) / LENT_SEEN
    before = _times(seen)
    alone = dict(before) if queue is None else {}
    for run in lent_runs.still_open(name):
        machine_name = run.spell.name
        try:
            if provider.attach(machine_name, run.spell.accelerator) is None:
                if run.opened or now - run.spell.opened_at > site.unwatched_s:
                    end_lent(name, site, provider, run, End.LOST, clock)
                continue
            with book.locked(book.path_of(name)):
                if (known := lent_runs.load(name, machine_name)) is None or not known.open:
                    continue
                run = lent_runs.keep(name, dataclasses.replace(known, opened=True), now)
            if run.over_by_s(now) > LENT_LATE_S:
                why = "it has used all it was lent for"
            elif queue is None or _with_job(run, queue):
                continue
            else:
                alone[machine_name] = before.get(machine_name, now)
                if now - alone[machine_name] < 2 * site.unwatched_s:
                    continue
                why = "no job of theirs looks after it"
            end_lent(name, site, provider, run, End.GUARD, clock)
        except (Unreachable, Unreadable, Refused) as error:
            out(f"[guard] {machine_name}, lent to {run.user}, could not be looked at, tried again next time: {error}")
            continue
        alone.pop(machine_name, None)
        closed += 1
        out(f"[guard] {machine_name}, lent to {run.user} for job {run.job}, given back: {why}")
    if before or alone:
        gpu_jobs.write_json(seen, alone)
    lent_runs.prune(name, site.keep_work_days, now)
    return closed


def prune(site: str, queue: Sequence[gpu_jobs.QueuedJob] | None, *, keep_days: float, now: float, out: Callable[[str], None] = print,
          kept: Collection[Path] = ()) -> int:
    """Delete the folders (frozen code, record) of submissions that ended over `keep_days` ago; how many. The account book
    keeps their use. Nothing goes while slurm is silent, a queued job's folder is unknown, or a machine may be open. `kept`: folders a
    job may still need that is somewhere else now."""
    if queue is None:
        return 0
    live = [folder for _, folder in submissions(queue, site)]
    if None in live:
        return 0
    gone = 0
    for folder, _ in files.works(site):
        machines = files.spells(folder)[1]
        newest = max(path.stat().st_mtime for path in (folder / "work.json", folder / "machines.json") if path.exists())
        if folder in live or folder in kept or any(not machine.ended for machine in machines) or now - newest < keep_days * DAY_S:
            continue
        shutil.rmtree(folder)
        gone += 1
    if gone:
        out(f"[guard] {site}: deleted what {gone} submission(s) that ended over {keep_days:g} days ago had left here")
    return gone


def _seen(base: Path) -> dict[str, float]:
    """Since when each machine has had no driver, as the last pass left it."""
    return _times(base / SEEN)


def _times(path: Path) -> dict[str, float]:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return {str(name): float(at) for name, at in raw.items()}
    except (OSError, ValueError, TypeError, AttributeError):
        return {}


@dataclass(frozen=True)
class Elsewhere:
    """Machines of the account that nobody here looks after, as the last pass saw them: they cost credit until closed there."""

    at: float
    since: dict[str, float]  # name ("" for one opened in a browser) -> when a pass first saw it


def sweep(site: str, beside: Collection[str], provider: Provider, now: float, out: Callable[[str], None] = print) -> None:
    """Close what is still open under a name whose record says it ended (an opening whose answer came too late, a closing the
    service forgot), and write down for the jobs page, which must not wait for the service, what nobody here looks after.
    `beside`: the other tables of the account (`lenders.beside`), whose runs the service lists too; a job sent to one after another may have the same
    name at each."""
    names = provider.names(_opened(site, *beside))
    mine = _opened(site, *beside)  # read again after the asking: a job may have opened one under that name meanwhile
    for name in {n for n in names if n in mine and mine[n].ended}:
        provider.close(name, mine[name].accelerator)
        out(f"[guard] {name} was still open at {site} although its job had given it up: closed")
    known = elsewhere(site)
    before = known.since if known else {}
    gpu_jobs.write_json(files.site_dir(site) / ELSEWHERE, {"at": now, "since": {name: before.get(name, now) for name in names if name not in mine}})


def elsewhere(site: str) -> Elsewhere | None:
    try:
        raw = json.loads((files.site_dir(site) / ELSEWHERE).read_text(encoding="utf-8"))
        return Elsewhere(float(raw["at"]), {str(name): float(at) for name, at in raw["since"].items()})
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return None


def _opened(*sites: str) -> dict[str, Spell]:
    """Every machine a submission still on this machine opened at these tables of one account, by name. The name holds a job's number, which slurm may give
    out again: then the one that is open counts."""
    spells = [spell for site in sites for folder, _ in files.works(site) for spell in files.spells(folder)[1]]
    spells += [run.spell for site in sites for run in lent_runs.every(site)]
    return {spell.name: spell for spell in sorted(spells, key=lambda spell: not spell.ended)}


def strangers(site: str, beside: Collection[str], provider: Provider) -> list[str]:
    """Open machines of the account that no submission here knows, by the name they have ("" for one opened elsewhere)."""
    mine = _opened(site, *beside)
    return [name for name in provider.names(mine) if name not in mine]
