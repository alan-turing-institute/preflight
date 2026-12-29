#!/usr/bin/env python3
"""One pass over this user's placed jobs: which machine each one runs on (`rules.py` says why, `places.py` what is free).

A placed job is one slurm job for its whole life; where it runs is what it asks slurm for (`record.Shape`), which is changed only while it
waits. The placer never opens, closes or asks a machine: it writes down where a job is to go, changes what it asks for, and lets it
start; the job's own driver does the rest (`outside/driver.py`). A running job is asked to leave: elsewhere by a wish its driver reads,
here by the pause any job can have, under a record only these jobs carry.

Two things hold at every step, so that a pass may be cut anywhere: what a job asks for changes only when every machine it ever had has
ended with its results home, and after a change slurm's queue is read again, and what that shows is what counts.
"""

from __future__ import annotations

import contextlib
import dataclasses
import os
import sys
import time
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import busy
import gpu_jobs
import levels
import machines
import site_config
from busy import in_line
from outside import book, files, lenders, slurm_job, without_core
from outside.arrivals import Arrivals
from outside.driver import End, Spell
from outside.provider import Unreadable, Work
from outside.slurm_job import WISH, SlurmJob
from site_config import Outside

from placement import places, record, rules
from placement.places import Now, Option
from placement.record import DRIVER, Placed, State
from placement.rules import Paid, Stay

TIMER = "gpujobs-place.timer"
#: From a job that holds itself to its next start, beyond its own copy and set-up: measured 31 to 90 s on slurm 26.11.1 (24 December 2026).
REQUEUE_S = 60.0
#: A job that leaves this machine is let go by the next passes; should none come, by the agent after this long.
LEAVE_WITHIN_S = 600.0
#: A checkpoint is among the largest files of the results: at least this share of the largest.
LARGE = 0.5


@dataclass(frozen=True)
class There:
    """The job's work at one machine."""

    folder: Path
    work: Work
    spells: tuple[Spell, ...]

    @property
    def open(self) -> tuple[Spell, ...]:
        return tuple(spell for spell in self.spells if not spell.ended)


def works_of(one: Placed) -> dict[str, There]:
    """Raises OSError, ValueError, TypeError or KeyError when one cannot be read."""
    return {name: There(Path(folder), files.load_work(Path(folder) / "work.json"), tuple(files.spells(Path(folder))[1])) for name, folder in one.asked.works.items()}


def all_home(works: Mapping[str, There]) -> bool:
    """Whether every machine the job ever had has ended, with its results here."""
    return all(spell.ended and spell.ended is not End.NOT_HOME for there in works.values() for spell in there.spells)


def finished_at(works: Mapping[str, There]) -> str | None:
    """The machine where the job's command has ended by itself, None while there is work left. The guard may have brought its results home
    without the job, which then only has to end, with the command's own code: its driver does that."""
    newest = max(((spell.opened_at, name, spell) for name, there in works.items() for spell in there.spells if spell.ended is not End.NOT_OPENED),
                 key=lambda found: found[0], default=None)
    return newest[1] if newest and newest[2].ended is End.DONE else None


def checkpoint_age(results: Sequence[str], since: float, now: float, brought: Collection[Path] | None = None) -> float | None:
    """How old the newest large file of the results is; None when none was written since then: all the work would be done again.
    `brought`: only these files are the job's own (it runs elsewhere, and others may write into the same folder)."""
    sizes = []
    for folder in results:
        for here, _, names in os.walk(folder):
            for name in names:
                if brought is not None and Path(here, name) not in brought:
                    continue
                try:
                    seen = os.stat(Path(here, name))
                except OSError:
                    continue
                sizes.append((seen.st_size, seen.st_mtime))
    largest = max((size for size, _ in sizes), default=0)
    newest = max((at for size, at in sizes if size >= LARGE * largest and size), default=0.0)
    return now - newest if newest > since else None


def stays(one: Placed, works: Mapping[str, There], now: float) -> list[Stay]:
    """Where the job has run and when, its present run too."""
    found = [Stay(float(leg["started_at"]), float(leg["ended_at"]), "") for leg in gpu_jobs.legs_here(one.record)
             if isinstance(leg.get("started_at"), int) and isinstance(leg.get("ended_at"), int)]
    if one.job.active and one.is_here() and one.job.start:
        found.append(Stay(one.job.start, now, ""))
    for name, there in works.items():
        entries = book.read(book.path_of(name)) if there.spells else {}
        for spell in (spell for spell in there.spells if spell.begun and not spell.queued):
            last = entries.get(spell.name)
            found.append(Stay(spell.begun, now if not spell.ended else last.at if last else spell.begun, f"{name}@{spell.accelerator}"))
    return found


def move_cost(works: Mapping[str, There], tuning: site_config.Tuning) -> float:
    """What the job's own last copy and set-up took, else what the site says of one, and the way through the queue."""
    begun = [spell for there in works.values() for spell in there.spells if spell.begun > spell.opened_at]  # one that a service queued shows none
    last = max(begun, key=lambda spell: spell.begun, default=None)
    return (last.begun - last.opened_at if last else tuning.move_cost_s) + REQUEUE_S


@dataclass(frozen=True)
class Choice:
    """Where a waiting job goes now."""

    to: Option | None  # None: nowhere yet, and not into the line here either
    kinds: tuple[str, ...]  # what it may ask for there, the best first
    why: str


def settle(options: Sequence[Option], paid: Paid, waited_s: float, wait_first_s: float) -> Choice:
    """The best machine that can take the job now, or its place in the line here. `options`: the fastest first."""
    can = [option for option in options if not option.place.out]
    if waited_s < wait_first_s:
        can = can[:1]
    free = {option.place: option for option in can if not option.shut(paid, waited_s)}
    here = next((option for option in options if option.place.here), None)
    if (best := rules.choose(free)) is None:
        if here in can:
            return Choice(here, (), "it waits here: no other machine that it may use is free" if len(can) > 1 else "it waits here")
        why = f"it waits for {', '.join(option.place.title for option in can)}" if can else (
            "no machine can take it: " + "; ".join(f"{option.place.title}: {option.place.out}" for option in options))
        return Choice(None, (), why)
    if best.here:
        return Choice(here, (), "this machine has room")
    kinds = tuple(option.kind for option in free.values() if option.site == free[best].site)
    return Choice(free[best], kinds, f"the best that is free now ({here.place.title}: {here.place.out or here.busy or 'slower'})" if here else "the best that is free now")


class Pass:
    """`run`: how a slurm command is run; `read`: how the queue is."""

    def __init__(self, mine: machines.Mine, queue: list[gpu_jobs.QueuedJob], now: float, *, run: Callable[[list[str]], int] = gpu_jobs.run_slurm,
                 read: Callable[[], list[gpu_jobs.QueuedJob] | None] = gpu_jobs.read_queue, out: Callable[[str], None] = print) -> None:
        self.mine, self.queue, self.now, self.run, self.read, self.out = mine, queue, now, run, read, out
        self.projects = record.projects()
        self.placed = {one.job.job_id: one for one in record.queued(queue)}
        self.choices: dict[str, list[Option]] = {}

    def step(self) -> None:
        """Every job that wants a GPU, a higher level first, then those that run nowhere, then the lower number."""
        names = {name for one in self.placed.values() for name in one.asked.works}
        places.look(self.mine, names, self.now)
        self.free = Now(self.mine, self.queue, self.now, self.placed.values())
        self.left_alone = {number for number, one in self.placed.items() if self._works_alone(one)}
        self.to_come = sum(self.free.parts(job.gpus, job.shards) for job in self.queue if job.uses_card and (in_line(job) or job.keeps_turn))
        for job in sorted((job for job in self.queue if job.job_id in self.placed or (job.uses_card and (in_line(job) or job.keeps_turn))), key=self._order):
            if job.uses_card and (in_line(job) or job.keeps_turn):
                self.to_come -= self.free.parts(job.gpus, job.shards)
            one = self.placed.get(job.job_id)
            if one is None:
                self.free.before_here += self.free.parts(job.gpus, job.shards)
                continue
            try:
                self._place(one, works_of(one))
            except (OSError, ValueError, TypeError, KeyError, Unreadable) as error:  # one job's trouble is not the others'
                self.out(f"[place] job {job.job_id} stays as it is: {type(error).__name__}: {error}")
        self._keep_turns()

    def _order(self, job: gpu_jobs.QueuedJob) -> tuple[int, bool, int]:
        rank, number = self._place_in_line(job)
        return rank, job.active or job.job_id in self.left_alone, number

    def _place_in_line(self, job: gpu_jobs.QueuedJob) -> tuple[int, int]:
        return -levels.rank(levels.effective(job.level, job.user, self.mine.site.priority_users)), int(job.job_id)

    @staticmethod
    def _works_alone(one: Placed) -> bool:
        """Whether the job holds itself while its run works at another machine: it does not wait for one."""
        folder = files.of_job(one.record)
        if one.job.active or not one.job.outside or folder is None:
            return False
        with contextlib.suppress(OSError, ValueError, TypeError, KeyError):  # `_place` tells of a record that cannot be read
            return slurm_job.left_alone(one.job.job_id, folder) and any(spell.begun and not spell.queued and not spell.ended for spell in files.spells(folder)[1])
        return False

    # -- one job ----------------------------------------------------------------------------------------------------------

    def _place(self, one: Placed, works: Mapping[str, There]) -> None:
        one = self._note_hardware(one, works)
        if one.job.active:
            if one.is_here() or any(spell.begun and not spell.queued for there in works.values() for spell in there.open):
                self._settle(one, waiting_since=0.0)  # else its driver only asks for a machine: it still waits
            if one.asked.resumes and one.job.state == gpu_jobs.State.RUNNING:
                self._move(one, works)
            return
        if one.job.outside in works and ((works[one.job.outside].folder / slurm_job.ENDS).exists() or without_core.busy(works[one.job.outside].folder)):
            return  # it only has to end, or a driver outside slurm, or the leak guard, has it now
        held = self._own_pause(one, works)
        if at := finished_at(works):
            to = next((option for option in self._options(one, works) if option.site == at), None)
            if to:
                self._send(one, works, to, works[at].work.accelerators, "its run there has ended and its results are home, so it only has to end", held)
            return
        if held is None and not in_line(one.job, one.state.behind):
            self._settle(one, waiting_since=0.0)  # paused by hand, or it waits for another job
            if one.job.outside and all_home(works):  # its driver would open a machine there as soon as it starts, whatever holds by then
                self._send(one, works, None, (), "it gets a machine when it may start", None)
            return
        if not all_home(works):
            if held and one.job.outside in works and any(spell.queued for spell in works[one.job.outside].open):
                self._back_from_a_queue(one, works, held)
            elif held and one.job.job_id in self.left_alone:
                self._settle(one, waiting_since=0.0)
                if one.asked.resumes:
                    self._move(one, works, held)
            return  # its driver goes on with that machine when it starts again
        self._wait(one, works, held)

    def _note_hardware(self, one: Placed, works: Mapping[str, There]) -> Placed:
        """Keep the kind of hardware the job's run has begun on, here or elsewhere: it is where the job first ran. A job without a GPU has none."""
        if one.state.begun_on or one.asked.here.cpu_only:
            return one
        for stay in sorted(stays(one, works, self.now), key=lambda stay: stay.start):
            site, _, kind = stay.where.partition("@")
            if runs := self.free.runs_of(site, kind):
                return dataclasses.replace(one, state=self._settle(one, begun_on=str(runs)))
        return one

    @staticmethod
    def _own_pause(one: Placed, works: Mapping[str, There]) -> Path | None:
        """The folder that names the pause the job is in, when it, or an earlier pass, made it."""
        for folder in (one.folder, *(there.folder for there in works.values())):
            found = slurm_job.own_pause(one.job.job_id, folder)
            if found and found[1].get("placed") and one.job.state == gpu_jobs.State.PENDING and not in_line(one.job):
                return folder
        return None

    def _settle(self, one: Placed, **changed: object) -> State:
        state = dataclasses.replace(one.state, **changed)
        if state != one.state:
            record.save_state(one.folder, state)
        return state

    def _options(self, one: Placed, works: Mapping[str, There]) -> list[Option]:
        before = any(spell.begun and not spell.queued for there in works.values() for spell in there.spells)
        found = self.free.options(one.asked, {name: there.work for name, there in works.items()}, one.job.job_id, elsewhere_before=before,
                                  drives=one.job.active and not one.is_here(), begun_on=one.state.begun_on)
        self.choices[one.job.job_id] = found
        return found

    def _wait(self, one: Placed, works: Mapping[str, There], held: Path | None) -> None:
        """A job that runs nowhere gets the best machine that can take it now, or its place in the line here."""
        state = self._settle(one, waiting_since=one.state.waiting_since or self.now)
        paid, waited = record.paid_of(one.asked, state, self.projects), max(self.now - state.waiting_since, 0.0)
        chosen = settle(self._options(one, works), paid, waited, 0.0 if stays(one, works, self.now) else one.asked.wait_first_s)  # until it has run once
        if chosen.to:
            if held or not chosen.to.site or chosen.to.site != one.job.outside:  # else its place there is counted already
                self.free.take(chosen.to, one.asked.here)
        elif not one.job.outside and not one.is_here():  # it holds itself already
            self._settle(one, waiting_since=state.waiting_since, why=chosen.why)
            return
        self._send(one, works, chosen.to, chosen.kinds, chosen.why, held)

    def _move(self, one: Placed, works: Mapping[str, There], held: Path | None = None) -> None:
        """A job at work goes to a better machine that no waiting job can use, or home, when that pays. By the timing of GPUs: one that uses none
        stays, so its machines are not even judged. `held`: the pause of one that holds itself while its run works there."""
        site = one.job.outside
        if one.asked.here.cpu_only or (not site and not one.is_here()):
            return  # the second is about to hold itself
        at_work = works[site].open if site in works else ()
        if site and (len(at_work) != 1 or not at_work[0].begun or at_work[0].stopping or lenders.sends_whole(self._terms(site).kind)
                     or (works[site].folder / WISH).exists()):
            return  # not at work yet, or on its way already
        self.free.still_to_come = self.to_come
        options = self._options(one, works)
        self.free.still_to_come = 0
        kind = at_work[0].accelerator if site else ""
        now_at = next((option for option in options if (option.site, option.kind) == (site, kind)), None)
        if now_at is None:
            return
        paid = record.paid_of(one.asked, one.state, self.projects)
        if now_at.place.paid and paid is Paid.NO:
            self._leave(one, works, None, "it may use no credit any more", held)
            return
        ran, move = rules.ran_there(stays(one, works, self.now)), move_cost(works, self.mine.site.tuning)
        home = rules.home(option.place for option in options)
        for option in options:
            if option is now_at or not option.free:
                continue
            goes_home = now_at.place.paid and option.place == home and rules.goes_home(paid, ran, move)
            if option.place.paid and (not now_at.place.paid or option.left_s <= move or option.shut(paid, option.after_s, moving=True)):
                continue
            if not (goes_home or self._faster(one, works, option, now_at, ran, move, held)):
                continue
            self.free.take(option, one.asked.here)
            self._leave(one, works, option, "home is free" if goes_home else "it is faster, and the move pays for itself", held)
            return

    def _faster(self, one: Placed, works: Mapping[str, There], there: Option, now_at: Option, ran: float, move: float, held: Path | None) -> bool:
        if not rules.pays_to_move(ran, now_at.place, there.place, move, 0.0):  # before the results are looked through
            return False
        brought = Arrivals.of(works[one.job.outside].work).brought() if one.job.outside else None
        seen = min((held / slurm_job.PARKED).stat().st_mtime, self.now) if held else self.now  # what was written there since the last look is not here yet
        lost = checkpoint_age(one.asked.results, self.now - ran, seen, brought)
        return lost is not None and rules.pays_to_move(ran, now_at.place, there.place, move, lost)

    def _terms(self, site: str) -> Outside:
        return lenders.terms({**self.mine.site.remotes, **self.mine.site.outside}[site])

    # -- what is done -----------------------------------------------------------------------------------------------------

    def _leave(self, one: Placed, works: Mapping[str, There], to: Option | None, why: str, held: Path | None) -> None:
        """`to` None: back to the line."""
        site = one.job.outside
        self._say(one, f"leaves for {to.place.title if to else 'the line'}: {why}")
        if site:
            gpu_jobs.write_json(works[site].folder / WISH, {"to": to.kind if to and to.site == site else ""})
            if held:  # its driver has to run to read that
                slurm_job.end_pause(one.job.job_id, held)
        elif to:
            SlurmJob(one.job.job_id, one.folder, "", placed=True).park(self.now + LEAVE_WITHIN_S, f"it goes to {to.place.title}")

    def _back_from_a_queue(self, one: Placed, works: Mapping[str, There], held: Path) -> None:
        """A run that waits in a service's own queue comes back when home is free: nothing of it is lost."""
        there = works[one.job.outside]
        if (there.folder / WISH).exists():
            return  # told already, and it could not: its driver tries again at its own time
        options = self._options(one, works)
        home = next((option for option in options if option.place.here), None)
        if home and home.free:
            self.free.take(home, one.asked.here)
            self._say(one, "comes back from the queue there: this machine has room")
            gpu_jobs.write_json(there.folder / WISH, {"to": ""})
            slurm_job.end_pause(one.job.job_id, held)

    def _send(self, one: Placed, works: Mapping[str, There], to: Option | None, kinds: tuple[str, ...], why: str, held: Path | None) -> None:
        """Give a waiting job what it is to ask for and let it start. `to` None: it holds itself until a machine is found."""
        site, job = to.site if to else "", one.job
        waits = held is not None or in_line(job, one.state.behind)
        here = to is not None and not site
        if job.outside == site and one.is_here() == here and (here or job.partition == DRIVER.partition):
            if site and files.of_job(one.record) != works[site].folder:  # a pass or a submission that was cut
                self._point(one, works[site])
            if site and (held or kinds != works[site].work.accelerators):
                self._ready(one, works[site], kinds)
        else:
            if site:
                self._ready(one, works[site], kinds)
                self._point(one, works[site])
            elif not here:
                self._point(one, None)
            free_of_others = ["Dependency="] if not here and one.state.behind in job.depends_on else []  # `_keep_turns` made it wait for a turn here
            self.run(["scontrol", "update", f"JobId={job.job_id}", *(one.asked.here if here else DRIVER).words(site if to else site_config.NOWHERE), *free_of_others])
            shown = next((j for j in self.read() or [] if j.job_id == job.job_id), None)
            if shown is None:
                self.out(f"[place] job {job.job_id}: slurm does not show it now; the next pass looks again")
                return
            if shown.uses_card and shown.partition == DRIVER.partition and not shown.active:  # a slurm that keeps the GPU: never leave a mix
                self.run(["scontrol", "update", f"JobId={job.job_id}", *one.asked.here.words()])
                self._point(one, None)
                self.out(f"[place] job {job.job_id} stays here: slurm did not take its GPU request away")
                return
            if (shown.outside, one.is_here(shown)) != (site, here):  # it has started, or slurm refused
                self._point(one, works.get(shown.outside))
                self.out(f"[place] job {job.job_id} stays as it was: slurm did not change it")
                return
            if here:
                self._point(one, None)
            self._settle(one, waiting_since=(one.state.waiting_since or self.now) if waits else 0.0, why=why, behind=one.state.behind if here else "")
            self._say(one, f"goes to {to.place.title}: {why}" if to else why)
        if held and to:
            slurm_job.end_pause(job.job_id, held)

    def _ready(self, one: Placed, there: There, kinds: tuple[str, ...]) -> None:
        """What the driver is to do there: which kinds it may ask for, and whether the account's last place is for it."""
        (there.folder / WISH).unlink(missing_ok=True)
        files.save_work(ready(there.work, kinds, self.choices[one.job.job_id], record.paid_of(one.asked, one.state, self.projects)))

    @staticmethod
    def _point(one: Placed, there: There | None) -> None:
        """The job's own record names the work it drives, or none."""
        gpu_jobs.update_sidecar(one.job.job_id, **{gpu_jobs.OUTSIDE: points_at(there.folder, there.work) if there else None})

    def _say(self, one: Placed, what: str) -> None:
        line = f"[place] {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(self.now))} job {one.job.job_id} {what}"
        self.out(line)
        try:
            with Path(one.asked.log).open("a", encoding="utf-8") as log:
                log.write(line + "\n")
        except OSError as error:
            self.out(f"[place] its log could not be written: {error}")

    # -- a job with only one machine --------------------------------------------------------------------------------------

    def _keep_turns(self) -> None:
        """While the first job in line for this machine can run nowhere else and does not fit yet, no placed job behind it may start here."""
        queue = self.read()
        if queue is None:
            return
        line = sorted((job for job in queue if job.uses_card and in_line(job, self._behind(job))), key=self._order)
        first = line[0] if line else None
        if first and (first.reason != gpu_jobs.Reason.RESOURCES or any(option.site and not option.place.out for option in self.choices.get(first.job_id, ()))):
            first = None
        node = site_config.gpu_node(self.mine.site)
        beside = busy.behind(queue, node, self._place_in_line, {job.job_id: self._behind(job) for job in line}) if self.mine.site.sharing and node else None
        for job in line:
            one = self.placed.get(job.job_id)
            if one is None:
                continue
            wanted = first.job_id if first and job is not first and (beside is None or job.job_id in beside) else ""
            if job.depends_on == ((wanted,) if wanted else ()):
                saved = wanted
            else:  # what slurm shows decides: a change that was cut or refused is made again. One it waits for wrongly goes first
                saved = self._behind(job) if job.depends_on else wanted
            state = record.load_state(one.folder)
            if state.behind != saved:  # before the change: a job that waits for one this record does not name is left alone
                record.save_state(one.folder, dataclasses.replace(state, behind=saved))
            if job.depends_on:
                if job.depends_on != (wanted,):
                    self.run(["scontrol", "update", f"JobId={job.job_id}", "Dependency="])
            elif wanted and job.free_of_others:
                self.run(["scontrol", "update", f"JobId={job.job_id}", f"Dependency=after:{wanted}"])

    def _behind(self, job: gpu_jobs.QueuedJob) -> str:
        one = self.placed.get(job.job_id)
        return record.load_state(one.folder).behind if one else ""


def ready(work: Work, kinds: tuple[str, ...], options: Sequence[Option], paid: Paid) -> Work:
    """The work with what holds for it now: the kinds it may ask for, and whether it leaves the account's last place free."""
    costs = any(option.place.paid for option in options if option.site == work.site)
    return dataclasses.replace(work, accelerators=kinds, leaves_free=int(costs and rules.keeps_a_place_free(paid, moving=False)))


def points_at(folder: Path, work: Work) -> dict[str, object]:
    """The field of a job's record that names the work it drives (`files.of_job`)."""
    return {"site": work.site, "folder": str(folder), "work": work.id, "accelerators": work.accelerators, "spend": work.spend}


def main() -> int:
    with record.alone(wait=False) as free:
        if not free:
            return 0
        queue = gpu_jobs.read_queue()
        if queue is None:
            print("[place] slurm does not answer: every job stays as it is", file=sys.stderr)
            return 1
        found = Pass(machines.mine(gpu_jobs.load_site()), queue, time.time())
        if found.placed:
            found.step()
        if (now := gpu_jobs.read_queue()) is not None:
            without_core.start(found.mine.site, now)
    return 0


if __name__ == "__main__":
    sys.exit(main())
