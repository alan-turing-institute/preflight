"""The job that drives one piece of work on an outside machine, the same loop for every service.

It opens a machine, starts the work there, brings results and log lines home while it runs, and gives the machine back.
These rules hold it together:

- It never waits while it runs. No machine free, no place or no credit: the job requeues itself, held, with a time at which
  the agent releases it (`pauses.py`, D62), so it keeps no core meanwhile.
- A machine is written down before it is opened, and counts as lost only when the service says it is gone. One
  that merely does not answer goes on being asked, and no second one is opened beside it.
- An account has so many places (`max_open`), counted here under the lock of its book: a higher level first, then the lower
  number. A job without a place waits held like any other, and the job that ends lets the next one go.
- Where a service queues the work itself, that wait costs neither credit nor the work's own time. A run that waits there, or works and
  ends by itself (`Provider.goes_on_alone`), is not watched: the job holds itself and looks again now and then, also while the machine is
  away (asleep, off the network). The leak guard sees the end of the run, and ends it when the job is cancelled or paused by hand meanwhile.
- Told to stop, it asks slurm why. Cancelled or paused: stop the command, bring the results home, give the machine back.
  Anything else (a reboot, a requeue): bring the results home and leave the command running; the next start finds it. A
  service that gives results only at the end keeps a paused job's run as well: stopping it would lose all of it.
"""

from __future__ import annotations

import contextlib
import dataclasses
import math
import signal
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from enum import IntEnum, StrEnum
from pathlib import Path
from typing import Protocol

import gpu_jobs
from site_config import Outside, SiteError

from outside import book
from outside.provider import (
    Credit,
    Machine,
    NoMachine,
    NoPlace,
    NotCopied,
    Phase,
    Provider,
    Refused,
    Status,
    Unreachable,
    Unreadable,
    Unsettled,
    Work,
)

PREFIX = "[outside]"
#: Shares of the time slurm gives a stopped job (KillWait, 120 s here): the command's grace, and when copying must end so
#: that the machine is still given back in time.
STOP_GRACE_S, STOP_COPY_UNTIL_S = 30.0, 90.0
#: The command is stopped this long before the service would end the machine; and how long after that stop, or after the
#: spend is used, results may still come home before the machine is given back without them.
SESSION_MARGIN_S = 600.0
#: What `timeout --kill-after` ends with: the command stopped at SIGTERM, or needed SIGKILL (timeout(1)).
STOPPED_BY_TIME = frozenset({124, 137})
#: How often giving a machine back is tried, `poll_every_s` apart, before it is left to the leak guard.
CLOSE_TRIES = 3
#: The most pieces of the log (`Machine.log`) that come home when the command has ended.
LOG_PIECES = 16
#: How far a machine's measured rate may be from the listed one, as a share of it. The kinds differ by a factor of two and more.
RATE_NEAR = 0.25
#: Less than this left of --spend is nothing: a machine takes longer than that to set up.
SPEND_LEFT_LEAST = 0.01


class Exit(IntEnum):
    """The driver's own endings; any other code is the command's."""

    SPENT = 20  # the job used all it was allowed
    LOST = 21  # its machine vanished, and it may not or no longer open another
    REFUSED = 22  # the service or the machine cannot run it
    NOT_PARKED = 23  # it had to wait, and slurm refused to hold it
    IDLE = 25  # it left the accelerator unused, and was stopped for it
    NOT_HOME = 24  # the command ended, but its results could not be copied here


#: The endings that speak of the machine, not of the work: a job that may also run elsewhere goes back to the line with them, unless
#: its work would start from nothing after it had begun.
GOES_BACK = {Exit.SPENT: "it has used the credit it may use", Exit.LOST: "its machines there were lost", Exit.REFUSED: "it cannot run there",
             Exit.IDLE: "it left the accelerator there unused"}


class Why(StrEnum):
    """Why slurm stops a job."""

    CANCELLED = "cancelled"  # it does not come back
    HELD = "held"  # paused: it comes back when someone, or the agent, releases it
    AGAIN = "again"  # requeued, or the box goes down, or slurm does not say: it is started again by itself


class End(StrEnum):
    """How a machine of a job ended, as its record keeps it."""

    OPEN = ""  # it may still be open
    DONE = "done"  # the command ended by itself, with `Spell.exit`
    TIME_UP = "time up"  # the spend was used, or the service was about to end the machine
    IDLE = "left the accelerator unused"
    LOST = "lost"
    NOT_HOME = "results not home"
    NOT_OPENED = book.NOT_OPENED
    NOT_SENT = "work not sent"
    REFUSED = "refused"
    CANCELLED = "cancelled"
    HELD = "held"
    GUARD = "given back by the guard"
    MOVED = "left for another machine"


class Stopped(BaseException):
    """Slurm told the job to stop. Not an `Exception`: nothing between the signal and `Driver.run` may swallow it."""


@dataclass(frozen=True)
class Spell:
    """One machine of this job, as its record keeps it."""

    name: str
    accelerator: str
    opened_at: float
    rate: float = 0.0
    measured: bool = False
    log_offset: int = 0
    until: float = 0.0  # when the command is stopped there; 0 before it is started, or, for a run sent whole, before the service was seen to have it
    over: float = 0.0  # when it ended, as the service said; 0: not yet, or it does not say
    ended: End = End.OPEN
    exit: int | None = None  # the command's own code, once it ended by itself
    stopping: End = End.OPEN  # why the command was told to stop, written before it was: its code is then not the job's
    begun: float = 0.0  # when the command was started there: what came before, the copy and the set-up, is what a move costs
    queued: bool = False  # at the last look it still waited in the service's own queue
    worked: bool = False  # the command was seen at work there, or has ended: a job that cannot go on from a checkpoint would start from nothing


def reading(work: Work, job: str, spell: Spell, at: float, site: Outside) -> book.Entry:
    """The account book's line for a machine; never charged for longer than the service lends one, nor for the time after a run's end."""
    return book.Entry(machine=spell.name, work=work.id, job=job, project=work.project, accelerator=spell.accelerator, opened_at=spell.opened_at,
                      at=min(at, spell.over or at, spell.opened_at + site.session_max_h * book.HOUR_S), rate=spell.rate, measured=spell.measured,
                      ended=str(spell.ended))


def with_times(spell: Spell, status: Status, now: float) -> Spell:
    """The record with the times of the run itself: where a service starts it later than it was sent, all counts from that start."""
    began = now if status.phase is Phase.QUEUED else status.began
    # a run that began since the last look began before now, and what it uses counts from there
    if began is not None and (began > spell.opened_at or (spell.queued and status.phase is not Phase.QUEUED)):
        spell = dataclasses.replace(spell, opened_at=began, begun=max(spell.begun, began), until=spell.until and spell.until + began - spell.opened_at)
    worked = not (status.refused and status.unbegun) and (spell.worked or status.phase is Phase.RUNNING or (status.phase is Phase.ENDED and not status.refused))
    return dataclasses.replace(spell, over=status.over or spell.over, queued=status.phase is Phase.QUEUED, worked=worked)


def with_rate(spell: Spell, before: Credit, now: Credit, listed: float, say: Callable[[str], None]) -> Spell:
    """The record with the machine's real rate: what the account uses an hour now, less what it used before this machine. Not when that is far from
    the `listed` one while others were open: then one of them may have come or gone meanwhile, and the figure is of both."""
    if now.rate is None or before.rate is None or now.open_machines != before.open_machines + 1 or now.rate <= before.rate:
        return spell
    if before.open_machines and listed and abs(now.rate - before.rate - listed) > RATE_NEAR * listed:
        say(f"{spell.name} seems to cost {now.rate - before.rate:.2f} an hour, and {spell.accelerator} is listed at {listed:g}: counted at {spell.rate:g} until one "
            "is opened while no other machine is")
        return spell
    return dataclasses.replace(spell, rate=now.rate - before.rate, measured=True)


def with_end(spell: Spell, status: Status, now: float) -> Spell:
    """The record of a machine whose command has ended: with the command's own code, unless it was stopped."""
    if spell.stopping:
        return spell
    if status.refused or status.why or status.idle:
        return dataclasses.replace(spell, stopping=End.REFUSED if status.refused else End.LOST if status.why else End.IDLE)
    if status.time_up or (status.exit in STOPPED_BY_TIME and (spell.over or now) >= spell.until):
        return dataclasses.replace(spell, stopping=End.TIME_UP)
    return dataclasses.replace(spell, exit=1 if status.exit is None else status.exit)


def told_to_stop(machine: Machine, spell: Spell, why: End, now: float, keep: Callable[[Spell], object]) -> Spell:
    """Stop the command, unless it has ended. `keep` saves the reason first, so that whoever finds the machine later does
    not take the code of a stopped command for the job's own."""
    status = machine.poll()
    spell = with_times(spell, status, now)
    if status.phase is Phase.ENDED:
        spell = with_end(spell, status, now)
        keep(spell)
    elif status.phase is Phase.RUNNING:
        spell = dataclasses.replace(spell, stopping=why)
        keep(spell)
        machine.stop(STOP_GRACE_S)
    return spell


def rest_of_log(machine: Machine, offset: int, pieces: int = LOG_PIECES) -> Iterator[bytes]:
    """What the command printed from `offset` on, piece by piece, `pieces` of them at most."""
    for _ in range(pieces):
        if not (new := machine.log(offset)):
            return
        offset += len(new)
        yield new


def end_of(spell: Spell, why: End) -> End:
    """How a machine ended that goes for `why`: what its command came to counts first."""
    return End.DONE if spell.exit is not None else spell.stopping or why


@dataclass(frozen=True)
class Rival:
    """Another job's claim on the same account."""

    work: str
    job: int
    spend: float | None  # the most it may use; None: no cap
    has_machine: bool
    first: bool = False  # it has no machine, could open one now, and goes before this job (its level, then its number)


class Job(Protocol):
    """What the driver needs of slurm and of the job's own record; the tests stand in for it."""

    id: str

    def spells(self) -> list[Spell]: ...

    def next_number(self) -> int:
        """For the name of its next machine: above that of each it had, at any site, for two sites may be one account."""

    def keep(self, spells: list[Spell]) -> None:
        """Save the machines of this job; raises OSError when it cannot (then no machine is opened)."""

    def rivals(self) -> list[Rival]:
        """The other queued and running jobs of this site; raises Unreadable when slurm does not answer."""

    def park(self, until: float, why: str, *, places: int | None = None, left: gpu_jobs.RunThere | None = None) -> bool:
        """Requeue this job held until then, or, with `places`, until `let_next` picks it once fewer machines than that are open here, or, with
        `left`, until the leak guard sees that run end; False when slurm refuses."""

    def let_next(self, places: int) -> None:
        """Start the jobs that wait for a place, as many as there are places free, now that this job may have left one."""

    def leave(self, why: str) -> None:
        """Write down that this job never goes to this machine again: `placement` takes it back to the line."""

    def silent_since(self, now: float) -> float:
        """When the first look in vain was, now if this is that one."""

    def answered(self) -> None:
        """The service did answer: a silence is over."""

    def has_results(self) -> bool:
        """Whether any file of its present run has come home."""

    def wish(self) -> str | None:
        """Where the job is to go from here: a kind of machine of this service, "" for anywhere else, None when it stays."""

    def wish_tried(self) -> None:
        """Forget a wish for another kind here: it was tried."""

    def refusals(self) -> dict[str, float]:
        """When this service last had none free, by kind, for any job of this user."""

    def note_refusal(self, kind: str, at: float) -> None: ...

    def why_stopped(self) -> Why: ...


@dataclass
class Driver:
    work: Work
    site: Outside
    provider: Provider
    job: Job
    ledger: Path
    clock: Callable[[], float] = time.time
    sleep: Callable[[float], None] = time.sleep
    out: Callable[[str], None] = lambda line: print(line, flush=True)
    terms: Callable[[], Outside] | None = None  # of an account somebody lends: read again before each opening, for the time left of a loan shrinks
    _deferring: bool = field(default=False, init=False)
    _told: bool = field(default=False, init=False)
    _parked: bool = field(default=False, init=False)  # this job holds itself, or is about to
    _beside: int = field(default=0, init=False)  # machines open for other jobs here when this one asked for its own

    # -- signals ----------------------------------------------------------------------------------------------------

    def on_signal(self, *_: object) -> None:
        """SIGTERM: raise at once, or at the end of a step that must not be cut (an opening, a giving back)."""
        if self._told:
            return
        self._told = True
        if not self._deferring:
            raise Stopped

    @contextlib.contextmanager
    def _whole(self) -> Iterator[None]:
        self._deferring, told = True, self._told
        try:
            yield
        finally:
            self._deferring = False
        if self._told and not told:
            raise Stopped

    # -- the job's machines -------------------------------------------------------------------------------------------

    def _spell(self) -> Spell | None:
        """The machine this job may still have. Of two, the older: the newer is where it goes once that one has ended."""
        return next(iter(self._open_ones()), None)

    def _open_ones(self) -> list[Spell]:
        return [spell for spell in self.job.spells() if not spell.ended]

    def _update(self, spell: Spell) -> Spell:
        """Save the newest state of one machine, in the job's record and in the account book."""
        spells = self.job.spells()
        known = any(s.name == spell.name for s in spells)
        self.job.keep([spell if s.name == spell.name else s for s in spells] if known else [*spells, spell])
        book.write(self.ledger, reading(self.work, self.job.id, spell, self.clock(), self.site))
        return spell

    def _give_back(self, spell: Spell, how: End, *, tries: int = CLOSE_TRIES) -> bool:
        """One the service does not take back now stays open in the record: the leak guard gives it back, and the job ends
        with its own result all the same."""
        for left in reversed(range(tries)):
            try:
                with self._whole():
                    self.provider.close(spell.name, spell.accelerator)
                    self._update(dataclasses.replace(spell, ended=how))
            except (Unreadable, Refused) as error:
                self.out(f"{PREFIX} {spell.name} could not be given back: {error}" + ("" if left else "; left to the leak guard"))
                if left:
                    self.sleep(self.site.poll_every_s)
            else:
                used = book.used_by(book.read(self.ledger).values(), self.work.id)
                self.out(f"{PREFIX} {spell.name} given back ({how}); this job has used {used:.2f}" + (f" of {self.work.spend:g}" if self.work.spend else ""))
                return True
        return False

    # -- credit -------------------------------------------------------------------------------------------------------

    def _left_to_spend(self) -> float | None:
        if self.work.spend is None:
            return None
        return self.work.spend - book.used_by(book.read(self.ledger).values(), self.work.id)

    def _claimed(self, rivals: list[Rival]) -> float:
        """What must stay for others: all that jobs with a machine may still use, and jobs that wait with a lower number.
        Every waiting job reaches the same answer, so two never wait for each other."""
        ahead = {r.work: r.spend for r in rivals if r.spend is not None and (r.has_machine or r.job < int(self.job.id))}
        return book.promised(book.read(self.ledger).values(), ahead)

    def _no_place(self, rivals: list[Rival], *, mine: int = 0) -> str:
        """Why this job may not open a machine now because of the others, "" when it may. `mine`: machines it has already; then it moves, and
        may use the last place."""
        taken = [r.job for r in rivals if r.has_machine] + [r.job for r in rivals if r.first]
        if len(taken) + mine + (0 if mine or self.site.max_open == 1 else self.work.leaves_free) < self.site.max_open:
            return ""
        if len(taken) < self.site.max_open:
            return "the last place of the account is kept free"
        return f"{self.site.max_open} machine(s) may be open at once, and job(s) {', '.join(map(str, taken))} have them or go first"

    def _short_of_credit(self, credit: Credit, rivals: list[Rival]) -> str:
        """Why this job may not open a machine now, "" when it may."""
        mine = self._left_to_spend()
        if mine is None:
            if credit.left > 0 and self.site.spend_required and not (credit.free or math.isinf(credit.left) or self.site.use_up_until(self.clock())):
                return "it names no --spend, and the days in which the credit was to be used up are over"
            return "" if credit.left > 0 else f"no {credit.unit} left"
        free = credit.left - self._claimed(rivals)
        return "" if free >= mine else f"{free:.2f} {credit.unit} free of {credit.left:.2f}, and this job may use {mine:.2f}"

    def _short_of_spend(self, kind: str) -> str:
        """Why a machine of this kind beside the one at work is not worth its price, "" when it is: its copy and set-up would use all that is left."""
        left, at_work = self._left_to_spend(), self._spell()
        set_up_s = at_work.begun - at_work.opened_at if at_work and at_work.begun > at_work.opened_at else gpu_jobs.TUNING.move_cost_s
        needs = self._listed_rate(kind) * set_up_s / book.HOUR_S
        return "" if left is None or left >= needs else f"{max(left, 0):.2f} left of --spend, and the copy and set-up there take {needs:.2f}"

    # -- steps --------------------------------------------------------------------------------------------------------

    def _wait(self, seconds: float, why: str, until: float | None = None, *, places: int | None = None, left: gpu_jobs.RunThere | None = None) -> int:
        until = until if until is not None and until > self.clock() else self.clock() + seconds
        self.out(f"{PREFIX} " + (f"{why}: this job keeps no core here meanwhile, and looks again when the run ends, or " if left else
                                 f"waiting: {why}; it tries again {'when one of those here closes, or ' if places else ''}") + "at "
                 f"{time.strftime('%Y-%m-%d %H:%M %Z', time.localtime(until))}")
        self._parked = True  # holding the job makes slurm stop it, this very process included: that stop asks nothing of the machine
        with self._whole():
            held = self._parked = self.job.park(until, why, places=places, left=left)
        if held:
            return 0
        self.out(f"{PREFIX} slurm refused to hold the job" + ("" if left else ", so it ends here"))
        return Exit.NOT_PARKED

    def _open(self) -> tuple[Machine, Spell] | int:
        """A machine for this job, or the exit code when it has to wait or cannot go on."""
        if self.terms:
            with contextlib.suppress(SiteError):  # its owner's side judges the opening in any case
                self.site = self.terms()
        mine = self._left_to_spend()
        if mine is not None and mine <= 0:
            self.out(f"{PREFIX} this job has used the {self.work.spend:g} it was allowed (--spend)")
            return Exit.SPENT
        try:
            with book.locked(self.ledger):  # until this job has its claim or is parked, so `let_next` never comes in between
                rivals = self.job.rivals()
                self._beside = sum(r.has_machine for r in rivals)
                if full := self._no_place(rivals):
                    return self._wait(self.site.retry_no_machine_s, full, places=self.site.max_open)
                credit = self.provider.credit()
                if short := self._short_of_credit(credit, rivals):
                    return self._wait(self.site.retry_no_credit_s, f"too little credit: {short}", credit.refreshes_at)
                spell = self._update(self._new_spell())  # the claim, before the lock goes and before anything is opened
        except Unreadable as error:
            return self._wait(self.site.retry_no_machine_s, f"what is left or open there could not be read ({error})")
        refused, now = self.job.refusals(), self.clock()
        again = {kind: at + self.site.retry_no_machine_s for kind in self.work.accelerators if (at := refused.get(kind)) is not None and now < at + self.site.retry_no_machine_s}
        for accelerator in self.work.accelerators:
            if accelerator in again:
                self.out(f"{PREFIX} no {accelerator} was free a while ago: not asked for again before {time.strftime('%H:%M', time.localtime(again[accelerator]))}")
                continue
            spell = self._update(dataclasses.replace(spell, accelerator=accelerator, rate=self._listed_rate(accelerator), opened_at=self.clock()))
            try:
                with self._whole():
                    machine = self.provider.open(spell.name, accelerator)
            except NoMachine as error:
                self.out(f"{PREFIX} no {accelerator} free now: {error}")
                self.job.note_refusal(accelerator, self.clock())
                if self._closed(spell):  # else the next kind would be asked for beside one that may be open under this name
                    continue
                return self._wait(self.site.retry_no_machine_s, f"whether a {accelerator} was lent is not known")
            except NoPlace as error:
                self._drop(spell)
                if self.work.placed:  # else `placement` would send it here again at once
                    self.job.note_refusal(accelerator, self.clock())
                return self._wait(self.site.retry_no_machine_s, f"the account has no place for another machine ({error})", places=self._beside_ours)
            except Unreadable as error:
                self._drop(spell)
                return self._wait(self.site.retry_no_machine_s, f"{accelerator} could not be asked for ({error})")
            except Refused:
                self._drop(spell)
                raise
            self.out(f"{PREFIX} {spell.name} opened: {accelerator}")
            return machine, self._measure(spell, credit)
        self._update(dataclasses.replace(spell, ended=End.NOT_OPENED))
        return self._wait(self.site.retry_no_machine_s, f"none of {', '.join(self.work.accelerators)} is free",
                          min(again.values()) if len(again) == len(self.work.accelerators) else None)

    def _open_beside(self, kind: str) -> bool:
        """Open a faster machine of this service beside the one at work, and start nothing on it; whether there is one now."""
        self.job.wish_tried()
        listed = self.site.accelerator(kind)
        try:
            with book.locked(self.ledger):
                why = "not one of its kinds" if listed is None else self._no_place(self.job.rivals(), mine=1) or self._short_of_spend(kind)
                credit = self.provider.credit()
                if why := why or ("" if credit.left > 0 else f"no {credit.unit} left"):
                    self.out(f"{PREFIX} it stays: no {kind} beside this machine ({why})")
                    return False
                new = self._update(dataclasses.replace(self._new_spell(), accelerator=kind, rate=self._listed_rate(kind)))
            with self._whole():
                self.provider.open(new.name, kind)
        except (NoMachine, NoPlace, Unreadable, Refused) as error:
            self.out(f"{PREFIX} it stays: no {kind} free now ({error})")
            if isinstance(error, NoMachine | Unreadable):  # else `placement` would wish for it again at once
                self.job.note_refusal(kind, self.clock())
            for other in self._open_ones()[1:]:
                self._drop(other)
            return False
        self.out(f"{PREFIX} {new.name} opened: {kind}; the job goes there")
        self._measure(new, credit)
        return True

    def _onward(self, machine: Machine, spell: Spell) -> Spell:
        """Stop the command when the job is to go elsewhere. Its results come home as at any end, and only then does it go on."""
        if spell.stopping or not self.provider.results_while_running:
            return spell
        if beside := self._open_ones()[1:]:  # from before this start of the driver
            if self.provider.attach(beside[0].name, beside[0].accelerator) is None:
                self._update(dataclasses.replace(beside[0], ended=End.NOT_OPENED))
                return spell
        elif (wish := self.job.wish()) is None or (wish and not self._open_beside(wish)):
            return spell
        return told_to_stop(machine, spell, End.MOVED, self.clock(), self._update)

    @property
    def _beside_ours(self) -> int | None:
        """The places there are, as a refusal shows: no more than were open here, whatever `max_open` says. None when none was: a machine opened
        elsewhere has the place, and a job waiting for one of ours would be woken at once, for ever."""
        return self._beside or None

    def _new_spell(self) -> Spell:
        first = self.work.accelerators[0]
        return Spell(f"gj-{self.job.id}-{self.job.next_number()}", first, self.clock(), self._listed_rate(first))

    def _closed(self, spell: Spell) -> bool:
        """Close a kind that was not lent, in case its answer was wrong. The record stays open, and with it this job's place: no
        other job may take that between two kinds."""
        try:
            with self._whole():
                self.provider.close(spell.name, spell.accelerator)
        except (Unreadable, Refused) as error:
            self.out(f"{PREFIX} {spell.name} could not be closed: {error}")
            return False
        return True

    def _drop(self, spell: Spell) -> bool:
        """A machine that did not open. Its name is still closed: the service may have lent it after its answer was lost."""
        return self._give_back(spell, End.NOT_OPENED, tries=1)

    def _not_taken(self, spell: Spell, why: str, how: End = End.NOT_OPENED, *, places: int | None = None) -> int:
        """The service did not take the work: nothing ran there, so nothing was used or lost. Work that cannot be sent (`NOT_SENT`),
        while the service answers, is not tried for ever."""
        self._give_back(dataclasses.replace(spell, opened_at=self.clock()), how, tries=1)
        if sum(s.ended is End.NOT_SENT for s in self.job.spells()) >= self.site.max_lost:
            raise Refused(f"{self.site.max_lost} times {why}")
        return self._wait(self.site.retry_no_machine_s, f"{self.work.site} does not take the work now ({why})", places=places)

    def _listed_rate(self, accelerator: str) -> float:
        known = book.rate(book.read(self.ledger).values(), accelerator)
        listed = self.site.accelerator(accelerator)
        return known if known is not None else listed.rate if listed else 0.0

    def _measure(self, spell: Spell, before: Credit) -> Spell:
        with contextlib.suppress(Unreadable):
            now = self.provider.credit()
            listed = self.site.accelerator(spell.accelerator)
            spell = with_rate(spell, before, now, listed.rate if listed else 0.0, lambda line: self.out(f"{PREFIX} {line}"))
        return self._update(spell)

    def _until(self, spell: Spell) -> float:
        """When the command on this machine must end: its spend is used, or the service is about to end the machine."""
        ends = spell.opened_at + self.site.session_max_h * book.HOUR_S - SESSION_MARGIN_S
        mine = self._left_to_spend()
        if mine is None and (renewed := self.site.use_up_until(self.clock())):  # it may use what would be lost, not what comes after
            return min(ends, renewed)
        return ends if mine is None or not spell.rate else min(ends, self.clock() + mine / spell.rate * book.HOUR_S)

    def _start(self, machine: Machine, spell: Spell) -> Spell:
        listed = self.site.accelerator(spell.accelerator)
        spell = self._update(spell)  # what the machine has used so far counts against the spend
        until = self._until(spell)
        if self.provider.results_while_running:  # else the start is whole or did not happen, and `_watch` sees which
            spell = self._update(dataclasses.replace(spell, until=until))
        self.out(f"{PREFIX} starting on {spell.name}, for at most {(until - self.clock()) / book.HOUR_S:.1f} h")
        machine.start(self.work, check=listed.check if listed else "", until=until)
        return self._update(dataclasses.replace(spell, begun=self.clock()))

    def _bring_home(self, machine: Machine, spell: Spell, *, ended: bool, limit_s: float | None = None) -> Spell:
        failed: NotCopied | None = None
        try:
            if not ended and spell.until and limit_s is None:  # the last copy needs the time after that
                limit_s = max(spell.until - self.clock(), 1.0)
            machine.fetch(self.work, ended=ended, limit_s=limit_s)
        except NotCopied as error:
            failed = error  # what the command said comes home all the same
        for new in rest_of_log(machine, spell.log_offset, LOG_PIECES if ended and limit_s is None else 1):
            self.out(new.decode(errors="replace").rstrip("\n"))
            spell = dataclasses.replace(spell, log_offset=spell.log_offset + len(new))
        spell = self._update(spell)
        if failed:
            raise failed
        return spell

    def _watch(self, machine: Machine, spell: Spell) -> int | None:
        """Until the command ends, the machine is lost or its time is up. The exit code, None to open the next machine."""
        began, trouble, failing = self.clock(), "", 0.0
        synced = booked = began
        # a run found there that goes on alone is left again after one look; one just sent is watched a while, for it may fail at once
        leaves_at = began
        while True:
            ended = False
            try:
                status = machine.poll()
                if status.phase is Phase.UNSTARTED:
                    spell = self._start(machine, spell)
                    leaves_at = self.clock() + self.site.sync_every_s
                    continue
                ended, spell = status.phase is Phase.ENDED, with_times(spell, status, self.clock())
                if status.phase is Phase.RUNNING:
                    if not self._saved_as_worked(spell):
                        spell = self._update(spell)
                    before, spell = spell, self._onward(machine, spell)
                    if spell.stopping is not before.stopping:
                        continue
                if not spell.until and not self.provider.results_while_running:
                    spell = self._update(spell)  # first, for the sending cost nothing
                    spell = self._update(dataclasses.replace(spell, until=self._until(spell)))
                if status.away and not (status.phase is Phase.QUEUED and self.job.wish() == ""):
                    self._update(spell)
                    return self._leave_alone(spell, f"{spell.name}: {status.away}", works=False)
                if status.phase is Phase.QUEUED and self.job.wish() == "":
                    if self.provider.results_while_running:  # it may have worked there before it was put back in the queue
                        spell = self._bring_home(machine, spell, ended=True)
                    if self._give_back(spell, End.MOVED, tries=1):
                        return self._settled(dataclasses.replace(spell, ended=End.MOVED))
                if status.phase is Phase.QUEUED and self.clock() >= leaves_at:
                    self._update(spell)
                    # sent there to start at once: back to the line, but only once, for a job that nothing else can take has to wait there
                    if self.work.placed and not (spell.worked or self.provider.results_while_running or any(s.ended is End.NOT_OPENED for s in self.job.spells())):
                        raise NoMachine(f"it still waited in the queue there after {self.site.sync_every_s / 60:.0f} minutes")
                    return self._leave_alone(spell, f"{spell.name} waits in the queue of {self.work.site} and starts there by itself", works=False)
                if status.why and not spell.over:  # nobody knows when it ended: only what was seen of it counts
                    spell = dataclasses.replace(spell, over=max(book.read(self.ledger)[spell.name].at, spell.opened_at))
                if spell.stopping and not ended and self.clock() - began > 2 * STOP_GRACE_S:
                    spell = self._update(dataclasses.replace(spell, stopping=End.OPEN))  # it never heard of the stop: its code counts
                leaves = self.provider.goes_on_alone and not ended and not spell.stopping and status.phase is Phase.RUNNING and self.clock() >= leaves_at
                if ended or leaves or self.clock() - synced >= self.site.sync_every_s:
                    synced = self.clock()  # one that fails is not tried again at once while the command runs
                    spell = self._bring_home(machine, spell, ended=ended)
                    booked = synced
                if ended:
                    return self._ended(spell, status)
                if leaves:
                    return self._leave_alone(spell, f"{spell.name} runs at {self.work.site} by itself", works=True)
                trouble, failing = "", 0.0
            except (NoMachine, NoPlace) as error:  # from a service that lends only once it has the work; nothing was used
                if isinstance(error, NoMachine) or self.work.placed:  # else `placement` would send it here again at once
                    self.job.note_refusal(spell.accelerator, self.clock())
                return self._not_taken(spell, str(error), places=self._beside_ours if isinstance(error, NoPlace) else None)
            except (Unreachable, Unreadable, NotCopied) as error:
                if isinstance(error, Unreachable) and self._gone(spell):
                    self.out(f"{PREFIX} {spell.name} is lost: {error}")
                    return self._settled(self._update(dataclasses.replace(spell, ended=end_of(spell, End.LOST))))
                if str(error) != trouble:
                    self.out(f"{PREFIX} {spell.name}: {error}; it is tried again")
                trouble, failing = str(error), failing or self.clock()
                if (self.provider.goes_on_alone and (spell.until or self.provider.results_while_running) and self.clock() - failing >= self.site.sync_every_s
                        and not isinstance(error, Unsettled)):
                    if ended:
                        return self._wait(self.site.retry_no_machine_s, f"{spell.name} has ended, but its results do not come home ({trouble})")
                    return self._leave_alone(spell, f"{spell.name} {'waits in the queue there' if spell.queued else 'runs there'}, but it does not answer ({trouble})")
                spell = self._spell() or spell  # a start that failed on the way has already set its `until`
            if self.clock() > (spell.until or spell.opened_at) + SESSION_MARGIN_S:  # one that never answered never got an `until`
                return self._overdue(machine, spell, trouble, ended=ended)
            if self.clock() - booked >= self.site.sync_every_s:
                spell, booked = self._update(spell), self.clock()  # what it uses counts for other jobs, whatever fails here
            self.sleep(self.site.poll_every_s)

    def _silent(self, spell: Spell, why: str) -> int | None:
        """The service did not answer when the job looked again. A placed job that can go on from its checkpoints leaves such a machine after an hour of looks in
        vain, or, where nothing of its run has come home yet, once they have gone on for as long as the work that is lost. The leak guard ends that run once there is
        an answer. Any other job waits as long again as the silence has lasted."""
        entry, longest = book.read(self.ledger).get(spell.name), self.site.retry_no_credit_s
        seen = entry.at if entry else spell.opened_at
        silent_s = self.clock() - self.job.silent_since(self.clock())  # not since `seen`: this machine may have been off itself
        lost_s = 0.0 if self.job.has_results() else seen - spell.begun
        if self.work.placed and self.work.resumes and spell.worked and self.provider.goes_on_alone and self.provider.results_while_running and silent_s >= max(2 * self.site.retry_no_machine_s, lost_s):
            self.job.note_refusal(spell.accelerator, self.clock())
            self._update(dataclasses.replace(spell, over=seen, ended=end_of(spell, End.LOST)))
            return self._wait(self.site.retry_no_machine_s, f"{why}, for {silent_s / 60:.0f} minutes now: it goes on elsewhere, from the results that are home")
        return self._leave_alone(spell, why, wait_s=min(max(silent_s, self.site.retry_no_machine_s), longest))

    def _leave_alone(self, spell: Spell, why: str, *, works: bool | None = None, wait_s: float = 0.0) -> int | None:
        """Hold the job while its run goes on. `works`: None when that is only known from the last look. None when slurm refuses: the run has to
        be looked after all the same, so the job goes on with it after a while."""
        works = spell.worked and not spell.queued if works is None else works
        if not (self.provider.goes_on_alone and (works or spell.queued)):  # nobody ever saw a run there
            return self._wait(self.site.retry_no_machine_s, why)
        left = gpu_jobs.RunThere(max(spell.opened_at, spell.begun), works, stays=not self.provider.results_while_running)
        code = self._wait(wait_s or self.site.retry_no_machine_s, why, left=left)
        if code == Exit.NOT_PARKED:
            self.sleep(self.site.sync_every_s)
            return None
        return code

    def _saved_as_worked(self, spell: Spell) -> bool:
        return any(saved.worked for saved in self.job.spells() if saved.name == spell.name)

    def _ended(self, spell: Spell, status: Status) -> int | None:
        """The command ended and its results are home."""
        if status.refused:
            self._update(spell)
            raise Refused(status.refused)
        if status.why:
            self.out(f"{PREFIX} {spell.name}: {status.why}")
        spell = self._update(with_end(spell, status, self.clock()))  # before the machine goes, whatever happens then
        how = end_of(spell, End.DONE)
        self._give_back(spell, how)
        return self._settled(dataclasses.replace(spell, ended=how))

    def _settled(self, last: Spell) -> int | None:
        """What the end of its last machine means for the job, also for a driver that starts again after it: the job's exit
        code, None when it goes on, on another machine."""
        if last.ended is End.NOT_HOME:
            return Exit.NOT_HOME
        if last.ended is End.IDLE:
            self.out(f"{PREFIX} the job left its accelerator unused for {self.site.idle_stop_s // 60} minutes, so it was stopped; its results so "
                     "far are home. Do such work here, and send only what needs that machine")
            return Exit.IDLE
        if last.exit is not None:
            self.out(f"{PREFIX} the command ended with {last.exit} on {last.name}")
            return last.exit
        if last.ended is End.REFUSED:
            return Exit.REFUSED
        if last.ended is End.TIME_UP:
            return self._after_time_up()
        if last.ended is End.MOVED and not self._spell() and self.job.wish() is not None:
            return self._wait(self.site.retry_no_machine_s, "its results are home, and it goes on elsewhere")
        return self._after_loss() if last.ended in (End.LOST, End.GUARD) else None

    def _overdue_run(self, machine: Machine, spell: Spell, trouble: str, *, ended: bool) -> int | None:
        """The same for a run that was sent whole. It ends by itself, uses nothing then, and keeps its results: it is not given back
        unless nothing is there."""
        if ended:
            self.out(f"{PREFIX} {spell.name}: its results did not come home ({trouble}). They stay there, and the leak guard goes on trying: it "
                     f"puts them beside the result folder, in a folder that ends with .recovered-{self.job.id}")
            return Exit.NOT_HOME
        with contextlib.suppress(Unreachable):
            if machine.poll().phase is Phase.UNSTARTED:
                return self._not_taken(spell, f"the work could not be sent: {trouble}", End.NOT_SENT)
        return self._leave_alone(spell, f"{spell.name} does not answer ({trouble or 'it still runs'})")

    def _overdue(self, machine: Machine, spell: Spell, trouble: str, *, ended: bool) -> int | None:
        """The command's time there is over, or it never got one, and its results are not home or its machine does not answer."""
        if self.provider.goes_on_alone:
            return self._overdue_run(machine, spell, trouble, ended=ended)
        self.out(f"{PREFIX} {spell.name}: " + ("its time is over; the last results did not come home" if spell.until else "its work could not be started")
                 + f": {trouble or 'the command still runs'}")
        how = End.NOT_HOME if ended else End.LOST
        self._give_back(spell, how)
        return self._settled(dataclasses.replace(spell, ended=how))

    def _gone(self, spell: Spell) -> bool:
        """Asked by the machine itself, not by the list of names: the service's own tool may forget the name of a live one."""
        if not spell.until and not self.provider.results_while_running:
            return False  # nothing is there before the work is
        try:
            return self.provider.attach(spell.name, spell.accelerator) is None
        except Unreadable:
            return False

    def _after_loss(self) -> int | None:
        lost = sum(s.ended in (End.LOST, End.GUARD) for s in self.job.spells())
        if self.work.resumes and lost < self.site.max_lost:
            return None
        self.out(f"{PREFIX} " + (f"{lost} machines lost: the job fails" if self.work.resumes else
                                 "its machine is lost, and a restart job is not run again there"))
        return Exit.LOST

    def _after_time_up(self) -> int | None:
        mine = self._left_to_spend()
        if mine is not None and mine <= SPEND_LEFT_LEAST:
            self.out(f"{PREFIX} the job used what --spend allowed before it finished; its results so far are home")
            return Exit.SPENT
        if self.work.resumes:
            return None
        self.out(f"{PREFIX} the machine's time was up before the command finished, and a restart job does not go on")
        return Exit.LOST

    # -- the whole --------------------------------------------------------------------------------------------------

    def run(self) -> int:
        try:
            while True:
                code = self._one_machine()
                if code is not None:
                    return self._ending(code)
        except Stopped:
            return self._stop()
        except Refused as error:
            self.out(f"{PREFIX} REFUSED: {error}")
            for spell in self._open_ones():
                self._give_back(spell, End.REFUSED)
            return self._ending(Exit.REFUSED, str(error))
        finally:
            self._let_next()

    def _ending(self, code: int, why: str = "") -> int:
        """How the job ends, or goes on elsewhere. `code` is an `Exit` only where the driver ended it: a command may well end with the same number."""
        if not self._parked and self.provider.results_while_running:
            for spare in (s for s in self._open_ones() if not (s.until or s.worked)):  # opened to go to, and not needed any more
                self._give_back(spare, End.NOT_OPENED)
        if not (self.work.placed and isinstance(code, Exit) and code in GOES_BACK
                and (self.work.resumes or not any(spell.worked for spell in self.job.spells()))):
            return code
        self.job.leave(why or GOES_BACK[code])
        return self._wait(self.site.retry_no_machine_s, f"{why or GOES_BACK[code]}; it goes back to the line and runs elsewhere")

    def _let_next(self) -> None:
        """Whatever ended this start, a place may be free now. Nothing here may change how the job ends: a job that is not
        let go now starts at its own time. Nor may the stop that slurm sends to a job that has just parked itself."""
        self._deferring = True  # until this process ends: this is the last thing it does
        try:
            with book.locked(self.ledger):
                self.job.let_next(self.site.max_open)
        except (Unreadable, OSError) as error:
            self.out(f"{PREFIX} the jobs that wait for a place were not told: {error}")

    def _one_machine(self) -> int | None:
        spell = self._spell()
        if spell:
            try:
                machine = self._find(spell)
                self.job.answered()
            except Unreadable as error:
                return self._silent(spell, f"{spell.name} could not be asked for ({error})")
            if machine:
                self.out(f"{PREFIX} {spell.name} is still open: going on there")
                return self._watch(machine, spell)
            # one that never got its work is no loss: its opening was cut short, or the driver was before it started
            gone = self._update(dataclasses.replace(spell, ended=end_of(spell, End.LOST if spell.until else End.NOT_OPENED)))
            if gone.exit is None and self._spell():
                return None  # the one it was to go to is still there
        before = [s for s in self.job.spells() if s.ended and s.ended is not End.NOT_OPENED]  # one that did not open says nothing of the job
        if before and (code := self._settled(before[-1])) is not None:
            return code
        opened = self._open()
        return opened if isinstance(opened, int) else self._watch(*opened)

    def _find(self, spell: Spell) -> Machine | None:
        """The machine of an earlier start, None when it is gone. One that has work is asked for until there is an answer or
        its time is over: a job that held itself meanwhile would leave it unwatched, for the guard to give back."""
        while True:
            try:
                return self.provider.attach(spell.name, spell.accelerator)
            except Unreadable as error:
                if self.provider.goes_on_alone or not spell.until or self.clock() > spell.until + SESSION_MARGIN_S:
                    raise
                self.out(f"{PREFIX} {spell.name} may be at work, but {error}; asked again")
            self.sleep(self.site.poll_every_s)

    def _stop(self) -> int:
        """Slurm gives 120 s, copying ends at STOP_COPY_UNTIL_S. A paused job whose results did not come home by then leaves
        its machine to whoever is first, its own next start or the leak guard: both try once more."""
        if self._parked:
            return 0
        began = self.clock()
        code = 128 + signal.SIGTERM
        spell = self._spell()
        if spell is None:
            return code
        why = self.job.why_stopped()
        if why is not Why.AGAIN:
            for beside in self._open_ones()[1:]:  # opened to go to: nothing runs there yet
                self._give_back(beside, End(why), tries=1)
        final = why is Why.CANCELLED or (why is Why.HELD and self.provider.results_while_running)
        home = True
        try:
            machine = self.provider.attach(spell.name, spell.accelerator)
            if machine and final:
                spell = told_to_stop(machine, spell, End(why), self.clock(), self._update)
            if machine and self.provider.results_while_running:
                spell = self._bring_home(machine, spell, ended=final, limit_s=max(STOP_COPY_UNTIL_S - (self.clock() - began), 1.0))
        except (Unreachable, Unreadable, NotCopied, Refused) as error:
            self.out(f"{PREFIX} the last results did not come home: {error}")
            home = False
        if final and not home and why is Why.HELD:
            self.out(f"{PREFIX} {spell.name} is kept a while: this job, or the leak guard, tries once more to bring them home")
        elif final:
            self._give_back(spell, end_of(spell, End(why)), tries=1)
        else:
            self.out(f"{PREFIX} {spell.name} goes on by itself: this job finds it when it starts again")
        return code
