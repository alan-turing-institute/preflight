#!/usr/bin/env python3
"""The lending service: this user's accounts, for the people they are lent to (`gpujobs-pool lend`; `loans.py`).

It runs as the lender. systemd starts one for each connection to `/run/gpujobs-lend/USER` (gpujobs-lend.socket). Who asks is what the kernel
says of the other end, never what they send. It knows a closed list of words, those of the service's helper (`colab_tool.py`), checks each
argument, and asks the service itself with the lender's own sign-in, which never leaves this side. A machine is named after the borrower's job
and answers to that person only.

An opening is judged here each time, whatever the borrower's tools have checked: the loan, the job, the places, and the credit left. The claim
is written down before anything is opened, so a cut at any point leaves a record for the leak guard (`guard.lent`).

What went wrong at the service is told to the borrower in our words alone (`SAYS`): the tool's own may hold a key. The journal has them.
"""

from __future__ import annotations

import contextlib
import dataclasses
import fcntl
import json
import os
import pwd
import re
import select
import socket
import subprocess
import sys
import time
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import fetch_record
import gpu_jobs
import jobs_view
import loans
import machines
import sites_view
from outside import book, borrowed, guard, lenders, lent_runs, slurm_job, submission
from outside.borrowed import Failed, Terms
from outside.colab import Colab
from outside.driver import SESSION_MARGIN_S, End, Spell, with_rate
from outside.lent_runs import LentRun
from outside.provider import (
    Credit,
    NoMachine,
    NoPlace,
    Provider,
    Refused,
    SignedOut,
    Unreadable,
)
from site_config import Outside

CONNECTION_FD = 3  # sd_listen_fds(3): with Accept=yes, the connection itself
#: For all of a request to arrive, and for an answer to leave.
READ_S = 30.0
REQUEST_BYTES = 64 * 1024
#: Connections of one person at once; a way into a machine is one for as long as it lasts.
MOST_AT_ONCE = 16
#: Below the user's state folder: a lock file for each connection a person may have.
FOLDER = Path("gpujobs") / "lending"
RUN = r"gj-\d{1,10}-\d{1,4}"
KEY = re.compile(r"ssh-ed25519 [A-Za-z0-9+/=]{40,120}( [\w.@-]{1,64})?", re.ASCII)
#: The words a borrower may use and what their arguments look like. The first argument of those that have one is the machine.
WORDS: Mapping[str, tuple[str, ...]] = {
    "credit": (), "offered": (), "names": (), "find": (RUN, r"\w+"), "open": (RUN, r"\w+"), "close": (RUN, r"\w+"), "way": (RUN,)}
#: Two sums of the same use, made in another order, may differ by less than this.
ROUNDING = 0.005
#: A table gives no time of 0; a loan without hours left opens nothing anyway.
LEAST_H = 0.01
#: The keys of its table a borrower is told: none says how the lender reaches the account, or which projects and repositories they keep from it.
TOLD = tuple(f.name for f in dataclasses.fields(Outside)
             if f.name not in {"tool", "env_file", "access", "slurm", "max_open", "accelerators", "session_max_h", "projects_refused", "repos_refused"})


class Said(Exception):
    """A judgement of ours: the only kind of failure whose text the borrower gets."""

    def __init__(self, how: Failed, why: str) -> None:
        super().__init__(why)
        self.how = how


#: What the borrower is told when the service, or its tool, fails; a subclass stands before its base.
SAYS: Mapping[type[Exception], tuple[Failed, str]] = {
    NoPlace: (Failed.NO_PLACE, "the account has no place for another machine now"),
    NoMachine: (Failed.NO_MACHINE, "none of this kind is free now"),
    Refused: (Failed.REFUSED, "the service does not give this account such a machine"),
    SignedOut: (Failed.UNREADABLE, "{me} has to sign in to the service again"),
    Unreadable: (Failed.UNREADABLE, "the service gave {me}'s side no answer it can read; {me}'s journal says more"),
}


def answer_to(error: Exception, me: str) -> tuple[Failed, str]:
    if isinstance(error, Said):
        return error.how, str(error)
    return next(((how, why.format(me=me)) for kind, (how, why) in SAYS.items() if isinstance(error, kind)),
                (Failed.UNREADABLE, f"the lending service could not answer; {me}'s journal says why"))


@dataclass(frozen=True)
class Reply:
    answer: Mapping[str, object] = field(default_factory=dict)
    bridge: tuple[str, ...] = ()  # the command the connection is handed to


@dataclass(frozen=True)
class Desk:
    """One account of the lender's, as one borrower is served at it."""

    me: str
    borrower: str
    name: str
    there: Outside
    provider: Provider
    gone: Callable[[], bool] = lambda: False  # whether the one who asks has hung up
    clock: Callable[[], float] = time.time

    # -- what is there ------------------------------------------------------------------------------------------------

    @property
    def _book(self) -> Path:
        return book.path_of(self.name)

    def _entries(self) -> list[book.Entry]:
        return list(book.read(self._book).values())

    def _loan(self) -> loans.Loan:
        """As it stands now: it may have been changed or taken back since the request came."""
        found = loans.load(self.name, self.borrower)
        if found is None:
            raise Said(Failed.REFUSED, f"{self.me} lends {self.borrower} nothing called {self.name}")
        return found

    def _run(self, run: str) -> LentRun | None:
        """The borrower's own open machine of that name."""
        found = lent_runs.load(self.name, run)
        return found if found and found.open and found.user == self.borrower else None

    def _theirs(self) -> list[LentRun]:
        return [run for run in lent_runs.still_open(self.name) if run.user == self.borrower]

    def _change(self, run: str, how: Callable[[LentRun], LentRun]) -> None:
        with book.locked(self._book):
            if now := self._run(run):
                lent_runs.keep(self.name, how(now), self.clock())

    # -- words ----------------------------------------------------------------------------------------------------------

    def serve(self, words: list[str], *, cap: float | None, key: str) -> Reply:
        match words:
            case ["credit"]:
                return Reply(dataclasses.asdict(self.credit()))
            case ["offered"]:
                kinds = self.provider.offered()
                return Reply({"offered": None if kinds is None else sorted(kinds)})
            case ["names"]:
                return Reply({"names": [run.spell.name for run in self._theirs()]})
            case ["open", run, kind]:
                self.open(run, kind, cap)
                return Reply()
            case ["find", run, _]:
                return Reply({"there": True} if self.find(run) else {})
            case ["close", run, _]:
                if known := self._run(run):  # else it is not there, or not theirs: the same answer
                    guard.end_lent(self.name, self.there, self.provider, known, End.DONE, self.clock)
                return Reply()
            case ["way", run]:
                return self.way(run, key)
        raise Said(Failed.REFUSED, "no such word")

    def credit(self) -> Credit:
        """What the borrower may still use: their own tools take off what their open machines may still use, so that is not taken off here."""
        now, found, loan = self.clock(), self.provider.credit(), self._loan()
        others = submission.promised(self.name) - sum(run.promised(now)[0] for run in self._theirs())
        left = loans.left(loan, self._entries(), now)
        free = max(min(found.left - others, *([] if left.credit is None else [left.credit])), 0.0)
        said = "; ".join(filter(None, (f"lent by {self.me}", *loan.limits(found.unit), found.note)))
        return dataclasses.replace(found, left=free, note=said)

    def find(self, name: str) -> bool:
        run = self._run(name)
        if run is None:
            return False
        there = self.provider.attach(name, run.spell.accelerator) is not None
        if there or not run.opened:
            self._change(name, lambda known: dataclasses.replace(known, opened=known.opened or there))
        else:
            self._change(name, lambda known: lent_runs.ended(known, End.LOST, lent_runs.gone_at(self.name, self.there, known, self.clock())))
        return there

    # -- an opening -------------------------------------------------------------------------------------------------------

    def _left(self, loan: loans.Loan, entries: list[book.Entry]) -> loans.Left:
        """What the loan still allows, less what this borrower's open machines may still use."""
        now = self.clock()
        left, booked = loans.left(loan, entries, now), {entry.machine: entry for entry in entries}

        def taken(run: LentRun) -> tuple[float, float]:
            """All it may use or has used, less what stands in the book."""
            (credit, hours), entry = run.used(now), booked.get(run.spell.name)
            most, most_hours = run.most
            return (max(most, credit) - (entry.used if entry else 0.0),
                    max(most_hours, hours) - ((entry.at - entry.opened_at) / book.HOUR_S if entry else 0.0))

        theirs = [taken(run) for run in self._theirs()]
        return loans.Left(None if left.credit is None else max(left.credit - sum(credit for credit, _ in theirs), 0.0),
                          None if left.hours is None else max(left.hours - sum(hours for _, hours in theirs), 0.0))

    def claim(self, name: str, kind: str, cap: float | None) -> tuple[LentRun, Credit]:
        """Judge the opening and write it down, with the credit as it was."""
        now = self.clock()
        if self.there.accelerator(kind) is None:
            raise Said(Failed.REFUSED, f"{self.name} has no {kind}")
        with book.locked(self._book):
            known, entries = lent_runs.load(self.name, name), self._entries()
            if any(entry.machine == name and entry.at > entry.opened_at for entry in entries):  # its record may be gone by now, its use never is
                raise Said(Failed.REFUSED, f"{name} was opened before")
            if known and (known.user != self.borrower or known.opened):
                raise Said(Failed.REFUSED, f"{name} was opened before")
            if known and known.open and known.spell.accelerator != kind:
                raise Said(Failed.REFUSED, f"{name} was asked for as {known.spell.accelerator}: close it first")
            loan = self._loan()
            if why := loan.over(now):
                raise Said(Failed.REFUSED, f"{self.name} is not lent to {self.borrower} any more: {why}")
            if known and known.open:  # an opening of theirs that failed; its place and its part of the loan are this one's
                lent_runs.keep(self.name, lent_runs.ended(known, End.NOT_OPENED, now), now)
            job = self._job(name, loan)
            hours, most = self._allowed(loan, entries, kind, cap, job.job_id)
            before = self._room(loan, most)
            spell = Spell(name, kind, now, rate_of(self.there, entries, kind))
            return lent_runs.keep(self.name, LentRun(self.borrower, job.job_id, jobs_view.project_of(job.name), spell, most, hours), now), before

    def _job(self, name: str, loan: loans.Loan) -> gpu_jobs.QueuedJob:
        """The borrower's running job the machine is named after."""
        number, here = name.split("-")[1], f"{self.name}{borrowed.AT}{self.me}"
        if (queue := gpu_jobs.read_queue()) is None:
            raise Said(Failed.UNREADABLE, "slurm does not answer, so whose job it is cannot be seen")
        job = next((job for job in queue if job.job_id == number and job.user == self.borrower and job.active), None)
        if job is None or job.outside != here:
            raise Said(Failed.REFUSED, f"no job {number} of {self.borrower} is running here for {here}")
        project = jobs_view.project_of(job.name)
        if loan.projects and project not in loan.projects:
            raise Said(Failed.REFUSED, f"{self.name} is lent to {self.borrower} for {', '.join(loan.projects)} only, not for {project}")
        return job

    def _allowed(self, loan: loans.Loan, entries: list[book.Entry], kind: str, cap: float | None, job: str) -> tuple[float | None, float | None]:
        """The hours and the credit this machine may use at the most; raises when the loan has too little."""
        if cap is None and (self.there.spend_required or loan.credit):
            raise Said(Failed.REFUSED, f"--spend is required for {self.name}: the most the job may use")
        left = self._left(loan, entries)
        most = None if cap is None else cap - sum(entry.used for entry in entries if entry.user == self.borrower and entry.job == job)
        if most is not None and most <= 0:
            raise Said(Failed.REFUSED, "the job has used all it was allowed (--spend)")
        if left.credit is not None and (left.credit <= ROUNDING or most > left.credit + ROUNDING):
            raise Said(Failed.NO_PLACE, f"{left.credit:.2f} is left of the loan and not promised to other jobs, and this job may use {most:.2f}")
        if left.hours is None:
            return None, most
        if left.hours * book.HOUR_S < SESSION_MARGIN_S + gpu_jobs.TUNING.move_cost_s:
            raise Said(Failed.NO_PLACE, "the hours left of the loan, and not promised to other jobs, are too few for any work")
        rate, told = rate_of(self.there, entries, kind), _longest_h(self.there, loans.left(loan, entries, self.clock()), self._theirs())
        needs = min(told, most / rate) if most is not None and rate else told  # the borrower's tools were told that time, and plan with it
        if needs > left.hours + ROUNDING:
            raise Said(Failed.NO_PLACE, f"{left.hours:.1f} hours are left of the loan and not promised to other jobs, and this job may use {needs:.1f}")
        return told, most

    def _room(self, loan: loans.Loan, most: float | None) -> Credit:
        """The account's credit now; raises when it has no place, or too little for this."""
        if loan.at_once and len(self._theirs()) >= loan.at_once:
            raise Said(Failed.NO_PLACE, f"{loan.at_once} at once is what was lent, and so many are open")
        if (queue := gpu_jobs.read_queue()) is None:
            raise Said(Failed.UNREADABLE, "slurm does not answer, so who else waits for the account cannot be seen")
        if slurm_job.places_taken(self.name, queue) >= self.there.max_open:
            raise Said(Failed.NO_PLACE, f"all places of the account are taken, or {self.me}'s own jobs wait for them")
        credit = self.provider.credit()
        free = credit.left - submission.promised(self.name)
        if free <= 0 or (most is not None and free < most - ROUNDING):
            raise Said(Failed.NO_PLACE, f"the account has {max(free, 0.0):.2f} {credit.unit} free")
        return credit

    def open(self, name: str, kind: str, cap: float | None) -> None:
        # one opening of theirs at a time, so that they never keep the others from the book; and whoever closes this one waits until it is known
        # whether it is there
        with lent_runs.turn(self.name, f"opening-{self.borrower}"), lent_runs.turn(self.name, name):
            if self.gone():  # it had to wait for its turn
                raise Said(Failed.UNREADABLE, "nobody waited for the machine any more, so none was opened")
            run, before = self.claim(name, kind, cap)
            try:
                self.provider.open(name, kind)
            except (NoMachine, NoPlace, Refused):  # it keeps no place and no credit for them
                guard.give_back(self.name, self.there, self.provider, run, End.NOT_OPENED, self.clock())
                raise

            listed = self.there.accelerator(kind)

            def seen(known: LentRun) -> LentRun:
                spell = known.spell
                with contextlib.suppress(Unreadable):
                    spell = with_rate(spell, before, self.provider.credit(), listed.rate if listed else 0.0, lambda line: print(f"[lend] {line}", flush=True))
                return dataclasses.replace(known, spell=spell, opened=True)

            self._change(name, seen)
            if self.gone() and (known := self._run(name)):
                guard.give_back(self.name, self.there, self.provider, known, End.GUARD, self.clock())
                raise Said(Failed.UNREADABLE, "nobody waited for the machine any more, so it was given back")

    def way(self, name: str, key: str) -> Reply:
        run = self._run(name)
        if run is None or not run.opened or not isinstance(self.provider, Colab):
            raise Said(Failed.REFUSED, f"no machine {name} is open here for {self.borrower}")
        if not KEY.fullmatch(key):
            raise Said(Failed.REFUSED, "not an ssh public key of kind ed25519")
        path = lent_runs.folder(self.name) / f"{name}{lent_runs.WAY}"
        path.write_text(f"{key}\n", encoding="ascii")
        return Reply(bridge=tuple(self.provider.bridge(name, "--identity", str(path))))


# -- what is lent -------------------------------------------------------------------------------------------------------


def rate_of(there: Outside, entries: list[book.Entry], kind: str) -> float:
    """What a machine of the kind uses an hour: as the service gave it last, else as listed."""
    known, listed = book.rate(entries, kind), there.accelerator(kind)
    return known if known is not None else listed.rate if listed else 0.0


def _longest_h(there: Outside, left: loans.Left, theirs: list[LentRun]) -> float:
    """How long a machine may be theirs: the borrower's tools end the work in time to bring its results home. One that is open keeps its own time."""
    if left.hours is None:
        return there.session_max_h
    return min(there.session_max_h, max([left.hours, LEAST_H, *(run.hours for run in theirs if run.hours is not None)]))


def table_of(there: Outside, entries: list[book.Entry], longest_h: float) -> dict[str, object]:
    """The account's table as a site file would hold it, less what is the lender's own business."""
    kinds = [dataclasses.asdict(kind) | {"rate": rate_of(there, entries, kind.name)} for kind in there.accelerators]
    return {name: getattr(there, name) for name in TOLD} | {"accelerators": kinds, "session_max_h": longest_h, "repos_refused": [], "title": there.access.title, "projects": there.access.projects}


def _places(name: str, there: Outside, loan: loans.Loan) -> int:
    """How many machines this borrower could have open now, those they have included."""
    theirs = sum(run.user == loan.to for run in lent_runs.still_open(name))
    queue = gpu_jobs.read_queue()
    if queue is None:
        return theirs
    free = max(there.max_open - slurm_job.places_taken(name, queue), 0)
    return min(theirs + free, loan.at_once or there.max_open)


def _terms(loan: loans.Loan, left: loans.Left, now: float, places: int = 0, unit: str = sites_view.UNIT) -> dict[str, object]:
    terms = Terms(loan.machine, "", tuple(loan.limits(unit)), left.credit, left.hours, loan.at_once, loan.projects, loan.over(now), places)
    return {key: value for key, value in dataclasses.asdict(terms).items() if key not in {"owner", "unit"}}  # tools without a unit refuse the word here


def _cannot_tell(borrower: str, name: str, own: machines.Mine) -> str:
    """Why nothing can be said now of an account that is not among the lender's machines: a mistake in its file, or a machine open there. Whoever
    heard "not lent" would give up a machine that is still at work."""
    if name in own.site.outside:
        return ""
    if why := own.problem(name):
        return why
    return f"{name} is gone, and a machine of {borrower} is open there" if any(run.user == borrower for run in lent_runs.still_open(name)) else ""


def lent_to(borrower: str, own: machines.Mine, now: float) -> dict[str, object]:
    """Everything this person has a loan of; one that is over only while a machine of theirs is still open under it."""
    site, accounts, nodes = own.site, [], []
    for loan in loans.every(to=borrower):
        there = site.outside.get(loan.machine)
        if there is None:
            if any(node.name == loan.machine for node in site.nodes) and not loan.over(now):
                nodes.append(_terms(loan, loans.left(loan, loans.on_node(loan, site, now), now), now))
            elif why := _cannot_tell(borrower, loan.machine, own):
                raise Unreadable(why)
            continue
        if there.kind not in borrowed.KINDS or (loan.over(now) and not any(run.user == borrower for run in lent_runs.still_open(loan.machine))):
            continue
        entries = list(book.read(book.path_of(loan.machine)).values())
        left = loans.left(loan, entries, now)
        theirs = [run for run in lent_runs.still_open(loan.machine) if run.user == borrower]
        unit = sites_view.unit(loan.machine, there)
        accounts.append({"unit": unit, "terms": _terms(loan, left, now, _places(loan.machine, there, loan), unit), "table": table_of(there, entries, _longest_h(there, left, theirs))})
    return {"machines": accounts, "nodes": nodes}


# -- one connection -----------------------------------------------------------------------------------------------------


def words_of(request: Mapping[str, object]) -> list[str]:
    """The request's words, when they are on the list and look as they should."""
    words = request.get("words")
    if not isinstance(words, list) or not words or not all(isinstance(word, str) for word in words):
        raise Said(Failed.REFUSED, "no words")
    shapes = WORDS.get(words[0])
    if shapes is None or len(words) != len(shapes) + 1 or not all(re.fullmatch(shape, word, re.ASCII) for shape, word in zip(shapes, words[1:], strict=True)):
        raise Said(Failed.REFUSED, f"the lending service does not know {gpu_jobs.printable(' '.join(words))[:100]!r}")
    return words


def serve(borrower: str, request: Mapping[str, object], gone: Callable[[], bool]) -> Reply:
    """What the borrower gets for the request."""
    me = gpu_jobs.current_user()
    own = machines.own(gpu_jobs.load_site())
    if request.get("words") == ["loans"]:
        return Reply(lent_to(borrower, own, time.time()))
    name = str(request.get("machine", ""))
    there, lent = own.site.outside.get(name), re.fullmatch(r"[A-Za-z0-9_-]+", name, re.ASCII) and loans.load(name, borrower)
    if lent and (why := _cannot_tell(borrower, name, own)):
        raise Unreadable(why)
    if there is None or there.kind not in borrowed.KINDS or not lent:
        raise Said(Failed.REFUSED, f"{me} lends {borrower} nothing called {gpu_jobs.printable(name)[:50]!r}")
    words, cap = words_of(request), request.get("cap")
    if cap is not None and (isinstance(cap, bool) or not isinstance(cap, int | float) or not 0 < cap < float("inf")):
        raise Said(Failed.REFUSED, "--spend: a number above 0")
    try:
        provider = lenders.lender(name, there)
    except Refused as error:
        raise Unreadable(f"the account cannot be used now: {error}") from None  # a mistake of the lender's, which passes: it refuses no job
    return Desk(me, borrower, name, there, provider, gone).serve(words, cap=cap, key=str(request.get("key", "")))


def _user(uid: int) -> str:
    try:
        return pwd.getpwuid(uid).pw_name
    except KeyError:
        raise Said(Failed.REFUSED, f"uid {uid} has no name here") from None


def _hung_up(connection: socket.socket) -> bool:
    """The other side sends nothing after its line, so what can be read is the end."""
    return bool(select.select([connection], [], [], 0)[0]) and not connection.recv(1, socket.MSG_PEEK)


def handle(connection: socket.socket, out: Callable[[str], None] = lambda line: print(line, flush=True)) -> None:
    """Answer one connection; every request is a line in the journal, the allowed ones too."""
    who, what = "?", ""
    try:
        who = _user(borrowed.peer(connection))
        request = json.loads(borrowed.line_of(connection, REQUEST_BYTES, READ_S))
        if not isinstance(request, dict):
            raise Said(Failed.REFUSED, "no request")
        what = gpu_jobs.printable(f"{request.get('machine', '')} {request.get('words')}")[:200]
        reply = serve(who, request, lambda: _hung_up(connection))
        connection.settimeout(READ_S)
        borrowed.send(connection, {"answer": reply.answer})
        out(f"[lend] {who}: {what}: yes")
        if reply.bridge:
            connection.setblocking(True)
            subprocess.run(reply.bridge, stdin=connection, stdout=connection, stderr=subprocess.DEVNULL, check=False)
    except Exception as error:  # noqa: BLE001  whatever went wrong, the borrower gets one of our own sentences
        out(f"[lend] {who}: {what}: NO: {type(error).__name__}: {gpu_jobs.printable(str(error))}")
        how, why = answer_to(error, gpu_jobs.current_user())
        with contextlib.suppress(OSError):
            connection.settimeout(READ_S)
            borrowed.send(connection, {"failed": how, "why": why})


@contextlib.contextmanager
def place(uid: int) -> Iterator[bool]:
    """Whether this person may have another connection: each holds one of so many files locked."""
    folder = fetch_record.user_state_home() / FOLDER
    folder.mkdir(parents=True, exist_ok=True, mode=fetch_record.PRIVATE_DIR)
    for number in range(MOST_AT_ONCE):
        with open(os.open(folder / f"{uid}-{number}.lock", os.O_WRONLY | os.O_CREAT, fetch_record.PRIVATE_FILE), "w", encoding="ascii") as held:
            try:
                fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            yield True
            return
    yield False


def main() -> int:
    with socket.socket(fileno=CONNECTION_FD) as connection, place(uid := borrowed.peer(connection)) as free:
        if free:
            handle(connection)
        else:
            print(f"[lend] uid {uid}: NO: {MOST_AT_ONCE} connections at once are open", flush=True)
            borrowed.send(connection, {"failed": Failed.UNREADABLE, "why": f"{MOST_AT_ONCE} connections of yours are open"})
    return 0


if __name__ == "__main__":
    sys.exit(main())
