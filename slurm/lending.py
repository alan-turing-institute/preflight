#!/usr/bin/env python3
"""The lending service: this user's machines and accounts, for the people they are lent to (`gpujobs-pool lend`; `loans.py`).

It runs as the lender. systemd starts it at the first connection to `/run/gpujobs-lend/USER` (gpujobs-lend.socket) and it ends itself when
nobody has asked for a while. Who asks is what the kernel says of the other end, never what they send. It knows a closed list of words, those of
the helpers of the services (`colab_tool.py`, `kaggle_tool.py`), checks each argument, and asks the service itself with the lender's own
sign-in, which never leaves this side. A machine is named after the borrower's job and answers to that person only.

An opening is judged here each time, whatever the borrower's tools have checked: the loan, the job, the places, and the credit left. The claim
is written down before anything is opened, so a cut at any point leaves a record for the leak guard (`guard.lent`).
"""

from __future__ import annotations

import contextlib
import dataclasses
import json
import pwd
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
from collections import Counter
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import fetch_record
import gpu_jobs
import jobs_view
import loans
import machines
import site_config
from outside import (
    book,
    borrowed,
    guard,
    kaggle_run,
    lenders,
    lent_runs,
    slurm_job,
    submission,
)
from outside.borrowed import Failed, Terms
from outside.colab import Colab
from outside.driver import End, Spell, with_rate
from outside.kaggle import SAVE_S
from outside.lent_runs import LentRun
from outside.provider import (
    Credit,
    NoMachine,
    NoPlace,
    Provider,
    Refused,
    Unreachable,
    Unreadable,
)
from site_config import Outside, OutsideKind

LISTEN_FD = 3  # sd_listen_fds(3): the first socket systemd passes
IDLE_S = 600.0
#: For a request's line, and for each piece of a file.
READ_S = 30.0
#: Connections of one person at once; a way into a machine is one for as long as it lasts.
MOST_AT_ONCE = 16
#: What stays free on this disk, whatever a borrower sends.
KEEP_FREE = 5 * 10**9
#: Below the user's state folder: files on their way through.
FOLDER = Path("gpujobs") / "lending"
RUN = r"gj-\d{1,10}-\d{1,4}"
KEY = re.compile(r"ssh-ed25519 [A-Za-z0-9+/=]{40,120}( [\w.@-]{1,64})?", re.ASCII)
#: Of each service, the words a borrower may use and what their arguments look like. The first argument of those that have one is the machine.
WORDS: Mapping[OutsideKind, Mapping[str, tuple[str, ...]]] = {
    OutsideKind.COLAB: {"credit": (), "offered": (), "names": (), "find": (RUN, r"\w+"), "open": (RUN, r"\w+"), "close": (RUN, r"\w+"), "way": (RUN,)},
    OutsideKind.KAGGLE: {"credit": (), "names": (), "find": (RUN,), "upload": (RUN,), "push": (RUN, r"\w+", r"\d{1,7}"), "state": (RUN,), "log": (RUN, r"\d{1,15}"),
                         "bring": (RUN, r"results-\d{1,3}\.tar"), "close": (RUN,)},
}
LENDABLE = frozenset(WORDS)
#: What `find` says of a machine that is not there, in the words of each helper.
ABSENT: Mapping[OutsideKind, dict[str, object]] = {OutsideKind.COLAB: {}, OutsideKind.KAGGLE: {"run": False, "data": False}}
FAILS = {NoPlace: Failed.NO_PLACE, NoMachine: Failed.NO_MACHINE, Refused: Failed.REFUSED, Unreadable: Failed.UNREADABLE, Unreachable: Failed.UNREADABLE}
#: Keys of a table that say how the lender reaches the account; no borrower learns them.
PRIVATE = frozenset({"tool", "env_file", "access", "slurm"})


@dataclass(frozen=True)
class Reply:
    answer: Mapping[str, object] = field(default_factory=dict)
    file: Path | None = None
    bridge: tuple[str, ...] = ()  # the command the connection is handed to


def table_of(there: machines.Machine) -> dict[str, object]:
    """The machine's table as the site file would hold it, less what is the lender's own business."""
    raw = {f.name: getattr(there, f.name) for f in dataclasses.fields(there) if f.name not in PRIVATE}
    if "accelerators" in raw:
        raw["accelerators"] = [dataclasses.asdict(kind) for kind in raw["accelerators"]]
    return raw | {"title": there.access.title, "projects": there.access.projects, "torch_python": there.access.torch_python}


@dataclass(frozen=True)
class Desk:
    """One account of the lender's, as one borrower is served at it."""

    me: str
    borrower: str
    name: str
    there: Outside
    loan: loans.Loan
    provider: Provider
    folder: Path  # for the files of this request
    clock: Callable[[], float] = time.time

    # -- what is there ------------------------------------------------------------------------------------------------

    @property
    def _book(self) -> Path:
        return book.path_of(self.name)

    def _entries(self) -> list[book.Entry]:
        return list(book.read(self._book).values())

    def _run(self, run: str) -> LentRun | None:
        """The borrower's own open machine of that name."""
        found = lent_runs.load(self.name, run)
        return found if found and found.open and found.user == self.borrower else None

    def _theirs(self) -> list[LentRun]:
        return [run for run in lent_runs.still_open(self.name) if run.user == self.borrower]

    def _change(self, run: str, how: Callable[[LentRun], LentRun]) -> None:
        with book.locked(self._book):
            if now := self._run(run):
                lent_runs.keep(self.name, self.there, how(now), self.clock())

    # -- words ----------------------------------------------------------------------------------------------------------

    def serve(self, words: list[str], *, cap: float | None, file: Path | None, key: str) -> Reply:
        match words:
            case ["credit"]:
                return Reply(dataclasses.asdict(self.credit()))
            case ["offered"]:
                kinds = self.provider.offered()
                return Reply({"offered": None if kinds is None else sorted(kinds)})
            case ["names"]:
                return Reply({"names": [run.spell.name for run in self._theirs()]})
            case ["open", run, kind]:
                return Reply(self.open(run, kind, cap))
            case ["upload", run]:
                if file is None:
                    raise Refused("no file came with it")
                self.claim(run, self.there.accelerators[0].name, cap)
                shutil.move(file, self.folder / kaggle_run.PACK)
                return Reply(self._ask("upload", run, str(self.folder)))
            case ["find", run, *_] if self._run(run) is None:
                return Reply(ABSENT[self.there.kind])
            case ["close", run, *_] if self._run(run) is None:
                return Reply()
            case ["way", run]:
                return self.way(run, key)
        run = self._run(words[1])
        if run is None:
            raise Unreadable(f"no machine {words[1]} is open here for {self.borrower}")
        match words:
            case ["find", name, *_]:
                return Reply(self.find(run, self._ask(*words)))
            case ["push", name, kind, limit]:
                return Reply(self.push(run, kind, int(limit), file))
            case ["state", name]:
                said = self._ask("state", name)
                self._change(name, lambda known: dataclasses.replace(lent_runs.after_state(known, said, self.clock()), opened=known.opened or said.get("phase") != "none"))
                return Reply(said)
            case ["bring", name, what]:
                said = self._ask("bring", name, what, str(self.folder), timeout=self.provider.copy_timeout_s)
                return Reply(said, self.folder / what if said.get("there") else None)
            case ["close", name, *_]:
                guard.end_lent(self.name, self.there, self.provider, run, End.DONE, self.clock())
                return Reply()
        return Reply(self._ask(*words))  # log

    def _ask(self, *words: str, timeout: float | None = None) -> dict[str, object]:
        """The service's helper, with the lender's sign-in."""
        limits = {"open": "open_timeout_s", "upload": "copy_timeout_s"}
        return self.provider._ask(*words, timeout=timeout or getattr(self.provider, limits.get(words[0], "call_timeout_s")))

    def _left(self, entries: list[book.Entry]) -> loans.Left:
        """What the loan still allows, less what this borrower's open machines may still use."""
        now, left = self.clock(), loans.left(self.loan, entries, self.clock())
        promised = [run.promised(now) for run in self._theirs()]
        return loans.Left(None if left.credit is None else max(left.credit - sum(credit for credit, _ in promised), 0.0),
                          None if left.hours is None else max(left.hours - sum(hours for _, hours in promised), 0.0))

    def credit(self) -> Credit:
        """What the borrower may still use: their own tools take off what their open machines may still use, so that is not taken off here."""
        now, found = self.clock(), self.provider.credit()
        others = submission.promised(self.name) - sum(run.promised(now)[0] for run in self._theirs())
        left = loans.left(self.loan, self._entries(), now)
        free = max(min(found.left - others, *([] if left.credit is None else [left.credit])), 0.0)
        said = "; ".join(filter(None, (f"lent by {self.me}", *self.loan.limits, found.note)))
        return dataclasses.replace(found, left=free, note=said)

    def claim(self, name: str, kind: str, cap: float | None) -> tuple[LentRun, Credit | None]:
        """Judge the opening and write it down, with the credit as it was. One already claimed, by a try that was cut short, stands."""
        now = self.clock()
        if self.there.accelerator(kind) is None:
            raise Refused(f"{self.name} has no {kind}")
        with book.locked(self._book):
            if known := lent_runs.load(self.name, name):
                if known.user != self.borrower or (known.opened and not known.open):
                    raise Refused(f"{name} was given back")
                if known.open:
                    return known, None
            if why := self.loan.over(now):
                raise Refused(f"{self.name} is not lent to {self.borrower} any more: {why}")
            job = self._job(name)
            entries = self._entries()
            hours, most = self._allowed(entries, kind, cap, job.job_id)
            before = self._room(most)
            spell = Spell(name, kind, now, self._rate(entries, kind))
            return lent_runs.keep(self.name, self.there, LentRun(self.borrower, job.job_id, jobs_view.project_of(job.name), spell, most, hours), now), before

    def _rate(self, entries: list[book.Entry], kind: str) -> float:
        known, listed = book.rate(entries, kind), self.there.accelerator(kind)
        return known if known is not None else listed.rate if listed else 0.0

    def _job(self, name: str) -> gpu_jobs.QueuedJob:
        """The borrower's running job the machine is named after."""
        number = name.split("-")[1]
        if (queue := gpu_jobs.read_queue()) is None:
            raise Unreadable("slurm does not answer, so whose job it is cannot be seen")
        job = next((job for job in queue if job.job_id == number and job.user == self.borrower and job.active), None)
        if job is None or job.outside != f"{self.name}{borrowed.AT}{self.me}":
            raise Refused(f"no job {number} of {self.borrower} is running here for {self.name}{borrowed.AT}{self.me}")
        project = jobs_view.project_of(job.name)
        if self.loan.projects and project not in self.loan.projects:
            raise Refused(f"{self.name} is lent to {self.borrower} for {', '.join(self.loan.projects)} only, not for {project}")
        return job

    def _allowed(self, entries: list[book.Entry], kind: str, cap: float | None, job: str) -> tuple[float | None, float | None]:
        """The hours and the credit this machine may use at the most; raises when the loan has too little."""
        if cap is None and (self.there.spend_required or self.loan.credit):
            raise Refused(f"--spend is required for {self.name}: the most the job may use")
        left = self._left(entries)
        most = None if cap is None else cap - sum(entry.used for entry in entries if entry.user == self.borrower and entry.job == job)
        if most is not None and most <= 0:
            raise Refused("the job has used all it was allowed (--spend)")
        if left.credit is not None and most > left.credit:
            raise NoPlace(f"{left.credit:.2f} is left of the loan and not promised to other jobs, and this job may use {most:.2f}")
        rate, hours = self._rate(entries, kind), left.hours
        if hours is not None:
            if hours <= 0:
                raise NoPlace("no hours are left of the loan, or other jobs may use them")
            hours = min(hours, most / rate) if most is not None and rate else hours
        return hours, most

    def _room(self, most: float | None) -> Credit:
        """The account's credit now; raises when it has no place, or too little for this."""
        if self.loan.at_once and len(self._theirs()) >= self.loan.at_once:
            raise NoPlace(f"{self.loan.at_once} at once is what was lent, and so many are open")
        if (queue := gpu_jobs.read_queue()) is None:
            raise Unreadable("slurm does not answer, so who else waits for the account cannot be seen")
        if slurm_job.places_taken(self.name, queue) >= self.there.max_open:
            raise NoPlace(f"all places of the account are taken, or {self.me}'s own jobs wait for them")
        credit = self.provider.credit()
        free = credit.left - submission.promised(self.name)
        if free <= 0 or (most is not None and free < most):
            raise NoPlace(f"the account has {max(free, 0.0):.2f} {credit.unit} free")
        return credit

    def open(self, name: str, kind: str, cap: float | None) -> dict[str, object]:
        run, before = self.claim(name, kind, cap)
        if run.spell.accelerator != kind:
            raise Refused(f"{name} was asked for as {run.spell.accelerator}")
        said = self._ask("open", name, kind)

        def seen(known: LentRun) -> LentRun:
            spell = known.spell
            if before:
                with contextlib.suppress(Unreadable):
                    spell = with_rate(spell, before, self.provider.credit())
            return dataclasses.replace(known, spell=spell, opened=True)

        self._change(name, seen)
        return {"opened": bool(said)}

    def find(self, run: LentRun, said: dict[str, object]) -> dict[str, object]:
        there = any(said.values())
        if there or not run.opened:
            self._change(run.spell.name, lambda known: dataclasses.replace(known, opened=known.opened or there))
            return {key: bool(value) for key, value in said.items()}
        self._change(run.spell.name, lambda known: lent_runs.ended(known, End.LOST, self.clock()))
        return ABSENT[self.there.kind]

    def push(self, run: LentRun, kind: str, limit_s: int, file: Path | None) -> dict[str, object]:
        """The run ends there by itself, so its limit is where the loan is kept."""
        if file is None or self.there.accelerator(kind) is None:
            raise Refused(f"{self.name} has no {kind}, or no program came")
        rate, now = self._rate(self._entries(), kind), self.clock()
        credit, hours = run.promised(now)
        most = min([self.there.session_max_h, *([hours] if run.hours is not None else []), *([credit / rate] if run.cap is not None and rate else [])])
        spell = dataclasses.replace(run.spell, accelerator=kind, rate=rate, opened_at=now)
        self._change(run.spell.name, lambda known: dataclasses.replace(known, spell=spell))
        said = self._ask("push", run.spell.name, kind, f"{min(limit_s, most * book.HOUR_S + SAVE_S):.0f}", str(file))
        self._change(run.spell.name, lambda known: dataclasses.replace(known, opened=True))
        return said

    def way(self, name: str, key: str) -> Reply:
        run = self._run(name)
        if run is None or not run.opened or not isinstance(self.provider, Colab):
            raise Refused(f"no machine {name} is open here for {self.borrower}")
        if not KEY.fullmatch(key):
            raise Refused("not an ssh public key of kind ed25519")
        path = lent_runs.folder(self.name) / f"{name}.pub"
        path.write_text(f"{key}\n", encoding="ascii")
        return Reply(bridge=tuple(self.provider.bridge(name, "--identity", str(path))))


# -- what is lent -------------------------------------------------------------------------------------------------------


def _terms(loan: loans.Loan, left: loans.Left, now: float) -> dict[str, object]:
    terms = Terms(loan.machine, "", tuple(loan.limits), left.credit, left.hours, loan.at_once, loan.projects, loan.over(now))
    return {key: value for key, value in dataclasses.asdict(terms).items() if key != "owner"}


def lent_to(borrower: str, site: site_config.Site, now: float) -> dict[str, object]:
    """Everything this person has a loan of; one that is over only while a machine of theirs is still open under it."""
    machines_, nodes = [], []
    known = {**site.remotes, **site.outside}
    for loan in loans.every(to=borrower):
        there = known.get(loan.machine)
        if there is None:
            if any(node.name == loan.machine for node in site.nodes) and not loan.over(now):
                nodes.append(_terms(loan, loans.left(loan, loans.on_node(loan, site, now), now), now))
            continue
        entries = book.read(book.path_of(loan.machine)).values() if isinstance(there, Outside) else ()
        if loan.over(now) and not (isinstance(there, Outside) and any(run.user == borrower for run in lent_runs.still_open(loan.machine))):
            continue
        machines_.append({"terms": _terms(loan, loans.left(loan, entries, now), now), "table": table_of(there),
                          "kind": "outside" if isinstance(there, Outside) else "remote"})
    return {"machines": machines_, "nodes": nodes}


# -- one connection -----------------------------------------------------------------------------------------------------


def words_of(request: Mapping[str, object], kind: OutsideKind) -> list[str]:
    """The request's words, when they are on the list and look as they should."""
    words = request.get("words")
    if not isinstance(words, list) or not words or not all(isinstance(word, str) for word in words):
        raise Refused("no words")
    shapes = WORDS[kind].get(words[0])
    if shapes is None or len(words) != len(shapes) + 1 or not all(re.fullmatch(shape, word, re.ASCII) for shape, word in zip(shapes, words[1:], strict=True)):
        raise Refused(f"the lending service does not know {gpu_jobs.printable(' '.join(words))[:100]!r}")
    return words


def _body(connection: socket.socket, size: object, folder: Path) -> Path | None:
    if not isinstance(size, int) or size < 0:
        raise Refused("a file without a size")
    if not size:
        return None
    if shutil.disk_usage(folder).free < size + KEEP_FREE:
        raise NoPlace("the lender's disk is full")
    path = folder / "body"
    with path.open("wb") as target:
        target.writelines(borrowed.pieces(connection, size))
    return path


def serve(borrower: str, request: Mapping[str, object], connection: socket.socket, folder: Path) -> Reply:
    """What the borrower gets for the request; raises one of `FAILS`."""
    me, now = gpu_jobs.current_user(), time.time()
    own = machines.own(gpu_jobs.load_site())
    if request.get("words") == ["loans"]:
        return Reply(lent_to(borrower, own.site, now))
    name = str(request.get("machine", ""))
    there = own.site.outside.get(name)
    loan = loans.load(name, borrower) if there else None
    if loan is None or there.kind not in LENDABLE:
        raise Refused(f"{me} lends {borrower} nothing called {gpu_jobs.printable(name)[:50]!r}")
    words, cap = words_of(request, there.kind), request.get("cap")
    if cap is not None and (isinstance(cap, bool) or not isinstance(cap, int | float) or not 0 < cap < float("inf")):
        raise Refused("--spend: a number above 0")
    desk = Desk(me, borrower, name, there, loan, lenders.lender(name, there), folder)
    return desk.serve(words, cap=cap, file=_body(connection, request.get("size", 0), folder), key=str(request.get("key", "")))


def _user(uid: int) -> str:
    try:
        return pwd.getpwuid(uid).pw_name
    except KeyError:
        raise Refused(f"uid {uid} has no name here") from None


def handle(connection: socket.socket, out: Callable[[str], None] = lambda line: print(line, flush=True)) -> None:
    """Answer one connection; every request is a line in the journal, the allowed ones too."""
    who, what = "?", ""
    base = fetch_record.user_state_home() / FOLDER
    base.mkdir(parents=True, exist_ok=True, mode=fetch_record.PRIVATE_DIR)
    with tempfile.TemporaryDirectory(dir=base) as folder:
        try:
            connection.settimeout(READ_S)
            who = _user(borrowed.peer(connection))
            request = json.loads(borrowed.line_of(connection))
            what = gpu_jobs.printable(f"{request.get('machine', '')} {' '.join(map(str, request.get('words') or []))}")[:200]
            reply = serve(who, request, connection, Path(folder))
            connection.settimeout(READ_S)
            borrowed.send(connection, {"answer": reply.answer}, reply.file)
            out(f"[lend] {who}: {what}: yes")
            if reply.bridge:
                connection.setblocking(True)
                subprocess.run(reply.bridge, stdin=connection, stdout=connection, stderr=subprocess.DEVNULL, check=False)
        except tuple(FAILS) as error:
            out(f"[lend] {who}: {what}: NO: {gpu_jobs.printable(str(error))}")
            failed = next(word for kind, word in FAILS.items() if isinstance(error, kind))
            with contextlib.suppress(OSError):
                borrowed.send(connection, {"failed": failed, "why": str(error)})
        except Exception as error:  # noqa: BLE001  one request that goes wrong ends nobody else's
            out(f"[lend] {who}: {what}: failed: {type(error).__name__}: {gpu_jobs.printable(str(error))}")
            with contextlib.suppress(OSError):
                borrowed.send(connection, {"failed": Failed.UNREADABLE, "why": "the lending service could not answer; its owner's journal says why"})


class Doors:
    """The open connections, by person."""

    def __init__(self) -> None:
        self._lock, self._open, self.last = threading.Lock(), Counter(), time.monotonic()

    @contextlib.contextmanager
    def one(self, uid: int) -> Iterator[bool]:
        """Whether this person may have another."""
        with self._lock:
            free = self._open[uid] < MOST_AT_ONCE
            self._open[uid] += 1
        try:
            yield free
        finally:
            with self._lock:
                self._open[uid] -= 1
                self.last = time.monotonic()

    @property
    def idle(self) -> bool:
        with self._lock:
            return not any(self._open.values()) and time.monotonic() - self.last > IDLE_S


def main() -> int:
    listening, doors = socket.socket(fileno=LISTEN_FD), Doors()
    listening.settimeout(READ_S)

    def answer(connection: socket.socket) -> None:
        with connection, doors.one(borrowed.peer(connection)) as free:
            if free:
                handle(connection)

    while not doors.idle:
        try:
            connection, _ = listening.accept()
        except TimeoutError:
            continue
        threading.Thread(target=answer, args=(connection,)).start()
    return 0


if __name__ == "__main__":
    sys.exit(main())
