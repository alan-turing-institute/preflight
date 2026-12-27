"""What the driver needs from a service that lends machines: one class per `OutsideKind`, no branch on a service's name.

A service lends a machine (`open`), the driver starts the work on it (`Machine.start`), looks at it now and then (`poll`,
`fetch`) and gives it back (`close`). A service that runs work as one batch fits as well: its `open` only gives
out the name, its `start` pushes the run, which may wait in the service's own queue, and its `fetch` brings nothing until the run has ended.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass, replace
from enum import StrEnum
from pathlib import Path
from typing import Protocol

import open_files

#: What the credit of an account is counted in that was never asked for its balance.
UNIT = "units"
#: What stands in a job's command for the project's folder on the machine, and for its folder of data from outside the project.
PROJECT, DATA = "@PROJECT@", "@DATA@"


class Unreadable(Exception):
    """The service did not say what is left, or which machines are open: nothing is opened on a guess."""


class SignedOut(Unreadable):
    """The account's own user has to sign in to the service again."""


class Unreachable(Exception):
    """The machine did not answer; whether it still exists is for its provider to say (`names`)."""


class Unsettled(Unreachable):
    """The run has ended, and what tells how is not all there yet: it is asked again soon, and settled one way or the other after a few minutes."""


class NotCopied(Exception):
    """The machine answers, but files did not come home (a full disk here, a file that cannot be written); names the reason."""


class NoMachine(Exception):
    """No such machine is free there now; asking again at once does not help. Out of `Provider.open`, or out of `Machine.start`."""


class NoPlace(Exception):
    """The account has as many machines open as the service allows. Out of either, too."""


class Refused(Exception):
    """The service or the machine cannot run this work, now or later; the message names the remedy."""


@dataclass(frozen=True)
class Credit:
    left: float  # infinite: there is no limit
    unit: str  # "units", "hours"
    open_machines: int
    rate: float | None = None  # what all open machines of the account use an hour now, if the service says so
    refreshes_at: float | None = None  # when the service fills it up again, if it says so
    free: bool = False  # the service gives it for nothing
    note: str = ""  # what else a reader should know of it now

    @property
    def said(self) -> str:
        """What is left, for a reader."""
        return ("no limit" if math.isinf(self.left) else f"{self.left:.2f} {self.unit} left") + (f", {self.note}" if self.note else "")


class Phase(StrEnum):
    UNSTARTED = "unstarted"  # the machine is there, but no command was started on it (a start cut short)
    QUEUED = "queued"  # the service has the work and starts it when it can: nothing is used yet, and none of the work's time is
    RUNNING = "running"
    ENDED = "ended"  # the command ended; `Status.exit` is its own code


@dataclass(frozen=True)
class Status:
    phase: Phase
    exit: int | None = None
    idle: bool = False  # it was stopped there because it left the accelerator unused
    time_up: bool = False  # it was stopped there because its time was up; False also where only the code can tell
    began: float | None = None  # when the service started it, if that was later than `Machine.start`; epoch seconds
    over: float | None = None  # when it ended, if the service says so: it may be asked long after
    refused: str = ""  # why the work could not be run there, where only the service could tell; the command did not end by itself then
    unbegun: bool = False  # with `refused`: it is certain that the command never started
    why: str = ""  # what the service says of an end the command did not make itself
    away: str = ""  # why the machine is out of reach for a while; the work waits or goes on there, and nobody has to watch it


@dataclass(frozen=True)
class Work:
    """One submission, frozen when it was queued (saved as JSON beside its batch script)."""

    id: str  # unique for ever, unlike a job number: the account book's name for it
    project: str
    site: str
    command: tuple[str, ...]
    accelerators: tuple[str, ...]  # acceptable ones, the preferred first
    code: Path  # the snapshot of the import closure, taken at submission
    files: tuple[str, ...]  # its files, relative to `code`
    roots: tuple[str, ...]  # its import roots, relative to `code`, in the order Python meets them
    names: tuple[str, ...]  # the top-level names it must load from there, not from the machine's own packages
    python: tuple[str, ...]  # the words that start the command's Python, for the import check
    repo: Path  # the checkout: `data` inside it, and where `fetch` lands
    workdir: str  # relative to `repo`: where the command runs
    data: tuple[str, ...] = ()  # folders inside `repo`
    data_outside: tuple[tuple[str, str], ...] = ()  # (parent here, name) of folders outside it
    data_env: str = ""  # variable that tells the command where `data_outside` landed
    fetch: tuple[tuple[str, str], ...] = ()  # (folder relative to `repo`, absolute folder here)
    setup: str = ""  # a shell line run once on a fresh machine, in the project folder
    environment: str = ""  # what `environment_there.py` builds there before the job starts (`environment.Recipe.text`)
    spend: float | None = None  # the most it may use, in the service's unit; None: no cap
    resumes: bool = False  # running the command again goes on from the results brought home
    machine_file: str = ""  # the user's own file `site` stands in (`machines.py`); "": the site file
    check: str = ""  # the job's own `--check`, run there in the command's folder before it starts; "": it was run here
    asks: tuple[str, ...] = ()  # for a machine behind another slurm: the options of that site's own `submit.py`
    leaves_free: int = 0  # of the places the account has, so many are kept for others
    carried: tuple[tuple[str, str, str], ...] = ()  # further folders it only reads (`carried.py`): (folder of the project there, parent here, name below both)
    placed: bool = False  # it may also run elsewhere (`placement`): what this machine cannot do sends the job back to the line, and does not end it
    guest: bool = False  # its project is not one that machine takes as its own: nothing of the run may stay there

    def at(self, project: str, data: str) -> Work:
        """The work as this machine runs it: `PROJECT` and `DATA` are these folders, and as many files may be open as the machine allows."""
        def words(given: tuple[str, ...]) -> tuple[str, ...]:
            return tuple(word.replace(PROJECT, project).replace(DATA, data) for word in given)

        return replace(self, command=(*open_files.UNDER, *words(self.command)), python=words(self.python), asks=words(self.asks),
                       check=open_files.LINE + words((self.check,))[0] if self.check else "")

    def made_first(self) -> list[str]:
        """The folders below the project that stand before the command starts, as they do here: a result folder, or the one it is made in."""
        return [inside if Path(here).is_dir() else str(Path(inside).parent) for inside, here in self.fetch]


class Machine(Protocol):
    name: str
    accelerator: str

    def start(self, work: Work, *, check: str, until: float) -> None:
        """Send the code, the data and what earlier machines produced, set it up, see that `check` succeeds, and start the
        command detached. It is stopped there at `until` (epoch seconds), whether or not anyone here still watches."""

    def poll(self) -> Status: ...

    def fetch(self, work: Work, *, ended: bool, limit_s: float | None = None) -> None:
        """Bring home what the command wrote, never what was sent there; safe to repeat. While the command still runs, a file it is writing is left for the
        next time, so a half-written checkpoint never replaces a whole one."""

    def log(self, offset: int) -> bytes:
        """What the command printed from this byte on, a few MB at most; the caller asks again for the rest."""

    def stop(self, grace_s: float) -> None:
        """Ask the command to end (SIGTERM), and end it after `grace_s`."""


class Provider(Protocol):
    results_while_running: bool  # False: `fetch` brings nothing before the command has ended
    goes_on_alone: bool  # a run costs nothing once it has ended, and ends by itself; its results stay there. So nobody watches it: the job holds itself between two looks and keeps no core here

    def credit(self) -> Credit: ...

    def offered(self) -> frozenset[str] | None:
        """The kinds of machine this account may open, None when the service does not say."""

    def names(self, ours: Iterable[str] = ()) -> list[str]:
        """Every open machine of the account by its name, "" for one opened elsewhere. `ours`: names given out before, by which
        the service may know one whose opening was cut short."""

    def attach(self, name: str, accelerator: str) -> Machine | None:
        """The machine opened earlier under this name, None when it is gone."""

    def open(self, name: str, accelerator: str) -> Machine: ...

    def close(self, name: str, accelerator: str) -> None:
        """Give the machine back, even one whose opening was cut short; one already gone is no error."""
