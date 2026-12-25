"""Another slurm (`[remote.NAME]`) as a lender of machines: a run there is one job in that site's own queue, handed in with its own
`submit.py`, so its card, its cores and its people's turns are that slurm's to give.

Nothing of ours waits in somebody else's queue: a machine is only taken while a GPU, or a core for a job without one, is free there and nobody waits, and a job that has
not started soon after it was handed in is taken back. Each run has a folder of its own there; data from inside the project goes once to
the project's folder and is linked from it. Over a link with a limit (`link_max_mb`) results come home at the end of a run only.
"""

from __future__ import annotations

import math
import os
import re
import shlex
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

import gpu_jobs
import remote
import site_config

from outside.provider import (
    Credit,
    NoMachine,
    NotCopied,
    Phase,
    Refused,
    Status,
    Unreachable,
    Unreadable,
    Work,
)
from outside.ssh_machine import SSH_FAILED, SshMachine

#: Below the site's folder there: a folder for each installation and user, for several may share a login, with one for each run by its name.
RUNS = ".placed"
#: The only names whose folder is ever deleted there: those the driver gives (`driver._new_spell`).
OURS = re.compile(r"gj-\d+-\d+", re.ASCII)
#: A run that has not started this long after it was handed in is taken back; looked at this often.
START_WITHIN_S, LOOK_S = 180.0, 5.0
CALL_TIMEOUT_S, COPY_TIMEOUT_S = 60.0, 3600.0
UNIT = "hours"
#: What the shell line of `poll` prints when the job is in the queue there no more and left no code.
GONE = "gone"
#: Beyond the command's own grace, for slurm there to end the job.
STOP_TRAVEL_S = 10.0

#: Run there: deletes from a folder every file and link its input does not name, then the folders that leaves empty.
ONLY_THESE = """import os, sys
names = set(sys.stdin.buffer.read().split(b"\\0"))
top = os.fsencode(sys.argv[1])
for folder, inside, files in os.walk(top, topdown=False):
    links = [name for name in inside if os.path.islink(os.path.join(folder, name))]
    for name in files + links:
        path = os.path.join(folder, name)
        if os.path.relpath(path, top) not in names:
            os.unlink(path)
    if folder != top and os.path.relpath(folder, top) not in names and not os.listdir(folder):
        os.rmdir(folder)
"""


def _names(folder: Path) -> bytes:
    """Everything in a folder here, by its name in it."""
    top = os.fsencode(folder)
    return b"\0".join(os.path.relpath(os.path.join(at, name), top) for at, inside, files in os.walk(top) for name in inside + files)


@dataclass(frozen=True)
class SlurmRun(SshMachine):
    site: site_config.Remote = None  # type: ignore[assignment]  # always given; a default must follow those of the parent
    shared: str = ""  # absolute: the site's folder there, which holds one folder a project
    clock: Callable[[], float] = time.time
    sleep: Callable[[float], None] = time.sleep

    def _slurm(self, line: str, *, timeout: float | None = None) -> str:
        """A line that asks slurm there something, or cancels a job. One that fails says nothing of the run: slurm may be starting again."""
        try:
            return self._there(line, timeout=timeout)
        except Refused as error:
            raise Unreachable(str(error)) from None

    def _there(self, line: str, *, timeout: float | None = None) -> str:
        """A line that needs the site's own setup first."""
        return self._call(remote.there_line(self.site.setup, line), timeout=timeout).decode(errors="replace")

    @property
    def _job_name(self) -> str:
        """Its name there tells whose it is too: another installation may use the same login, and have a job of the same number."""
        return f"{self.name}.{Path(self.root).parent.name}"

    def _send_data(self, work: Work) -> None:
        if not (work.data or work.data_outside or work.carried):
            return
        project = f"{self.shared}/{work.project}"
        self._copy_data(work, project)
        here = {**{name: _names(work.repo / name) for name in work.data}, **{f"{base}/{name}": _names(Path(parent, name)) for base, parent, name in work.carried}}
        for name, standing in here.items():
            target = shlex.quote(f"{self.root}/{name}")
            self._call(f"mkdir -p {target} && cp -alf {shlex.quote(f'{project}/{name}')}/. {target}/", timeout=self.copy_timeout_s)
            # the project's folder there keeps what was deleted here since: this run does not see it
            self._call(f"python3 -c {shlex.quote(ONLY_THESE)} {target}", stdin=standing, timeout=self.copy_timeout_s)

    def start(self, work: Work, *, check: str, until: float) -> None:
        work = work.at(self.root, self.there.data_root)
        if not self._number():  # else handed in by a try whose answer was lost
            self._prepare(work, check)
            state = shlex.quote(self._state)
            self._call(f"rm -f {state}/exit {state}/pid; {self._note_there(work)}")
            self._hand_in(work, until)
        self._handed_in()
        self._await_start()

    def _hand_in(self, work: Work, until: float) -> None:
        state = shlex.quote(self._state)
        self._there(f"cd {shlex.quote(self._inside(work))} && said=$({self._submit_line(work, until)}) || "
                    f"{{ code=$?; [ $code = {SSH_FAILED} ] || rm -f {state}/sent; exit $code; }}; "  # refused: then nothing was handed in
                    f"printf '%s\\n' \"$said\" | tail -n 1 > {state}/job; cat {state}/job", timeout=self.copy_timeout_s)

    def _submit_line(self, work: Work, until: float) -> str:  # `until` is for machines that cost credit: none does here
        """The shell line that hands the job in there and prints its number last."""
        state = shlex.quote(self._state)
        line = shlex.join([*work.asks, *self._submit_words(), "--name", self._job_name, "--", "sh", "-c", f"{{ {self._body(work)}; }} >> {state}/log 2>&1; exit $(cat {state}/exit)"])
        return f"{self.site.submit_command} {remote.chosen_by_its_user(self.site.submit_command)} {line}"

    def _states(self) -> str:
        """The shell line that prints the number and the state of each job there."""
        return "squeue -h -o '%i %T'"

    def _named(self) -> str:
        """... and the number and the name."""
        return "squeue -h -o '%i %j'"

    def _await_start(self) -> None:
        given = self.clock()
        while self._waits():
            if self.clock() - given > START_WITHIN_S:
                raise NoMachine(f"it did not start there within {START_WITHIN_S / 60:.0f} minutes, so it was taken back")
            self.sleep(LOOK_S)

    def _submit_words(self) -> tuple[str, ...]:
        """Further words of that site's `submit.py` for this kind of run."""
        return ()

    def _handed_in(self) -> None:
        """What a kind of run notes there once its job is in the queue."""

    def _waits(self) -> bool:
        """Whether the run has not started, as far as is known: one look without an answer must not leave it in that queue."""
        try:
            return self.poll().phase is Phase.QUEUED
        except Unreachable:
            return True

    def _number(self) -> str:
        """The run's job there, "" when it was not handed in. By its name when the number was lost with the connection."""
        state = shlex.quote(self._state)
        found = self._slurm(f"cat {state}/job 2>/dev/null || {{ [ ! -e {state}/sent ] || {self._named()}; }}").strip()
        if gpu_jobs.JOB_ID.fullmatch(found):
            return found
        number = next((number for number, _, name in (line.partition(" ") for line in found.splitlines()) if name.rpartition(":")[2] == self._job_name), "")
        if number:
            self._call(f"echo {number} > {state}/job")
        return number

    def poll(self) -> Status:
        state = shlex.quote(self._state)
        # the code is looked for again after the queue: the job may end between the two
        said = self._slurm(f"code() {{ cat {state}/exit 2>/dev/null; }}; code && exit; n=$(cat {state}/job 2>/dev/null) || {{ echo {Phase.UNSTARTED}; exit; }}; "
                           f"all=$({self._states()}) || exit; at=$(printf '%s\\n' \"$all\" | awk -v n=\"$n\" '$1 == n {{ print $2 }}'); "
                           f"[ -n \"$at\" ] && echo \"$at\" || code || echo {GONE}").strip()
        if said == Phase.UNSTARTED:
            return Status(Phase.UNSTARTED)
        if said == GONE:
            return Status(Phase.ENDED, why="its job there ended without a word of its own: it was cancelled there, or the machine went down")
        if said.isupper():  # slurm's word for a job it still has, also one that `gpu_jobs.State` does not list (`man squeue`)
            return Status(Phase.QUEUED if said == gpu_jobs.State.PENDING else Phase.RUNNING)
        return Status(Phase.ENDED, int(said) if said.isdigit() else None)

    def fetch(self, work: Work, *, ended: bool, limit_s: float | None = None) -> None:
        if self.there.link_max_mb:
            if not ended:
                return
            self._refuse_too_much(work)
        super().fetch(work, ended=ended, limit_s=limit_s)

    def _refuse_too_much(self, work: Work) -> None:
        state = shlex.quote(self._state)
        for inside, here in work.fetch:
            sizes = self._call(f"cd {shlex.quote(f'{self.root}/{inside}')} 2>/dev/null && find . -type f -cnewer {state}/sent -printf '%s\\n' || true")
            if over := remote.over_link(sum(map(int, sizes.split())), self.there.link_max_mb):
                raise NotCopied(f"{over}. The results stay in {self.there.host}:{self.root}/{inside}: bring them to {here} another way, or raise the limit")

    def stop(self, grace_s: float) -> None:
        self._cancel()
        until = self.clock() + grace_s + STOP_TRAVEL_S
        while self.poll().phase in (Phase.QUEUED, Phase.RUNNING) and self.clock() < until:
            self.sleep(1)

    def _cancel(self) -> None:
        if number := self._number():
            self._slurm(f"scancel {number} || {{ all=$({self._named()}) && ! printf '%s\\n' \"$all\" | grep -q '^{number} '; }}")

    def remove(self) -> None:
        """Take the job out of the queue there, and the run's folder with it."""
        if not OURS.fullmatch(Path(self.root).name):
            raise Refused(f"{self.root} on {self.there.host} is no folder of a run of ours: it is not deleted")
        self.stop(0)
        self._call(f"rm -rf {shlex.quote(self.root)}", timeout=self.copy_timeout_s)


@dataclass(frozen=True)
class OtherSlurm:
    site: site_config.Remote
    whose: str  # this installation and user: whose runs these are
    busy: Callable[[str], str] = lambda _kind: ""  # why no machine of a kind can be had there now, "" when one can (`sites_view`)
    results_while_running: bool = True
    goes_on_alone: bool = True
    machine: Callable[..., SlurmRun] = SlurmRun

    @property
    def _runs(self) -> str:
        return f"{RUNS}/{self.whose}"

    def _run(self, name: str, folder: str) -> SlurmRun:
        there = remote.there_of(self.site)
        return self.machine(name, "", there, f"{folder}/{self._runs}/{name}", CALL_TIMEOUT_S, COPY_TIMEOUT_S, site=self.site, shared=folder)

    def _ask(self, line: str) -> str:
        try:
            return self._run("", "")._call(line).decode(errors="replace").strip()
        except (Unreachable, Refused) as error:
            raise Unreadable(str(error)) from None

    def _folder(self) -> str:
        """The site's folder there, absolute: a command changes into folders of its own."""
        return self._ask(f"mkdir -p {shlex.quote(f'{self.site.root}/{self._runs}')} && cd {shlex.quote(self.site.root)} && pwd")

    def credit(self) -> Credit:
        return Credit(math.inf, UNIT, len(self.names()), free=True)

    def offered(self) -> None:
        return None

    def names(self, ours: Iterable[str] = ()) -> list[str]:
        return [name for name in self._ask(f"ls {shlex.quote(f'{self.site.root}/{self._runs}')} 2>/dev/null || true").split() if OURS.fullmatch(name)]

    def _has(self, name: str) -> bool:
        """Whether a run opened earlier still has its folder. The folder of all runs is never deleted: where that is missing, a disk there is away,
        and nothing is known of the run."""
        runs = shlex.quote(f"{self.site.root}/{self._runs}")
        return OURS.fullmatch(name) is not None and self._ask(f"cd {runs} && {{ [ ! -d {name} ] || echo there; }}") != ""

    def attach(self, name: str, accelerator: str) -> SlurmRun | None:
        return self._run(name, self._folder()) if self._has(name) else None

    def open(self, name: str, accelerator: str) -> SlurmRun:
        if why := self.busy(accelerator):
            raise NoMachine(why)
        run = self._run(name, self._folder())
        self._ask(f"mkdir -p {shlex.quote(run.root)}")
        return run

    def close(self, name: str, accelerator: str) -> None:
        if run := self.attach(name, accelerator):
            try:
                run.remove()
            except Unreachable as error:
                raise Unreadable(str(error)) from None
