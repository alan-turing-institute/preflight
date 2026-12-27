"""A machine that accepts no logins as a lender: its own worker (`pull_worker.py`) calls here over ssh, takes the work and brings the
results (`outside_door.py` answers it, `spool.py` is the folder between them). Here only that folder is read and written.

The work goes on there by itself, also while the machine cannot be reached: one that sleeps goes on when it wakes.
"""

from __future__ import annotations

import json
import math
import shutil
import time
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

import fetch_record
import remote

from outside import aside, environment, gpu_time, kaggle_run, packed, pull_run, spool
from outside.arrivals import Arrivals
from outside.provider import (
    Credit,
    NoMachine,
    Phase,
    Refused,
    Status,
    Unreachable,
    Unreadable,
    Work,
)
from outside.ssh_machine import LOG_BYTES

UNIT = "hours"
#: What travels with the work: the runner, and what it uses.
TOOLS = (*(Path(module.__file__).resolve() for module in (pull_run, kaggle_run, aside, gpu_time)), remote.IMPORT_CHECK, environment.THERE)
#: Beyond the command's grace: the worker calls every 10 s while it has work, and the last results travel.
STOP_TRAVEL_S = 25.0
LOOK_S = 0.5


@dataclass(frozen=True)
class PullRun:
    name: str
    accelerator: str
    spool: Path
    sync_every_s: float
    clock: Callable[[], float] = time.time
    sleep: Callable[[float], None] = time.sleep
    threads: int = 0  # for the command's arithmetic, where only some of the cores are lent; 0: its own choice
    idle_stop_s: float = 0.0  # its command may leave the GPU unused so long; 0: no such rule (a kind without a GPU)

    @property
    def _folder(self) -> Path:
        return self.spool / self.name

    def start(self, work: Work, *, check: str, until: float) -> None:
        there = spool.worker(self.spool)
        if there is None:
            raise Unreachable(f"what the worker of {work.site} says of itself cannot be read")
        root = Path(there.root, self.name)
        plan = packed.plan_of(work, check=check, limit_s=until - self.clock(), root=root) | {"sync_every_s": self.sync_every_s, "idle_stop_s": self.idle_stop_s}
        if self.threads:  # nothing there holds a job to the cores that are lent; what the command sets itself counts
            plan["command"] = ["env", f"OMP_NUM_THREADS={self.threads}", *plan["command"]]
        beside = self._folder / f"{spool.WORK}.part"
        try:
            packed.pack(work, beside, TOOLS, {pull_run.PLAN: json.dumps(plan)})
            beside.rename(self._folder / spool.WORK)
        except OSError as error:
            beside.unlink(missing_ok=True)
            raise Refused(f"the code and data could not be packed: {error}") from None

    def _outcome(self) -> dict[str, object] | None:
        try:
            return json.loads((self._folder / spool.OUTCOME).read_text(encoding="utf-8"))
        except FileNotFoundError:
            return None
        except (OSError, ValueError) as error:
            raise Unreachable(f"how {self.name} ended cannot be read: {error}") from None

    def poll(self) -> Status:
        if not self._folder.is_dir():
            raise Unreachable(f"{self.name} is not in {self.spool}")
        waits, taken = (self._folder / spool.WORK).exists(), self._folder / spool.TAKEN  # in this order: the door makes the second, then deletes the first
        began = taken.stat().st_mtime if taken.exists() else None
        if (end := self._outcome()) is not None:
            why = "it was told to stop before this start of the job" if end.get("stopped") else str(end.get("why", ""))
            return Status(Phase.ENDED, end.get("exit"), idle=bool(end.get("idle")), time_up=bool(end.get("time_up")), began=began, over=end.get("over"),
                          refused=str(end.get("refused", "")), unbegun=True, why=why)
        if began is None and not waits:
            return Status(Phase.UNSTARTED)
        return Status(Phase.QUEUED if began is None else Phase.RUNNING, began=began, away=spool.away(self.spool, self.clock()))

    def log(self, offset: int) -> bytes:
        try:
            with (self._folder / spool.LOG).open("rb") as log:
                log.seek(offset)
                return log.read(LOG_BYTES)
        except FileNotFoundError:
            return b""

    def fetch(self, work: Work, *, ended: bool, limit_s: float | None = None) -> None:
        """Whatever has come, the oldest first: a newer pack may hold a file again. `limit_s` is not needed, for all of it is here."""
        come = sorted((*map(int, found.groups()), path) for path in self._folder.glob("results-*.tar") if (found := spool.RESULTS.fullmatch(path.name)))
        for _, number, path in come:
            if number < len(work.fetch):
                packed.bring(Path(work.fetch[number][1]), path.stat().st_size, lambda _, path=path: path, Arrivals.of(work))
            path.unlink()
        if ended and self._outcome() is None and (self._folder / spool.TAKEN).exists():
            raise Unreachable(f"the last results are still on {self.name}")

    def stop(self, grace_s: float) -> None:
        """The machine hears it at its next call; one that is away hears it when it is back."""
        (self._folder / spool.STOP).write_text(f"{grace_s:g}", encoding="ascii")
        until = self.clock() + grace_s + STOP_TRAVEL_S
        while self.clock() < until and self._outcome() is None and not spool.away(self.spool, self.clock()):
            self.sleep(LOOK_S)


@dataclass(frozen=True)
class Pull:
    spool: Path
    sync_every_s: float
    results_while_running: bool = True
    goes_on_alone: bool = True
    clock: Callable[[], float] = time.time
    idle_stop_s: float = 900.0
    lent_cores: Mapping[str, int] = MappingProxyType({})  # of each kind there without a GPU

    def credit(self) -> Credit:
        if spool.worker(self.spool) is None:
            raise Unreadable("its worker has never called: install it on that machine (`gpujobs-pool worker`, README section 7)")
        why = spool.away(self.spool, self.clock())
        return Credit(math.inf, UNIT, len(self.names()), free=True, note=f"takes no work now: {why}" if why else "ready")

    def offered(self) -> None:
        return None

    def names(self, ours: Iterable[str] = ()) -> list[str]:
        return [path.name for path in spool.runs(self.spool)]

    def _run(self, name: str, accelerator: str) -> PullRun:
        return PullRun(name, accelerator, self.spool, self.sync_every_s, self.clock,
                       idle_stop_s=0.0 if accelerator in self.lent_cores else self.idle_stop_s, threads=self.lent_cores.get(accelerator, 0))

    def attach(self, name: str, accelerator: str) -> PullRun | None:
        return self._run(name, accelerator) if (self.spool / name).is_dir() else None

    def open(self, name: str, accelerator: str) -> PullRun:
        if why := spool.away(self.spool, self.clock()):
            raise NoMachine(why)
        (self.spool / name).mkdir(mode=fetch_record.PRIVATE_DIR, exist_ok=True)
        return self._run(name, accelerator)

    def close(self, name: str, accelerator: str) -> None:
        """The worker stops and deletes there what has no folder here any more."""
        try:
            shutil.rmtree(self.spool / name)
        except FileNotFoundError:
            return
        except OSError as error:
            raise Unreadable(f"the folder of {name} could not be deleted: {error}") from None
