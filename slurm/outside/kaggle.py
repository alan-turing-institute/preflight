"""Kaggle as a lender: a private run with a private dataset is the machine. `kaggle_tool.py`, run with the Python of Kaggle's own command,
asks and answers; `kaggle_run.py` is what runs there.

A run is pushed whole. It then goes on by itself, ends by itself within the time it was given, and its files can be fetched only once it has
ended; its log can be read all the time. Kaggle counts GPU hours, TPU hours and runs on the processor alone each for themselves, so an
`[outside.NAME]` table names machines of one of these kinds.
"""

from __future__ import annotations

import base64
import binascii
import contextlib
import json
import math
import os
import shutil
import tarfile
import tempfile
import time
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path

import remote
from site_config import Accelerator, Runs

from outside import kaggle_run
from outside.own_tool import OwnTool
from outside.provider import (
    Credit,
    NotCopied,
    Phase,
    Refused,
    Status,
    Unreachable,
    Unreadable,
    Work,
)
from outside.ssh_machine import GPU_USE, TIME_UP_GRACE_S, WARDEN

RUN_SCRIPT = Path(kaggle_run.__file__).resolve()
UNIT = "hours"
#: Which hours a machine uses, by what it runs; `kaggle_tool.py credit` knows them by these words.
HOURS = {Runs.CUDA: "gpu", Runs.XLA: "tpu", Runs.CPU: "none"}
#: Kaggle's own limit for a run is this much later than ours, for a command that is slow to end and for saving its results.
SAVE_S = 480
#: `warden.py` only stops an idle command there: the run ends by itself, so nobody has to give it back.
NEVER_S = 10**7
#: How much of the log holds its first line, and what is not worth looking for again.
HEAD = 200
PARTS = ".gpujobs-partial"
PHASES = {"none": Phase.UNSTARTED, "waits": Phase.QUEUED, "runs": Phase.RUNNING}
#: Kaggle's word for a run whose script came to its end: it has then written its outcome, which may show a little later.
COMPLETE = "COMPLETE"
#: ... and for one that was stopped at its page there. What is not an end of these two is Kaggle's own doing.
STOPPED = "CANCEL_ACKNOWLEDGED"
#: How long the files of a run that has ended may take to show, before it counts as one that wrote none.
SHOW_S = 600
#: Room for a pack and what is in it.
COPIES = 2


@contextlib.contextmanager
def _of_a_machine() -> Iterator[None]:
    """What asks for one run says `Unreachable`: `Unreadable` is the provider's word."""
    try:
        yield
    except Unreadable as error:
        raise Unreachable(str(error)) from None


def pack(work: Work, target: Path) -> None:
    """Everything the run needs in one file. It keeps its name there: a `.tar` or `.zip` Kaggle would unpack by itself, links and all."""
    project, data = Path(kaggle_run.PROJECT), Path(kaggle_run.DATA)
    with tarfile.open(target, "w") as made:
        for name in work.files:
            made.add(work.code / name, project / name)
        for name in work.data:
            made.add(work.repo / name, project / name)
        for parent, name in work.data_outside:
            made.add(Path(parent, name), data / name)
        for inside, here in work.fetch if work.resumes else ():
            if Path(here).is_dir():
                made.add(here, project / inside, filter=lambda entry: None if PARTS in Path(entry.name).parts else entry)
        for tool in (WARDEN, remote.IMPORT_CHECK):
            made.add(tool, Path(kaggle_run.TOOLS) / tool.name)


def plan_of(work: Work, *, check: str, limit_s: float, use: str, idle_s: float) -> dict[str, object]:
    """What `kaggle_run.main` is given: the shell lines that must succeed first, each with its folder in the project, then the command."""
    to_root = os.path.relpath(".", work.workdir)
    shipped = remote.Plan(work.code, list(work.files), [], [], list(work.roots), list(work.names))
    imports = f"{remote.import_check_line(shipped, list(work.python), to_root)} < {kaggle_run.ROOT / kaggle_run.TOOLS / remote.IMPORT_CHECK.name}"
    steps = [("the set-up (--setup)", work.setup, "."), ("the check of the machine", check, "."), ("the import check", imports, work.workdir)]
    env = ["env", f"{work.data_env}={kaggle_run.ROOT / kaggle_run.DATA}"] if work.data_env else []
    return {
        "limit_s": limit_s, "grace_s": TIME_UP_GRACE_S, "workdir": work.workdir, "steps": [step for step in steps if step[1]],
        "command": [*env, *work.command], "results": [inside for inside, _ in work.fetch],
        "warden": {"ends_in_s": NEVER_S, "copy_s": NEVER_S, "start_s": NEVER_S, "unseen_s": NEVER_S, "idle_s": idle_s if use else 0, "use": use,
                   "give_back": "true"}}


def script_of(plan: dict[str, object]) -> str:
    """The text of the run. The limits stand in it, not in the dataset, so a push that is tried again needs no second upload."""
    return f"{RUN_SCRIPT.read_text(encoding='utf-8')}\n\nmain(json.loads({json.dumps(plan)!r}))\n"


@dataclass
class KaggleRun:
    name: str
    accelerator: str
    ask: Callable[..., dict[str, object]]
    copy_timeout_s: float
    use: str = ""  # a shell line that prints how busy each accelerator is there; "": not known
    idle_stop_s: float = 0.0
    clock: Callable[[], float] = time.time
    _began: float | None = field(default=None, init=False)
    _bare_since: float | None = field(default=None, init=False)  # when it was first seen ended without an outcome

    def start(self, work: Work, *, check: str, until: float) -> None:
        plan = plan_of(work, check=check, limit_s=until - self.clock(), use=self.use, idle_s=self.idle_stop_s)
        with _of_a_machine(), tempfile.TemporaryDirectory(dir=work.code.parent, prefix="to-kaggle-") as folder:  # beside the frozen code: on a disk with room
            there = self.ask("find", self.name)
            if there["run"]:
                return  # pushed by a try whose answer was lost
            if not there["data"]:
                data = Path(folder, "data")
                data.mkdir()
                try:
                    pack(work, data / kaggle_run.PACK)
                except OSError as error:
                    raise Refused(f"the code and data could not be packed: {error}") from None
                self.ask("upload", self.name, str(data), timeout=self.copy_timeout_s)
            script = Path(folder, "run.py")
            script.write_text(script_of(plan), encoding="utf-8")
            self.ask("push", self.name, self.accelerator, f"{plan['limit_s'] + SAVE_S:.0f}", str(script))

    def poll(self) -> Status:
        with _of_a_machine():
            found = self.ask("state", self.name)
            phase = PHASES.get(str(found.get("phase")), Phase.ENDED)
            if phase is Phase.RUNNING and self._began is None:
                self._began = self._first_line()
        if phase is not Phase.ENDED:
            return Status(phase, began=self._began if phase is Phase.RUNNING else None)
        outcome, word = found.get("outcome"), found.get("word")
        if outcome is None and word == STOPPED:
            return Status(phase, began=self._began, refused="the run was stopped at its page on Kaggle, and what it wrote is lost")
        if outcome is None:
            self._bare_since = self._bare_since or self.clock()
            if word == COMPLETE and self.clock() - self._bare_since < SHOW_S:
                raise Unreachable(f"{self.name} has ended, but its files do not show yet")
            return Status(phase, began=self._began, why=f"Kaggle ended the run ({word}, {found.get('why') or 'no reason given'}); what it wrote is lost")
        return Status(phase, outcome.get("exit"), idle=bool(outcome.get("idle")), time_up=bool(outcome.get("time_up")), began=outcome["began"],
                      over=outcome["over"], refused=str(outcome.get("refused", "")))

    def _first_line(self) -> float | None:
        """When the run began, None while its log does not say or cannot be read: the run is at work all the same."""
        with contextlib.suppress(ValueError, Unreachable):
            first = self.log(0)[:HEAD].decode(errors="replace").partition("\n")[0]
            return float(first.removeprefix(kaggle_run.BEGAN)) if first.startswith(kaggle_run.BEGAN) else None
        return None

    def log(self, offset: int) -> bytes:
        with _of_a_machine():
            try:
                return base64.b64decode(str(self.ask("log", self.name, str(offset))["log"]))
            except (KeyError, binascii.Error):
                raise Unreachable(f"the log of {self.name} is not readable") from None

    def fetch(self, work: Work, *, ended: bool, limit_s: float | None = None) -> None:
        if not ended:
            return
        with _of_a_machine():
            sizes = (self.ask("state", self.name).get("outcome") or {}).get("sizes") or []
            for number, (size, (_, here)) in enumerate(zip(sizes, work.fetch, strict=False)):
                if size:
                    self._bring(f"results-{number}.tar", size, Path(here), limit_s or self.copy_timeout_s)

    def _bring(self, file: str, size: int, here: Path, limit_s: float) -> None:
        """One pack of results: unpacked beside, on the same disk, then each file is put in its place whole."""
        parts = here / PARTS
        try:
            here.mkdir(parents=True, exist_ok=True)
            shutil.rmtree(parts, ignore_errors=True)
            if (free := shutil.disk_usage(here).free) < COPIES * size:
                raise NotCopied(f"{here} has {free / kaggle_run.GB:.1f} GB free, and the results need {COPIES * size / kaggle_run.GB:.1f} while they are unpacked")
            parts.mkdir()
            if not self.ask("bring", self.name, file, str(parts), timeout=limit_s).get("there"):
                raise Unreachable(f"{file} of {self.name} does not show yet")
            with tarfile.open(parts / file) as made:
                plain = [entry for entry in made if entry.isreg()]
                made.extractall(parts / "new", plain, filter="data")
            for entry in plain:
                target = here / entry.name
                target.parent.mkdir(parents=True, exist_ok=True)
                os.replace(parts / "new" / entry.name, target)
        except (OSError, tarfile.TarError) as error:
            raise NotCopied(f"the results could not be put into {here}: {error}") from None
        finally:
            shutil.rmtree(parts, ignore_errors=True)

    def stop(self, grace_s: float) -> None:
        """There is no way to: a run that is given up is deleted (`Kaggle.close`), another goes on to its own end."""


@dataclass(frozen=True)
class Kaggle(OwnTool):
    SERVICE, HELPER, INSTALL, SIGN_IN = "Kaggle", Path(__file__).resolve().parent / "kaggle_tool.py", "Kaggle's own command", ("auth", "login")

    hours: str = HOURS[Runs.CUDA]
    copy_timeout_s: float = 3600.0
    idle_stop_s: float = 900.0
    results_while_running: bool = False

    @staticmethod
    def hours_of(accelerators: Iterable[Accelerator]) -> str:
        kinds = {HOURS.get(kind.runs, "") for kind in accelerators}
        if len(kinds) != 1 or "" in kinds:
            raise Refused("Kaggle counts GPU hours, TPU hours and runs on the processor alone each for themselves: give each kind an [outside.NAME] "
                          "table of its own, with accelerators that run cuda, xla or cpu")
        return kinds.pop()

    def credit(self) -> Credit:
        answer = self._ask("credit", self.hours)
        try:
            left, refreshes_at = answer["left"], answer["refreshes_at"]
            return Credit(math.inf if left is None else float(left), UNIT, int(answer["open"]), refreshes_at=refreshes_at and float(refreshes_at), free=True)
        except (KeyError, TypeError, ValueError):
            raise Unreadable(f"what Kaggle says is left is not readable: {answer}") from None

    def offered(self) -> None:
        return None  # it does not say

    def names(self, ours: Iterable[str] = ()) -> list[str]:
        """Only runs of this layer: one started in a browser ends by itself, and Kaggle counts its hours."""
        return [str(name) for name in self._ask("names")["names"]]

    def _run(self, name: str, accelerator: str) -> KaggleRun:
        return KaggleRun(name, accelerator, self._ask, self.copy_timeout_s, GPU_USE if self.hours == HOURS[Runs.CUDA] else "", self.idle_stop_s)

    def attach(self, name: str, accelerator: str) -> KaggleRun | None:
        """Also for a dataset whose run was never pushed: the start goes on from it."""
        return self._run(name, accelerator) if any(self._ask("find", name).values()) else None

    def open(self, name: str, accelerator: str) -> KaggleRun:
        return self._run(name, accelerator)

    def close(self, name: str, accelerator: str) -> None:
        self._ask("close", name)
