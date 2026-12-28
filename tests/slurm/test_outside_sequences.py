"""The driver and the leak guard through random events, any of them at any moment: slurm holds or requeues the job, the guard
passes, the command ends, the machine, the service or the copy home stops answering and comes back. Whatever the order: one
machine at a time, none left open that the record calls ended, no result reported that is not home, and an end."""

from __future__ import annotations

import random
import signal
from pathlib import Path

import gpu_jobs
import pytest
from outside import book, files, guard
from outside.driver import Driver, End, Spell, Why
from outside.provider import (
    Credit,
    NoPlace,
    NotCopied,
    Phase,
    Status,
    Unreachable,
    Unreadable,
    Work,
)
from test_outside_driver import SITE

#: Looks at a machine, and starts of the job, before everything works again; and the looks after which a job "never ends".
LOOKS_TILL_CALM, STARTS_TILL_CALM, LOOKS_AT_MOST = 600, 40, 4000
#: How likely each is at one look: the command ends; that, or something stops working or works again; slurm stops the job.
ENDS, ENDS_OR_BREAKS, STOPS = 0.08, 0.24, 0.06
STOPPED = 128 + signal.SIGTERM
#: How a batch service answers a push: it has no place, or the answer is lost.
REFUSES, LOSES_ANSWER = 0.2, 0.8


class World:
    """One account at a service, the machines open there, and what works right now."""

    results_while_running, goes_on_alone = True, False

    def __init__(self, seed: int) -> None:
        self.random, self.now, self.looks = random.Random(seed), 1000.0, 0
        self.up = {"ssh": True, "api": True, "copy": True}
        self.open_now: dict[str, Status] = {}
        self.home = self.finished = False
        self.starts = 0

    def shake(self) -> None:
        """Something happens, or nothing."""
        name, draw = next(iter(self.open_now), None), self.random.random()
        if draw < ENDS and name and self.open_now[name].phase is Phase.RUNNING:
            self.open_now[name], self.finished = Status(Phase.ENDED, 0), True
        elif draw < ENDS_OR_BREAKS:
            what = self.random.choice(list(self.up))
            self.up[what] = not self.up[what]

    def calm(self) -> None:
        self.up = dict.fromkeys(self.up, True)
        for name, status in self.open_now.items():
            if status.phase is Phase.RUNNING:
                self.open_now[name], self.finished = Status(Phase.ENDED, 0), True

    def _asked(self) -> None:
        if not self.up["api"]:
            raise Unreadable("the service does not answer")

    def credit(self) -> Credit:
        self._asked()
        return Credit(100.0, "units", len(self.open_now), rate=1.5 * len(self.open_now))

    def attach(self, name: str, accelerator: str) -> Lent | None:
        self._asked()
        return Lent(self, name) if name in self.open_now else None

    def open(self, name: str, accelerator: str) -> Lent:
        self._asked()
        assert not self.open_now, "a second machine beside a live one"
        self.open_now[name] = Status(Phase.UNSTARTED)
        return Lent(self, name)

    def close(self, name: str, accelerator: str) -> None:
        self._asked()
        self.open_now.pop(name, None)


class Lent:
    def __init__(self, world: World, name: str) -> None:
        self.world, self.name = world, name

    def poll(self) -> Status:
        if not self.world.up["ssh"] or self.name not in self.world.open_now:
            raise Unreachable("no route")
        return self.world.open_now[self.name]

    def start(self, work: Work, *, check: str, until: float) -> None:
        self.poll()
        self.world.open_now[self.name] = Status(Phase.RUNNING)
        self.world.starts += 1

    def stop(self, grace_s: float) -> None:
        if self.poll().phase is Phase.RUNNING:
            self.world.open_now[self.name] = Status(Phase.ENDED, STOPPED)

    def fetch(self, work: Work, *, ended: bool, limit_s: float | None = None) -> None:
        status = self.poll()
        if not self.world.up["copy"]:
            raise NotCopied("disk full")
        self.world.home |= ended and status == Status(Phase.ENDED, 0)

    def log(self, offset: int) -> bytes:
        self.poll()
        return b""


class Slurm:
    id = "50"

    def __init__(self, folder: Path) -> None:
        self.folder, self.why, self.parked, self.holds = folder, Why.AGAIN, False, 0

    def next_number(self) -> int:
        return len(self.spells())

    def spells(self) -> list[Spell]:
        return files.spells(self.folder)[1]

    def keep(self, spells: list[Spell]) -> None:
        files.save_spells(self.folder, self.id, spells)

    def rivals(self) -> list:
        return []

    def park(self, until: float, why: str, *, places: int | None = None, left: object = None) -> bool:
        self.parked = True
        return True

    def let_next(self, places: int) -> None:
        pass

    def silent_since(self, now: float) -> float:
        self.silent = getattr(self, "silent", None) or now
        return self.silent

    def answered(self) -> None:
        self.silent = None

    def has_results(self) -> bool:
        return True

    def wish(self) -> str | None:
        return getattr(self, "wanted", None)

    def wish_tried(self) -> None:
        self.wanted = None

    def refusals(self) -> dict[str, float]:
        return getattr(self, "none_free", {})

    def note_refusal(self, kind: str, at: float) -> None:
        self.none_free = {**self.refusals(), kind: at}

    def leave(self, why: str) -> None:
        self.left = why

    def why_stopped(self) -> Why:
        return self.why


class AloneWorld(World):
    """A machine whose run goes on by itself, and gives results while it works: another slurm, a laptop that calls here."""

    goes_on_alone = True


class BatchWorld(World):
    """A service that takes the run whole, queues it, and gives its results only at the end; a push may be refused, or its answer lost."""

    results_while_running, goes_on_alone = False, True
    pushed = 0

    def open(self, name: str, accelerator: str) -> Lent:
        return Whole(self, name)

    def attach(self, name: str, accelerator: str) -> Lent | None:
        self._asked()
        return Whole(self, name) if name in self.open_now else None

    def shake(self) -> None:
        name = next(iter(self.open_now), None)
        if name and self.open_now[name].phase is Phase.QUEUED and self.random.random() < ENDS:
            self.open_now[name] = Status(Phase.RUNNING, began=self.now)
        super().shake()

    def calm(self) -> None:
        for name, status in self.open_now.items():
            if status.phase is Phase.QUEUED:
                self.open_now[name] = Status(Phase.RUNNING, began=self.now)
        super().calm()


class Whole(Lent):
    def poll(self) -> Status:
        if not self.world.up["ssh"]:
            raise Unreachable("no route")
        return self.world.open_now.get(self.name, Status(Phase.UNSTARTED))

    def start(self, work: Work, *, check: str, until: float) -> None:
        self.poll()
        if (draw := self.world.random.random()) < REFUSES:
            raise NoPlace("session count of 2 reached")
        assert not self.world.open_now, "a second run beside a live one"
        self.world.open_now[self.name], self.world.starts = Status(Phase.QUEUED), self.world.starts + 1
        if draw > LOSES_ANSWER:
            raise Unreachable("cut")

    def stop(self, grace_s: float) -> None:
        pytest.fail("nothing is told to stop there, but by an end of the job") if self.poll().phase is Phase.QUEUED else None


@pytest.mark.parametrize("resumes", [True, False])
@pytest.mark.parametrize("service", [World, AloneWorld, BatchWorld])
def test_no_order_of_events_leaks_a_machine_or_reports_a_wrong_end(service: type[World], resumes: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for seed in range(120):
        monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / str(seed)))
        work = Work(id="w", project="p", site="c", command=("x",), accelerators=("T4",), code=tmp_path, files=(), roots=(), names=(), python=(),
                    repo=tmp_path, workdir=".", fetch=(("out", str(tmp_path / "out")),), spend=50.0, resumes=resumes)
        world, slurm = service(seed), Slurm(files.save_work(work).parent)
        code = lives(world, slurm, work)
        last = slurm.spells()[-1]
        said = f"seed {seed}: ends {code}, {[(s.name, str(s.ended), s.exit) for s in slurm.spells()]}"
        assert not world.open_now or last.ended is End.OPEN, said  # still open only where the guard will find it
        assert code != 0 or (world.finished and world.home), said
        assert resumes or world.starts <= 1 + slurm.holds, said  # a restart job runs again only after a pause


def lives(world: World, slurm: Slurm, work: Work) -> int:
    """The job from its first start to its end, through every hold and requeue; its exit code."""
    driver: Driver

    def sleep(seconds: float) -> None:
        world.now, world.looks = world.now + seconds, world.looks + 1
        assert world.looks < LOOKS_AT_MOST, "never ends"
        if world.looks > LOOKS_TILL_CALM:
            return world.calm()
        world.shake()
        if world.random.random() < STOPS:
            slurm.why = world.random.choice([Why.HELD, Why.AGAIN])
            slurm.holds += slurm.why is Why.HELD
            driver.on_signal()
        return None

    waiting = [gpu_jobs.QueuedJob(slurm.id, "cpu", "PENDING", "", "p:resume:x", outside="c")]
    for life in range(200):
        slurm.parked = False
        driver = Driver(work, SITE, world, slurm, book.path_of("c"), clock=lambda: world.now, sleep=sleep, out=lambda _: None)
        code = driver.run()
        if not slurm.parked and code != STOPPED:
            return code
        for _ in range(world.random.randrange(4)):  # it waits in the queue, and the guard comes by
            world.now += SITE.unwatched_s + 1
            world.shake()
            guard.step("c", SITE, world, waiting, clock=lambda: world.now, out=lambda _: None)
        if life > STARTS_TILL_CALM:
            world.calm()
    raise AssertionError("never ends")
