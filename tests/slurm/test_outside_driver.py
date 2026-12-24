"""outside/driver.py with a stand-in service, slurm and clock: which machine is open when, what it costs, what comes home."""

from __future__ import annotations

import signal
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import pytest
from outside import book
from outside.driver import Driver, Exit, Rival, Spell, Stopped, Why
from outside.provider import (
    Credit,
    NoMachine,
    NoPlace,
    Phase,
    Refused,
    Status,
    Unreachable,
    Unreadable,
    Work,
)
from site_config import Accelerator, Outside, OutsideKind, Runs

RUNNING, ENDED = Status(Phase.RUNNING), Status(Phase.ENDED, 0)
SITE = Outside(OutsideKind.COLAB, (Accelerator("L4", Runs.CUDA, 12, 52.0, rate=4.0), Accelerator("T4", Runs.CUDA, 2, 12.0, rate=1.0, check="is-t4")),
               poll_every_s=60, sync_every_s=300, session_max_h=12)


class Slurm:
    id = "50"

    def __init__(self) -> None:
        self.saved: list[Spell] = []
        self.others: list[Rival] = []
        self.parked: list[tuple[float, str]] = []
        self.holds, self.why = True, Why.CANCELLED

    def spells(self) -> list[Spell]:
        return list(self.saved)

    def keep(self, spells: list[Spell]) -> None:
        self.saved = spells

    def rivals(self) -> list[Rival]:
        return self.others

    def park(self, until: float, why: str) -> bool:
        self.parked.append((until, why))
        return self.holds

    def why_stopped(self) -> Why:
        return self.why


class Service:
    """Machines by name. `script` says what each look at one gives, the last answer for ever; an exception is raised."""

    results_while_running = True

    def __init__(self, *script: object, left: float = 100.0, refuse: dict[str, Exception] | None = None) -> None:
        self.script, self.left, self.refuse = list(script), left, refuse or {}
        self.open_now: dict[str, str] = {}
        self.seen: list[str] = []
        self.refreshes_at: float | None = None
        self.on_poll: Callable[[], None] = lambda: None
        self.unreadable = False
        self.close_fails = 0

    def credit(self) -> Credit:
        if self.unreadable:
            raise Unreadable("no answer")
        rates = {"L4": 4.5, "T4": 1.5}
        return Credit(self.left, "units", len(self.open_now), refreshes_at=self.refreshes_at, rate=sum(rates[a] for a in self.open_now.values()))

    def names(self) -> list[str]:
        if self.unreadable:
            raise Unreadable("no answer")
        return list(self.open_now)

    def attach(self, name: str, accelerator: str) -> Service | None:
        if self.unreadable:
            raise Unreadable("no answer")
        return self if name in self.open_now else None

    def open(self, name: str, accelerator: str) -> Service:
        self.seen.append(f"open {name} {accelerator}")
        if accelerator in self.refuse:
            raise self.refuse[accelerator]
        self.open_now[name] = accelerator
        return self

    def close(self, name: str, accelerator: str) -> None:
        self.seen.append(f"close {name}")
        if self.close_fails:
            self.close_fails -= 1
            raise Unreadable("no answer")
        self.open_now.pop(name, None)

    def start(self, work: Work, *, check: str, until: float) -> None:
        self.seen.append(f"start check={check} until={until:.0f}")

    def poll(self) -> Status:
        self.on_poll()
        now = self.script.pop(0) if len(self.script) > 1 else self.script[0]
        if isinstance(now, Exception):
            raise now
        return now

    def fetch(self, work: Work, *, ended: bool, limit_s: float | None = None) -> None:
        self.seen.append(f"fetch ended={ended}")

    def log(self, offset: int) -> bytes:
        return b"0123456789"[offset:]

    def stop(self, grace_s: float) -> None:
        self.seen.append("stop")


@pytest.fixture
def drive(tmp_path: Path) -> Callable[..., Driver]:
    def make(service: Service, slurm: Slurm | None = None, **work: object) -> Driver:
        base = Work(id="w", project="p", site="c", command=("true",), accelerators=("T4",), code=tmp_path, files=(), roots=(), names=(),
                    python=("python3",), repo=tmp_path, workdir=".", spend=6.0, resumes=True)
        time = [1000.0]
        said: list[str] = []
        driver = Driver(replace(base, **work), SITE, service, slurm or Slurm(), tmp_path / "book.jsonl", clock=lambda: time[0],
                        sleep=lambda s: time.__setitem__(0, time[0] + s), out=said.append)
        driver.said, driver.time = said, time  # type: ignore[attr-defined]
        return driver
    return make


UNSTARTED = Status(Phase.UNSTARTED)


def test_a_run_from_opening_to_giving_back(drive: Callable[..., Driver], tmp_path: Path) -> None:
    service, slurm = Service(UNSTARTED, *[RUNNING] * 7, Status(Phase.ENDED, 3)), Slurm()
    driver = drive(service, slurm)
    assert driver.run() == 3
    assert service.seen == ["open gj-50-0 T4", "start check=is-t4 until=15400",  # 6 units at the measured 1.5, not the listed 1.0
                            "fetch ended=False", "fetch ended=True", "close gj-50-0"]
    assert "".join(line for line in driver.said if line.isdigit()) == "0123456789"  # each log byte once
    (entry,) = book.read(tmp_path / "book.jsonl").values()
    assert (entry.rate, entry.measured, entry.ended, entry.used) == (1.5, True, "ended 3", pytest.approx(1.5 * 420 / 3600))
    assert service.open_now == {} and slurm.saved[0].ended == "ended 3"


def test_the_next_choice_is_taken_and_no_machine_means_a_held_job_not_a_busy_one(drive: Callable[..., Driver]) -> None:
    service = Service(ENDED, refuse={"L4": NoMachine("503")})
    assert drive(service, accelerators=("L4", "T4")).run() == 0
    assert service.seen[:2] == ["open gj-50-0 L4", "open gj-50-0 T4"]
    for error in (NoMachine("503"), NoPlace("412"), Unreadable("500")):
        slurm, service = Slurm(), Service(ENDED, refuse={"T4": error})
        assert drive(service, slurm).run() == 0
        assert slurm.parked[0][0] == 1000 + SITE.retry_no_machine_s and service.open_now == {}
        assert slurm.saved[-1].ended and service.seen[-1] == "close gj-50-0"  # one lent after its answer was lost is not kept
    slurm.holds = False
    assert drive(service, slurm).run() == Exit.NOT_PARKED


def test_credit_is_kept_for_running_jobs_and_for_those_ahead_and_never_guessed(drive: Callable[..., Driver]) -> None:
    ahead, behind = Rival("a", 49, 6.0, has_machine=False), Rival("b", 51, 6.0, has_machine=False)
    slurm, service = Slurm(), Service(ENDED, left=10.0)
    slurm.others = [behind]
    assert drive(service, slurm).run() == 0 and not slurm.parked  # 10 left: enough for the first of two
    for rival in (ahead, replace(behind, has_machine=True)):
        slurm, service = Slurm(), Service(ENDED, left=10.0)
        slurm.others = [rival]
        assert drive(service, slurm, id="fresh").run() == 0
        assert slurm.parked[0][0] == 1000 + SITE.retry_no_credit_s and service.seen == []
    service.refreshes_at = 99999.0
    drive(service, slurm, id="fresh").run()
    assert slurm.parked[-1][0] == 99999.0
    service.unreadable = True
    drive(service, slurm, id="fresh").run()
    assert "could not be read" in slurm.parked[-1][1] and service.seen == []


def test_lost_is_only_what_the_service_no_longer_lists(drive: Callable[..., Driver]) -> None:
    service = Service(RUNNING, Unreachable("x"), Unreachable("x"), ENDED)
    assert drive(service).run() == 0
    assert [s for s in service.seen if s.startswith("open")] == ["open gj-50-0 T4"]  # silent, but still listed: no second machine
    service = Service(RUNNING, Unreachable("x"), ENDED)
    service.on_poll = lambda: service.open_now.clear() if len(service.script) == 2 else None
    slurm = Slurm()
    assert drive(service, slurm).run() == 0
    assert [s for s in service.seen if s.startswith("open")] == ["open gj-50-0 T4", "open gj-50-1 T4"]
    assert [s.ended for s in slurm.saved] == ["lost", "ended 0"]
    service = Service(Unreachable("x"), ENDED)
    service.names = list  # the service's own tool forgot the name of a machine that is there: still no second one
    assert drive(service, id="unnamed").run() == 0 and sum(s.startswith("open") for s in service.seen) == 1
    for resumes, machines in ((False, 1), (True, SITE.max_lost)):
        service = Service(Unreachable("x"))
        service.on_poll = service.open_now.clear
        assert drive(service, resumes=resumes, spend=None).run() == Exit.LOST
        assert sum(s.startswith("open") for s in service.seen) == machines


def test_a_service_that_stops_answering_neither_fails_a_finished_job_nor_holds_one_for_ever(drive: Callable[..., Driver]) -> None:
    for fails, how in ((2, "ended 0"), (3, "")):  # back at the third try, or left open in the record for the guard
        service, slurm = Service(ENDED), Slurm()
        service.close_fails = fails
        assert drive(service, slurm, id=str(fails)).run() == 0
        assert slurm.saved[-1].ended == how and service.seen.count("close gj-50-0") == 3
    service, slurm = Service(UNSTARTED, Unreachable("x")), Slurm()
    driver = drive(service, slurm, spend=None)
    service.on_poll = lambda: setattr(service, "unreadable", len(service.script) == 1)
    assert driver.run() == 0 and slurm.saved[-1].ended == "lost"  # nothing is there any more once the longest session is over
    assert driver.time[0] - 1000 == pytest.approx(12 * 3600, abs=SITE.poll_every_s + 1) and "could not be read" in slurm.parked[-1][1]


def test_a_machine_that_vanished_before_any_work_started_there_is_no_loss(drive: Callable[..., Driver]) -> None:
    for until, code, opened in ((0.0, 0, 1), (5000.0, Exit.LOST, 0)):
        service, slurm = Service(ENDED), Slurm()
        slurm.saved = [Spell("gj-50-0", "T4", 900.0, until=until)]
        assert drive(service, slurm, resumes=False, id=str(until)).run() == code
        assert sum(s.startswith("open") for s in service.seen) == opened


def test_the_spend_cap_and_the_services_own_limit_end_a_machine(drive: Callable[..., Driver]) -> None:
    def ends_after(hours: float) -> Service:
        service = Service(UNSTARTED, RUNNING)

        def look() -> None:
            if driver.time[0] >= 1000 + hours * 3600:
                service.script = [Status(Phase.ENDED, 124)]

        service.on_poll = look
        return service

    service = ends_after(4)
    driver = drive(service)
    assert driver.run() == Exit.SPENT and service.open_now == {}  # 6 units at 1.5 an hour are 4 hours
    service = ends_after(4)
    driver = drive(service, id="once", resumes=False)
    assert driver.run() == Exit.SPENT  # its allowance ended it, not a lost machine
    service = ends_after(12)
    driver = drive(service, id="long", spend=1000.0, resumes=False)
    service.left = 5000.0
    assert driver.run() == Exit.LOST and service.open_now == {}
    early = Service(UNSTARTED, RUNNING, Status(Phase.ENDED, 124))  # the command's own 124, long before its time was up
    assert drive(early, id="own").run() == 124


def test_a_stop_gives_the_machine_back_only_when_the_job_does_not_come_back(drive: Callable[..., Driver]) -> None:
    def stopped(why: Why, *, live_results: bool = True) -> tuple[Service, Slurm, int]:
        service, slurm = Service(RUNNING), Slurm()
        service.results_while_running, slurm.why = live_results, why
        driver = drive(service, slurm, id=f"{why}{live_results}")
        service.on_poll = lambda: driver.on_signal(signal.SIGTERM) if driver.time[0] > 1100 else None
        return service, slurm, driver.run()

    for why in (Why.CANCELLED, Why.HELD):
        service, slurm, code = stopped(why)
        assert code == 143 and service.seen[-3:] == ["stop", "fetch ended=True", "close gj-50-0"]
    service, slurm, code = stopped(Why.AGAIN)
    assert code == 143 and service.seen[-1] == "fetch ended=False" and service.open_now == {"gj-50-0": "T4"}
    service.script, service.on_poll = [ENDED], lambda: None  # started again after the reboot: the same machine, nothing new
    assert drive(service, slurm).run() == 0
    assert sum(s.startswith("open") for s in service.seen) == 1 and service.open_now == {}
    for why in (Why.AGAIN, Why.HELD):  # results come only at the end there: a pause must not throw the run away
        service, _, _ = stopped(why, live_results=False)
        assert not any(s.startswith(("fetch", "stop", "close")) for s in service.seen)
    assert "close gj-50-0" in stopped(Why.CANCELLED, live_results=False)[0].seen


def test_a_signal_while_a_machine_opens_waits_for_the_answer_and_closes_it(drive: Callable[..., Driver]) -> None:
    service, slurm = Service(RUNNING), Slurm()
    driver = drive(service, slurm)
    real = service.open

    def told_while_opening(name: str, accelerator: str) -> Service:
        driver.on_signal(signal.SIGTERM)  # must not raise here: the service may be lending the machine this moment
        return real(name, accelerator)

    service.open = told_while_opening
    assert driver.run() == 143
    assert "open gj-50-0 T4" in service.seen and service.open_now == {} and slurm.saved[-1].ended == "cancelled"
    with pytest.raises(Stopped):
        drive(service).on_signal(signal.SIGTERM)


def test_a_refused_start_gives_the_machine_back(drive: Callable[..., Driver]) -> None:
    service = Service(UNSTARTED)

    def refuse(*_: object, **__: object) -> None:
        raise Refused("setup failed")

    service.start = refuse
    driver = drive(service)
    assert driver.run() == Exit.REFUSED and service.open_now == {}
    assert any("setup failed" in line for line in driver.said)
