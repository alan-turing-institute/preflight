"""outside/driver.py with a stand-in service, slurm and clock: which machine is open when, what it costs, what comes home."""

from __future__ import annotations

import dataclasses
import signal
from collections.abc import Callable
from dataclasses import replace
from datetime import datetime
from pathlib import Path

import gpu_jobs
import pytest
from outside import book
from outside.driver import (
    SESSION_MARGIN_S,
    Driver,
    End,
    Exit,
    Rival,
    Spell,
    Stopped,
    Why,
    reading,
)
from outside.provider import (
    Credit,
    NoMachine,
    NoPlace,
    NotCopied,
    Phase,
    Refused,
    Status,
    Unreachable,
    Unreadable,
    Unsettled,
    Work,
)
from site_config import Accelerator, Outside, OutsideKind, Runs

RUNNING, ENDED = Status(Phase.RUNNING), Status(Phase.ENDED, 0)
SITE = Outside(OutsideKind.COLAB, (Accelerator("L4", Runs.CUDA, 12, 52.0, rate=4.0), Accelerator("T4", Runs.CUDA, 2, 12.0, rate=1.25, check="is-t4")),
               poll_every_s=60, sync_every_s=300, session_max_h=12, max_open=2, spend_required=False)


class Slurm:
    id = "50"

    def __init__(self) -> None:
        self.saved: list[Spell] = []
        self.others: list[Rival] = []
        self.parked: list[tuple[float, str]] = []
        self.holds, self.why = True, Why.CANCELLED

    def next_number(self) -> int:
        return len(self.spells())

    def spells(self) -> list[Spell]:
        return list(self.saved)

    def keep(self, spells: list[Spell]) -> None:
        self.saved = spells

    def rivals(self) -> list[Rival]:
        return self.others

    def park(self, until: float, why: str, *, places: int | None = None, left: object = None) -> bool:
        self.parked.append((until, why))
        self.places, self.alone = places, left
        return self.holds

    def let_next(self, places: int) -> None:
        self.told = getattr(self, "told", 0) + 1

    def silent_since(self, now: float) -> float:
        self.silent = getattr(self, "silent", None) or now
        return self.silent

    def answered(self) -> None:
        self.silent = None

    def has_results(self) -> bool:
        return getattr(self, "home", True)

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


class Service:
    """Machines by name. `script` says what each look at one gives, the last answer for ever; an exception is raised."""

    results_while_running, goes_on_alone = True, False

    def __init__(self, *script: object, left: float = 100.0, refuse: dict[str, Exception] | None = None) -> None:
        self.script, self.left, self.refuse = list(script), left, refuse or {}
        self.open_now: dict[str, str] = {}
        self.seen: list[str] = []
        self.refreshes_at: float | None = None
        self.on_poll: Callable[[], None] = lambda: None
        self.unreadable = False
        self.close_fails = 0
        self.copies: list[Exception] = []  # what the next copies home raise; the last one for ever

    def credit(self) -> Credit:
        if self.unreadable:
            raise Unreadable("no answer")
        rates = {"L4": 4.5, "T4": 1.5}
        return Credit(self.left, "units", len(self.open_now), refreshes_at=self.refreshes_at, rate=sum(rates[a] for a in self.open_now.values()))

    def offered(self) -> None:
        return None

    def names(self, ours: object = ()) -> list[str]:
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
        self.limit_s = limit_s
        if self.copies:
            raise self.copies.pop(0) if len(self.copies) > 1 else self.copies[0]

    def log(self, offset: int) -> bytes:
        return b"0123456789"[offset:offset + 4]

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
    assert (entry.rate, entry.measured, entry.ended, entry.used) == (1.5, True, "done", pytest.approx(1.5 * 420 / 3600))
    assert service.open_now == {} and (slurm.saved[0].ended, slurm.saved[0].exit) == (End.DONE, 3)


def test_the_next_choice_is_taken_and_no_machine_means_a_held_job_not_a_busy_one(drive: Callable[..., Driver]) -> None:
    service = Service(ENDED, refuse={"L4": NoMachine("503")})
    assert drive(service, accelerators=("L4", "T4")).run() == 0
    # the first is given up by name before the next is asked for: "none free" may hide one that was lent
    assert service.seen[:3] == ["open gj-50-0 L4", "close gj-50-0", "open gj-50-0 T4"]
    slurm, service = Slurm(), Service(ENDED, refuse={"L4": NoMachine("503")})
    service.close_fails = 1
    assert drive(service, slurm, accelerators=("L4", "T4")).run() == 0 and slurm.parked and "open gj-50-0 T4" not in service.seen
    for error in (NoMachine("503"), NoPlace("412"), Unreadable("500")):
        slurm, service = Slurm(), Service(ENDED, refuse={"T4": error})
        assert drive(service, slurm).run() == 0
        assert slurm.parked[0][0] == 1000 + SITE.retry_no_machine_s and service.open_now == {}
        assert slurm.places is None  # none of ours is open: one counted free here would wake it at once, and it asks again, without end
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


def test_a_job_without_a_spend_uses_credit_only_until_it_renews(drive: Callable[..., Driver]) -> None:
    eve = datetime(2026, 12, 29, 20).timestamp()  # this machine's own day
    for hour, slurm, seen in ((eve, Slurm(), ["open", "start"]), (eve + 5 * 3600, Slurm(), [])):
        service = Service(UNSTARTED, RUNNING, ENDED)
        driver = drive(service, slurm, spend=None)
        driver.site, driver.time[0] = replace(SITE, spend_required=True, renews_day=30, use_up_days=7), hour
        assert driver.run() == 0
        assert [line.split()[0] for line in service.seen][:2] == seen and bool(slurm.parked) is not bool(seen)
        if seen:
            assert service.seen[1].endswith(f"until={int(eve + 4 * 3600)}")  # midnight, not the 12 hours of the service
        else:
            assert "names no --spend" in slurm.parked[0][1]


def test_lost_is_only_what_the_service_no_longer_lists(drive: Callable[..., Driver]) -> None:
    service = Service(RUNNING, Unreachable("x"), Unreachable("x"), ENDED)
    assert drive(service).run() == 0
    assert [s for s in service.seen if s.startswith("open")] == ["open gj-50-0 T4"]  # silent, but still listed: no second machine
    service = Service(RUNNING, Unreachable("x"), ENDED)
    service.on_poll = lambda: service.open_now.clear() if len(service.script) == 2 else None
    slurm = Slurm()
    assert drive(service, slurm).run() == 0
    assert [s for s in service.seen if s.startswith("open")] == ["open gj-50-0 T4", "open gj-50-1 T4"]
    assert [s.ended for s in slurm.saved] == ["lost", "done"]
    service = Service(Unreachable("x"), ENDED)
    service.names = list  # the service's own tool forgot the name of a machine that is there: still no second one
    assert drive(service, id="unnamed").run() == 0 and sum(s.startswith("open") for s in service.seen) == 1
    for resumes, machines in ((False, 1), (True, SITE.max_lost)):
        service = Service(Unreachable("x"))
        service.on_poll = service.open_now.clear
        assert drive(service, resumes=resumes, spend=None).run() == Exit.LOST
        assert sum(s.startswith("open") for s in service.seen) == machines


def test_a_service_that_stops_answering_neither_fails_a_finished_job_nor_holds_one_for_ever(drive: Callable[..., Driver]) -> None:
    for fails, how in ((2, "done"), (3, "")):  # back at the third try, or left open in the record for the guard
        service, slurm = Service(ENDED), Slurm()
        service.close_fails = fails
        assert drive(service, slurm, id=str(fails)).run() == 0
        assert slurm.saved[-1].ended == how and service.seen.count("close gj-50-0") == 3
    service, slurm = Service(UNSTARTED, Unreachable("x")), Slurm()
    driver = drive(service, slurm, spend=None)
    service.on_poll = lambda: setattr(service, "unreadable", len(service.script) == 1)
    assert driver.run() == 0 and slurm.saved[-1].ended == "lost"  # nothing is there any more once the longest session is over
    assert driver.time[0] - 1000 == pytest.approx(12 * 3600, abs=SITE.poll_every_s + 1) and "could not be read" in slurm.parked[-1][1]


def test_results_that_cannot_be_copied_cost_no_more_than_the_spend_and_are_named(drive: Callable[..., Driver], tmp_path: Path) -> None:
    service, slurm = Service(UNSTARTED, RUNNING, ENDED), Slurm()
    service.copies = [NotCopied("disk full")]
    service.attach = lambda *_: pytest.fail("a machine that answers need not be looked for")
    driver = drive(service, slurm)
    booked: list[float] = []
    service.on_poll = lambda: booked.append(book.used_by(book.read(tmp_path / "book.jsonl").values(), "w"))
    assert driver.run() == Exit.NOT_HOME and service.open_now == {}
    assert driver.time[0] - 1000 == pytest.approx(4 * 3600 + 600, abs=2 * SITE.poll_every_s)  # 6 units at 1.5 an hour, and ten minutes
    assert len(set(booked)) > 40 and sum("disk full" in line for line in driver.said) == 2  # the book goes on; said once, and at the end
    assert "".join(line for line in driver.said if line.isdigit()) == "0123456789"  # what the command said is not lost with them
    service = Service(UNSTARTED, *[RUNNING] * 12, ENDED)
    service.copies = [NotCopied("a file vanished"), Unreachable("cut")]
    service.on_poll = lambda: service.copies.clear() if len(service.script) == 1 else None
    assert drive(service, id="later").run() == 0  # a copy that fails while it runs costs nothing: the next one brings it
    service = Service(UNSTARTED)
    service.start = lambda *_, **__: (_ for _ in ()).throw(Unreachable("cut"))
    driver = drive(service, id="never", resumes=False)
    assert driver.run() == Exit.LOST and service.open_now == {} and driver.time[0] - 1000 < 5 * 3600


def test_a_driver_that_starts_again_keeps_asking_for_the_machine_that_has_its_work(drive: Callable[..., Driver]) -> None:
    service, slurm = Service(ENDED), Slurm()
    service.open_now, service.unreadable = {"gj-50-0": "T4"}, True
    slurm.saved = [Spell("gj-50-0", "T4", 900.0, until=9000.0)]
    driver = drive(service, slurm, resumes=False)
    wake = driver.sleep
    driver.sleep = lambda s: (wake(s), setattr(service, "unreadable", driver.time[0] < 2000))
    assert driver.run() == 0 and not slurm.parked  # held, it would leave the machine to the guard
    assert not any(s.startswith("open") for s in service.seen) and slurm.saved[-1].ended is End.DONE
    service.unreadable = True
    slurm.saved = [Spell("gj-50-0", "T4", 900.0, until=9000.0)]
    driver = drive(service, slurm)
    assert driver.run() == 0 and slurm.parked and 9600 < driver.time[0] < 9700  # its time is over: nothing is at work there any more


def test_a_machine_that_vanished_before_any_work_started_there_is_no_loss(drive: Callable[..., Driver]) -> None:
    for until, code, opened in ((0.0, 0, 1), (5000.0, Exit.LOST, 0)):
        service, slurm = Service(ENDED), Slurm()
        slurm.saved = [Spell("gj-50-0", "T4", 900.0, until=until)]
        assert drive(service, slurm, resumes=False, id=str(until)).run() == code
        assert sum(s.startswith("open") for s in service.seen) == opened


@pytest.mark.parametrize(("last", "resumes", "code", "opened"), [
    ({"ended": End.DONE, "exit": 7}, True, 7, 0),  # the box went down between the command's end and the job's
    ({"ended": End.GUARD}, False, Exit.LOST, 0),  # never run again by itself
    ({"ended": End.GUARD}, True, 0, 1),
    ({"ended": End.TIME_UP}, False, Exit.LOST, 0),
    ({"ended": End.IDLE}, True, Exit.IDLE, 0),  # another machine would stand idle as well
    ({"ended": End.NOT_HOME, "exit": 0}, True, Exit.NOT_HOME, 0),  # the results count before the code
    ({"ended": End.REFUSED}, True, Exit.REFUSED, 0),  # the command may have run already
    ({"ended": End.HELD}, False, 0, 1),  # a paused restart job starts over: whoever paused it was told
    ({"stopping": End.HELD}, True, 0, 1),  # we stopped it, and the machine could not be given back: its code is not the job's
    ({"stopping": End.GUARD}, False, Exit.LOST, 0),
])
def test_what_a_driver_that_starts_again_makes_of_the_last_machine(drive: Callable[..., Driver], last: dict, resumes: bool, code: int, opened: int) -> None:
    service, slurm = Service(Status(Phase.ENDED, 143), ENDED), Slurm()
    slurm.saved = [Spell("gj-50-0", "T4", 900.0, until=9000.0, **last)]
    if "stopping" in last:
        service.open_now = {"gj-50-0": "T4"}
    else:
        service.script.pop(0)
    assert drive(service, slurm, resumes=resumes).run() == code
    assert sum(s.startswith("open") for s in service.seen) == opened and service.open_now == {}


def test_a_job_that_leaves_its_accelerator_unused_ends_with_the_reason(drive: Callable[..., Driver]) -> None:
    service, slurm = Service(UNSTARTED, RUNNING, Status(Phase.ENDED, 143, idle=True)), Slurm()
    driver = drive(service, slurm)
    assert driver.run() == Exit.IDLE and service.open_now == {} and "fetch ended=True" in service.seen
    assert any("unused for 15 minutes" in line for line in driver.said)


def test_a_pause_that_comes_as_the_command_ends_keeps_its_code(drive: Callable[..., Driver]) -> None:
    service, slurm = Service(RUNNING, Status(Phase.ENDED, 5)), Slurm()
    slurm.why = Why.HELD
    driver = drive(service, slurm)
    driver.sleep = lambda _: driver.on_signal(signal.SIGTERM)
    assert driver.run() == 143 and "stop" not in service.seen
    assert (slurm.saved[-1].ended, slurm.saved[-1].exit) == (End.DONE, 5) and drive(service, slurm).run() == 5


def test_a_pause_whose_copy_fails_keeps_the_machine_for_another_try(drive: Callable[..., Driver]) -> None:
    service, slurm = Service(RUNNING, ENDED), Slurm()
    slurm.why, service.copies = Why.HELD, [NotCopied("disk full")]
    driver = drive(service, slurm)
    driver.sleep = lambda _: driver.on_signal(signal.SIGTERM)
    assert driver.run() == 143 and service.open_now and slurm.saved[-1].ended is End.OPEN
    service.copies.clear()
    assert drive(service, slurm).run() == 0 and service.open_now == {} and service.seen[-2:] == ["fetch ended=True", "close gj-50-0"]
    service, slurm = Service(RUNNING), Slurm()  # cancelled: nobody waits for them
    service.copies = [NotCopied("disk full")]
    driver = drive(service, slurm, id="cancelled")
    driver.sleep = lambda _: driver.on_signal(signal.SIGTERM)
    assert driver.run() == 143 and service.open_now == {}


def test_a_machine_that_never_answers_is_given_back_after_a_while(drive: Callable[..., Driver]) -> None:
    service, slurm = Service(Unreachable("no route")), Slurm()
    driver = drive(service, slurm)
    assert driver.run() == Exit.LOST and service.open_now == {}
    assert [s.ended for s in slurm.saved] == [End.LOST] * SITE.max_lost and driver.time[0] - 1000 < SITE.max_lost * 720


def test_a_stop_the_command_never_heard_of_does_not_take_its_code(drive: Callable[..., Driver]) -> None:
    for polls, code in ((5, 7), (0, 0)):  # still at work minutes later, or ended at once: then the stop was heard
        service, slurm = Service(*[RUNNING] * polls, Status(Phase.ENDED, 7), ENDED), Slurm()
        service.open_now = {"gj-50-0": "T4"}
        slurm.saved = [Spell("gj-50-0", "T4", 900.0, until=9000.0, stopping=End.HELD)]
        assert drive(service, slurm, id=str(polls)).run() == code


def test_a_stop_that_breaks_off_leaves_word_that_the_command_was_told(drive: Callable[..., Driver]) -> None:
    service, slurm = Service(RUNNING), Slurm()
    slurm.why, service.close_fails = Why.HELD, 1
    service.stop = lambda _: (_ for _ in ()).throw(Unreachable("cut"))
    driver = drive(service, slurm)
    driver.sleep = lambda _: driver.on_signal(signal.SIGTERM)
    assert driver.run() == 143
    assert (slurm.saved[-1].stopping, slurm.saved[-1].ended) == (End.HELD, End.OPEN)  # its code will not be taken for the job's


def test_a_machine_is_never_charged_for_longer_than_the_service_lends_one(drive: Callable[..., Driver]) -> None:
    driver = drive(Service(ENDED))
    assert reading(driver.work, "50", Spell("gj-50-0", "T4", 0.0, rate=2.0), 30 * 3600.0, SITE).used == 24.0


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


QUEUED = Status(Phase.QUEUED)


class Batch(Service):
    """A service that takes a run whole and starts it when it can: nothing is there before `start`, and nothing comes home before the end."""

    results_while_running, goes_on_alone = False, True

    def open(self, name: str, accelerator: str) -> Service:
        self.seen.append(f"open {name} {accelerator}")
        self.kind = accelerator
        return self

    def start(self, work: Work, *, check: str, until: float) -> None:
        super().start(work, check=check, until=until)
        if (error := self.refuse.pop("start", None)) is not None:
            raise error
        self.open_now[self.seen[0].split()[1]] = self.kind


def test_the_time_in_a_services_own_queue_costs_nothing_and_is_not_the_runs(drive: Callable[..., Driver], tmp_path: Path) -> None:
    service, slurm = Batch(UNSTARTED, QUEUED, QUEUED, Status(Phase.RUNNING, began=1100.0), Status(Phase.ENDED, 0, began=1100.0, over=1160.0)), Slurm()
    driver = drive(service, slurm, spend=1.0)
    assert driver.run() == 0
    spell, (entry,) = slurm.saved[0], book.read(tmp_path / "book.jsonl").values()
    assert (spell.opened_at, spell.over, spell.ended) == (1100.0, 1160.0, End.DONE) and entry.used == pytest.approx(1.25 * 60 / 3600)
    assert spell.until == pytest.approx(1100 + 3600 / 1.25, abs=SITE.poll_every_s)  # all of the time its spend allows, from its own start
    assert service.seen[-2:] == ["fetch ended=True", "close gj-50-0"]


def test_a_run_that_had_begun_before_the_last_look_told_so_counts_from_its_start(drive: Callable[..., Driver], tmp_path: Path) -> None:
    over = Status(Phase.ENDED, 0, began=1030.0, over=1110.0)
    drive(Batch(UNSTARTED, QUEUED, QUEUED, over), slurm := Slurm()).run()  # looked at at 1000 and 1060: an old answer, or a login that had expired
    assert slurm.saved[0].opened_at == 1030.0 and next(iter(book.read(tmp_path / "book.jsonl").values())).used == pytest.approx(1.25 * 80 / 3600)


def test_a_long_wait_in_that_queue_keeps_no_core_and_the_run_is_found_again(drive: Callable[..., Driver], tmp_path: Path) -> None:
    service, slurm = Batch(UNSTARTED, QUEUED), Slurm()
    first = drive(service, slurm)
    assert first.run() == 0 and slurm.parked == [(1000 + SITE.sync_every_s + SITE.retry_no_machine_s, slurm.parked[0][1])] and "in the queue" in slurm.parked[0][1]
    assert service.open_now and not slurm.saved[-1].ended and next(iter(book.read(tmp_path / "book.jsonl").values())).used == 0
    service.script = [Status(Phase.ENDED, 7, began=5000.0, over=5600.0)]  # it began and ended while nobody looked
    later = drive(service, slurm)
    later.time[0] = 90000.0
    assert later.run() == 7 and sum(s.startswith("start") for s in service.seen) == 1
    assert next(iter(book.read(tmp_path / "book.jsonl").values())).used == pytest.approx(1.25 * 600 / 3600)  # not until it was found
    placed, slurm = Batch(UNSTARTED, QUEUED), Slurm()  # one that was to start at once does not stay in that queue
    assert drive(placed, slurm, placed=True).run() == 0 and not placed.open_now and slurm.saved[-1].ended is End.NOT_OPENED and "T4" in slurm.refusals()
    slurm.none_free = {}  # sent there again, it waits: nothing else may be able to take it
    assert drive(placed := Batch(UNSTARTED, QUEUED), slurm, placed=True, id="again").run() == 0 and not slurm.saved[-1].ended and placed.open_now
    cluster, slurm = Service(UNSTARTED, QUEUED), Slurm()  # a queue of days is what a cluster has
    cluster.goes_on_alone = True
    assert drive(cluster, slurm, placed=True, id="cluster").run() == 0 and cluster.open_now and not slurm.saved[-1].ended


@pytest.mark.parametrize(("placed", "home", "silent_h", "leaves"), [(True, True, 0.6, False), (True, True, 1.1, True), (True, False, 1.1, False), (True, False, 5.1, True), (False, True, 9.0, False)])
def test_a_machine_that_stays_silent_is_left_when_that_loses_less_than_waiting(drive: Callable[..., Driver], placed: bool, home: bool, silent_h: float, leaves: bool) -> None:
    service, slurm = Service(RUNNING), Slurm()
    service.goes_on_alone, service.unreadable, service.open_now, slurm.home = True, True, {"gj-50-0": "T4"}, home
    slurm.saved = [Spell("gj-50-0", "T4", 1000.0, begun=1000.0, worked=True)]
    driver = drive(service, slurm, placed=placed)
    book.write(driver.ledger, reading(driver.work, "50", slurm.saved[0], seen := 1000.0 + 5 * 3600, SITE))
    slurm.silent, driver.time[0] = seen, (now := seen + silent_h * 3600)
    assert driver.run() == 0 and (slurm.saved[0].ended is End.LOST) == leaves == ("T4" in slurm.refusals())
    slurm.saved, slurm.silent = [Spell("gj-50-0", "T4", 1000.0, begun=1000.0, worked=True)], None  # the first look in vain, however long this machine was off
    assert driver.run() == 0 and not slurm.saved[0].ended
    slurm.saved, slurm.silent = [Spell("gj-50-0", "T4", 1000.0, begun=1000.0, worked=True, exit=0)], seen
    assert (drive(service, slurm, placed=placed, id="ended").run(), slurm.saved[0].ended)[1] is not End.LOST  # its code is known: it never runs again
    assert slurm.parked[0][0] - now == (1800 if leaves else pytest.approx(min(max(silent_h * 3600, 1800), SITE.retry_no_credit_s)))


def test_a_copy_home_while_the_command_runs_ends_when_its_time_does(drive: Callable[..., Driver]) -> None:
    service, slurm = Service(RUNNING), Slurm()
    service.open_now, slurm.saved, service.copies = {"gj-50-0": "T4"}, [Spell("gj-50-0", "T4", 900.0, until=1400.0, begun=900.0)], [KeyboardInterrupt()]
    with pytest.raises(KeyboardInterrupt):
        drive(service, slurm).run()
    assert service.limit_s == 1400.0 - 1300.0


def test_a_run_stopped_at_its_time_is_told_from_a_command_that_ends_like_that(drive: Callable[..., Driver]) -> None:
    for time_up, code in ((True, Exit.LOST), (False, 124)):
        service, slurm = Batch(UNSTARTED, Status(Phase.ENDED, 124, time_up=time_up, began=1000.0, over=1010.0)), Slurm()
        driver = drive(service, slurm, id=str(time_up), resumes=False)
        assert driver.run() == code


@pytest.mark.parametrize("error", [NoPlace("session count of 2 reached"), NoMachine("none")])
def test_a_service_that_does_not_take_the_run_now_is_asked_later_and_nothing_counts(drive: Callable[..., Driver], tmp_path: Path, error: Exception) -> None:
    service, slurm = Batch(UNSTARTED, ENDED, refuse={"start": error}), Slurm()
    driver = drive(service, slurm, resumes=False)
    assert driver.run() == 0 and slurm.parked[0][0] == driver.time[0] + SITE.retry_no_machine_s
    assert slurm.saved[-1].ended is End.NOT_OPENED and next(iter(book.read(tmp_path / "book.jsonl").values())).used == 0
    later = drive(service, slurm, resumes=False)
    later.time[0] = slurm.parked[0][0] + 1
    assert later.run() == 0 and slurm.saved[-1].ended is End.DONE  # a restart job too: nothing had run


def test_work_that_cannot_be_sent_is_no_lost_machine_and_is_not_tried_for_ever(drive: Callable[..., Driver]) -> None:
    service, slurm = Batch(UNSTARTED), Slurm()
    service.start = lambda *_, **__: (_ for _ in ()).throw(Unreachable("cut"))
    driver = drive(service, slurm, resumes=False)
    assert driver.run() == 0 and driver.time[0] - 1000 < 800 and "could not be sent" in slurm.parked[0][1]
    assert [drive(service, slurm, resumes=False).run() for _ in range(2)] == [0, Exit.REFUSED] and [s.ended for s in slurm.saved] == [End.NOT_SENT] * 3


def test_a_run_that_does_not_answer_is_kept_and_asked_again_later(drive: Callable[..., Driver]) -> None:
    for until in (0.0, 1500.0):  # it was sent, but never seen; or its time is over
        service, slurm = Batch(Unreachable("cut")), Slurm()
        service.open_now, slurm.saved = {"gj-50-0": "T4"}, [Spell("gj-50-0", "T4", 900.0, until=until)]
        assert drive(service, slurm, id=str(until)).run() == 0 and slurm.parked and service.open_now and not slurm.saved[-1].ended


def test_a_run_the_service_itself_cut_off_is_a_lost_machine_not_a_failed_command(drive: Callable[..., Driver], tmp_path: Path) -> None:
    cut = Status(Phase.ENDED, began=1100.0, why="Kaggle ended the run (ERROR)")
    for resumes, runs, code in ((False, 1, Exit.LOST), (True, SITE.max_lost, Exit.LOST)):
        service, slurm = Batch(*[UNSTARTED, cut] * runs), Slurm()
        driver = drive(service, slurm, resumes=resumes, id=str(resumes))
        assert driver.run() == code and [s.ended for s in slurm.saved] == [End.LOST] * runs
    service, slurm = Batch(cut), Slurm()  # found eight hours after the last look at it
    service.open_now, slurm.saved = {"gj-50-0": "T4"}, [Spell("gj-50-0", "T4", 1000.0, rate=1.0, until=9000.0)]
    book.write(tmp_path / "book.jsonl", reading(drive(service).work, "50", slurm.saved[0], 1400.0, SITE))
    driver = drive(service, slurm, resumes=False)
    driver.time[0] = 30000.0
    assert driver.run() == Exit.LOST and book.read(tmp_path / "book.jsonl")["gj-50-0"].used == pytest.approx(300 / 3600)


def test_results_that_do_not_come_home_are_left_where_they_cost_nothing(drive: Callable[..., Driver]) -> None:
    service, slurm = Batch(UNSTARTED, Status(Phase.ENDED, 0, began=1000.0, over=1010.0)), Slurm()
    service.copies = [NotCopied("disk full")]
    driver = drive(service, slurm, spend=1.0)
    assert driver.run() == 0 and "disk full" in slurm.parked[-1][1] and slurm.alone is None  # it keeps no core until its time is over
    driver = drive(service, slurm, spend=1.0, id="later")
    driver.time[0] = slurm.saved[-1].until + SESSION_MARGIN_S + 1
    assert driver.run() == Exit.NOT_HOME and service.open_now and not slurm.saved[-1].ended  # for the guard
    assert any(".recovered-50" in line for line in driver.said)


def test_a_run_the_service_could_not_start_ends_the_job_with_the_reason_and_its_log(drive: Callable[..., Driver]) -> None:
    service, slurm = Batch(UNSTARTED, Status(Phase.ENDED, refused="the set-up failed")), Slurm()
    driver = drive(service, slurm)
    assert driver.run() == Exit.REFUSED and not service.open_now
    assert any("the set-up failed" in line for line in driver.said) and "0123" in driver.said


def test_a_refused_start_gives_the_machine_back(drive: Callable[..., Driver]) -> None:
    service = Service(UNSTARTED)

    def refuse(*_: object, **__: object) -> None:
        raise Refused("setup failed")

    service.start = refuse
    driver = drive(service)
    assert driver.run() == Exit.REFUSED and service.open_now == {}
    assert any("setup failed" in line for line in driver.said)


def test_no_machine_is_opened_beyond_the_places_and_whoever_ends_tells_the_others(drive: Callable[..., Driver]) -> None:
    has, first, behind = Rival("a", 9, None, has_machine=True), Rival("b", 60, 5.0, has_machine=False, first=True), Rival("c", 70, 5.0, has_machine=False)
    slurm, service = Slurm(), Service(ENDED)
    slurm.others = [has, first, behind]
    assert drive(service, slurm).run() == 0 and not service.seen and slurm.places == SITE.max_open and slurm.told == 1  # two places
    assert slurm.parked[0][0] == 1000.0 + SITE.retry_no_machine_s and "9, 60 have them" in slurm.parked[0][1]
    slurm, service = Slurm(), Service(ENDED)
    slurm.others = [has, behind]
    ask, open_during = service.open, []
    service.open = lambda name, accel: open_during.append(slurm.saved[-1].ended) or ask(name, accel)
    service.refuse = {"L4": NoMachine("none")}
    first_kind = service.close
    service.close = lambda name, accel: open_during.append(slurm.saved[-1].ended) or first_kind(name, accel)
    assert drive(service, slurm, id="fresh", accelerators=("L4", "T4")).run() == 0 and "open gj-50-0 T4" in service.seen and slurm.told == 1
    assert not any(open_during)  # its place is its own from the first kind asked for to the end


@pytest.mark.parametrize("whole", [False, True])
def test_a_refusal_beside_a_machine_of_ours_waits_for_its_end(drive: Callable[..., Driver], whole: bool) -> None:
    slurm, service = Slurm(), Service(NoPlace("full"), refuse={} if whole else {"T4": NoPlace("full")})
    service.results_while_running = not whole  # a service that takes the work whole refuses it only when it is sent
    slurm.others = [Rival("a", 9, None, has_machine=True), Rival("b", 70, None, has_machine=False)]
    assert drive(service, slurm).run() == 0 and len(slurm.parked) == slurm.places == 1 < SITE.max_open


def test_a_stop_that_comes_as_the_others_are_told_changes_nothing(drive: Callable[..., Driver]) -> None:
    """Slurm stops a job that has parked itself while its driver still lets the next one go."""
    slurm, service = Slurm(), Service(ENDED, refuse={"T4": NoMachine("503")})
    driver = drive(service, slurm)
    told = slurm.let_next
    slurm.let_next = lambda places: driver.on_signal() or told(places)
    assert driver.run() == 0 and slurm.parked and slurm.told == 1


def test_a_machine_that_is_away_keeps_its_run_and_nobody_watches_it(drive: Callable[..., Driver]) -> None:
    service, slurm = Service(Status(Phase.RUNNING, away="asleep")), Slurm()
    service.goes_on_alone = True
    assert drive(service, slurm).run() == 0
    assert "asleep" in slurm.parked[0][1] and service.open_now and not slurm.saved[-1].ended and "stop" not in service.seen


def test_results_that_lie_here_already_wait_for_room_and_not_the_driver(drive: Callable[..., Driver]) -> None:
    service, slurm = Service(ENDED), Slurm()
    service.goes_on_alone, service.copies = True, [NotCopied("disk full")]
    assert drive(service, slurm).run() == 0
    assert "disk full" in slurm.parked[0][1] and service.open_now and not slurm.saved[-1].ended


@pytest.mark.parametrize("whole", [True, False])
def test_a_run_that_ends_by_itself_is_not_watched_while_it_works(drive: Callable[..., Driver], whole: bool) -> None:
    service, slurm = (Batch if whole else Service)(UNSTARTED, RUNNING), Slurm()
    service.goes_on_alone = True
    first = drive(service, slurm)
    assert first.run() == 0 and SITE.sync_every_s <= first.time[0] - 1000.0 < 2 * SITE.sync_every_s  # it may fail at once
    assert slurm.alone == gpu_jobs.RunThere(slurm.saved[0].begun, True, stays=whole) and service.open_now and "stop" not in service.seen
    again = drive(service, slurm, id="again")
    again.time[0] = began = first.time[0] + 1800
    service.seen.clear()
    assert again.run() == 0 and again.time[0] == began and "fetch ended=False" in service.seen  # one look, and what is new comes home
    service.script = [Unreachable("cut")]  # nor does a machine that is silent keep a core here
    silent = drive(service, slurm, id="silent")
    silent.time[0] = began
    assert silent.run() == 0 and silent.time[0] < began + 2 * SITE.sync_every_s and slurm.alone.works and not slurm.saved[0].ended
    service.script = [ENDED]
    assert drive(service, slurm, id="end").run() == 0 and slurm.saved[0].ended is End.DONE and not service.open_now


def test_a_run_goes_on_being_looked_after_when_slurm_does_not_hold_its_job(drive: Callable[..., Driver]) -> None:
    service, slurm = Service(RUNNING, RUNNING, ENDED), Slurm()
    service.goes_on_alone, slurm.holds = True, False
    assert drive(service, slurm).run() == 0 and slurm.saved[0].ended is End.DONE and len(slurm.parked) == 2


def test_a_link_cut_while_the_work_is_sent_leaves_no_word_of_a_run(drive: Callable[..., Driver]) -> None:
    service, slurm = Service(UNSTARTED), Slurm()
    service.goes_on_alone = True
    service.start = lambda *_, **__: (_ for _ in ()).throw(Unreachable("cut"))
    driver = drive(service, slurm)
    assert driver.run() == 0 and slurm.parked and slurm.alone is None and driver.time[0] >= 1000.0 + SITE.sync_every_s  # one failure is not enough


def test_an_end_that_is_about_to_be_told_is_waited_for(drive: Callable[..., Driver]) -> None:
    service, slurm = Batch(RUNNING, *[Unsettled("its files do not show yet")] * 30, ENDED), Slurm()
    service.open_now, slurm.saved = {"gj-50-0": "T4"}, [Spell("gj-50-0", "T4", 900.0, until=9e4, begun=950.0, queued=True)]
    service.script = service.script[1:]
    assert drive(service, slurm).run() == 0 and not slurm.parked and slurm.saved[0].ended is End.DONE  # a held job would begin the wait again


def test_the_stop_slurm_sends_a_job_that_holds_itself_does_not_reach_the_machine(drive: Callable[..., Driver]) -> None:
    service, slurm = Service(Status(Phase.RUNNING, away="asleep")), Slurm()
    service.goes_on_alone, slurm.why = True, Why.HELD
    driver = drive(service, slurm)
    park = slurm.park
    slurm.park = lambda *given, **more: driver.on_signal(signal.SIGTERM) or park(*given, **more)
    assert driver.run() == 0 and "stop" not in service.seen and service.open_now and not slurm.saved[-1].stopping


#: What a look finds of a command told to stop: it ended on the signal.
TERMED = Status(Phase.ENDED, 143)


def test_a_job_that_is_to_go_elsewhere_brings_everything_home_first(drive: Callable[..., Driver]) -> None:
    slurm = Slurm()
    service = Service(Status(Phase.UNSTARTED), RUNNING, RUNNING, TERMED)
    driver = drive(service, slurm, placed=True)
    service.on_poll = lambda: setattr(slurm, "wanted", "") if len(service.script) == 3 else None
    service.copies = [Unreachable("cut"), None]  # type: ignore[list-item]
    service.fetch = lambda work, *, ended, limit_s=None: service.seen.append(f"fetch ended={ended}")  # type: ignore[method-assign]
    assert driver.run() == 0
    assert [s for s in service.seen if s.startswith(("stop", "fetch ended=True", "close"))] == ["stop", "fetch ended=True", "close gj-50-0"]
    assert [s.ended for s in slurm.saved] == [End.MOVED] and "goes on elsewhere" in slurm.parked[-1][1]
    slurm.wanted = None  # it was sent here again: a new machine
    service.script = [Status(Phase.UNSTARTED), ENDED]
    assert drive(service, slurm, placed=True).run() == 0 and slurm.saved[-1].ended is End.DONE and slurm.saved[-1].name == "gj-50-1"


def test_results_that_do_not_come_home_keep_the_job_where_they_are(drive: Callable[..., Driver]) -> None:
    slurm = Slurm()
    slurm.wanted = ""
    service = Service(Status(Phase.UNSTARTED), RUNNING, TERMED)
    service.copies = [NotCopied("disk full")] * 3 + [NotCopied("disk full")]
    driver = drive(service, slurm, placed=True)
    driver.sleep = lambda s: (_ for _ in ()).throw(KeyboardInterrupt) if len([x for x in service.seen if x.startswith("fetch")]) > 3 else None
    with pytest.raises(KeyboardInterrupt):
        driver.run()
    assert not slurm.saved[-1].ended and not slurm.parked and service.open_now  # nothing is given up, and it holds no other place


def test_a_faster_kind_is_opened_beside_and_only_one_ever_works(drive: Callable[..., Driver]) -> None:
    slurm = Slurm()
    slurm.wanted = "L4"
    service = Service(Status(Phase.UNSTARTED), RUNNING, RUNNING, TERMED, Status(Phase.UNSTARTED), ENDED)
    assert drive(service, slurm, placed=True).run() == 0
    steps = [s.split(" check")[0] for s in service.seen if not s.startswith("fetch ended=False")]
    assert steps == ["open gj-50-0 T4", "start", "open gj-50-1 L4", "stop", "fetch ended=True", "close gj-50-0", "start", "fetch ended=True", "close gj-50-1"]
    assert [(s.name, s.ended) for s in slurm.saved] == [("gj-50-0", End.MOVED), ("gj-50-1", End.DONE)]


def test_a_kind_that_is_not_free_or_would_take_somebodys_place_leaves_the_job_at_work(drive: Callable[..., Driver]) -> None:
    slurm = Slurm()
    slurm.wanted = "L4"
    service = Service(Status(Phase.UNSTARTED), RUNNING, ENDED, refuse={"L4": NoMachine("none")})
    assert drive(service, slurm, placed=True).run() == 0
    assert "stop" not in service.seen and list(slurm.none_free) == ["L4"] and [s.ended for s in slurm.saved] == [End.DONE, End.NOT_OPENED]
    slurm = Slurm()
    slurm.wanted, slurm.others = "L4", [Rival("o", 9, 1.0, True)]
    service = Service(Status(Phase.UNSTARTED), RUNNING, ENDED)
    assert drive(service, slurm, placed=True).run() == 0 and not any("L4" in s for s in service.seen)


@pytest.mark.parametrize(("newer_there", "works_on"), [(True, "gj-50-1"), (False, "gj-50-0")])
def test_a_driver_that_starts_again_in_the_middle_of_a_move_never_has_two_at_work(drive: Callable[..., Driver], newer_there: bool, works_on: str) -> None:
    slurm = Slurm()
    slurm.saved = [Spell("gj-50-0", "T4", 900.0, until=9000.0), Spell("gj-50-1", "L4", 950.0)]
    service = Service(*((RUNNING, RUNNING, TERMED, Status(Phase.UNSTARTED), ENDED) if newer_there else (RUNNING, RUNNING, ENDED)))
    service.open_now = {"gj-50-0": "T4", **({"gj-50-1": "L4"} if newer_there else {})}
    assert drive(service, slurm, placed=True).run() == 0
    assert next(s.name for s in slurm.saved if s.ended is End.DONE) == works_on and not service.open_now
    if newer_there:
        assert service.seen.index("close gj-50-0") < next(i for i, s in enumerate(service.seen) if s.startswith("start"))


def test_a_service_that_does_not_say_in_the_middle_of_a_move_is_asked_again(drive: Callable[..., Driver]) -> None:
    slurm, service = Slurm(), Service(RUNNING, RUNNING, RUNNING, TERMED, Status(Phase.UNSTARTED), ENDED)
    slurm.saved, service.open_now = [Spell("gj-50-0", "T4", 900.0, until=9000.0), Spell("gj-50-1", "L4", 950.0)], {"gj-50-0": "T4", "gj-50-1": "L4"}
    answers = [service.attach, lambda *_: (_ for _ in ()).throw(Unreadable("no answer"))]  # the first finds the machine, the second asks for the newer
    real = service.attach
    service.attach = lambda name, kind: (answers.pop(0) if answers else real)(name, kind)
    assert drive(service, slurm, placed=True).run() == 0 and not answers and not service.open_now
    assert [s.ended for s in slurm.saved] == [End.MOVED, End.DONE]


def test_when_the_older_of_two_machines_is_gone_the_job_goes_on_at_the_newer(drive: Callable[..., Driver]) -> None:
    slurm, service = Slurm(), Service(Status(Phase.UNSTARTED), ENDED)
    slurm.saved, service.open_now = [Spell("gj-50-0", "T4", 900.0, until=9000.0), Spell("gj-50-1", "L4", 950.0)], {"gj-50-1": "L4"}
    assert drive(service, slurm, placed=True).run() == 0 and not any(step.startswith("open") for step in service.seen)
    assert [s.ended for s in slurm.saved] == [End.LOST, End.DONE]


def test_the_code_of_a_command_that_ended_on_a_machine_now_gone_is_the_jobs(drive: Callable[..., Driver]) -> None:
    slurm, service = Slurm(), Service(ENDED)
    slurm.saved = [Spell("gj-50-0", "T4", 900.0, until=9000.0, worked=True, exit=3), Spell("gj-50-1", "L4", 950.0)]
    service.open_now = {"gj-50-1": "L4"}
    assert drive(service, slurm, placed=True).run() == 3 and not service.open_now and not any(step.startswith(("start", "open")) for step in service.seen)


def test_the_machine_to_go_to_goes_back_however_the_one_at_work_ends(drive: Callable[..., Driver]) -> None:
    slurm, service = Slurm(), Service(Status(Phase.UNSTARTED), RUNNING, Status(Phase.ENDED, 143, idle=True))
    slurm.wanted = "L4"
    assert drive(service, slurm, placed=True).run() == 0 and "unused" in slurm.left
    assert [s.ended for s in slurm.saved] == [End.IDLE, End.NOT_OPENED] and not service.open_now
    opened = sum(step.startswith("open") for step in service.seen)
    assert drive(service, slurm, placed=True).run() == 0 and opened == sum(step.startswith("open") for step in service.seen)  # started again too early


def test_no_dearer_machine_is_opened_for_less_than_its_set_up_uses(drive: Callable[..., Driver]) -> None:
    for spend, opened in ((0.3, False), (6.0, True)):  # an L4 at 4 an hour, 6 minutes of set-up: 0.4
        slurm, service = Slurm(), Service(Status(Phase.UNSTARTED), RUNNING, ENDED)
        slurm.wanted = "L4"
        assert drive(service, slurm, placed=True, spend=spend, id=str(spend)).run() == 0
        assert any(step.startswith("open") and "L4" in step for step in service.seen) == opened


def test_a_run_that_waits_for_a_machine_that_sleeps_can_be_taken_back(drive: Callable[..., Driver]) -> None:
    slurm, service = Slurm(), Batch(UNSTARTED, Status(Phase.QUEUED, away="asleep"))
    slurm.wanted = ""
    assert drive(service, slurm, placed=True).run() == 0 and slurm.saved[-1].ended is End.MOVED and not service.open_now


@pytest.mark.parametrize("end", [{"idle": True}, {"time_up": True}, {"why": "cut off"}])
def test_a_restart_job_that_has_worked_never_starts_from_nothing(drive: Callable[..., Driver], end: dict[str, object]) -> None:
    slurm, service = Slurm(), Batch(UNSTARTED, RUNNING, Status(Phase.ENDED, 143, unbegun=True, **end))  # these services say `unbegun` with every end
    assert drive(service, slurm, placed=True, resumes=False).run() != 0 and not slurm.parked


def test_a_run_that_worked_and_waits_again_comes_home_with_its_results(drive: Callable[..., Driver]) -> None:
    slurm, service = Slurm(), Service(UNSTARTED, RUNNING, QUEUED)
    service.on_poll = lambda: setattr(slurm, "wanted", "") if len(service.script) == 1 else None
    assert drive(service, slurm, placed=True).run() == 0
    assert service.seen[-2:] == ["fetch ended=True", "close gj-50-0"] and slurm.saved[-1].ended is End.MOVED and "goes on elsewhere" in slurm.parked[-1][1]
    slurm, service = Slurm(), Service(UNSTARTED, RUNNING, QUEUED)
    service.on_poll = lambda: setattr(slurm, "wanted", "") if len(service.script) == 1 else None
    service.copies, service.goes_on_alone = [NotCopied("disk full")], True
    assert drive(service, slurm, placed=True, id="full").run() == 0 and service.open_now and not slurm.saved[-1].ended  # it waits with its results


@pytest.mark.parametrize(("error", "placed", "noted"), [(NoMachine("none"), False, True), (NoPlace("full"), True, True), (NoPlace("full"), False, False)])
def test_a_machine_that_is_not_lent_once_the_work_is_sent_counts_as_refused(drive: Callable[..., Driver], error: Exception, placed: bool, noted: bool) -> None:
    slurm = Slurm()
    assert drive(Service(error), slurm, placed=placed).run() == 0 and ("T4" in slurm.refusals()) == noted
    slurm = Slurm()  # the same at the opening
    assert drive(Service(refuse={"T4": error}), slurm, placed=placed).run() == 0 and ("T4" in slurm.refusals()) == noted


def test_the_terms_of_a_lent_account_are_read_again_before_each_opening(drive: Callable[..., Driver]) -> None:
    driver = drive(Service(UNSTARTED, RUNNING, ENDED), Slurm(), spend=None)
    driver.terms = lambda: dataclasses.replace(SITE, session_max_h=2.0)
    assert driver.run() == 0 and driver.job.saved[0].until == pytest.approx(1000 + 2 * 3600 - 600, abs=60)


@pytest.mark.parametrize(("worked", "code"), [(False, 0), (True, Exit.LOST)])
def test_a_restart_job_whose_machine_is_lost_goes_back_only_while_its_command_never_worked(drive: Callable[..., Driver], worked: bool, code: int) -> None:
    slurm = Slurm()
    slurm.saved = [Spell("gj-50-0", "T4", 900.0, until=9000.0, worked=worked)]  # found gone by a new start of the driver
    assert drive(Service(RUNNING), slurm, placed=True, resumes=False).run() == code and bool(slurm.parked) != worked


@pytest.mark.parametrize("why", [Why.CANCELLED, Why.HELD])
def test_a_job_stopped_in_the_middle_of_a_move_gives_both_back(drive: Callable[..., Driver], why: Why) -> None:
    slurm = Slurm()
    slurm.why, slurm.saved = why, [Spell("gj-50-0", "T4", 900.0, until=9000.0), Spell("gj-50-1", "L4", 950.0)]
    service = Service(RUNNING, TERMED)
    service.open_now = {"gj-50-0": "T4", "gj-50-1": "L4"}
    driver = drive(service, slurm, placed=True)
    service.on_poll = lambda: driver.on_signal()
    driver.run()
    assert not service.open_now and all(s.ended for s in slurm.saved)


@pytest.mark.parametrize(("resumes", "began", "unbegun", "back"), [
    (True, True, False, True), (False, False, False, True), (False, True, False, False), (False, True, True, True)])
def test_what_a_machine_cannot_do_sends_the_job_back_to_the_line(drive: Callable[..., Driver], resumes: bool, began: bool, unbegun: bool, back: bool) -> None:
    slurm = Slurm()
    service = Service(Status(Phase.UNSTARTED), *([RUNNING] if began else []), Status(Phase.ENDED, refused="no package", unbegun=unbegun))
    code = drive(service, slurm, placed=True, resumes=resumes).run()
    assert (code == 0, bool(slurm.parked), getattr(slurm, "left", "")) == ((True, True, "no package") if back else (False, False, ""))
    assert not service.open_now


def test_a_commands_own_code_is_never_taken_for_the_drivers(drive: Callable[..., Driver]) -> None:
    slurm = Slurm()
    assert drive(Service(Status(Phase.UNSTARTED), Status(Phase.ENDED, int(Exit.REFUSED))), slurm, placed=True).run() == Exit.REFUSED
    assert not slurm.parked


def test_a_refusal_counts_for_half_an_hour_and_a_last_place_is_left_to_others(drive: Callable[..., Driver]) -> None:
    slurm = Slurm()
    slurm.none_free = {"T4": 900.0}
    service = Service(ENDED)
    driver = drive(service, slurm)
    assert driver.run() == 0 and service.seen == [] and slurm.parked[-1][0] == 900.0 + SITE.retry_no_machine_s
    slurm = Slurm()
    slurm.others = [Rival("o", 9, 1.0, True)]
    assert drive(service, slurm, leaves_free=1).run() == 0 and "kept free" in slurm.parked[-1][1] and service.seen == []
    alone = drive(service, leaves_free=1)
    alone.site = replace(SITE, max_open=1)
    assert alone.run() == 0 and service.seen  # the only place there is


def test_a_command_that_ends_as_the_job_moves_is_done_and_the_new_machine_goes_back(drive: Callable[..., Driver]) -> None:
    slurm = Slurm()
    slurm.wanted = "L4"
    service = Service(Status(Phase.UNSTARTED), RUNNING, ENDED)
    assert drive(service, slurm, placed=True).run() == 0 and not service.open_now
    assert [s.ended for s in slurm.saved] == [End.DONE, End.NOT_OPENED]
