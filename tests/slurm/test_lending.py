"""loans.py, lending.py, lend.py and outside/{borrowed,lent,lent_runs}.py: an account lent to somebody else, over a real socket. The lender is
whoever runs the tests; the service takes the caller for `who.name`, since one process has one uid."""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import json
import os
import shlex
import socket
import subprocess
import threading
import time
from collections.abc import Callable, Iterator
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import credit
import gpu_jobs
import lend
import lending
import loans
import machines
import outside_run
import pool
import pool_view
import private_machines
import pytest
import site_config
import submit
from outside import book, borrowed, files, guard, lenders, lent_runs, slurm_job
from outside.colab import Colab
from outside.driver import End, Exit, Spell
from outside.provider import (
    Credit,
    NoMachine,
    NoPlace,
    Provider,
    Refused,
    SignedOut,
    Unreadable,
    Work,
)
from site_config import Accelerator, Outside, OutsideKind, Runs

ME = gpu_jobs.current_user()
LAB = Outside(OutsideKind.COLAB, (Accelerator("T4", Runs.CUDA, 2, 12.0, 15.0, rate=1.25), Accelerator("L4", Runs.CUDA, 8, 50.0, 22.0, rate=3.0)), max_open=2,
              tool="~/secret-tool", env_file="~/secret-env")


class Service:
    """The service itself, behind the lender's sign-in."""

    def __init__(self) -> None:
        self.open: dict[str, str] = {}
        self.left, self.asked, self.fails, self.slow = 100.0, [], None, None

    def ask(self, *words: str, timeout: float | None = None) -> dict[str, object]:
        self.asked.append(words)
        match words:
            case ["credit", *_]:
                rate = {"T4": 1.5, "L4": 2.7}
                return {"left": self.left, "open": len(self.open), "rate": sum(rate[kind] for kind in self.open.values()), "refreshes_at": None}
            case ["offered"]:
                return {"offered": None}
            case ["open", name, kind]:
                if self.slow:
                    self.slow.wait(5)
                if self.fails:
                    raise self.fails
                self.open[name] = kind
                return {"endpoint": "e"}
            case ["find", name, *_]:
                return {"endpoint": "e"} if name in self.open else {}
            case ["close", name, *_]:
                self.open.pop(name, None)
                return {}
        raise AssertionError(words)


class Lab(Colab):
    service: Service

    def _ask(self, *words: str, timeout: float | None = None) -> dict[str, object]:
        return self.service.ask(*words, timeout=timeout)


def work(spend: float | None = 2.0) -> Work:
    return Work(id="w", project="p", site="lab", command=("x",), accelerators=("T4",), code=Path(), files=(), roots=(), names=(), python=(), repo=Path(),
                workdir=".", spend=spend)


@pytest.fixture
def world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[SimpleNamespace]:
    """The lender's account `lab`, lent to bob, whose jobs 7 and 8 run for it; carol has a job too, and no loan."""
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    service, who = Service(), SimpleNamespace(name="bob")
    Lab.service = service
    site = dataclasses.replace(gpu_jobs.load_site(), outside={"lab": LAB}, remotes={})
    monkeypatch.setattr(gpu_jobs, "load_site", lambda: site)

    def job(number: str, user: str = "bob", state: str = "RUNNING", at: str = "lab", project: str = "p") -> gpu_jobs.QueuedJob:
        return gpu_jobs.QueuedJob(number, "cpu", state, "", f"{project}:resume:x", outside=f"{at}@{ME}", user=user)

    queue = [job("7"), job("8"), job("9", "carol"), job("10", state="PENDING"), job("11", at="other"), job("13", project="q")]
    monkeypatch.setattr(gpu_jobs, "read_queue", lambda *_: queue)
    monkeypatch.setattr(slurm_job, "submissions", lambda *_: iter(()))
    real = lenders.lender

    def lender(name: str, there: Outside, for_work: Work | None = None) -> Provider:
        if borrowed.owner_of(there.access.file):
            return real(name, there, for_work)
        return Lab(Path(), Path())

    monkeypatch.setattr(lenders, "lender", lender)
    sockets = Path("/tmp") / f"lend-{tmp_path.name[-40:]}-{time.time_ns() % 10**9}"  # a socket's path may have 107 characters
    sockets.mkdir()
    monkeypatch.setattr(borrowed, "SOCKETS", sockets)
    monkeypatch.setattr(borrowed, "FRESH_S", 0.0)  # what was kept is not used again
    monkeypatch.setattr(lending, "_user", lambda _: who.name)
    listening = socket.socket(socket.AF_UNIX)
    listening.bind(str(sockets / ME))
    listening.listen()
    log: list[str] = []

    def serve() -> None:
        while True:
            try:
                connection, _ = listening.accept()
            except OSError:
                return

            def one(connection: socket.socket = connection) -> None:
                with connection:
                    lending.handle(connection, log.append)

            threading.Thread(target=one).start()

    threading.Thread(target=serve, daemon=True).start()
    loans.save(loans.Loan("lab", "bob", 0.0, loans.Limit(5.0)))

    def at(spend: float | None = 2.0) -> Provider:
        found = borrowed.lent_by(ME)
        assert not found.problem, found.problem
        ((terms, there),) = found.machines
        return lenders.lender(terms.name, there, work(spend))

    yield SimpleNamespace(service=service, who=who, queue=queue, job=job, at=at, log=log, site=site, tmp=tmp_path)
    listening.shutdown(socket.SHUT_RDWR)
    listening.close()
    (sockets / ME).unlink()
    sockets.rmdir()


# -- limits -------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(("every", "since"), [("total", "2026-12-01"), ("week", "2026-12-21"), ("month", "2026-12-01")])
def test_a_limit_counts_from_the_loan_the_monday_or_the_first(every: str, since: str) -> None:
    now, lent = datetime(2026, 12, 24, 12).timestamp(), datetime(2026, 11, 5).timestamp()
    start = loans.Limit(1.0, loans.Every(every)).start(lent if every != "total" else datetime(2026, 12, 1).timestamp(), now)
    assert datetime.fromtimestamp(start).date().isoformat() == since
    assert loans.Limit(1.0, loans.Every(every)).start(now - 5, now) == now - 5  # never from before the loan


def test_what_is_left_counts_only_the_borrower_and_only_time_inside_the_period() -> None:
    entry = book.Entry("m", "w", "7", "p", "T4", 0.0, 7200.0, rate=2.0, user="bob")
    entries = [entry, dataclasses.replace(entry, machine="n", user=""), dataclasses.replace(entry, machine="o", user="carol")]
    left = loans.left(loans.Loan("lab", "bob", 3600.0, loans.Limit(5.0), loans.Limit(5.0)), entries, 7200.0)
    assert left == loans.Left(3.0, 4.0)


@pytest.mark.parametrize("text", ["0", "-1", "x", "nan", "inf", "5/day", "5/"])
def test_a_limit_that_is_none_is_refused(text: str) -> None:
    with pytest.raises(ValueError, match="above 0"):
        loans.limit(text)


def test_a_loan_that_cannot_be_read_is_no_loan_without_limits(world: SimpleNamespace) -> None:
    loans.path_of("lab", "bob").write_text("{}")
    with pytest.raises(ValueError, match="lend it again"):
        loans.load("lab", "bob")


# -- the service --------------------------------------------------------------------------------------------------------


def test_a_borrower_opens_uses_and_gives_back_a_machine_on_the_lenders_account(world: SimpleNamespace) -> None:
    lab = world.at()
    assert lab.credit().left == 5.0 and lab.credit().note == f"lent by {ME}; at most 5 units"
    assert lab.attach("gj-7-0", "T4") is None and lab.offered() is None
    lab.open("gj-7-0", "T4")
    assert world.service.open == {"gj-7-0": "T4"} and lab.names() == ["gj-7-0"] and lab.attach("gj-7-0", "T4")
    entry = book.read(book.path_of("lab"))["gj-7-0"]
    assert (entry.user, entry.job, entry.project, entry.rate, entry.measured) == ("bob", "7", "p", 1.5, True)
    lab.close("gj-7-0", "T4")
    assert world.service.open == {} and lent_runs.load("lab", "gj-7-0").spell.ended is End.DONE
    _until(lambda: any("bob: lab ['open', 'gj-7-0', 'T4']: yes" in line for line in world.log))


def test_nothing_of_the_lenders_reach_to_the_account_is_told(world: SimpleNamespace) -> None:
    said = json.dumps(borrowed.ask(ME, "", "loans", timeout=5))
    assert "lab" in said and "secret" not in said


@pytest.mark.parametrize(("run", "spend", "why"), [
    ("gj-9-0", 2.0, "no job 9 of bob"), ("gj-10-0", 2.0, "no job 10"), ("gj-11-0", 2.0, "no job 11"), ("gj-99-0", 2.0, "no job 99"),
    ("gj-7-0", None, "--spend is required")])
def test_an_opening_needs_a_running_job_of_the_borrower_for_this_account_and_a_cap(world: SimpleNamespace, run: str, spend: float | None, why: str) -> None:
    with pytest.raises(Refused, match=why):
        world.at(spend=spend).open(run, "T4")
    assert world.service.open == {} and not lent_runs.every("lab")


def test_two_openings_cannot_both_have_the_last_of_the_loan(world: SimpleNamespace) -> None:
    world.at(spend=3.0).open("gj-7-0", "T4")
    with pytest.raises(NoPlace, match="2.00 is left of the loan"):
        world.at(spend=3.0).open("gj-8-0", "T4")
    world.at(spend=2.0).open("gj-8-0", "T4")


def test_two_openings_at_the_same_moment_are_judged_one_after_the_other(world: SimpleNamespace) -> None:
    results: list[str] = []

    def one(run: str) -> None:
        try:
            world.at(spend=3.0).open(run, "T4")
            results.append("open")
        except NoPlace:
            results.append("no")

    both = [threading.Thread(target=one, args=(run,)) for run in ("gj-7-0", "gj-8-0")]
    [thread.start() for thread in both]
    [thread.join() for thread in both]
    assert sorted(results) == ["no", "open"]


def test_use_is_not_forgotten_by_opening_again_under_the_same_name(world: SimpleNamespace) -> None:
    lab = world.at()
    world.service.fails = NoMachine("none")
    with pytest.raises(NoMachine):
        lab.open("gj-7-0", "T4")
    lab.close("gj-7-0", "T4")
    world.service.fails = None
    lab.open("gj-7-0", "L4")  # the driver asks for the next kind under the same name
    lab.close("gj-7-0", "L4")
    with pytest.raises(Refused, match="was opened before"):
        lab.open("gj-7-0", "T4")


def test_an_opening_the_service_refused_keeps_no_place_and_no_credit(world: SimpleNamespace) -> None:
    world.service.fails = NoMachine("none")
    with pytest.raises(NoMachine):
        world.at().open("gj-7-0", "T4")
    assert not lent_runs.still_open("lab") and slurm_job.places_taken("lab", []) == 0


def test_a_price_that_cannot_be_the_kinds_own_is_not_believed(world: SimpleNamespace, monkeypatch: pytest.MonkeyPatch) -> None:
    real = Service.ask

    def ask(self: Service, *words: str, timeout: float | None = None) -> dict[str, object]:
        said = real(self, *words, timeout=timeout)
        return said | {"rate": said["rate"] / 2} if words[0] == "credit" else said  # something else went meanwhile

    monkeypatch.setattr(Service, "ask", ask)
    world.at(spend=1.0).open("gj-7-0", "T4")
    world.at(spend=1.0).open("gj-8-0", "L4")
    entries = book.read(book.path_of("lab"))
    assert (entries["gj-8-0"].rate, entries["gj-8-0"].measured) == (3.0, False)
    assert (entries["gj-7-0"].rate, entries["gj-7-0"].measured) == (0.75, True)  # the only one open: the list is what is wrong


def test_hours_and_credit_bound_each_other_and_the_borrowers_tools_know(world: SimpleNamespace) -> None:
    loans.save(loans.Loan("lab", "bob", 0.0, hours=loans.Limit(2.0)))
    assert borrowed.lent_by(ME).machines[0][1].session_max_h == 2.0
    world.at(spend=50.0).open("gj-7-0", "T4")
    run = lent_runs.load("lab", "gj-7-0")
    assert run.most == (2.0 * 1.5, 2.0)  # at the 1.5 an hour it was measured at, not 50
    assert borrowed.lent_by(ME).machines[0][1].session_max_h == 2.0  # a start of its driver later does not end it early


def test_what_an_open_machine_used_since_the_last_reading_is_not_given_twice(world: SimpleNamespace) -> None:
    world.at(spend=5.0).open("gj-7-0", "T4")
    later = time.time() + 2 * 3600
    desk = lending.Desk(ME, "bob", "lab", LAB, Lab(Path(), Path()), clock=lambda: later)
    assert desk._left(loans.load("lab", "bob"), desk._entries()).credit == pytest.approx(0.0, abs=0.01)


def test_a_name_whose_use_is_in_the_book_is_never_opened_again(world: SimpleNamespace) -> None:
    book.write(book.path_of("lab"), book.Entry("gj-7-0", "bob/gj-7-0", "7", "p", "T4", 0.0, 3600.0, rate=0.0, user="bob"))
    with pytest.raises(Refused, match="was opened before"):
        world.at().open("gj-7-0", "T4")


def test_a_used_up_loan_opens_nothing_however_little_is_asked(world: SimpleNamespace) -> None:
    book.write(book.path_of("lab"), book.Entry("gj-6-0", "bob/gj-6-0", "6", "p", "T4", time.time() - 3600, time.time(), rate=5.0, user="bob"))
    with pytest.raises(NoPlace, match="0.00 is left"):
        world.at(spend=0.004).open("gj-7-0", "T4")


def test_a_job_waits_for_the_hours_its_tools_were_told_and_for_enough_of_them_to_work(world: SimpleNamespace) -> None:
    loans.save(loans.Loan("lab", "bob", 0.0, hours=loans.Limit(10.0)))
    world.at(spend=10.0).open("gj-7-0", "T4")
    with pytest.raises(NoPlace, match="this job may use 6.7"):  # at 1.5 an hour, and only 3.3 are not promised
        world.at(spend=10.0).open("gj-8-0", "T4")
    world.at(spend=3.0).open("gj-8-0", "T4")
    loans.save(loans.Loan("lab", "bob", 0.0, hours=loans.Limit(0.15)))
    lent_runs.prune("lab", 0.0, 0.0)
    for run in lent_runs.still_open("lab"):
        guard.end_lent("lab", LAB, Lab(Path(), Path()), run, End.DONE)
    with pytest.raises(NoPlace, match="too few for any work"):
        world.at(spend=0.1).open("gj-13-0", "T4")


@pytest.mark.parametrize(("later_s", "charged_s"), [(48 * 3600, LAB.unwatched_s), (240, 240)])
def test_a_machine_that_is_gone_is_charged_until_a_while_after_its_last_reading(world: SimpleNamespace, later_s: int, charged_s: int) -> None:
    world.at().open("gj-7-0", "T4")
    world.service.open.clear()  # ended from inside, or by the service
    now = time.time()
    guard.lent("lab", LAB, Lab(Path(), Path()), world.queue, clock=lambda: now + later_s, out=lambda _: None)  # this machine was off for two days, or not
    assert lent_runs.load("lab", "gj-7-0").spell.ended is End.LOST
    assert book.read(book.path_of("lab"))["gj-7-0"].used == pytest.approx(1.5 * charged_s / 3600, rel=0.02)


@pytest.mark.parametrize("problem", ["a mistake in the file", ""])
def test_an_account_that_cannot_be_read_is_not_said_to_be_lent_no_more(world: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, problem: str) -> None:
    lab = world.at()
    lab.open("gj-7-0", "T4")
    monkeypatch.setattr(gpu_jobs, "load_site", lambda: dataclasses.replace(world.site, outside={}))
    monkeypatch.setattr(machines.Mine, "problem", lambda *_: problem)
    monkeypatch.setattr(borrowed, "KEPT_S", -1.0)
    assert not machines.gone(f"lab@{ME}", str(borrowed.SOCKETS / ME))
    with pytest.raises(Unreadable):
        lab.attach("gj-7-0", "T4")


def test_nothing_is_opened_for_one_who_hung_up_while_waiting(world: SimpleNamespace) -> None:
    with lent_runs.turn("lab", "opening-bob"):
        connection = borrowed.connect(ME, 5)
        borrowed.send(connection, {"machine": "lab", "words": ["open", "gj-7-0", "T4"], "cap": 2.0})
        time.sleep(0.2)
        connection.close()
    _until(lambda: any("none was opened" in line for line in world.log))
    assert not any(words[0] == "open" for words in world.service.asked)


def test_the_line_that_tests_a_machine_arrives_as_it_was_written(world: SimpleNamespace, monkeypatch: pytest.MonkeyPatch) -> None:
    check = "set -e\n\tnvidia-smi"
    site = dataclasses.replace(world.site, outside={"lab": dataclasses.replace(LAB, accelerators=(dataclasses.replace(LAB.accelerators[0], check=check),))})
    monkeypatch.setattr(gpu_jobs, "load_site", lambda: site)
    assert borrowed.lent_by(ME).machines[0][1].accelerators[0].check == check


def test_a_whole_loan_is_not_refused_for_a_last_digit(world: SimpleNamespace) -> None:
    world.at(spend=5.000000001).open("gj-7-0", "T4")


def test_the_account_and_the_lenders_places_come_before_the_loan(world: SimpleNamespace) -> None:
    world.service.left = 1.0
    with pytest.raises(NoPlace, match="1.00 units free"):
        world.at().open("gj-7-0", "T4")
    assert world.at().credit().left == 1.0
    world.service.left = 100.0
    world.at(spend=1.0).open("gj-7-0", "T4")
    world.at(spend=1.0).open("gj-8-0", "T4")
    assert slurm_job.places_taken("lab", []) == 2  # so the lender's own jobs wait
    loans.save(loans.Loan("lab", "bob", 0.0, loans.Limit(50.0), at_once=1))
    with pytest.raises(NoPlace, match="1 at once"):
        world.at(spend=1.0).open("gj-13-0", "T4")


def test_a_loan_holds_for_its_projects_and_until_its_day(world: SimpleNamespace) -> None:
    loans.save(loans.Loan("lab", "bob", 0.0, projects=("p",)))
    with pytest.raises(Refused, match="for p only, not for q"):
        world.at().open("gj-13-0", "T4")
    lab = world.at()
    loans.save(loans.Loan("lab", "bob", 0.0, until="2020-01-01"))
    with pytest.raises(Refused, match="until 2020-01-01"):
        lab.open("gj-7-0", "T4")


def test_nobody_reaches_a_machine_of_somebody_else(world: SimpleNamespace) -> None:
    lab = world.at()
    lab.open("gj-7-0", "T4")
    world.who.name = "carol"
    for ask in (lab.names, lab.credit, lambda: lab.close("gj-7-0", "T4")):
        with pytest.raises(Refused, match="lends carol nothing"):
            ask()
    loans.save(loans.Loan("lab", "carol", 0.0))
    assert lab.names() == [] and lab.attach("gj-7-0", "T4") is None
    lab.close("gj-7-0", "T4")
    with pytest.raises(Refused, match="was opened before"):
        lab.open("gj-7-0", "T4")
    assert world.service.open == {"gj-7-0": "T4"}


@pytest.mark.parametrize("words", [["names", "x"], ["ssh", "gj-7-0"], ["close", "../x", "T4"], ["open", "gj-7-0\n", "T4"], ["open", "gj-7-0", "T4;x"], [], "names", [1]])
def test_only_the_known_words_are_answered(world: SimpleNamespace, words: object) -> None:
    with borrowed.connect(ME, 5) as connection:
        borrowed.send(connection, {"machine": "lab", "words": words})
        with pytest.raises(Refused, match="does not know|no words"):
            borrowed.answer(connection, 5)
    assert not world.service.asked


@pytest.mark.parametrize("said", [b"[" * 100_000 + b"\n", b'{"answer": {"machines": [{"terms": 1, "table": []}], "nodes": []}}\n', b'{"answer": []}\n', b"\xff\n"])
def test_whatever_a_lender_answers_stops_nothing_here(world: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, said: bytes) -> None:
    monkeypatch.setattr(lending, "handle", lambda connection, _: connection.recv(1000) and connection.sendall(said))
    found = borrowed.lent_by(ME)
    assert not found.machines and found.problem


def test_an_answer_that_never_ends_is_given_up(world: SimpleNamespace, monkeypatch: pytest.MonkeyPatch) -> None:
    def drip(connection: socket.socket, _: object) -> None:
        with contextlib.suppress(OSError):
            for _ in range(40):
                connection.sendall(b"x")
                time.sleep(0.1)

    monkeypatch.setattr(lending, "handle", drip)
    began = time.monotonic()
    with pytest.raises(Unreadable):
        borrowed.ask(ME, "", "loans", timeout=0.5)
    assert time.monotonic() - began < 2


def test_two_accounts_of_one_name_are_not_used_and_no_text_reaches_the_terminal_raw(world: SimpleNamespace, monkeypatch: pytest.MonkeyPatch) -> None:
    real = lending.lent_to
    monkeypatch.setattr(lending, "lent_to", lambda *of: real(*of) | {"machines": real(*of)["machines"] * 2})
    assert "one name" in borrowed.lent_by(ME).problem
    monkeypatch.setattr(lending, "lent_to", real)
    monkeypatch.setattr(lending.sites_view, "unit", lambda *_: "points")
    lent = borrowed.lent_by(ME).machines[0][0]
    assert (lent.limits, lend.said(lent)) == (("at most 5 points",), "at most 5 points; 5.00 points left")  # in the account's own unit
    (answer,) = real(world.who.name, machines.own(world.site), time.time())["machines"]
    assert "unit" not in answer["terms"]  # a program that began before this word was there reads the terms still
    newer = {**answer, "terms": answer["terms"] | {"a_word_of_tomorrow": 1}}
    assert borrowed._parsed(ME, {"machines": [newer], "nodes": []}).machines[0][0] == lent
    monkeypatch.setattr(loans.Loan, "limits", lambda *_: ["\x1b[2J\nfake: a line"])
    assert borrowed.lent_by(ME).machines[0][0].limits == ("?[2J?fake: a line",)


def test_a_socket_of_somebody_else_is_not_believed(world: SimpleNamespace, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(borrowed, "peer", lambda _: 12345)
    with pytest.raises(Unreadable, match="somebody else listens"):
        borrowed.ask(ME, "", "loans", timeout=5)


def test_a_way_is_the_lenders_bridge_with_the_borrowers_key(world: SimpleNamespace, monkeypatch: pytest.MonkeyPatch) -> None:
    lab = world.at()
    machine = lab.open("gj-7-0", "T4")
    assert "ProxyUseFdpass=yes" in machine.there.ssh and str(lab.loan.key()) in machine.there.ssh
    bridge = world.tmp / "bridge"
    bridge.write_text('#!/bin/sh\necho "$@"\ncat\n')
    bridge.chmod(0o755)
    monkeypatch.setattr(Lab, "bridge", lambda self, name, *more: [str(bridge), name, *more])
    key = Path(f"{lab.loan.key()}.pub").read_text().strip()
    with borrowed.connect(ME, 5) as connection:
        borrowed.send(connection, {"machine": "lab", "words": ["way", "gj-7-0"], "key": key})
        assert borrowed.answer(connection, 5) == {}
        assert borrowed.line_of(connection).decode().split()[:2] == ["gj-7-0", "--identity"]
        connection.sendall(b"SSH-2.0\n")
        assert borrowed.line_of(connection) == b"SSH-2.0\n"
    assert (lent_runs.folder("lab") / "gj-7-0.pub").read_text().strip() == key
    for run, bad in (("gj-8-0", key), ("gj-7-0", "ssh-rsa AAAA"), ("gj-7-0", f'{key}\ncommand="x" {key}')):
        with borrowed.connect(ME, 5) as connection:
            borrowed.send(connection, {"machine": "lab", "words": ["way", run], "key": bad})
            with pytest.raises(Refused):
                borrowed.answer(connection, 5)


@pytest.mark.parametrize(("fails", "kind", "told"), [
    (NoPlace("KEY=s3cret"), NoPlace, "no place"), (NoMachine("KEY=s3cret"), NoMachine, "none of this kind"), (Refused("KEY=s3cret"), Refused, "does not give"),
    (SignedOut("KEY=s3cret"), Unreadable, f"{ME} has to sign in"), (Unreadable("KEY=s3cret"), Unreadable, "no answer"), (ValueError("KEY=s3cret"), Unreadable, "journal")])
def test_what_the_service_said_stays_with_the_lender(world: SimpleNamespace, fails: Exception, kind: type[Exception], told: str) -> None:
    world.service.fails = fails
    with pytest.raises(kind, match=told) as heard:
        world.at().open("gj-7-0", "T4")
    assert "s3cret" not in str(heard.value) and any("s3cret" in line for line in world.log)


def _until(there: Callable[[], bool]) -> None:
    end = time.monotonic() + 5
    while not there():
        assert time.monotonic() < end
        time.sleep(0.01)


def test_a_closing_waits_for_the_opening_of_that_machine(world: SimpleNamespace) -> None:
    world.service.slow = threading.Event()
    lab = world.at()
    opening = threading.Thread(target=lab.open, args=("gj-7-0", "T4"))
    opening.start()
    _until(lambda: any(words[0] == "open" for words in world.service.asked))
    closing = threading.Thread(target=lab.close, args=("gj-7-0", "T4"))
    closing.start()
    closing.join(0.3)
    assert closing.is_alive()
    world.service.slow.set()
    opening.join(5)
    closing.join(5)
    assert world.service.open == {} and not lent_runs.still_open("lab")


def test_a_machine_nobody_waits_for_any_more_is_given_back(world: SimpleNamespace) -> None:
    world.service.slow = threading.Event()
    connection = borrowed.connect(ME, 5)
    borrowed.send(connection, {"machine": "lab", "words": ["open", "gj-7-0", "T4"], "cap": 2.0})
    _until(lambda: any(words[0] == "open" for words in world.service.asked))
    connection.close()
    world.service.slow.set()
    _until(lambda: any("nobody waited" in line for line in world.log))
    assert world.service.open == {} and ("close", "gj-7-0", "T4") in world.service.asked and not lent_runs.still_open("lab")


def test_one_person_has_so_many_connections_and_another_has_theirs(world: SimpleNamespace, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(lending, "MOST_AT_ONCE", 2)
    with lending.place(5) as one, lending.place(5) as two, lending.place(5) as three, lending.place(6) as other:
        assert (one, two, three, other) == (True, True, False, True)
    with lending.place(5) as again:
        assert again


def test_a_request_that_comes_byte_by_byte_is_given_up(world: SimpleNamespace, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(lending, "READ_S", 0.3)
    with borrowed.connect(ME, 5) as connection:
        with contextlib.suppress(OSError):
            for _ in range(10):
                connection.sendall(b"x")
                time.sleep(0.1)
        _until(lambda: any("NO: " in line for line in world.log))


def test_the_borrower_is_told_the_places_they_could_have_and_the_measured_rate(world: SimpleNamespace, monkeypatch: pytest.MonkeyPatch) -> None:
    def seen() -> Outside:
        return borrowed.lent_by(ME).machines[0][1]

    assert (seen().max_open, seen().accelerator("T4").rate) == (2, 1.25)
    world.at().open("gj-7-0", "T4")
    assert (seen().max_open, seen().accelerator("T4").rate) == (2, 1.5)
    monkeypatch.setattr(slurm_job, "places_taken", lambda *_: 2)  # the lender's own job has the other
    assert seen().max_open == 1
    world.at().close("gj-7-0", "T4")
    assert seen().max_open == 0


@pytest.mark.parametrize("change", [{"tool": "/bin/x"}, {"env_file": "/x"}, {"torch_python": "x"}, {"kind": "kaggle"}, {"kind": "pull"}, {"nonsense": 1}])
def test_a_table_that_names_a_command_or_another_kind_is_not_used(world: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, change: dict[str, object]) -> None:
    real = lending.table_of
    monkeypatch.setattr(lending, "table_of", lambda *of: real(*of) | change)
    found = borrowed.lent_by(ME)
    assert not found.machines and found.problem


# -- the guard ----------------------------------------------------------------------------------------------------------


def test_the_guard_gives_back_a_borrowers_machine_nobody_looks_after_or_that_used_its_part(world: SimpleNamespace) -> None:
    world.at().open("gj-7-0", "T4")
    world.at().open("gj-8-0", "T4")
    now = time.time()

    def step(later: float, queue: list | None) -> int:
        return guard.lent("lab", LAB, Lab(Path(), Path()), queue, clock=lambda: now + later, out=lambda _: None)

    assert [step(600, world.queue), step(700, None), step(800, []), step(2500, [])] == [0, 0, 0, 0]  # slurm's silence is no absence
    assert book.read(book.path_of("lab"))["gj-7-0"].used == pytest.approx(1.5 * 2500 / 3600, rel=0.01)
    assert step(2700, [world.queue[0]]) == 1 and world.service.open == {"gj-7-0": "T4"}  # 8 without its job for over 30 minutes
    assert step(2 / 1.5 * 3600 + 800, world.queue) == 0  # its cap is used, and its driver has a while to end it
    assert step(2 / 1.5 * 3600 + 1000, None) == 1 and world.service.open == {}  # that needs no slurm
    assert lent_runs.load("lab", "gj-7-0").spell.ended is End.GUARD


def test_a_machine_whose_opening_was_cut_short_is_found_or_forgotten(world: SimpleNamespace) -> None:
    world.service.fails = Unreadable("no answer")
    with pytest.raises(Unreadable):
        world.at().open("gj-7-0", "T4")
    world.service.open["gj-7-0"] = "T4"  # it was lent after all
    assert guard.lent("lab", LAB, Lab(Path(), Path()), world.queue, out=lambda _: None) == 0
    assert lent_runs.load("lab", "gj-7-0").opened


def test_a_borrowers_machine_is_no_stranger_to_the_lender(world: SimpleNamespace) -> None:
    world.at().open("gj-7-0", "T4")
    provider = SimpleNamespace(names=lambda _: ["gj-7-0", ""], close=None)
    assert guard.strangers("lab", (), provider) == [""]


# -- the commands -------------------------------------------------------------------------------------------------------


def commands(*words: str) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    lend.add_parsers(parser.add_subparsers(dest="action"))
    return parser.parse_args(words)


def ok(argv: list[str], **_: object) -> subprocess.CompletedProcess:
    return subprocess.CompletedProcess(argv, 0, "", "")


def test_what_is_lent_is_in_the_borrowers_pool_and_goes_when_taken_back(world: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture) -> None:
    monkeypatch.setattr(borrowed, "lenders", lambda: [ME])
    name, own = f"lab@{ME}", machines.own(world.site)
    monkeypatch.setattr(site_config, "is_admin", lambda *_: False)
    seen = machines.mine(world.site)
    assert name not in seen.site.outside and [terms.name for terms in machines.offers(seen)] == [name]  # a stranger's: only an offer
    assert not machines.choose(f"other@{ME}") and machines.choose(name)
    seen = machines.mine(world.site)
    assert seen.site.outside[name].access.owner == ME and name not in seen.leaving and not machines.offers(seen)
    world.at().open("gj-7-0", "T4")
    lend.take_back(commands("take-back", "lab", "--from", "bob"), own, ME, ok)
    assert "1 machine(s) open for them stay" in capsys.readouterr().out
    assert machines.mine(world.site).leaving == {name}  # its job still finds the table
    assert machines.table_for(world.site, Outside, name, seen.site.outside[name].access.file).kind is OutsideKind.COLAB
    with pytest.raises(Refused, match="taken back"):
        world.at().open("gj-8-0", "T4")
    lend.take_back(commands("take-back", "lab", "--from", "bob", "--stop"), own, ME, ok)
    assert world.service.open == {} and loans.load("lab", "bob") is None and name not in machines.mine(world.site).site.outside
    file = seen.site.outside[name].access.file
    with pytest.raises(machines.NotLent, match="no more"):
        machines.table_for(world.site, Outside, name, file)
    assert machines.gone(name, file)

    def silent(*_: object) -> None:
        raise Unreadable("silent")

    monkeypatch.setattr(borrowed, "connect", silent)
    assert not machines.gone(name, file)  # silence is no answer


def test_an_admins_account_is_in_the_pool_unasked_with_the_sites_own_refusals(world: SimpleNamespace, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(borrowed, "lenders", lambda: [ME])
    monkeypatch.setattr(site_config, "is_admin", lambda _, user: user == ME)
    site = dataclasses.replace(world.site, outside={"lab": dataclasses.replace(LAB, repos_refused=("github.com/x",))})
    found = machines.mine(site).site.outside[f"lab@{ME}"]
    assert found.repos_refused == ("github.com/x",) and found.max_open == 2


def test_the_limits_of_a_lent_node_count_unasked_but_only_from_its_owner(world: SimpleNamespace, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(borrowed, "lenders", lambda: [ME])
    monkeypatch.setattr(site_config, "is_admin", lambda *_: False)
    loans.save(loans.Loan("lap", "bob", 0.0, at_once=1))

    def seen(owner: str) -> machines.Mine:
        node = dataclasses.replace(world.site.nodes[0], name="lap", part_time=True, access=site_config.Access(owner))
        site = dataclasses.replace(world.site, nodes=(node,))
        monkeypatch.setattr(gpu_jobs, "load_site", lambda: site)
        return machines.mine(site)

    mine = seen(ME)
    assert [terms.at_once for terms in mine.nodes["lap"]] == [1] and not mine.lent  # their account stays an offer
    assert not seen("carol").nodes


def test_the_first_site_that_names_an_offer_makes_it_ones_own_and_one_nobody_lends_is_refused(world: SimpleNamespace, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(borrowed, "lenders", lambda: [ME])
    monkeypatch.setattr(site_config, "is_admin", lambda *_: False)
    assert f"lab@{ME}" in submit.own_machine(world.site, f"lab@{ME}").outside
    monkeypatch.setattr(borrowed, "FRESH_S", 60.0)  # an answer is used again for a while
    world.at(spend=1.0).open("gj-7-0", "T4")
    loans.save(dataclasses.replace(loans.load("lab", "bob"), ended=1.0))
    borrowed.lent_by(ME, afresh=True)
    with pytest.raises(submit.Refused, match="lends it to you no more"):
        submit.own_machine(world.site, f"lab@{ME}")
    loans.save(dataclasses.replace(loans.load("lab", "bob"), ended=0.0))  # lent again: that counts at once
    assert f"lab@{ME}" in submit.own_machine(world.site, f"lab@{ME}").outside
    for name in (f"other@{ME}", "lab@carol"):
        with pytest.raises(submit.Refused, match="lends you nothing called"):
            submit.own_machine(world.site, name)


def test_a_job_whose_account_was_taken_back_ends_instead_of_waiting() -> None:
    calls: list[str] = []
    job = SimpleNamespace(spells=list, leave=calls.append, park=lambda *_: calls.append("parked") or True)
    assert outside_run.refused(job, work(), "no more") == Exit.REFUSED and not calls
    assert outside_run.refused(job, dataclasses.replace(work(), placed=True), "no more") == 0 and calls == ["no more", "parked"]


def test_a_borrowers_machine_is_named_when_the_accounts_file_is_gone_or_wrong(world: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture) -> None:
    world.at().open("gj-7-0", "T4")
    assert credit.run_guard(dataclasses.replace(world.site, outside={})) == 1 and "gj-7-0, lent to bob" in capsys.readouterr().err
    (lent_runs.folder("lab") / "gj-8-0.json").write_text("{}")  # damaged: it is named, and stops no other account's turn
    seen: list[str] = []
    monkeypatch.setattr(guard, "accounts", lambda _: [("lab", ""), ("other", "/gone")])
    monkeypatch.setattr(guard, "prune", lambda name, *_, **__: seen.append(name))
    assert credit.run_guard(world.site) == 1 and seen == ["other"] and "gj-8-0.json cannot be read (KeyError" in capsys.readouterr().err


def test_a_damaged_record_of_ones_own_stops_no_other_accounts_guard(world: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture) -> None:
    folder = files.save_work(dataclasses.replace(work(), site="lab")).parent
    (folder / "machines.json").write_text("{}")
    seen: list[str] = []
    monkeypatch.setattr(guard, "accounts", lambda _: [("lab", ""), ("other", "/gone")])
    monkeypatch.setattr(guard, "prune", lambda name, *_, **__: seen.append(name))
    assert credit.run_guard(world.site) == 1 and seen == ["other"] and "a record of it cannot be read (KeyError" in capsys.readouterr().err


def test_a_borrowers_records_end_once_the_owner_says_it_is_lent_no_more(world: SimpleNamespace, monkeypatch: pytest.MonkeyPatch) -> None:
    file, name = str(borrowed.SOCKETS / ME), f"lab@{ME}"
    mine = dataclasses.replace(work(), site=name, machine_file=file)
    folder = files.save_work(mine).parent
    files.save_spells(folder, "7", [Spell("gj-7-0", "T4", 1.0)])
    loans.forget(loans.load("lab", "bob"))
    monkeypatch.setattr(slurm_job, "submissions", lambda *_: iter(()))
    assert credit.run_guard(world.site) == 0 and files.spells(folder)[1][0].ended is End.LOST


def test_only_ones_own_can_be_lent_and_not_a_computer_jobs_run_on_as_its_owner(world: SimpleNamespace) -> None:
    node = dataclasses.replace(world.site.nodes[0], name="lap", part_time=True, access=site_config.Access("carol"))
    outside = {"mac": dataclasses.replace(LAB, kind=OutsideKind.PULL), "batch": dataclasses.replace(LAB, kind=OutsideKind.KAGGLE)}
    mine = machines.Mine(dataclasses.replace(world.site, outside=outside, nodes=(node,)))
    for name, why in (("mac", "could read everything"), ("batch", "holds a token"), ("lap", "ask carol"), ("none", "no machine"), ("x@carol", "only its owner")):
        with pytest.raises(Refused, match=why):
            lend.lend(commands("lend", name, "--to", "root"), mine, ME, ok)


def test_another_slurm_is_not_lent_but_told_of(world: SimpleNamespace, capsys: pytest.CaptureFixture) -> None:
    far = site_config.Remote("h", "r", setup="module load x", submit_command="s")
    mine = machines.Mine(dataclasses.replace(world.site, remotes={"far": far}))
    assert lend.lend(commands("lend", "far", "--to", "root"), mine, ME, ok) == 0 and loans.load("far", "root") is None
    line = capsys.readouterr().out.splitlines()[-1].strip()
    asked = pool.parser().parse_args(shlex.split(line)[1:])
    assert (asked.host, asked.root, asked.setup, asked.submit_command) == ("h", "r", "module load x", "s")


def test_an_account_is_lent_only_once_its_owners_service_answers(world: SimpleNamespace) -> None:
    mine = machines.own(world.site)
    lend.lend(commands("lend", "lab", "--to", "root", "--credit", "3"), mine, ME, ok)
    assert loans.load("lab", "root").credit == loans.Limit(3.0)
    os.rename(borrowed.SOCKETS / ME, borrowed.SOCKETS / "aside")
    try:
        with pytest.raises(Refused, match="an admin deletes it"):
            lend.lend(commands("lend", "lab", "--to", "daemon"), mine, ME, ok)
    finally:
        os.rename(borrowed.SOCKETS / "aside", borrowed.SOCKETS / ME)
    assert loans.load("lab", "daemon") is None


def test_a_file_of_somebody_else_in_the_sockets_place_is_named_before_systemd_fails_on_it(world: SimpleNamespace, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(lend.pwd, "getpwnam", lambda _: SimpleNamespace(pw_uid=-1))
    ran: list[list[str]] = []
    with pytest.raises(Refused, match="somebody else's file.*an admin deletes it"):
        lend.lend(commands("lend", "lab", "--to", "root"), machines.own(world.site), ME, lambda argv, **_: ran.append(argv) or ok(argv))
    assert not ran


def test_a_node_is_lent_by_its_group_and_nothing_is_kept_when_that_fails(world: SimpleNamespace, monkeypatch: pytest.MonkeyPatch) -> None:
    node = dataclasses.replace(world.site.nodes[0], name="lap", part_time=True, access=site_config.Access(ME))
    mine = machines.Mine(dataclasses.replace(world.site, nodes=(node,), part_time_group="g"))
    members: set[str] = set()
    monkeypatch.setattr(site_config, "in_group", lambda _, user: user in members)
    ran: list[list[str]] = []

    def no(argv: list[str], **_: object) -> subprocess.CompletedProcess:
        ran.append(argv)
        return subprocess.CompletedProcess(argv, int("gpasswd" in argv), "", "")

    two = dataclasses.replace(mine.site, nodes=(node, dataclasses.replace(node, name="top", access=site_config.Access("carol"))))
    with pytest.raises(Refused, match="would lend them all"):
        lend.lend(commands("lend", "lap", "--to", "root"), machines.Mine(two), ME, ok)
    with pytest.raises(Refused, match="sudo gpasswd -a root g"):
        lend.lend(commands("lend", "lap", "--to", "root", "--hours", "5/week"), mine, ME, no)
    assert loans.load("lap", "root") is None
    lend.lend(commands("lend", "lap", "--to", "root", "--hours", "5/week"), mine, ME, ok)
    assert loans.load("lap", "root").limits("") == ["at most 5 hours a week"]
    members.add("root")
    lend.take_back(commands("take-back", "lap", "--from", "root"), mine, ME, lambda argv, **_: ran.append(argv) or ok(argv))
    assert ["gpasswd", "-d", "root", "g"] in ran and loans.load("lap", "root") is None


def test_the_page_says_to_whom_a_machine_is_lent_and_what_is_left(world: SimpleNamespace) -> None:
    world.at().open("gj-7-0", "T4")
    account = pool_view.pool(machines.own(world.site), ME, [], now=time.time()).accounts[0]
    (line,) = account.terms.loans
    assert (account.open_here, account.open_lent, [o.lent for o in account.offers if o.name == "T4"]) == (0, 1, [("bob",)])  # a borrower's machine takes a place too
    assert line.startswith("lent to bob; at most 5 units; 5.00 units left; ") and line.endswith("1 open now")


def test_an_admin_is_told_the_name_and_kind_of_others_machines_and_no_forged_ones(world: SimpleNamespace, monkeypatch: pytest.MonkeyPatch) -> None:
    folder = world.tmp / "told"
    folder.mkdir()
    monkeypatch.setattr(private_machines, "_folder", lambda: folder)
    mine = dataclasses.replace(machines.own(world.site), own=frozenset({"lab", "far"}))
    private_machines.tell(mine)
    told = folder / f"{ME}.json"
    assert told.stat().st_mode & 0o777 == 0o640 and not list(private_machines.everybodys())  # one's own stand on the page already
    (folder / "root.json").write_text('{"fake": "colab"}')  # not root's
    (folder / "daemon.json").symlink_to(told)
    pipe = folder / "carol.json"
    os.mkfifo(pipe)
    monkeypatch.setattr(gpu_jobs, "current_user", lambda: "carol")
    private_machines.tell(mine)  # somebody put it there so that this waits for ever
    assert [(one.owner, one.name, one.kind) for one in private_machines.everybodys()] == [(ME, "far", "slurm"), (ME, "lab", "colab")]


def test_a_nodes_limits_leave_it_out_for_the_borrower() -> None:
    terms = borrowed.Terms("lap", "carol", hours=1.0, at_once=1, projects=("p",))
    running = gpu_jobs.QueuedJob("5", "part_time", "RUNNING", "", "p:resume:x", user="bob", node="lap")
    assert lend.node_refusal(terms, "bob", "p", []) == ""
    assert "at once" in lend.node_refusal(terms, "bob", "p", [running])
    assert "for p only" in lend.node_refusal(terms, "bob", "q", [])
    assert "used up" in lend.node_refusal(dataclasses.replace(terms, hours=0.0), "bob", "p", [])


def test_a_spell_keeps_its_place_in_the_record(world: SimpleNamespace) -> None:
    run = lent_runs.LentRun("bob", "7", "p", Spell("gj-7-0", "T4", 1.0, rate=1.0), 2.0, None, True)
    lent_runs.keep("lab", run, 3601.0)
    assert lent_runs.load("lab", "gj-7-0") == run and run.promised(3601.0) == (1.0, 1.0)
    assert Credit(1.0, "units", 0).left == 1.0
