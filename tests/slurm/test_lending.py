"""loans.py, lending.py, lend.py and outside/{borrowed,lent,lent_runs}.py: an account lent to somebody else, over a real socket. The lender is
whoever runs the tests; the service takes the caller for `who.name`, since one process has one uid."""

from __future__ import annotations

import argparse
import base64
import dataclasses
import json
import socket
import subprocess
import threading
import time
from collections.abc import Iterator
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import gpu_jobs
import lend
import lending
import loans
import machines
import pytest
import site_config
from outside import book, borrowed, guard, kaggle_run, lenders, lent_runs, slurm_job
from outside.colab import Colab
from outside.driver import End, Spell
from outside.kaggle import SAVE_S, Kaggle
from outside.provider import (
    Credit,
    NoMachine,
    NoPlace,
    Provider,
    Refused,
    Unreadable,
    Work,
)
from site_config import Accelerator, Outside, OutsideKind, Runs

ME = gpu_jobs.current_user()
LAB = Outside(OutsideKind.COLAB, (Accelerator("T4", Runs.CUDA, 2, 12.0, 15.0, rate=1.0), Accelerator("L4", Runs.CUDA, 8, 50.0, 22.0, rate=3.0)), max_open=2,
              tool="~/secret-tool", env_file="~/secret-env")
BATCH = dataclasses.replace(LAB, kind=OutsideKind.KAGGLE)


class Service:
    """The service itself, behind the lender's sign-in."""

    def __init__(self) -> None:
        self.open: dict[str, str] = {}
        self.left, self.asked, self.fails = 100.0, [], None

    def ask(self, *words: str, timeout: float | None = None) -> dict[str, object]:
        self.asked.append(words)
        match words:
            case ["credit", *_]:
                rate = {"T4": 1.5, "L4": 2.7}
                return {"left": self.left, "open": len(self.open), "rate": sum(rate[kind] for kind in self.open.values()), "refreshes_at": None}
            case ["open", name, kind]:
                if self.fails:
                    raise self.fails
                self.open[name] = kind
                return {"endpoint": "e"}
            case ["push", name, kind, *_]:
                self.open[name] = kind
                return {}
            case ["find", name, *_]:
                return ({"endpoint": "e"} if len(words) > 2 else {"run": True, "data": True}) if name in self.open else {}
            case ["close", name, *_]:
                self.open.pop(name, None)
                return {}
            case ["upload", _, folder]:
                self.asked.append(("pack", Path(folder, kaggle_run.PACK).read_bytes()))
                return {}
            case ["state", name]:
                return {"phase": "runs" if name in self.open else "none"}
            case ["log", *_]:
                return {"log": base64.b64encode(b"said").decode()}
            case ["bring", _, file, folder]:
                Path(folder, file).write_bytes(b"results" * 1000)
                return {"there": True}
        raise AssertionError(words)


class Lab(Colab):
    service: Service

    def _ask(self, *words: str, timeout: float | None = None) -> dict[str, object]:
        return self.service.ask(*words, timeout=timeout)


class Batch(Kaggle):
    service: Service

    def _ask(self, *words: str, timeout: float | None = None) -> dict[str, object]:
        return self.service.ask(*words, timeout=timeout)


def work(spend: float | None = 2.0) -> Work:
    return Work(id="w", project="p", site="lab", command=("x",), accelerators=("T4",), code=Path(), files=(), roots=(), names=(), python=(), repo=Path(),
                workdir=".", spend=spend)


@pytest.fixture
def world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[SimpleNamespace]:
    """The lender's account `lab` (and `batch`), lent to bob, whose jobs 7 and 8 run for it; carol has a job too, and no loan."""
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    service, who = Service(), SimpleNamespace(name="bob")
    Lab.service = Batch.service = service
    site = dataclasses.replace(gpu_jobs.load_site(), outside={"lab": LAB, "batch": BATCH}, remotes={})
    monkeypatch.setattr(gpu_jobs, "load_site", lambda: site)

    def job(number: str, user: str = "bob", state: str = "RUNNING", at: str = "lab", project: str = "p") -> gpu_jobs.QueuedJob:
        return gpu_jobs.QueuedJob(number, "cpu", state, "", f"{project}:resume:x", outside=f"{at}@{ME}", user=user)

    queue = [job("7"), job("8"), job("9", "carol"), job("10", state="PENDING"), job("11", at="other"), job("12", at="batch"), job("13", project="q")]
    monkeypatch.setattr(gpu_jobs, "read_queue", lambda *_: queue)
    monkeypatch.setattr(slurm_job, "submissions", lambda *_: iter(()))
    real = lenders.lender

    def lender(name: str, there: Outside, for_work: Work | None = None) -> Provider:
        if borrowed.owner_of(there.access.file):
            return real(name, there, for_work)
        return Batch(Path(), Path()) if there.kind is OutsideKind.KAGGLE else Lab(Path(), Path())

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
    loans.save(loans.Loan("batch", "bob", 0.0, hours=loans.Limit(3.0)))

    def at(name: str = "lab", spend: float | None = 2.0) -> Provider:
        found = borrowed.lent_by(ME)
        assert not found.problem, found.problem
        terms, there = next(one for one in found.machines if one[0].machine == name)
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
    assert lab.credit().left == 5.0 and lab.credit().note == f"lent by {ME}; at most 5 of credit"
    assert lab.attach("gj-7-0", "T4") is None and lab.offered is not None
    lab.open("gj-7-0", "T4")
    assert world.service.open == {"gj-7-0": "T4"} and lab.names() == ["gj-7-0"] and lab.attach("gj-7-0", "T4")
    entry = book.read(book.path_of("lab"))["gj-7-0"]
    assert (entry.user, entry.job, entry.project, entry.rate, entry.measured) == ("bob", "7", "p", 1.5, True)
    lab.close("gj-7-0", "T4")
    assert world.service.open == {} and lent_runs.load("lab", "gj-7-0").spell.ended is End.DONE
    assert any("bob: lab open gj-7-0 T4: yes" in line for line in world.log)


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
    with pytest.raises(Refused, match="was given back"):
        lab.open("gj-7-0", "T4")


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
    with pytest.raises(Refused, match="no job 7 of carol|was given back"):
        lab.open("gj-7-0", "T4")
    assert world.service.open == {"gj-7-0": "T4"}


@pytest.mark.parametrize("words", [["names", "x"], ["ssh", "gj-7-0"], ["close", "../x", "T4"], ["open", "gj-7-0\n", "T4"], ["open", "gj-7-0", "T4;x"], [], "names", [1]])
def test_only_the_known_words_are_answered(world: SimpleNamespace, words: object) -> None:
    with borrowed.connect(ME, 5) as connection:
        borrowed.send(connection, {"machine": "lab", "words": words})
        with pytest.raises(Refused, match="does not know|no words"):
            borrowed.answer(connection)
    assert not world.service.asked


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
        assert borrowed.answer(connection)["answer"] == {}
        assert borrowed.line_of(connection).decode().split()[:2] == ["gj-7-0", "--identity"]
        connection.sendall(b"SSH-2.0\n")
        assert borrowed.line_of(connection) == b"SSH-2.0\n"
    assert (lent_runs.folder("lab") / "gj-7-0.pub").read_text().strip() == key
    for run, bad in (("gj-8-0", key), ("gj-7-0", "ssh-rsa AAAA"), ("gj-7-0", f'{key}\ncommand="x" {key}')):
        with borrowed.connect(ME, 5) as connection:
            borrowed.send(connection, {"machine": "lab", "words": ["way", run], "key": bad})
            with pytest.raises(Refused):
                borrowed.answer(connection)


def test_a_run_sent_whole_goes_through_with_its_files_and_ends_with_the_loan(world: SimpleNamespace) -> None:
    batch, pack, home = world.at("batch", spend=None if not BATCH.spend_required else 50.0), world.tmp / "pack", world.tmp / "home"
    pack.mkdir()
    home.mkdir()
    (pack / kaggle_run.PACK).write_bytes(b"code" * 5000)
    (pack / "run.py").write_text("print()")
    assert batch._ask("find", "gj-12-0") == {"run": False, "data": False}
    batch._ask("upload", "gj-12-0", str(pack), timeout=5)
    assert ("pack", b"code" * 5000) in world.service.asked
    batch._ask("push", "gj-12-0", "T4", "99999", str(pack / "run.py"))
    pushed = next(words for words in world.service.asked if words[0] == "push")
    assert int(pushed[3]) == pytest.approx(3 * 3600 + SAVE_S, abs=2)  # three hours were lent
    assert batch.attach("gj-12-0", "T4").log(0) == b"said"
    assert batch._ask("bring", "gj-12-0", "results-0.tar", str(home), timeout=5)["there"]
    assert (home / "results-0.tar").read_bytes() == b"results" * 1000


# -- the guard ----------------------------------------------------------------------------------------------------------


def test_the_guard_gives_back_a_borrowers_machine_nobody_looks_after_or_that_used_its_part(world: SimpleNamespace) -> None:
    world.at().open("gj-7-0", "T4")
    world.at().open("gj-8-0", "T4")
    now = time.time()

    def step(later: float, queue: list | None) -> int:
        return guard.lent("lab", LAB, Lab(Path(), Path()), queue, clock=lambda: now + later, out=lambda _: None, cancelled=lambda _: False)

    assert [step(600, world.queue), step(700, None), step(800, []), step(2500, [])] == [0, 0, 0, 0]  # slurm's silence is no absence
    assert book.read(book.path_of("lab"))["gj-7-0"].used == pytest.approx(1.5 * 2500 / 3600, rel=0.01)
    assert step(2700, [world.queue[0]]) == 1 and world.service.open == {"gj-7-0": "T4"}  # 8 without its job for over 30 minutes
    assert step(2 / 1.5 * 3600 + 800, world.queue) == 0  # its cap is used, and its driver has a while to end it
    assert step(2 / 1.5 * 3600 + 1000, world.queue) == 1 and world.service.open == {}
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
    assert guard.strangers("lab", provider) == [""]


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
    assert seen.site.outside[name].access.owner == ME and name in seen.unasked and name not in seen.leaving
    world.at().open("gj-7-0", "T4")
    lend.take_back(commands("take-back", "lab", "--from", "bob"), own, ME, ok)
    assert "1 machine(s) open for them stay" in capsys.readouterr().out
    assert machines.mine(world.site).leaving == {name}  # its job still finds the table
    assert machines.table_for(world.site, Outside, name, seen.site.outside[name].access.file).kind is OutsideKind.COLAB
    with pytest.raises(Refused, match="taken back"):
        world.at().open("gj-8-0", "T4")
    lend.take_back(commands("take-back", "lab", "--from", "bob", "--stop"), own, ME, ok)
    assert world.service.open == {} and loans.load("lab", "bob") is None and name not in machines.mine(world.site).site.outside
    with pytest.raises(site_config.SiteError, match="no more"):
        machines.table_for(world.site, Outside, name, seen.site.outside[name].access.file)


def test_only_ones_own_can_be_lent_and_not_a_computer_jobs_run_on_as_its_owner(world: SimpleNamespace) -> None:
    pull, other = dataclasses.replace(LAB, kind=OutsideKind.PULL), site_config.Remote("h", "r", access=site_config.Access("carol"))
    mine = machines.Mine(dataclasses.replace(world.site, outside={"mac": pull}, remotes={"far": other}))
    for name, why in (("mac", "could read everything"), ("far", "ask carol"), ("none", "no machine"), ("x@carol", "only its owner")):
        with pytest.raises(Refused, match=why):
            lend.lend(commands("lend", name, "--to", "root"), mine, ME, ok)


def test_a_node_is_lent_by_its_group_and_nothing_is_kept_when_that_fails(world: SimpleNamespace, monkeypatch: pytest.MonkeyPatch) -> None:
    node = dataclasses.replace(world.site.nodes[0], name="lap", part_time=True, access=site_config.Access(ME))
    mine = machines.Mine(dataclasses.replace(world.site, nodes=(node,), part_time_group="g"))
    members: set[str] = set()
    monkeypatch.setattr(site_config, "in_group", lambda _, user: user in members)
    ran: list[list[str]] = []

    def no(argv: list[str], **_: object) -> subprocess.CompletedProcess:
        ran.append(argv)
        return subprocess.CompletedProcess(argv, int("gpasswd" in argv), "", "")

    with pytest.raises(Refused, match="sudo gpasswd -a root g"):
        lend.lend(commands("lend", "lap", "--to", "root", "--hours", "5/week"), mine, ME, no)
    assert loans.load("lap", "root") is None
    lend.lend(commands("lend", "lap", "--to", "root", "--hours", "5/week"), mine, ME, ok)
    assert loans.load("lap", "root").limits == ["at most 5 hours a week"]
    members.add("root")
    lend.take_back(commands("take-back", "lap", "--from", "root"), mine, ME, lambda argv, **_: ran.append(argv) or ok(argv))
    assert ["gpasswd", "-d", "root", "g"] in ran and loans.load("lap", "root") is None


def test_a_nodes_limits_leave_it_out_for_the_borrower() -> None:
    terms = borrowed.Terms("lap", "carol", hours=1.0, at_once=1, projects=("p",))
    running = gpu_jobs.QueuedJob("5", "part_time", "RUNNING", "", "p:resume:x", user="bob", node="lap")
    assert lend.node_refusal(terms, "bob", "p", []) == ""
    assert "at once" in lend.node_refusal(terms, "bob", "p", [running])
    assert "for p only" in lend.node_refusal(terms, "bob", "q", [])
    assert "used up" in lend.node_refusal(dataclasses.replace(terms, hours=0.0), "bob", "p", [])


def test_a_spell_keeps_its_place_in_the_record(world: SimpleNamespace) -> None:
    run = lent_runs.LentRun("bob", "7", "p", Spell("gj-7-0", "T4", 1.0, rate=1.0), 2.0, None, True)
    lent_runs.keep("lab", LAB, run, 3601.0)
    assert lent_runs.load("lab", "gj-7-0") == run and run.promised(3601.0) == (1.0, 0.0)
    assert Credit(1.0, "units", 0).left == 1.0
