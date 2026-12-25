"""outside/guard.py and credit.py: which machines are given back, when, and what the credit report says."""

from __future__ import annotations

import dataclasses
import json
import os
from pathlib import Path
from types import SimpleNamespace

import credit
import fetch_record
import gpu_jobs
import machines
import pauses
import pytest
import site_config
from outside import (
    balances,
    book,
    files,
    guard,
    lenders,
    slurm_job,
    submission,
)
from outside.driver import End, Spell, Why
from outside.provider import Credit, NotCopied, Phase, Status, Unreadable, Work
from outside.slurm_job import PARKED, SlurmJob, own_pause

SITE = site_config.Outside(site_config.OutsideKind.COLAB, (site_config.Accelerator("T4", site_config.Runs.CUDA, 2, 12.0),), unwatched_s=900)


class Service:
    def __init__(self, *open_now: str, live: bool = True) -> None:
        self.open_now, self.goes_on_alone, self.results_while_running, self.seen, self.dead = list(open_now), not live, live, [], False
        self.status = Status(Phase.RUNNING)

    def attach(self, name: str, accelerator: str) -> Service | None:
        if self.dead:
            raise Unreadable("no answer")
        return self if name in self.open_now else None

    def offered(self) -> None:
        return None

    def names(self, ours: object = ()) -> list[str]:
        return self.open_now

    def close(self, name: str, accelerator: str) -> None:
        self.open_now = [n for n in self.open_now if n != name]

    def credit(self) -> Credit:
        return Credit(9.0, "units", len(self.open_now))

    def poll(self) -> Status:
        return self.status

    def stop(self, grace_s: float) -> None:
        self.seen.append("stop")

    def fetch(self, work: Work, *, ended: bool, limit_s: float | None = None) -> None:
        self.seen += [here for _, here in work.fetch]

    def log(self, offset: int) -> bytes:
        return b"the tail"[offset:offset + 3]


def job(number: str, state: str = "RUNNING") -> gpu_jobs.QueuedJob:
    return gpu_jobs.QueuedJob(number, "cpu", state, "", "p:resume:x", outside="c", user=gpu_jobs.current_user())


@pytest.fixture
def folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    work = Work(id="w", project="p", site="c", command=("x",), accelerators=("T4",), code=tmp_path, files=(), roots=(), names=(), python=(),
                repo=tmp_path, workdir=".", fetch=(("out", str(tmp_path / "out")),), spend=5.0)
    folder = files.save_work(work).parent
    files.save_spells(folder, "7", [Spell("gj-7-0", "T4", 0.0, rate=1.5, until=9e9)])
    return folder


def test_a_machine_is_given_back_only_after_its_job_had_no_driver_for_the_grace(folder: Path, tmp_path: Path) -> None:
    service = Service("gj-7-0", "")
    at = [0.0]

    def step(queue: list | None) -> int:
        at[0] += 600
        return guard.step("c", SITE, service, queue, clock=lambda: at[0], out=lambda _: None)

    assert [step([job("7")]), step([job("7", "PENDING")]), step(None), step([job("7")])] == [0, 0, 0, 0]  # started again in time
    assert [step([job("7", "PENDING")]), step([])] == [0, 0]  # the wait starts anew; slurm's silence never counts as an absence
    assert step([job("8")]) == 1 and service.open_now == [""]  # the one opened in a browser stays
    assert service.seen == ["stop", str(tmp_path / "out.recovered-7")]  # beside the results: a newer run may be writing there
    assert files.spells(folder)[1][0].ended is End.GUARD and (folder / "gj-7-0.log").read_bytes() == b"the tail"
    assert book.read(book.path_of("c"))["gj-7-0"].used == pytest.approx(1.5 * at[0] / 3600)
    assert step([]) == 0


def test_a_job_still_in_the_queue_gets_its_results_in_place_and_its_commands_own_code(folder: Path, tmp_path: Path) -> None:
    files.save_spells(folder, "7", [Spell("gj-7-0", "T4", 0.0, until=9e9)])
    service = Service("gj-7-0")
    service.status = Status(Phase.ENDED, 5)
    assert [guard.step("c", SITE, service, [job("7", "PENDING")], clock=lambda now=now: now, out=lambda _: None) for now in (1.0, 1000.0)] == [0, 1]
    assert service.seen == [str(tmp_path / "out")]  # not stopped, and nobody else writes there: the job itself waits
    assert (files.spells(folder)[1][0].ended, files.spells(folder)[1][0].exit) == (End.DONE, 5)
    files.save_spells(folder, "7", [Spell("gj-7-0", "T4", 0.0, until=9e9)])
    service = Service("gj-7-0")
    service.status, service.fetch = Status(Phase.ENDED, 0), lambda *_, **__: (_ for _ in ()).throw(NotCopied("disk full"))
    assert [guard.step("c", SITE, service, [job("7", "PENDING")], clock=lambda now=now: now, out=lambda _: None) for now in (1.0, 1000.0)] == [0, 1]
    assert files.spells(folder)[1][0].ended is End.NOT_HOME  # never "done" without its results
    files.save_spells(folder, "7", [Spell("gj-7-1", "T4", 0.0)])  # its driver was gone before any work started there
    service = Service("gj-7-1")
    service.status = Status(Phase.UNSTARTED)
    assert [guard.step("c", SITE, service, [], clock=lambda now=now: now, out=lambda _: None) for now in (1.0, 1000.0)] == [0, 1]
    assert files.spells(folder)[1][0].ended is End.NOT_OPENED


def test_a_machine_a_job_left_behind_is_given_back_while_the_job_runs_elsewhere(folder: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Two are open: one the job worked on, and one opened to go to; the job is at work in another folder now, or on this machine."""
    files.save_spells(folder, "7", [Spell("gj-7-0", "T4", 0.0, until=9e9), Spell("gj-7-1", "L4", 5.0)])
    service = Service("gj-7-0", "gj-7-1")
    monkeypatch.setattr(files, "of_job", lambda _: folder)
    assert [guard.step("c", SITE, service, [job("7")], clock=lambda now=now: now, out=lambda _: None) for now in (1.0, 1000.0)] == [0, 0]
    monkeypatch.setattr(files, "of_job", lambda _: tmp_path / "its other place")
    assert [guard.step("c", SITE, service, [job("7")], clock=lambda now=now: now, out=lambda _: None) for now in (2000.0, 3000.0)] == [0, 2]
    assert str(tmp_path / "out.recovered-7") in service.seen and str(tmp_path / "out") not in service.seen  # the job writes there
    assert all(spell.ended for spell in files.spells(folder)[1]) and not service.open_now


def test_a_service_that_does_not_answer_is_asked_again_and_a_batch_run_is_left_to_end(folder: Path) -> None:
    said: list[str] = []
    service = Service("gj-7-0")
    service.dead = True
    for now in (0.0, 1000.0):
        guard.step("c", SITE, service, [], clock=lambda now=now: now, out=said.append)
    assert "tried again next time" in said[-1] and not files.spells(folder)[1][0].ended
    batch = Service("gj-7-0", live=False)
    assert guard.step("c", SITE, batch, [], clock=lambda: 2000.0, out=said.append) == 0 and batch.open_now
    service.dead = False
    service.stop = lambda _: (_ for _ in ()).throw(ValueError("x"))  # a fault of ours, say
    assert guard.step("c", SITE, service, [], clock=lambda: 3000.0, out=said.append) == 1  # given back all the same
    assert not service.open_now and files.spells(folder)[1][0].ended is End.GUARD  # it was at work: the job goes on from its last copy


@pytest.mark.parametrize(("phase", "cancelled", "queue", "closed"), [
    (Phase.RUNNING, True, [], 1),  # paused, then cancelled: nobody waits for it, and it uses hours
    (Phase.QUEUED, True, [], 1),
    (Phase.RUNNING, False, [], 0),  # its driver was killed: what it does may be wanted
    (Phase.QUEUED, True, [job("7", "PENDING")], 0),
])
def test_a_batch_run_of_a_cancelled_job_goes(folder: Path, phase: Phase, cancelled: bool, queue: list, closed: int) -> None:
    batch = Service("gj-7-0", live=False)
    batch.status = Status(phase)
    assert guard.step("c", SITE, batch, queue, clock=lambda: 1.0, out=lambda _: None, cancelled=lambda _: cancelled) == closed  # at the first pass
    assert len(batch.open_now) == 1 - closed


def held(number: str = "7") -> gpu_jobs.QueuedJob:
    return dataclasses.replace(job(number, "PENDING"), reason=gpu_jobs.Reason.HELD_REQUEUE.value)


@pytest.fixture
def itself(folder: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> SlurmJob:
    """Job 7, which holds itself while its run goes on."""
    monkeypatch.setattr(gpu_jobs, "STATE_DIR", tmp_path / "gj")
    monkeypatch.setattr(gpu_jobs, "run_slurm", lambda _argv: 0)
    monkeypatch.setattr(files, "of_job", lambda _: folder)
    for name in ("requests", "events"):
        (tmp_path / "gj" / name).mkdir(parents=True)
    one = SlurmJob("7", folder, "c")
    assert one.park(9e9, "it runs there", left=gpu_jobs.RunThere(5.0, True, stays=False))
    return one


def test_a_job_that_holds_itself_is_let_go_at_the_first_pass_after_its_run_ended(folder: Path, itself: SlurmJob) -> None:
    def step(now: float, queue: list) -> int:
        return guard.step("c", SITE, batch, queue, clock=lambda: now, out=lambda _: None)

    def ends_at() -> int:
        return pauses.PauseEnd.parse(gpu_jobs.read_json(own_pause("7", folder)[0])).at

    batch = Service("gj-7-0", live=False)
    assert [step(now, [held()]) for now in (1.0, 2.0)] == [0, 0] and ends_at() > 8e9  # its run is at work
    batch.status = Status(Phase.ENDED, 4, began=10.0, over=20.0)
    assert step(3.0, [held()]) == 0 and ends_at() < 8e9 and not batch.seen  # its own job brings everything home, with its log
    pauses.disarm("7")  # the agent let it go, and no core is free for it
    assert step(902.0, [job("7", "PENDING")]) == 0 and not batch.seen  # it has a while to start
    with fetch_record.alone_in(folder, wait=False):
        assert step(9000.0, [job("7", "PENDING")]) == 0 and not batch.seen  # it has started since the queue was read
    step(9300.0, [job("7", "PENDING")])
    assert step(9300.0 + SITE.unwatched_s, [job("7", "PENDING")]) == 1 and batch.seen and files.spells(folder)[1][0].exit == 4


def test_work_that_never_got_there_is_sent_again_and_is_no_lost_machine(folder: Path, itself: SlurmJob) -> None:
    itself.park(9e9, "the link is down")
    batch = Service("gj-7-0", live=False)
    batch.status = Status(Phase.UNSTARTED)

    def step(now: float, one: gpu_jobs.QueuedJob) -> int:
        return guard.step("c", SITE, batch, [one], clock=lambda: now, out=lambda _: None)

    assert [step(now, held()) for now in (1.0, 1000.0)] == [0, 0] and batch.open_now
    assert pauses.PauseEnd.parse(gpu_jobs.read_json(own_pause("7", folder)[0])).at < 8e9
    assert [step(now, held()) for now in (1300.0, 2000.0)] == [0, 1]  # nobody released it: the agent is down
    assert files.spells(folder)[1][0].ended is End.NOT_OPENED


def test_a_pause_the_job_made_itself_is_never_taken_for_one_by_hand(folder: Path, itself: SlurmJob, tmp_path: Path) -> None:
    (tmp_path / "placed").mkdir()
    SlurmJob("7", tmp_path / "placed", "", placed=True).park(9e9, "it waits to be given a machine")  # slurm did not say which it drives
    batch = Service("gj-7-0", live=False)
    batch.results_while_running = True
    assert guard.step("c", SITE, batch, [held()], clock=lambda: 1.0, out=lambda _: None) == 0 and not batch.seen
    pauses.arm("7", pauses.PauseEnd())
    assert not itself.park(9e9, "it runs there", left=gpu_jobs.RunThere(5.0, True, stays=False)) and pauses.by_hand("7", gpu_jobs.current_user())


def test_a_hold_of_its_own_whose_answer_was_lost_is_no_pause(itself: SlurmJob, monkeypatch: pytest.MonkeyPatch) -> None:
    said = json.dumps({"jobs": [{"job_state": ["PENDING"], "hold": True}]})
    monkeypatch.setattr(slurm_job.subprocess, "run", lambda *_a, **_k: SimpleNamespace(returncode=0, stdout=said))
    assert itself.why_stopped() is Why.AGAIN  # its run goes on
    pauses.arm("7", pauses.PauseEnd())
    assert itself.why_stopped() is Why.HELD


def test_a_job_that_waits_for_anything_but_its_run_is_not_let_go_at_once(folder: Path, itself: SlurmJob) -> None:
    itself.park(9e9, "its results do not come home")
    batch = Service("gj-7-0", live=False)
    batch.status = Status(Phase.ENDED, 0)
    guard.step("c", SITE, batch, [held()], clock=lambda: 1.0, out=lambda _: None)
    assert pauses.PauseEnd.parse(gpu_jobs.read_json(own_pause("7", folder)[0])).at > 8e9


@pytest.mark.parametrize(("gives", "by", "stopped"), [(True, "me", True), (True, "mallory", False), (False, "me", False)])
def test_a_pause_by_hand_ends_a_run_that_nobody_watches(folder: Path, itself: SlurmJob, monkeypatch: pytest.MonkeyPatch, gives: bool, by: str, stopped: bool) -> None:
    batch, home = Service("gj-7-0", live=False), []
    batch.results_while_running = gives  # else a stop would lose all it did
    pauses.arm("7", pauses.PauseEnd())
    owner = gpu_jobs._owner
    if by != "me":
        monkeypatch.setattr(gpu_jobs, "_owner", lambda path: owner(path) if str(path) == str(gpu_jobs.read_json(folder / PARKED)["pause"]) else by)
    assert pauses.newest("7", owner(folder)).user == owner(folder)  # never the record of somebody who may not pause it
    batch.fetch = lambda *_, **__: home.append(1) if len(batch.seen) > 1 else (_ for _ in ()).throw(NotCopied("cut"))

    def step(now: float) -> int:
        return guard.step("c", SITE, batch, [held()], clock=lambda: now, out=lambda _: None)

    assert step(1.0) == 0 and batch.open_now and batch.seen == (["stop"] if stopped else [])  # its results did not come: the run is kept
    batch.seen.append("the link is back")
    assert step(301.0) == int(stopped) and bool(home) is stopped
    assert files.spells(folder)[1][0].ended is (End.HELD if stopped else End.OPEN)  # no lost machine: the job goes on from there


def test_a_run_looked_at_often_leaves_one_event(itself: SlurmJob) -> None:
    itself.park(9e9, "no machine is free")
    for since in (6.0, 7.0):
        itself.park(9e9, "it runs there", left=gpu_jobs.RunThere(since, True, stays=False))
    assert [(e.fields["reason"], (e.fields.get("run") or {}).get("since")) for e in gpu_jobs.events("7")] == [("no machine is free", None), ("it runs there", 7.0)]


def test_results_a_service_keeps_are_asked_for_again_until_the_work_is_forgotten(folder: Path) -> None:
    batch = Service("gj-7-0", live=False)
    batch.status = Status(Phase.ENDED, 0, began=10.0, over=20.0)
    batch.fetch = lambda *_, **__: (_ for _ in ()).throw(NotCopied("disk full"))
    looks = iter([batch.status, Unreadable("cut")])  # one look fails, before it is known when the run ended
    batch.poll = lambda: (_ for _ in ()).throw(said) if isinstance(said := next(looks, batch.status), Exception) else said
    late = 20.0 + SITE.keep_work_days * guard.DAY_S
    assert [guard.step("c", SITE, batch, [], clock=lambda now=now: now, out=lambda _: None) for now in (1.0, 1000.0, late - 1, late + 1)] == [0, 0, 0, 1]
    assert files.spells(folder)[1][0].ended is End.NOT_HOME


def test_what_is_open_elsewhere_is_kept_with_the_time_it_was_first_seen(folder: Path) -> None:
    service = Service("gj-7-0", "", "mine")
    assert guard.elsewhere("c") is None
    guard.sweep("c", (), service, 100.0)
    service.open_now = ["gj-7-0", "mine"]
    guard.sweep("c", (), service, 400.0)
    assert guard.elsewhere("c") == guard.Elsewhere(400.0, {"mine": 100.0})  # the job's own machine is no stranger; the closed one is gone
    assert "gj-7-0" in service.open_now  # its job still has it
    files.save_spells(folder, "7", [Spell("gj-7-0", "T4", 0.0, ended=End.NOT_OPENED)])  # given up, but the service lent it after all
    guard.sweep("c", (), service, 500.0, out=lambda _: None)
    assert service.open_now == ["mine"] and guard.elsewhere("c").since == {"mine": 100.0}


def test_a_job_number_given_out_again_does_not_close_the_machine_at_work(folder: Path) -> None:
    service = Service("gj-7-0")
    for name, ended in (("a", End.OPEN), ("z", End.DONE)):  # whichever submission is read last
        other = files.save_work(dataclasses.replace(files.load_work(folder / "work.json"), id=name)).parent
        files.save_spells(other, "7", [Spell("gj-7-0", "T4", 0.0, ended=ended)])
    files.save_spells(folder, "7", [])
    guard.sweep("c", (), service, 100.0, out=lambda _: None)
    assert service.open_now == ["gj-7-0"]


def test_a_run_of_another_table_of_the_account_is_ours_and_is_not_closed(folder: Path) -> None:
    files.save_spells(folder, "7", [Spell("gj-7-0", "T4", 0.0, ended=End.REFUSED)])  # not taken at c, so the job went on to d, where it counts anew
    there = files.save_work(dataclasses.replace(files.load_work(folder / "work.json"), site="d")).parent
    files.save_spells(there, "7", [Spell("gj-7-0", "TPU", 1.0)])
    service = Service("gj-7-0", "gj-9-0")
    guard.sweep("c", ("d",), service, 100.0, out=lambda _: None)
    assert service.open_now == ["gj-7-0", "gj-9-0"] and guard.elsewhere("c").since == {"gj-9-0": 100.0}
    files.save_spells(folder, "7", [])
    assert guard.strangers("c", ("d",), service) == ["gj-9-0"]


def test_only_tables_with_one_sign_in_are_one_account() -> None:
    kinds, here = site_config.OutsideKind, str(Path.home())
    login = site_config.Remote("lab", "~/jobs")
    tables = {
        "gpu": dataclasses.replace(SITE, kind=kinds.KAGGLE, tool="~/bin/kaggle"), "cpu": dataclasses.replace(SITE, kind=kinds.KAGGLE, tool=f"{here}/bin/kaggle"),
        "hers": dataclasses.replace(SITE, kind=kinds.KAGGLE, tool="~/bin/kaggle", env_file="~/hers.env"),
        "mac": dataclasses.replace(SITE, kind=kinds.PULL), "laptop": dataclasses.replace(SITE, kind=kinds.PULL),
        "lab": login, "lab_big": dataclasses.replace(login, storage="s"), "lab_other": dataclasses.replace(login, root="~/other"),
    }
    assert {name: lenders.beside(name, there, tables) for name, there in tables.items()} == {
        "gpu": ("cpu",), "cpu": ("gpu",), "hers": (), "mac": (), "laptop": (), "lab": ("lab_big",), "lab_big": ("lab",), "lab_other": ()}


def test_a_job_never_gives_a_name_twice_wherever_it_goes(folder: Path) -> None:
    there = files.save_work(dataclasses.replace(files.load_work(folder / "work.json"), site="d")).parent
    assert SlurmJob("7", there, "d").next_number() == 1  # its machine at c may still be open
    files.save_spells(there, "7", [Spell("gj-7-1", "T4", 0.0)])
    assert [SlurmJob(job, there, "d").next_number() for job in ("7", "8")] == [2, 0]


def test_what_an_ended_submission_left_here_goes_after_a_while_and_nothing_else(
    folder: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(gpu_jobs, "current_user", lambda: "me")
    record: dict = {"outside": {"folder": str(folder)}}
    monkeypatch.setattr(gpu_jobs, "read_sidecar", lambda *_: record)
    later = (folder / "machines.json").stat().st_mtime + 30 * 86400

    def pruned(queue: list | None, now: float = later + 60) -> int:
        return guard.prune("c", queue, keep_days=30, now=now, out=lambda _: None)

    assert pruned([]) == 0  # its machine may still be open
    files.save_spells(folder, "7", [Spell("gj-7-0", "T4", 0.0, ended=End.DONE)])
    waiting = dataclasses.replace(job("7", "PENDING"), user="me")
    assert [pruned(None), pruned([waiting]), pruned([], later - 3600)] == [0, 0, 0]
    other = dataclasses.replace(waiting, job_id="8")
    record.clear()  # a job whose folder is not on record yet: any of them may be its own
    assert pruned([other]) == 0 and folder.exists()
    assert pruned([dataclasses.replace(other, user="her")]) == 1 and not folder.exists()


def test_the_report_says_what_is_left_promised_open_elsewhere_and_used(folder: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    site = site_config.Outside(site_config.OutsideKind.COLAB, (site_config.Accelerator("T4", site_config.Runs.CUDA, 2, 12.0, rate=9.0),
                               site_config.Accelerator("L4", site_config.Runs.CUDA, 12, 52.0, rate=4.0)), max_open=2)
    monkeypatch.setattr(credit.lenders, "lender", lambda *_: Service("gj-7-0", "gj-8-0", ""))
    there = files.save_work(dataclasses.replace(files.load_work(folder / "work.json"), site="d")).parent
    files.save_spells(there, "8", [Spell("gj-8-0", "T4", 0.0)])  # d is another table of the same account
    monkeypatch.setattr(submission, "promised", lambda _: 3.5)
    now = credit.time.time()
    book.write(book.path_of("c"), book.Entry("gj-7-0", "w", "7", "p", "T4", now - 3600, now, rate=1.5, measured=True))
    real = site_config.load()
    text = "\n".join(credit.report(machines.Mine(dataclasses.replace(real, outside={"c": site, "d": site})), "c", 30))
    assert "9.00 units left; 3.50 promised to jobs already queued; 3 machine(s) open on the account" in text
    assert "1 of them opened outside this pool: no name (a browser)" in text
    assert "T4: cuda" in text and "1.5 units an hour, measured" in text and "4 units an hour, listed" in text
    assert "used in 30 days by p: 1.50 units" in text
    monkeypatch.setattr(credit.gpu_jobs, "load_site", lambda: dataclasses.replace(real, outside={"c": site, "d": site, "e": site}))
    asked: list[str | int] = []
    monkeypatch.setattr(credit.guard, "step", lambda name, *_a, **_k: asked.append(name))
    monkeypatch.setattr(credit.gpu_jobs, "read_queue", list)
    monkeypatch.setattr(credit.guard, "sweep", lambda name, beside, *_: asked.append(f"sweep {name} {beside}"))
    monkeypatch.setattr(credit.guard, "prune", lambda name, *_a, keep_days, **_k: asked.append(keep_days))
    assert credit.main(["guard"]) == 0 and asked == ["c", 30, "sweep c ('d', 'e')", "d", 30, "sweep d ('c', 'e')"]  # nothing was ever opened at e
    assert [(kept.left, kept.open) for kept in balances.read("c", "")] == [(9.0, 3)] and not balances.read("e", "")
    assert credit.main(["nowhere"]) == 1
    hers = dataclasses.replace(site, access=site_config.Access(owner="her", users=("her",)))
    monkeypatch.setattr(credit.gpu_jobs, "load_site", lambda: dataclasses.replace(real, outside={"c": hers}))
    monkeypatch.setattr(credit, "report", lambda *_: pytest.fail("asked for an account that is not open to this user"))
    assert credit.main([]) == 0 and credit.main(["c"]) == 1


def test_a_machine_whose_settings_cannot_be_read_is_named_and_the_others_are_looked_after(
    folder: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The user's file was good when the job was sent; a pass runs without the user's shell, so only the submission names it."""
    own = tmp_path / "elsewhere" / "c.toml"
    own.parent.mkdir()
    own.touch(0o600)
    table = "[outside.c]\nkind = 'colab'\nrepos_refused = []\nunwatched_s = 900\n"
    own.write_text(table)
    mine = dataclasses.replace(files.load_work(folder / "work.json"), id="mine", machine_file=str(own))
    files.save_spells(files.save_work(mine).parent, "8", [Spell("gj-8-0", "T4", 0.0, rate=1.5, until=9e9)])
    real = site_config.load()
    monkeypatch.setattr(credit.gpu_jobs, "load_site", lambda: dataclasses.replace(real, outside={"c": SITE}))  # the name was taken since
    monkeypatch.setattr(credit.gpu_jobs, "read_queue", list)
    accounts = {"": Service("gj-7-0"), str(own): Service("gj-8-0")}
    monkeypatch.setattr(credit.lenders, "lender", lambda _, there: accounts[there.access.file])
    at = [0.0]
    monkeypatch.setattr(guard.step, "__kwdefaults__", {**guard.step.__kwdefaults__, "clock": lambda: at[0]})
    assert credit.main(["guard"]) == 0
    own.write_text(table + "tol = 'x'\n")
    at[0] = 1000.0
    assert credit.main(["guard"]) == 1
    assert not accounts[""].open_now and accounts[str(own)].open_now  # each account's machine is judged by its own
    said = capsys.readouterr().err
    assert f"{own} cannot be used" in said and "nobody looks after gj-8-0" in said
    monkeypatch.setattr(credit.gpu_jobs, "load_site", lambda: dataclasses.replace(real, outside={}))  # the site file gave its machine up
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    accounts[str(credit.machines.path_of("c"))] = Service()
    credit.machines.save("c", table)  # and the user has one of that name: the old job is not that one's, and is not passed over in silence
    files.save_spells(folder, "7", [Spell("gj-7-1", "T4", 0.0, rate=1.5, until=9e9)])
    assert credit.main(["guard"]) == 1 and "nobody looks after gj-7-1" in capsys.readouterr().err
    files.save_spells(folder, "7", [Spell("gj-7-1", "T4", 0.0, ended=End.DONE)])
    monkeypatch.setattr(credit.gpu_jobs, "load_site", lambda: dataclasses.replace(real, outside={"c": SITE}))
    own.write_text(table)
    at[0] = 1100.0
    assert credit.main(["guard"]) == 0 and not accounts[str(own)].open_now  # the time it stood alone was not forgotten


def test_the_balance_is_written_down_once_an_hour_and_a_rise_keeps_its_day(folder: Path) -> None:
    def note(at: float, left: float, account: str = "") -> None:
        balances.note("c", account, lambda: Credit(left, "units", 0), at, 3600)

    for at, left in ((0.0, 50.0), (3599.0, 1.0), (3600.0, 30.0), (7200.0, 30.9), (10800.0, 130.0), (14400.0, 120.0), (18000.0, 140.0)):
        note(at, left)
    note(30000.0, 500.0, "/her/c.toml")  # another account of that name
    with balances.path_of("c").open("a") as cut:
        cut.write('{"at": 14')
    kept = balances.read("c", "")
    assert [entry.left for entry in kept] == [50.0, 30.0, 30.9, 130.0, 120.0, 140.0] and balances.last_rise(kept) == 18000.0
    assert balances.last_rise(kept[:3]) is None and balances.last_rise([]) is None  # what a machine cost was settled
    assert balances.path_of("c").stat().st_mode & 0o077 == 0
    note(100.0, 7.0)  # the clock was set back: the record goes on
    assert len(balances.read("c", "")) == 6  # after a cut line the next one is lost with it, and the one after that is not
    note(200.0, 8.0)
    assert balances.read("c", "")[-1].left == 8.0


def test_a_machine_taken_out_of_the_pool_leaves_only_folders_that_go_in_time(folder: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    files.save_work(dataclasses.replace(files.load_work(folder / "work.json"), machine_file=str(tmp_path / "gone.toml")))
    monkeypatch.setattr(credit.gpu_jobs, "load_site", lambda: dataclasses.replace(site_config.load(), outside={}))
    monkeypatch.setattr(credit.gpu_jobs, "read_queue", list)
    assert credit.main(["guard"]) == 1  # one may still be open there, and nobody can look
    files.save_spells(folder, "7", [Spell("gj-7-0", "T4", 0.0, ended=End.DONE)])
    assert credit.main(["guard"]) == 0 and folder.exists()
    for file in folder.glob("*.json"):
        os.utime(file, (1, 1))
    assert credit.main(["guard"]) == 0 and not folder.exists()
