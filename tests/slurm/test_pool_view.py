"""pool_view.py: a machine is called free only when a job could start there, and is shown only to those who may use it."""

from __future__ import annotations

import dataclasses
from datetime import date, datetime
from pathlib import Path

import gpu_jobs
import machines
import pool
import pool_view
import pytest
import site_config
import sites_view
import specs
from gpu_jobs import Card, QueuedJob
from conftest import a_reading, a_record
from outside import balances, book, files
from outside.driver import End, Spell
from outside.provider import Credit, Unreadable
from placement import record as placed
from pool_view import State

NOW = 5e6
IDLE = "available_mb=1;total_mb=2;gpu_procs=0;gpu_leases=0"


def row(name: str, **values: int | str) -> dict[str, int | str]:
    base = {"name": name, "here": 0, "comment": IDLE, "state": "IDLE", "reason": "", "partitions": "normal,cpu", "cpus": 20, "cpus_used": 0, "mem_mb": 100000,
            "mem_used_mb": 0, "gpus": 1, "gpus_used": 0, "shards": 12, "shards_used": 0}
    return base | values


@pytest.fixture
def seen(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):  # noqa: ANN201 - a function of the tests below
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))
    monkeypatch.setattr(pool_view.submission, "promised", lambda _: 0.0)
    site = site_config.load()

    def look(*rows: dict[str, int | str], queue: tuple[QueuedJob, ...] = (), user: str = "ann", **more: object) -> pool_view.Pool:
        monkeypatch.setattr(gpu_jobs, "node_capacity", lambda *_: list(rows) or None)
        return pool_view.pool(machines.Mine(dataclasses.replace(site, **more)), user, queue, now=NOW)

    return look


def test_a_machine_of_this_slurm_is_free_only_when_nothing_holds_its_gpu(seen) -> None:  # noqa: ANN001
    ours = QueuedJob("7", "normal", "RUNNING", "None", "p:resume:a", gpus=1, node="gpu-node-1")
    waits = QueuedJob("8", "normal,steady", "PENDING", "Resources", "p:resume:b", gpus=1)
    held = "available_mb=1;total_mb=2;gpu_procs=1;gpu_leases=0"
    for given, queue, state, label, note in (
        ({}, (), State.FREE, "GPU free", ""),
        ({"gpus_used": 1}, (ours, waits), State.BUSY, "GPU in use", ""),
        ({"shards_used": 1}, (dataclasses.replace(ours, gpus=0, shards=1),), State.BUSY, "GPU in use", ""),
        ({"comment": held}, (), State.BUSY, "GPU in use", "outside slurm"),
        ({"gpus": 4, "shards": 0, "gpus_used": 1}, (ours,), State.FREE, "3 of 4 GPUs free", ""),
        ({"gpus": 4, "shards": 0, "gpus_used": 4}, (ours,), State.BUSY, "All 4 GPUs in use", ""),
        ({"gpus": 0, "shards": 0}, (), State.FREE, "Free", ""),
        ({"gpus": 0, "shards": 0, "cpus_used": 20}, (), State.BUSY, "In use", ""),
        ({"cpus_used": 20}, (), State.BUSY, "All cores taken", ""),  # a free GPU alone starts no job
        ({"state": "IDLE+DRAIN", "reason": "gpujobs-check: on battery"}, (), State.CLOSED, "Closed", "on battery"),
        ({"state": "DOWN"}, (), State.CLOSED, "Closed", "no reason"),
    ):
        node = seen(row("gpu-node-1", **given), queue=queue).machines[0]
        assert (node.state, node.label, note in node.note, "gpujobs-check" in node.note) == (state, label, True, False), given
        assert [h.job for h in node.ours] == ["7"] * (ours.job_id in {j.job_id for j in queue}) and node.waiting == int(waits in queue)
    assert (node.gpu, node.unified, round(node.memory_gb)) == ("GB10", True, 105)
    silent = seen().machines[0]
    assert (silent.state, silent.cores, silent.gpu) == (State.SILENT, 0, "GB10") and "slurm does not answer" in silent.note  # no reading, no figures


def test_a_machine_is_shown_only_to_those_who_may_use_it(seen, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: ANN001
    monkeypatch.setattr(site_config, "in_group", lambda group, user: (group, user) == ("lent", "bob"))
    hers = site_config.Remote("lab", "r", access=site_config.Access(owner="ann", users=("ann",), projects=("x",)))
    fetch = site_config.Remote("store", "r", submit_command="")
    more = {"part_time_group": "lent", "remotes": {"lab": hers, "store": fetch}}
    names = {user: [m.name for m in seen(row("gpu-node-1"), user=user, **more).machines] for user in ("ann", "bob")}
    assert names == {"ann": ["gpu-node-1", "lab"], "bob": ["gpu-node-1", "fedora"]}
    lent = seen(row("gpu-node-1"), user="bob", **more).machines[1]
    assert lent.terms.people == "the group lent and the admins"
    open_now = seen(row("gpu-node-1"), row("fedora", gpus=0, shards=0), user="bob", **more).machines[1]
    assert open_now.lent and lent.lent and lent.terms.title == "fedora" and not seen(row("gpu-node-1")).machines[0].lent
    named = dataclasses.replace(hers, access=dataclasses.replace(hers.access, title="Her lab"))
    assert seen(row("gpu-node-1"), remotes={"lab": named}).machines[-1].terms.title == "Her lab"
    mine = machines.Mine(dataclasses.replace(site_config.load(), **more))
    assert any("fedora" in line and "open to the group lent and the admins" in line for line in pool.listing(mine, "bob", now=False))


def test_another_site_shows_its_last_answer_and_that_it_is_old(seen, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: ANN001
    there = site_config.Remote("lab", "r")

    def look(good: sites_view.Reading | None, failure: sites_view.Failure | None = None) -> pool_view.Machine:
        sites_view._save("lab", "lab", sites_view.View(good, failure))
        return seen(remotes={"lab": there}).machines[-1]

    jobs = tuple(sites_view.Job(n, f"p:resume:{n}", state, gpus=gpus) for n, state, gpus in (("1", "RUNNING", 1), ("2", "PENDING", 1), ("3", "RUNNING", 0), ("4", "COMPLETED", 1)))
    good = a_reading(at=NOW, host="lab", gpus=4, gpus_free=1, gpus_ours=1, gpus_others=2, cpus=96, cpus_free=72, waiting_others=5, mem_mb=244761,
                     mem_free_mb=97305, cards=(Card("NVIDIA GB10", None),) * 4, jobs=jobs)
    lab = look(good)
    assert (lab.state, lab.label, lab.waiting, lab.others, [h.label for h in lab.ours]) == (State.FREE, "1 of 4 GPUs free", 6, 2, ["p: 1"])
    monkeypatch.setattr(pool_view.specs, "load", lambda: (a_record("gpu-node-1", card=Card("NVIDIA GB10", None)),))
    lab = look(good_with_facts := dataclasses.replace(good, facts=a_record("x", card=Card("NVIDIA GB10", None, "2")).facts))
    assert lab.spec.gpu.large_ms == 50.0 and (lab.spec.gpu_on, lab.spec.cores_on) == ("gpu-node-1",) * 2  # timed on a machine with the same GPU
    monkeypatch.setattr(pool_view.specs, "load", lambda: (a_record("hidden", card=Card("NVIDIA GB10", None)),))
    assert look(good_with_facts).spec.gpu_on == "another machine"  # one this viewer may not use is not named
    assert (lab.gpu, round(lab.memory_gb), round(lab.memory_free_gb)) == ("GB10", 257, 102)
    other = look(dataclasses.replace(good, cards=(Card("NVIDIA GB10", 86.0), Card("NVIDIA A100 80GB PCIe", 86.0))))
    assert (other.gpu, other.spec.gpu, other.gpu_gb) == ("GB10, A100 PCIe", None, None)  # two kinds: no one figure is right for both
    assert look(dataclasses.replace(good, gpus_free=0, cpus_free=0, closed=("n1",), all_closed=True)).state is State.CLOSED
    assert look(dataclasses.replace(good, gpus_free=0, cpus_free=0, closed=("n1",))).state is State.BUSY  # the others are full, not closed
    shared = look(dataclasses.replace(good, jobs=(sites_view.Job("5", "p:resume:s", "RUNNING", shards=2),)))
    assert [h.job for h in shared.ours] == ["5"]
    pace = site_config.Tuning().sites_every_s * site_config.Tuning().stale_after
    assert [look(dataclasses.replace(good, at=NOW - age)).state for age in (pace, pace + 1)] == [State.FREE, State.OLD]
    old = look(good, sites_view.Failure(NOW + 10, NOW + 20, "no route"))
    assert (old.state, old.cores_free, old.read_at) == (State.SILENT, 72, NOW) and "no route" in old.note
    assert look(None, old and sites_view.Failure(NOW, NOW, "x")).label == "No answer" and look(None).label == "Not read yet"


def test_a_gpu_that_our_own_job_was_just_sent_to_is_not_free(seen, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: ANN001
    """The other machine is asked every few minutes: a job sent there since is in no answer yet."""
    sites_view._save("lab", "lab", sites_view.View(a_reading(at=NOW, host="lab", gpus=1, gpus_free=1, gpus_ours=0, gpus_others=0), None))
    drives = QueuedJob("7", "cpu", "RUNNING", "None", "p:resume:a", node="gpu-node-1", outside="lab")
    monkeypatch.setattr(pool_view.slurm_job, "submissions", lambda queue, site: [(job, tmp_path) for job in queue if job.outside == site])
    for spell, state in (
        ({}, State.BUSY),  # its files are being copied
        ({"begun": NOW + 5}, State.BUSY),
        ({"begun": NOW - 5}, State.FREE),  # asked since: the answer counts
        ({"ended": End.DONE}, State.FREE),
        ({"accelerator": "cores"}, State.FREE),
    ):
        files.save_spells(tmp_path, "7", [Spell(**{"name": "gj-7-0", "accelerator": "GPU", "opened_at": NOW - 9} | spell)])
        lab = seen(queue=(drives,), remotes={"lab": site_config.Remote("lab", "r")}).machines[-1]
        assert (lab.state, [h.job for h in lab.ours]) == (state, ["7"] * (state is State.BUSY)), spell


def test_a_machine_that_calls_here_is_a_machine_like_the_others(seen, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: ANN001
    kind = site_config.Accelerator("M2", site_config.Runs.MPS, 10, 34.4)
    there = site_config.Outside(site_config.OutsideKind.PULL, (kind,), access=site_config.Access(title="Mac"))
    monkeypatch.setattr(pool_view.specs, "load", lambda: (a_record("pull@M2", card=None, gpu=specs.OnGpu("Apple M2", 2.0, 50.0, 200.0)),))
    never = seen(outside={"mac": there})
    assert not never.accounts and [m.name for m in never.machines][-1] == "mac" and never.machines[-1].state is State.CLOSED
    assert "never called" in never.machines[-1].note and "waits for it" in never.machines[-1].note
    monkeypatch.setattr(pool_view.lenders, "away", lambda *_: "")
    free = seen(outside={"mac": there}).machines[-1]
    assert (free.state, free.label, free.accel, free.gpu, free.unified, free.cores_free, free.memory_free_gb, free.note) == (State.FREE, "GPU free", "M2", "Apple M2", True, 10, 34.4, "")
    book.write(book.path_of("mac"), book.Entry("gj-7-0", "w", "7", "p", "M2", NOW - 60, NOW, rate=1.0))
    monkeypatch.setattr(pool_view.guard, "left_open", lambda *_: ["gj-7-0"])
    busy = seen(outside={"mac": there}).machines[-1]
    assert (busy.state, busy.cores_free, busy.memory_free_gb, [h.job for h in busy.ours]) == (State.BUSY, 0, 0.0, ["7"])  # a job has all of it
    plain = site_config.Outside(site_config.OutsideKind.PULL, (site_config.Accelerator("CPU", site_config.Runs.CPU, 4, 8.0),))
    monkeypatch.setattr(pool_view.guard, "left_open", lambda *_: [])
    cores = seen(outside={"pc": plain}).machines[-1]
    assert (cores.gpus, cores.label, cores.cores_free) == (0, "Free", 4)


def test_an_account_shows_what_the_service_said_and_what_the_book_measured(seen, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: ANN001
    cuda = site_config.Runs.CUDA
    lent = site_config.Outside(site_config.OutsideKind.COLAB, tuple(site_config.Accelerator(n, cuda, 2, 12.0, rate=9.0) for n in ("T4", "new")), max_open=2)
    monkeypatch.setattr(pool_view.guard, "left_open", lambda *_: ["m2"])
    for name, work, kind, at, ended in (("m0", "p", "T4", NOW - 40 * 86400, "done"), ("m1", "p", "T4", NOW, "done"), ("m2", "q", "T4", NOW, ""), ("m3", "q", "T4", NOW, "")):
        book.write(book.path_of("gpu"), book.Entry(name, "w", name[1:], work, kind, at - 3600, at, rate=1.5, measured=True, ended=ended))
    sites_view._save("gpu", sites_view.identity(lent), sites_view.View(sites_view.Balance(NOW, Credit(7.0, "units", 1))))
    for at, left in ((NOW - 9000, 1.0), (NOW - 5000, 9.0), (NOW, 7.0)):
        balances.note("gpu", "", lambda left=left: Credit(left, "units", 0), at, 1)
    monkeypatch.setattr(pool_view.specs, "load", lambda: (a_record("colab@T4"),))
    account = seen(outside={"gpu": lent}).accounts[0]
    assert (account.rose, account.renews) == (NOW - 5000, None)
    assert (account.credit.left, account.read_at, account.open_here, account.places) == (7.0, NOW, 1, 2) and account.used == {"q": 3.0, "p": 1.5}
    timed, new = account.offers
    assert (timed.rate, timed.measured, new.rate, new.measured, new.spec.gpu) == (1.5, True, 9.0, False, None) and timed.spec.own.machine == "colab@T4"
    assert (timed.spec.note, new.spec.note) == ("", "")  # no admin: they are not told to time a machine of the site file
    assert [h.job for h in timed.ours] == ["2"]  # m3 has no submission that may still have it open
    assert account.terms.people == "everyone, each with their own account"
    assert account.lasts_days == pytest.approx(7.0 / (4.5 / 7)) and not account.spenders  # m0 is older than the window
    # a job that drives the machine, and a placed one that used some of the credit and is back here
    me, folder = gpu_jobs.current_user(), tmp_path / "placed"
    asked = placed.Asked("x", "p", "p:resume:b", True, placed.Shape(1, 1, 0), False, (), {"gpu": str(tmp_path / "x")}, {}, ("cuda",), None, None, "", (), (), "")
    folder.mkdir()
    gpu_jobs.write_json(folder / placed.JOB, dataclasses.asdict(asked))
    gpu_jobs.write_json(folder / placed.STATE, dataclasses.asdict(placed.State(why="it is faster here", paid_why="the paper")))
    records = {"2": {gpu_jobs.OUTSIDE: {"folder": str(tmp_path / "w")}}, "9": {gpu_jobs.PLACED: {"folder": str(folder)}}}
    monkeypatch.setattr(gpu_jobs, "read_sidecar", lambda job_id, _user=None: records.get(job_id))
    book.write(book.path_of("gpu"), book.Entry("m4", "x", "9", "p", "T4", NOW - 3600, NOW, rate=1.5, measured=True, ended="done"))
    queue = (QueuedJob("2", "normal", "RUNNING", "None", "p:resume:a", user=me, outside="gpu"), QueuedJob("9", "normal", "PENDING", "Priority", "p:resume:b", user=me),
             QueuedJob("5", "normal", "RUNNING", "None", "p:resume:c", user="other", outside="gpu"))
    spent = seen(outside={"gpu": lent}, queue=queue).accounts[0].spenders
    assert [(s.holder.job, s.used, s.why, s.paid_why) for s in spent] == [("2", 6.0, "", ""), ("9", 1.5, "it is faster here", "the paper")]
    sites_view._save("unused", sites_view.identity(lent), sites_view.View(sites_view.Balance(NOW, Credit(7.0, "units", 1))))
    assert seen(outside={"unused": lent}).accounts[0].lasts_days is None

    def silent(_: str) -> float:
        raise Unreadable("slurm is silent")

    monkeypatch.setattr(pool_view.submission, "promised", silent)
    assert not account.old and not account.failure
    sites_view._save("gpu", sites_view.identity(lent), sites_view.View(sites_view.Balance(NOW - 86400, Credit(7.0, "units", 1))))
    assert seen(outside={"gpu": lent}).accounts[0].old
    assert (seen(outside={"gpu": lent}).accounts[0].promised, seen(outside={"gpu": lent}).accounts[0].promised_why) == (None, "slurm is silent")


@pytest.mark.parametrize(("today", "day", "days", "until"), [
    ((2026, 12, 25), 30, 7, (2026, 12, 30)), ((2026, 12, 22), 30, 7, None), ((2026, 12, 23), 30, 7, (2026, 12, 30)), ((2026, 12, 30), 30, 7, None),
    ((2026, 12, 31), 2, 7, (2027, 1, 2)), ((2027, 2, 27), 31, 7, (2027, 2, 28)), ((2026, 12, 29), 30, 0, None), ((2026, 12, 29), 0, 0, None),
])
def test_credit_is_to_be_used_up_only_in_the_days_before_it_renews(today: tuple, day: int, days: int, until: tuple | None) -> None:
    there = site_config.Outside(site_config.OutsideKind.COLAB, (), renews_day=day, use_up_days=days)
    at = lambda when, hour=0: datetime(*when, hour).timestamp()  # this machine's own day
    assert there.use_up_until(at(today, 23)) == (until and at(until))


@pytest.mark.parametrize(("today", "renews", "until"), [
    ((2027, 2, 20), 0, None), ((2027, 2, 21), 0, (2027, 2, 28)), ((2027, 2, 27), 0, (2027, 2, 28)), ((2027, 2, 28), 0, None), ((2027, 3, 1), 0, None),
    ((2027, 2, 22), 25, (2027, 2, 25)), ((2027, 2, 26), 25, (2027, 2, 28)), ((2026, 12, 27), 30, (2026, 12, 30)),
])
def test_credit_is_also_to_be_used_up_in_the_days_before_it_lapses(today: tuple, renews: int, until: tuple | None) -> None:
    there = site_config.Outside(site_config.OutsideKind.COLAB, (), renews_day=renews, lapses_on=date(2027, 2, 28), use_up_days=7)
    assert there.use_up_until(datetime(*today, 23).timestamp()) == (until and datetime(*until).timestamp())
    assert there.lapse(date(*today)) == (there.lapses_on if today < (2027, 3, 1) else None)  # past: what is there then is other credit


def test_the_day_credit_renews_is_the_services_word_else_the_owners_and_never_a_guess() -> None:
    def said(day: int, today: date, credit: Credit | None = None) -> date | None:
        there = site_config.Outside(site_config.OutsideKind.COLAB, (), renews_day=day)
        return pool_view.renews(there, credit, datetime(today.year, today.month, today.day, 12).timestamp())  # noqa: DTZ001 - local, as the page shows it

    assert said(30, date(2026, 12, 24)) == said(30, date(2026, 12, 30)) == date(2026, 12, 30)  # the day itself counts
    assert said(30, date(2026, 12, 31)) == date(2027, 1, 30) and said(31, date(2027, 2, 3)) == date(2027, 2, 28) == said(30, date(2027, 1, 31))
    assert said(0, date(2026, 12, 24)) is None
    assert said(30, date(2026, 12, 24), Credit(1.0, "h", 0, refreshes_at=datetime(2026, 12, 26, 1).timestamp())) == date(2026, 12, 26)
