"""outside/guard.py and credit.py: which machines are given back, when, and what the credit report says."""

from __future__ import annotations

import dataclasses
from pathlib import Path
from types import SimpleNamespace

import credit
import gpu_jobs
import pytest
import site_config
from outside import book, files, guard, submission
from outside.driver import Spell
from outside.provider import Credit, Phase, Status, Unreachable, Unreadable, Work


class Service:
    def __init__(self, *open_now: str, live: bool = True) -> None:
        self.open_now, self.results_while_running, self.seen, self.dead = list(open_now), live, [], False

    def attach(self, name: str, accelerator: str) -> Service | None:
        if self.dead:
            raise Unreadable("no answer")
        return self if name in self.open_now else None

    def names(self) -> list[str]:
        return self.open_now

    def close(self, name: str, accelerator: str) -> None:
        self.open_now = [n for n in self.open_now if n != name]

    def credit(self) -> Credit:
        return Credit(9.0, "units", len(self.open_now))

    def poll(self) -> Status:
        return Status(Phase.RUNNING)

    def stop(self, grace_s: float) -> None:
        self.seen.append("stop")

    def fetch(self, work: Work, *, ended: bool, limit_s: float | None = None) -> None:
        self.seen += [here for _, here in work.fetch]

    def log(self, offset: int) -> bytes:
        return b"tail"


def job(number: str, state: str = "RUNNING") -> gpu_jobs.QueuedJob:
    return gpu_jobs.QueuedJob(number, "cpu", state, "", "p:resume:x", licences="outside_c:1")


@pytest.fixture
def folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    work = Work(id="w", project="p", site="c", command=("x",), accelerators=("T4",), code=tmp_path, files=(), roots=(), names=(), python=(),
                repo=tmp_path, workdir=".", fetch=(("out", str(tmp_path / "out")),), spend=5.0)
    folder = files.save_work(work).parent
    files.save_spells(folder, "7", [Spell("gj-7-0", "T4", 0.0, rate=1.5)])
    return folder


def test_a_machine_is_given_back_only_after_its_job_had_no_driver_for_the_grace(folder: Path, tmp_path: Path) -> None:
    service = Service("gj-7-0", "")
    at = [0.0]

    def step(queue: list | None) -> int:
        at[0] += 600
        return guard.step("c", service, queue, grace_s=900, clock=lambda: at[0], out=lambda _: None)

    assert [step([job("7")]), step([job("7", "PENDING")]), step(None), step([job("7")])] == [0, 0, 0, 0]  # started again in time
    assert [step([job("7", "PENDING")]), step([])] == [0, 0]  # the wait starts anew; slurm's silence never counts as an absence
    assert step([job("8")]) == 1 and service.open_now == [""]  # the one opened in a browser stays
    assert service.seen == ["stop", str(tmp_path / "out.recovered-7")]  # beside the results: a newer run may be writing there
    assert files.spells(folder)[1][0].ended == "given back by the guard" and (folder / "gj-7-0.log").read_bytes() == b"tail"
    assert book.read(book.path_of("c"))["gj-7-0"].used == pytest.approx(1.5 * at[0] / 3600)
    assert step([]) == 0


def test_a_service_that_does_not_answer_is_asked_again_and_a_batch_run_is_left_to_end(folder: Path) -> None:
    said: list[str] = []
    service = Service("gj-7-0")
    service.dead = True
    for now in (0.0, 1000.0):
        guard.step("c", service, [], grace_s=900, clock=lambda now=now: now, out=said.append)
    assert "tried again next time" in said[-1] and not files.spells(folder)[1][0].ended
    batch = Service("gj-7-0", live=False)
    assert guard.step("c", batch, [], grace_s=900, clock=lambda: 2000.0, out=said.append) == 0 and batch.open_now
    service.dead = False
    service.stop = lambda _: (_ for _ in ()).throw(Unreachable("x"))
    assert guard.step("c", service, [], grace_s=900, clock=lambda: 3000.0, out=said.append) == 1  # given back all the same
    assert not service.open_now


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
    files.save_spells(folder, "7", [Spell("gj-7-0", "T4", 0.0, ended="ended 0")])
    waiting = dataclasses.replace(job("7", "PENDING"), user="me")
    assert [pruned(None), pruned([waiting]), pruned([], later - 3600)] == [0, 0, 0]
    other = dataclasses.replace(waiting, job_id="8")
    record.clear()  # a job whose folder is not on record yet: any of them may be its own
    assert pruned([other]) == 0 and folder.exists()
    assert pruned([dataclasses.replace(other, user="her")]) == 1 and not folder.exists()


def test_the_report_says_what_is_left_promised_open_elsewhere_and_used(folder: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    site = site_config.Outside(site_config.OutsideKind.COLAB, (site_config.Accelerator("T4", site_config.Runs.CUDA, 2, 12.0, rate=9.0),
                               site_config.Accelerator("L4", site_config.Runs.CUDA, 12, 52.0, rate=4.0)), max_open=2)
    monkeypatch.setattr(credit.lenders, "lender", lambda *_: Service("gj-7-0", ""))
    monkeypatch.setattr(submission, "promised", lambda _: 3.5)
    now = credit.time.time()
    book.write(book.path_of("c"), book.Entry("gj-7-0", "w", "7", "p", "T4", now - 3600, now, rate=1.5, measured=True))
    text = "\n".join(credit.report("c", site, 30))
    assert "9.00 units left; 3.50 promised to jobs already queued; 2 of 2 machines open" in text
    assert "1 of them opened outside this pool: no name (a browser)" in text
    assert "T4: cuda" in text and "1.5 units an hour, measured" in text and "4 units an hour, listed" in text
    assert "used in 30 days by p: 1.50 units" in text
    monkeypatch.setattr(credit.gpu_jobs, "load_site", lambda: SimpleNamespace(outside={"c": site, "d": dataclasses.replace(site)}))
    asked: list[str | int] = []
    monkeypatch.setattr(credit.guard, "step", lambda name, *_a, **_k: asked.append(name))
    monkeypatch.setattr(credit.gpu_jobs, "read_queue", list)
    monkeypatch.setattr(credit.guard, "prune", lambda name, *_a, keep_days, **_k: asked.append(keep_days))
    assert credit.main(["guard"]) == 0 and asked == ["c", 30]  # nothing was ever opened at d
    assert credit.main(["nowhere"]) == 1
