"""A short job that would wait goes in as urgent work, to the front of the line, or says why it can wait."""

from __future__ import annotations

import dataclasses
import shlex
from argparse import Namespace
from pathlib import Path

import gpu_jobs
import jobs_view
import pytest
import reading
import short_jobs
import submit
import urgent
from gpu_jobs import Partition, QueuedJob
from jobs_view import Lack, NodeRoom
from short_jobs import Verdict
from site_config import Policy, ShortJobs

SETTINGS = ShortJobs(Policy.ENFORCE, 15.0, 30.0, frozenset({"p:nightly-*"}))
FULL = NodeRoom("n", 1000, 0, 20, 0, 0, 0, None, None, (Lack.GPUS,), ())
FREE = NodeRoom("n", 1000, 1000, 20, 20, 1, 8, None, None, (), ())
CARD, CORES = jobs_view.Need(1, 1, gpus=1), jobs_view.Need(1, 1)


def running(ident: str, name: str, partition: Partition, gpus: int = 0) -> QueuedJob:
    return QueuedJob(ident, partition.value, "RUNNING", "None", name, gpus=gpus, node="n")


STEADY = running("7", "p:restart:fit", Partition.STEADY, gpus=1)
PAUSABLE = running("8", "p:resume:fit", Partition.NORMAL, gpus=1)


def asked(*argv: str) -> Namespace:
    arguments = submit.parser().parse_args(["--project", "p", "--what", "w", "--class", "restart", "--name", "n", *argv, "--", "python3", "a b.py"])
    arguments.command, arguments.gpus = arguments.command[1:], int(arguments.gpu)
    return arguments


@pytest.mark.parametrize(("argv", "minutes", "rooms", "queue", "kept", "verdict"), [
    ([], 8, [FULL], [PAUSABLE], {}, Verdict.GO_URGENT),
    ([], 15, [FULL], [PAUSABLE], {}, Verdict.GO_URGENT),
    ([], 16, [FULL], [PAUSABLE], {}, Verdict.LONG),
    ([], 0, [FULL], [PAUSABLE], {}, Verdict.NOT_KNOWN),
    ([], 8, None, [], {}, Verdict.NOT_KNOWN),
    ([], 8, [FULL, FREE], [PAUSABLE], {}, Verdict.STARTS_NOW),
    ([], 8, [FULL], [PAUSABLE], {"elsewhere": True}, Verdict.NOT_ASKED),
    (["--can-wait", "for tomorrow"], 8, [FULL], [PAUSABLE], {}, Verdict.CAN_WAIT),
    ([], 8, [FULL], [PAUSABLE, STEADY], {}, Verdict.GO_IN_FRONT),
    (["--level", "high"], 8, [FULL], [STEADY], {}, Verdict.IN_FRONT),
    (["--level", "high"], 8, [FULL], [PAUSABLE], {}, Verdict.GO_URGENT),
    (["--can-wait", " "], 8, [FULL], [PAUSABLE], {}, Verdict.GO_URGENT),
    (["--service"], 8, [FULL], [PAUSABLE], {}, Verdict.NOT_ASKED),
    (["--anywhere"], 8, [FULL], [PAUSABLE], {}, Verdict.NOT_ASKED),
    ([], 8, [FULL], [PAUSABLE], {"may_be_urgent": False}, Verdict.NOT_ASKED),
    (["--after", "3"], 8, [FULL], [PAUSABLE], {}, Verdict.NOT_ASKED),
    (["--name", "nightly-1"], 8, [FULL], [PAUSABLE], {}, Verdict.NOT_ASKED),
])
def test_which_short_jobs_are_stopped(argv: list[str], minutes: float, rooms: list[NodeRoom] | None, queue: list[QueuedJob], kept: dict[str, object], verdict: Verdict) -> None:
    given = {"may_be_urgent": True, "elsewhere": False, "need": CARD, **kept}
    decision = short_jobs.decide(asked("--gpu", *argv), SETTINGS, rooms=rooms, queue={job.job_id: job for job in queue}, expected_s=lambda: minutes * 60, **given)
    assert decision.verdict is verdict


@pytest.mark.parametrize(("need", "lacks", "whole_box"), [(CARD, Lack.GPUS, False), (CORES, Lack.PARTITION_CORES, False), (CORES, Lack.CORES, False),
                                                          (CORES, Lack.MEMORY, False), (jobs_view.Need(0, 1), Lack.MEMORY, True)])
def test_what_stops_urgent_work_is_what_urgent_py_says(need: jobs_view.Need, lacks: Lack, whole_box: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(urgent, "_describe", lambda job: job.job_id)
    queue = [STEADY, PAUSABLE, running("9", "p:restart:score", Partition.CPU), running("10", "p:resume:score", Partition.CPU),
             running("11", "p:urgent:now", Partition.URGENT, gpus=1), dataclasses.replace(running("12", "p:restart:there", Partition.CPU), outside="colab")]
    short = lacks in {Lack.MEMORY, Lack.CORES}
    _, _, steady, others = urgent.plan(queue, gpu=bool(need.gpus) or whole_box, whole_box=whole_box, leases=[], unregistered=[], services={}, memory_short=short)
    room = dataclasses.replace(FULL, lacks=(lacks,))
    assert sorted(short_jobs.cannot_be_paused({job.job_id: job for job in queue}, need, [room])) == sorted(steady + others)


@pytest.mark.parametrize(("chosen", "node", "elsewhere"), [(None, None, True), (True, None, False), (False, None, True), (True, "laptop", True), (True, "n", False)])
def test_a_job_for_another_machine_is_not_told_to_run_here(chosen: bool | None, node: str | None, elsewhere: bool) -> None:
    to = None if chosen is None else Namespace(place=Namespace(here=chosen))
    assert submit.runs_elsewhere(Namespace(node=node), Namespace(full_nodes=(Namespace(name="n"),)), None, Namespace(choice=Namespace(to=to))) is elsewhere


def test_urgent_work_handed_in_elsewhere_is_not_sent_back_to_urgent(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    handed: list[list[str]] = []
    monkeypatch.setattr(submit, "submit", lambda argv: handed.append(argv) or "9")
    given = urgent.parser().parse_args(["--project", "p", "--what", "w", "--time", "30", "--gpu", "--expect", "5m", "--repo", str(tmp_path), "--entry", "a.py", "--", "python3", "a.py"])
    assert urgent.elsewhere(given, ["7"], "n") == 0
    assert submit.parser().parse_args(handed[0]).can_wait


def test_a_log_that_cannot_be_written_stops_no_job(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    (tmp_path / "gpujobs").write_text("a file where the folder should be")
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    reading.log(short_jobs.LOG, "line", 0.0)
    assert "was not written" in capsys.readouterr().err


def test_the_command_it_is_given_is_the_same_job_as_urgent_work(tmp_path: Path) -> None:
    job = asked("--gpu", "--cpus", "2", "--repo", str(tmp_path), "--fetch-back", "out", "--no-check", "a few seconds", "--expect", "8m")
    words = shlex.split(short_jobs.urgent_command(job, mem="12G", name="n", limit_minutes=30))
    assert words[0] == short_jobs.URGENT_COMMAND
    again = urgent.parser().parse_args(words[1:])
    assert (again.project, again.what, again.name, again.mem, again.cpus, again.gpus, again.time) == ("p", "w", "n", "12G", 2, 1, "30")
    assert (again.repo, again.fetch_back, again.no_check, again.expect, again.command) == (tmp_path, ["out"], "a few seconds", "8m", ["--", "python3", "a b.py"])


@pytest.mark.parametrize("policy", [Policy.ENFORCE, Policy.RECOMMEND])
def test_the_launcher_refuses_or_warns_and_keeps_the_decision(policy: Policy, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    monkeypatch.setattr(gpu_jobs, "STATE_DIR", tmp_path)
    monkeypatch.setattr(submit.site_config, "is_admin", lambda *_: True)
    site = Namespace(short_jobs=ShortJobs(policy, 15.0, 30.0, frozenset()), default_mem_mb=2048)
    given = {"named": "n", "mem": None, "need": CORES, "rooms": [FULL], "queue": [], "elsewhere": False}
    if policy is Policy.ENFORCE:
        with pytest.raises(submit.Refused, match="--time 30 .*--mem 2048"):  # without memory urgent.py would take the whole machine
            submit.settle_short(asked("--expect", "8m"), site, **given)
        with pytest.raises(submit.Refused) as whole:
            submit.settle_short(asked("--expect", "8m"), site, **{**given, "mem": submit.WHOLE_BOX})
        assert "--mem" not in str(whole.value)
    else:
        submit.settle_short(asked("--expect", "8m"), site, **given)
        assert "--mem 2048" in capsys.readouterr().err
    assert "p:n | 8 min" in (tmp_path / "gpujobs" / short_jobs.LOG).read_text()
