"""busy.py: how busy a program keeps the card, the share it asks for because of it, and whose turn it is."""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Callable
from pathlib import Path

import busy
import gpu_jobs
import pytest
import site_config

CARD = 12
ME = "me"
TRAIN = ["env", "A=1", "python", "-m", "pkg.study", "train", "--seed", "3"]
GPU = {"index": 0, "uuid": "GPU-x", "device": "/dev/nvidia0", "type": "t", "shards": CARD}


def a_site(**top: object) -> site_config.Site:
    node = {"name": "n1", "cpus": 20, "real_memory_mb": 100_000, "fast_cpus": "5-9,15-19", "cores_per_gpu": 12, "gpus": [GPU]}
    return site_config.parse({"name": "t", "nodes": [node], "sharing_from_history": "enforce", "unified_memory": True, **top})


NODE = a_site().nodes[0]


def a_job(number: str, *, shards: int = 0, state: str = "PENDING", reason: str = "Priority", mem_mb: int = 10_000, cpus: int = 2, dependency: str = "") -> gpu_jobs.QueuedJob:
    return gpu_jobs.QueuedJob(number, "normal", state, reason, f"p:resume:{number}", dependency, ME, 5, 0 if shards else 1, shards, cpus, mem_mb=mem_mb)


@pytest.fixture
def records(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Callable[..., None]:
    monkeypatch.setattr(gpu_jobs, "STATE_DIR", tmp_path)
    monkeypatch.setattr(gpu_jobs, "read_json", lambda path, _user=None: json.loads(path.read_text()) if path.exists() else None)
    monkeypatch.setattr(gpu_jobs, "current_user", lambda: ME)
    (tmp_path / "jobs").mkdir()

    def write(number: str, **fields: object) -> None:
        (tmp_path / "jobs" / f"{number}.json").write_text(json.dumps({"job_id": number, "project": "p", "command": TRAIN, **fields}))

    return write


def ran(ended: int, percent: float) -> dict[str, object]:
    return {"legs": [{"exit": 0, "signals": [], "ended_at": ended, busy.BUSY: {"percent": percent, "seconds": 1300}}]}


@pytest.mark.parametrize(("command", "program"), [
    (TRAIN, "pkg.study train"), (["python", "-m", "pkg.study", "--x"], "pkg.study"), (["/a/python", "/b/c/train.py", "x.sh"], "train.py"),
    (["bash", "-c", "cd /x && python run/fit.py --a"], "fit.py"), (["sleep", "5"], ""),
    (["bash", "-c", "python -m pip install x && python train.py"], "train.py"), (["python", "-m", "pytest", "tests/test_a.py"], "test_a.py"),
    (["python", "-m", "torch.distributed.run", "train.py", "--config", "x"], "train.py"),
])
def test_the_program_is_what_the_command_runs(command: list[str], program: str) -> None:
    assert busy.program_of(command) == program


def test_only_a_run_alone_on_the_card_is_measured_and_its_start_is_left_out() -> None:
    meter = busy.Meter(a_site().tuning)
    for ran_s in range(5, 1325, 5):  # 100% while it starts, then 40%; beside another job it would read 10%
        meter.add(ran_s, 100 if ran_s < 120 else 10 if 600 <= ran_s < 900 else 40, alone=not 600 <= ran_s < 900)
    assert not meter.settled and meter.figure() is None  # 905 s seen of the 1200
    assert meter.figure(finished=True) == {"percent": 40.0, "seconds": 905}  # a run that ended cleanly counts all the same
    for ran_s in range(1325, 1700, 5):
        meter.add(ran_s, None if ran_s < 1400 else 40, alone=True)  # the driver did not answer for a while
    assert meter.settled and meter.figure() == {"percent": 40.0, "seconds": 1205}


def test_the_share_is_the_highest_of_the_last_three_runs_of_the_same_project_first(records: Callable[..., None]) -> None:
    records("1", **ran(1, 95.0))  # the fourth newest: forgotten
    for number, percent in (("2", 30.0), ("3", 45.0), ("4", 20.0)):
        records(number, **ran(int(number), percent))
    records("5", project="q", **ran(9, 80.0))
    records("6", command=["python", "other.py"], **ran(9, 70.0))
    records("7", kind=gpu_jobs.SHARING_PROBE, **ran(9, 99.0))
    assert busy.look_up("p", TRAIN) == busy.Known(45.0, 3)
    assert busy.look_up("new-project", TRAIN) is None  # another project's run says nothing
    assert busy.look_up("p", ["python", "never-seen.py"]) is None


@pytest.mark.parametrize(("percent", "cpus", "shards", "cores"), [
    (45.0, None, 6, 5), (45.0, 2, 6, 2), (50.0, None, 6, 5), (50.1, None, 7, 5), (0.0, None, 1, 1), (91.7, None, 0, 10),
])
def test_a_busy_share_becomes_parts_of_the_card_and_of_the_fast_cores(percent: float, cpus: int | None, shards: int, cores: int) -> None:
    share = busy.packing(busy.Known(percent, 1), NODE, cpus)
    assert (share.shards, share.cores) == (shards, cores)


def test_a_later_job_passes_the_first_in_line_only_when_both_fit_together() -> None:
    def behind(*queue: gpu_jobs.QueuedJob, ours: dict[str, str] | None = None) -> dict[str, str]:
        return busy.behind(queue, NODE, lambda job: (int(job.job_id),), ours or {})

    small = a_job("1", shards=4, state="RUNNING", reason="None")
    whole = a_job("2", reason="Resources")
    assert behind(small, whole, a_job("3", shards=4)) == {"3": "2"}
    assert behind(small, whole, a_job("3", shards=4, reason="Dependency", dependency="after:2(unfulfilled)"), ours={"3": "2"}) == {"3": "2"}
    assert behind(small, whole, a_job("3", shards=4, reason="Dependency", dependency="afterok:9(unfulfilled)")) == {}  # waits for its own
    late = a_job("3", shards=4, reason="Dependency", dependency="after:2(unfulfilled)")
    for reason in ("None", "BeginTime"):  # slurm has not looked yet, or it was just requeued: what was said stands, nothing new
        assert behind(small, a_job("2", reason=reason), a_job("3", shards=4)) == {}
        assert behind(small, a_job("2", reason=reason), late, ours={"3": "2"}) == {"3": "2"}
    assert behind(small, a_job("2", reason="ReqNodeNotAvail"), a_job("3", shards=4)) == {}  # not for want of room
    urgent = dataclasses.replace(a_job("3"), partition="urgent")
    assert behind(small, whole, urgent) == {} and behind(small, dataclasses.replace(whole, partition="urgent"), a_job("3", shards=4)) == {}
    nine = a_job("2", shards=9, reason="Resources")
    assert behind(small, nine, a_job("3", shards=3), a_job("4", shards=3)) == {"4": "2"}  # 9 and 3 fill the card
    assert behind(small, a_job("3", shards=3, state="RUNNING", reason="None"), nine, a_job("4", shards=1)) == {"4": "2"}  # 3 passed already
    assert behind(small, a_job("2", shards=2, reason="Resources", mem_mb=95_000), a_job("3", shards=2)) == {"3": "2"}  # memory counts too
    assert behind(small, a_job("2", shards=2, reason="Resources", mem_mb=0), a_job("3", shards=2)) == {"3": "2"}  # 0: all of it


def test_the_waiting_jobs_of_a_program_get_their_share_once_it_is_known(records: Callable[..., None], tmp_path: Path) -> None:
    records("1", **{busy.BUSY: {"percent": 40.0, "seconds": 1200, "at": 5}})  # still running
    records("2", **{busy.OPEN: None})
    records("3", **{busy.OPEN: 2})
    records("4")  # its user asked for the card alone
    records("5", command=["python", "other.py"], **{busy.OPEN: None})
    records("6", **{busy.OPEN: None})
    queue = [a_job("1", state="RUNNING"), *(a_job(n) for n in "2345"), a_job("6", state="RUNNING")]
    calls: list[list[str]] = []
    assert busy.tell_waiting("p", TRAIN, a_site(), queue=queue, run=lambda argv: calls.append(argv) or 0) == ["2", "3"]
    assert calls == [["scontrol", "update", "JobId=2", "TresPerNode=gres/shard:5", "NumCPUs=4", "CPUsPerTask=4", "MinCPUsNode=4"],
                     ["scontrol", "update", "JobId=3", "TresPerNode=gres/shard:5", "NumCPUs=2", "CPUsPerTask=2", "MinCPUsNode=2"]]
    assert json.loads((tmp_path / "jobs" / "2.json").read_text())["shards"] == 5
    for quiet in (a_site(sharing_from_history="recommend"), a_site(sharing_from_history="off")):
        assert busy.tell_waiting("p", TRAIN, quiet, queue=queue, run=lambda _argv: pytest.fail("changed")) == []
    assert busy.tell_waiting("p", TRAIN, a_site(), queue=queue, run=lambda _argv: 1) == []  # it had started: slurm refused
    records("7", **ran(9, 97.0))  # a later run fills the card: a job with a share gets all of it back, on cores that are all fast
    records("8", project="q", **{busy.OPEN: None})
    calls.clear()
    shared = [a_job("2", shards=5), a_job("8")]
    assert busy.tell_waiting("p", TRAIN, a_site(), queue=shared, run=lambda argv: calls.append(argv) or 0) == ["2"]
    assert calls == [["scontrol", "update", "JobId=2", "TresPerNode=gres/gpu:1", "NumCPUs=10", "CPUsPerTask=10", "MinCPUsNode=10"]]
