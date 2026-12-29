"""The memory guard (D44): which job it stops, the stop request's protocol, one pass, and what a pending stop needs."""

from __future__ import annotations

import dataclasses
import inspect
from collections.abc import Callable
from pathlib import Path

import pytest

import gpu_jobs
import memory_guard as mg
from gpu_jobs import JobMemory, MemoryStopEnd, QueuedJob

GB = 10**9
NEXT_RUN = 2  # a requeued run of a job: a new slurm start time


def memory(job_id: str, held_gb: float, ask_gb: float, card_gb: float = 0.0, start: int = 1) -> JobMemory:
    return JobMemory(job_id, "u", "n", start, int(held_gb * GB), int(card_gb * GB), int(ask_gb * GB))


def test_policy_stops_the_largest_excess_and_never_a_job_within_its_ask() -> None:
    policy = mg.StopPolicy()
    big, carded, within, noise = memory("7", 20, 10), memory("8", 15, 10, card_gb=3), memory("9", 30, 40), memory("10", 10.5, 10)
    assert policy.choose([noise, within, carded, big], set()) == big  # 10 GB over beats 8 GB over (host + card)
    assert policy.choose([noise, within], set()) is None  # within its ask, or less than MIN_EXCESS over: never
    holds_more, holds_less = memory("12", 12, 2), memory("11", 11, 1)  # both 10 GB over
    assert policy.choose([holds_less, holds_more], set()) == holds_more
    assert policy.choose([memory("21", 11, 1), memory("3", 11, 1)], set()).job_id == "3"  # then the lower id
    assert policy.choose([big, carded], {("7", 1)}) == carded  # a run already being stopped is skipped ...
    assert policy.choose([memory("7", 20, 10, start=NEXT_RUN), carded], {("7", 1)}).start == NEXT_RUN  # ... its next run is not
    assert policy.choose([big, carded], set(), only="8") == carded


class Node:
    """A fake node: a meminfo file, two running jobs' cgroups, a card, a clock, and every call the guard makes."""

    def __init__(self, tmp_path: Path, make_cgroup: Callable[..., Path]) -> None:
        self.state, self.meminfo, self.now = tmp_path / "state", tmp_path / "meminfo", 10_000.0
        self.calls: list[list[object]] = []
        self.lines: list[str] = []
        self.usage: dict[int, float] | None = {100: 2048.0}  # MiB: 2.1 GB on the card for job 7's pid
        self.actuator = mg.Actuator(self.state, scancel=lambda argv: self.calls.append(argv) or 0)
        over = make_cgroup("over", current=20 * GB, cache=0, shmem=0, limit=str(10 * GB), pids="100\n")
        within = make_cgroup("within", current=5 * GB, cache=0, shmem=0, limit=str(10 * GB), pids="200\n")
        paused = make_cgroup("paused", current=40 * GB, cache=0, shmem=0, limit=str(10 * GB), pids="300\n")
        self.jobs = [(QueuedJob("7", "gpu", "RUNNING", "", "big", user="u", start=1), over),
                     (QueuedJob("8", "gpu", "RUNNING", "", "small", user="u", start=2), within),
                     (QueuedJob("9", "cpu", "SUSPENDED", "", "paused", user="u", start=3), paused)]  # never chosen (D20)
        self.free(100)
        self.guard = self.new_guard()

    def new_guard(self) -> mg.MemoryGuard:  # what an agent restart builds
        guard = mg.MemoryGuard(mg.StopPolicy(), self.actuator, meminfo_path=self.meminfo, gpu_usage=self.gpu,
                               clock=lambda: self.now, log=self.lines.append)
        guard.update(self.jobs, level=16 * GB, jobs_memory=87 * GB, usage={100: 1024.0})
        return guard

    def gpu(self, timeout: float) -> dict[int, float] | None:
        self.calls.append(["nvidia-smi", timeout])
        return self.usage

    def free(self, gb: float, anon_gb: float = 0.0) -> None:
        """Free memory, and what processes hold; all else in use is under no heading, as a GPU driver's is."""
        self.meminfo.write_text("MemTotal: 130000000 kB\n" + "".join(
            f"{key}: {round(value * GB / 1024)} kB\n" for key, value in
            (("MemFree", gb), ("MemAvailable", gb), ("AnonPages", anon_gb))))


def test_one_pass_requests_one_stop_holds_off_and_logs_every_decision(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, make_cgroup: Callable[..., Path]) -> None:
    monkeypatch.setattr(gpu_jobs, "SLURM_USER", gpu_jobs.current_user())
    node = Node(tmp_path, make_cgroup)
    assert mg.MemoryGuard(mg.StopPolicy(), node.actuator, meminfo_path=node.meminfo).tick() is None  # nothing handed over
    node.free(20)
    assert node.guard.tick() is None and node.calls == []  # not short: not even nvidia-smi
    node.free(15)
    assert node.guard.tick()["action"] == mg.GuardAction.STOP
    assert node.calls == [["nvidia-smi", mg.GPU_TIMEOUT_S]]  # a request is written; nothing is sent to slurm
    request = mg.StopRequest.read("7", node.state)
    free = gpu_jobs.meminfo(node.meminfo)["MemAvailable"]
    assert (request.start, request.held, request.card, request.ask, request.free) == (1, 20 * GB, 2048 * 2**20, 10 * GB, free)
    assert node.lines[-1] == "[agent] memory guard: free 15.0 GB below 16.0 GB: over their ask: [7 +12.1 GB]; stopping 7 (run 1)"
    node.now += 5
    node.guard = node.new_guard()  # the hold-off is read from the request files, so a restarted agent keeps it
    assert node.guard.tick()["action"] == mg.GuardAction.HOLD and "holding off" in node.lines[-1]
    node.now += 6
    node.usage = None  # nvidia-smi does not answer: the agent's last sample (1 GB on the card) is used, and said
    assert node.guard.tick()["action"] == mg.GuardAction.NONE
    assert node.lines[-2].endswith("did not answer; using the agent's last card sample") and "[7 +11.1 GB], none to stop now" in node.lines[-1]
    node.jobs.pop(0)
    node.guard = node.new_guard()
    node.guard.tick()
    assert node.lines[-1].endswith("none over their ask; leaving it to the health check and earlyoom")
    assert node.guard.heartbeat() == {"level_mb": 16_000, "free_mb": 15_000, "last_action": "none", "last_at": node.now}
    for method in (mg.MemoryGuard.__init__, mg.MemoryGuard.update, mg.MemoryGuard.tick):  # the agent cannot aim it
        assert "only" not in inspect.signature(method).parameters


def test_with_a_silent_driver_the_one_card_job_is_charged_what_the_driver_took_and_nothing_else(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, make_cgroup: Callable[..., Path]) -> None:
    """2026-12-23: the last card reading was from before job 4798's request, so on it no job was over its ask."""
    monkeypatch.setattr(gpu_jobs, "SLURM_USER", gpu_jobs.current_user())
    node = Node(tmp_path, make_cgroup)
    small, cgroup = node.jobs[1]  # 5 GB held of 10 GB asked, nothing on the card yet
    node.jobs, node.usage = [(dataclasses.replace(small, gpus=1), cgroup)], None
    node.free(100, anon_gb=20)
    node.guard = node.new_guard()
    node.free(15, anon_gb=105)  # processes took the 85 GB (a paused job, work outside slurm): never this job's
    assert node.guard.tick()["action"] == mg.GuardAction.NONE
    node.free(15, anon_gb=20)  # the driver took it
    assert node.guard.tick()["job"] == "8"
    assert "the 85.0 GB the driver took since for 8" in node.lines[-2] and "[8 +80.0 GB]" in node.lines[-1]
    request = mg.StopRequest.read("8", node.state)
    assert request.estimated and request.event_fields(MemoryStopEnd.BY_WRAPPER, "")["estimated"]  # said to be worked out
    assert node.calls == [["nvidia-smi", mg.GPU_TIMEOUT_S]]  # a silent driver is not asked again at once ...
    node.now += mg.HOLD_S
    node.guard.tick()
    assert len(node.calls) == len(["first", "after the hold-off"])  # ... but it is later
    two = [memory("8", 5, 10), memory("9", 5, 10)]
    assert mg.with_driver_growth(two, {"8", "9"}, 85 * GB) == two  # two card jobs: nobody can say whose it is
