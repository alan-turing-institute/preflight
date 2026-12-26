"""The agent's decisions, against a fake queue, a fake scontrol, a fake clock and a real state directory."""

from __future__ import annotations

import dataclasses
import json
import os
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path

import agent as agent_module
import card_room
import gpu_jobs
import levels
import memory_guard
import pauses
import pytest
import site_config


def job(
    job_id: str, state: str = "RUNNING", reason: str = "None", priority: int | None = None,
    level: gpu_jobs.Level = gpu_jobs.Level.NORMAL,
) -> gpu_jobs.QueuedJob:
    """A job; by default already at the place its level gives it (the World's agent counts from base 1)."""
    placed = levels.priority_for(level, job_id, 1) if job_id.isdigit() else 1
    return gpu_jobs.QueuedJob(
        job_id, "normal", state, reason, f"p:resume:{job_id}", priority=placed if priority is None else priority,
        level=level,
    )


def done(
    argv: list[str], code: int = 0, out: str = "", err: str = ""
) -> subprocess.CompletedProcess[str]:
    return subprocess.CompletedProcess(argv, code, out, err)


class World:
    def __init__(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(gpu_jobs, "STATE_DIR", tmp_path)
        self.admins: set[str] = set()
        monkeypatch.setattr(
            site_config, "is_admin", lambda _site, user: user in self.admins
        )
        self.dir = tmp_path
        self.queue: list[gpu_jobs.QueuedJob] | None = []
        self.t, self.boot, self.ctld_s = 1000.0, "boot-1", 60.0
        self.has_gpus = True
        self.lap: dict[str, object] | None = None  # the part-time node `lap` as `scontrol show node --json` gives it; None: no such node
        self.shared_state = False
        self.copies: list[list[str]] = []  # every rsync the agent ran, and what it answers: (exit status, stderr)
        self.copy_answer: tuple[int, str] = (0, "")
        self.running = ""  # squeue's "%i|%j|%P" lines for the jobs running on it
        self.nodes = {"n1": "IDLE", "n2": "IDLE+DRAIN"}
        self.reasons: dict[str, str] = {}  # a node's drain reason in `scontrol show node`; default "x"
        self.writes: list[list[str]] = []  # every scontrol update / release, failed ones included
        self.totals = ""  # CPUTot=.. fields of node n1 in `scontrol show nodes -o`, for the idle check
        self.lent = ""  # the same for node n2, a drained part-time machine
        self.fail: set[str] = set()  # scontrol subcommands that answer with an error
        self.records: dict[str, dict[str, str]] = {}
        self.notify_command: tuple[str, ...] = ()
        self.metrics_mode = "off"
        self.smi: dict[int, float] | None = {}  # nvidia-smi's GPU MiB per pid; None when it does not answer
        self.smi_calls = 0
        self.unified = False  # a unified-memory site (D44): then `guard` is the agent's memory guard
        self.guard: memory_guard.MemoryGuard | None = None
        self.extra = ""  # node n1's Extra in `scontrol show node n1 --json`
        self.guard_lines: list[str] = []
        self.cgroups = tmp_path / "cgroup"
        self.containers: list[gpu_jobs.JobContainer] | None = []  # the root health check's map of labelled containers
        self.live: dict[int, str] = {}  # pid -> job of the processes that still exist when the OOM guard names them
        (tmp_path / "agent").mkdir()
        (tmp_path / "agent" / "boot_id").write_text(
            "boot-1\n"
        )  # this boot is already reconciled
        gpu_jobs.write_json(tmp_path / "agent" / "state.json", {"base": 1})  # placed priorities count from job 1
        self.agent = self.new_agent()

    def scontrol(
        self, argv: list[str], **_kw: object
    ) -> subprocess.CompletedProcess[str]:
        match argv[1:3]:
            case ["show", "node"] if "--json" in argv and argv[3] == "n1":
                return done(argv, out=json.dumps({"nodes": [{"name": "n1", "extra": self.extra}]}))
            case ["show", "node"] if "--json" in argv:
                return done(argv, out=json.dumps({"nodes": [self.lap]}))
            case ["-h", "-t"]:  # squeue -h -t R -w NODE
                return done(argv, out=self.running)
            case ["show", "nodes"]:
                return done(
                    argv, out="".join(f"NodeName={n} Arch=x {self.totals if n == 'n1' else self.lent}\n" for n in self.nodes)
                )
            case ["show", "node"]:
                return done(
                    argv,
                    out=f"NodeName={argv[3]} State={self.nodes[argv[3]]} Reason={self.reasons.get(argv[3], 'x')} Comment=y\n",
                )
        self.writes.append(argv if argv[0] == "scancel" else argv[1:])
        return done(argv, int(argv[1] in self.fail))

    def new_agent(self) -> agent_module.Agent:
        gpus = [{"index": 0, "uuid": "GPU-x", "device": "/dev/nvidia0", "type": "t"}] if self.has_gpus else []
        nodes = [{"name": "n1", "cpus": 4, "real_memory_mb": 1000, "gpus": gpus}]
        site = site_config.parse(
            {"name": "t", "nodes": nodes + ([{"name": "lap", "cpus": 8, "real_memory_mb": 30000, "part_time": True,
                                               "address": "10.0.0.2"}] if self.lap else []),
             "notify_command": list(self.notify_command), "metrics": {"mode": self.metrics_mode},
             "shared_state": self.shared_state, "unified_memory": self.unified}
        )
        return agent_module.Agent(
            site,
            self.dir,
            read_queue=lambda: self.queue,
            scontrol=self.scontrol,
            ctld_active_s=lambda: self.ctld_s,
            clock=lambda: self.t,
            boot_id=lambda: self.boot,
            completion=lambda: self.records,
            gpu_usage=self.gpu_usage,
            cgroup_root=self.cgroups,
            pid_job=lambda pid: self.live.get(pid),
            part_time_conf=self.dir / "part_time_nodes.conf",
            copier=lambda argv, **_kw: self.copies.append(argv) or done(argv, self.copy_answer[0], err=self.copy_answer[1]),
            guard=self.guard, hostname="n1.example", node_check_path=self.dir / "node_check.json",
            meminfo_path=self.dir / "meminfo", containers=lambda: self.containers,
        )

    def gpu_usage(self) -> dict[int, float] | None:
        self.smi_calls += 1
        return self.smi

    def unify(self) -> memory_guard.MemoryGuard:
        """Make the site unified-memory, with a memory guard whose scancel is recorded like scontrol's writes."""
        self.unified = True
        (self.dir / "meminfo").write_text("MemTotal: 125000000 kB\nMemAvailable: 100000000 kB\n")
        actuator = memory_guard.Actuator(self.dir, scancel=lambda argv: self.writes.append(argv) or 0)
        self.guard = memory_guard.MemoryGuard(memory_guard.StopPolicy(), actuator, meminfo_path=self.dir / "meminfo",
                                              clock=lambda: self.t, log=self.guard_lines.append)
        self.agent = self.new_agent()
        return self.guard

    def step(self) -> dict[str, object]:
        """What was left before a step is older than it by the clock files are dated by, which moves a few hundred times a second."""
        written = max((path.stat().st_mtime_ns for path in (self.dir / "requests").glob("*")), default=0)
        while time.clock_gettime_ns(agent_module.FILE_CLOCK) <= written < time.time_ns():
            time.sleep(0.0005)
        return self.agent.step()

    def part_time(self, name: str, **request: object) -> Path:
        path = self.dir / "requests" / f"part_time-lap-{name}.json"
        gpu_jobs.write_json(path, request)
        return path

    def request(self, urgent: str, victims: list[str], held: list[str]) -> Path:
        path = self.dir / "requests" / "restore_order-1.json"
        gpu_jobs.write_json(path, {"urgent": urgent, "victims": victims, "held": held})
        return path


@pytest.fixture
def world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> World:
    return World(tmp_path, monkeypatch)


def test_a_fresh_install_notices_its_first_failure_and_an_unanswered_sacct_is_not_no_jobs(world: World) -> None:
    world.records = {}  # first look on a fresh install: nothing has ended yet
    world.step()
    world.records = None  # sacct down: not "no jobs", so nothing is settled
    world.t += agent_module.NOTICES_EVERY_S
    assert "sacct did not answer" in str(world.step())
    world.records = {"5": {"JobId": "5", "JobState": "FAILED", "Name": "n", "UserId": "ann"}}
    world.t += agent_module.NOTICES_EVERY_S
    world.step()
    assert [(e.job, e.action) for e in gpu_jobs.events()] == [("5", "failed")]


def test_the_agent_writes_the_metrics_of_running_jobs_with_the_queues_user_and_removes_the_rest(world: World) -> None:
    scope = world.cgroups / "system.slice" / "n1_slurmstepd.scope"
    (scope / "job_5" / "step_0").mkdir(parents=True)
    (scope / "job_5" / "step_0" / "cgroup.procs").write_text("10\n")
    (scope / "job_5" / "memory.current").write_text("4096\n")
    sluid = world.cgroups / "system.slice" / "slurmstepd.scope" / "s8VSM5Q2WYAV00"  # 26.05: named by the job's SLUID
    sluid.mkdir(parents=True)
    (sluid / "memory.current").write_text("2048\n")
    (scope / "job_7").mkdir()  # job 7 is being torn down: its cgroup lingers, its series should not
    world.metrics_mode, world.smi = "local", {10: 300.0, 20: 50.0}
    world.agent = world.new_agent()
    metrics = world.dir / "metrics"
    metrics.mkdir()
    for planted in ("job_5.prom", "job_9.prom", "job_8.prom.tmp"):  # another user's forgery, a dead job's file, a stale temp
        (metrics / planted).write_text("forged\n")
    running = dataclasses.replace(job("5"), user="ann", name="proj:train")
    world.queue = [running, job("7", "COMPLETING"), dataclasses.replace(job("6"), user="bob"),
                   dataclasses.replace(job("8"), sluid="s8VSM5Q2WYAV00")]
    (world.cgroups / "system.slice" / "docker-c.scope").mkdir()
    (world.cgroups / "system.slice" / "docker-c.scope" / "memory.current").write_text("1000\n")
    world.containers = [gpu_jobs.JobContainer("c" * 64, "8", float(world.queue[3].start), "/system.slice/docker-c.scope")]
    world.step()
    assert sorted(path.name for path in metrics.iterdir()) == ["job_5.prom", "job_8.prom"]  # job 6 runs, but on another node (no cgroup here), 7 is ending, the rest is gone
    text = (metrics / "job_5.prom").read_text()
    assert 'jobid="5",user="ann",project="proj"' in text  # the queue's user, never the writer's
    assert f"}} {300 * agent_module.MIB}\n" in text and "} 4096\n" in text  # pid 20 is nobody's here
    assert "} 3048\n" in (metrics / "job_8.prom").read_text()  # its cgroup and its run's docker container
    world.queue, world.smi = [], None  # job 5 ended, but nvidia-smi is silent: unknown is not zero
    assert "nvidia-smi did not answer" in str(world.step())
    assert (metrics / "job_5.prom").exists()
    world.smi = {}
    world.step()
    assert not list(metrics.iterdir())
    world.queue, world.has_gpus, world.smi = [running], False, None  # a site without GPUs has no nvidia-smi: CPU memory only, no error
    world.agent = world.new_agent()
    world.step()  # without GPUs nothing waits for nvidia-smi, so the file is written
    assert "} 0\n" in (metrics / "job_5.prom").read_text() and "} 4096\n" in (metrics / "job_5.prom").read_text()


def kill(pid: int) -> str:
    return json.dumps({"MESSAGE": f'sending SIGTERM to process {pid} uid 1000 "python": badness 1508, VmRSS 695 MiB',
                       "__REALTIME_TIMESTAMP": "1792500000000000"})


def test_oom_guard_kills_are_recorded_for_the_job_that_lost_the_process_and_dropped_once_it_leaves(world: World) -> None:
    # earlyoom's own line, measured in the journal 2026-10-22 13:45:55 (job 428); anything else is no kill
    assert agent_module.kill_from_entry(kill(42)) == (42, "SIGTERM", 1792500000.0)
    assert agent_module.kill_from_entry('{"MESSAGE": "process exited after 2.6 seconds"}') is None
    assert agent_module.kill_from_entry(json.dumps({"MESSAGE": list(b'sending SIGKILL to process 7 uid 0 "\xff"')})) == (
        7, "SIGKILL", pytest.approx(agent_module.time.time(), abs=60))  # non-UTF-8 text comes as bytes
    scope = world.cgroups / "system.slice" / "n1_slurmstepd.scope" / "job_5"
    scope.mkdir(parents=True)
    (scope / "cgroup.procs").write_text("10\n11\n")
    world.queue = [job("5"), job("6", "PENDING")]
    world.step()  # learns job 5's processes
    world.live = {12: "6"}
    watch = agent_module.OomWatch(world.agent.record_kill)
    lines = [kill(12) + "\n", kill(11) + "\n", kill(99) + "\n",
             "No journal files were opened due to insufficient permissions.\n"]
    watch.follow(lambda *_a, **_k: subprocess.Popen(["printf", "%s", "".join(lines)], stdout=subprocess.PIPE, text=True))
    kills = world.dir / "agent" / "oom_kills"
    # pid 12 named while alive; pid 11 gone already, found in the last step's processes; pid 99 belongs to no job
    assert sorted(p.name for p in kills.iterdir()) == ["job_5.json", "job_6.json"]
    assert json.loads((kills / "job_5.json").read_text())["pid"] == 11
    world.agent.watch = watch
    assert "insufficient permissions" in str(world.step())  # a follower that cannot read the journal says so
    world.queue = [job("6", "PENDING")]  # job 5 has left the queue: its wrapper has read its record already
    world.step()
    assert sorted(p.name for p in kills.iterdir()) == ["job_6.json"]


GB = 10**9
SCOPE = "cgroup/system.slice/n1_slurmstepd.scope"
OVER, STOP = frozenset({gpu_jobs.EventAction.OVER_ASK}), frozenset({gpu_jobs.EventAction.MEMORY_STOP})
FIRST_RUN = 100  # slurm start times of a job's runs
SITE_LEVEL_MB, FILE_LEVEL_MB, EXTRA_LEVEL_MB = 16_000, 20_000, 30_000  # the site default, the settings, the Extra


def test_a_unified_node_tells_each_run_over_its_ask_once_from_one_card_sample_per_step(
        world: World, make_cgroup: Callable[..., Path], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(gpu_jobs, "SLURM_USER", gpu_jobs.current_user())  # the agent writes the events here
    make_cgroup(f"{SCOPE}/job_5", current=3 * GB, cache=0, shmem=0, limit=str(GB), pids="10\n")  # 2 GB over, + card
    make_cgroup(f"{SCOPE}/job_6", current=GB + GB // 2, cache=0, shmem=0, limit=str(GB), pids="20\n")  # 0.5 GB: noise
    world.smi, world.metrics_mode = {10: 512.0}, "local"
    world.unify()
    over = dataclasses.replace(job("5"), user="ann", name="p:resume:big", start=FIRST_RUN)
    world.queue = [over, dataclasses.replace(job("6"), start=101)]
    world.step()
    beat = world.step()
    assert world.smi_calls == len(["first step", "second step"]) and (world.dir / "metrics" / "job_5.prom").exists()  # one sample feeds both
    told = gpu_jobs.agent_notices("5", OVER)
    assert len(told) == 1 and told[0].fields["start"] == FIRST_RUN and told[0].fields["card"] == 512 * 2**20
    assert told[0].fields["message"] == "job 5 (p:resume:big) uses 3.5 GB (memory 3.0 GB + card 537 MB), over its ask of 1.0 GB"
    assert gpu_jobs.agent_notices("6", OVER) == []
    world.agent = world.new_agent()  # a restarted agent does not tell the same run again ...
    world.step()
    world.queue = [dataclasses.replace(over, start=200)]  # ... but a requeued run is a new one
    world.step()
    assert [e.fields["start"] for e in gpu_jobs.agent_notices("5", OVER)] == [100, 200]
    # the guard watches this node at the health check's own level: the site's 16 GB, then the node's valid Extra
    assert beat["memory_guard"]["level_mb"] == SITE_LEVEL_MB
    settings = {"node": "n1", "close_below_mb": FILE_LEVEL_MB, "push_back_below_mb": 10_000, "meminfo_path": "/proc/meminfo",
                "power_supply_dir": "/x", "state_path": "/x", "log_path": "/x"}
    (world.dir / "node_check.json").write_text(json.dumps(settings))
    world.extra = json.dumps({"close_below_mb": EXTRA_LEVEL_MB})
    assert world.step()["memory_guard"]["level_mb"] == EXTRA_LEVEL_MB
    world.extra = json.dumps({"close_below_mb": "lots"})
    beat = world.step()
    assert beat["memory_guard"]["level_mb"] == FILE_LEVEL_MB and "Extra ignored" in beat["last_error"]


def test_the_agent_carries_a_stop_to_its_end_and_records_each_outcome_once(
        world: World, monkeypatch: pytest.MonkeyPatch) -> None:
    me = gpu_jobs.current_user()
    monkeypatch.setattr(gpu_jobs, "SLURM_USER", me)
    guard = world.unify()
    running = dataclasses.replace(job("5"), user=me, name="p:resume:big", start=100)
    world.queue = [running]

    def stop(start: int) -> memory_guard.StopRequest:
        return guard.actuator.request(gpu_jobs.JobMemory("5", me, "p:resume:big", start, 3 * GB, GB, GB), 15 * GB, world.t)

    def ends() -> list[str]:
        return [str(e.fields["ended"]) for e in gpu_jobs.agent_notices("5", STOP)]

    scancel = ["scancel", "--signal=KILL", "5"]
    stop(100)
    world.t += memory_guard.ACK_S - 1
    world.step()
    assert scancel not in world.writes
    world.t += 1  # no acknowledgement in 2 s (a plain sbatch job, or a hung wrapper): scancel
    world.step()
    assert world.writes.count(scancel) == 1 and ends() == ["by_scancel"]
    world.t += memory_guard.STUCK_S  # still there 15 s later: recorded as not ended, once
    world.step()
    world.step()
    assert ends() == ["by_scancel", "not_ended"] and world.writes.count(scancel) == 1
    world.queue = []
    world.step()
    assert not memory_guard.stop_path("5", world.dir).exists()  # gone, recorded and past the hold-off: pruned
    # acknowledged by the wrapper: no scancel until 15 s, then not ended and scancel anyway (an ack never protects)
    world.queue = [dataclasses.replace(running, start=300)]
    request = stop(300)
    gpu_jobs.update_sidecar("5", **request.ack_fields(world.t))
    world.t += memory_guard.STUCK_S - 1
    world.step()
    assert world.writes.count(scancel) == 1
    world.t += 1
    world.step()
    assert world.writes.count(scancel) == len(["first run", "second run"]) and ends() == ["by_scancel", "not_ended", "not_ended"]
    # a run its wrapper ended (here requeued, a new start): by the wrapper, and its total sizes the next run
    world.queue = [dataclasses.replace(running, start=400)]
    stop(400)
    world.queue = [dataclasses.replace(running, start=500)]
    world.step()
    assert ends()[-1] == "by_wrapper" and gpu_jobs.agent_notices("5", STOP)[-1].fields["total"] == 4 * GB
    world.t += memory_guard.HOLD_S
    world.step()
    assert not memory_guard.stop_path("5", world.dir).exists()  # the older run's request is gone


def test_a_unified_node_records_its_outside_use_each_minute_and_a_separate_memory_site_none_of_it(
        world: World, make_cgroup: Callable[..., Path], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(gpu_jobs, "SLURM_USER", gpu_jobs.current_user())
    make_cgroup(f"{SCOPE}/job_5", current=3 * GB, cache=0, shmem=0, limit=str(GB), pids="10\n")
    world.smi, world.queue = {10: 1000.0}, [dataclasses.replace(job("5"), start=FIRST_RUN)]
    world.metrics_mode = "local"  # the memory step runs for the metrics ...
    world.agent = world.new_agent()  # ... but a site that is not unified gets no guard, no record and no over_ask
    beat = world.step()
    assert "memory_guard" not in beat and not (world.dir / "agent" / "outside").exists()
    assert gpu_jobs.agent_notices("5", OVER) == []
    world.unify()
    # the run's docker container is the job's, not outside use; one left by an earlier run of the id is outside use
    mine = gpu_jobs.cgroup_of(os.getpid())  # a real process stands for the container's, so its card memory is found
    make_cgroup(f"cgroup{mine}", current=2 * GB, cache=GB, shmem=0)  # holds 1 GB
    world.smi[os.getpid()] = 500.0
    make_cgroup("cgroup/system.slice/old.scope", current=GB, cache=0, shmem=0)  # the earlier run's: outside use
    world.containers = [gpu_jobs.JobContainer("a" * 64, "5", FIRST_RUN, mine),
                        gpu_jobs.JobContainer("b" * 64, "5", FIRST_RUN - 1, "/system.slice/old.scope")]
    folder = world.dir / "agent" / "outside"
    folder.mkdir()
    old = folder / f"{time.strftime('%Y-%m-%d', time.localtime(world.t - 15 * 86400))}.jsonl"
    old.write_text("{}\n")
    world.step()
    world.t += agent_module.OUTSIDE_EVERY_S - 1
    world.step()  # not yet a minute: one line only
    [line] = [json.loads(text) for path in folder.glob("*.jsonl") for text in path.read_text().splitlines()]
    used = (125_000_000 - 100_000_000) * 1024
    in_containers = GB + 500 * 2**20
    assert line == {"t": int(world.t - agent_module.OUTSIDE_EVERY_S + 1), "node": "n1", "used": used,
                    "jobs_held": 3 * GB, "jobs_card": 1000 * 2**20, "jobs_containers": in_containers,
                    "outside": used - 3 * GB - 1000 * 2**20 - in_containers}
    assert not old.exists()  # older than 14 days


def test_once_the_driver_is_silent_the_guard_still_finds_the_job_that_took_the_memory(
        world: World, make_cgroup: Callable[..., Path], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(gpu_jobs, "SLURM_USER", gpu_jobs.current_user())
    make_cgroup(f"{SCOPE}/job_5", current=GB, cache=0, shmem=0, limit=str(4 * GB), pids="10\n")
    world.smi, world.queue = {10: 100.0}, [dataclasses.replace(job("5"), start=FIRST_RUN, gpus=1)]
    guard = world.unify()
    (world.dir / "meminfo").write_text("MemTotal: 125000000 kB\nMemFree: 100000000 kB\nMemAvailable: 100000000 kB\n")
    world.step()  # a good reading: what the driver holds now is the guard's baseline
    world.smi, guard.gpu_usage = None, lambda timeout: None
    (world.dir / "meminfo").write_text("MemTotal: 125000000 kB\nMemFree: 9000000 kB\nMemAvailable: 10000000 kB\n")
    world.step()  # the driver no longer answers: the good reading must survive this step
    assert guard.tick()["job"] == "5"


def test_slurmctld_uptime_probe_reads_the_monotonic_timestamp() -> None:
    out = "ActiveState=active\nActiveEnterTimestampMonotonic=23287769\n"
    assert agent_module.slurmctld_active_s(
        lambda argv, **_kw: done(argv, out=out), lambda: 100.0
    ) == pytest.approx(76.712231)
    assert (
        agent_module.slurmctld_active_s(
            lambda argv, **_kw: done(argv, out="ActiveState=inactive\n")
        )
        is None
    )


def test_nodes_are_undrained_once_per_boot_after_slurmctld_settles_and_drained_ones_are_skipped(
    world: World,
) -> None:
    world.lap = {"name": "lap", "state": ["IDLE"], "reason": "", "extra": ""}
    world.agent = world.new_agent()
    world.nodes["lap"] = "DOWN*"  # a part-time node switched off: left to its health check, it does not stall the boot
    world.boot, world.ctld_s = "boot-2", 10.0
    world.step()
    assert (
        world.writes == []
        and (world.dir / "agent" / "boot_id").read_text() == "boot-1\n"
    )  # waits for slurmctld
    world.ctld_s, world.fail = 60.0, {"update"}
    world.step()  # the undrain fails: the boot is not marked reconciled, so the next look tries again
    assert (world.dir / "agent" / "boot_id").read_text() == "boot-1\n"
    world.fail = set()
    world.writes.clear()
    beat = world.step()
    assert world.writes == [
        ["update", "nodename=n1", "state=undrain"]
    ]  # n2 is drained on purpose
    assert beat["boot_reconciled_at"] == int(world.t)
    world.step()
    world.agent = world.new_agent()  # a restart in the same boot
    world.step()
    assert len(world.writes) == 1
    world.boot = "boot-3"
    world.step()
    assert (
        world.writes == [["update", "nodename=n1", "state=undrain"]] * 2
    )  # once more for the new boot
    world.nodes["n2"], world.reasons["n2"] = "DOWN+DRAIN", "Kill task failed (JobId=2187 StepId=batch)"
    world.boot = "boot-4"
    world.step()  # a process slurm could not kill drained n2; the reboot ended it, so n2 is released too
    assert world.writes[-2:] == [["update", "nodename=n1", "state=undrain"], ["update", "nodename=n2", "state=undrain"]]


def test_waiting_jobs_get_the_place_their_level_and_id_give_them_and_nothing_else_is_touched(world: World) -> None:
    high = levels.priority_for(gpu_jobs.Level.HIGH, "5", 1)
    world.queue = [
        job("5", "PENDING", "Priority", 4294901630, gpu_jobs.Level.HIGH),  # just submitted: slurm's own number
        job("6", "PENDING", "Priority", 50),  # an admin's hand-set priority: overwritten (D18)
        job("7", "PENDING", "JobHeldUser", 0),  # held: slurm refuses a priority, and it waits for its owner anyway
        job("8", "RUNNING", priority=3),  # running: its priority no longer matters
        job("9", "PENDING", "Priority"),  # already in place
    ]
    world.fail = {"update"}
    assert "placing job 5 failed; will retry" in str(world.step()["last_error"])
    world.fail = set()
    world.writes.clear()
    world.agent = world.new_agent()  # nothing to remember: the place comes from the level and id alone
    world.step()
    assert world.writes == [["update", "jobid=5", f"priority={high}"],
                            ["update", "jobid=6", f"priority={levels.priority_for(gpu_jobs.Level.NORMAL, '6', 1)}"]]
    # a fresh agent, with no base saved, counts from the lowest live job: jobs far past the span keep their order
    (world.dir / "agent" / "state.json").unlink()
    world.agent = world.new_agent()
    world.queue = [job("40000", "PENDING", "Priority", 5), job("40001", "PENDING", "Priority", 5)]
    world.writes.clear()
    world.step()
    first, second = (int(w[2].split("=")[1]) for w in world.writes)
    assert first > second and agent_module.gpu_jobs.read_json(world.dir / "agent" / "state.json")["base"] == 40000
    # a user in the site's priority_users waits at least at that level, whatever the job asked (D59)
    world.agent.site = dataclasses.replace(world.agent.site, priority_users={"carol": gpu_jobs.Level.NORMAL})
    world.queue = [dataclasses.replace(job("40002", "PENDING", "Priority", 5, gpu_jobs.Level.LOW), user="carol")]
    world.writes.clear()
    world.step()
    assert world.writes == [["update", "jobid=40002", f"priority={levels.priority_for(gpu_jobs.Level.NORMAL, '40002', 40000)}"]]


def test_a_silent_squeue_keeps_the_state_and_acts_on_nothing(world: World) -> None:
    world.queue = [job("5", "PENDING", "JobHeldUser", 0)]
    world.step()
    saved = (world.dir / "agent" / "state.json").read_text()
    world.queue = None
    world.request("9", ["1"], ["7"])
    world.admins = {gpu_jobs._owner(world.dir / "requests" / "restore_order-1.json")}
    beat = world.step()
    assert "squeue did not answer" in str(beat["last_error"])
    assert (world.dir / "agent" / "state.json").read_text() == saved
    assert [w for w in world.writes if w[0] == "release"] == []


def test_restore_order_ignores_a_non_admin_then_releases_for_an_admin_once_the_urgent_job_ended_and_victims_run(
    world: World,
) -> None:
    # Victim 1 is pre-empted; victim 2 is one slurm did not need and never stops; urgent job 9.
    path = world.request("9", ["1", "2"], ["7", "-x", "7 8"])  # only a plain job id reaches scontrol
    world.admins = set()
    world.queue = [job("1"), job("2")]
    world.step()  # not an admin's request: ignored whatever the queue says
    assert world.writes == [] and path.exists()
    world.admins = {gpu_jobs._owner(path)}
    world.queue = [job("9", "PENDING", "Resources"), job("1"), job("2")]
    world.step()  # every victim still runs: the pre-emption has not happened yet
    assert world.writes == []
    world.queue = [job("9"), job("1", "PENDING", "BeginTime"), job("2")]
    world.step()  # the urgent job runs, the victim is requeued
    world.queue = [job("1", "PENDING", "BeginTime"), job("2")]
    world.step()  # the urgent job ended, the victim has not started again yet
    assert world.writes == []
    world.queue = [job("1"), job("2"), job("7", "PENDING", "JobHeldAdmin", 0)]
    world.fail = {"release"}
    world.step()  # the release fails: the request stays, to be tried again
    assert path.exists()
    world.fail = set()
    world.writes.clear()
    world.step()  # victim 2 never stopped, and still does not keep job 7 held
    placed = ["update", "jobid=7", f"priority={levels.priority_for(gpu_jobs.Level.NORMAL, '7', 1)}"]
    assert world.writes == [["release", "7"], placed] and not path.exists()
    assert [e.action for e in gpu_jobs.events("7")] == [gpu_jobs.EventAction.RELEASE]  # the page stops showing the hold
    path = world.request("10", ["3"], ["8", "11"])
    world.queue = [job("3", "PENDING", "JobHeldAdmin", 0), job("8", "PENDING", "JobHeldUser", 0, gpu_jobs.Level.LOW),
                   job("11", "PENDING", "JobHeldUser", 0, gpu_jobs.Level.HIGH)]
    world.writes.clear()
    world.step()  # a held victim will not start by itself: it must not keep jobs 8 and 11 held forever
    # one at a time, best place first (with the card free, the first released takes it), each placed at once
    assert world.writes == [["release", "11"], ["update", "jobid=11", f"priority={levels.priority_for(gpu_jobs.Level.HIGH, '11', 1)}"],
                            ["release", "8"], ["update", "jobid=8", f"priority={levels.priority_for(gpu_jobs.Level.LOW, '8', 1)}"]]
    gpu_jobs.write_json(path, {"victims": ["3"], "held": ["8", "11"]})
    world.writes.clear()
    world.step()  # a request naming no urgent job is ignored
    assert world.writes == []


def test_restore_order_does_not_wait_for_a_victim_that_a_held_job_cannot_overtake(world: World) -> None:
    # 2026-11-29: four victims, one in `normal`, three in `cpu_fill`; a cpu_fill one waited for cores 55 minutes (more
    # urgent work kept pre-empting them) and the held jobs waited with it, though they cannot take its place.
    path = world.request("9", ["1", "2", "3"], ["7"])
    world.admins = {gpu_jobs._owner(path)}
    fill = dataclasses.replace(job("2", "PENDING", "Resources"), partition="cpu_fill,part_time")
    fill_alone = dataclasses.replace(job("3", "PENDING", "Resources"), partition="cpu_fill")
    held = job("7", "PENDING", "JobHeldAdmin", 0)
    world.queue = [job("1", "PENDING", "BeginTime"), fill, fill_alone, held]
    world.step()  # the card victim has not started again: its place is what the hold protects
    assert world.writes == [] and path.exists()
    world.queue = [job("1"), fill, fill_alone, held]
    world.step()  # it runs; the cpu_fill victims still wait for cores
    assert [w[0] for w in world.writes] == ["release", "update"] and not path.exists()
    world.queue = [job("1"), dataclasses.replace(job("2", "PENDING", "Resources"), partition="cpu_fill,normal")]
    path = world.request("10", ["2"], ["8"])
    world.queue.append(job("8", "PENDING", "JobHeldAdmin", 0))
    world.writes.clear()
    world.step()  # a job that also asked for a GPU partition can be overtaken there: it is waited for
    assert world.writes == [] and path.exists()


@pytest.mark.parametrize(("reason", "sharing", "released"), [("Dependency", False, True), ("Resources", True, True), ("Priority", True, True),
                                                             ("Resources", False, False), ("BeginTime", True, False)])
def test_restore_order_ends_once_the_victim_is_back_in_line(world: World, reason: str, sharing: bool, released: bool) -> None:
    # 2026-12-25: the victim waited behind jobs of a higher level, and two jobs stayed held for over three hours after the urgent one
    path = world.request("9", ["1"], ["7"])
    world.admins = {gpu_jobs._owner(path)}
    world.agent.site = dataclasses.replace(world.agent.site, nodes=tuple(
        dataclasses.replace(node, gpus=tuple(dataclasses.replace(gpu, shards=4 if sharing else 0) for gpu in node.gpus)) for node in world.agent.site.nodes))
    assert world.agent.site.sharing is sharing
    world.queue = [job("1", "PENDING", reason), job("7", "PENDING", "JobHeldAdmin", 0)]
    world.step()
    assert ("release" in [w[0] for w in world.writes]) is released is not path.exists()


def test_restore_order_releases_once_when_the_victim_left_and_the_file_cannot_be_deleted(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = world.request("9", ["1"], ["7", "8"])
    world.admins = {gpu_jobs._owner(path)}
    monkeypatch.setattr(
        gpu_jobs, "remove_quietly", lambda _path: None
    )  # SlurmUser owns none of the request files
    world.queue = [job("7", "PENDING", "JobHeldAdmin", priority=0)]  # 8 has left the queue: slurm would refuse it
    world.step()
    world.step()
    assert [w for w in world.writes if w[0] == "release"] == [["release", "7"]]  # once, and done (no retry for ever)


def test_restore_order_waits_for_a_queue_read_after_the_request_was_written(world: World) -> None:
    # urgent.py submits, then writes its request; a queue read from before the submission lacks the urgent job, and
    # judged against it the request looks finished (measured in the e2e, 2026-10-20: the held job was released at once).
    paths: list[Path] = []

    def read_queue() -> list:
        paths.append(world.request("9", ["1"], ["7"]))  # written while this step is between its read and its look
        world.admins = {gpu_jobs._owner(paths[0])}
        return [job("1")]

    world.agent.read_queue = read_queue
    world.step()
    assert world.writes == [] and paths[0].exists()  # judged on the next step, against a queue that has job 9


def test_failed_jobs_raise_an_event_and_run_the_notify_command_once(
    world: World, tmp_path: Path
) -> None:
    sink = tmp_path / "notified"
    script = "import os,sys; open(sys.argv[1],'a').write(' '.join(os.environ[k] for k in sys.argv[2:])+'\\n')"
    world.notify_command = (
        sys.executable,
        "-c",
        script,
        str(sink),
        "GPUJOBS_JOB",
        "GPUJOBS_STATE",
        "GPUJOBS_USER",
        "GPUJOBS_NAME",
        "GPUJOBS_EVENT",
        "GPUJOBS_PROJECT",
    )
    world.agent = world.new_agent()
    world.agent.notify = agent_module.notify_run
    world.records = {"3": {"JobId": "3", "JobState": "FAILED", "Name": "old"}}
    world.step()  # the log's history is not news
    world.records |= {
        "9": {
            "JobId": "9",
            "JobState": "OUT_OF_MEMORY",
            "Name": "p:resume:train\x1b[2J",
            "UserId": "user1(1000)",
        },
        "10": {
            "JobId": "10",
            "JobState": "COMPLETED",
            "Name": "ok",
            "UserId": "user1(1000)",
        },
        "11": {
            "JobId": "11",
            "JobState": "PENDING",
            "Name": "requeued",
            "UserId": "user1(1000)",
        },
    }
    world.step()
    assert gpu_jobs.events() == []  # accounting is asked at most every NOTICES_EVERY_S, not every loop
    world.t += agent_module.NOTICES_EVERY_S
    world.step()
    world.step()
    assert [(e.job, e.action, e.fields) for e in gpu_jobs.events()] == [
        ("9", "failed", {"state": "OUT_OF_MEMORY", "name": "p:resume:train\x1b[2J"})
    ]
    assert sink.read_text() == "9 OUT_OF_MEMORY user1 p:resume:train?[2J failed p\n"  # the notify command gets it shown, not live
    assert json.loads((world.dir / "agent" / "state.json").read_text())[
        "ended_seen"
    ] == ["3", "9", "10"]


def q(job_id: str, partition: str, state: str = "RUNNING", cpus: int = 2, mem: int | None = 100, gpus: int = 0,
      reason: str = "None", cores: str = "") -> gpu_jobs.QueuedJob:
    """A job; `cores` like "0-1" names the cores slurm gave it (by default, two of its own past every other job's)."""
    if not cores and state in {"RUNNING", "SUSPENDED"}:
        cores = f"{10 * int(job_id)}-{10 * int(job_id) + cpus - 1}"
    first, _, last = cores.partition("-")
    given = frozenset(f"n:0:{c}" for c in range(int(first), int(last or first) + 1)) if cores else frozenset()
    return gpu_jobs.QueuedJob(job_id, partition, state, reason, f"p:resume:{job_id}", user=gpu_jobs.current_user(),
                              priority=1, gpus=gpus, cpus=cpus, mem_mb=mem, cores=given)


def plan(queue: list, suspended: set, cpus: int = 8, cap: int = 8, consent: dict | None = None,
         given_up: frozenset = frozenset()) -> tuple:
    rules = gpu_jobs.RoomRules(site_config.Node("n", cpus, 1000, ()), cap)
    room = gpu_jobs.plan_room(queue, suspended, rules, consent, given_up)
    return list(room.suspend), list(room.resume)


def test_room_for_a_service_job_comes_from_the_newest_cpu_jobs_and_is_given_back_only_on_free_cores() -> None:
    full = [q("1", "normal", cpus=4, gpus=1), q("2", "cpu"), q("3", "cpu")]  # 8 cores, all taken
    waiting = q("9", "service", "PENDING", reason="Resources")
    assert plan([*full, waiting], set()) == (["3"], [])  # the newest cpu job, enough for its 2 cores
    outside = dataclasses.replace(full[2], outside="c")  # it drives a machine elsewhere, which would go on unwatched
    assert plan([*full[:2], outside, waiting], set()) == (["2"], [])
    assert plan([*full, q("9", "service", "PENDING", cpus=6, reason="Resources")], set()) == ([], [])  # cannot cover 6
    assert plan([*full, q("9", "service", "PENDING", mem=950, reason="Resources")], set()) == ([], [])  # no memory
    for reason in ("Dependency", "ReqNodeNotAvail", "PartitionConfig", "QOSMaxCpuPerUserLimit"):  # not cores
        assert plan([*full, q("9", "service", "PENDING", reason=reason)], set()) == ([], []), reason
    assert plan([*full, waiting], set(), given_up=frozenset({"9"})) == ([], [])
    assert plan([*full, q("4", "cpu", mem=None), waiting], set(), cpus=10) == ([], [])  # free memory unknown
    # the owner's consent (D9): only the jobs named, or none at all; and only within the service partition's cores
    assert plan([*full, waiting], set(), consent={"9": frozenset({"2"})}) == (["2"], [])
    assert plan([*full, waiting], set(), consent={"9": frozenset()}) == ([], [])
    assert plan([*full, q("8", "service"), waiting], set(), cpus=10, cap=3) == ([], [])  # 8 holds 2 of its 3
    # resumed only on its own cores (slurm puts it back there unchecked): case A of the review, the service job on them
    frozen = [full[0], full[1], q("3", "cpu", "SUSPENDED", cores="30-31")]
    assert plan([full[1], frozen[2], q("9", "service", cores="30-31")], {"3"}) == ([], [])  # the GPU job ended: still
    assert plan([*frozen, q("9", "service", cores="40-41")], {"3"}) == ([], ["3"])  # its own cores are free
    assert plan(frozen, {"3"}) == ([], ["3"])  # the service job has gone
    assert plan([*frozen, waiting], {"3"}) == ([], [])  # a service job it could help waits: its cores are free for it
    assert plan([*frozen, q("8", "service", "PENDING", cpus=6, reason="Resources")], {"3"}) == ([], ["3"])  # cannot
    unknown = dataclasses.replace(full[1], cores=frozenset())  # a running job whose cores squeue did not give
    assert plan([full[0], unknown, frozen[2]], {"3"}) == ([], [])


def test_the_service_planner_counts_the_jobs_memory_not_the_real_memory(world: World) -> None:
    """A node keeping memory back (MemSpecLimit) lends 523 of its 1,000 MB: a service job asking 600 cannot start there, so
    no cpu job is held or suspended for it."""
    node = dataclasses.replace(world.agent.site.nodes[0], jobs_memory_gb=0.5)
    assert node.jobs_mb < 600 < node.real_memory_mb
    world.agent.site = dataclasses.replace(world.agent.site, nodes=[node], service=site_config.Service(2, "svc"))
    world.queue = [q("1", "normal", gpus=1), q("2", "cpu"), q("9", "service", "PENDING", mem=600, reason="Resources")]
    world.step()
    assert [w for w in world.writes if w[0] in {"hold", "suspend"}] == []


def test_the_agent_holds_waiting_cpu_jobs_one_at_a_time_before_suspending_and_undoes_it_all_after(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    world.agent.site = dataclasses.replace(world.agent.site, service=site_config.Service(2, "svc"))
    room = lambda: [w for w in world.writes if w[0] in {"hold", "suspend", "resume", "release", "uhold"}]  # noqa: E731
    others = [q("6", "normal", "PENDING", gpus=1, reason="Resources"), q("7", "urgent", "PENDING", reason="Resources")]
    full = [q("1", "normal", gpus=1), q("2", "cpu"), q("4", "cpu", "PENDING", reason="Resources"),
            q("5", "cpu", "PENDING", reason="Resources"), *others]
    world.queue = [*full, q("9", "service", "PENDING", reason="Resources")]
    gpu_jobs.update_sidecar("9", may_suspend=[])  # submit.py --no-suspend: its owner agreed to suspend nothing (D9)
    world.step()
    assert room() == []
    gpu_jobs.update_sidecar("9", may_suspend=["2"])  # --suspend 2
    world.fail = {"hold"}
    world.step()
    assert room() == [["hold", "4"], ["hold", "5"]]  # failed: nothing suspended, as a cpu job not held could take them
    world.fail, world.writes = set(), []
    world.step()
    assert room() == [["hold", "4"], ["hold", "5"], ["suspend", "2"]]  # cpu jobs only: GPU and urgent ones never
    saved = json.loads((world.dir / "agent" / "state.json").read_text())
    assert saved["suspended"] == ["2"] and set(saved["held"]) == {"4", "5"}
    world.writes.clear()
    held = [q("4", "cpu", "PENDING", reason="JobHeldAdmin"), q("5", "cpu", "PENDING", reason=gpu_jobs.Reason.HELD_REQUEUE)]
    world.queue = [full[0], q("2", "cpu", "SUSPENDED", cores="20-21"), *held, *others, q("9", "service", cores="20-21")]
    owner = gpu_jobs._owner
    monkeypatch.setattr(gpu_jobs, "_owner", lambda path: "mallory" if path.name.startswith("pause-4") else owner(path))
    pauses.arm("5", pauses.PauseEnd(at=1))  # its owner paused it meanwhile, and that pause is already due to end
    pauses.arm("4", pauses.PauseEnd())  # someone else's record names job 4: not its owner's
    world.step()
    assert room() == []  # the service job runs on its cores: the agent's own hold on job 5 outlasts its pause
    world.queue = [full[0], q("2", "cpu", "SUSPENDED", cores="20-21"), *held, *others]  # the service job has gone
    world.step()
    assert room() == [["resume", "2"], ["uhold", "5"], ["release", "4"]]  # one call: the owner's hold, never a gap
    assert json.loads((world.dir / "agent" / "state.json").read_text())["held"] == {}
    world.queue = [full[0], q("2", "cpu", cores="20-21"), q("5", "cpu", "PENDING", reason="JobHeldUser"), *others]
    world.step()
    assert room()[3:] == [["release", "5"]]  # now only its pause held it, and that is over


def test_a_service_job_that_does_not_start_once_room_is_made_gets_it_taken_back(world: World) -> None:
    world.agent.site = dataclasses.replace(world.agent.site, service=site_config.Service(2, "svc"))
    stuck = q("9", "service", "PENDING", reason="Resources")
    world.queue = [q("1", "normal", gpus=1), q("2", "cpu"), stuck]
    world.step()
    world.queue = [q("1", "normal", gpus=1), q("2", "cpu", "SUSPENDED", cores="20-21"), stuck]  # cores free, it waits
    world.t += agent_module.ROOM_WAIT_S + 1
    world.writes.clear()
    world.step()
    assert ["resume", "2"] in world.writes
    assert set(json.loads((world.dir / "agent" / "state.json").read_text())["given_up"]) == {"9"}
    world.queue = [q("1", "normal", gpus=1), q("2", "cpu"), stuck]  # resumed; 9 still waits
    world.writes.clear()
    world.step()
    assert ["suspend", "2"] not in world.writes  # passed over for a while...
    world.t += agent_module.ROOM_RETRY_S
    world.step()
    assert ["suspend", "2"] in world.writes  # ...then helped again


def test_part_time_requests_are_an_admins_and_each_does_exactly_its_own_thing(world: World) -> None:
    world.lap = {"name": "lap", "state": ["IDLE"], "reason": "", "extra": ""}
    world.agent = world.new_agent()
    asked = world.part_time("1", action="close")
    world.step()
    assert world.writes == []  # the writer is not an admin: nothing is closed
    world.admins = {gpu_jobs._owner(asked)}
    world.step()
    assert world.writes == [["update", "NodeName=lap", "State=DRAIN", f"Reason={agent_module.CLOSED_FROM_PAGE}"]]
    assert not asked.exists()
    world.writes.clear()
    # accept resumes only the page's own drain: never the health check's, never an operator's
    world.lap.update(state=["IDLE", "DRAIN"], reason="gpujobs-check: 4 GB free")
    world.part_time("2", action="accept")
    world.step()
    assert world.writes == []
    world.lap["reason"] = agent_module.CLOSED_FROM_PAGE
    world.part_time("3", action="accept")
    world.step()
    assert world.writes == [["update", "NodeName=lap", "State=RESUME"]]
    # give back: drain, then requeue the `resume` jobs there and cancel every other job (a part-time machine runs only those)
    world.writes.clear()
    # a forged name (a newline and a fake row) is just a name in the JSON queue, never a job to requeue
    world.queue = [gpu_jobs.QueuedJob(i, part, "RUNNING", "None", name, node="lap") for i, name, part in (
        ("11", "p:resume:a", "part_time"), ("12", "p:steady:b", "part_time"), ("13", "p:resume:c", "urgent"),
        ("14", "p:steady:x\n99|p:resume:z|part_time", "part_time"))] + [
        gpu_jobs.QueuedJob("15", "cpu", "RUNNING", "None", "p:resume:d", node="n1")]
    world.part_time("4", action="give_back")
    world.step()
    assert world.writes == [
        ["update", "NodeName=lap", "State=DRAIN", f"Reason={agent_module.CLOSED_FROM_PAGE}"], ["requeue", "11"],
        ["scancel", "12"], ["scancel", "13"], ["scancel", "14"]]


def test_part_time_limits_are_set_again_when_slurm_forgets_them_and_a_bad_pair_is_refused(world: World) -> None:
    world.lap = {"name": "lap", "state": ["IDLE"], "reason": "", "extra": ""}
    world.agent = world.new_agent()
    world.admins = {gpu_jobs._owner(world.part_time("1", action="thresholds", close_below_gb=8, push_back_below_gb=3))}
    world.step()
    extra = 'Extra={"close_below_mb":8000,"push_back_below_mb":3000}'
    assert world.writes == [["update", "NodeName=lap", extra]]
    world.writes.clear()
    world.lap["extra"] = json.dumps({"close_below_mb": 8000, "push_back_below_mb": 3000})
    world.step()
    assert world.writes == []  # slurm still has them
    world.lap["extra"] = ""
    world.step()
    assert world.writes == [["update", "NodeName=lap", extra]]
    world.writes.clear()
    world.lap["extra"] = json.dumps({"close_below_mb": 8000, "push_back_below_mb": 3000})
    world.part_time("2", action="thresholds", push_back_below_gb=9)  # above the close limit of 8
    world.step()
    assert world.writes == []
    assert world.agent.state.part_time_extra["lap"]["push_back_below_mb"] == 3000


def test_part_time_resources_rewrite_the_included_file_then_reconfigure(world: World) -> None:
    world.lap = {"name": "lap", "state": ["IDLE"], "reason": "", "extra": ""}
    world.agent = world.new_agent()
    world.admins = {gpu_jobs._owner(world.part_time("1", action="resources", jobs_memory_gb=20, keep_cpus="0-3"))}
    world.step()
    conf = (world.dir / "part_time_nodes.conf").read_text()
    assert "NodeName=lap NodeAddr=10.0.0.2 CPUs=8" in conf and "CpuSpecList=0-3 MemSpecLimit=10927" in conf
    assert world.writes == [["reconfigure"]]
    world.part_time("2", action="resources", jobs_memory_gb=99)  # more than the machine has
    world.step()
    assert world.writes == [["reconfigure"]] and world.agent.state.part_time_resources["lap"]["jobs_memory_gb"] == 20
    for n, bad in enumerate((float("nan"), float("inf"), -float("inf"), 10**400), start=3):  # JSON can carry these; round() and isfinite() cannot take them
        asked = world.part_time(str(n), action="resources", jobs_memory_gb=bad)
        world.step()
        assert not asked.exists()  # done: the agent did not crash, and did not retry it
    assert world.writes == [["reconfigure"]] and world.agent.state.part_time_resources["lap"]["jobs_memory_gb"] == 20


def test_a_part_times_job_state_is_copied_back_each_minute_and_a_failure_is_logged_once_per_outage(
        world: World, capsys: pytest.CaptureFixture[str]) -> None:
    world.lap = {"name": "lap", "state": ["IDLE"], "reason": "", "extra": ""}
    world.agent = world.new_agent()
    beat = world.step()
    ssh = (f"ssh -i {world.dir}/agent/ssh/id_ed25519 -o BatchMode=yes -o ConnectTimeout=10 "
           f"-o UserKnownHostsFile={world.dir}/agent/ssh/known_hosts -o StrictHostKeyChecking=yes")  # the host key the admin saw
    only = ["--no-perms", "--chmod=D755,F644", "--no-links", "--max-size=50M", "--include=/jobs/***", "--include=/events/***",
            "--include=/logs/***", "--include=/footprints/***", "--include=/owners/***", "--exclude=*"]  # plain state files only
    assert world.copies == [["rsync", "-a", "--delete", "--timeout=20", *only, "-e", ssh, "slurm@10.0.0.2:", f"{world.dir}/remote/lap/"]]
    assert beat["copied"] == {"lap": 1000} and agent_module.read_copied(world.dir) == {"lap": 1000}  # the card's "last copied"
    world.t += 59
    world.step()
    assert len(world.copies) == 1  # once a minute, not every loop
    world.copy_answer = (255, "ssh: connect to host 10.0.0.2 port 22: Connection timed out\n")
    for _ in range(3):
        world.t += 60
        world.step()
    err = capsys.readouterr().err
    assert len(world.copies) == 4 and err.count("copying job state from lap failed: ssh: connect") == 1  # never an error loop
    assert world.agent.last_error == "" and agent_module.read_copied(world.dir) == {"lap": 1000}  # the old time stays
    world.copy_answer = (0, "")
    world.t += 60
    world.step()
    assert "copied from lap again" in capsys.readouterr().err and world.agent.copied == {"lap": 1299}
    # a partial copy (23: some files could not be read, 24: some vanished) counts as copied, and is logged once
    for _ in range(2):
        world.copy_answer = (24, "file has vanished: logs/x.log\n")
        world.t += 60
        world.step()
    assert capsys.readouterr().err.count("copied in part (exit 24)") == 1 and world.agent.copied == {"lap": 1419}
    world.shared_state, world.copies = True, []  # a shared state directory has nothing to copy
    world.agent = world.new_agent()
    world.step()
    assert world.copies == []


def test_the_example_mail_adapter_mails_the_jobs_user_and_never_puts_the_submitters_text_in_a_header() -> None:
    import notify_mail  # noqa: PLC0415 - the example adapter, imported only here

    env = {"GPUJOBS_EVENT": "idle", "GPUJOBS_JOB": "611", "GPUJOBS_USER": "b",
           "GPUJOBS_MESSAGE": "p job #611 holds 24.0 GB\nBcc: x@evil"}
    mail = notify_mail.build(env, "example.org", "gpujobs")
    assert mail is not None and (mail["To"], mail["Subject"]) == ("b@example.org", "[gpujobs] idle: job #611")
    assert mail["Bcc"] is None and "Bcc: x@evil" in mail.get_content()  # the message is body text only
    assert notify_mail.build(env | {"GPUJOBS_USER": "a@b, c"}, None, "gpujobs") is None  # not a user name: not mailed


def idle_world(world: World, *, gpus_used: int = 0, mem_used: int = 22888) -> World:
    """The 596/611 case: a whole-box GPU job waits, a 24 GB `restart` CPU job runs, the GPU is unreserved."""
    world.totals = (f"CPUTot=4 CPUAlloc=2 RealMemory=100000 AllocMem={mem_used} State=MIXED Partitions=normal,cpu "
                    f"CfgTRES=cpu=4,gres/gpu=1 AllocTRES=gres/gpu={gpus_used}")
    waiting = gpu_jobs.QueuedJob("596", "normal", "PENDING", "Resources", "wait:resume:big", user="a", gpus=1, cpus=4, mem_mb=0)
    holder = gpu_jobs.QueuedJob("611", "cpu", "RUNNING", "None", "project-b:restart:scan", user="b", cpus=2, mem_mb=22888)
    world.queue = [waiting, holder]
    return world


def test_a_whole_box_job_waiting_beside_a_restart_cpu_job_is_found_noticed_hourly_and_shown(world: World, tmp_path: Path) -> None:
    sink = tmp_path / "notified"
    keys = ("GPUJOBS_EVENT", "GPUJOBS_ROLE", "GPUJOBS_JOB", "GPUJOBS_USER", "GPUJOBS_PROJECT", "GPUJOBS_OTHER_JOB")
    script = "import os,sys; open(sys.argv[1],'a').write(' '.join(os.environ[k] for k in sys.argv[2:])+'\\n')"
    world.notify_command = (sys.executable, "-c", script, str(sink), *keys)
    idle_world(world)
    world.agent = world.new_agent()
    world.agent.notify = agent_module.notify_run
    beat = world.step()
    [finding] = beat["idle"]
    assert finding["rule"] == "memory" and finding["since"] == 1000
    assert finding["text"] == "Waiting: #596 needs all memory; #611 project-b holds 24.0 GB (restart, cannot be moved)"
    assert [(h["job"], h["movable"]) for h in finding["holders"]] == [("611", False)]
    assert agent_module.read_idle(world.dir) == beat["idle"]
    # both sides are told, each about its own job with its real name's project and user, naming the other side
    assert sink.read_text().splitlines() == ["idle waiting 596 a wait 611", "idle holding 611 b project-b 596"]
    # and each side gets one `idle` event for the job page and gpujobs-wait, written once while the pair lasts
    assert [(e.job, e.fields["role"], e.fields["other_job"]) for e in gpu_jobs.events() if e.action == "idle"] == [
        ("596", "waiting", "611"), ("611", "holding", "596")]
    world.step()  # inside the 600 s timer: not looked at again
    world.t += agent_module.IDLE_EVERY_S
    world.step()
    assert len(sink.read_text().splitlines()) == 2  # told once an hour per (waiting job, holder)
    world.t += agent_module.IDLE_NOTICE_EVERY_S
    world.step()
    assert len(sink.read_text().splitlines()) == 4
    assert len([e for e in gpu_jobs.events() if e.action == "idle"]) == 2  # still the same pair: no new events
    assert world.step()["idle"][0]["since"] == 1000  # the same finding keeps its start
    # no finding for a job that waits on a dependency, nor on a machine with nothing idle
    idle_world(world)
    world.queue[0] = dataclasses.replace(world.queue[0], reason="Dependency")
    world.t += agent_module.IDLE_EVERY_S
    assert world.step()["idle"] == []
    idle_world(world, gpus_used=1)
    world.totals = world.totals.replace("CPUAlloc=2", "CPUAlloc=4").replace("AllocMem=22888", "AllocMem=99000")
    world.t += agent_module.IDLE_EVERY_S
    assert world.step()["idle"] == []
    # a card shared out in full is busy, not idle: a shard job waiting for shards is no finding (D40)
    world.totals = ("CPUTot=4 CPUAlloc=2 RealMemory=100000 AllocMem=1000 State=MIXED Partitions=normal,cpu "
                    "CfgTRES=cpu=4,gres/gpu=1,gres/shard=12 AllocTRES=gres/shard=12")
    world.queue = [
        gpu_jobs.QueuedJob("700", "normal", "PENDING", "Resources", "p:resume:wait", user="a", shards=4, cpus=1, mem_mb=1000),
        gpu_jobs.QueuedJob("701", "normal", "RUNNING", "None", "p:resume:hold", user="b", shards=12, cpus=2, mem_mb=1000),
    ]
    world.t += agent_module.IDLE_EVERY_S
    assert world.step()["idle"] == []
    # 2026-11-08: every core of the job's own node taken, memory spare there, a part-time machine's cores idle but not
    # open to the job: packing, not idle; the page showed 25 such lines (D40)
    world.totals = "CPUTot=20 CPUAlloc=20 RealMemory=100000 AllocMem=40000 State=MIXED Partitions=normal,cpu,cpu_fill"
    world.lent = "CPUTot=16 CPUEfctv=8 RealMemory=31494 AllocMem=0 CPUAlloc=0 State=IDLE Partitions=part_time"
    world.queue = [gpu_jobs.QueuedJob("9", "cpu_fill", "PENDING", "Resources", "p:resume:x", user="a", cpus=4, mem_mb=1000),
                   gpu_jobs.QueuedJob("8", "cpu_fill", "RUNNING", "None", "p:resume:y", user="b", cpus=20, mem_mb=40000)]
    world.t += agent_module.IDLE_EVERY_S
    assert world.step()["idle"] == []


def test_idle_findings_count_an_idle_gpu_or_cores_idled_by_the_cap_only() -> None:
    """D40: what counts is hardware a waiting job could use that moving a job would put to work."""
    def total(cpus_used: int, mem_used: int, gpus_used: int = 1, shards_used: int = 0) -> dict[str, int]:
        return {"cpus": 20, "cpus_used": cpus_used, "mem_mb": 100000, "mem_used_mb": mem_used, "gpus": 1,
                "gpus_used": gpus_used, "shards": 12, "shards_used": shards_used}
    cpu_job = gpu_jobs.QueuedJob("9", "cpu", "PENDING", "Resources", "p:restart:x", user="a", cpus=4, mem_mb=1000)
    in_cpu = gpu_jobs.QueuedJob("5", "cpu", "RUNNING", "None", "q:restart:y", user="b", cpus=8, mem_mb=1000)
    # 2026-11-04 (job 1902): cores free beside the cpu partition's full cap is a finding naming the cap's holder
    [cap] = agent_module.idle_findings([cpu_job, in_cpu], total(8, 2000), 8)
    assert (cap.rule, cap.idle, [h.job for h in cap.holders]) == ("cpu_core_cap", "12 cores free", ["5"])
    # spare memory beside full cores is not
    assert agent_module.idle_findings([cpu_job, in_cpu], total(20, 2000), 8) == []
    # a shard job waiting for cores while the card is unreserved is
    shard_job = gpu_jobs.QueuedJob("7", "normal", "PENDING", "Resources", "p:resume:s", user="a", shards=2, cpus=4, mem_mb=1000)
    [gpu] = agent_module.idle_findings([shard_job, in_cpu], total(20, 2000, gpus_used=0), 8)
    assert (gpu.rule, gpu.idle) == ("cores", "the GPU unreserved")
    # the page and status.py show one line per cause, naming the jobs that share it
    twin = dataclasses.replace(shard_job, job_id="6")
    found = [dataclasses.asdict(f) for f in agent_module.idle_findings([shard_job, twin, in_cpu], total(20, 2000, 0), 8)]
    assert agent_module.idle_summary(found) == [
        "2 jobs (#7, #6) wait for cores with the GPU unreserved; held by #5 q holds 8 cores (restart, cannot be moved)"]
    assert agent_module.idle_summary([{"waiting": "1", "rule": "cores", "idle": "x", "holders": []}]) == [
        "Job #1 waits for cores with x; held by nobody"]


# -- the pause rule (D59): a higher level gets room from lower-level CPU jobs ---------------------------------------

NODE8 = site_config.Node("n1", 8, 1000, (), fast_cpus="4-7")  # 8 cores, 4-7 the fast kind (socket 1), 1000 MB
LOW, NORMAL, HIGH = levels.Level.LOW, levels.Level.NORMAL, levels.Level.HIGH


def lq(job_id: str, level: levels.Level, cores: str = "", state: str = "RUNNING", partition: str = "cpu_fill", user: str = "bob",
       cpus: int = 2, mem: int = 100, kind: str = "resume", node: str = "", reason: str = "None") -> gpu_jobs.QueuedJob:
    """A CPU job. `cores` lists core numbers 0-7: 0-3 are slow (socket 0), 4-7 fast (socket 1)."""
    held = frozenset(f"n1:{int(c) // 4}:{c}" for c in cores.split(",") if c)
    return gpu_jobs.QueuedJob(job_id, partition, state, reason, f"p:{kind}:{job_id}", user=user, priority=1, cpus=cpus,
                              level=level, mem_mb=mem, cores=held, node=node)


def room_for(queue: list, suspended: frozenset = frozenset(), floors: dict | None = None, pause: bool = True,
             cap: int | None = None, paused_level: dict | None = None, underway: gpu_jobs.Underway | None = None,
             ) -> gpu_jobs.Room:
    rules = gpu_jobs.RoomRules(NODE8, pause_lower=pause, cpu_cap=cap, floors=floors or {})
    return gpu_jobs.plan_room(queue, set(suspended), rules, paused_level=paused_level, underway=underway)


def test_the_planner_waits_for_work_underway_skips_held_and_stopping_jobs_and_keeps_the_cap() -> None:
    full = [lq("1", LOW, "0,1,2,3", cpus=4), lq("2", LOW, "4,5,6,7", cpus=4)]
    wait = lq("9", NORMAL, state="PENDING", reason="Resources")
    paused = [lq("1", LOW, "0,1,2,3", "SUSPENDED", cpus=4), lq("2", LOW, "4,5,6,7", cpus=4)]  # job 1's cores are free
    helped = gpu_jobs.Underway(helping=frozenset({"9"}))
    assert room_for([*paused, wait], frozenset({"1"}), underway=helped) == gpu_jobs.Room()  # it still waits: nothing resumes
    saving = lq("3", LOW, "0", "COMPLETING", cpus=1)  # a requeued job still saving holds its cores and memory
    assert room_for([*full, saving, wait]) == gpu_jobs.Room()  # nothing more is requeued or paused for the same need
    assert room_for([*full, wait], underway=gpu_jobs.Underway(held_below=levels.rank(HIGH))).helping is None  # held instead
    assert room_for([*full, wait], underway=gpu_jobs.Underway(held_below=levels.rank(NORMAL))).helping == "9"
    assert room_for([*full, wait], underway=gpu_jobs.Underway(stopping=frozenset({"2"}))).suspend == ("1",)  # being stopped
    capped = [lq("1", LOW, "0,1", "SUSPENDED", partition="cpu", cpus=2), lq("5", NORMAL, "2,3,4,5", partition="cpu", cpus=4)]
    assert room_for(capped, frozenset({"1"}), cap=4).resume == ()  # its cores are free, but the `cpu` cap is not
    assert room_for(capped, frozenset({"1"}), cap=6).resume == ("1",)


def test_a_higher_level_pauses_the_fewest_lower_jobs_fast_cores_first_and_never_an_equal_one() -> None:
    wait = lq("9", NORMAL, state="PENDING", reason="Resources")
    full = [lq("1", LOW, "0,1"), lq("2", LOW, "4,5"), lq("3", LOW, "2,3"), lq("4", LOW, "6,7")]
    room = room_for([*full, wait])
    assert (room.suspend, room.helping, room.level, room.requeue) == (("4",), "9", NORMAL, ())  # fast, then the newest
    assert room_for([*full[:3], dataclasses.replace(full[3], outside="c"), wait]).suspend == ("2",)  # drives a machine elsewhere
    assert room_for([*full, dataclasses.replace(wait, outside="c")]) == gpu_jobs.Room()  # such a job only looks on: no work makes way for it
    assert room_for([*full, dataclasses.replace(wait, nowhere=True)]) == gpu_jobs.Room()  # and this one would only hold itself
    plain = dataclasses.replace(NODE8, fast_cpus=None)  # alike cores: socket 1 is not "fast", nothing to prefer
    assert [gpu_jobs.fast_cores_held(j, plain) for j in full] == [0, 0, 0, 0] and gpu_jobs.fast_cores_held(full[1], NODE8) == 2
    wide = lq("9", NORMAL, state="PENDING", cpus=4, reason="Resources")
    assert room_for([*full[:3], lq("4", LOW, "6,7", node="lap"), wide]).suspend == ("2",)  # a job on another node holds none here
    assert room_for([*full, wait], pause=False).suspend == ()  # the switch is off
    assert room_for([*full, lq("9", LOW, state="PENDING", reason="Resources")]).helping is None  # nothing is below low
    equal = [lq(j.job_id, NORMAL, ",".join(sorted(c.split(":")[2] for c in j.cores))) for j in full]
    assert room_for([*equal, wait]).unhelped == (("9", "no lower-level CPU job runs"),)  # an equal level is never paused
    # fewest jobs first: one 4-core job beats two fast 2-core ones; most fast cores, up to what the job can use
    big = [lq("1", LOW, "0,1,2,3", cpus=4), lq("2", LOW, "4,5"), lq("3", LOW, "6,7")]
    assert room_for([*big, lq("9", NORMAL, state="PENDING", cpus=4, reason="Resources")]).suspend == ("1",)
    # smallest enough among the fast: a 1-core job wants 1 fast core, so the 1-core fast job, not the 3-core one
    tight = [lq("1", LOW, "0,1,2,3", cpus=4), lq("3", LOW, "4,5,6", cpus=3), lq("2", LOW, "7", cpus=1)]  # not the newest
    assert room_for([*tight, lq("9", NORMAL, state="PENDING", cpus=1, reason="Resources")]).suspend == ("2",)
    # the `cpu` partition's cap counts only `cpu` jobs: a cpu_fill job paused would not make room under it
    capped = [lq("1", LOW, "0,1,2,3", partition="cpu", cpus=4), lq("2", LOW, "4,5", partition="cpu_fill")]
    assert room_for([*capped, lq("9", NORMAL, state="PENDING", partition="cpu", reason="Resources")], cap=4).suspend == ("1",)


def test_one_running_job_pauses_for_the_jobs_that_only_begin_work_elsewhere_and_never_for_a_look(
    pause_world: World, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """26 December 2026: 20 of 20 cores taken here, the other DGX idle, and no job could get the one core it takes to send its work there."""
    world = pause_world
    monkeypatch.setattr(gpu_jobs, "SLURM_USER", gpu_jobs.current_user())  # the agent writes the events here
    world.t = time.time()  # what a job's history is dated by
    world.agent.site = dataclasses.replace(world.agent.site, remotes={"far": site_config.Remote("box", "sync")})
    acts = lambda: [w for w in world.writes if w[0] in {"hold", "suspend", "requeue", "requeuehold", "resume", "release"}]  # noqa: E731
    full = [lq("1", LOW, "0,1", cpus=2), lq("2", LOW, "2,3,4,5", cpus=4), lq("3", NORMAL, "6,7", cpus=2)]
    drivers = [dataclasses.replace(lq(n, LOW, state="PENDING", partition="cpu", cpus=1, reason=why), outside="far") for n, why in (("7", "Resources"), ("8", "Priority"), ("9", "Priority"))]
    rules = gpu_jobs.RoomRules(NODE8, pause_lower=True, briefly=frozenset({"far"}))
    plan_for = lambda queue, suspended=(), **more: gpu_jobs.plan_room(queue, set(suspended), rules, underway=gpu_jobs.Underway(**more))  # noqa: E731
    assert plan_for([*full, *drivers]).suspend == ("2",) and plan_for([*full, drivers[0]]).suspend == ("1",)  # cores for all; the least that will do
    assert plan_for([full[2], drivers[0], lq("4", HIGH, "0,1,2,3,4,5", cpus=6)]) == gpu_jobs.Room()  # nobody above it makes way
    assert plan_for([*full, *drivers], looking=frozenset({"7", "8", "9"})) == gpu_jobs.Room()
    away = dataclasses.replace(full[1], state="SUSPENDED")
    on_them = [dataclasses.replace(d, state="RUNNING", cores=frozenset({f"n1:0:{at}"})) for at, d in enumerate(drivers, 2)]
    more = [dataclasses.replace(drivers[0], job_id=str(n), cpus=1) for n in (10, 11)]
    assert plan_for([full[0], away, full[2], *on_them, dataclasses.replace(on_them[0], job_id="12"), *more], {"2"}) == gpu_jobs.Room()  # one at a time
    other = lq("6", NORMAL, state="PENDING", reason="Priority")
    world.queue = [*full, *drivers, other]
    world.step()
    assert acts() == [["hold", "6"], ["suspend", "2"]]  # nobody else takes its cores, and the others that need one keep their place
    world.writes.clear()
    held = dataclasses.replace(other, reason="JobHeldAdmin")
    world.queue = [full[0], away, full[2], *on_them, held]
    world.step()
    assert acts() == []
    late = dataclasses.replace(drivers[0], job_id="13")
    world.queue = [full[0], away, full[2], *on_them, held, late]
    world.step()
    assert acts() == []  # it takes a core that is free there
    world.t += world.agent.site.tuning.brief_pause_s + 1
    world.step()
    assert acts() == [["hold", "13"]]  # else one after another could keep job 2 paused all night
    world.writes.clear()
    world.queue = [full[0], away, full[2], held, dataclasses.replace(late, reason="JobHeldAdmin")]
    world.step()
    assert acts()[0] == ["resume", "2"] and ["release", "13"] in acts() and ["release", "6"] in acts()
    world.writes.clear()
    world.queue = [full[1], full[2], dataclasses.replace(full[1], job_id="5", cores=frozenset({"n1:0:0", "n1:0:1"}), cpus=2, level=HIGH), late]
    world.step()
    assert acts() == []  # job 2 has only just gone on
    world.t += world.agent.site.tuning.brief_pause_s
    world.step()
    assert ["suspend", "2"] in acts()


def test_priority_users_lifts_a_low_job_to_a_beneficiary_and_out_of_the_way() -> None:
    full = [lq("1", LOW, "0,1,2,3", user="alice", cpus=4), lq("2", LOW, "4,5,6,7", cpus=4)]
    wait = lq("9", LOW, state="PENDING", user="alice", reason="Resources")
    assert room_for([*full, wait]).helping is None  # absent: nothing changes
    lifted = room_for([*full, wait], floors={"alice": NORMAL})
    assert (lifted.helping, lifted.suspend, lifted.level) == ("9", ("2",), NORMAL)  # bob's job, never her own
    normal = lq("8", NORMAL, state="PENDING", user="bob", reason="Resources")
    assert room_for([*full, normal], floors={"alice": NORMAL}).suspend == ("2",)  # not a victim of an equal level


def test_memory_short_requeues_a_resume_class_cpu_fill_job_and_never_a_restart_one(monkeypatch: pytest.MonkeyPatch) -> None:
    wait = lq("9", NORMAL, "", "PENDING", cpus=1, mem=500, reason="Resources")
    jobs = [lq("1", LOW, "0,1", mem=450), lq("2", LOW, "2,3", mem=450)]  # 100 MB free, 4 cores free
    room = room_for([*jobs, wait])
    assert (room.requeue, room.suspend, room.memory_short) == (("2",), (), 400)
    # a bounded search tries the biggest jobs first, so even one set tried still finds the fewest that cover
    monkeypatch.setattr(gpu_jobs, "ROOM_SEARCH_SETS", 1)
    odd = [lq(str(n), LOW, str(n), cpus=1, mem=100 + n) for n in range(8)]  # every job a shape of its own
    assert set(room_for([*odd, lq("9", NORMAL, "", "PENDING", cpus=1, mem=330, reason="Resources")]).requeue) == {"6", "7"}
    restart = [lq("1", LOW, "0,1", mem=450, partition="cpu", kind="restart"), lq("2", LOW, "2,3", mem=450, partition="cpu", kind="restart")]
    assert room_for([*restart, wait]).unhelped == (("9", "no resume-class lower-level job frees 400 MB"),)
    assert room_for([*restart, wait]).requeue == ()
    for part, kind in (("cpu_fill", "restart"), ("cpu", "resume")):  # a restart-class job, or a job in `cpu`: never requeued
        odd = [lq("1", LOW, "0,1", mem=450, partition=part, kind=kind), lq("2", LOW, "2,3", mem=450, partition=part, kind=kind)]
        assert room_for([*odd, wait]).requeue == ()
    hog = [lq("1", NORMAL, "0,1", mem=800), lq("2", LOW, "2,3", mem=100)]  # the memory is held at the same level
    assert room_for([*hog, wait]).unhelped == (("9", "no resume-class lower-level job frees 400 MB"),)
    # the cores still short after a requeue are paused for
    both = [lq("1", LOW, "0,1,2,3", cpus=4, mem=450), lq("2", NORMAL, "4,5,6,7", cpus=4, mem=450)]
    asked = room_for([*both, lq("9", HIGH, "", "PENDING", cpus=3, mem=500, reason="Resources")])
    assert (asked.requeue, asked.suspend) == (("2",), ())  # the normal job covers memory (450 >= 400) and frees 4 cores


def test_suspended_jobs_resume_highest_level_first_and_only_on_free_cores() -> None:
    low, high = lq("1", LOW, "0,1", "SUSPENDED"), lq("2", HIGH, "2,3", "SUSPENDED")
    assert room_for([low, high], frozenset({"1", "2"})).resume == ("2", "1")
    busy = lq("5", NORMAL, "1,6")
    assert room_for([low, high, busy], frozenset({"1", "2"})).resume == ("2",)  # job 1's core 1 is held by job 5
    fits = lq("9", NORMAL, "", "PENDING", cpus=1, reason="Resources")
    assert room_for([low, high, fits], frozenset({"1", "2"})).fits == "9"  # waits for slurm: nothing is resumed
    assert room_for([low, high, fits], frozenset({"1", "2"})).resume == ()


@pytest.fixture
def pause_world(world: World) -> World:
    """The world with the 8-core node, the pause rule on and no GPU job."""
    world.agent.site = dataclasses.replace(world.agent.site, nodes=(NODE8,), pause_lower_levels=True)
    return world


def test_the_agent_holds_below_the_helped_level_then_pauses_and_gives_back_in_order(
    pause_world: World, capsys: pytest.CaptureFixture[str],
) -> None:
    world = pause_world
    acts = lambda: [w for w in world.writes if w[0] in {"hold", "suspend", "requeue", "resume", "release"}]
    full = [lq("1", LOW, "0,1,2,3", cpus=4), lq("2", LOW, "4,5,6,7", cpus=4)]
    waiting = [lq("7", LOW, state="PENDING", reason="Resources"), lq("9", NORMAL, state="PENDING", reason="Resources"),
               lq("10", NORMAL, state="PENDING", reason="Resources")]
    world.queue = [*full, *waiting]
    world.agent.site = dataclasses.replace(world.agent.site, pause_lower_levels=False)
    world.step()
    assert acts() == []  # the switch is off
    world.agent.site = dataclasses.replace(world.agent.site, pause_lower_levels=True)
    world.step()
    assert acts() == [["hold", "7"], ["suspend", "2"]]  # the low job is held first; the normal job 10 is not below 9
    saved = json.loads((world.dir / "agent" / "state.json").read_text())
    assert saved["paused_for"] == {"2": {"job": "9", "level": "normal"}} and saved["helping"].keys() == {"9"}
    out = capsys.readouterr().out
    assert "[agent] job 7 held for job 9 (level low < normal)" in out
    assert "[agent] job 2 paused for job 9 (level normal > low, 4 cores, 4 of them fast)" in out
    assert "job 10 (level normal) waits for room" not in out  # not a failure: it is next in line
    world.writes.clear()
    held = lq("7", LOW, state="PENDING", reason="JobHeldAdmin")
    world.queue = [full[0], lq("2", LOW, "4,5,6,7", "SUSPENDED", cpus=4), lq("9", NORMAL, "4,5,6,7"), held]
    world.step()
    assert acts() == [["release", "7"]]  # job 9 runs: nothing is below the paused low job, so no core stays idle for it
    world.queue = [full[0], lq("2", LOW, "4,5,6,7", "SUSPENDED", cpus=4)]  # job 9 has ended; job 7 runs elsewhere
    world.step()
    assert acts() == [["release", "7"], ["resume", "2"]]
    assert json.loads((world.dir / "agent" / "state.json").read_text())["paused_for"] == {}
    out = capsys.readouterr().out
    assert "job 2 resumed: its cores are free" in out and "job 7 released: nothing waits above it" in out
    moves = [(e.job, e.fields["how"], e.fields["for_job"]) for e in gpu_jobs.events() if e.action == gpu_jobs.EventAction.GAVE_WAY]
    assert moves == [("7", "held", "9"), ("2", "paused", "9"), ("2", "resumed", "9")]  # the hold too, for the page
    shown = next(e for e in gpu_jobs.events("2") if e.fields.get("how") == "paused").fields["message"]
    assert shown == "job 2 paused for job 9, which ranks above it (4 cores, 4 of them fast)"  # every user sees it: no floor shows
    # a paused normal job (for a high one) still keeps lower jobs off its cores once the high job runs; equal ones run
    world.writes.clear()
    world.agent.state.suspended = ["2"]
    world.agent.state.paused_for = {"2": agent_module.HoldBar("9", HIGH)}
    world.queue = [lq("2", NORMAL, "4,5,6,7", "SUSPENDED", cpus=4), lq("9", HIGH, "4,5,6,7", cpus=4),  # on its cores
                   lq("7", LOW, state="PENDING", reason="Resources"), lq("8", NORMAL, state="PENDING", reason="Priority")]
    world.step()
    assert acts() == [["hold", "7"]]  # below the paused job: held; job 8 (its level) is not


def test_the_agent_records_before_it_acts_and_takes_back_a_paused_job_slurm_requeued(pause_world: World) -> None:
    world, s = pause_world, pause_world.agent.state
    full = [lq("1", LOW, "0,1,2,3", cpus=4), lq("2", LOW, "4,5,6,7", cpus=4)]
    held, wait = lq("7", LOW, state="PENDING", reason="Resources"), lq("9", NORMAL, state="PENDING", reason="Resources")
    world.queue, world.fail = [*full, held, wait], {"hold"}
    world.step()
    assert "7" in s.held and not s.suspended  # a timed-out hold may have worked: recorded first, kept; nothing paused
    world.fail = {"suspend"}
    world.step()
    assert s.suspended == ["2"] and s.paused_for["2"].by == "9"  # a timed-out suspend may have worked: kept, not dropped
    world.fail = set()
    world.step()  # job 2 still runs: the suspend did not work after all
    assert s.suspended == []
    # slurm's own pre-emption requeued a paused job: slurm keeps its priority 0, so the agent's holds take it back
    s.helping, s.held, s.suspended, s.paused_for = {}, {}, ["2"], {"2": agent_module.HoldBar("9", NORMAL)}
    world.queue, world.writes = [full[0], lq("2", LOW, state="PENDING", reason="JobHeldAdmin")], []
    world.step()
    assert ["release", "2"] in world.writes and "2" not in s.held


def test_a_failed_requeue_pauses_nothing_and_a_completing_job_stops_the_clock(pause_world: World) -> None:
    world, s = pause_world, pause_world.agent.state
    jobs = [lq("1", LOW, "0,1", mem=450), lq("2", LOW, "2,3", mem=450)]
    wait = lq("9", NORMAL, state="PENDING", cpus=3, mem=500, reason="Resources")  # 400 MB and some cores short
    world.queue, world.fail = [*jobs, lq("3", LOW, "4,5,6,7", cpus=4, mem=10), wait], {"requeuehold"}
    world.step()
    assert [w[0] for w in world.writes if w[0] in {"requeuehold", "suspend"}] == ["requeuehold"] and "9" not in s.helping
    s.helping, world.fail = {"9": world.t}, set()
    world.queue = [jobs[0], lq("2", LOW, "2,3", "COMPLETING", mem=450), lq("3", LOW, "4,5,6,7", cpus=4, mem=10), wait]
    world.t += 10 * agent_module.ROOM_WAIT_S
    world.step()
    assert s.helping == {"9": world.t} and "9" not in s.given_up  # its room is still being freed: not given up
    assert json.loads((world.dir / "agent" / "state.json").read_text())["helping"] == {"9": world.t}  # kept on disk too


@pytest.mark.parametrize("look", ["COMPLETING", "PENDING"])  # stopping; then back at priority 0 before slurm names the hold
@pytest.mark.parametrize("moved", ["requeued by the agent", "suspended, then requeued by slurm"])
def test_a_job_seen_stopping_before_its_hold_shows_is_still_released_later(pause_world: World, moved: str, look: str) -> None:
    """Job 4465, 2026-12-20: a requeued job takes seconds to stop, and the step that saw it COMPLETING dropped the
    record of its hold, so it stayed held for 47 minutes, until a person released it."""
    world, s = pause_world, pause_world.agent.state
    wait = lq("9", NORMAL, state="PENDING", cpus=1, mem=500, reason="Resources")
    if moved == "requeued by the agent":
        world.queue = [lq("1", LOW, "0,1", mem=450), lq("2", LOW, "2,3", mem=450), wait]
        world.step()
        assert ["requeuehold", "2"] in world.writes
    else:
        s.suspended, s.paused_for = ["2"], {"2": agent_module.HoldBar("9", NORMAL)}
    world.queue = [dataclasses.replace(lq("2", LOW, "", look, mem=450), priority=0), wait]
    world.step()
    held = lq("2", LOW, state="PENDING", reason=gpu_jobs.Reason.HELD_REQUEUE)
    world.queue = [held, lq("9", NORMAL, "2", cpus=1, mem=500)]
    world.step()
    world.queue = [held]
    world.step()
    assert ["release", "2"] in world.writes
    world.queue, world.writes = [lq("2", LOW, "2,3", mem=450)], []
    world.step()
    assert "2" not in s.held  # it runs: nothing is left to release


def test_the_agent_requeues_for_memory_and_a_suspended_job_with_no_record_holds_every_level(pause_world: World) -> None:
    world = pause_world
    jobs = [lq("1", LOW, "0,1", mem=450), lq("2", LOW, "2,3", mem=450)]
    world.queue = [*jobs, lq("9", NORMAL, state="PENDING", cpus=1, mem=500, reason="Resources")]
    world.step()
    assert [w for w in world.writes if w[0] in {"hold", "requeuehold", "suspend"}] == [["requeuehold", "2"]]  # held as it goes
    event = next(e for e in gpu_jobs.events("2") if e.action == gpu_jobs.EventAction.GAVE_WAY)
    assert event.fields["how"] == "requeued" and "400 MB memory short" in str(event.fields["message"])
    # a state from before the pause rule: a suspended job without a paused_for entry is a service job's, so every level waits
    world.writes.clear()
    world.agent.state.suspended, world.agent.state.paused_for = ["1"], {}
    # a state file's entries are kept only when well formed; a level that is not one holds every level
    assert agent_module._paused_for({"1": {"job": "2", "level": []}, "3": {"level": "low"}, "4": {"job": "5", "level": "x"},
                                     "6": {"job": "7", "level": "low"}}) == {
        "1": agent_module.HoldBar("2", None), "4": agent_module.HoldBar("5", None), "6": agent_module.HoldBar("7", LOW)}
    world.queue = [lq("1", LOW, "0,1", "SUSPENDED"), lq("3", HIGH, "1,2,3,4,5,6", cpus=6),  # on a core the suspended job needs
                   lq("5", HIGH, state="PENDING", cpus=4, reason="Resources")]  # nothing below it to pause
    world.step()
    assert ["hold", "5"] in world.writes


# -- room on the GPU (D103): a low job that goes on from its checkpoint makes way for a higher one ------------------------

SHARED = site_config.Gpu(index=0, uuid="GPU-x", device="/dev/nvidia0", type="t", shards=12)
CARD_NODE = dataclasses.replace(NODE8, gpus=(SHARED,))


def gq(job_id: str, level: levels.Level, shards: int, state: str = "RUNNING", **more: object) -> gpu_jobs.QueuedJob:
    """A job on the shared GPU, 1 core and 100 MB of the node's 1000."""
    reason = "Resources" if state == "PENDING" else "None"
    fields = {"partition": "normal", "kind": "resume", "cpus": 1, "mem": 100, "reason": reason, **more}
    extra = {key: fields.pop(key) for key in ("start", "gpus", "gpu_indices", "bound", "outside") if key in fields}
    return dataclasses.replace(lq(job_id, level, state=state, **fields), shards=shards, **extra)


def card_plan(*queue: gpu_jobs.QueuedJob, node: site_config.Node = CARD_NODE, rests: tuple[str, ...] = (), pause: bool = True,
              given_up: tuple[str, ...] = (), underway: gpu_jobs.Underway | None = None) -> gpu_jobs.Room:
    return card_room.plan(queue, gpu_jobs.RoomRules(node, pause_lower=pause), lambda job: (-levels.rank(job.level), int(job.job_id)), {},
                          underway or gpu_jobs.Underway(), frozenset(given_up), lambda job: job.job_id in rests)


def test_only_low_jobs_that_go_on_make_way_on_the_gpu_and_only_when_that_lets_the_first_in_line_start() -> None:
    wait = gq("9", NORMAL, 11, "PENDING")
    low = gq("1", LOW, 2)
    room = card_plan(low, wait)
    assert (room.requeue, room.helping, room.level) == (("1",), "9", NORMAL)  # jobs 5297 and 5452 of 26 December 2026
    assert card_plan(low, gq("9", NORMAL, 10, "PENDING")) == gpu_jobs.Room()  # it fits beside it
    for stays in (gq("1", NORMAL, 2), gq("1", HIGH, 2), gq("1", LOW, 2, partition="steady"), gq("1", LOW, 2, kind="restart"),
                  gq("1", LOW, 2, partition="urgent"), gq("1", LOW, 2, outside="c")):
        assert card_plan(stays, wait).requeue == (), stays  # an equal or higher level, or a run that would be lost
    assert card_plan(low, gq("9", LOW, 11, "PENDING")) == gpu_jobs.Room()
    assert card_plan(low, wait, pause=False) == gpu_jobs.Room()
    assert card_plan(low, gq("2", NORMAL, 2), wait).unhelped  # moving it would not let job 9 start: it goes on
    assert card_plan(low, gq("2", NORMAL, 2), wait).requeue == ()
    # the first in line decides, not a later one that a move would help
    assert card_plan(low, gq("2", NORMAL, 4), gq("8", NORMAL, 9, "PENDING"), gq("9", NORMAL, 7, "PENDING")).requeue == ()
    assert card_plan(low, wait, gq("8", NORMAL, 12, "PENDING", partition="urgent")) == gpu_jobs.Room()  # slurm makes room for that
    assert card_plan(low, wait, underway=gpu_jobs.Underway(helping=frozenset({"9"}))) == gpu_jobs.Room()
    assert card_plan(low, gq("2", LOW, 1, "COMPLETING"), wait) == gpu_jobs.Room()
    assert card_plan(low, wait, given_up=("9",)) == gpu_jobs.Room()
    assert card_plan(low, wait, underway=gpu_jobs.Underway(stopping=frozenset({"1"}))).requeue == ()
    assert card_plan(low, gq("9", NORMAL, 11, "PENDING", partition="cpu_fill")) == gpu_jobs.Room()  # not a line for the GPU
    assert "left alone" in card_plan(low, wait, rests=("1",)).unhelped[0][1]


def test_the_fewest_jobs_make_way_then_the_shortest_run_and_cores_and_memory_count_too() -> None:
    many = [gq("1", LOW, 4, start=100), gq("2", LOW, 4, start=300), gq("3", LOW, 4, start=200)]
    assert card_plan(*many, gq("9", HIGH, 4, "PENDING")).requeue == ("2",)
    assert set(card_plan(*many, gq("9", HIGH, 8, "PENDING")).requeue) == {"2", "3"}
    assert card_plan(gq("1", LOW, 2), gq("2", LOW, 6), gq("3", LOW, 4), gq("9", HIGH, 6, "PENDING")).requeue == ("2",)
    big = gq("9", NORMAL, 2, "PENDING", mem=800)
    assert card_plan(gq("1", LOW, 2), gq("2", LOW, 2, mem=300), big).requeue == ("2",)  # memory is what is short
    hog = lq("5", NORMAL, "0,1", mem=300)
    assert card_plan(gq("1", LOW, 2), gq("2", LOW, 2), hog, big).requeue == ()  # slurm puts the fill job back by itself
    both = gq("9", NORMAL, 11, "PENDING", mem=800)  # short of the GPU too: the low job goes, slurm sees to the fill job
    assert card_plan(gq("1", LOW, 2), hog, both).requeue == ("1",)
    assert card_plan(gq("1", LOW, 2), dataclasses.replace(hog, partition="cpu"), big).requeue == ()  # nobody moves that one
    unknown = dataclasses.replace(gq("2", NORMAL, 1), mem_mb=None)
    assert card_plan(gq("1", LOW, 2), unknown, gq("9", NORMAL, 11, "PENDING")).requeue == ()  # nobody can say whether it would fit
    full = lq("5", NORMAL, "0,1", partition="cpu", cpus=5)
    assert card_plan(gq("1", LOW, 2), full, gq("9", NORMAL, 11, "PENDING", cpus=4)).requeue == ()  # 8 cores: they would not fit
    assert card_plan(gq("1", LOW, 2), full, gq("9", NORMAL, 10, "PENDING", cpus=3)).requeue == ("1",)
    fast = gq("9", NORMAL, 2, "PENDING", cpus=4, bound=True)
    assert card_plan(gq("1", LOW, 2, cores="4"), fast).requeue == ("1",)
    assert card_plan(gq("1", LOW, 2, cores="4"), lq("5", NORMAL, "5", partition="cpu", cpus=1), fast).requeue == ()
    two = dataclasses.replace(CARD_NODE, gpus=(SHARED, dataclasses.replace(SHARED, index=1, uuid="GPU-y")))
    here, there = gq("1", LOW, 4, gpu_indices=frozenset({0})), gq("2", LOW, 4, gpu_indices=frozenset({1}), start=9)
    held = gq("3", NORMAL, 4, gpu_indices=frozenset({1}))
    assert card_plan(here, there, held, gq("9", NORMAL, 0, "PENDING", gpus=1), node=two).requeue == ("1",)  # 16 parts free, no whole GPU
    unlisted = dataclasses.replace(held, gpu_indices=frozenset())  # slurm does not say which GPU it is on
    assert card_plan(here, there, unlisted, gq("9", NORMAL, 0, "PENDING", gpus=1), node=two).requeue == ()
    uncut = dataclasses.replace(two, gpus=(dataclasses.replace(SHARED, shards=0), two.gpus[1]))
    assert card_plan(there, held, gq("9", NORMAL, 6, "PENDING"), node=uncut).requeue == ("2",)  # only a card that is cut has shards


def test_the_agent_puts_a_low_gpu_job_back_holds_it_until_the_other_runs_and_then_leaves_it_alone(
    pause_world: World, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(gpu_jobs, "SLURM_USER", gpu_jobs.current_user())  # the agent writes the events here
    world, s = pause_world, pause_world.agent.state
    world.agent.site = dataclasses.replace(world.agent.site, nodes=(CARD_NODE,))
    acts = lambda: [w for w in world.writes if w[0] in {"hold", "requeuehold", "suspend", "release"}]
    cpu = lq("7", LOW, state="PENDING", reason="Priority")
    wait = gq("9", NORMAL, 11, "PENDING")
    world.queue = [gq("1", LOW, 2, start=int(world.t) - 60), cpu, wait]
    world.step()
    assert acts() == [["requeuehold", "1"]] and "1" in s.held and s.helping.keys() == {"9"}  # no CPU job is held for it
    [event] = [e for e in gpu_jobs.events("1") if e.action == gpu_jobs.EventAction.GAVE_WAY]
    assert event.fields["message"] == ("job 1 requeued for job 9, which ranks above it (the GPU had too little room; "
                                       "it resumes from its checkpoint)")
    back = gq("1", LOW, 2, "PENDING", reason=gpu_jobs.Reason.HELD_REQUEUE)
    world.writes, world.queue = [], [back, cpu, wait]
    world.step()
    assert acts() == []  # job 9 has not started: job 1 could take its room
    world.queue = [back, cpu, gq("9", NORMAL, 11)]
    world.step()
    assert acts() == [["release", "1"]]
    world.writes, again = [], gq("10", NORMAL, 11, "PENDING")
    world.queue = [gq("1", LOW, 2, start=int(world.t) - 60), again]
    world.step()
    assert acts() == [] and "job 10 (level normal) waits for room; not helped: a low job in its way was moved before" in capsys.readouterr().out
    s.helping = {"10": world.t}  # room was made for it, and the placer has sent it to another machine since
    world.queue = [world.queue[0], dataclasses.replace(again, partition="cpu", shards=0, outside="c")]
    world.step()
    assert s.helping == {}
    world.queue = [gq("1", LOW, 2, start=int(world.t) - int(world.agent.site.tuning.moved_again_after_s) - 1), again]
    world.step()
    assert acts() == [["requeuehold", "1"]]


# -- the end of a pause made by hand (D62) ---------------------------------------------------------------------------

ME = gpu_jobs.current_user()
CARD = ("p:rehearsal-card",)


def paused(reason: str = gpu_jobs.Reason.HELD_REQUEUE, user: str = ME) -> gpu_jobs.QueuedJob:
    return dataclasses.replace(job("1", "PENDING", reason, priority=0), user=user)


def run_of(job_id: str, name: str = "rehearsal-card", state: str = "RUNNING", reason: str = "None") -> gpu_jobs.QueuedJob:
    return dataclasses.replace(job(job_id, state, reason), name=f"p:restart:{name}")


def releases(world: World) -> list[list[str]]:
    return [w for w in world.writes if w[0] == "release"]


def test_a_pause_ends_once_its_work_is_done_and_outlives_resubmissions_and_an_agent_restart(
    world: World, capsys: pytest.CaptureFixture[str],
) -> None:
    """The real gaps of 2026-12-20 between one failed run and the next under a new number: 37, 31, 33 and 62 s."""
    record = pauses.arm("1", pauses.PauseEnd(CARD, settle_s=120))
    for number, gap in enumerate((37, 31, 33, 62)):
        world.queue = [paused(), run_of(str(10 + number)), run_of("40", "other")]
        world.step()
        world.queue = [paused(), run_of("40", "other")]
        world.step()
        world.t += gap
        world.step()
        assert releases(world) == [], gap
    world.queue = [paused(), run_of("40", "other")]
    world.agent = world.new_agent()  # the wait so far is kept in its state file
    world.t += 120 - 62 - 1
    world.step()
    assert releases(world) == [] and record.exists()
    world.t += 1
    world.step()
    assert releases(world) == [["release", "1"]] and not record.exists()
    assert "[agent] job 1 released: p:rehearsal-card, which it was paused for, is done" in capsys.readouterr().out
    assert [e.fields for e in gpu_jobs.events("1")] == [{"message": "p:rehearsal-card, which it was paused for, is done"}]


def test_work_that_holds_itself_for_a_while_is_not_done(world: World) -> None:
    pauses.arm("1", pauses.PauseEnd(CARD, settle_s=10))
    pauses.arm("8", pauses.PauseEnd(at=10**10, own=True, look=True))  # its run works on another machine
    work = dataclasses.replace(run_of("8", state="PENDING", reason=gpu_jobs.Reason.HELD_REQUEUE), priority=0, user=ME)
    for _ in range(3):
        world.queue = [paused(), work]
        world.step()
        world.t += 60
    assert releases(world) == []


def test_the_end_of_a_look_at_a_run_elsewhere_leaves_no_event(world: World) -> None:
    pauses.arm("1", pauses.PauseEnd(at=int(world.t) - 1, look=True))  # hundreds of them for a long run, and every page reads every event
    world.queue = [paused()]
    world.step()
    world.step()
    assert releases(world) == [["release", "1"]] and gpu_jobs.events("1") == []


def test_a_pause_ends_at_its_time_and_never_waits_for_work_that_is_itself_held(world: World) -> None:
    pauses.arm("1", pauses.PauseEnd(CARD, at=int(world.t) + 50, settle_s=10))
    world.queue = [paused(), run_of("8")]
    world.t += 49
    world.step()
    assert releases(world) == []
    world.t += 1
    world.step()  # its work still runs: the time came first
    assert releases(world) == [["release", "1"]]
    pauses.arm("1", pauses.PauseEnd(CARD, settle_s=10))  # the work is paused for job 1 in turn, and a job waits on that
    stuck = [run_of("8", state="PENDING", reason="JobHeldUser"),
             dataclasses.replace(run_of("9", state="PENDING", reason="Dependency"), dependency="afterok:8(unfulfilled)")]
    world.queue, world.writes = [paused(), *stuck], []
    limit = dataclasses.replace(run_of("8", state="PENDING", reason="JobHoldMaxRequeue"), priority=0)
    assert pauses.PauseEnd(CARD).unfinished("1", [paused(), limit]) == []  # slurm's own hold, whatever it calls it
    world.agent.state.held = {"8": 1}  # held by the agent itself, which will release it: that work is still to come
    end = pauses.PauseEnd(CARD, settle_s=10)
    assert [j.job_id for j in end.unfinished("1", world.queue, {"8"})] == ["8"]
    world.agent.state.held = {}
    world.step()
    world.t += 10
    world.step()
    assert releases(world) == [["release", "1"]]
    pauses.arm("1", pauses.PauseEnd())  # open-ended: only a person ends it
    world.queue, world.writes = [paused()], []
    world.step()
    world.t += 10**7
    world.step()
    assert releases(world) == []


def test_a_request_written_after_the_queue_was_read_is_never_dated_before_it(world: World) -> None:
    """One dated a tick too early was judged by a queue that could not have its job yet."""
    path = world.dir / "requests" / "restore_order-9.json"
    path.parent.mkdir(exist_ok=True)
    seen: list[tuple[int, int]] = []
    judged = world.agent._restore_order

    def read() -> list[gpu_jobs.QueuedJob]:
        path.unlink(missing_ok=True)
        path.touch()  # dated by the kernel's own clock; what is written into it later may be dated finer
        return []

    world.agent.read_queue = read
    world.agent._restore_order = lambda queue, read_at_ns, errors: (seen.append((path.stat().st_mtime_ns, read_at_ns)), judged(queue, read_at_ns, errors))
    for _ in range(50):
        world.agent.step()
    assert all(written >= read_at for written, read_at in seen)


def test_a_pause_record_counts_only_from_the_owner_or_an_admin_and_goes_with_its_pause(
    world: World, monkeypatch: pytest.MonkeyPatch,
) -> None:
    due = pauses.PauseEnd(at=1, settle_s=60)
    theirs = pauses.arm("1", due)
    world.queue = [paused(user="bob")]
    world.step()
    assert releases(world) == [] and theirs.exists()  # this user is neither bob nor an admin
    world.queue = [paused(gpu_jobs.Reason.HELD_ADMIN)]
    world.step()
    assert releases(world) == []  # an admin's hold is not the owner's to end
    world.admins = {ME}
    world.step()
    assert releases(world) == [["release", "1"]]
    world.writes.clear()
    late = pauses.PauseEnd(at=10**10, settle_s=60)
    for queue in ([dataclasses.replace(job("1"), user=ME)], []):  # resumed by hand, or gone: its record goes too
        kept = pauses.arm("1", late)
        world.queue = [paused()]
        world.step()
        world.queue = queue
        world.step()
        assert not kept.exists()
    running = dataclasses.replace(job("1"), user=ME)
    fresh = pauses.arm("1", dataclasses.replace(late, settle_s=0))  # written, scontrol not heard yet; then the job takes its time to stop
    for state in ("RUNNING", "COMPLETING"):
        world.queue = [dataclasses.replace(running, state=state)]
        world.step()
        assert fresh.exists(), state
    os.utime(fresh, ns=(1, 1))
    world.step()
    assert fresh.exists()  # still stopping
    world.queue = [running]
    world.step()
    assert not fresh.exists()  # an old record of a job that was never paused
    replaced, newest = pauses.arm("1", due), pauses.arm("1", late)
    (world.dir / "requests" / "pause-1-5.json").write_text('{"work": "p", "at": null, "settle_s": 1}')  # not an end
    world.queue = [paused()]
    world.step()
    assert releases(world) == [] and newest.exists() and not replaced.exists()  # pausing again changes the end
    monkeypatch.setattr(world.agent, "read_queue", lambda: [paused()] if pauses.arm("1", due) else None)
    world.step()
    assert releases(world) == []  # written after the queue was read: judged at the next step


def test_a_pause_outlasts_urgent_work_that_held_the_job_too_and_never_ends_before_it(world: World) -> None:
    world.admins = {ME}
    order = {"urgent": "7", "victims": ["6"], "held": ["1"]}
    gpu_jobs.write_json(world.dir / "requests" / "restore_order-1.json", order)
    pauses.arm("1", pauses.PauseEnd(at=int(world.t) + 10))
    held = paused(gpu_jobs.Reason.HELD_ADMIN)
    world.queue = [held, job("7")]
    world.t += 10
    world.step()
    assert releases(world) == []  # its pause is due, but urgent work holds it too
    pauses.arm("1", pauses.PauseEnd(at=int(world.t) + 1000))
    world.queue, world.fail = [held], {"uhold"}
    world.step()
    assert (world.dir / "requests" / "restore_order-1.json").exists()  # slurm refused: tried again
    world.fail, world.writes = set(), []
    world.step()
    assert [w for w in world.writes if w[0] in {"uhold", "release"}] == [["uhold", "1"]]  # urgent is over, the pause is not
    gpu_jobs.write_json(world.dir / "requests" / "restore_order-2.json", {"urgent": "7", "victims": [], "held": ["8"]})
    other = pauses.arm("2", pauses.PauseEnd(CARD, settle_s=0))
    world.queue = [dataclasses.replace(paused(), job_id="2"), dataclasses.replace(run_of("8", state="PENDING", reason="JobHeldAdmin"), priority=0)]
    world.writes = []
    world.step()
    assert releases(world) == [["release", "8"]] and other.exists()  # the work urgent held is let go now: not done
    pauses.arm("1", pauses.PauseEnd(at=int(world.t) + 1000))
    world.writes = []
    world.queue = [paused(gpu_jobs.Reason.HELD_USER)]
    world.t += 1000
    world.step()
    assert releases(world) == [["release", "1"]]


def test_a_pause_resumed_by_someone_who_cannot_delete_its_record_is_not_taken_up_again(world: World) -> None:
    world.admins = {ME}
    pauses.arm("1", pauses.PauseEnd(at=10**10))  # an admin's: its job's owner resumed it, and the file is not theirs
    gpu_jobs.write_json(world.dir / "requests" / "restore_order-1.json", {"urgent": "7", "victims": [], "held": ["1"]})
    gpu_jobs.write_event("1", gpu_jobs.EventAction.RESUME)
    world.queue = [paused(gpu_jobs.Reason.HELD_ADMIN, user="bob")]  # held since for urgent work, now over
    world.step()
    assert releases(world) == [["release", "1"]] and ["uhold", "1"] not in world.writes


def test_no_file_anyone_leaves_stops_or_stalls_the_agent(world: World, monkeypatch: pytest.MonkeyPatch) -> None:
    read: list[str] = []
    real = gpu_jobs.read_json
    monkeypatch.setattr(gpu_jobs, "read_json", lambda path, user=None: read.append(path.name) or real(path, user))
    for number, job_id in enumerate(("999", "1", "2")):  # a job not queued, bob's, and this user's own
        (world.dir / "requests").mkdir(exist_ok=True)
        (world.dir / "requests" / f"pause-{job_id}-{number}.json").write_text(
            '{"work": ["p"], "at": null, "settle_s": ' + "9" * 400 + "}")
    world.queue = [paused(user="bob"), dataclasses.replace(job("2", "PENDING", "JobHeldUser", priority=0), user=ME)]
    beat = world.step()
    assert beat["pauses"] == {} and releases(world) == []
    assert [name for name in read if name.startswith("pause-")] == ["pause-2-2.json"]  # only a record that counts is read


def test_a_small_job_waits_for_the_whole_card_job_before_it_and_is_let_go_when_that_one_leaves(world: World) -> None:
    node = {"name": "n1", "cpus": 20, "real_memory_mb": 1000, "gpus": [{"index": 0, "uuid": "GPU-x", "device": "/dev/nvidia0", "type": "t", "shards": 12}]}
    world.agent.site = site_config.parse({"name": "t", "nodes": [node]})

    def on_card(number: str, state: str, reason: str, *, shards: int = 0, dependency: str = "") -> gpu_jobs.QueuedJob:
        return dataclasses.replace(job(number, state, reason), gpus=0 if shards else 1, shards=shards, mem_mb=10, cpus=1, dependency=dependency)

    running, whole, late = on_card("1", "RUNNING", "None", shards=4), on_card("2", "PENDING", "Resources"), on_card("3", "PENDING", "Priority", shards=4)
    own = on_card("4", "PENDING", "Dependency", shards=4, dependency="afterok:1(unfulfilled)")
    world.queue = [running, whole, late, own]
    world.agent.step()
    assert world.writes == [["update", "JobId=3", "Dependency=after:2"]]
    waits = dataclasses.replace(late, reason="Dependency", dependency="after:2(unfulfilled)")
    world.queue, world.writes = [running, whole, waits, own], []
    world.agent = world.new_agent()  # restarted: it still knows the wait is its own
    world.agent.site = site_config.parse({"name": "t", "nodes": [node]})
    world.agent.step()
    assert world.writes == []
    world.queue = [running, dataclasses.replace(whole, reason="JobHeldUser"), waits, own]  # paused by hand: nobody waits for it
    world.agent.step()
    assert world.writes == [["update", "JobId=3", "Dependency="]]
    world.fail.add("update")  # slurm refuses: it is tried again
    world.agent.step()
    world.fail.clear()
    world.writes = []
    world.agent.step()
    assert world.writes == [["update", "JobId=3", "Dependency="]]
    world.queue = [running, whole, dataclasses.replace(late, dependency="singleton(unfulfilled)", reason="Dependency")]
    world.writes = []
    world.agent.step()
    assert world.writes == []  # a rule of its own is never written over
