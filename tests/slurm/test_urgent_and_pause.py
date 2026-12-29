"""urgent.py's plan: what is in the way, what can be paused, and when it stops without submitting."""

from __future__ import annotations

import dataclasses
import functools
import json
import re
import time
from datetime import datetime
from pathlib import Path

import checks
import gpu_jobs
import jobs_view
import kill
import pause
import pauses
import pytest
import resume
import submit
import urgent


def job(job_id: str, partition: str, state: str = "RUNNING", gpus: int = 1, cls: str = "x") -> gpu_jobs.QueuedJob:
    return gpu_jobs.QueuedJob(job_id, partition, state, "None", f"p:{cls}:{job_id}", gpus=gpus)


@pytest.fixture(autouse=True)
def sidecars(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(gpu_jobs, "STATE_DIR", tmp_path)
    monkeypatch.setattr(urgent, "elapsed", lambda _job: "1:00")
    for job_id, gpu in [("1", True), ("2", True), ("3", True), ("4", True)]:  # what slurm grants decides, not this flag
        gpu_jobs.update_sidecar(job_id, gpu=gpu, what=f"job {job_id}")


@pytest.fixture(autouse=True)
def _no_live_room(monkeypatch: pytest.MonkeyPatch) -> None:
    """Never slurm's live node figures: a test that wants per-node room sets `urgent.room_now` itself."""
    monkeypatch.setattr(urgent, "room_now", lambda *_a: None)


def test_classes_of_what_is_in_the_way() -> None:
    queue = [job("1", "normal"), job("2", "steady"), job("3", "cpu", gpus=0, cls="resume"), job("4", "urgent", "PENDING"),
             job("6", "cpu_fill", gpus=0, cls="resume")]
    lines, victims, steady, wait_only = urgent.plan(
        queue, gpu=True, whole_box=False,
        leases=[("service-a", False), ("service-b", False), ("service-c", False), ("slurm", False)],
        unregistered=[urgent.audit.Stray(99, 500.0, "python patch4")],
        services={"service-a": "yields within a minute", "service-b": "yields at its next job"},
    )
    assert victims == ["1"]  # job 3 holds no GPU, so a GPU-only urgent job leaves it alone
    assert steady == ["2"]
    assert wait_only == ["4", "lease:service-c", "pid:99"]
    text = "\n".join(lines)
    assert "PAUSABLE  service service-a" in text
    assert "PAUSABLE  service service-b" in text
    assert "loses all of that run" in text
    # job 6 is not in the way, but the normal job 1 it pre-empts restarts above it and may take its cores (2026-11-03: 1739 and 1687)
    assert "normal job(s) 1 " in text and "running now, not otherwise touched: 6" in text and "6" not in victims
    # the warning does not depend on a cpu_fill job running now: one that starts in the gap is hit too (seen the same day)
    alone, _, _, _ = urgent.plan([job("1", "normal")], gpu=True, whole_box=False, leases=[], unregistered=[], services={})
    assert any("KNOCK-ON  normal job(s) 1 " in line and "running now" not in line for line in alone)
    # no normal job pre-empted, no knock-on; a cpu_fill job already in the way (cores short) is not named twice
    quiet, _, _, _ = urgent.plan([job("6", "cpu_fill", gpus=0, cls="resume")], gpu=True, whole_box=False, leases=[], unregistered=[], services={})
    assert quiet == ["[urgent] nothing in the way"]
    short, victims_short, _, _ = urgent.plan([job("1", "normal"), job("6", "cpu_fill", gpus=0, cls="resume")], gpu=False, whole_box=False,
                                             leases=[], unregistered=[], services={}, cores_short=True)
    assert victims_short == ["1", "6"] and not any("running now" in line for line in short)
    # only a normal job's restart outranks cpu_fill: a cpu_fill job pre-empted alone brings no knock-on
    only_fill, victims_fill, _, _ = urgent.plan([job("6", "cpu_fill", gpus=0, cls="resume")], gpu=False, whole_box=False, leases=[],
                                                unregistered=[], services={}, cores_short=True)
    assert victims_fill == ["6"] and not any("KNOCK-ON" in line for line in only_fill)


def test_a_job_that_drives_a_machine_elsewhere_is_only_in_the_way_of_the_whole_box() -> None:
    """Requeued, it would leave that machine unwatched until it is given back."""
    driving = [dataclasses.replace(job(number, "cpu", gpus=0, cls=cls), outside="colab") for number, cls in (("7", "restart"), ("8", "resume"))]
    plan = functools.partial(urgent.plan, driving, gpu=True, leases=[], unregistered=[], services={})
    assert plan(whole_box=False, memory_short=True, cores_short=True)[1:] == ([], [], [])
    assert plan(whole_box=True)[1:] == (["8"], ["7"], [])


def test_whole_box_puts_every_running_job_in_the_way() -> None:
    _, victims, steady, _ = urgent.plan(
        [job("1", "normal"), job("3", "cpu", gpus=0, cls="resume"), job("5", "cpu", gpus=0, cls="restart")],
        gpu=True, whole_box=True, leases=[], unregistered=[], services={},
    )
    assert victims == ["1", "3"]  # a cpu job that resumes is a victim (urgent.py requeues it; slurm never pre-empts cpu)
    assert steady == ["5"]  # one that restarts would lose its run, like a steady job


def test_stops_without_submitting_behind_a_wait_only_blocker_or_without_a_site_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    order: list[str] = []
    monkeypatch.setattr(gpu_jobs, "read_queue", lambda: order.append("queue") or [job("2", "steady")])
    monkeypatch.setattr(urgent, "other_leases", list)
    monkeypatch.setattr(urgent.audit, "unregistered", list)
    monkeypatch.setattr(urgent, "free_on_nodes", lambda: None)
    monkeypatch.setattr(urgent.site_config, "is_admin", lambda _site, _user: True)
    monkeypatch.setattr(urgent.submit, "keeper_running", lambda: True)  # the keeper is checked before the queue is read
    monkeypatch.setattr(urgent.submit, "settle_check", lambda *_a, **_k: order.append("check") or checks.Outcome({}))
    submitted = []
    monkeypatch.setattr(urgent.subprocess, "run", lambda *a, **k: submitted.append(a))
    argv = ["--project", "p", "--what", "w", "--time", "0:10:00", "--", "true"]
    monkeypatch.setattr(urgent.site_config, "SITE_FILE", tmp_path / "absent-site.toml")
    with pytest.raises(SystemExit, match=r"^\[gpujobs\] REFUSED: no site file at"):  # so no admin check is skipped
        urgent.run(argv)
    site_file(tmp_path, monkeypatch)
    gpu_jobs.update_sidecar("2", what="\x1b]0;forged\x07")  # whatever its submitter typed
    assert urgent.run(argv) == 1
    printed = capsys.readouterr()
    assert "STOPPED, nothing submitted" in printed.err
    assert order == ["check", "queue"]  # the plan acts on the queue as it is after the check, not before
    assert "forged" in printed.out and printed.out.rstrip("\n").replace("\n", "").isprintable()
    assert submitted == []


def test_a_job_without_gpus_whose_memory_or_cores_do_not_fit_puts_running_jobs_in_the_way() -> None:
    for short in ({"memory_short": True}, {"cores_short": True}):
        _, victims, _, _ = urgent.plan(
            [job("3", "normal")], gpu=False, whole_box=False, leases=[], unregistered=[], services={}, **short
        )
        assert victims == ["3"], short
    _, victims, _, _ = urgent.plan([job("3", "normal")], gpu=False, whole_box=False, leases=[], unregistered=[],
                                   services={})
    assert victims == []  # it fits: a GPU job is not in a CPU job's way
    # a service stand-in (D20) in the way is requeued by slurm (its partition's PreemptMode=REQUEUE), never wait-only
    lines, victims, _, wait_only = urgent.plan([job("3", "service", gpus=0)], gpu=False, whole_box=False, leases=[],
                                               unregistered=[], services={}, cores_short=True)
    assert (victims, wait_only) == (["3"], []) and "a service's CPU stand-in" in "\n".join(lines)


def test_free_room_is_counted_only_on_nodes_the_urgent_partition_can_start_a_job_on(monkeypatch: pytest.MonkeyPatch) -> None:
    asked: list[object] = []
    monkeypatch.setattr(gpu_jobs, "capacity", lambda *_a, **kw: asked.append(kw.get("partition")) or
                        {"nodes": 1, "mem_mb": 10, "mem_used_mb": 4, "cpus": 8, "cpus_used": 3})
    assert urgent.free_on_nodes() == (6, 5) and asked == [gpu_jobs.Partition.URGENT]
    monkeypatch.setattr(gpu_jobs, "capacity", lambda *_a, **_k: {"nodes": 0})  # every node down: unknown, never "plenty"
    assert urgent.free_on_nodes() is None
    # D46: a job bound to the fast cores (socket 1 here) counts only those; slow cores and waiting jobs free none of them
    node = urgent.site_config.Node("n", 20, 1000, (urgent.site_config.Gpu(0, "u", "/dev/nvidia0", "t"),), fast_cpus="5-9,15-19")
    queue = [gpu_jobs.QueuedJob("1", "cpu_fill", "RUNNING", "None", "p:x:1", cores=frozenset({"n:1:0", "n:1:1", "n:0:0"})),
             gpu_jobs.QueuedJob("2", "cpu", "PENDING", "Resources", "p:x:2", cores=frozenset({"n:1:2"})),
             gpu_jobs.QueuedJob("3", "cpu", "RUNNING", "None", "p:x:3", cores=frozenset({"other:1:3"})),
             gpu_jobs.QueuedJob("4", "cpu_fill", "COMPLETING", "None", "p:x:4", cores=frozenset({"n:1:4"}))]  # still on its cores
    assert urgent.jobs_view.free_fast_cores(queue, node) == 7


def site_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A minimal site whose lease lists one service."""
    path = tmp_path / "site.toml"
    path.write_text(
        'name = "t"\nadmin_group = "admins"\n[[nodes]]\nname = "n1"\ncpus = 4\nreal_memory_mb = 1000\n'
        f'[lease]\nlease_dir = "{tmp_path}"\nkeeper_user = "k"\npython = "/usr/bin/python3"\n'
        '[lease.services]\nsvc = "yields in a minute"\n',
        encoding="utf-8",
    )
    monkeypatch.setattr(urgent.site_config, "SITE_FILE", path)


def test_site_admin_check_multi_gpu_plan_and_request_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    write_new = gpu_jobs.write_new
    queue = [
        gpu_jobs.QueuedJob("5", "normal", "RUNNING", "None", "p:x:5", gpus=2),
        gpu_jobs.QueuedJob("6", "normal", "PENDING", "Resources", "p:x:6", gpus=1),
    ]
    monkeypatch.setattr(gpu_jobs, "read_queue", lambda: queue)
    monkeypatch.setattr(urgent, "other_leases", lambda: [("svc", False)])
    monkeypatch.setattr(urgent.audit, "unregistered", list)
    monkeypatch.setattr(urgent, "free_on_nodes", lambda: None)
    monkeypatch.setattr(urgent.submit, "keeper_running", lambda: True)
    done = type("Done", (), {"returncode": 0, "stdout": "9", "stderr": ""})()
    monkeypatch.setattr(urgent.subprocess, "run", lambda *_a, **_k: done)
    argv = ["--project", "p", "--what", "w", "--time", "0:10:00", "--name", "u", "--mem", "1G", "--gpus", "2"]
    site_file(tmp_path, monkeypatch)

    monkeypatch.setattr(urgent.site_config, "is_admin", lambda _site, _user: False)
    assert urgent.run([*argv, "--", "true"]) == 1
    err = capsys.readouterr().err
    assert "only members of admins may submit urgent work" in err
    assert "sudo slurm/install/install.py admin add USER" in err

    monkeypatch.setattr(urgent.site_config, "is_admin", lambda _site, _user: True)
    (tmp_path / "jobs" / "m.json").write_text(json.dumps({"name": "u", "last_leg": {
        "peak_gpu_mib": 2048, "peak_mem_bytes": 0, "ended_at": 1, "exit": 0, "signals": []}}))
    assert urgent.run([*argv, "--dry-run", "--", "true"]) == 0
    captured = capsys.readouterr()
    out = captured.out
    assert "[submit] warning: --mem 1G (1.1 GB) is below the 2.1 GB 'u' peaked at" in captured.err
    assert "service svc: yields in a minute" in out
    assert "PAUSABLE  5 p:x:5" in out  # the running job holding 2 GPUs is a candidate
    assert "--gres=gpu:2" in out
    for silent in ({}, {"updated": 1}):  # no agent to release them (a site without one; one that stopped): nothing is held
        if silent:
            beat(**silent)
        assert urgent.run([*argv, "--", "true"]) == 0
        assert "['6'] not held: no agent was heard from here" in capsys.readouterr().out
        assert not (tmp_path / "requests").exists() and gpu_jobs.events("6") == []
    beat()
    assert urgent.run([*argv, "--", "true"]) == 0
    request = next((tmp_path / "requests").glob("restore_order-*.json"))
    assert json.loads(request.read_text()) == {"urgent": "9", "victims": ["5"], "held": ["6"]}
    assert [e.action for e in gpu_jobs.events("6")] == ["urgent_hold"]

    # the keeper is required only where the site has a lease (end-to-end on a lease-less site: urgent always refused)
    monkeypatch.setattr(urgent.submit, "keeper_running", lambda: False)
    assert urgent.run([*argv, "--", "true"]) == 1
    assert "lease keeper" in capsys.readouterr().err
    (tmp_path / "site.toml").write_text(
        'name = "t"\nadmin_group = "admins"\n[[nodes]]\nname = "n1"\ncpus = 4\nreal_memory_mb = 1000\n', encoding="utf-8"
    )
    monkeypatch.setattr(urgent, "other_leases", list)
    assert urgent.run([*argv, "--", "true"]) == 0

    # a refused submission releases what it held; a steady job in the way stops it unless --requeue-steady
    calls: list[list[str]] = []

    def refusing_sbatch(command: list[str], **_kwargs: object) -> object:
        calls.append(command)
        return type("Done", (), {"returncode": int(command[0] == "sbatch"), "stdout": "", "stderr": "no"})()

    monkeypatch.setattr(urgent.subprocess, "run", refusing_sbatch)
    holds = len(gpu_jobs.events("6"))
    assert urgent.run([*argv, "--", "true"]) == 1
    assert ["scontrol", "hold", "6"] in calls and calls[-1] == ["scontrol", "release", "6"]
    assert len(gpu_jobs.events("6")) == holds  # a refused submission leaves no hold in the job's history

    # a hold slurm refuses stops it before anything is submitted, with slurm's words (no traceback)
    def refusing_hold(command: list[str], **_kwargs: object) -> object:
        calls.append(command)
        return type("Done", (), {"returncode": int(command[:2] == ["scontrol", "hold"]), "stdout": "", "stderr": "denied"})()

    calls.clear()
    capsys.readouterr()
    monkeypatch.setattr(urgent.subprocess, "run", refusing_hold)
    assert urgent.run([*argv, "--", "true"]) == 1
    err = capsys.readouterr().err
    assert calls == [["scontrol", "hold", "6"], ["scontrol", "release", "6"]]  # a partial hold is undone
    assert "denied" in err and "would not hold ['6']" in err

    queue[:] = [gpu_jobs.QueuedJob("2", "steady", "RUNNING", "None", "p:x:2", gpus=2)]
    # with its folders it goes elsewhere, with what was said of where it may run; never one that is to stay here
    handed: list[list[str]] = []
    monkeypatch.setattr(urgent.submit, "submit", lambda words: handed.append(words) or "77")
    away = [*argv[:-1], "1", "--repo", str(tmp_path), "--entry", "e.py", "--fetch-back", "out"]
    assert urgent.run([*away, "--only", "here,free", "--", "true"]) == 0 and handed[0][handed[0].index("--only") + 1] == "here,free"
    assert urgent.run([*away, "--same-as", "4", "--", "true"]) == 0 and handed[1][handed[1].index("--same-as") + 1] == "4"
    assert urgent.run([*away, "--only", "here", "--", "true"]) == 1 and urgent.run([*away, "--local-reason", "x", "--", "true"]) == 1
    assert len(handed) == 2 and "cannot be paused" in capsys.readouterr().err
    assert urgent.run([*away, "--only", "free", "--", "true"]) == 1 and "urgent work starts on this machine" in capsys.readouterr().err
    monkeypatch.setattr(urgent.subprocess, "run", refusing_sbatch)
    calls.clear()
    assert urgent.run([*argv, "--", "true"]) == 1
    assert calls == []
    assert urgent.run([*argv, "--requeue-steady", "--", "true"]) == 1  # sbatch still refuses
    assert ["scontrol", "requeue", "2"] not in calls  # so the steady job keeps its run

    calls.clear()
    monkeypatch.setattr(urgent.subprocess, "run", lambda command, **_k: calls.append(command) or done)
    assert urgent.run([*argv, "--requeue-steady", "--", "true"]) == 0
    assert calls[-2][0] == "sbatch" and calls[-1] == ["scontrol", "requeue", "2"]  # requeued only once accepted
    refused = type("Done", (), {"returncode": 1, "stdout": "", "stderr": "denied"})()
    monkeypatch.setattr(urgent.subprocess, "run", lambda c, **_k: done if c[0] == "sbatch" else refused)
    capsys.readouterr()
    assert urgent.run([*argv, "--requeue-steady", "--", "true"]) == 0  # submitted; the steady job keeps the card
    assert "could not requeue steady job 2" in capsys.readouterr().err
    # no batch script (every name taken): refused before any requeue or hold, so nothing is left held
    calls.clear()
    capsys.readouterr()
    monkeypatch.setattr(urgent.gpu_jobs, "write_new", lambda *_a: (_ for _ in ()).throw(FileExistsError(17, "taken")))
    assert urgent.run([*argv, "--requeue-steady", "--", "true"]) == 1
    assert calls == [] and "REFUSED: the batch script taken" in capsys.readouterr().err

    # slurm never pre-empts the cpu partition: urgent.py requeues a resume-class cpu job in its way, once accepted
    queue[:] = [gpu_jobs.QueuedJob("3", "cpu", "RUNNING", "None", "p:resume:3", gpus=0)]
    monkeypatch.setattr(urgent.gpu_jobs, "write_new", write_new)
    monkeypatch.setattr(urgent.subprocess, "run", lambda command, **_k: calls.append(command) or done)
    calls.clear()
    assert urgent.run(["--project", "p", "--what", "w", "--time", "0:10:00", "--name", "u", "--whole-box", "--", "true"]) == 0
    assert ["scontrol", "requeue", "3"] in calls
    # ... and it stays out of the restore-order request: the held GPU jobs wait only for what slurm pre-empted
    queue[:] = [gpu_jobs.QueuedJob("5", "normal", "RUNNING", "None", "p:resume:5", gpus=2), queue[0],
                gpu_jobs.QueuedJob("6", "normal", "PENDING", "Resources", "p:resume:6", gpus=1)]
    calls.clear()
    assert urgent.run(["--project", "p", "--what", "w", "--time", "0:10:00", "--name", "u", "--whole-box", "--", "true"]) == 0
    request = max((tmp_path / "requests").glob("restore_order-*.json"), key=lambda p: p.stat().st_mtime_ns)
    assert json.loads(request.read_text())["victims"] == ["5"] and ["scontrol", "requeue", "3"] in calls
    # memory short (not the whole box): the cpu job is requeued only if pre-empting the normal one cannot free enough
    monkeypatch.setattr(urgent, "free_on_nodes", lambda: (1000, 99))
    for asked, requeued in (("4G", False), ("512M", True), ("lots", True)):  # needs 1048 MB more; its owner wrote "lots"
        gpu_jobs.update_sidecar("5", mem=asked)
        calls.clear()
        assert urgent.run([*argv[:-4], "--mem", "2G", "--", "true"]) == 0
        assert (["scontrol", "requeue", "3"] in calls) is requeued, asked
    # D48: the decision is per node: short of memory on n1 but room on n2 pre-empts nothing for memory
    def node_room(name: str, lacks: tuple[jobs_view.Lack, ...]) -> jobs_view.NodeRoom:
        return jobs_view.NodeRoom(name, 2000, 1000, 20, 10, 0, 0, None, None, lacks, ())
    monkeypatch.setattr(urgent, "room_now", lambda *_a: [node_room("n1\x1b[2J", (jobs_view.Lack.MEMORY,)), node_room("n2", ())])
    gpu_jobs.update_sidecar("5", mem="512M")
    calls.clear()
    capsys.readouterr()
    assert urgent.run([*argv[:-4], "--mem", "2G", "--", "true"]) == 0
    assert ["scontrol", "requeue", "3"] not in calls
    assert "\x1b" not in capsys.readouterr().out  # names in the room lines are what other users typed
    monkeypatch.setattr(urgent, "room_now", lambda *_a: None)
    # cores short (the memory fits): the same rule with the cores the normal job holds; needs 4, slurm has 1 left
    monkeypatch.setattr(urgent, "free_on_nodes", lambda: (10**6, 1))
    for held_cores, requeued in ((12, False), (2, True)):
        queue[0] = gpu_jobs.QueuedJob("5", "normal", "RUNNING", "None", "p:resume:5", gpus=2, cpus=held_cores)
        calls.clear()
        assert urgent.run([*argv[:-4], "--mem", "2G", "--cpus", "4", "--", "true"]) == 0
        assert (["scontrol", "requeue", "3"] in calls) is requeued, held_cores
    # D46, bound to the fast cores: only the fast cores a victim gives back count. The normal job's 12 are all slow, so
    # the cpu job on 8 of the 10 fast cores is requeued although 12 cores would be freed
    (tmp_path / "site.toml").write_text(
        'name = "t"\nadmin_group = "admins"\n[[nodes]]\nname = "n1"\ncpus = 20\nreal_memory_mb = 1000\nfast_cpus = "5-9,15-19"\n'
        '[[nodes.gpus]]\nindex = 0\nuuid = "GPU-x"\ndevice = "/dev/nvidia0"\ntype = "gb10"\n', encoding="utf-8")
    queue[0] = gpu_jobs.QueuedJob("5", "normal", "RUNNING", "None", "p:resume:5", cpus=12,
                                  cores=frozenset(f"n1:0:{c}" for c in range(10)) | {"n1:1:8", "n1:1:9"})
    queue[1] = gpu_jobs.QueuedJob("3", "cpu", "RUNNING", "None", "p:resume:3", cpus=8, cores=frozenset(f"n1:1:{c}" for c in range(8)))
    calls.clear()
    assert urgent.run([*argv[:-4], "--mem", "2G", "--gpu", "--cpus", "4", "--", "true"]) == 0
    assert ["scontrol", "requeue", "3"] in calls


def test_urgent_work_says_where_it_may_run_too(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    site_file(tmp_path, monkeypatch)
    path = tmp_path / "site.toml"
    path.write_text(f'say_where = "enforce"\n{path.read_text()}')
    monkeypatch.setattr(urgent.site_config, "is_admin", lambda _site, _user: True)
    monkeypatch.setattr(urgent.submit.hand_in, "others", lambda *_a, gpu, **_k: ["gpus"] if gpu else ["cores"])
    monkeypatch.setattr(urgent.submit, "keeper_running", lambda: True)
    monkeypatch.setattr(gpu_jobs, "read_queue", list)
    monkeypatch.setattr(urgent, "other_leases", list)
    monkeypatch.setattr(urgent.audit, "unregistered", list)
    monkeypatch.setattr(urgent, "free_on_nodes", lambda: None)
    monkeypatch.setattr(urgent.subprocess, "run", lambda *_a, **_k: type("Done", (), {"returncode": 0, "stdout": "9", "stderr": ""})())
    argv = ["--project", "p", "--what", "w", "--time", "0:10:00", "--name", "u", "--workdir", str(tmp_path)]
    for more, said in ((("--mem", "1G", "--gpu"), "run on gpus.*best machine that is free when what runs here cannot be paused"), ((), "run on gpus"),
                       (("--mem", "1G"), "run on cores.*gpujobs-submit --level high")):  # no --mem: the whole machine, its GPU too
        assert urgent.run([*argv, *more, "--", "true"]) == 1
        assert re.search(f"REFUSED: .*{said}", capsys.readouterr().err, re.DOTALL)
    assert urgent.run([*argv, "--mem", "1G", "--only", "here", "--", "true"]) == 0
    assert gpu_jobs.read_sidecar("9")["only_here"]
    path.write_text(path.read_text().replace("enforce", "waiting"))
    capsys.readouterr()
    assert urgent.run([*argv, "--mem", "1G", "--", "true"]) == 0  # it runs at once: told, never refused
    assert "warning: this job does not say which folders" in capsys.readouterr().err


def test_entry_runs_the_gate_before_anything_is_held_and_mem_auto_sizes_the_job(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "site.toml").write_text(
        'name = "t"\nadmin_group = "admins"\ndgx_gate = true\n[[nodes]]\nname = "n1"\ncpus = 20\nreal_memory_mb = 100000\n'
        'cores_per_gpu = 12\n[[nodes.gpus]]\nindex = 0\nuuid = "GPU-x"\ndevice = "/dev/nvidia0"\ntype = "gb10"\n',
        encoding="utf-8",
    )
    monkeypatch.setattr(urgent.site_config, "SITE_FILE", tmp_path / "site.toml")
    monkeypatch.setattr(urgent.site_config, "is_admin", lambda _site, _user: True)
    queue = [
        gpu_jobs.QueuedJob("5", "normal", "RUNNING", "None", "p:x:5", gpus=1),
        gpu_jobs.QueuedJob("6", "normal", "PENDING", "Resources", "p:x:6", gpus=1),
    ]
    monkeypatch.setattr(gpu_jobs, "read_queue", lambda: queue)
    monkeypatch.setattr(urgent, "other_leases", list)
    monkeypatch.setattr(urgent.audit, "unregistered", list)
    monkeypatch.setattr(urgent, "free_on_nodes", lambda: None)
    peak = {"bytes": 20 * 1024**3}
    monkeypatch.setattr(gpu_jobs, "measured_peak_bytes", lambda _name, *, clean=True: peak["bytes"])
    calls: list[list[str]] = []
    done = type("Done", (), {"returncode": 0, "stdout": "9", "stderr": ""})()
    monkeypatch.setattr(urgent.subprocess, "run", lambda command, **_k: calls.append(command) or done)
    gates: list[tuple] = []

    def gate(repo: Path, entry: str, command: list[str], manifest: Path, searches: list[str]) -> None:
        gates.append((repo, entry, command, manifest.parent, searches))
        if gates[-1][1] == "refused.py":
            raise urgent.submit.Refused("the DGX gate refused (exit 1); nothing was queued")
        manifest.parent.mkdir(parents=True, exist_ok=True)
        manifest.write_text("{}", encoding="utf-8")

    monkeypatch.setattr(urgent.submit, "run_gate", gate)
    argv = ["--project", "p", "--what", "w", "--time", "0:10:00", "--name", "u", "--mem", "auto", "--gpu", "--repo", str(tmp_path),
            "--search", "third_party/x"]

    # a gate refusal holds, requeues and submits nothing
    assert urgent.run([*argv, "--entry", "refused.py", "--", "true"]) == 1
    assert calls == [] and "the DGX gate refused" in capsys.readouterr().err
    # D47: under `require_check = "enforce"` a submission stating no check refuses before anything is held or requeued
    site_file = tmp_path / "site.toml"
    site_file.write_text('require_check = "enforce"\n' + site_file.read_text(encoding="utf-8"), encoding="utf-8")
    assert urgent.run([*argv, "--", "true"]) == 1
    assert calls == [] and "this site requires a check" in capsys.readouterr().err
    site_file.write_text(site_file.read_text(encoding="utf-8").split("\n", 1)[1], encoding="utf-8")

    # a site rule refuses the job by its own words, before anything is held or requeued
    plain_site = site_file.read_text(encoding="utf-8")
    site_file.write_text(plain_site + "\n[[refuse_jobs]]\nprojects = ['p']\npattern = '^w$'\nmessage = 'ask first'\n", encoding="utf-8")
    assert urgent.run([*argv, "--", "true"]) == 1
    assert calls == [] and "ask first" in capsys.readouterr().err
    site_file.write_text(plain_site, encoding="utf-8")

    beat()  # an agent runs, so the other waiting job may be held
    # the gate passes: its manifest copy goes to the job wrapper and the job's record; --mem auto is the measured peak plus 10%
    assert urgent.run([*argv, "--entry", "scripts/e.py", "--", "true"]) == 0
    assert gates[-1] == (tmp_path.resolve(), "scripts/e.py", ["true"], tmp_path / "manifests", ["third_party/x"])
    script = Path(calls[-1][-1]).read_text(encoding="utf-8")
    manifest = gpu_jobs.read_sidecar("9", gpu_jobs.current_user())["manifest"]
    assert f"--manifest {manifest} --repo {tmp_path}" in script and "--mem=22G" in script and "--exclusive" not in script
    assert "--cpus-per-task=12" in script  # as submit.py: the site's cores per GPU
    assert gpu_jobs.read_sidecar("9", gpu_jobs.current_user())["entry"] == "scripts/e.py"
    assert ["scontrol", "hold", "6"] in calls  # the other pending GPU job is held only after the gate

    # no measured run: --mem auto is the whole box, exactly as --whole-box
    peak["bytes"] = None
    assert urgent.run([*argv, "--", "true"]) == 0
    assert "--mem=0" in Path(calls[-1][-1]).read_text(encoding="utf-8") and "--exclusive" in Path(calls[-1][-1]).read_text(encoding="utf-8")

    # D46: on a node with fast_cpus a job that fits in the fast cores is bound to them; the whole box never is
    site = (tmp_path / "site.toml").read_text(encoding="utf-8").replace("cores_per_gpu = 12\n", 'cores_per_gpu = 12\nfast_cpus = "5-9,15-19"\n')
    (tmp_path / "site.toml").write_text(site, encoding="utf-8")
    peak["bytes"] = 20 * 1024**3
    assert urgent.run([*argv, "--cpus", "2", "--", "true"]) == 0
    bound = Path(calls[-1][-1]).read_text(encoding="utf-8")
    assert "--cpus-per-task=2" in bound and "--ntasks=1\n" in bound and "--gres-flags=enforce-binding\n" in bound
    peak["bytes"] = None
    assert urgent.run([*argv, "--cpus", "2", "--", "true"]) == 0
    assert "--gres-flags" not in Path(calls[-1][-1]).read_text(encoding="utf-8")


class FakeSlurm:
    """Stands in for every scontrol/scancel call: records them, fails when told to."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, returncode: int = 0) -> None:
        self.calls: list[list[str]] = []
        self.returncode = returncode
        monkeypatch.setattr(gpu_jobs.subprocess, "run", self)

    def __call__(self, command: list[str], **_kwargs: object) -> object:
        self.calls.append(command)
        err = "scontrol: error: Access/permission denied" if self.returncode else ""
        return type("Done", (), {"returncode": self.returncode, "stdout": "", "stderr": err})()


def actions(job_id: str) -> list[str]:
    return [event.action for event in gpu_jobs.events(job_id)]


def beat(**fields: object) -> None:
    gpu_jobs.write_json(gpu_jobs.STATE_DIR / "agent" / "agent.json", {"updated": int(time.time()), "pauses": {}, **fields})


def armed() -> list[tuple[str, pauses.PauseEnd | None]]:
    return [(p.job, p.read_end()) for p in pauses.read(pauses.folder())]


def test_every_pause_arms_its_end_before_it_pauses_and_one_without_an_end_is_refused(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    card = gpu_jobs.QueuedJob("4468", "steady", "RUNNING", "None", "autocast:restart:card[1]")
    monkeypatch.setattr(gpu_jobs, "read_queue", lambda: [job("1", "normal"), card])
    monkeypatch.setattr(pause, "elapsed", lambda _job: "1:00")
    slurm = FakeSlurm(monkeypatch)
    beat()

    def run(*options: str) -> tuple[int, str]:
        monkeypatch.setattr("sys.argv", ["pause.py", "1", *options])
        status, said = pause.main(), capsys.readouterr()
        return status, said.out + said.err

    for options, remedy in (
        ((), "--until-done PROJECT:NAME"), (("--reason", "x"), "--until-time +2h"), (("--until-done", " "), "--until-done PROJECT:NAME"),
        (("--open-ended",), "needs --reason"), (("--open-ended", "--reason", "x", "--until-done", "p"), "leave out"),
        (("--until-done", "4470"), "name its work"), (("--until-done", "1"), "cannot wait for itself"),
        (("--until-time", "soon"), "not a time"), (("--until-time", "2020-01-01"), "has passed"), (("--until-time", "+soon"), "not a duration"),
        (("--until-done", "x" * 201), "at most 20"), (("--until-done", "p", "--settle", "9999h"), "at most 20"),  # the agent would ignore it
    ):
        status, said = run(*options)
        assert status == 1 and remedy in said and "REFUSED, nothing paused" in said, options
    assert "open-ended" not in run()[1]  # the way round an end is in --help, not in the refusal
    for stale, remedy in (({"updated": 1}, "is not running"), ({"pauses": None}, "")):
        beat(**stale)
        assert (run("--until-done", "p:x")[0] == 1) == bool(remedy)
    gpu_jobs.write_json(gpu_jobs.STATE_DIR / "agent" / "agent.json", {"updated": int(time.time())})  # an agent from before D62
    assert "too old to end it" in run("--until-done", "p:x")[1]
    assert slurm.calls == [["scontrol", "requeuehold", "1"]]  # only the one accepted above
    pauses.disarm("1")
    beat()

    seen: list[int] = []  # records on disk when slurm is asked: the end is armed first
    real = gpu_jobs.run_slurm
    monkeypatch.setattr(gpu_jobs, "run_slurm", lambda command: seen.append(len(armed())) or real(command))
    status, said = run("--until-done", "4468", "--until-done", "other:*", "--settle", "5m")
    end = pauses.PauseEnd(("autocast:card[1]", "other:*"), None, 300.0)  # the number became the work's name, its [ literal
    assert status == 0 and seen == [1] and armed() == [("1", end)] and end.names(card)
    assert "now waiting for 4468 autocast:card[1]" in said
    assert pauses.PauseEnd.parse(gpu_jobs.events("1")[-1].fields["until"]) == end
    assert "NOTHING in the queue matches now, so it starts again in 120 s" in run("--until-done", "typo")[1]
    assert run("--open-ended", "--reason", "owner decides")[0] == 0 and armed()[-1] == ("1", pauses.PauseEnd())
    monkeypatch.setattr("sys.argv", ["resume.py", "1"])
    assert resume.main() == 0 and armed() == []  # resumed by hand: nothing is left to end
    slurm.returncode = 1
    status, said = run("--until-done", "other")  # a call that timed out may have paused it: its end stays (the agent drops it)
    assert status == 1 and [job_id for job_id, _ in armed()] == ["1"] and "still ends as asked" in said
    pauses.disarm("1")
    assert run("--open-ended", "--reason", "x")[0] == 1 and armed() == []  # no end to keep: left behind, it could hold the job for ever
    monkeypatch.setattr(pauses, "arm", lambda *_a: (_ for _ in ()).throw(OSError("disk full")))
    calls = len(slurm.calls)
    assert "disk full" in run("--until-done", "other")[1] and len(slurm.calls) == calls  # no record, no pause


def test_the_time_a_pause_ends_and_the_work_a_pattern_names() -> None:
    now = datetime(2026, 12, 20, 14, 0).astimezone()  # this machine's clock
    said = {text: datetime.fromtimestamp(pause.moment(text, now.replace(tzinfo=None))).strftime("%d %H:%M")
            for text in ("+90m", "14:30", "14:00", "2026-12-24 09:15")}
    assert said == {"+90m": "20 15:30", "14:30": "20 14:30", "14:00": "21 14:00", "2026-12-24 09:15": "24 09:15"}
    with pytest.raises(submit.Refused):
        pause.moment("25:00", now.replace(tzinfo=None))
    job_of = lambda name: gpu_jobs.QueuedJob("5", "cpu", "RUNNING", "None", name)
    names = lambda pattern, name: pauses.PauseEnd((pattern,)).names(job_of(name))
    assert names("a", "a:resume:x") and names("a:x", "a:restart:x") and names("a:x*", "a:resume:x:2") and names("plain", "plain")
    assert not names("a", "ab:resume:x") and not names("a:x", "a:resume:x2") and not names("a:x", "a:resume:x:2")
    for bad in (None, {}, {"work": "a"}, {"work": [1]}, {"work": [], "at": True}, {"work": [], "at": 1.5},
                {"work": [], "settle_s": float("nan")}, {"work": [], "settle_s": -1},
                {"work": [], "settle_s": 10**400}, {"work": ["p"] * 21}, {"work": ["p" * 201]}):  # nothing a file says may stop the agent
        assert pauses.PauseEnd.parse({"at": None, "settle_s": 1, **bad} if bad else bad) is None, bad
    assert pauses.PauseEnd(at=10**18).text() == "at a time that never comes"


def test_pause_dry_run_acts_on_nothing_and_a_pause_is_recorded(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    beat()
    end = ["--until-time", "+1h", "--reason", "need the card"]
    monkeypatch.setattr(gpu_jobs, "read_queue", lambda: [job("1", "normal"), job("2", "steady"), job("3", "steady", "PENDING")])
    slurm = FakeSlurm(monkeypatch)
    monkeypatch.setattr(pause, "elapsed", lambda _job: "1:00")
    monkeypatch.setattr("sys.argv", ["pause.py", "2", "--dry-run"])
    assert pause.main() == 0
    assert capsys.readouterr().out.strip() == "[pause] a steady job cannot resume: a pause loses everything it has done so far"
    assert slurm.calls == [] and actions("2") == []

    monkeypatch.setattr("sys.argv", ["pause.py", "2", *end])  # a steady job loses its whole run: not without being told so
    assert pause.main() == 1
    assert slurm.calls == [] and actions("2") == []
    monkeypatch.setattr("sys.argv", ["pause.py", "2", *end, "--lose-progress"])
    assert pause.main() == 0
    assert slurm.calls == [["scontrol", "requeuehold", "2"]]
    slurm.calls.clear()

    monkeypatch.setattr("sys.argv", ["pause.py", "1", *end])
    gpu_jobs.update_sidecar("1", what="\x1b[2Jforged")
    capsys.readouterr()
    assert pause.main() == 0
    out = capsys.readouterr().out
    assert "forged" in out and out.replace("\n", "").isprintable()  # a description is shown, never acted on
    assert slurm.calls == [["scontrol", "requeuehold", "1"]]
    assert [(e.action, e.fields["reason"]) for e in gpu_jobs.events("1")] == [("pause", "need the card")]

    # slurm refuses to requeue a pending job; a pending job loses nothing, steady or not
    monkeypatch.setattr("sys.argv", ["pause.py", "3", *end])
    assert pause.main() == 0
    assert slurm.calls[-1] == ["scontrol", "uhold", "3"] and actions("3") == ["pause"]


@pytest.mark.parametrize("works", [True, False])  # it may have begun since the last look
@pytest.mark.parametrize(("job_class", "stays", "status", "said"), [
    ("resume", False, 0, "is stopped within 5 minutes"), ("resume", True, 0, "goes on to its end"),
    ("restart", False, 1, "pass --lose-progress"), ("restart", True, 0, "goes on to its end")])
def test_a_pause_says_what_becomes_of_a_run_that_goes_on_elsewhere(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], job_class: str, stays: bool, works: bool,
                                                                   status: int, said: str) -> None:
    beat()
    one = dataclasses.replace(job("4", "cpu", "PENDING"), name=f"p:{job_class}:x", outside="there", user=gpu_jobs.current_user())
    monkeypatch.setattr(gpu_jobs, "read_queue", lambda: [one])
    monkeypatch.setattr(pause, "elapsed", lambda _job: "0:00")
    slurm = FakeSlurm(monkeypatch)
    gpu_jobs.write_event("4", gpu_jobs.EventAction.PAUSE, run={"since": 1.0, "works": works, "stays": stays})
    monkeypatch.setattr("sys.argv", ["pause.py", "4", "--until-time", "+1h"])
    assert pause.main() == status and bool(slurm.calls) is not bool(status)
    captured = capsys.readouterr()
    assert said in captured.out + captured.err


def test_a_failing_scontrol_prints_slurms_text_and_records_nothing(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(gpu_jobs, "read_queue", lambda: [job("1", "normal")])
    FakeSlurm(monkeypatch, returncode=1)
    beat()
    monkeypatch.setattr("sys.argv", ["pause.py", "1", "--until-time", "+1h"])
    assert pause.main() == 1
    assert "Access/permission denied" in capsys.readouterr().err
    monkeypatch.setattr("sys.argv", ["resume.py", "1"])
    assert resume.main() == 1
    monkeypatch.setattr("sys.argv", ["kill.py", "1"])
    assert kill.main() == 1
    assert actions("1") == []
    capsys.readouterr()
    monkeypatch.setattr(gpu_jobs, "read_queue", lambda: None)  # squeue down: said so, not "not in the queue"
    monkeypatch.setattr("sys.argv", ["pause.py", "1"])
    assert pause.main() == 1
    assert "slurm does not answer" in capsys.readouterr().err


def test_resume_and_kill_write_their_events_and_resume_node_covers_every_node(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    slurm = FakeSlurm(monkeypatch)
    monkeypatch.setattr(gpu_jobs, "node_state", lambda: "idle|")
    monkeypatch.setattr(gpu_jobs, "nodes", lambda: ["n1", "n2"])
    monkeypatch.setattr("sys.argv", ["resume.py", "1", "3"])
    assert resume.main() == 0
    assert (actions("1"), actions("3")) == (["resume"], ["resume"])
    monkeypatch.setattr("sys.argv", ["kill.py", "1", "--reason", "wrong config"])
    assert kill.main() == 0
    assert actions("1") == ["resume", "kill"]
    assert slurm.calls[-1] == ["scancel", "1"]

    slurm.calls.clear()
    monkeypatch.setattr("sys.argv", ["resume.py", "--node"])
    assert resume.main() == 0
    assert [c[-2] for c in slurm.calls] == ["nodename=n1", "nodename=n2"]
    slurm.calls.clear()
    monkeypatch.setattr("sys.argv", ["resume.py", "--node", "n2"])
    assert resume.main() == 0
    assert [c[-2] for c in slurm.calls] == ["nodename=n2"]
