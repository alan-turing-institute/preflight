"""Without cgroups a job's processes are told from a bypass by their ancestry and their container label (visibility instead of
enforcement): status.py's count of GPU work outside slurm in a user-mode install, from a fake process table."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import audit
import gpu_jobs
import pytest
import site_config
import status

FIXTURE = Path(__file__).parent / "fixtures" / "user_mode" / "site_gpu01.toml"
USER_SITE = site_config.load(FIXTURE)
Job, Box = gpu_jobs.QueuedJob, gpu_jobs.JobContainer
PODMAN_SCOPE = "/user.slice/user-1009.slice/user@1009.service/user.slice/libpod-{}.scope"


def proc_entry(root: Path, pid: int, parent: int, command: str, cgroup: str = "/user.slice/user-1009.slice/session-3.scope") -> None:
    d = root / str(pid)
    d.mkdir(parents=True)
    (d / "cgroup").write_text(f"0::{cgroup}\n")
    (d / "stat").write_text(f"{pid} (x) S {parent} 0 0\n")
    (d / "cmdline").write_bytes(command.replace(" ", "\0").encode() if not command.startswith("slurmstepd") else command.encode() + b"\0")


@pytest.fixture
def table(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    proc = tmp_path / "proc"
    monkeypatch.setattr(gpu_jobs, "load_site", lambda: USER_SITE)
    proc_entry(proc, 300, 1, "slurmstepd: [5.batch]")  # job 5 holds a GPU
    proc_entry(proc, 301, 300, "python train.py")  # its worker: the step daemon is its ancestor
    proc_entry(proc, 302, 301, "python helper.py")  # a worker's child
    proc_entry(proc, 310, 1, "slurmstepd: [6.batch]")  # job 6 holds no GPU
    proc_entry(proc, 311, 310, "python cpu_work.py")
    proc_entry(proc, 303, 300, "python wrong_card.py")  # a worker of job 5 that put itself on a card job 5 does not hold
    proc_entry(proc, 400, 1, "python bypass.py")  # started by hand in a shell: no step daemon above it
    box_ok, box_gone = "a" * 64, "b" * 64
    proc_entry(proc, 500, 2, "python in_container.py", PODMAN_SCOPE.format(box_ok) + "/container")  # under conmon, outside the job's tree
    proc_entry(proc, 501, 2, "python other_container.py", PODMAN_SCOPE.format(box_gone) + "/container")
    proc_entry(proc, 502, 2, "python elsewhere.py", PODMAN_SCOPE.format(box_ok) + "/container")  # a second process of the same labelled container, on another card
    queue = [Job("5", "normal", "RUNNING", "None", "p:resume:a", gpus=1, node="gpu-node-1", start=100,
                 gpu_indices=frozenset({1})),
             Job("6", "cpu", "RUNNING", "None", "p:restart:b", node="gpu-node-1", start=100)]
    boxes = [Box(box_ok, "5", 200.0, PODMAN_SCOPE.format(box_ok) + "/container"),
             Box(box_gone, "99", 200.0, PODMAN_SCOPE.format(box_gone) + "/container")]  # labelled with a job that is not running
    usage = {301: 100.0, 302: 5.0, 303: 8.0, 311: 7.0, 400: 900.0, 500: 300.0, 501: 40.0, 502: 6.0}
    on = {301: {"GPU-1"}, 302: {"GPU-1"}, 303: {"GPU-0"}, 311: {"GPU-3"}, 400: {"GPU-2"}, 500: {"GPU-1"}, 501: {"GPU-2"}, 502: {"GPU-2"}}

    def run():
        return audit.unregistered(usage, tmp_path / "no-leases", proc, lambda *_: "", containers=lambda: boxes, queue=lambda: queue,
                                  here="gpu-node-1", gpus_here=lambda _host: 4, cards=lambda: {p: frozenset(u) for p, u in on.items()})

    return run, queue, usage


def test_a_bypass_is_seen_and_a_jobs_own_processes_and_containers_are_not(table):
    run, queue, usage = table
    found = run()
    assert [(s.pid, s.why) for s in found] == [
        (303, "process of job 5 on card GPU-0, which job 5 does not hold"),  # in job 5's tree, on another job's card
        (311, "process of job 6, which holds no GPU or shards"),
        (400, ""),  # started outside slurm: nothing excuses it
        (501, "container of job 99, which is not running"),
        (502, "container of job 5 on card GPU-2, which job 5 does not hold"),  # the label is forgeable: the card is compared
    ]
    lines = status.card_lines(queue, "gpu-node-1", usage, [60.0], {}, found)
    assert "pid 311, outside slurm and the lease protocol" in lines[0] and "pid 400, outside slurm and the lease protocol" in lines[0]
    assert "slurm job 5" in lines[0] and "pid 301" not in lines[0] and "pid 500" not in lines[0]
    assert [ln for ln in audit.report(found) if "bypass.py" in ln]


def test_on_a_site_with_cgroups_a_container_on_a_four_gpu_node_is_still_not_excused_by_its_label(table, monkeypatch):
    run, _, _ = table
    system = site_config.parse({k: v for k, v in __import__("tomllib").loads(FIXTURE.read_text()).items() if k not in ("mode", "user")}
                               | {"constrain_devices": True})
    monkeypatch.setattr(gpu_jobs, "load_site", lambda: system)
    pids = [s.pid for s in run()]
    assert 500 in pids  # the label proves nothing about which of four cards it holds where slurm confines devices (unchanged)
    assert 303 not in pids  # and cards are not compared there at all: the cgroup fences them, so a job's process is excused as before


def test_a_jobs_cards_are_read_from_slurms_gres_detail_and_an_unlisted_card_excuses_nothing_more_than_before(table):
    run, queue, _ = table
    raw = {"job_id": 7, "job_state": ["RUNNING"], "gres_detail": ["gpu:a100:2(IDX:0-1)", "gpu:1(IDX:3)"], "start_time": {"set": True, "number": 5}}
    assert gpu_jobs.parse_squeue(json.dumps({"jobs": [raw]}))[0].gpu_indices == frozenset({0, 1, 3})
    assert gpu_jobs.parse_squeue(json.dumps({"jobs": [{**raw, "gres_detail": []}]}))[0].gpu_indices == frozenset()
    queue[0] = gpu_jobs.QueuedJob(**{**queue[0].__dict__, "gpu_indices": frozenset()})  # slurm listed no card for job 5
    found = {s.pid: s.why for s in run()}
    assert 303 not in found  # a process in the job's tree: nothing to compare with, excused as before
    unchecked = "container of job 5, on a node with 4 GPUs: which one it holds is not checked"
    assert (found.get(500), found.get(502)) == (unchecked, unchecked)  # a labelled container is reported as before user mode


def test_podman_containers_are_listed_with_their_creation_time_as_a_number(tmp_path):
    cid = "c" * 64
    calls = []

    def run(argv, **_):
        calls.append(argv)
        if argv[1] == "ps":
            return subprocess.CompletedProcess(argv, 0, cid + "\n", "")
        return subprocess.CompletedProcess(argv, 0, f'{cid}|1796938230|0|{json.dumps({"slurm-job": "5"})}\n', "")

    found = gpu_jobs.job_containers(run=run, proc=tmp_path, runtime=site_config.ContainerRuntime.PODMAN)
    assert [(c.job_id, c.created) for c in found] == [("5", 1796938230.0)]
    assert calls[0][0] == "podman" and "{{.Created.Unix}}" in calls[1][3]
    assert gpu_jobs.container_runtime(USER_SITE) == "podman"
