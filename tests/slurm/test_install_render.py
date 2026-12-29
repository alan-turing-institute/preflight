import importlib
import importlib.util
import shlex
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest

import gpu_jobs
import site_config

ROOT = Path(__file__).resolve().parents[2]
INSTALL = str(ROOT / "slurm" / "install")
if INSTALL not in sys.path:
    sys.path.append(INSTALL)  # `components` is imported by name below; another test file used to put it there by luck
spec = importlib.util.spec_from_file_location("render", ROOT / "slurm" / "install" / "render.py")
render = importlib.util.module_from_spec(spec)
sys.modules["render"] = render  # dataclasses looks its module up here
spec.loader.exec_module(render)

def test_the_controller_waits_until_the_accounting_answers_but_not_for_ever(monkeypatch):
    """Started before slurmdbd listened, slurmctld wrote 430 finished jobs' records again without node and GPU (24 December 2026)."""
    with socket.socket() as accounting:
        accounting.bind(("127.0.0.1", 0))
        monkeypatch.setattr(render, "ACCOUNTING_PORT", accounting.getsockname()[1])
        monkeypatch.setattr(render, "ACCOUNTING_WAIT_S", 2)
        unit = render.render(site_config.load(ROOT / "tests/slurm/fixtures/site.toml"), "slurm")[f"/etc/systemd/system/slurmctld.service.d/{render.AFTER_ACCOUNTING}"].content
        (command,) = [line.removeprefix("ExecStartPre=-") for line in unit.splitlines() if line.startswith("ExecStartPre=")]
        began = time.monotonic()
        assert subprocess.run(shlex.split(command), check=False).returncode == 124 and time.monotonic() - began < 4  # nobody listens: given up
        waiting = subprocess.Popen(shlex.split(command))
        time.sleep(0.7)
        assert waiting.poll() is None
        accounting.listen()
        assert waiting.wait(timeout=2) == 0


def test_fill_fast_cores_binds_fill_slots_to_the_fast_cores_of_the_full_node_only(tmp_path, monkeypatch):
    """fill_fast_cores: the full node carries one fill slot per core per job level (a paused job keeps its slot), bound to
    its fast socket through placeholder devices; the part-time node none (gres.conf(5): File on every node that has it);
    the devices take a local-use major no driver holds here, and are made before slurmd restarts."""
    devices = tmp_path / "devices"  # 120 and 121 taken by drivers; a block device 122 does not count
    devices.write_text("Character devices:\n  1 mem\n120 a\n121 b\n\nBlock devices:\n122 c\n")
    monkeypatch.setattr(render, "PROC_DEVICES", devices)
    gpu = {"index": 0, "uuid": "GPU-0", "device": "/dev/nvidia0", "type": "gb10", "shards": "cores"}
    raw = {"name": "f", "fill_fast_cores": True, "nodes": [
        {"name": "n1", "cpus": 20, "real_memory_mb": 100000, "cores_per_gpu": 12, "gpus": [gpu], "fast_cpus": "10-19"},
        {"name": "lap", "cpus": 16, "real_memory_mb": 33000, "part_time": True, "address": "100.64.0.2", "keep_cpus": "8-15"}]}
    site = site_config.parse(raw)
    files = render.render(site, "slurm")
    conf, gres = files["/etc/slurm/slurm.conf"].content, files["/etc/slurm/gres.conf"].content
    assert "\nGresTypes=gpu,shard,nic\n" in conf and " Gres=gpu:gb10:1,shard:12,nic:60 " in conf  # 20 cores x 3 levels
    assert "\nAccountingStorageTRES=gres/gpu,gres/shard\n" in conf  # never accounted (container proof g)
    assert [ln for ln in gres.splitlines() if "Name=nic" in ln] == ["NodeName=n1 Name=nic File=/dev/gpujobs_fill[0-59] Cores=10-19"]
    assert "nic" not in files[render.PART_TIME_CONF_PATH].content
    made_lines = files[render.FILL_TMPFILES].content.splitlines()[1:]
    assert len(made_lines) == 60 and made_lines[0] == "c+! /dev/gpujobs_fill0 0600 root root - 122:0" and made_lines[-1].endswith(" 122:59")
    raw["nodes"][0]["fast_cpus"] = "0-9"  # a fast kind holding CPU 0 is socket 0
    assert "Name=nic File=/dev/gpujobs_fill[0-59] Cores=0-9\n" in render.render(site_config.parse(raw), "slurm")["/etc/slurm/gres.conf"].content
    slurm_component = importlib.import_module("components.slurm")
    steps = [step for step in slurm_component.post_install(site) if isinstance(step, list)]
    made = steps.index(["systemd-tmpfiles", "--create", "--boot", render.FILL_TMPFILES])
    assert made < steps.index(["systemctl", "restart", "slurmctld", "slurmd"])
    off = site_config.parse({**raw, "fill_fast_cores": False})
    assert ["systemd-tmpfiles", "--create", "--boot", render.FILL_TMPFILES] not in slurm_component.post_install(off)
    assert render.FILL_TMPFILES not in render.render(off, "slurm")


def test_free_local_major_takes_the_first_free_local_one_and_names_the_remedy(tmp_path):
    devices = tmp_path / "devices"
    devices.write_text("Character devices:\n" + "".join(f"{m} x\n" for m in range(120, 128)) + "\nBlock devices:\n60 b\n")
    assert render.free_local_major(devices) == 60  # 120-127 taken; a block device 60 does not count
    devices.write_text("Character devices:\n" + "".join(f"{m} x\n" for m in (*range(120, 128), *range(60, 64))))
    with pytest.raises(ValueError, match="remove fill_fast_cores"):
        render.free_local_major(devices)
    devices.write_text("")  # not Linux's /proc/devices: never a silent guess
    with pytest.raises(ValueError, match="no 'Character devices:' section"):
        render.free_local_major(devices)


def test_unified_memory_full_node_reserve_and_gpu_node_elsewhere_refused():
    gpu = {"index": 0, "uuid": "GPU-0", "device": "/dev/nvidia0", "type": "t"}
    raw = {"name": "u", "unified_memory": True,
           "nodes": [{"name": "head", "cpus": 20, "real_memory_mb": 100000, "jobs_memory_gb": 80, "gpus": [gpu]}]}
    site = site_config.parse(raw)
    conf = render.render(site, "slurm")["/etc/slurm/slurm.conf"].content
    head = next(line for line in conf.splitlines() if line.startswith("NodeName=head "))
    assert " MemSpecLimit=23706" in head  # a full node's measured reserve: 80 decimal GB is 76294 of slurm's 2^20-byte MB
    # the memory guard watches only the agent's own node (D44): a GPU node elsewhere is refused, and only on a unified site
    agent = importlib.import_module("components.agent")
    assert agent.refusals(site, hostname="head.lan") == []
    elsewhere = agent.refusals(site, hostname="other")
    assert len(elsewhere) == 1 and elsewhere[0].startswith("node head has GPUs on a unified-memory site but is not this machine")
    assert agent.refusals(site_config.parse({**raw, "unified_memory": False}), hostname="other") == []


def test_the_container_epilog_removes_only_the_jobs_containers_and_always_exits_0(tmp_path):
    """slurmd runs it as root with no PATH (`env -i`); exit 0 in every case, since a failing epilog drains the node."""
    calls, log = tmp_path / "calls", tmp_path / "log"
    good = "ab" * 32
    docker = tmp_path / "docker"
    docker.write_text(f'''#!/bin/sh
echo "$*" >> {calls}
case "$MODE:$1" in
hang:*) sleep 30 ;;
down:*) echo "Cannot connect to the Docker daemon" >&2; exit 1 ;;
none:ps) exit 0 ;;
rmfails:rm) echo "removal of container is already in progress" >&2; exit 1 ;;
*:ps) printf '%s\\nnot-an-id\\n{"c" * 63}\\n*\\n' {good}; echo "WARNING: * [a-f]*" >&2 ;;
esac
''')
    logger = tmp_path / "logger"
    logger.write_text(f'#!/bin/sh\nshift 3\necho "$*" >> {log}\n')  # drops `-t TAG --`
    for f in (docker, logger):
        f.chmod(0o755)
    script = tmp_path / "epilog.sh"
    script.write_text(render.job_containers_epilog())
    assert f"label={gpu_jobs.JOB_LABEL}=$job" in script.read_text()  # the one label name the Python side uses
    (tmp_path / ("f" * 64)).write_text("")  # a file whose name a glob of docker's warning would turn into an "id"

    def epilog(mode: str, job: str = "77", docker_path: Path = docker) -> list[str]:
        for f in (calls, log):
            f.unlink(missing_ok=True)
        env = {"SLURM_JOB_ID": job, "DOCKER": str(docker_path), "LOGGER": str(logger), "DOCKER_WAIT_S": "1", "MODE": mode}
        done = subprocess.run(["/usr/bin/env", "-i", *(f"{k}={v}" for k, v in env.items()), "/bin/sh", str(script)],
                              capture_output=True, text=True, timeout=20, check=False, cwd=tmp_path)
        assert done.returncode == 0, (mode, done.stderr)
        return log.read_text().splitlines() if log.exists() else []

    said = epilog("some")
    assert calls.read_text().splitlines() == ["ps -aq --no-trunc --filter label=slurm-job=77", f"rm -f {good}"]
    assert said == ["job 77: skipped 3 word(s) of docker output that are not container ids", f"job 77: removed container(s) {good}"]
    assert epilog("none") == ["job 77: no containers"]
    assert "ps --filter label=slurm-job=77' did not answer (exit 1)" in epilog("down")[0] and "rm -f" not in calls.read_text()
    assert "did not answer" in epilog("hang")[0]  # bounded: a hung daemon never holds the node COMPLETING
    assert epilog("rmfails")[-1].startswith(f"job 77: '{docker} rm -f {good}' failed (")  # names job, containers, command
    assert "not a job id" in epilog("some", job="7;rm -rf /")[0] and not calls.exists()
    missing = epilog("some", docker_path=tmp_path / "no-such-docker")
    socket_line = ("job 77: /var/run/docker.sock exists but no docker command was found: "
                   "its containers were not checked")
    assert not calls.exists() and missing in ([], [socket_line])
