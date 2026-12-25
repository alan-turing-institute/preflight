"""User mode's refusals (each reports every failure together), the apply order, the smoke test and the CLI wiring."""

from __future__ import annotations

import importlib.util
import os
import pwd
import re
import socket
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest
import site_config

ROOT = Path(__file__).resolve().parents[2]
INSTALL = str(ROOT / "slurm" / "install")
if INSTALL not in sys.path:
    sys.path.append(INSTALL)
import components
import detect
import layouts
import user_build
import user_mode

spec = importlib.util.spec_from_file_location("gpujobs_install_cli", ROOT / "slurm" / "install" / "install.py")
cli = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cli)

SITE_FILE = Path(__file__).parent / "fixtures" / "user_mode" / "site_gpu01.toml"
RAW = tomllib.loads(SITE_FILE.read_text())
NODE = "gpu-node-1"
ACCOUNT = "slurm-user"
UID = 1009


def site_with(tmp_path: Path, **user) -> site_config.Site:
    return site_config.parse({**RAW, "user": {**RAW["user"], "home": str(tmp_path / "home"), **user}})


def done(stdout: str = "", returncode: int = 0, stderr: str = "") -> subprocess.CompletedProcess[str]:
    return subprocess.CompletedProcess([], returncode, stdout, stderr)


TOPO = ("\tGPU0\tGPU1\tGPU2\tGPU3\tCPU Affinity\tNUMA Affinity\n"
        + "".join(f"GPU{i}\t" + "\t".join("X" if j == i else "NV12" for j in range(4)) + "\t{cpus}\t0\n" for i in range(4)))


class Machine:
    """A fake machine: every probe answers like a healthy user-space host until a test breaks one thing."""

    def __init__(self, **broken):
        self.linger, self.manager_rc, self.podman = "Linger=yes", 0, "podman version 5.8.2"
        self.busy_ports: set[int] = set()
        self.active: set[str] = set()
        self.controllers, self.jobs, self.euid, self.host = "memory pids", "", UID, f"{NODE}.example.org"
        self.missing: set[str] = set()
        self.pull_rc, self.image_local = 0, False
        self.subids, self.getsubids_rc, self.group_exists = f"{ACCOUNT}:100000:65536\n", 1, True
        self.topo = TOPO.format(cpus="0-23,48-71")
        self.saved_cluster = ""  # the ClusterName an earlier slurm left in the state folder ("" = none)
        self.__dict__.update(broken)
        self.calls: list[list[str]] = []

    def run(self, argv: list[str]) -> subprocess.CompletedProcess[str]:
        self.calls.append(argv)
        if argv[:2] == ["loginctl", "show-user"]:
            return done(self.linger + "\n")
        if argv[:3] == ["systemctl", "--user", "show-environment"]:
            return done(returncode=self.manager_rc)
        if argv[:3] == ["systemctl", "--user", "is-active"]:
            return done(returncode=0 if argv[3] in self.active else 3)
        if argv[1:] == ["--version"]:
            return done(self.podman)
        command = [a for a in argv if a != "env" and "=" not in a]
        if Path(command[0]).name == "squeue":
            self.squeue_argv = argv
            return done(self.jobs)
        if argv[:3] == ["podman", "image", "exists"]:
            return done(returncode=0 if self.image_local else 1)
        if argv[:2] == ["podman", "pull"]:
            return done(returncode=self.pull_rc, stderr="Error: initializing source docker://mariadb: pinging container registry")
        if argv[0] == "getsubids":
            return done(returncode=self.getsubids_rc)
        if argv[:2] == ["getent", "group"]:
            return done(returncode=0 if self.group_exists else 2)
        if argv[:3] == ["nvidia-smi", "topo", "-m"]:
            return done(self.topo)
        return done()

    def probes(self) -> user_mode.Probes:
        return user_mode.Probes(
            euid=lambda: self.euid, run=self.run, which=lambda name: None if name in self.missing else f"/usr/bin/{name}",
            hostname=lambda: self.host, exists=lambda path: str(path) not in self.missing, writable=lambda path: True,
            port_free=lambda port: port not in self.busy_ports,
            read_text=lambda path: (self.subids if path.name in ("subuid", "subgid") else self.saved_cluster if path.name == "clustername"
                                    else self.controllers))


def layout_of(site, tmp_path=None):
    return layouts.layout_for(site, layouts.Account(ACCOUNT, UID, Path(site.user.home)))


def test_every_refusal_arrives_in_one_report(tmp_path):
    site = site_with(tmp_path)
    layout = layout_of(site)
    assert user_mode.preflight(site, layout, Machine().probes(), layout.account) == []
    again = Machine(saved_cluster=f"{site.cluster_name}|3707\n")  # slurmctld's file reads `ClusterName|number` (seen on the node)
    assert user_mode.preflight(site, layout, again.probes(), layout.account) == []
    sick = Machine(linger="Linger=no", podman="podman version 4.3.1", busy_ports={16817, 13306}, host="other.example.org",
                   jobs="12 R\n", controllers="pids", euid=0, missing={"/run/user/1009", "/dev/nvidia2"}, subids="other:100000:65536\n", group_exists=False,
                   saved_cluster="old-name|3707\n")
    problems = user_mode.preflight(site, layout, sick.probes(), layout.account, cgroup_conf="ConstrainCores=yes\nConstrainRAMSpace=yes\n")
    wanted = ["running as root", "node is 'gpu-node-1'", "linger is off", "does not exist: the account has no systemd user manager",
              "no quadlet generator", "port 16817 (slurmctld)", "port 13306 (the accounting database)", "cgroup controller(s) cpuset, memory",
              "GPU device /dev/nvidia2", "running job(s)", "no subordinate subuid or subgid range", "admin_group = ",
              "ran as cluster 'old-name'"]
    wanted[1] = "this machine is 'other' but the site file's node is 'gpu-node-1'"
    assert [next((i for i, p in enumerate(problems) if w in p), -1) >= 0 for w in wanted] == [True] * len(wanted), problems
    assert len(problems) == len(wanted)  # exactly these, none twice, none dropped
    wrong = Machine(topo=TOPO.format(cpus="24-47,72-95"))
    assert any("fast_cpus = '0-23,48-71' is not the cores of the GPUs' NUMA node: GPU0 is on 24-47,72-95" in p
               for p in user_mode.preflight(site, layout, wrong.probes(), layout.account))
    assert user_mode.gpu_cpu_affinity(Machine().topo) == dict.fromkeys(("GPU0", "GPU1", "GPU2", "GPU3"), "0-23,48-71")
    assert user_mode.preflight(site, layout, Machine(subids="", getsubids_rc=0).probes(), layout.account) == []  # a directory service gives them
    gone = Machine(missing={"podman"})
    assert any("no podman on this machine" in p for p in user_mode.preflight(site, layout, gone.probes(), layout.account))


def test_an_unreadable_file_is_a_failure_line_not_a_traceback_and_a_port_in_time_wait_is_free(tmp_path):
    assert user_mode.Probes().read_text(tmp_path) is None and user_mode.Probes().read_text(tmp_path / "absent") is None  # a directory: OSError
    (tmp_path / "controllers").write_text("memory pids")
    assert user_mode.Probes().read_text(tmp_path / "controllers") == "memory pids"
    server = socket.socket()
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)  # slurm's listeners set it (src/common/net.c); Linux then lets a probe that sets it bind
    server.bind(("0.0.0.0", 0))
    server.listen()
    port = server.getsockname()[1]
    client = socket.create_connection(("127.0.0.1", port))
    accepted, _ = server.accept()
    assert user_mode._bind_free(port) is False  # a live listener is in use
    accepted.close()  # the server closes first: its side stays in TIME_WAIT for about a minute
    client.close()
    server.close()
    assert user_mode._bind_free(port) is True


def test_the_running_job_probe_asks_this_installs_squeue_and_survives_a_machine_without_one(tmp_path, monkeypatch):
    """Review B1 (10 Dec): on a fresh machine squeue is on no PATH, and the probe raised FileNotFoundError, losing every
    refusal found before it. It must ask the install's own squeue with its credential socket, and a missing one is no jobs."""
    site = site_with(tmp_path)
    layout = layout_of(site)
    busy = Machine(jobs="12 R\n")
    assert any("running job(s)" in p for p in user_mode.preflight(site, layout, busy.probes(), layout.account))
    assert busy.squeue_argv[:3] == ["env", f"SLURM_SACK_SOCKET={layout.sack_socket}", str(layout.bin / "squeue")]
    monkeypatch.setenv("PATH", str(tmp_path / "empty"))
    real = Machine(linger="Linger=no")  # one refusal found before the squeue probe must still arrive
    probes = user_mode.Probes(**{**real.probes().__dict__, "run": lambda argv: components._real_run(argv)
                                 if "squeue" in " ".join(argv) else real.run(argv)})
    problems = user_mode.preflight(site, layout, probes, layout.account)
    assert any("linger is off" in p for p in problems) and not any("running job(s)" in p for p in problems), problems
    assert components._real_run([str(tmp_path / "absent")]).returncode == components.NOT_RUNNABLE


def test_an_account_other_than_the_sites_and_a_reapply_over_its_own_daemons(tmp_path):
    site = site_with(tmp_path)
    someone = layouts.Account("someone", 2000, Path(site.user.home))  # the site file names slurm-user
    assert any("run this as that account" in p for p in user_mode.preflight(site, layout_of(site), Machine().probes(), someone))
    ours = Machine(busy_ports={16817, 16818, 16819, 13306}, active={"slurmctld.service", "slurmd.service", "slurmdbd.service", "gpujobs-mariadb.service"})
    assert user_mode.preflight(site, layout_of(site), ours.probes(), layout_of(site).account) == []  # its own listeners are not a clash


def test_a_site_that_asks_for_munge_cgroups_or_other_components_is_refused_naming_each():
    raw = {**RAW, "constrain_devices": True, "job_swap_percent": 0, "metrics": {"mode": "local"}, "health_check": {"interval_s": 60},
           "fill_fast_cores": True, "pause_lower_levels": True, "say_where": "recommend",
           "storage": {"crossing": {"endpoint": "https://s.example.org", "bucket": "b", "key_file": "~/k"}},
           "outside": {"colab": {"kind": "colab", "repos_refused": []}},
           "user": {**RAW["user"], "auth": "munge", "container_runtime": "docker"},
           "nodes": [RAW["nodes"][0], {"name": "laptop", "cpus": 8, "real_memory_mb": 16000, "part_time": True, "address": "100.64.0.2"}]}
    problems = user_mode.site_refusals(site_config.parse(raw))
    for fragment in ('auth = "munge"', "constrain_devices = true", "job_swap_percent", 'container_runtime = "docker"', "part_time",
                     "[health_check]", "[metrics] mode = 'local'", "fill_fast_cores = true", "pause_lower_levels = true", "say_where", "[outside]", "[storage]"):
        assert any(fragment in p for p in problems), fragment
    assert user_mode.site_refusals(site_config.parse(RAW)) == []


def test_cgroup_controllers_follow_the_cgroup_settings():
    assert user_mode.cgroup_controllers_needed("CgroupPlugin=disabled\nConstrainCores=yes\n") == set()
    assert user_mode.cgroup_controllers_needed("CgroupPlugin=autodetect\nConstrainCores=yes\nConstrainRAMSpace=yes\nConstrainDevices=no\n") == {"cpuset", "memory"}


def test_apply_makes_secrets_once_builds_then_starts_the_units_in_order_with_accounting_between(tmp_path, monkeypatch):
    site = site_with(tmp_path)
    layout = layout_of(site)
    machine = Machine()
    built, written = [], []
    monkeypatch.setattr(user_build, "build", lambda *a, **k: built.append(a) or None)
    components.set_runner(machine.run)
    monkeypatch.setattr(components, "accounting_adds", lambda s, u: [["sacctmgr", "-i", "add", "user", u]])
    monkeypatch.setenv("PATH", "/usr/bin")
    try:
        assert user_mode.apply(site, written.append, run=machine.run, probes=machine.probes(), account=layout.account, sleep=lambda s: None) == 0
    finally:
        components.set_runner(None)
    assert len(built) == 1 and list(written[0]) and str(layout.shell_env_file) in written[0]
    key, password = layout.secrets["slurm.key"], layout.secrets["db.pass"]
    assert (key.stat().st_mode & 0o777, password.stat().st_mode & 0o777) == (0o600, 0o600) and key.stat().st_size == user_mode.KEY_BYTES
    assert re.fullmatch(r"[A-Za-z0-9]{32}", password.read_text())
    assert password.read_text() in written[0][str(layout.etc / "slurmdbd.conf")].content  # the generated password reaches the file
    first = password.read_text()
    user_mode.make_secrets(layout)
    assert password.read_text() == first  # never rewritten: the database was initialised with it
    order = [" ".join(c) for c in machine.calls if c[:2] == ["systemctl", "--user"] and c[2] in ("daemon-reload", "restart")]
    assert order == ["systemctl --user daemon-reload", "systemctl --user restart gpujobs-mariadb.service", "systemctl --user restart sackd",
                     "systemctl --user restart slurmdbd", "systemctl --user restart slurmctld", "systemctl --user restart slurmd"]
    pulled = [i for i, c in enumerate(machine.calls) if c == ["podman", "pull", "docker.io/library/mariadb:11"]]
    first_restart = next(i for i, c in enumerate(machine.calls) if c[:3] == ["systemctl", "--user", "restart"])
    assert len(pulled) == 1 and pulled[0] < first_restart  # the image is pulled before systemd's 90 s start limit applies
    sequence = [c[-1] if c[:3] == ["systemctl", "--user", "restart"] else c[0] for c in machine.calls]
    assert sequence.index("sacctmgr") > sequence.index("slurmdbd") and sequence.index("sacctmgr") < sequence.index("slurmctld")
    assert os.environ["SLURM_SACK_SOCKET"] == "/run/user/1009/slurm/sack.socket" and os.environ["PATH"].startswith(str(layout.bin))


def test_apply_refuses_before_touching_anything_and_a_failed_build_is_listed_whole(tmp_path, monkeypatch, capsys):
    site = site_with(tmp_path)
    layout = layout_of(site)
    sick = Machine(linger="Linger=no", busy_ports={16818})
    assert user_mode.apply(site, lambda files: pytest.fail("wrote"), run=sick.run, probes=sick.probes(), account=layout.account) == 1
    err = capsys.readouterr().err
    assert "linger is off" in err and "port 16818" in err and not layout.etc.exists()  # both reported, nothing created
    healthy = Machine()

    def refuse(*args, **kwargs):
        raise user_build.UserBuildRefused(["libjwt-devel is missing", "auth_slurm.so was not built"])

    monkeypatch.setattr(user_build, "build", refuse)
    assert user_mode.apply(site, lambda files: pytest.fail("wrote"), run=healthy.run, probes=healthy.probes(), account=layout.account) == 1
    assert "libjwt-devel is missing" in capsys.readouterr().err and not any(c[0] == "systemctl" and c[2] == "restart" for c in healthy.calls)
    monkeypatch.undo()  # a registry that does not answer stops the install before any unit is restarted, naming the pull
    monkeypatch.setenv("PATH", os.environ["PATH"])  # `apply` puts the new slurm in this process's environment: restored afterwards
    monkeypatch.setenv("SLURM_SACK_SOCKET", "")
    offline = Machine(pull_rc=125)
    monkeypatch.setattr(user_build, "build", lambda *a, **k: None)
    assert user_mode.apply(site, lambda files: None, run=offline.run, probes=offline.probes(), account=layout.account, sleep=lambda s: None) == 1
    assert "FAILED (125): podman pull docker.io/library/mariadb:11" in capsys.readouterr().err
    assert not any(c[:3] == ["systemctl", "--user", "restart"] for c in offline.calls)
    cached = Machine(pull_rc=125, image_local=True)  # a re-apply with the registry out of reach and the image already local
    assert user_mode.apply(site, lambda files: None, run=cached.run, probes=cached.probes(), account=layout.account, sleep=lambda s: None) == 0
    assert not any(c[:2] == ["podman", "pull"] for c in cached.calls)


def smoke_runner(*, running: int = 4, completed: int = 5, tres: str = "gres/gpu=1", registered_after: int = 0, scheduled_after: int = 0):
    ids = iter(range(11, 16))
    asked = {"sinfo": 0, "squeue": 0}
    submitted: list[list[str]] = []

    def run(argv):
        name = Path(argv[0]).name
        if name == "sinfo":  # the node reads `unk*` until slurmd has registered
            asked["sinfo"] += 1
            return done("idle\n" if asked["sinfo"] > registered_after else "unk*\n")
        if name == "sbatch":
            submitted.append(argv)
            return done(f"{next(ids)}\n")
        if name == "squeue":
            asked["squeue"] += "-o" in argv  # the scheduler needs a few seconds to start the jobs it can
            return done("PENDING\n" * 5 if asked["squeue"] <= scheduled_after else "RUNNING\n" * running + "PENDING\n") if "-o" in argv else done("")
        if name == "sacct":
            return done("COMPLETED  billing=1," + tres + "\n" * 1) if completed == 1 else done(("COMPLETED  " + tres + "\n") * completed)
        return done()

    run.submitted = submitted
    return run


def card_outputs(cards: list[str]):
    """What slurmd wrote for jobs 11..15: the line each smoke job echoed."""
    return lambda path: f"gpu-node-1 CUDA_VISIBLE_DEVICES={cards[int(path.stem) - 11]}\n"


def test_the_smoke_test_passes_a_healthy_node_and_reports_every_failure_of_a_sick_one(tmp_path):
    site = site_with(tmp_path)
    layout = layout_of(site)
    four_cards = card_outputs(["0", "1", "2", "3", "0"])  # the fifth job waited and took a card the first finished with
    healthy = smoke_runner(registered_after=2, scheduled_after=2)  # slurmd needs a few polls to register, the jobs a few to start: not failures
    naps = []
    assert user_mode.smoke(site, layout, healthy, naps.append, four_cards) == []
    assert [a[a.index("-J") + 1] for a in healthy.submitted] == [f"smoke{i}" for i in range(5)]  # the name is its own argument
    assert all(a[a.index("-o") + 1] == f"{layout.log}/smoke/%j.out" for a in healthy.submitted) and (layout.log / "smoke").is_dir()
    assert naps[:4] == [user_mode.POLL_S] * 4
    failures = user_mode.smoke(site, layout, smoke_runner(running=3, completed=4, tres="cpu=1"), lambda s: None, four_cards)
    assert [f.split(",")[0].split(" (")[0][:28] for f in failures] == [
        "expected 4 running and 1 pen", "sacct lists 4 COMPLETED of 5", "sacct does not record gres/g"]
    # the jobs ran but two of them were given the same card: every count above is right, the property cooperation needs is not
    shared = user_mode.smoke(site, layout, smoke_runner(), lambda s: None, card_outputs(["0", "0", "2", "3", "0"]))
    assert len(shared) == 1 and "saw 3 different CUDA_VISIBLE_DEVICES (0, 0, 2, 3, 0), not 4" in shared[0]
    # a node that never registers stops the smoke before it submits anything
    never = smoke_runner(registered_after=10_000)
    assert "the node is not idle" in user_mode.smoke(site, layout, never, lambda s: None, four_cards)[0] and not never.submitted


def test_the_cli_renders_checks_and_refuses_components_that_need_root(tmp_path, capsys):
    site = tmp_path / "site.toml"
    site.write_text(SITE_FILE.read_text().replace('home = "/home/slurm-user"', f'home = "{tmp_path / "home"}"'))
    out = tmp_path / "out"
    assert cli.main(["render", "--site", str(site), "--out", str(out)]) == 0
    rendered = sorted(p.name for p in out.rglob("*") if p.is_file())
    assert rendered == sorted(["slurm.sh", "core_kinds.xml", "gpujobs-mariadb.container", "sackd.service", "slurmctld.service", "slurmdbd.service",
                               "slurmd.service", "cgroup.conf", "gpujobs_containers.sh", "gres.conf", "mariadb.env", "slurm.conf", "slurmdbd.conf"])
    assert cli.main(["apply", "--site", str(site), "--component", "tools"]) == 1
    assert "install under /opt, /etc or /usr/local as root" in capsys.readouterr().err
    assert cli.main(["check", "--site", str(site), "--root", str(out)]) == 1  # nothing installed under that root: the copy of the site is missing
    assert "DIFFERS" in capsys.readouterr().out


def test_detect_drafts_user_mode_without_root_or_passwordless_sudo_and_the_draft_needs_its_slurm_pin():
    assert detect.probe_user_mode(lambda argv: None, euid=1000) is True
    assert detect.probe_user_mode(lambda argv: "", euid=1000) is False  # `sudo -n true` worked
    assert detect.probe_user_mode(lambda argv: None, euid=0) is False
    draft = detect.render(hostname=NODE, cpus=96, real_memory_mb=240000, gpus=detect.parse_gpus("0, GPU-0, NVIDIA A100, 40960 MiB"),
                          slurm_version="not found", os_name="AlmaLinux 9.8", user_mode=True, home="/home/slurm-user", account_group="gpu-team")
    assert 'mode = "user"' in draft and 'state_dir = "/home/slurm-user/slurm/gpujobs"' in draft and "constrain_devices = false" in draft
    assert 'admin_group = "gpu-team"' in draft  # an account cannot create gpujobs-admin: the urgent partition would admit no one
    assert 'admin_group = "gpujobs-admin"' in detect.render(hostname=NODE, cpus=4, real_memory_mb=1000, gpus=[], slurm_version="x", os_name="x", account_group="gpu-team")
    with pytest.raises(site_config.SiteError, match="add a \\[slurm\\] table"):
        site_config.parse(tomllib.loads(draft))
    pinned = draft.replace('# [slurm]\n# version = "26.05.6"\n# sha256 = ""', f'[slurm]\nversion = "26.05.6"\nsha256 = "{"0" * 64}"')
    assert site_config.parse(tomllib.loads(pinned)).mode is site_config.InstallMode.USER


CARDS = "0, GPU-aaa\n1, GPU-bbb\n2, GPU-ccc\n3, GPU-ddd\n"
COMPUTE = "111, GPU-aaa\n222, GPU-bbb\n"  # job A's process on card 0, job B's on card 1


def test_without_cgroup_fencing_a_job_looks_only_at_the_cards_it_holds():
    """Under device fencing nvidia-smi shows a job only its own cards; in user mode it shows every job's, so two jobs on
    two cards would each find the other's process on 'their' card and wait for it to leave."""
    import gpu_jobs
    import job_wrapper

    assert gpu_jobs.held_gpu_uuids({"CUDA_VISIBLE_DEVICES": "1,3"}, CARDS) == {"GPU-bbb", "GPU-ddd"}
    assert gpu_jobs.held_gpu_uuids({"CUDA_VISIBLE_DEVICES": "GPU-ccc"}, CARDS) == {"GPU-ccc"}  # by uuid too
    assert gpu_jobs.held_gpu_uuids({"CUDA_VISIBLE_DEVICES": ""}, CARDS) is None and gpu_jobs.held_gpu_uuids({}, CARDS) is None
    assert job_wrapper.foreign_gpu_processes({1}, COMPUTE) == [(111, "GPU-aaa"), (222, "GPU-bbb")]  # fenced: all are foreign
    assert job_wrapper.foreign_gpu_processes({1}, COMPUTE, held_uuids={"GPU-ccc"}) == []  # job C on card 2: free
    assert job_wrapper.foreign_gpu_processes({1}, COMPUTE, held_uuids={"GPU-bbb"}) == [(222, "GPU-bbb")]  # a process on its own card still counts


def test_resume_node_uses_no_sudo_for_the_account_that_is_slurms_own_user(monkeypatch, tmp_path):
    import gpu_jobs
    import resume

    calls = []
    monkeypatch.setattr(gpu_jobs, "run_slurm", lambda argv: calls.append(argv) or 0)
    monkeypatch.setattr(gpu_jobs, "node_state", lambda: "idle|")
    monkeypatch.setattr(gpu_jobs, "nodes", lambda: [NODE])
    monkeypatch.setattr("sys.argv", ["resume.py", "--node"])
    monkeypatch.setattr(gpu_jobs, "load_site", lambda: site_with(tmp_path))
    assert resume.main() == 0
    monkeypatch.setattr(gpu_jobs, "load_site", lambda: site_config.parse({k: v for k, v in RAW.items() if k not in ("mode", "user")}))
    assert resume.main() == 0
    assert [c[0] for c in calls] == ["scontrol", "sudo"]


def test_the_job_image_inventory_reports_missing_libraries_unreadable_files_and_files_never_checked_together(tmp_path):
    site = site_with(tmp_path)
    layout = layout_of(site)
    for rel in (*user_mode.build_deps.DAEMONS, *user_mode.build_deps.CLIENTS):
        (layout.prefix / rel).parent.mkdir(parents=True, exist_ok=True)
        (layout.prefix / rel).write_text("")
    (layout.prefix / user_mode.build_deps.PLUGIN_DIR).mkdir(parents=True)
    plugin = layout.prefix / user_mode.build_deps.PLUGIN_DIR / "serializer_json.so"
    plugin.write_text("")
    seen: list[list[str]] = []

    def run(argv):
        seen.append(argv)
        report = (f"FILE {plugin} 0\n\tlibjson-c.so.5 => not found\n"
                  f"FILE {layout.bin / 'squeue'} 1\nldd: {layout.bin / 'squeue'}: Permission denied\n"
                  f"FILE {layout.bin / 'sinfo'} 0\n\tlibc.so.6 => /lib/libc.so.6 (0x1)\n")
        return done(report)

    problems = user_mode.image_inventory(site, layout, "docker.io/library/ubuntu:24.04", run)
    command = " ".join(seen[0])
    assert "--userns=keep-id" in command and "label=disable" in command and f"-v {layout.prefix}:{layout.prefix}:ro" in command
    assert any("serializer_json.so needs libjson-c.so.5, which the image docker.io/library/ubuntu:24.04 does not have" in p for p in problems)
    assert any("squeue could not be inspected" in p and "Permission denied" in p for p in problems)
    assert any("sbatch was not inspected" in p for p in problems)  # a file the container never reported is a gap, not a pass
    assert not any("sinfo" in p for p in problems)
    failing = lambda argv: done("", 125, "Error: no such image")
    assert "could not run" in user_mode.image_inventory(site, layout, "nope", failing)[0]
    with pytest.raises(ValueError, match="rootless podman only"):
        layout.container_slurm_options(site_config.ContainerRuntime.DOCKER)


def test_check_names_an_unbuilt_slurm_and_loose_or_missing_secrets_and_renders_with_the_components_lines(tmp_path, capsys, monkeypatch):
    me = pwd.getpwuid(os.getuid())  # the check compares the owner of each file with the account that runs slurm
    site = tmp_path / "site.toml"
    site.write_text(SITE_FILE.read_text().replace('home = "/home/slurm-user"', f'home = "{tmp_path / "home"}"')
                    .replace('account = "slurm-user"', f'account = "{me.pw_name}"').replace("uid = 1009", f"uid = {me.pw_uid}"))
    layout = layouts.layout_for(site_config.load(site))
    monkeypatch.setattr(components, "slurm_conf_extra", lambda s: "# a line a component adds\n")
    out = tmp_path / "out"
    assert cli.main(["render", "--site", str(site), "--out", str(out)]) == 0
    etc = out / str(layout.etc).lstrip("/")
    (etc / "site.toml").write_text(site.read_text())
    (etc / "site.toml").chmod(0o644)
    (etc / "slurm.key").write_bytes(b"k" * 8)
    (etc / "slurm.key").chmod(0o644)  # readable by others: anyone holding the key acts as the account in slurm
    assert cli.main(["check", "--site", str(site), "--root", str(out)]) == 1
    printed = capsys.readouterr().out
    assert "slurm.key (mode 0644, want 0600)" in printed and "db.pass (missing" in printed
    assert f"MISSING  {layout.prefix} (slurm is not built" in printed and "ok       every daemon" not in printed
    assert "slurm.conf" not in printed  # the component's line is in what `check` renders, as it was in what `render` wrote
