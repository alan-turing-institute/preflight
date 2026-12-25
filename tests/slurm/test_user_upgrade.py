"""`install.py upgrade-slurm` in user mode: refusals change nothing, the backup is read back, the waiting jobs come out as
they went in, and a failure after the switch puts the old release and the backup back."""

from __future__ import annotations

import dataclasses
import subprocess
import sys
import tarfile
from datetime import datetime
from pathlib import Path

import pytest
import site_config

from test_user_mode_apply import RAW, SITE_FILE, done  # noqa: F401 - the fixture site and the result builder

ROOT = Path(__file__).resolve().parents[2]
INSTALL = str(ROOT / "slurm" / "install")
if INSTALL not in sys.path:
    sys.path.append(INSTALL)
import components
import components.slurm as slurm_component
import layouts
import user_build
import user_mode
import user_upgrade

OLD, NEW = "26.05.6", "26.11.1"
HEX64 = "a" * 64
NOW = datetime(2026, 12, 21, 12, 0, 0)
DUMP = "-- MariaDB dump\nINSERT INTO job_table VALUES (1);\n-- Dump completed on 2026-12-21 12:00:00\n"
#: (id, priority, dependency, reason): a held job, one that waits on another, a low-priority one and an ordinary one
QUEUE = {"101": ("0", "(null)", "JobHeldUser"), "102": ("4000", "afterok:101", "Dependency"), "103": ("1", "(null)", "Priority"),
         "104": ("4000", "(null)", "Resources")}


def site_for(tmp_path: Path, version: str) -> site_config.Site:
    raw = {**RAW, "slurm": {"version": version, "sha256": HEX64}, "user": {**RAW["user"], "home": str(tmp_path / "home")}}
    return site_config.parse(raw)


class Cluster:
    """A fake slurm: state lives in files under tmp_path (units, state folder) and in the fields; each systemctl call is
    recorded. `fail` names a unit whose start fails while the NEW release's unit file is installed."""

    def __init__(self, tmp_path: Path, **broken):
        self.old, self.new = site_for(tmp_path, OLD), site_for(tmp_path, NEW)
        self.layout = layouts.layout_for(self.new)
        self.old_layout = dataclasses.replace(self.layout, prefix=self.layout.root / OLD)
        self.queue, self.running = dict(QUEUE), []
        self.calls: list[list[str]] = []
        self.loaded: list[str] = []
        self.active = set(layouts.UNITS)
        self.partitions = {"gpu": "UP"}
        self.nodes = {"gpu-node-1": "idle"}
        self.fail: str | None = None
        self.dump = DUMP
        self.db_bound = True
        self.__dict__.update(broken)
        for folder in (self.layout.state_save, self.layout.etc, self.layout.unit_dir):
            folder.mkdir(parents=True, exist_ok=True)
        (self.layout.state_save / "job_state").write_text("jobs 101-104")
        user_mode.make_secrets(self.old_layout)
        for name, text in user_mode.unit_files(self.old_layout, self.old.user.dbd_port).items():
            (self.layout.unit_dir / name).write_text(text)
        self.layout.shell_env_file.parent.mkdir(parents=True, exist_ok=True)
        self.layout.shell_env_file.write_text("# env\n")
        (self.layout.etc / "slurm.conf").write_text("# the old settings\n")

    def version(self) -> str:
        found = user_upgrade.installed_prefix(self.layout)
        return found.name

    def start_what_can(self) -> None:
        """The scheduler's first pass: a job that waits for resources only starts on a node that is open."""
        for job in [j for j, (_, _, why) in self.queue.items() if why == "Resources"]:
            del self.queue[job]
            self.running.append((job, "alice"))

    def run(self, argv: list[str]) -> subprocess.CompletedProcess[str]:
        self.calls.append(argv)
        name = Path(argv[0]).name
        if argv[:2] == ["systemctl", "--user"]:
            verb, unit = argv[2], "".join(argv[3:4]).removesuffix(".service")
            if verb == "start" and unit == self.fail and self.version() == NEW:
                return done(returncode=1, stderr=f"Job for {unit}.service failed")
            if verb == "start":
                self.active.add(unit)
                if unit == "slurmdbd":
                    self.db_bound = False  # a slurmdbd just started has not bound its port yet
                if unit == "slurmctld":
                    self.partitions = dict.fromkeys(self.partitions, "UP")  # slurm.conf's state: a restart keeps drains, not partitions
                if unit == "slurmd" and "idle" in self.nodes.values() and "UP" in self.partitions.values():
                    self.start_what_can()
            if verb == "stop":
                self.active.discard(unit)
            if verb == "is-active":
                return done("active\n" if unit in self.active else "inactive\n", 0 if unit in self.active else 3)
            return done()
        if name == "sinfo" and "-N" in argv:
            return done("".join(f"{n} {s}\n" for n, s in self.nodes.items()))
        if name == "scontrol" and argv[2].startswith("NodeName="):
            self.nodes[argv[2].split("=")[1]] = {"DRAIN": "drained", "RESUME": "idle"}[argv[3].split("=")[1]]
            return done()
        if name == "sinfo":
            return done(f"slurm {self.version()}\n") if argv[1:] == ["-V"] else done(returncode=0 if "slurmctld" in self.active else 1)
        if name == "sacctmgr":
            up = "slurmdbd" in self.active or "foreground" in self.active
            self.db_bound = self.db_bound or up
            return done(returncode=0 if up else 1)
        if name == "sacct":
            if not self.db_bound:
                return done(returncode=1, stderr="sacct: error: Connection refused")
            return done("\n".join(self.queue) + "\n")
        if name == "scontrol" and argv[1:3] == ["show", "partition"]:
            return done("".join(f"PartitionName={n} AllowGroups=ALL State={s} Nodes=gpu-node-1\n" for n, s in self.partitions.items()))
        if name == "scontrol":
            self.partitions[argv[2].split("=")[1]] = argv[3].split("=")[1]
            return done()
        if name == "squeue":
            if "PENDING" in argv:
                return done("".join(f"{job}|{p}|{dep}|{why}\n" for job, (p, dep, why) in self.queue.items()))
            return done("".join(f"{job} {user} RUNNING sleep\n" for job, user in self.running))
        if argv[:2] == ["podman", "exec"] and "mariadb-dump" in argv[-1]:
            return done(self.dump)
        if argv[:2] == ["podman", "exec"]:
            return done()
        raise AssertionError(f"unexpected command {argv}")

    def run_input(self, argv: list[str], text: str) -> subprocess.CompletedProcess[str]:
        self.calls.append(argv)
        self.loaded.append(text)
        return done()

    def write(self, rendered: dict) -> None:
        for path, spec in rendered.items():
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            Path(path).write_text(spec.content)

    def stops(self) -> list[str]:
        return [c[3] for c in self.calls if c[:3] == ["systemctl", "--user", "stop"]]

    def starts(self) -> list[str]:
        return [c[3] for c in self.calls if c[:3] == ["systemctl", "--user", "start"]]


class Process:
    """The foreground slurmdbd: sacctmgr answers while it runs."""

    pid = 4242

    def __init__(self, machine: Cluster):
        self.machine = machine
        machine.active.add("foreground")

    def poll(self):
        return None

    def terminate(self):
        self.machine.active.discard("foreground")

    def wait(self):
        pass


@pytest.fixture
def cluster(tmp_path, monkeypatch):
    machine = Cluster(tmp_path)
    built = []
    monkeypatch.setattr(user_build, "build", lambda *a, **k: built.append(a))
    monkeypatch.setattr(components, "popen", lambda *a, **k: Process(machine))
    monkeypatch.setattr(slurm_component, "sleep", lambda s: None)
    monkeypatch.setenv("PATH", "/usr/bin")
    monkeypatch.setenv("SLURM_SACK_SOCKET", "")
    monkeypatch.setattr(slurm_component, "history_window", lambda now: ("a", "b"))
    components.set_runner(machine.run)
    machine.built = built
    yield machine
    components.set_runner(None)


def upgrade(machine: Cluster, tmp_path: Path) -> int:
    return user_upgrade.upgrade(machine.new, machine.write, backup_dir=tmp_path / "backups", run_input=machine.run_input, sleep=lambda s: None,
                                now=lambda: NOW)


def test_a_release_outside_slurms_window_is_refused_naming_the_step_to_take_first():
    assert user_upgrade.version_refusals((26, 5, 6), (26, 11, 1)) == []
    assert user_upgrade.version_refusals((25, 5, 9), (26, 11, 1)) == []  # 18 months: the window's edge
    (outside,) = user_upgrade.version_refusals((24, 5, 3), (26, 11, 1))
    assert "25.11" in outside and "26.11.1" in outside
    assert user_upgrade.version_refusals((26, 11, 1), (26, 11, 1)) and user_upgrade.version_refusals((26, 11, 2), (26, 11, 1))


def test_a_running_job_refuses_the_upgrade_naming_it_and_nothing_is_stopped_or_built(cluster, tmp_path, capsys):
    cluster.running = [("77", "alice")]
    assert upgrade(cluster, tmp_path) == site_config.UpgradeExit.REFUSED
    assert "77 alice RUNNING sleep" in capsys.readouterr().out
    assert cluster.stops() == [] and cluster.built == [] and not (tmp_path / "backups").exists()


def test_an_accounting_database_that_does_not_answer_refuses_the_upgrade_before_anything_is_built_or_stopped(cluster, tmp_path, capsys):
    cluster.active.discard("slurmdbd")
    assert upgrade(cluster, tmp_path) == site_config.UpgradeExit.REFUSED
    assert "accounting database does not answer" in capsys.readouterr().out
    assert cluster.stops() == [] and cluster.built == [] and not (tmp_path / "backups").exists()


def test_a_controller_that_never_answers_is_given_up_on_by_the_clock_not_by_counting_slow_attempts(monkeypatch):
    clock = iter(range(0, 10_000, 40))  # each failed `sinfo` takes 40 s to give up
    calls = []
    monkeypatch.setattr(slurm_component.time, "monotonic", lambda: next(clock))
    monkeypatch.setattr(components, "run", lambda argv: calls.append(argv) or done(returncode=1))
    with pytest.raises(SystemExit, match="did not succeed"):
        slurm_component.await_answers(["sinfo", "-h"])
    assert len(calls) <= slurm_component.ANSWER_WAIT_S // 40 + 2
    assert calls != []


def test_the_upgrade_backs_up_then_stops_in_order_converts_and_keeps_every_waiting_job(cluster, tmp_path, capsys):
    before = user_upgrade.waiting(cluster.run)
    assert before["101"].held and before["102"].dependency == "afterok:101" and before["103"].priority == "1"
    assert upgrade(cluster, tmp_path) == site_config.UpgradeExit.DONE
    assert cluster.stops() == ["slurmd", "slurmctld", "slurmdbd", "sackd"]  # SchedMD: the database daemon is the first to change
    assert cluster.starts() == ["sackd", "slurmdbd", "slurmctld", "slurmd"]
    assert cluster.version() == NEW and cluster.partitions == {"gpu": "UP"}
    assert cluster.nodes == {"gpu-node-1": "idle"} and cluster.running == []  # job 104 could start as slurmd came up: the drain kept it waiting
    (folder,) = (tmp_path / "backups").iterdir()
    assert oct(folder.stat().st_mode & 0o777) == "0o700" and user_upgrade.readable(folder) == []
    assert (folder / slurm_component.DB_DUMP).read_text() == DUMP
    with tarfile.open(folder / user_upgrade.UNITS_TAR) as units:  # the OLD release's units, byte for byte, for the way back
        assert any(OLD in units.extractfile(m).read().decode() for m in units.getmembers() if m.name.endswith("slurmctld.service"))
    assert "3 waiting" not in capsys.readouterr().out and user_upgrade.waiting(cluster.run) == before


def test_a_new_controller_that_will_not_start_puts_the_old_release_the_database_and_the_state_back(cluster, tmp_path, capsys):
    cluster.fail = "slurmctld"
    before = user_upgrade.waiting(cluster.run)
    (cluster.layout.state_save / "job_state").write_text("jobs 101-104")

    def damaged(argv):  # the new release's first start rewrites the state folder, as slurmctld does
        if argv[:4] == ["systemctl", "--user", "start", "slurmctld"] and cluster.version() == NEW:
            (cluster.layout.state_save / "job_state").write_text("written by the new release")
        return Cluster.run(cluster, argv)

    components.set_runner(damaged)
    assert upgrade(cluster, tmp_path) == site_config.UpgradeExit.FAILED_AFTER_CHANGE
    out = capsys.readouterr().out
    assert "UPGRADE FAILED" in out and f"RESTORED: slurm {OLD} runs again" in out and "4 waiting job(s) are as they were" in out
    assert cluster.version() == OLD  # the units are the old ones again
    assert (cluster.layout.state_save / "job_state").read_text() == "jobs 101-104"
    assert cluster.loaded == [DUMP] and cluster.partitions == {"gpu": "UP"} and cluster.nodes == {"gpu-node-1": "idle"}
    assert user_upgrade.waiting(cluster.run) == before


def test_a_waiting_job_that_changed_is_found_after_the_upgrade_and_reported_with_the_restore(cluster, tmp_path, capsys):
    after_upgrade = []

    def unheld(argv):  # the new release forgets a hold: the one change the comparison exists to catch
        done_ = Cluster.run(cluster, argv)
        if argv[:4] == ["systemctl", "--user", "start", "slurmd"] and cluster.version() == NEW and not after_upgrade:
            after_upgrade.append(1)
            cluster.queue["101"] = ("4000", "(null)", "Resources")
        return done_

    components.set_runner(unheld)
    assert upgrade(cluster, tmp_path) == site_config.UpgradeExit.FAILED_AFTER_CHANGE
    out = capsys.readouterr().out
    assert "job 101: waiting as" in out and "Going back to slurm" in out


def test_a_job_submitted_while_the_partitions_close_stops_the_upgrade_with_nothing_changed(cluster, tmp_path, capsys):
    real = cluster.run

    def submitted(argv):  # another user's job arrives just before the partition refuses new ones
        if Path(argv[0]).name == "scontrol" and argv[-1].endswith("INACTIVE"):
            cluster.queue["105"] = ("4000", "(null)", "Priority")
        return real(argv)

    components.set_runner(submitted)
    assert upgrade(cluster, tmp_path) == site_config.UpgradeExit.REFUSED
    assert cluster.stops() == [] and cluster.partitions == {"gpu": "UP"} and "105" in capsys.readouterr().out


def test_a_node_somebody_else_drained_stays_drained_after_the_upgrade(cluster, tmp_path):
    cluster.nodes = {"gpu-node-1": "drained", "gpu-node-2": "idle"}
    assert upgrade(cluster, tmp_path) == site_config.UpgradeExit.DONE
    assert cluster.nodes == {"gpu-node-1": "drained", "gpu-node-2": "idle"}


def test_a_backup_that_cannot_be_read_back_stops_the_upgrade_before_anything_is_changed(cluster, tmp_path, capsys):
    cluster.dump = "-- MariaDB dump\nINSERT INTO job_table VALUES (1);\n"  # cut short: no trailer
    assert upgrade(cluster, tmp_path) == site_config.UpgradeExit.REFUSED
    out = capsys.readouterr().out
    assert "does not end with '-- Dump completed'" in out and "Nothing was changed" in out
    assert cluster.version() == OLD and cluster.partitions == {"gpu": "UP"} and cluster.nodes == {"gpu-node-1": "idle"}
    assert cluster.starts() == slurm_component.DAEMONS and "slurmdbd" not in cluster.stops()  # the old release was started again as it was
