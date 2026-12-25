"""A machine that fetches its own work (outside/pull.py, spool.py, outside_door.py, pull_worker.py, pull_run.py), all of it for real but ssh:
a stand-in hands the worker's words to the door, as sshd does for a key that is tied to it."""

from __future__ import annotations

import dataclasses
import io
import json
import os
import subprocess
import sys
import tarfile
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from types import SimpleNamespace

import machines
import outside_door
import pytest
import site_config
from outside import aside, kaggle_run, packed, pull, pull_run, pull_worker, spool
from outside.arrivals import Arrivals
from outside.provider import (
    NoMachine,
    NotCopied,
    Phase,
    Unreachable,
    Unreadable,
    Work,
)

RUN = "gj-7-0"
WAIT_S = 20


class Mac:
    """The other machine: its worker, called by the test instead of by its clock."""

    def __init__(self, home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        for name, path in {"HOME": home, "SELF": home / "worker.py", "RUNS": home / "runs", "OFF": home / "off", "KEY": home / "key"}.items():
            monkeypatch.setattr(pull_worker, name, path)
        home.mkdir()
        (home / "worker.py").write_bytes(outside_door.WORKER_TEXT.read_bytes())
        self.runs, self.battery = home / "runs", False
        monkeypatch.setattr(pull_worker, "on_battery", lambda: self.battery)
        self.worker = pull_worker.Worker({"host": "pool", "mains_only": True, "nice": 0})

    def look(self) -> bool:
        return self.worker.look()

    def restarted(self) -> None:
        """Whoever starts again knows nothing but its files."""
        self.worker = pull_worker.Worker(self.worker.settings)


@pytest.fixture
def mac(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Mac]:
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    machines.save("mac", '[outside.mac]\nkind = "pull"\nrepos_refused = []\nspend_required = false\naccelerators = [{name = "M2", runs = "mps", cores = 1, ram_gb = 1}]\n')
    ssh = tmp_path / "bin" / "ssh"
    ssh.parent.mkdir()
    ssh.write_text(f'#!/bin/sh\nfor SSH_ORIGINAL_COMMAND; do :; done\nexport SSH_ORIGINAL_COMMAND\nexec "{sys.executable}" "{outside_door.__file__}" mac\n')
    ssh.chmod(0o755)
    monkeypatch.setenv("PATH", f"{ssh.parent}:{os.environ['PATH']}")
    mac = Mac(tmp_path / "mac", monkeypatch)
    yield mac
    for run in mac.runs.glob("gj-*"):
        (run / "stop").write_text("0")


@pytest.fixture
def lender(mac: Mac) -> pull.Pull:
    return pull.Pull(spool.of("mac"), sync_every_s=1)


@pytest.fixture
def work(tmp_path: Path) -> Callable[..., Work]:
    def make(line: str, **more: object) -> Work:
        code = tmp_path / "code"
        code.mkdir(exist_ok=True)
        (code / "own.py").write_text("")
        return dataclasses.replace(
            Work(id="w", project="p", site="mac", command=("sh", "-c", line), accelerators=("M2",), code=code, files=("own.py",), roots=(".",), names=("own",),
                 python=(sys.executable,), repo=tmp_path, workdir=".", fetch=(("out", str(tmp_path / "home")),), resumes=True), **more)
    return make


def until(true: Callable[[], object], each: Callable[[], object] = lambda: None) -> None:
    ends = time.monotonic() + WAIT_S
    while not true():
        assert time.monotonic() < ends, "it did not come"
        each()
        time.sleep(0.1)


def begin(mac: Mac, lender: pull.Pull, work: Work) -> pull.PullRun:
    mac.look()  # so that it is known here
    run = lender.open(RUN, "M2")
    assert run.poll().phase is Phase.UNSTARTED
    run.start(work, check="", until=time.time() + 100)
    assert run.poll().phase is Phase.QUEUED and mac.look()
    return run


def test_a_job_from_the_pack_to_its_results_and_nothing_left_there(mac: Mac, lender: pull.Pull, work: Callable[..., Work], tmp_path: Path) -> None:
    home = tmp_path / "home"
    home.mkdir()
    (home / "step").write_text("1")
    run = begin(mac, lender, work("cat out/step; mkdir -p out/deep; echo 2 > out/deep/new; echo done; exit 3", setup="echo ready"))
    until(lambda: run.poll().phase is Phase.ENDED, mac.look)
    assert run.poll().exit == 3 and run.log(0).decode().split() == ["ready", "1done"]
    assert run.log(6) == b"1done\n"
    (home / "step").write_text("newer here")
    run.fetch(work(""), ended=True)
    assert (home / "deep" / "new").read_text() == "2\n" and (home / "step").read_text() == "newer here"  # what was sent does not come back
    assert not list((lender.spool / RUN).glob("results-*"))
    lender.close(RUN, "M2")
    until(lambda: not list(mac.runs.iterdir()), mac.look)
    assert lender.names() == [] and lender.attach(RUN, "M2") is None


def test_results_come_home_while_it_works_and_a_stop_is_heard(mac: Mac, lender: pull.Pull, work: Callable[..., Work], tmp_path: Path) -> None:
    line = "trap 'echo saved > out/last; exit 0' TERM; echo a > out/first; echo busy >&3; while :; do sleep 0.1; done"
    run = begin(mac, lender, work(f"mkdir -p out; exec 3> out/open; {line}"))
    home = tmp_path / "home"

    def fetch() -> None:
        mac.look()
        run.fetch(work(""), ended=False)

    until((home / "first").exists, fetch)
    (home / "first").unlink()
    ends = time.monotonic() + 2.5  # two more rounds
    while time.monotonic() < ends:
        fetch()
        time.sleep(0.2)
    assert not (home / "first").exists()  # it comes once, not with each round
    assert not (home / "open").exists() and run.poll().phase is Phase.RUNNING  # a file still being written is left for later
    with pytest.raises(Unreachable):
        run.fetch(work(""), ended=True)
    quick = dataclasses.replace(run, sleep=lambda _: mac.look())
    quick.stop(10)
    run.fetch(work(""), ended=True)
    assert (home / "last").read_text() == "saved\n" and (home / "open").read_text() == "busy\n"
    assert run.poll().why  # a later start of the job does not take the code of a stopped command for its own


def test_it_stands_still_on_battery_and_takes_nothing_new(mac: Mac, lender: pull.Pull, work: Callable[..., Work], tmp_path: Path) -> None:
    tick = tmp_path / "tick"
    run = begin(mac, lender, work(f"while :; do date +%s%N > {tick}; sleep 0.05; done"))
    until(tick.exists)
    mac.battery = True
    mac.look()

    def still() -> bool:
        before = tick.stat().st_mtime_ns
        time.sleep(0.4)
        return tick.stat().st_mtime_ns == before

    until(still)
    assert "battery" in run.poll().away and run.poll().phase is Phase.RUNNING and "battery" in lender.credit().note
    with pytest.raises(NoMachine, match="battery"):
        lender.open("gj-8-0", "M2")
    mac.battery = False
    mac.look()
    until(lambda: not still())
    assert not run.poll().away
    lender.close(RUN, "M2")
    until(lambda: not list(mac.runs.iterdir()), mac.look)
    assert still()  # the command went before its folder did
    run = lender.open("gj-7-1", "M2")
    run.start(work("true"), check="", until=time.time() + 100)
    mac.battery = True
    assert not mac.look() and run.poll().phase is Phase.QUEUED


def test_a_command_that_stands_still_hears_the_stop(mac: Mac, lender: pull.Pull, work: Callable[..., Work]) -> None:
    run = begin(mac, lender, work("trap 'echo heard; exit 0' TERM; echo ready; while :; do sleep 0.1; done"))
    until(lambda: b"ready" in run.log(0), mac.look)
    mac.battery = True
    mac.look()
    time.sleep(1.5)
    (lender.spool / RUN / spool.STOP).write_text("8")
    until(lambda: run.poll().phase is Phase.ENDED, mac.look)
    assert b"heard" in run.log(0)


def test_a_run_deleted_there_is_lost_here(mac: Mac, lender: pull.Pull, work: Callable[..., Work]) -> None:
    run = begin(mac, lender, work("sleep 1"))  # still at work at the look, however busy this machine is
    mac.look()
    until(lambda: (mac.runs / RUN / "outcome.json").exists())
    pull_worker.shutil.rmtree(mac.runs / RUN)
    assert not mac.look() and "no longer has the run" in run.poll().why


def test_a_call_that_hung_and_comes_late_changes_nothing(mac: Mac, lender: pull.Pull, work: Callable[..., Work]) -> None:
    run = begin(mac, lender, work("sleep 100"))
    before = json.loads((lender.spool / spool.WORKER).read_text())["said_at"]
    with pytest.raises(outside_door.No, match="later call"):
        outside_door.look(lender.spool, json.dumps({"at": before - 30, "root": "/x", "runs": []}).encode())
    assert run.poll().phase is Phase.RUNNING


def test_a_worker_that_starts_again_goes_on_and_a_run_that_vanished_is_lost(mac: Mac, lender: pull.Pull, work: Callable[..., Work]) -> None:
    nap = f"100.{os.getpid()}"  # another run of the tests has its own
    run = begin(mac, lender, work(f"echo one; sleep {nap}"))
    until(lambda: run.log(0), mac.look)
    mac.restarted()
    time.sleep(1.5)  # a round for results passes, and the command has made no folder for them yet: that is no trouble
    assert mac.look() and run.poll().phase is Phase.RUNNING and run.log(0) == b"one\n", run.log(0)  # not a second time
    until((mac.runs / RUN / "alive").exists)
    found = subprocess.run(["pkill", "-KILL", "-f", f"pull_run.py {mac.runs / RUN}"], check=False)  # as a restart of the machine does
    assert found.returncode == 0
    left = lambda: subprocess.run(["pgrep", "-f", f"echo one; [s]leep {nap}"], check=False, capture_output=True).stdout
    assert left()
    until(lambda: run.poll().phase is Phase.ENDED, mac.look)
    assert "restarted" in run.poll().why
    until(lambda: not left())  # what it had started does not work on beside the next one


def test_the_time_is_kept_there_and_what_cannot_run_is_refused(mac: Mac, lender: pull.Pull, work: Callable[..., Work]) -> None:
    run = begin(mac, lender, dataclasses.replace(work("true"), setup="echo no such thing; exit 4"))
    until(lambda: run.poll().phase is Phase.ENDED, mac.look)
    assert "--setup" in run.poll().refused and "no such thing" in run.poll().refused
    lender.close(RUN, "M2")
    until(lambda: not list(mac.runs.iterdir()), mac.look)
    run = lender.open("gj-7-1", "M2")
    run.start(work("sleep 100"), check="", until=time.time() + 1)
    mac.look()
    until(lambda: run.poll().phase is Phase.ENDED, mac.look)
    assert run.poll().time_up


def test_a_machine_that_sleeps_is_away_and_one_that_never_called_is_no_machine(mac: Mac, lender: pull.Pull, work: Callable[..., Work]) -> None:
    with pytest.raises(Unreadable, match="never called"):
        lender.credit()
    run = begin(mac, lender, work("sleep 100"))
    later = lambda: time.time() + spool.SILENT_S + 5
    assert dataclasses.replace(run, clock=later).poll().away.startswith("asleep") and not run.poll().away
    assert "asleep" in dataclasses.replace(lender, clock=later).credit().said


@pytest.mark.parametrize("words", ["", "sh -c id", "get ../../x", "get gj-7-1", f"put {RUN} ../x 1", f"put {RUN} work.bin 2", f"put {RUN} outcome.json 5", f"log {RUN} -1 2", f"log {RUN} 0 3", f"log {RUN} 0 1", f"put {RUN} outcome.json 1", "look; id"])
def test_the_key_opens_nothing_else(mac: Mac, lender: pull.Pull, words: str, monkeypatch: pytest.MonkeyPatch) -> None:
    mac.look()
    lender.open(RUN, "M2")
    before = sorted(lender.spool.rglob("*"))
    done = subprocess.run([sys.executable, outside_door.__file__, "mac"], env={**os.environ, "SSH_ORIGINAL_COMMAND": words}, input=b"{}", capture_output=True, check=False)
    assert done.returncode == 1 and not done.stdout and sorted(lender.spool.rglob("*")) == before


def test_the_worker_renews_itself_only_with_a_whole_text(mac: Mac, monkeypatch: pytest.MonkeyPatch) -> None:
    started: list[list[str]] = []
    monkeypatch.setattr(os, "execv", lambda _, argv: started.append(argv))
    mac.look()
    assert not started
    pull_worker.SELF.write_text("old")
    mac.look()
    assert started and pull_worker.SELF.read_bytes() == outside_door.WORKER_TEXT.read_bytes()
    pull_worker.SELF.write_text("old")
    monkeypatch.setattr(mac.worker, "call", lambda *_, **__: b"half")
    with pytest.raises(pull_worker.NoCall):
        mac.worker.renew("0" * 64)
    assert pull_worker.SELF.read_text() == "old"


def test_the_keys_line_is_put_in_once_and_taken_out_again(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    file = tmp_path / "ssh" / "keys"
    monkeypatch.setattr(outside_door, "KEY_FILE", file)
    outside_door.let_in("mac", "")
    assert not file.exists()
    file.parent.mkdir()
    file.write_text("ssh-ed25519 AAAA mine\n")
    for key in ("ssh-ed25519 BBBB a", "ssh-ed25519 CCCC b"):
        outside_door.let_in("mac", key)
    outside_door.let_in("mac2", "ssh-ed25519 DDDD c")
    lines = file.read_text().splitlines()
    assert len(lines) == 3 and lines[1].startswith('restrict,command="') and lines[1].endswith('outside_door.py mac" ssh-ed25519 CCCC b')
    outside_door.let_in("mac", "")
    assert [line.split()[-1] for line in file.read_text().splitlines()] == ["mine", "c"] and file.stat().st_mode & 0o777 == 0o600


def test_more_than_was_announced_is_not_written(mac: Mac, tmp_path: Path) -> None:
    mac.look()
    target = io.BytesIO()
    outside_door._copy(io.BytesIO(bytes(3 * outside_door.CHUNK)), target, spool.of("mac"), outside_door.CHUNK)
    assert target.tell() == outside_door.CHUNK


def test_work_the_machine_never_took_has_nothing_to_bring_home(mac: Mac, lender: pull.Pull, work: Callable[..., Work]) -> None:
    mac.look()
    run = lender.open(RUN, "M2")
    run.start(work("true"), check="", until=time.time() + 100)
    run.fetch(work(""), ended=True)  # a paused job then gives it up, instead of leaving it for the machine to take


def test_a_machine_taken_out_of_the_pool_is_not_answered(mac: Mac) -> None:
    mac.look()
    machines.path_of("mac").unlink()
    with pytest.raises(pull_worker.NoCall, match="no longer in the pool"):
        mac.look()


def test_a_key_opens_one_door_only(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(outside_door, "KEY_FILE", tmp_path / "keys")
    outside_door.let_in("old", "ssh-ed25519 AAAA a")
    outside_door.let_in("new", "ssh-ed25519 AAAA a")  # sshd would take the first line that has the key
    assert (tmp_path / "keys").read_text().count("AAAA") == 1 and "new" in (tmp_path / "keys").read_text()


def test_work_that_does_not_fit_there_is_refused_once(mac: Mac, lender: pull.Pull, work: Callable[..., Work], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pull_worker.shutil, "disk_usage", lambda _: SimpleNamespace(free=10))
    mac.look()
    run = lender.open(RUN, "M2")
    run.start(work("true"), check="", until=time.time() + 100)
    mac.look()
    assert "GB free" in run.poll().refused and not list(mac.runs.iterdir())


def test_work_given_up_while_it_was_on_its_way_never_starts(mac: Mac, lender: pull.Pull, work: Callable[..., Work], tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    mac.look()
    lender.open(RUN, "M2").start(work(f"touch {tmp_path}/ran"), check="", until=time.time() + 100)
    unpack = mac.worker.unpack
    monkeypatch.setattr(mac.worker, "unpack", lambda *given: (unpack(*given), lender.close(RUN, "M2")))
    assert not mac.look() and not list(mac.runs.iterdir()) and not (tmp_path / "ran").exists()


def test_results_nobody_unpacks_do_not_pile_up(mac: Mac, lender: pull.Pull, work: Callable[..., Work]) -> None:
    run = begin(mac, lender, work("mkdir -p out; trap 'exit 0' TERM; while :; do date +%N > out/new; mv out/new out/step; sleep 0.1; done"))
    here, there = lender.spool / RUN, mac.runs / RUN / "out"
    until(lambda: list(here.glob("results-*")), mac.look)
    until(lambda: list(there.glob("results-*")), mac.look)
    before = len(list(there.glob("results-*")))
    ends = time.monotonic() + 3
    while time.monotonic() < ends:
        mac.look()
        time.sleep(0.3)
    assert len(list(here.glob("results-*"))) == 1 and len(list(there.glob("results-*"))) == before
    (here / spool.STOP).write_text("5")
    until(lambda: run.poll().phase is Phase.ENDED, mac.look)
    assert not list(there.glob("results-*"))


def test_results_are_packed_one_by_one_where_all_at_once_do_not_fit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    folder = tmp_path / "run"
    (folder / "project" / "out").mkdir(parents=True)
    (folder / pull_run.OUT).mkdir()
    (folder / pull_run.PLAN).write_text(json.dumps({"limit_s": 9, "results": ["out"], "grace_s": 1}))
    for name in ("a", "b"):
        (folder / "project" / "out" / name).write_text(name)
    run, save, sent = pull_run.Run(folder), pull_run.save, []
    run.home = [{}]

    def small(base: Path, names: list[Path], target: Path) -> int:
        if len(names) > 1 or list((folder / pull_run.OUT).iterdir()):
            raise OSError(28, "No space left on device")
        return save(base, names, target)

    monkeypatch.setattr(pull_run, "save", small)
    monkeypatch.setattr(pull_run.time, "sleep", lambda _: [sent.append(path.name) or path.unlink() for path in (folder / pull_run.OUT).iterdir()])
    assert run._last() == "" and len(sent) == 1 and len(list((folder / pull_run.OUT).iterdir())) == 1


def test_a_folder_that_changes_while_it_is_listed_stops_nothing(tmp_path: Path) -> None:
    churn = "for i in range(4000):\n p = pathlib.Path(f'c{i}'); p.mkdir(); (p / 'x').write_text('x'); p.rename(f'd{i}'); shutil.rmtree(f'd{i}')"
    busy = subprocess.Popen([sys.executable, "-c", f"import pathlib, shutil\n{churn}"], cwd=tmp_path)
    while busy.poll() is None:
        kaggle_run.files(tmp_path)


@pytest.mark.parametrize("name", ["../new/x", "/tmp/never/x"])
def test_a_pack_that_names_a_file_elsewhere_is_not_unpacked(tmp_path: Path, name: str) -> None:
    pack, here = tmp_path / "pack.tar", tmp_path / "p" / "out"
    with tarfile.open(pack, "w") as made:
        for entry in ("ok", name):
            made.addfile(tarfile.TarInfo(entry))
    with pytest.raises(NotCopied, match="outside"):
        packed.bring(here, 1, lambda _: pack, Arrivals(tmp_path / "arrivals.json", "x"))
    assert not here.parent.exists() and not list(tmp_path.rglob("ok"))


def test_lsof_names_the_files_being_written(tmp_path: Path) -> None:
    for name in ("read", "written"):
        (tmp_path / name).write_text("x")
    with (tmp_path / "read").open(), (tmp_path / "written").open("a"):
        found = aside.told_by_lsof([str(tmp_path / name) for name in ("read", "written")])
    assert found == {aside.stamp((tmp_path / "written").stat())[:2]}


def test_the_search_for_an_environment_passes_over_what_does_not_answer(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Seen on the first Mac: a cloud drive that was offline ended the installer with "Operation timed out"."""
    for place in ("", "dev/one", "dev/a/b", "dev/a/b/too-deep", "drive", "Documents", ".hidden"):
        python = tmp_path / "home" / place / pull_worker.ENVIRONMENT
        python.parent.mkdir(parents=True)
        python.touch()
    (tmp_path / "home/a-link").symlink_to(tmp_path / "home/dev")
    listed = os.scandir

    def scandir(folder: Path) -> object:
        if folder.name in {"drive", "one"}:
            raise TimeoutError(60, "Operation timed out")
        return listed(folder)

    monkeypatch.setattr(pull_worker.Path, "home", lambda: tmp_path / "home")
    monkeypatch.setattr(pull_worker, "APART", frozenset({"Documents"}))
    monkeypatch.setattr(pull_worker.os, "scandir", scandir)
    found = [str(Path(python).relative_to(tmp_path / "home")) for python in pull_worker.environments()]
    assert found == [".venv/bin/python", "drive/.venv/bin/python", "dev/one/.venv/bin/python", "dev/a/b/.venv/bin/python"]
    monkeypatch.setattr(pull_worker, "SEARCH_S", -1)
    assert pull_worker.environments() == []


def test_what_runs_there_needs_only_pythons_own_library() -> None:
    old = Path.home() / ".local/share/uv/python/cpython-3.9-linux-aarch64-gnu/bin/python3.9"
    python = str(old) if old.exists() else sys.executable
    folder = Path(pull_run.__file__).parent
    for name in ("pull_worker", "pull_run"):
        done = subprocess.run([python, "-S", "-c", f"import {name}"], cwd=folder, capture_output=True, text=True, check=False)
        assert done.returncode == 0, done.stderr
    assert json.dumps(pull_worker.facts())


@pytest.mark.skipif(sys.platform != "linux", reason="reads what Linux says of the machine")
def test_a_linux_machine_offers_its_intel_gpu_and_stands_still_on_battery(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    python = tmp_path / "python"
    python.write_text('#!/bin/sh\necho "$GPU"\n')
    python.chmod(0o755)
    monkeypatch.setattr(pull_worker, "torch_python", lambda: str(python))
    monkeypatch.setenv("GPU", "Intel(R) Arc(TM) Graphics")
    said = pull_worker.facts()
    assert (said["name"], said["runs"]) == ("IntelArc", site_config.Runs.XPU)
    monkeypatch.setenv("GPU", "")
    assert pull_worker.facts()["runs"] == site_config.Runs.CPU
    monkeypatch.setattr(pull_worker, "POWER", tmp_path / "power")
    assert not pull_worker.on_battery()  # not told
    for name, kind, online in (("BAT0", "Battery", None), ("AC0", "Mains", "0"), ("AC1", "Mains", "0")):
        (tmp_path / "power" / name).mkdir(parents=True)
        (tmp_path / "power" / name / "type").write_text(kind)
        if online:
            (tmp_path / "power" / name / "online").write_text(online)
    assert pull_worker.on_battery()
    (tmp_path / "power" / "AC1" / "online").write_text("1\n")
    assert not pull_worker.on_battery()
