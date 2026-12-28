"""outside/ssh_machine.py on this machine: real rsync and real processes, through a stand-in for ssh that runs the line here."""

from __future__ import annotations

import contextlib
import os
import shutil
import subprocess
import sys
import tarfile
import threading
import time
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import pytest
import remote
import site_config
import submit
from conftest import with_folders_from_here
from outside import arrivals as arrivals_module
from outside import environment, packed, ssh_machine, submission
from outside.arrivals import Arrivals
from outside.carried import landing, sent_whole
from outside.provider import (
    PROJECT,
    NotCopied,
    Phase,
    Refused,
    Status,
    Unreachable,
    Work,
)
from outside.ssh_machine import RUN_DIR, SELF_END_AFTER_S, SelfEnd, SshMachine
from outside.warden import Warden
from placement import hand_in

PLAIN = {"check": "", "until": time.time() + 600}

#: `ssh HOST words...`: the last words run in a shell, as sshd does. A file `down` beside it is a machine that is gone.
FAKE_SSH = '#!/bin/bash\n[ -e "$(dirname "$0")/down" ] && { echo "Connection refused" >&2; exit 255; }\nshift\nexec bash -c "$*"\n'


@pytest.fixture
def machine(tmp_path: Path) -> SshMachine:
    ssh = tmp_path / "bin" / "ssh"
    ssh.parent.mkdir()
    ssh.write_text(FAKE_SSH)
    ssh.chmod(0o755)
    there = remote.There("m", (str(ssh),), str(tmp_path / "there" / "data"))
    return SshMachine("gj-1", "T4", there, str(tmp_path / "there" / "p"), call_timeout_s=20, copy_timeout_s=20)


@pytest.fixture
def work(tmp_path: Path) -> Work:
    code, repo, store = tmp_path / "code", tmp_path / "repo", tmp_path / "store"
    (code / "src").mkdir(parents=True)
    (code / "src" / "lib.py").write_text("NAME = 'snapshot'\n")
    (repo / "in").mkdir(parents=True)
    (repo / "in" / "x").write_text("5")
    (store / "set").mkdir(parents=True)
    (store / "set" / "y").write_text("7")
    (code / "run.py").write_text(
        "import os, pathlib, sys\nsys.path.insert(0, 'src')\nimport lib\n"
        "out = pathlib.Path('out'); out.mkdir(exist_ok=True)\n"
        "before = (out / 'state').read_text() if (out / 'state').exists() else ''\n"
        "(out / 'state').write_text(before + lib.NAME + pathlib.Path('in/x').read_text()"
        " + pathlib.Path(os.environ['DATA'], 'set/y').read_text() + pathlib.Path('made').read_text())\n"
        "print('said', sys.argv[1]); sys.exit(int(sys.argv[2]))\n")
    return Work(id="n-1", project="p", site="c", command=(sys.executable, "run.py", "a b", "3"), accelerators=("T4",), code=code,
                files=("run.py", "src/lib.py"), roots=("src",), names=("lib",), python=("env", "PYTHONPATH=src", sys.executable),
                repo=repo, workdir=".", data=("in",), data_outside=((str(store), "set"),), data_env="DATA",
                fetch=(("out", str(repo / "out")),), setup="printf !\n> made printf '!'", resumes=True)


def wait(machine: SshMachine, *, seconds: float = 10) -> Status:
    until = time.monotonic() + seconds
    while (status := machine.poll()).phase is Phase.RUNNING and time.monotonic() < until:
        time.sleep(0.05)
    return status


def test_a_run_gets_code_data_and_setup_and_its_results_log_and_exit_come_home(
    machine: SshMachine, work: Work, monkeypatch: pytest.MonkeyPatch
) -> None:
    machine.start(work, **PLAIN)
    assert wait(machine) == Status(Phase.ENDED, 3)
    machine.fetch(work, ended=True)
    assert (work.repo / "out" / "state").read_text() == "snapshot57!"
    assert machine.log(0) == b"said a b\n" and machine.log(5) == b"a b\n"
    monkeypatch.setattr(ssh_machine, "LOG_BYTES", 4)
    assert machine.log(5) == b"a b\n"[:4] and machine.log(0) == b"said"  # a machine that is not ours cannot fill the memory here
    shutil.rmtree(machine.root)  # a second machine: it goes on from what came home
    machine.start(work, **PLAIN)
    wait(machine)
    machine.fetch(work, ended=True)
    assert (work.repo / "out" / "state").read_text() == "snapshot57!snapshot57!"


@pytest.mark.parametrize("code", [24, 23])
def test_only_a_file_that_vanished_while_results_are_sent_is_no_failure(machine: SshMachine, work: Work, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, code: int) -> None:
    rsync = tmp_path / "bin" / "rsync"
    rsync.write_text(f'#!/bin/sh\n{shutil.which("rsync")} "$@"; exit {code}\n')
    rsync.chmod(0o755)
    monkeypatch.setenv("PATH", f"{rsync.parent}:{os.environ['PATH']}")
    (work.repo / "out").mkdir()
    (work.repo / "out" / "state").write_text("earlier")
    with contextlib.nullcontext() if code == min(remote.SENT - {0}) else pytest.raises(NotCopied):
        machine._send_results(work)
    assert Path(machine.root, "out", "state").read_text() == "earlier"


def test_a_running_command_is_seen_stopped_with_its_children_and_only_whole_files_come_home(machine: SshMachine, work: Work) -> None:
    line = ("trap 'echo x > out/saved' TERM; mkdir -p out/d; echo old > out/old; exec 3> out/d/new; echo half >&3; echo a > out/d/closed; "
            "touch -d '-5 minutes' out/old out/d; touch out/ready; sleep 60 & sleep 60")  # an old folder may hold a new file
    work = replace(work, command=("bash", "-c", line))
    machine.start(work, **PLAIN)
    assert machine.poll() == Status(Phase.RUNNING)
    until = time.monotonic() + 5
    while not Path(machine.root, "out", "ready").exists() and time.monotonic() < until:
        time.sleep(0.05)
    machine.fetch(work, ended=False)
    home = {p.name: p.stat().st_mtime for p in (work.repo / "out").rglob("*") if p.is_file()}
    assert set(home) == {"old", "ready", "closed"}  # not the one it still has open
    assert home["closed"] == pytest.approx(Path(machine.root, "out", "d", "closed").stat().st_mtime, abs=1)
    assert not [p for p in Path(machine.root, RUN_DIR, "aside").rglob("*") if p.is_file()]  # nothing piles up there
    group = int(Path(machine.root, RUN_DIR, "pid").read_text())
    machine.stop(5)
    with pytest.raises(ProcessLookupError):
        os.killpg(group, 0)
    assert machine.poll().phase is Phase.ENDED
    machine.fetch(work, ended=True)
    assert {p.name for p in (work.repo / "out").rglob("*")} == {"old", "d", "new", "closed", "ready", "saved"}  # told to stop, it saved
    machine.start(replace(work, command=("bash", "-c", "trap '' TERM; echo ready; sleep 60")), **PLAIN)
    while machine.log(0) != b"ready\n" and time.monotonic() < until + 10:
        time.sleep(0.05)
    machine.stop(1)
    assert machine.poll().phase is Phase.ENDED  # it would not listen, so it was ended


def test_only_what_the_command_wrote_comes_home_and_a_copy_that_fails_says_why(machine: SshMachine, work: Work) -> None:
    out = work.repo / "out"
    out.mkdir()
    for name in ("other", "mine"):
        (out / name).write_text("sent")
    line = "touch -d 2020-01-01 a; cp -p a out/dated; echo newer > out/mine; mkdir out/x; echo 1 > out/x/y"
    machine.start(replace(work, command=("bash", "-c", line)), **PLAIN)
    wait(machine)
    (out / "other").write_text("newer here")
    machine.fetch(work, ended=True)
    assert {p.name: p.read_text() for p in out.iterdir() if p.is_file()} == {"other": "newer here", "mine": "newer\n", "dated": ""}
    Path(machine.root, "out", "x", "y").chmod(0)
    (out / "x" / "y").unlink()
    with pytest.raises(NotCopied, match="Permission denied"):
        machine.fetch(work, ended=True)
    shutil.rmtree(out)
    out.write_text("a file where the folder should be")
    with pytest.raises(NotCopied, match="cannot be made: Not a directory"):
        machine.fetch(work, ended=True)
    out.unlink()
    with pytest.raises(Refused, match="exit 124"):  # a set-up that hangs is ended there too
        replace(machine, copy_timeout_s=1).start(replace(work, setup="sleep 30"), **PLAIN)


def test_a_machine_cannot_plant_links_or_leave_the_result_folder(machine: SshMachine, work: Work, tmp_path: Path) -> None:
    secret = tmp_path / "secret"
    secret.write_text("mine")
    line = f"mkdir -p out/d; ln -s {secret} out/link; ln -s {tmp_path} out/dir; mkfifo out/pipe; echo x > out/d/ok; echo x > ../evil"
    machine.start(replace(work, command=("bash", "-c", line)), **PLAIN)
    wait(machine)
    machine.fetch(work, ended=True)
    assert sorted(str(p.relative_to(work.repo / "out")) for p in (work.repo / "out").rglob("*")) == ["d", "d/ok"]


def test_a_failed_setup_a_wrong_import_and_a_dead_machine_are_told_apart(machine: SshMachine, work: Work, tmp_path: Path) -> None:
    assert machine.poll() == Status(Phase.UNSTARTED)
    with pytest.raises(Refused, match="no-such-tool"):
        machine.start(replace(work, setup="no-such-tool"), **PLAIN)
    with pytest.raises(Refused, match="json -> "):  # a name of the project that the machine has a package for
        machine.start(replace(work, names=("lib", "json")), **PLAIN)
    assert machine.poll() == Status(Phase.UNSTARTED)  # neither started the command
    (tmp_path / "bin" / "down").touch()
    for ask in (machine.poll, lambda: machine.start(work, **PLAIN), lambda: machine.fetch(work, ended=True)):
        with pytest.raises(Unreachable):
            ask()


def test_the_environment_is_built_before_the_data_goes_and_nothing_starts_without_it(machine: SshMachine, work: Work, built_by: Callable[[str], str]) -> None:
    told = []
    with pytest.raises(Refused, match=r"could not be built there from uv.lock: no wheel"):
        machine.start(replace(work, setup="", environment=built_by("echo no wheel >&2; exit 2")), **PLAIN)
    assert not Path(machine.root, "in").exists()
    with pytest.raises(Refused, match="false"):
        replace(machine, out=told.append).start(replace(work, setup="", environment=built_by("exit 0"), check="false"), **PLAIN)
    assert len(told) == 1 and told[0].startswith("[outside] environment built there from uv.lock in ")


def test_code_that_cannot_load_there_is_refused_before_the_data_goes(machine: SshMachine, work: Work) -> None:
    wrong = replace(work, setup="", names=("not_sent",))
    with pytest.raises(Refused, match="not_sent -> not found"):
        machine.start(wrong, **PLAIN)
    assert not Path(machine.root, "in").exists()
    with pytest.raises(Refused, match="not_sent -> not found"):  # the set-up may bring the name, so it is asked after that
        machine.start(replace(wrong, setup="true"), **PLAIN)
    assert Path(machine.root, "in", "x").exists()


def test_the_wrong_machine_starts_nothing_and_a_command_is_ended_there_when_its_time_is_up(machine: SshMachine, work: Work) -> None:
    with pytest.raises(Refused, match="grep -q T4"):
        machine.start(work, check="echo K80 | grep -q T4", until=time.time() + 60)
    assert machine.poll() == Status(Phase.UNSTARTED)
    machine.start(replace(work, command=("sleep", "60")), check="true", until=time.time() + 3)
    assert machine.poll() == Status(Phase.RUNNING)
    assert wait(machine) == Status(Phase.ENDED, 124)
    with pytest.raises(Refused, match="took all the time"):
        machine.start(work, check="", until=time.time())


def test_a_paid_machine_is_ready_to_end_itself_before_any_work_and_stops_an_unused_one(
    machine: SshMachine, work: Work, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
) -> None:
    gone = tmp_path / "gone"
    with pytest.raises(Refused, match="exit 1"):  # it could not end itself: nothing is started there
        replace(machine, self_end=SelfEnd("false", f"touch {gone}", 60)).start(work, **PLAIN)
    assert machine.poll() == Status(Phase.UNSTARTED)
    quick = tmp_path / "warden.py"
    quick.write_text(ssh_machine.WARDEN.read_text().replace("LOOK_EVERY_S = 20", "LOOK_EVERY_S = 0.1")
                     .replace('== "rsync"', '== "none of ours"'))  # this machine has copies of other people's
    monkeypatch.setattr(ssh_machine, "WARDEN", quick)
    paid = replace(machine, self_end=SelfEnd("true", f"touch {gone}", 5, use="echo 0", idle_s=1))
    # every look starts one that is missing, the last look below too: without this each run left one behind for good
    request.addfinalizer(lambda: os.kill(int((Path(paid.root, RUN_DIR) / "warden.pid").read_text()), 9))
    paid.start(replace(work, command=("sleep", "60")), **PLAIN)
    first = int((there := Path(paid.root, RUN_DIR) / "warden.pid").read_text())
    os.kill(first, 9)  # as a `pkill python` of the command would
    assert paid.poll() == Status(Phase.RUNNING)
    assert int(there.read_text()) != first  # each look sees to it that one runs
    (long_ago := tmp_path / "long ago").mkdir()
    (long_ago / "started").touch()
    os.utime(long_ago / "started", (1000, 1000))
    told = Warden.of(Path(shutil.copy(there.parent / "warden.json", long_ago)))  # whenever it starts, the end counts from `started`
    assert told.ends_at - 1000 == pytest.approx(600 + SELF_END_AFTER_S, abs=60) and (told.copy_s, told.start_s, told.unseen_s) == (20, 20 + environment.BUILD_S + 4 * 20, 5)
    assert wait(paid) == Status(Phase.ENDED, 143, idle=True) and not gone.exists()
    until = time.monotonic() + 15
    while not gone.exists() and time.monotonic() < until:  # nobody looks in any more
        time.sleep(0.1)
    os.kill(int(there.read_text()), 9)
    assert gone.exists()
    (there.parent / "exit").write_text("")  # its disk was full when the code was to be written
    assert paid.poll() == Status(Phase.ENDED, None, idle=True)


def test_a_job_stopped_for_idleness_while_it_is_being_looked_at_is_not_taken_for_a_failed_one(machine: SshMachine) -> None:
    state = Path(machine.root, RUN_DIR)
    state.mkdir(parents=True)
    ended = subprocess.Popen(["true"])
    ended.wait()
    (state / "pid").write_text(str(ended.pid))  # gone, and its code not written yet: the look waits a second for it
    stop = threading.Timer(0.4, lambda: ((state / "idle").touch(), (state / "exit").write_text("143\n")))
    stop.start()
    assert machine.poll() == Status(Phase.ENDED, 143, idle=True)
    stop.join()


def test_a_machine_that_hangs_is_unreachable_within_the_limit(machine: SshMachine) -> None:
    def hang(argv: list[str], **kwargs: object) -> None:
        raise subprocess.TimeoutExpired(argv, kwargs["timeout"])

    with pytest.raises(Unreachable, match="did not answer in 20 s"):
        replace(machine, run=hang).poll()


def test_folders_from_outside_the_repository_go_there_and_come_home(machine: SshMachine, work: Work, tmp_path: Path) -> None:
    work = with_folders_from_here(work, tmp_path / "here")
    machine.start(work, **PLAIN)
    assert wait(machine).exit == 0
    machine.fetch(work, ended=True)
    assert (tmp_path / "here" / "far" / "writes" / "new").read_text() == "readearlier"


@pytest.mark.parametrize("python", ["~/there/bin/python3", "python3"])
def test_home_is_the_home_the_folders_came_from(machine: SshMachine, work: Work, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, python: str) -> None:
    login, home = tmp_path / "login", tmp_path / "home"
    (login / "there" / "bin").mkdir(parents=True)
    (login / "there" / "bin" / "python3").symlink_to(sys.executable)
    (home / "sets").mkdir(parents=True)
    (home / "sets" / "a").write_text("found")
    monkeypatch.setenv("HOME", str(login))  # the login's there
    line = "import pathlib; print(pathlib.Path('~/sets/a').expanduser().read_text())"
    words = submission.words_there(["env", "A=1", "/here/python", "-c", line], "/here/python -c 'import os; os.stat(os.path.expanduser(\"~/sets/a\"))'", python,
                                   home_there=f"{PROJECT}/{landing(home)}")
    machine.start(replace(work, command=words.command, python=words.python, check=words.check, carried=(sent_whole(home / "sets"),)), **PLAIN)
    assert wait(machine).exit == 0
    assert machine.log(0) == b"found\n"


@pytest.fixture
def checkout(tmp_path: Path) -> Path:
    """A repository whose `runs` is a link to another disk, with a program that copies its second argument to its first; `far` lies beside it."""
    repo, disk = tmp_path / "repo", tmp_path / "disk"
    for folder in (repo / "sub", disk / "one", disk / "tables", tmp_path / "far" / "mine"):
        folder.mkdir(parents=True)
    (repo / "runs").symlink_to(disk)
    (repo / "go.py").write_text("import sys\nfrom pathlib import Path\nout = Path(sys.argv[1]); out.parent.mkdir(parents=True, exist_ok=True); out.write_text(Path(sys.argv[2]).read_text())\n")
    (disk / "tables" / "t").write_text("7")
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    subprocess.run(["git", "-C", str(repo), "add", "go.py"], check=True)
    return repo


def sent_from(repo: Path, options: list[str], command: list[str], *, workdir: str = ".", job_class: str = "restart") -> Work:
    """The work a submission of that command makes, or its refusal."""
    arguments = submit.parser().parse_args(["--project", "p", "--what", "w", "--class", job_class, "--repo", str(repo), "--workdir", str(repo / workdir), *options, "--", "python", *command])
    arguments.command = arguments.command[1:]
    sent, known = hand_in._parcel(arguments)
    known.refuse_left(hand_in.words_to_find(arguments.command))
    words = submission.words_there(arguments.command, "", sys.executable, translate=known.translate, translate_word=known.word)
    return submission.work_of(arguments, "m", site_config.Outside(site_config.OutsideKind.COLAB, ()), sent, words, work_id="w", code=repo, kinds=("T4",), spend=None)


@pytest.mark.parametrize(("options", "command", "workdir", "home"), [
    (["--fetch-back", "runs/one", "--data", "runs/tables"], ["go.py", "runs/one/s", "runs/tables/t"], ".", "disk/one/s"),  # a link in the repository
    (["--fetch-back", "REPO/runs/one", "--data", "REPO/runs/tables"], ["go.py", "REPO/runs/one/s", "REPO/runs/tables/t"], ".", "disk/one/s"),
    (["--fetch-back", "BASE/disk/new", "--data", "runs/tables"], ["go.py", "runs/new/s", "BASE/disk/tables/t"], ".", "disk/new/s"),  # one folder under two names
    (["--fetch-back", "BASE/link/out", "--data", "runs/tables"], ["go.py", "out/s", "runs/tables/t"], ".", "repo/out/s"),  # by a link to the checkout
    (["--fetch-back", "latest", "--data", "runs/tables"], ["go.py", "exp/x/s", "runs/tables/t"], ".", "repo/exp/x/s"),  # a link that stays in the repository
    (["--fetch-back", "exp/x", "--data", "runs/tables"], ["go.py", "latest/s", "runs/tables/t"], ".", "repo/exp/x/s"),
    (["--fetch-back", "exp/x/new", "--data", "runs/tables"], ["go.py", "REPO/latest/new/s", "runs/tables/t"], ".", "repo/exp/x/new/s"),
    (["--fetch-back", "out/s", "--data", "runs/tables"], ["go.py", "out/s", "runs/tables/t"], ".", "repo/out/s"),  # the result is a file
    (["--fetch-back", "BASE/far/mine", "--data", "runs/tables"], ["../go.py", "../../far/mine/s", "../runs/tables/t"], "sub", "far/mine/s"),
])
def test_a_result_comes_home_by_whatever_name_the_job_has_for_it(
        machine: SshMachine, checkout: Path, tmp_path: Path, options: list[str], command: list[str], workdir: str, home: str) -> None:
    (tmp_path / "link").symlink_to(checkout)
    (checkout / "exp" / "x").mkdir(parents=True)
    (checkout / "latest").symlink_to("exp/x")
    if "exp/x" in options:
        (checkout / "latest" / "s").write_text("earlier")  # named in the command, it stands here
    options, command = ([word.replace("REPO", str(checkout)).replace("BASE", str(tmp_path)) for word in words] for words in (options, command))
    work = sent_from(checkout, options, command, workdir=workdir)
    machine.start(work, **PLAIN)
    assert wait(machine).exit == 0, machine.log(0)
    machine.fetch(work, ended=True)
    assert (tmp_path / home).read_text() == "7" and (checkout / "runs").is_symlink()


@pytest.mark.parametrize(("options", "command", "workdir", "why"), [
    (["--fetch-back", "BASE/far/mine"], ["go.py", "../far/other/s", "go.py"], ".", "far/other/s, not sent there"),  # it does not stand yet
    (["--fetch-back", "out"], ["../go.py", "out/s", "../go.py"], "sub", "Give the whole path"),  # the repository's `out`, or `sub/out`
    (["--fetch-back", "out", "--fetch-back", "out/deep"], ["go.py", "out/s", "go.py"], ".", "lies in --fetch-back out"),
    (["--fetch-back", "out"], ["go.py", "out/s", "~/notes"], ".", "repo/notes, not sent there"),
    (["--fetch-back", "BASE/disk/new"], ["go.py", "python go.py runs/new/s go.py"], ".", "runs/new/s: in a shell line or a list"),
    (["--fetch-back", "out"], ["../go.py", "python ../go.py out/s"], "sub", "Give the whole path"),
])
def test_what_would_be_lost_is_refused(checkout: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, options: list[str], command: list[str], workdir: str, why: str) -> None:
    monkeypatch.setenv("HOME", str(checkout))
    (checkout / "notes").write_text("")
    options, command = ([word.replace("BASE", str(tmp_path)) for word in words] for words in (options, command))
    with pytest.raises(Refused, match=why):
        sent_from(checkout, options, command, workdir=workdir)


def test_the_frozen_code_runs_and_all_that_is_new_comes_home(machine: SshMachine, work: Work, capsys: pytest.CaptureFixture[str]) -> None:
    """A data folder with today's version of the program; a folder renamed when it is complete; a row for a table that a `restart` job adds to; a link made there."""
    out = work.repo / "out"
    (out / "fit.tmp").mkdir(parents=True)
    (out / "fit.tmp" / "part1").write_text("1")
    (out / "table").write_text("job1\n")
    (work.repo / "in" / "run.py").write_text("raise SystemExit('edited since')\n")
    (work.code / "in").mkdir()
    (work.code / "in" / "run.py").write_text("print('frozen')\n")
    line = f"{sys.executable} in/run.py && echo 2 > out/fit.tmp/part2 && mv out/fit.tmp out/fit && echo job2 >> out/table && ln -s table out/last"
    work = replace(work, command=("sh", "-c", line), files=(*work.files, "in/run.py"), resumes=False)
    machine.start(work, **PLAIN)
    assert wait(machine).exit == 0 and machine.log(0) == b"frozen\n"
    machine.fetch(work, ended=True)
    assert {path.name for path in (out / "fit").iterdir()} == {"part1", "part2"} and (out / "table").read_text() == "job1\njob2\n"
    assert "links the job made there do not come home, only files do: out/last" in capsys.readouterr().out


def test_a_file_that_cannot_be_copied_keeps_no_other_away(machine: SshMachine, work: Work) -> None:
    work = replace(work, fetch=(*work.fetch, ("b", str(work.repo / "b"))))
    machine.start(replace(work, command=("sh", "-c", "mkdir -p out b; echo 1 > out/a; echo 1 > out/locked; echo 1 > out/z; chmod 0 out/locked; echo 1 > b/score")), **PLAIN)
    wait(machine)
    with pytest.raises(NotCopied):
        machine.fetch(work, ended=True)
    assert (work.repo / "b" / "score").exists()
    assert {path.name for path in (work.repo / "out").iterdir() if path.is_file()} == {"a", "z"}


def test_a_folder_that_became_a_file_or_the_reverse_keeps_nothing_else_away(machine: SshMachine, work: Work, tmp_path: Path) -> None:
    out, other = work.repo / "out", tmp_path / "b"
    other.mkdir()
    (out / "deep").mkdir(parents=True)
    work = replace(work, fetch=(("out", str(out)), ("b", str(other))), command=("sh", "-c", "rm -r out; echo all > out; echo 2 > b/score; echo 1 > b/summary"))
    machine.start(work, **PLAIN)
    wait(machine)
    (other / "summary").write_text("somebody's")
    machine.fetch(work, ended=True)
    beside = f".from-there/{work.id}"
    assert (other / "score").read_text() == "2\n" and (work.repo / beside / "out").read_text() == "all\n" and (out / "deep").is_dir()
    assert (other / beside / "summary").read_text() == "1\n"
    Path(machine.root, "b", "summary").unlink()
    Path(machine.root, "b", "summary").mkdir()
    Path(machine.root, "b", "summary", "score").write_text("3")
    machine.fetch(work, ended=True)
    assert (other / beside / "summary" / "score").read_text() == "3" and (other / "summary").read_text() == "somebody's"
    shutil.rmtree(Path(machine.root, "b", "summary"))
    Path(machine.root, "b", "summary").write_text("4")
    machine.fetch(work, ended=True)
    assert (other / beside / "summary").read_text() == "4"


def test_a_file_that_cannot_be_put_in_its_place_keeps_no_other_away(machine: SshMachine, work: Work, monkeypatch: pytest.MonkeyPatch) -> None:
    machine.start(replace(work, command=("sh", "-c", "mkdir -p out; echo 1 > out/a; echo 1 > out/z")), **PLAIN)
    wait(machine)
    real = os.replace

    def put(source: Path, target: Path) -> None:
        if Path(target).name == "a":
            raise PermissionError(1, "Operation not permitted")
        real(source, target)

    monkeypatch.setattr(arrivals_module.os, "replace", put)
    with pytest.raises(NotCopied, match="a: Operation not permitted"):
        machine.fetch(work, ended=True)
    assert (work.repo / "out" / "z").exists()


@pytest.mark.parametrize("killed", [False, True])
def test_a_row_that_another_job_adds_while_files_are_put_is_not_this_jobs(machine: SshMachine, work: Work, monkeypatch: pytest.MonkeyPatch, killed: bool) -> None:  # noqa: FBT001
    """`killed`: before the table's turn, with nothing written down after it."""
    table, real = work.repo / "out" / "a_table", os.replace
    table.parent.mkdir()
    table.write_text("job1\n")
    machine.start(replace(work, command=("sh", "-c", "echo job2 >> out/a_table; echo 1 > out/b; echo 1 > out/z")), **PLAIN)
    wait(machine)

    def put(source: Path, target: Path) -> None:
        if killed and Path(target) == table:
            monkeypatch.setattr(arrivals_module.gpu_jobs, "write_json", lambda *_: None)
            raise KeyboardInterrupt
        real(source, target)
        if Path(target).name == "b":
            table.write_text(table.read_text() + "job3\n")

    with monkeypatch.context() as patch:
        patch.setattr(arrivals_module.os, "replace", put)
        with contextlib.suppress(KeyboardInterrupt):
            machine.fetch(work, ended=True)
    if killed:
        monkeypatch.undo()
        table.write_text("job1\njob3\n")
    Path(machine.root, "out", "a_table").write_text("job1\njob2b\n")
    before = table.read_text()
    assert "job3" in before
    machine.fetch(work, ended=True)
    assert table.read_text() == before and (table.parent / Arrivals.of(work).beside / "a_table").read_text() == "job1\njob2b\n"


def test_a_copy_that_was_cut_and_a_row_added_during_one_leave_nothing_wrong(machine: SshMachine, work: Work, monkeypatch: pytest.MonkeyPatch) -> None:
    out = work.repo / "out"
    machine.start(replace(work, command=("sh", "-c", "mkdir -p out; echo 1 > out/score; echo job2 > out/table")), **PLAIN)
    wait(machine)
    arrivals, real = Arrivals.of(work), os.replace

    def cut(source: object, target: object) -> None:
        real(source, target)
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(arrivals_module.os, "replace", lambda source, target: cut(source, target) if str(target).endswith("score") else real(source, target))
        with pytest.raises(KeyboardInterrupt):
            machine.fetch(work, ended=True)
    Path(machine.root, "out", "score").write_text("22")
    Path(machine.root, "out", "table").write_text("job2 again\n")  # which of the two came home before the cut is chance

    def another_job(argv: list[str], **kwargs: object) -> object:
        done = subprocess.run(argv, **kwargs)
        if "--files-from=-" in argv:
            (out / "table").write_text("job3\n")
        return done

    replace(machine, run=another_job).fetch(work, ended=True)
    assert (out / "score").read_text() == "22" and (out / "table").read_text() == "job3\n"
    assert (out / ".from-there" / work.id / "table").read_text() == "job2 again\n" and out / "score" in arrivals.brought()


def test_what_others_changed_here_meanwhile_is_never_replaced(machine: SshMachine, work: Work, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out, elsewhere = work.repo / "out", tmp_path / "elsewhere"
    for folder in (out / "env", elsewhere):
        folder.mkdir(parents=True)
    (out / "env" / "pyvenv.cfg").touch()
    (out / "table").write_text("job1\n")
    (out / "mine").write_text("1")
    line = ("echo job2 >> out/table; echo 2 > out/mine; mkdir -p out/latest out/clone/.git/hooks out/env/bin; "
            "for f in latest/a clone/run.py clone/.git/hooks/pre-commit env/bin/python; do echo theirs > out/$f; done; mkdir out/note; echo 1 > out/note/x; echo 'gitdir: x' > out/.git; echo x > out/HEAD")
    work = replace(work, command=("bash", "-c", line), resumes=False, placed=True)  # one that never goes on, yet finds what it would find here
    machine.start(work, **PLAIN)
    wait(machine)
    (out / "clone" / ".git").mkdir(parents=True)
    (out / "latest").symlink_to(elsewhere)
    (out / "table").write_text("job1\njob3\n")
    (out / "note").write_text("a file here")
    for _ in range(2):  # the second time nothing is new
        machine.fetch(work, ended=True)
    beside = out / ".from-there" / work.id
    assert (out / "table").read_text() == "job1\njob3\n" and (beside / "table").read_text() == "job1\njob2\n"
    assert (out / "mine").read_text() == "2\n" and not list(elsewhere.iterdir()) and (out / "latest").is_symlink()
    assert {str(path.relative_to(beside)) for path in beside.rglob("*") if path.is_file()} == {"table", "latest/a", "clone/run.py", "env/bin/python", "note/x"}
    assert not (out / "clone" / "run.py").exists() and not (out / "clone" / ".git" / "hooks").exists() and not (out / "env" / "bin").exists()
    assert (said := capsys.readouterr().out).count("was changed here meanwhile") == 1 and str(beside) in said and "and 2 more" in said
    assert said.count("what lies in a .git there, or is called HEAD, is not taken (") == 1 and not (out / "HEAD").exists() and (out / "note").read_text() == "a file here"
    Path(machine.root, "out", "mine").write_text("3")
    machine.fetch(work, ended=True)
    assert (out / "mine").read_text() == "3"  # what this job brought it may bring again
    assert Arrivals.of(work).brought() == {out / "mine"}
    shutil.rmtree(machine.root)
    shutil.rmtree(out / "clone")
    (out / "latest").unlink()
    machine.start(work, **PLAIN)
    assert not Path(machine.root, "out", ".from-there").exists() and Path(machine.root, "out", "table").read_text().startswith("job1\njob3\n")


def test_a_file_written_outside_the_result_folders_is_named_before_the_machine_goes(machine: SshMachine, work: Work, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    work = with_folders_from_here(work, tmp_path / "here")
    far = f"{machine.root}/{landing(tmp_path / 'here' / 'far')}"
    line = f"mkdir -p src/__pycache__ 'my logs'; echo 1 > src/__pycache__/a.pyc; echo 1 > 'my logs/a'; echo 1 > {far}/other; echo 1 > {far}/writes/b; touch in/x"
    machine.start(replace(work, command=("sh", "-c", line)), **PLAIN)
    wait(machine)
    machine.fetch(work, ended=False)
    assert capsys.readouterr().out == ""
    machine.fetch(work, ended=True)
    assert f"stay on gj-1 and are lost with it: {landing(tmp_path / 'here' / 'far')}/other, my logs/a. Name" in capsys.readouterr().out


def test_a_result_that_is_one_file_goes_on_from_what_is_here(machine: SshMachine, work: Work, tmp_path: Path) -> None:
    table = work.repo / "table"
    table.write_text("leg1\n")
    work = replace(work, fetch=(("table", str(table)),), command=("sh", "-c", "echo leg2 >> table"))
    machine.start(work, **PLAIN)
    wait(machine)
    machine.fetch(work, ended=True)
    assert table.read_text() == "leg1\nleg2\n"
    packed.pack(work, tmp_path / "pack.tar")
    with tarfile.open(tmp_path / "pack.tar") as made:
        assert made.extractfile("project/table").read() == b"leg1\nleg2\n"


def test_results_that_became_unfit_after_the_hand_in_are_not_sent(machine: SshMachine, work: Work, tmp_path: Path) -> None:
    out = work.repo / "out"
    (out / "clone" / ".git").mkdir(parents=True)
    (out / "clone" / ".env").write_text("key")
    with pytest.raises(Refused, match="holds a checkout"):
        machine.start(work, **PLAIN)
    with pytest.raises(Refused, match="holds a checkout"):
        packed.pack(work, tmp_path / "pack.tar")
    assert not list(Path(machine.root).rglob(".env")) and not (tmp_path / "pack.tar").exists()


def test_what_the_job_has_deleted_goes_to_no_further_machine(machine: SshMachine, work: Work, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out, there = work.repo / "out", Path(machine.root, "out")
    out.mkdir()
    (out / "before").write_text("0")
    line = "touch out/ready; while [ ! -e out/stop ]; do sleep 0.05; done"
    machine.start(replace(work, command=("sh", "-c", line)), **PLAIN)
    for at, name in enumerate(("best[1].ckpt", "changed", "best[2].ckpt", "last")):
        (there / name).write_text(name)
        os.utime(there / name, (at, at))
    machine.fetch(work, ended=False)
    for name in ("best[1].ckpt", "changed", "before", "last"):  # nothing at home stands in for `last`
        (there / name).unlink()
    (out / "changed").write_text("by somebody here")
    machine.fetch(work, ended=False)
    assert (out / "best[1].ckpt").exists() and Arrivals.of(work).left_out(out) == ["best[1].ckpt"]
    (down := tmp_path / "bin" / "down").touch()
    with pytest.raises(Unreachable):
        machine.fetch(work, ended=False)
    down.unlink()
    (there / "stop").touch()
    wait(machine)
    shutil.rmtree(there)  # a folder that is gone says nothing of its files
    assert machine._missing(Arrivals.of(work), str(there), out) is None
    assert Arrivals.of(work).left_out(out) == ["best[1].ckpt"]
    shutil.rmtree(machine.root)
    machine.start(replace(work, command=("true",)), **PLAIN)
    wait(machine)
    machine.fetch(work, ended=True)  # the second machine never had it, and it is still not sent on
    assert {path.name for path in there.iterdir()} == {"before", "changed", "best[2].ckpt", "last", "ready"} and "that this job has deleted" in capsys.readouterr().out
    packed.pack(replace(work, id="n-2", site="elsewhere"), tmp_path / "pack.tar")  # the same job at another service
    with tarfile.open(tmp_path / "pack.tar") as made:
        names = {Path(name).name for name in made.getnames() if "/out/" in name}
    assert names == {"before", "changed", "best[2].ckpt", "last", "ready"}


def test_results_too_large_for_the_way_are_refused_when_another_try_would_not_do(machine: SshMachine, work: Work, monkeypatch: pytest.MonkeyPatch) -> None:
    (work.repo / "out" / ".from-there").mkdir(parents=True)
    (work.repo / "out" / ".from-there" / "aside").write_bytes(b"0" * 500_000)  # never sent, so not counted
    (work.repo / "out" / "big").write_bytes(b"0" * 100_000)
    there = Path(machine.root, "out", "part")

    def crosses(size: int) -> None:
        def slow(*_: object, **__: object) -> None:
            there.write_bytes(b"0" * size)
            raise ssh_machine.TookTooLong("took over")
        monkeypatch.setattr(SshMachine, "_rsync", slow)

    crosses(20_000)
    with pytest.raises(Unreachable):  # so little is tried again
        machine._send_results(work)
    there.unlink()
    monkeypatch.setattr(ssh_machine.gpu_jobs, "GB", 50_000)
    crosses(60_000)
    with pytest.raises(Unreachable):
        machine._send_results(work)
    with pytest.raises(Refused, match="too large for the way"):  # nothing more has crossed
        machine._send_results(work)
