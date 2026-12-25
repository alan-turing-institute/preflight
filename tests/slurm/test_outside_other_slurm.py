"""outside/other_slurm.py on this machine: real rsync and processes, a stand-in for ssh that runs the line here, and one for that slurm."""

from __future__ import annotations

import contextlib
import os
import shutil
import signal
import sys
import time
from collections.abc import Callable, Iterator
from dataclasses import replace
from pathlib import Path

import pytest
import site_config
from conftest import with_folders_from_here
from outside import carried, lenders, other_slurm
from outside.driver import Driver
from outside.other_slurm import OtherSlurm, SlurmRun
from outside.provider import (
    NoMachine,
    NotCopied,
    Phase,
    Refused,
    Status,
    Unreachable,
    Unreadable,
    Work,
)
from test_outside_driver import Slurm

NAME = "gj-50-0"
#: `ssh OPTIONS HOST WORDS...`: the words run as one line in a shell, from the login's home.
SSH = '#!/bin/bash\n[ -e "$HOME/down" ] && { echo refused >&2; exit 255; }\nwhile [ "$1" = -o ]; do shift 2; done; shift; cd "$HOME"; exec bash -c "$*"\n'
#: That slurm: `queue/N` holds a job's name and state. A job starts at once unless `full` is there, and leaves the queue when it ends.
SUBMIT = """#!/bin/bash
[ "$SITE_READY" = yes ] || { echo "no slurm on the path" >&2; exit 1; }
[ "$1" = --help ] && { [ -e "$HOME/older" ] || echo "  --local-reason TEXT"; exit; }
[ -e "$HOME/refuses" ] && { echo "slurm does not answer" >&2; exit 1; }
printf '%s\\n' "$*" >> "$HOME/asked"
while [ "$1" != -- ]; do [ "$1" = --name ] && name=$2; shift; done; shift
n=$(( $(ls "$HOME/queue" | wc -l) + 71 )); echo "p:resume:$name PENDING" > "$HOME/queue/$n"
[ -e "$HOME/full" ] || { echo "p:resume:$name RUNNING" > "$HOME/queue/$n"; 
  ( setsid "$@" & echo $! > "$HOME/groups/$n"; wait; rm -f "$HOME/queue/$n" ) > /dev/null 2>&1 & }
[ -e "$HOME/cut" ] && { rm "$HOME/cut"; exit 255; }
echo "[submit] room: some"; echo $n
"""
SQUEUE = """#!/bin/bash
[ "$SITE_READY" = yes ] && [ ! -e "$HOME/slurm-down" ] || exit 1
for f in "$HOME"/queue/*; do [ -e "$f" ] || continue; read -r name state < "$f"
  case "$*" in *%j*) echo "$(basename "$f") $name";; *%T*) echo "$(basename "$f") $state";; *) basename "$f";; esac; done
"""
SCANCEL = """#!/bin/bash
[ "$SITE_READY" = yes ] || exit 1
echo "$1" >> "$HOME/cancelled"; rm "$HOME/queue/$1"; [ ! -e "$HOME/groups/$1" ] || kill -TERM -- "-$(cat "$HOME/groups/$1")"
"""


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """The login's home there."""
    there, programs = tmp_path / "home", tmp_path / "bin"
    for folder in ("queue", "groups"):
        (there / folder).mkdir(parents=True)
    programs.mkdir()
    for name, text in (("ssh", SSH), ("their-submit", SUBMIT), ("squeue", SQUEUE), ("scancel", SCANCEL)):
        (programs / name).write_text(text)
        (programs / name).chmod(0o755)
    monkeypatch.setenv("PATH", f"{programs}:{os.environ['PATH']}")
    monkeypatch.setenv("HOME", str(there))
    monkeypatch.delenv("XDG_RUNTIME_DIR", raising=False)
    yield there
    for group in (there / "groups").iterdir():  # nothing a test starts outlives it
        with contextlib.suppress(ProcessLookupError):
            os.killpg(int(group.read_text()), signal.SIGKILL)


@pytest.fixture
def lender(home: Path) -> OtherSlurm:
    site = site_config.Remote("box", "sync", submit_command="their-submit", setup="export SITE_READY=yes; false", data_root=str(home / "sets"))
    return OtherSlurm(site, "spark-me")


@pytest.fixture
def work(tmp_path: Path) -> Callable[..., Work]:
    code, repo = tmp_path / "code", tmp_path / "repo"
    code.mkdir()
    (repo / "in").mkdir(parents=True)
    (repo / "in" / "x").write_text("5")
    (code / "run.py").write_text(
        "import pathlib, sys\nout = pathlib.Path('out'); out.mkdir(exist_ok=True)\n"
        "before = (out / 'state').read_text() if (out / 'state').exists() else ''\n"
        "(out / 'state').write_text(before + pathlib.Path('in/x').read_text()); print('said', sys.argv[1]); sys.exit(int(sys.argv[2]))\n")

    def made(*command: str) -> Work:
        return Work(id="n-1", project="p", site="box", command=command or (sys.executable, "run.py", "a b", "3"), accelerators=("gpu",), code=code,
                    files=("run.py",), roots=(".",), names=("run",), python=(sys.executable,), repo=repo, workdir=".", data=("in",),
                    fetch=(("out", str(repo / "out")),), resumes=True, asks=("--project", "p", "--gpus", "1"))

    return made


def started(lender: OtherSlurm, work: Work) -> SlurmRun:
    run = lender.open(NAME, "gpu")
    assert run.poll() == Status(Phase.UNSTARTED)
    run.start(work, check="", until=0)
    return run


def ended(run: SlurmRun) -> Status:
    until = time.monotonic() + 10
    while (status := run.poll()).phase is not Phase.ENDED and time.monotonic() < until:
        time.sleep(0.05)
    return status


def test_a_run_is_one_job_there_and_its_results_log_and_code_come_home(lender: OtherSlurm, home: Path, work: Callable[..., Work]) -> None:
    run = started(lender, work())
    assert ended(run) == Status(Phase.ENDED, 3)
    run.fetch(work(), ended=True)
    assert (work().repo / "out" / "state").read_text() == "5" and run.log(0) == b"said a b\n"
    assert f"--local-reason=chosen-by-its-user --project p --gpus 1 --name {NAME}.spark-me -- sh -c " in (home / "asked").read_text()
    lender.close(NAME, "gpu")
    assert lender.names() == [] and lender.attach(NAME, "gpu") is None
    (home / "sync").rename(home / "away")  # the disk there is not mounted: nothing is known of any run
    with pytest.raises(Unreadable):
        lender.attach(NAME, "gpu")
    (home / "away").rename(home / "sync")
    assert (home / "sync" / "p" / "in" / "x").read_text() == "5"  # the data stays for the next run, which goes on from what came home
    (home / "older").touch()  # its tools know no such option
    again = started(lender, work())
    ended(again)
    again.fetch(work(), ended=True)
    assert (work().repo / "out" / "state").read_text() == "55"
    assert (home / "asked").read_text().splitlines()[-1].startswith("--project p ")


def test_nothing_waits_in_somebody_elses_queue(lender: OtherSlurm, home: Path, work: Callable[..., Work], monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(NoMachine, match="all in use"):
        replace(lender, busy={"gpu": "all in use"}.get).open(NAME, "gpu")
    assert lender.names() == []
    (home / "full").touch()
    monkeypatch.setattr(other_slurm, "LOOK_S", 0.01)
    monkeypatch.setattr(other_slurm, "START_WITHIN_S", 0.1)
    looks = iter([Unreachable("one look without an answer")])
    real = SlurmRun.poll

    def poll(run: SlurmRun) -> Status:
        if (run._state and Path(run._state, "job").exists()) and (missed := next(looks, None)):
            raise missed
        return real(run)

    monkeypatch.setattr(SlurmRun, "poll", poll)
    with pytest.raises(NoMachine, match="taken back"):
        started(lender, work())
    assert lender.attach(NAME, "gpu").poll().phase is Phase.QUEUED
    lender.close(NAME, "gpu")
    assert not list((home / "queue").iterdir()) and lender.names() == []


def test_a_run_handed_in_is_not_handed_in_again_when_the_answer_was_lost(lender: OtherSlurm, home: Path, work: Callable[..., Work]) -> None:
    (home / "cut").touch()
    long = work("sh", "-c", "sleep 61")
    run = lender.open(NAME, "gpu")
    with pytest.raises(Unreachable):
        run.start(long, check="", until=0)
    run.start(long, check="", until=0)
    assert len(list((home / "queue").iterdir())) == 1 and run.poll() == Status(Phase.RUNNING)
    run.stop(1)
    assert (home / "cancelled").read_text() == "71\n"
    assert run.poll().phase is Phase.ENDED


def test_a_run_whose_answer_was_lost_is_cancelled_with_its_folder_and_nobody_elses_is(lender: OtherSlurm, home: Path, work: Callable[..., Work]) -> None:
    (home / "queue" / "70").write_text(f"other_project:resume:{NAME}.laptop-me RUNNING")  # another installation's, by the same login
    (home / "cut").touch()
    run = lender.open(NAME, "gpu")
    with pytest.raises(Unreachable):
        run.start(work("sh", "-c", "sleep 61"), check="", until=0)
    lender.close(NAME, "gpu")
    assert [path.name for path in (home / "queue").iterdir()] == ["70"] and (home / "cancelled").read_text() == "72\n" and not lender.names()


def test_a_second_try_takes_data_that_changed_here_in_between(lender: OtherSlurm, work: Callable[..., Work]) -> None:
    run = lender.open(NAME, "gpu")
    run._send_data(work())
    changed = work().repo / "in" / "x"
    changed.write_text("66")
    run._send_data(work())
    assert (Path(run.root) / "in" / "x").read_text() == "66"


def test_a_run_does_not_find_what_was_deleted_here_since_the_last(lender: OtherSlurm, work: Callable[..., Work], tmp_path: Path) -> None:
    far = tmp_path / "far"
    for folder in (work().repo / "in", far):
        (folder / "old").mkdir(parents=True, exist_ok=True)
        (folder / "old" / "bad").write_text("")
        (folder / "good").write_text("")
        (folder / "link").symlink_to("good")
        (folder / "empty").mkdir()
    sent = replace(work(), carried=(carried.sent_whole(far),))
    lender.open(NAME, "gpu")._send_data(sent)
    for folder in (work().repo / "in", far):
        shutil.rmtree(folder / "old")
        (folder / "link").unlink()
    run = lender.open("gj-51-0", "gpu")
    run._send_data(sent)
    for folder, kept in ((Path(run.root, "in"), {"x", "good", "empty"}), (Path(run.root, carried.landing(far)), {"good", "empty"})):
        assert {str(path.relative_to(folder)) for path in folder.rglob("*")} == kept


def test_a_job_that_is_gone_there_and_a_slurm_that_does_not_answer_are_told_apart(lender: OtherSlurm, home: Path, work: Callable[..., Work]) -> None:
    run = started(lender, work("sh", "-c", "sleep 61"))
    (home / "slurm-down").touch()
    with pytest.raises(Unreachable):  # not `Refused`: nothing is known of the run then
        run.poll()
    (home / "slurm-down").unlink()
    (home / "queue" / "71").unlink()
    assert "cancelled there" in run.poll().why
    (home / "down").touch()
    for ask in (lender.names, lambda: lender.attach(NAME, "gpu"), lambda: lender.close(NAME, "gpu"), lender.credit):
        with pytest.raises(Unreadable):
            ask()


def test_a_slurm_that_is_down_takes_no_run_and_keeps_none(lender: OtherSlurm, home: Path, work: Callable[..., Work], tmp_path: Path) -> None:
    (home / "slurm-down").touch()
    (home / "refuses").touch()
    terms = replace(lenders.terms(lender.site), poll_every_s=1)
    job, waits = Slurm(), []
    assert Driver(replace(work(), placed=True), terms, lender, job, tmp_path / "book.jsonl", sleep=waits.append).run() == 0
    assert job.parked and job.left and not waits and not lender.names()


def test_a_run_goes_on_there_while_that_slurm_does_not_answer(lender: OtherSlurm, home: Path, work: Callable[..., Work], tmp_path: Path) -> None:
    job, looks = Slurm(), []

    def between(_: float) -> None:
        """The first wait: that slurm stops answering; the second: it is back; the third: the run may end."""
        looks.append(1)
        (home / "slurm-down").touch() if len(looks) == 1 else (home / "slurm-down").unlink(missing_ok=True)
        if len(looks) == 3:
            (home / "end").touch()
        time.sleep(0.1)

    long = work("sh", "-c", "until [ -e $HOME/end ]; do sleep 0.05; done; mkdir -p out; echo 1 > out/state; exit 4")
    terms = replace(lenders.terms(lender.site), poll_every_s=1)
    assert Driver(long, terms, lender, job, tmp_path / "book.jsonl", sleep=between).run() == 4
    assert (work().repo / "out" / "state").read_text() == "1\n" and len(looks) >= 3


def test_over_a_link_with_a_limit_only_the_end_comes_home_and_too_much_stays_there(lender: OtherSlurm, home: Path, work: Callable[..., Work]) -> None:
    limited = replace(lender, site=replace(lender.site, link_max_mb=0.001))
    often, rarely = lenders.terms(lender.site), lenders.terms(limited.site)
    assert often.poll_every_s <= 30 < rarely.poll_every_s <= rarely.sync_every_s  # results wait here for nobody: a job's end is seen soon, but over a link that costs
    line = "mkdir out; echo small > out/small; [ -e in/big ] && head -c 2000 /dev/zero > out/big; true"
    run = started(limited, work("sh", "-c", line))
    ended(run)
    run.fetch(work(), ended=False)
    assert not (work().repo / "out").exists()
    run.fetch(work(), ended=True)
    assert (work().repo / "out" / "small").exists()
    (home / "sync" / ".placed" / "spark-me" / NAME / "out" / "big").write_bytes(bytes(2000))
    with pytest.raises(NotCopied, match="The results stay in box:"):
        run.fetch(work(), ended=True)


def test_only_a_folder_of_a_run_is_ever_deleted_there(lender: OtherSlurm, home: Path) -> None:
    run = replace(lender.open(NAME, "gpu"), root=str(home / "sync"))
    with pytest.raises(Refused, match="not deleted"):
        run.remove()
    assert (home / "sync").is_dir()


def test_folders_from_outside_the_repository_are_kept_there_for_the_next_run(lender: OtherSlurm, home: Path, work: Callable[..., Work], tmp_path: Path) -> None:
    sent = with_folders_from_here(work(), tmp_path / "here")
    run = started(lender, sent)
    assert ended(run) == Status(Phase.ENDED, 0)
    run.fetch(sent, ended=True)
    assert (tmp_path / "here" / "far" / "writes" / "new").read_text() == "readearlier"
    lender.close(NAME, "gpu")
    assert (home / "sync" / "p" / carried.landing(tmp_path / "here" / "far" / "reads") / "a").read_text() == "read"
