"""outside/cluster.py on this machine: real rsync, shells and processes; stand-ins for ssh and for that cluster's slurm."""

from __future__ import annotations

import os
import subprocess
import sys
import time
from collections.abc import Callable, Iterator
from dataclasses import replace
from datetime import date
from pathlib import Path

import pytest
import site_config
from outside import cluster
from outside.cluster import Cluster, ClusterRun, Login
from outside.driver import Driver, End
from outside.provider import (
    NoPlace,
    Phase,
    Refused,
    SignedOut,
    Status,
    Unreachable,
    Work,
)
from site_config import Accelerator, Outside, OutsideKind, Remote, Runs
from test_outside_driver import Slurm

NAME, HOUR = "gj-50-0", 3600
SSH = """#!/bin/bash
echo x >> "$HOME/calls"
[ -e "$HOME/expired" ] && { echo "me@box: Permission denied (publickey)." >&2; exit 255; }
while [ "$1" = -o ]; do shift 2; done; shift; cd "$HOME"; exec bash -c "$*"
"""
#: `queue/N` holds a job's name and state. A job starts at once unless `full` is there; its processes are of one session, and
#: what is left of them when its script ends is killed, as slurm does.
SBATCH = """#!/bin/bash
[ "$SITE_READY" = yes ] || { echo "no slurm on the path" >&2; exit 1; }
printf '%s\\n' "$*" >> "$HOME/asked"
[ -s "$HOME/says" ] && { cat "$HOME/says" >&2; [ -e "$HOME/taken" ] || exit 1; }
for word; do case "$word" in --job-name=*) name=${word#*=};; --output=*) out=${word#*=};; esac; done
n=$(( $(ls "$HOME/queue" | wc -l) + 71 )); echo "$name PENDING" > "$HOME/queue/$n"
[ -e "$HOME/full" ] || { echo "$name RUNNING" > "$HOME/queue/$n"
  ( setsid sh "$word" > "$out" 2>&1 & sid=$!; echo $sid > "$HOME/groups/$n"; wait $sid; echo "$?" > "$HOME/code"; pkill -KILL -s $sid; rm -f "$HOME/queue/$n" ) > /dev/null 2>&1 & }
[ -s "$HOME/says" ] && exit 1
echo "$n;box"
"""
SQUEUE = """#!/bin/bash
[ "$SITE_READY" = yes ] || exit 1
echo x >> "$HOME/looks"
for f in "$HOME"/queue/*; do [ -e "$f" ] || continue; read -r name state < "$f"
  case "$*" in *%j*) echo "$(basename "$f") $name";; *) echo "$(basename "$f") $state";; esac; done
"""
SACCT = '#!/bin/bash\n[ "$SITE_READY" = yes ] || exit 1\necho "$*" >> "$HOME/counted"; cat "$HOME/sacct" 2>/dev/null || true\n'
#: As slurm 26.11 was seen to (KillWait before the rest is killed): SIGTERM to the script and its process group, not to the group that `timeout` made of its own.
SCANCEL = '#!/bin/bash\n[ "$SITE_READY" = yes ] || exit 1\necho "$1" >> "$HOME/cancelled"; [ -e "$HOME/groups/$1" ] && kill -TERM -- "-$(cat "$HOME/groups/$1")"; rm -f "$HOME/queue/$1"\n'


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """The login's home there."""
    there, programs = tmp_path / "home", tmp_path / "bin"
    for folder in ("queue", "groups"):
        (there / folder).mkdir(parents=True)
    programs.mkdir()
    for name, text in (("ssh", SSH), ("sbatch", SBATCH), ("squeue", SQUEUE), ("sacct", SACCT), ("scancel", SCANCEL)):
        (programs / name).write_text(text)
        (programs / name).chmod(0o755)
    monkeypatch.setenv("PATH", f"{programs}:{os.environ['PATH']}")
    monkeypatch.setenv("HOME", str(there))
    monkeypatch.delenv("XDG_RUNTIME_DIR", raising=False)
    monkeypatch.setattr(cluster, "LOOK_EVERY_S", 0)
    yield there
    for group in (there / "groups").iterdir():  # nothing a test starts outlives it
        subprocess.run(["pkill", "-KILL", "-s", group.read_text().strip()], check=False)


@pytest.fixture
def lender(home: Path, tmp_path: Path) -> Cluster:
    site = Remote("box", str(home / "big"), setup="export SITE_READY=yes; false", auth_expired_text="Permission denied", renew_hint="renew-me")
    terms = Outside(OutsideKind.CLUSTER, (Accelerator("h200", Runs.CUDA, 72, 115.0, 96.0, rate=0.25, options=("--partition=gpus",)),
                                          Accelerator("cores", Runs.CPU, 100, 100.0, rate=0.5)), poll_every_s=60, session_max_h=24, spend_required=False,
                    cluster=site_config.Cluster(site, account="proj", options=("--qos=short",), budget=100.0, since=date(2027, 1, 31), unit="node hours"))
    return Cluster(site, "spark-me", terms=terms, login=Login(site, tmp_path / "state" / "signed-out"))


@pytest.fixture
def work(tmp_path: Path) -> Callable[..., Work]:
    code, repo = tmp_path / "code", tmp_path / "repo"
    code.mkdir()
    repo.mkdir()
    (code / "run.py").write_text("import pathlib, sys\nout = pathlib.Path('out'); out.mkdir(exist_ok=True)\n(out / 'state').write_text('5'); print('said', sys.argv[1]); sys.exit(3)\n")

    def made(*command: str, **more: object) -> Work:
        return Work(id="n-1", project="p", site="box", command=command or (sys.executable, "run.py", "a b"), accelerators=("h200",), code=code, files=("run.py",),
                    roots=(".",), names=("run",), python=(sys.executable,), repo=repo, workdir=".", fetch=(("out", str(repo / "out")),), resumes=True, **more)

    return made


def started(lender: Cluster, work: Work, hours: float = 2.0) -> ClusterRun:
    run = lender.open(NAME, "h200")
    assert run.poll() == Status(Phase.UNSTARTED)
    run.start(work, check="", until=time.time() + hours * HOUR)
    return run


def until(met: Callable[[], object], what: str) -> None:
    ends = time.monotonic() + 15
    while not met():
        assert time.monotonic() < ends, what
        time.sleep(0.05)


def ended(run: ClusterRun) -> Status:
    until(lambda: run.poll().phase is Phase.ENDED, "it did not end")
    return run.poll()


def test_a_run_is_one_batch_job_with_the_clusters_own_terms_and_comes_home(lender: Cluster, home: Path, work: Callable[..., Work]) -> None:
    run = started(lender, work())
    status = ended(run)
    assert (status.exit, status.time_up) == (3, False) and time.time() - 20 < status.began <= status.over <= time.time()
    until((home / "code").exists, "the job did not end")
    assert (home / "code").read_text() == "3\n"  # slurm there is told the command's own end
    run.fetch(work(), ended=True)
    assert (work().repo / "out" / "state").read_text() == "5" and run.log(0) == b"said a b\n"
    words = (home / "asked").read_text().split()
    assert words[:8] == ["--nodes=1", "--ntasks=1", "--cpus-per-task=72", "--mem=109673M", "--gres=gpu:1", "--account=proj", "--qos=short", "--partition=gpus"]
    assert {"--no-requeue", "--time=123", f"--job-name={NAME}.spark-me"} <= set(words)  # 120 minutes, one for its last seconds, two to spare, less the copy
    lender.close(NAME, "h200")
    assert lender.names() == [] and lender.attach(NAME, "h200") is None and not (home / "big" / ".placed" / "spark-me" / NAME).exists()


def test_it_waits_in_that_queue_and_all_runs_share_a_look_a_minute(lender: Cluster, home: Path, work: Callable[..., Work], monkeypatch: pytest.MonkeyPatch) -> None:
    (home / "full").touch()
    run = started(lender, work())
    assert run.poll() == Status(Phase.QUEUED)
    monkeypatch.setattr(cluster, "LOOK_EVERY_S", 60)
    run._await_start()
    (home / "looks").unlink()
    assert {run.poll().phase for _ in range(3)} == {Phase.QUEUED} and (home / "looks").read_text() == "x\n"
    lender.close(NAME, "h200")
    assert (home / "cancelled").read_text() == "71\n" and not list((home / "queue").iterdir())


def test_a_cancelled_run_can_save_and_its_results_come(lender: Cluster, home: Path, work: Callable[..., Work]) -> None:
    code = "import pathlib,signal,sys,time\nout=pathlib.Path('out'); out.mkdir(exist_ok=True)\ndef bye(*_):\n time.sleep(1); (out/'state').write_text('saved'); sys.exit(0)\nsignal.signal(signal.SIGTERM,bye); (out/'up').touch()\nwhile True: time.sleep(0.05)"
    run = started(lender, work(sys.executable, "-c", code))
    until((Path(run.root) / "out" / "up").exists, "it did not begin")
    assert run.poll().phase is Phase.RUNNING
    run.stop(5)
    run.fetch(work(), ended=True)
    assert (work().repo / "out" / "state").read_text() == "saved"


@pytest.mark.parametrize(("line", "sacct", "expected"), [
    ("trap 'echo saved; exit 0' TERM; echo up; while :; do sleep 0.05; done", "PREEMPTED|1800000000", {"why": "slurm there ended its job (PREEMPTED)"}),
    ("echo up; exec sleep 60", "TIMEOUT|1800000000", {"time_up": True}),
])
def test_a_run_that_slurm_there_stops_has_no_result_of_its_own(lender: Cluster, home: Path, work: Callable[..., Work], line: str, sacct: str, expected: dict[str, object]) -> None:
    run = started(lender, work("sh", "-c", line))
    until(lambda: b"up" in run.log(0), "it did not begin")
    (home / "sacct").write_text(sacct)
    subprocess.run(["scancel", "71"], check=True, env={**os.environ, "SITE_READY": "yes"})  # by an admin there
    status = ended(run)
    assert replace(status, began=None) == Status(Phase.ENDED, over=1800000000.0, **expected)


def test_a_command_that_uses_all_its_time_is_told_from_one_that_ends_like_that(lender: Cluster, work: Callable[..., Work]) -> None:
    run = lender.open(NAME, "h200")
    clock = [time.time()]
    late = replace(run, clock=lambda: clock[0])
    late.start(work("sleep", "30"), check="", until=clock[0] + 1)
    assert ended(run).time_up
    lender.close(NAME, "h200")
    assert ended(started(lender, work("sh", "-c", "exit 124"))) .time_up is False


def test_the_jobs_own_check_runs_in_the_job(lender: Cluster, work: Callable[..., Work]) -> None:
    run = started(lender, work(check="echo no GPU; false"))
    status = ended(run)
    assert "--check failed" in status.refused and status.unbegun and run.log(0) == b"no GPU\n"
    lender.close(NAME, "h200")
    assert ended(started(lender, work(check="true"))).exit == 3


@pytest.mark.parametrize(("says", "taken", "error"), [
    ("sbatch: error: Unable to contact slurm controller (connect failure)", False, Unreachable),
    ("sbatch: error: Batch job submission failed: Socket timed out on send/recv operation", True, Unreachable),  # it is in the queue all the same
    ("sbatch: error: QOSMaxSubmitJobPerUserLimit", False, NoPlace),
    ("sbatch: error: Invalid account or account/partition combination specified", False, Refused),
])
def test_what_sbatch_refuses_for_a_moment_is_tried_again_and_never_handed_in_twice(
        lender: Cluster, home: Path, work: Callable[..., Work], says: str, taken: bool, error: type[Exception]) -> None:
    (home / "full").touch()
    (home / "says").write_text(says)
    if taken:
        (home / "taken").touch()
    run = lender.open(NAME, "h200")
    with pytest.raises(error):
        run.start(work(), check="", until=time.time() + HOUR)
    (home / "says").write_text("")
    if error is Unreachable:
        run.start(work(), check="", until=time.time() + HOUR)
        assert len(list((home / "queue").iterdir())) == 1 and run.poll().phase is Phase.QUEUED


@pytest.mark.parametrize(("sacct", "expected"), [
    ("TIMEOUT|1800000000", {"time_up": True, "over": 1800000000.0}),
    ("OUT_OF_MEMORY|1800000000", {"exit": 137, "over": 1800000000.0}),
    ("CANCELLED by 7|Unknown", {"why": "slurm there ended its job (CANCELLED by 7): drained by an admin"}),
    ("", {"why": "slurm there ended its job (it does not say why): drained by an admin"}),
])
def test_a_job_gone_without_a_word_is_believed_gone_only_after_a_while(
        lender: Cluster, home: Path, work: Callable[..., Work], monkeypatch: pytest.MonkeyPatch, sacct: str, expected: dict[str, object]) -> None:
    (home / "full").touch()
    run = started(lender, work())
    (home / "queue" / "71").unlink()
    (home / "sacct").write_text(sacct)
    Path(run._state, cluster.SAID).write_text("drained by an admin\n")
    with pytest.raises(Unreachable, match="do not show yet"):
        run.poll()
    monkeypatch.setattr(cluster, "SHOW_S", 0)
    assert run.poll() == Status(Phase.ENDED, **expected)


def test_an_expired_login_holds_the_job_and_is_tried_rarely(lender: Cluster, home: Path, work: Callable[..., Work], tmp_path: Path) -> None:
    (home / "full").touch()
    job = Slurm()

    def drive() -> int:
        return Driver(work(), lender.terms, lender, job, tmp_path / "book.jsonl", sleep=lambda _: None, clock=lambda: time.time() + 600 * len(job.parked), out=said.append).run()

    said: list[str] = []
    lender = replace(lender, terms=replace(lender.terms, sync_every_s=1))
    assert drive() == 0 and "in the queue" in job.parked[-1][1]
    (home / "expired").touch()
    (home / "calls").unlink()
    assert drive() == 0 and drive() == 0
    assert "renew-me" in job.parked[-1][1] and (home / "calls").read_text() == "x\n"  # one try for both: a login that goes on failing may be shut out
    assert not job.saved[-1].ended and not job.saved[-1].worked
    with pytest.raises(SignedOut, match="renew-me"):
        lender.credit()
    (home / "expired").unlink()
    lender.login.works()
    assert drive() == 0 and "in the queue" in job.parked[-1][1] and len(job.saved) == 1


def test_a_run_at_work_keeps_no_core_here_between_two_looks(lender: Cluster, home: Path, work: Callable[..., Work], tmp_path: Path) -> None:
    job, ticks = Slurm(), []
    line = "mkdir -p out; echo half > out/state; touch -d '1 hour ago' out/state; until [ -e $HOME/end ]; do sleep 0.05; done; echo whole > out/state"

    def drive() -> int:
        return Driver(work("sh", "-c", line), lender.terms, lender, job, tmp_path / "book.jsonl", clock=lambda: time.time() + sum(ticks), sleep=ticks.append, out=lambda _: None).run()

    state = work().repo / "out" / "state"
    assert drive() == 0 and "runs at box by itself" in job.parked[-1][1] and sum(ticks) >= lender.terms.sync_every_s  # one just sent is watched a while
    waited = len(ticks)
    assert drive() == 0 and len(job.parked) == 2 and len(ticks) == waited and state.read_text() == "half\n"
    (home / "end").touch()
    until(lambda: not list((home / "queue").iterdir()), "it did not end")
    assert drive() == 0 and len(job.parked) == 2 and state.read_text() == "whole\n" and job.saved[-1].ended is End.DONE


def test_what_is_left_is_the_budget_less_what_that_slurm_counted(lender: Cluster, home: Path) -> None:
    (home / "sacct").write_text("7200|72|billing=72,cpu=72,gres/gpu=4,mem=1G\n3600|50|cpu=50\n0|0|\n3600|8|gres/gpu:old=2,gres/gpu=2\n")
    old = Accelerator("old", Runs.CUDA, 8, 60.0, rate=0.05, options=("--gres=gpu:old:1",))
    lender = replace(lender, terms=replace(lender.terms, accelerators=(old, *lender.terms.accelerators)))
    credit = lender.credit()
    assert (credit.left, credit.unit, credit.free) == (100 - 2 * 4 * 0.25 - 50 * 0.5 / 100 - 2 * 0.05, "node hours", False)
    assert "-a -A proj -X -n -P -T -S 2027-01-31 " in (home / "counted").read_text()
    told = replace(lender.terms.cluster, left_command="echo 12.5")
    assert replace(lender, terms=replace(lender.terms, cluster=told)).credit().left == 12.5
    free = replace(told, left_command="", budget=0.0)
    assert replace(lender, terms=replace(lender.terms, cluster=free)).credit().free
