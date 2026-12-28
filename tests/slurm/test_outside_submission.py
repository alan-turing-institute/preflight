"""`submit.py --site NAME` for an outside machine: what is refused, what is frozen, and the local job it becomes."""

from __future__ import annotations

import json
import re
import subprocess
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import gpu_jobs
import outside_run
import pauses
import pytest
import site_config
import submit
from outside import book, files, slurm_job, submission
from outside.driver import End, Rival, Spell, Why
from outside.provider import Credit, Refused, Unreadable

T4 = site_config.Accelerator("T4", site_config.Runs.CUDA, 2, 12.0)
COLAB = site_config.Outside(site_config.OutsideKind.COLAB, (T4, replace(T4, name="L4"), replace(T4, name="G4")), projects_refused=("secret",),
                            repos_refused=("example.org/Private", "/customers/"))


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    (repo / "src").mkdir(parents=True)
    (repo / "src" / "lib.py").write_text("X = 1\n")
    (repo / "run.py").write_text("import lib\n")
    (repo / "results").mkdir()
    (repo / "docs").mkdir()
    (repo / "docs" / "notes.md").write_text("kept by git, imported by nothing\n")
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    subprocess.run(["git", "-C", str(repo), "add", "src", "run.py", "docs"], check=True)
    return repo


@pytest.fixture
def send(repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Callable[..., str]:
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    site = SimpleNamespace(outside={"c": COLAB}, remotes={}, refuse_jobs=(), gpu_check_hint=None, reading=None, short_jobs=None, require_check=site_config.Policy.OFF, lease=None,
                           dgx_gate=True, nodes=(), cpu_job_cap=None, service=None, part_time_nodes=(), node_python="/usr/bin/python3",
                           sharing_memory_fraction=None, cpus_from_history=site_config.Policy.OFF, memory_from_size=site_config.Policy.OFF,
                           idle_alternative="", say_where=site_config.Policy.OFF, part_time_group="", admin_group="a", pause_lower_levels=False, priority_users={},
                           fill_fast_cores=False)
    monkeypatch.setattr(site_config, "load", lambda *_: site)
    monkeypatch.setattr(gpu_jobs, "read_queue", list)
    monkeypatch.setattr(gpu_jobs, "_sacct_jobs", lambda *_a, **_k: [])
    monkeypatch.setattr(submit.guard, "switch_on", lambda: (tmp_path / "guard").touch() or "no user systemd")  # never the real one
    credit = SimpleNamespace(credit=lambda: Credit(10.0, "units", 0), offered=lambda: frozenset({"T4", "L4"}))
    monkeypatch.setattr(submission.prepare, "__kwdefaults__", {**submission.prepare.__kwdefaults__, "lender": lambda *_: credit})

    def run(*extra: str, command: str = "python run.py", **swap: str | None) -> str:
        given = {"--project": "p", "--what": "w", "--class": "restart", "--repo": str(repo), "--entry": "run.py", "--search": "src",
                 "--workdir": str(repo), "--accel": "T4", "--spend": "5", "--fetch-back": "results", "--no-check": "x", **swap}
        argv = [word for flag, value in given.items() if value is not None for word in (flag, value)]
        return submit.submit(["--site", "c", *argv, *extra, "--", *command.split()])
    return run


def test_it_becomes_a_small_local_job_with_a_mark_and_a_frozen_copy(
    send: Callable[..., str], repo: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    script = send("--dry-run")
    for part in ("--partition=cpu\n", "--extra=outside=c\n", "--cpus-per-task=1\n", "--mem=1G\n", "outside_run.py"):
        assert part in script, part
    assert "--gres" not in script and "--manifest" not in script  # it runs from the frozen copy, not from the live repository
    assert not files.site_dir("c").exists() and not (tmp_path / "guard").exists()  # a dry run leaves nothing behind
    for sub in ("logs", "scripts", "jobs"):
        (tmp_path / "gj" / sub).mkdir(parents=True)
    monkeypatch.setattr(gpu_jobs, "STATE_DIR", tmp_path / "gj")
    monkeypatch.setattr(submit.audit, "unregistered", list)
    queued = []
    real = subprocess.run
    monkeypatch.setattr(submit.subprocess, "run", lambda argv, **kw: queued.append(argv) or SimpleNamespace(returncode=0, stdout="77\n", stderr="")
                        if argv[0] == "sbatch" else real(argv, **kw))
    recorded: dict = {}
    monkeypatch.setattr(gpu_jobs, "record_queued_job", lambda job, tool, **fields: recorded.update(fields))
    assert submit.submit(["--site", "c", "--project", "p", "--what", "w", "--class", "resume", "--resume-ok", "--repo", str(repo), "--entry",
                          "run.py", "--search", "src", "--workdir", str(repo), "--accel", "L4,T4", "--spend", "5", "--fetch-back", "results",
                          "--no-check", "x", "--name", "a/b c", "--", "python", "run.py", "a b"]) == "77"
    assert recorded["name"] == "a/b c@c"  # never the name whose history sizes this user's local jobs
    folder = files.of_job(recorded)
    (repo / "src" / "lib.py").write_text("X = 2\n")
    work = files.load_work(folder / "work.json")
    assert (work.code / "src" / "lib.py").read_text() == "X = 1\n" and set(work.files) == {"run.py", "src/lib.py"}
    assert (work.command, work.accelerators, work.spend, work.resumes) == (("python", "run.py", "a b"), ("L4", "T4"), 5.0, True)
    assert work.fetch == (("results", str(repo / "results")),) and folder.parent == files.site_dir("c")
    assert folder.stat().st_mode & 0o077 == 0 and (folder / "work.json").stat().st_mode & 0o077 == 0
    assert len(queued) == 1 and (tmp_path / "guard").exists() and "timer did not start (no user systemd)" in capsys.readouterr().err


def test_the_job_gets_the_environment_of_its_lock_file_unless_its_submitter_sees_to_it(
    send: Callable[..., str], repo: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    works, real = [], submission.work_of
    monkeypatch.setattr(submission, "work_of", lambda *given, **more: works.append(real(*given, **more)) or works[-1])
    recipe = submission.environment.Recipe(".gpujobs-env-x", (), ("--extra", "plots"), not_locked=("mine",))
    monkeypatch.setattr(submission.environment, "of", lambda *asked: recipe)
    send("--dry-run")
    assert works[0].python == (".gpujobs-env-x/bin/python",) and works[0].command[0] == works[0].python[0] and json.loads(works[0].environment)["runs"] == "cuda"
    assert "uv add mine" in capsys.readouterr().out
    for words in (("--setup", "pip install mine"), ("--remote-python", "python3")):
        send("--dry-run", *words)
        assert not works[-1].environment and works[-1].command[0] == "python"
    assert "uv add" not in capsys.readouterr().out


@pytest.mark.parametrize(("swap", "extra", "message"), [
    ({"--accel": None}, [], "name one or more of T4, L4, G4"),
    ({"--accel": "A100"}, [], "name one or more of T4, L4, G4"),
    ({"--accel": "T4,G4"}, [], "c does not offer G4 to this account now (it offers L4, T4): leave it out of --accel"),
    ({"--spend": None}, [], "--spend is required"),
    ({"--spend": "nan"}, [], "a number above 0"),
    ({"--spend": "11"}, [], "too little credit: 10.00 units left"),
    ({"--fetch-back": None}, [], "--fetch-back is required"),
    ({"--fetch-back": "src"}, [], "it holds source files"),
    ({"--fetch-back": "docs"}, [], "it holds source files"),
    ({"--fetch-back": "old"}, [], "holds a link that would lead nowhere there"),
    ({"--repo": None, "--entry": None}, [], "--site needs --repo and --entry"),
    ({"--project": "secret"}, [], "project secret may not go to c"),
    ({}, ["--gpu"], "--gpu does not go with c"),
    ({}, ["--mem", "8G"], "--mem does not go with c"),
    ({}, ["--fetch-then", "x"], "--fetch-then does not go with c"),
    ({"--class": "resume"}, [], "needs --resume-ok"),
])
def test_what_cannot_run_there_is_refused_before_anything_is_written(
    send: Callable[..., str], repo: Path, swap: dict, extra: list[str], message: str
) -> None:
    (repo / "old").mkdir()
    (repo / "old" / "last").symlink_to("/nowhere/run1")
    with pytest.raises(submit.Refused, match=re.escape(message)):
        send(*extra, **swap)
    assert not files.site_dir("c").exists()


def test_a_private_repository_is_refused_whatever_the_project_is_called(send: Callable[..., str], repo: Path, tmp_path: Path) -> None:
    data = tmp_path / "customers" / "set"
    data.mkdir(parents=True)
    with pytest.raises(submit.Refused, match="--data .* holds '/customers/'"):
        send("--data", str(data))
    with pytest.raises(submit.Refused, match="the result folder .* holds '/customers/'"):
        send("--fetch-to", str(data))  # a job that resumes sends it there
    above = tmp_path / "above"
    subprocess.run(["git", "init", "-q", str(above / "deep" / "copy")], check=True)
    subprocess.run(["git", "-C", str(above / "deep" / "copy"), "remote", "add", "x", "git@example.org/private/repo.git"], check=True)
    with pytest.raises(submit.Refused, match="--data .* holds 'example.org/Private'"):
        send("--data", str(above))  # a checkout in it would go too
    (repo / "in").symlink_to(data)  # the real path counts, not the one given
    with pytest.raises(submit.Refused, match="/customers/"):
        send("--data", "in")
    subprocess.run(["git", "-C", str(repo), "remote", "add", "x", "git@example.org/private/repo.git"], check=True)
    with pytest.raises(submit.Refused, match="git remotes holds 'example.org/Private'"):
        send()


def test_its_check_runs_here_so_a_dry_run_can_run_it(send: Callable[..., str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    checked = {"--no-check": None, "--check": f"touch {tmp_path}/checked"}
    send("--dry-run", **checked)
    assert not (tmp_path / "checked").exists()
    send("--dry-run", "--run-check", **checked)
    assert (tmp_path / "checked").exists()


def test_the_new_options_belong_to_outside_machines_only(send: Callable[..., str]) -> None:
    with pytest.raises(submit.Refused, match="this site has: c"):
        submit.submit(["--project", "p", "--what", "w", "--class", "restart", "--spend", "3", "--no-check", "x", "--", "true"])


def test_other_jobs_claims_are_read_from_their_own_files_and_a_missing_answer_is_no_answer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, send: Callable[..., str], repo: Path
) -> None:
    monkeypatch.setattr(gpu_jobs, "current_user", lambda: "me")
    folders = {}
    for job, spend in (("60", 4.0), ("61", 3.0), ("62", 50.0), ("63", 50.0)):  # 62 is hers, 63 is of another site
        base = submission.Work(id=f"w{job}", project="p", site="c", command=("x",), accelerators=("T4",), code=tmp_path, files=(), roots=(),
                               names=(), python=(), repo=repo, workdir=".", spend=spend)
        folders[job] = files.save_work(base).parent
    files.save_spells(folders["60"], "60", [Spell("gj-60-0", "T4", 0.0)])

    def job(number: str, user: str = "me", outside: str = "c") -> gpu_jobs.QueuedJob:
        return gpu_jobs.QueuedJob(number, "cpu", "PENDING", "", "p:restart:x", user=user, outside=outside)

    queue = [job("60"), job("61"), job("62", user="her"), job("63", outside="cc"), job("50")]
    monkeypatch.setattr(gpu_jobs, "read_queue", lambda: queue)
    monkeypatch.setattr(gpu_jobs, "read_sidecar", lambda number, user=None: {"outside": {"folder": str(folders[number])}} if number in folders else None)
    me = slurm_job.SlurmJob("50", tmp_path, "c")
    assert me.rivals() == [Rival("w60", 60, 4.0, True), Rival("w61", 61, 3.0, False)]
    monkeypatch.setattr(gpu_jobs, "read_queue", lambda: queue[1:])  # job 60 was killed: its machine still takes a place
    assert me.rivals() == [Rival("w61", 61, 3.0, False), Rival("w60", 60, None, True)]
    monkeypatch.setattr(gpu_jobs, "read_queue", lambda: queue)
    book.write(book.path_of("c"), book.Entry("gj-60-0", "w60", "60", "p", "T4", 0.0, 3600.0, rate=1.5))
    assert submission.promised("c") == 2.5 + 3.0
    monkeypatch.setattr(gpu_jobs, "read_queue", lambda: None)
    with pytest.raises(Unreadable):
        me.rivals()
    with pytest.raises(Refused, match="too little credit"):
        submission.enough(Credit(10.0, "units", 0), 5.0, 5.5)


@pytest.mark.parametrize(("answer", "why"), [
    ({"job_state": ["CANCELLED", "COMPLETING"], "hold": False}, Why.CANCELLED),
    ({"job_state": ["PENDING", "COMPLETING"], "hold": True}, Why.HELD),
    ({"job_state": ["PENDING", "COMPLETING"], "hold": False}, Why.AGAIN),
    (None, Why.AGAIN),  # slurm does not answer: never taken for a cancel
])
def test_why_slurm_stops_the_job(answer: dict | None, why: Why, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    said = json.dumps({"jobs": [answer]}) if answer else ""
    monkeypatch.setattr(slurm_job.subprocess, "run", lambda *_a, **_k: SimpleNamespace(returncode=0, stdout=said))
    assert slurm_job.SlurmJob("5", tmp_path, "c").why_stopped() is why


def test_a_parked_job_has_its_end_on_record_before_it_is_held(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "requests").mkdir()
    (tmp_path / "events").mkdir()
    monkeypatch.setattr(gpu_jobs, "STATE_DIR", tmp_path)
    seen = []

    def held(command: list[str]) -> int:
        seen.append((command, [json.loads(p.read_text())["at"] for p in (tmp_path / "requests").glob("pause-5-*.json")]))
        return 0

    monkeypatch.setattr(gpu_jobs, "run_slurm", held)
    assert slurm_job.SlurmJob("5", tmp_path, "c").park(5000.4, "no machine")
    assert seen == [(["scontrol", "requeuehold", "5"], [5001])]


def test_one_place_goes_to_the_highest_level_first_and_a_hand_pause_stays(tmp_path: Path, repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    monkeypatch.setattr(gpu_jobs, "STATE_DIR", tmp_path / "shared")
    monkeypatch.setattr(gpu_jobs, "current_user", lambda: "me")
    monkeypatch.setattr(gpu_jobs, "run_slurm", lambda _: 0)
    (tmp_path / "shared" / "requests").mkdir(parents=True)
    folders, queue = {}, {}
    monkeypatch.setattr(gpu_jobs, "read_queue", lambda: list(queue.values()))
    monkeypatch.setattr(gpu_jobs, "read_sidecar", lambda number, user=None: {"outside": {"folder": str(folders[number])}})

    def add(number: str, state: str, level: str = "normal", reason: str = "") -> slurm_job.SlurmJob:
        work = submission.Work(id=f"w{number}", project="p", site="c", command=("x",), accelerators=("T4",), code=tmp_path, files=(), roots=(),
                               names=(), python=(), repo=repo, workdir=".")
        folders[number] = files.save_work(work).parent
        queue[number] = gpu_jobs.QueuedJob(number, "cpu", state, reason, "p:resume:x", user="me", outside="c", level=gpu_jobs.Level(level), priority=5)
        return slurm_job.SlurmJob(number, folders[number], "c")

    def firsts(me: slurm_job.SlurmJob) -> list[int]:
        return [r.job for r in me.rivals() if r.first]

    holder, low, high, hand = add("60", "RUNNING"), add("61", "RUNNING", "low"), add("62", "RUNNING", "high"), add("58", "RUNNING", "high")
    add("59", "PENDING", "high", "Dependency")  # it cannot start: it keeps nobody waiting
    holder.keep([Spell("gj-60-0", "T4", 0.0)])
    assert [r.job for r in low.rivals() if r.has_machine] == [60] and firsts(low) == [62, 58] and firsts(high) == [58]
    records = {}
    for me in (low, high, hand):
        assert me.park(9e9, "full", places=2)
        queue[me.id] = replace(queue[me.id], state="PENDING", reason="JobHeldUser")
        records[me.id] = pauses.folder() / next(p.name for p in pauses.folder().glob(f"pause-{me.id}-*"))
    assert firsts(low) == []  # held jobs are not on their way
    by_hand = pauses.arm("58", pauses.PauseEnd())  # its owner paused it for good meanwhile
    holder.let_next(1)  # it still has its machine
    ends = lambda: {n: pauses.PauseEnd.parse(gpu_jobs.read_json(p)).at for n, p in records.items()}  # noqa: E731
    assert ends() == dict.fromkeys(records, 9_000_000_001)
    holder.keep([Spell("gj-60-0", "T4", 0.0, ended=End.DONE)])
    holder.let_next(1)  # slurm still shows it as running
    assert ends()["62"] < 9e9 and ends()["61"] == ends()["58"] == 9_000_000_001 and pauses.PauseEnd.parse(gpu_jobs.read_json(by_hand)).at is None
    holder.let_next(1)  # the place is spoken for
    assert ends()["61"] == 9_000_000_001 and firsts(low) == [62]
    holder.begin()  # requeued and started again: it counts as running once more
    assert firsts(low) == [60, 62]
    queue["60"] = replace(queue["60"], state="COMPLETING")  # and one that just ends does not
    queue["64"] = replace(queue["59"], job_id="64", reason="Priority", priority=0)  # held, though its reason does not say so yet
    folders["64"] = folders["59"]
    assert firsts(low) == [62]
    # the service allows fewer beside the open one than the site file says: who was told so waits on, and keeps nobody else waiting
    queue.clear()
    holder, told, late, other = (add(number, "RUNNING") for number in ("70", "71", "72", "73"))
    holder.keep([Spell("gj-70-0", "T4", 0.0)])
    records = {}
    for me, places in ((told, 1), (late, 1), (other, 2)):
        assert me.park(9e9, "full", places=places)
        queue[me.id] = replace(queue[me.id], state="PENDING", reason="JobHeldUser")
        records[me.id] = pauses.folder() / next(p.name for p in pauses.folder().glob(f"pause-{me.id}-*"))
    woken = lambda: [n for n, at in ends().items() if at < 9e9]  # noqa: E731
    gpu_jobs.write_json(folders["73"] / slurm_job.PARKED, {"pause": str(records["73"])})  # as the tools before this one wrote it
    told.let_next(2)
    assert woken() == ["73"]
    del queue["73"]
    holder.keep([Spell("gj-70-0", "T4", 0.0, ended=End.DONE)])
    holder.let_next(2)
    assert woken() == ["71", "73"]  # one place for the two, so the second is not sent to be refused
    # one that only waits for its next look is let go by its run's end, not by a place
    looks = add("74", "RUNNING")
    assert looks.park(9e9, "its run is at work")
    queue["74"], records = replace(queue["74"], state="PENDING", reason="JobHeldUser"), {"74": next(iter(pauses.folder().glob("pause-74-*")))}
    holder.let_next(9)
    assert not woken() and slurm_job.end_pause("74", folders["74"]) and woken() == ["74"]
    pauses.arm("74", pauses.PauseEnd())  # its owner paused it since
    assert not slurm_job.end_pause("74", folders["74"])


def test_a_driver_waits_while_its_machines_settings_cannot_be_read(tmp_path: Path, repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    monkeypatch.setenv("SLURM_JOB_ID", "5")
    parked = []
    monkeypatch.setattr(slurm_job.SlurmJob, "park", lambda _self, until, why: parked.append((until - outside_run.time.time(), why)) or True)
    work = submission.Work(id="w", project="p", site="c", command=("x",), accelerators=("T4",), code=tmp_path, files=(), roots=(), names=(),
                           python=(), repo=repo, workdir=".", machine_file=str(tmp_path / "c.toml"))
    (tmp_path / "c.toml").touch(0o600)
    (tmp_path / "c.toml").write_text("[outside.c]\nkind = 'colab'\nrepos_refused = [\n")
    record = files.save_work(work)
    assert outside_run.main(["", str(record)]) == 0
    files.save_spells(record.parent, "5", [Spell("gj-5-0", "T4", 0.0)])
    (tmp_path / "c.toml").write_text("[outside.c]\nkind = 'colab'\nrepos_refused = []\ntool = '/no/such/tool'\n")
    assert outside_run.main(["", str(record)]) == 0
    (long, why), (short, other) = parked
    assert short < COLAB.unwatched_s < long  # back before the leak guard gives an open machine back
    assert str(tmp_path / "c.toml") in why and "/no/such/tool" in other
