"""fetch_back.py: the rsync pull of one folder, its free-space check and how its exit is read (design 4, 5, 7, 8)."""

from __future__ import annotations

import argparse
import dataclasses
import fcntl
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "slurm"))

import fetch_back as fb
import fetch_record as fr
import gpu_jobs
import site_config
import transfer
from fetch_record import Existing, FetchPath

HOST = "site-b"
FORBIDDEN = {"--delete", "--remove-source-files", "--trust-sender", "--old-args", "--secluded-args", "--partial", "-D"}
needs_rsync = pytest.mark.skipif(shutil.which("rsync") is None, reason="rsync is not installed")
BIG_BYTES = 20_000_000
SLOW_KBPS = 2000  # the copy of BIG_BYTES takes about 10 s at this rate, so it is still running when stopped
BEGUN_WITHIN_S = 9
PLANNED_BYTES = 88_716_298  # a real dry run of a job folder (design 5)


def test_the_pull_argv_is_read_only_ordered_and_one_source() -> None:
    path = FetchPath("gpujobs-sync/proj/out", "/home/alice/proj/out/", (("+", "*resume_*"), ("-", "*")), "2G")
    ssh = fb.ssh_command(Path("/run/cm-%C"))
    argv = fb.rsync_argv(HOST, path, Existing.UPDATE, ssh)
    assert argv[-2:] == [f"{HOST}:gpujobs-sync/proj/out/", "/home/alice/proj/out/"]
    assert [a for a in argv if a.startswith(("--include", "--exclude"))] == ["--include=*resume_*", "--exclude=*"]
    assert {"--safe-links", "--partial-dir=.gpujobs-partial", "-u", "--max-size=2G", "--timeout=20"} <= set(argv)
    assert not FORBIDDEN & set(argv)
    assert argv[argv.index("-e") + 1].split()[:3] == ["ssh", "-o", "BatchMode=yes"]
    assert "ControlPath=/run/cm-%C" in argv[argv.index("-e") + 1]
    keep = fb.rsync_argv(HOST, path, Existing.KEEP, ssh)
    replace = fb.rsync_argv(HOST, path, Existing.REPLACE, ssh, dry_run=True)
    assert "--ignore-existing" in keep and "-u" not in keep
    assert not {"-u", "--ignore-existing"} & set(replace)
    assert {"-n", "--stats"} <= set(replace)


@pytest.mark.parametrize(
    ("code", "stderr", "expected"),
    [
        (0, "", fb.Outcome.DONE),
        (255, "ssh: connect to host site-b port 22: Connection refused", fb.Outcome.RETRY),
        (30, "timeout in data send/receive", fb.Outcome.RETRY),
        (23, 'rsync: [sender] change_dir "/x/out" failed: No such file or directory (2)', fb.Outcome.MISSING),
        (23, "rsync: read errors mapping", fb.Outcome.RETRY),
        (24, "file has vanished", fb.Outcome.VANISHED),
        (12, "protocol data stream", fb.Outcome.FAILED),
    ],
)
def test_rsync_exit_is_read_with_its_message(code: int, stderr: str, expected: fb.Outcome) -> None:
    assert fb.classify(code, stderr) == expected


def test_the_size_check_reads_a_dry_run_and_leaves_the_kept_space_free(tmp_path: Path) -> None:
    stats = "Number of files: 3\nTotal file size: 166,701,561 bytes\nTotal transferred file size: 88,716,298 bytes\n"
    assert transfer.planned_bytes(stats) == PLANNED_BYTES
    assert transfer.planned_bytes("nothing") is None
    target = tmp_path / "not" / "yet" / "there"
    free = shutil.disk_usage(tmp_path).free
    assert fb.short_of_space(target, 1, keep_free_gb=0) is None
    refusal = fb.short_of_space(target, 1, keep_free_gb=free / 1e9 + 1)
    assert refusal is not None and "must stay free" in refusal


def test_a_local_folder_swapped_for_a_link_out_of_the_repo_is_refused(tmp_path: Path) -> None:
    repo, elsewhere = tmp_path / "repo", tmp_path / "elsewhere"
    (repo / "out").mkdir(parents=True)
    elsewhere.mkdir()
    assert fb.inside(repo / "out", repo.resolve())
    assert fb.inside(repo / "new" / "deeper", repo.resolve())
    (repo / "out").rmdir()
    (repo / "out").symlink_to(elsewhere)
    assert not fb.inside(repo / "out", repo.resolve())


@pytest.fixture
def fake_ssh(tmp_path: Path) -> list[str]:
    """An `ssh` that drops the host and runs the remote rsync here: real rsync on both ends, no network."""
    script = tmp_path / "fake-ssh"
    script.write_text('#!/bin/sh\nwhile [ "${1#-}" != "$1" ]; do shift 2; done\nshift\nexec "$@"\n')
    script.chmod(0o755)
    return [str(script)]


def pull(source: Path, dest: Path, ssh: list[str], existing: Existing = Existing.UPDATE, *extra: str):
    argv = fb.rsync_argv(HOST, FetchPath(str(source), str(dest)), existing, ssh)
    return argv[:1] + list(extra) + argv[1:]


@needs_rsync
def test_an_interrupted_pull_leaves_no_truncated_file_and_the_rerun_completes_it(tmp_path: Path, fake_ssh) -> None:
    source, dest = tmp_path / "remote" / "out", tmp_path / "home" / "out"
    source.mkdir(parents=True)
    dest.mkdir(parents=True)
    (source / "big.bin").write_bytes(os.urandom(BIG_BYTES))
    running = subprocess.Popen(pull(source, dest, fake_ssh, Existing.UPDATE, f"--bwlimit={SLOW_KBPS}"),
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    until = time.monotonic() + BEGUN_WITHIN_S
    while not any(path.stat().st_size for path in dest.glob(".big.bin.*")) and time.monotonic() < until:  # rsync's own file while it copies
        time.sleep(0.05)
    running.send_signal(signal.SIGTERM)
    running.wait()
    until = time.monotonic() + BEGUN_WITHIN_S
    while not (dest / fb.PARTIAL_DIR / "big.bin").exists() and time.monotonic() < until:  # rsync's second process keeps the part, after the first has ended
        time.sleep(0.05)
    assert not (dest / "big.bin").exists()
    assert (dest / fb.PARTIAL_DIR / "big.bin").exists()  # it really was stopped part-way
    done = subprocess.run(pull(source, dest, fake_ssh), capture_output=True, text=True, check=False)
    assert fb.classify(done.returncode, done.stderr) == fb.Outcome.DONE
    assert (dest / "big.bin").read_bytes() == (source / "big.bin").read_bytes()


@needs_rsync
def test_a_real_pull_keeps_newer_local_files_skips_outward_links_and_names_a_missing_folder(tmp_path: Path, fake_ssh) -> None:
    source, dest = tmp_path / "remote" / "out", tmp_path / "home" / "out"
    source.mkdir(parents=True)
    dest.mkdir(parents=True)
    (source / "result.txt").write_text("from the job")
    (source / "edited.txt").write_text("from the job")
    (source / "escape").symlink_to("/etc/hostname")
    (dest / "edited.txt").write_text("edited here after the job")
    os.utime(dest / "edited.txt", (time.time() + 60, time.time() + 60))
    done = subprocess.run(pull(source, dest, fake_ssh), capture_output=True, text=True, check=False)
    assert done.returncode == 0, done.stderr
    assert (dest / "result.txt").read_text() == "from the job"
    assert (dest / "edited.txt").read_text() == "edited here after the job"
    assert not (dest / "escape").is_symlink()
    gone = subprocess.run(pull(tmp_path / "remote" / "never", dest, fake_ssh), capture_output=True, text=True, check=False)
    assert fb.classify(gone.returncode, gone.stderr) == fb.Outcome.MISSING


# ---------------------------------------------------------------------------------------------------------------------
# The run loop and the commands, over a fake ssh/sacct/rsync (design 2, 3, 8, 17).


ROOT_THERE = "/home/alice/gpujobs-sync/proj"
SETTINGS = fb.Settings("site-b", "gpujobs-sync", ("snapshot-*.ckpt",), 0.0, 7.0, (60, 300), 3600,
                       "Permission denied (publickey)", "run the renew command", 300, 3600)
RENEWED_AFTER_S = 120


class Remote:
    """A fake remote: answers `id`, `sacct` and rsync, and runs `--fetch-then` commands, recording every call."""

    def __init__(self) -> None:
        self.states = {"41": "RUNNING"}
        self.user, self.workdir, self.reachable, self.error = "alice", f"{ROOT_THERE}/run", True, ""
        self.calls: list[list[str]] = []
        self.then_exit = 0
        self.now = 1_000_000.0
        self.rsync_exit, self.dry_out, self.rsync_env = 0, "Total transferred file size: 5 bytes\n", {}

    def __call__(self, argv, **kwargs):
        self.calls.append(list(argv))
        line = " ".join(argv)
        ok = lambda out="": subprocess.CompletedProcess(argv, 0, out, "")
        if argv[0] != "rsync" and argv[0] != "ssh":
            return subprocess.CompletedProcess(argv, self.then_exit, "", "")
        if "-O" in argv:
            return ok()
        if not self.reachable:
            return subprocess.CompletedProcess(argv, 255, "", self.error or "ssh: connect to host site-b: Connection refused")
        if "id -un" in line:
            return ok("alice\n/home/alice\n")
        if "sacct" in line:
            return ok("".join(f"{job}|{state}|{self.user}|{self.workdir}\n" for job, state in self.states.items()))
        if argv[0] == "rsync":
            self.rsync_env = kwargs.get("env") or {}
            if self.rsync_exit:
                return subprocess.CompletedProcess(argv, self.rsync_exit, "", "timeout in data send/receive")
        if "-n" in argv:
            return ok(self.dry_out)
        dest = Path(argv[-1])
        (dest / "result.txt").write_text("from the job")
        return ok(">f+++++++++ result.txt\n")

    def clock(self) -> float:
        return self.now


@pytest.fixture
def there(tmp_path: Path) -> Remote:
    return Remote()


def context(remote_: Remote, tmp_path: Path, notices: list | None = None, command=("notify",)) -> fb.Context:
    return fb.Context(remote_, lambda argv, env: (notices if notices is not None else []).append(env), tuple(command),
                      "alice", {"XDG_STATE_HOME": str(tmp_path / "state")}, remote_.clock)


def added(there: Remote, tmp_path: Path, **options) -> fr.Record:
    repo = tmp_path / "proj"
    repo.mkdir(exist_ok=True)
    return fb.add_record("site-b", SETTINGS, ["41"], [(f"{ROOT_THERE}/out", str(repo / "out"))],
                         fb.Options(**options), context(there, tmp_path), repo=repo, workdir_root="gpujobs-sync/proj")


def test_a_record_waits_fetches_when_the_job_completes_then_rests(there: Remote, tmp_path: Path) -> None:
    record = added(there, tmp_path)
    assert (record.login, record.workdir_root) == ("alice", ROOT_THERE)
    assert record.paths[0].filters == (("-", "snapshot-*.ckpt"),)  # the site's exclusions come first
    ctx = context(there, tmp_path)
    there.calls.clear()
    fb.run_site("site-b", SETTINGS, ctx)
    folder = fr.store_dir("site-b", ctx.env)
    assert fr.find(folder, "41").state == fr.RecordState.WAITING
    there.states["41"] = "COMPLETED"
    lines = fb.run_site("site-b", SETTINGS, ctx)
    done = fr.find(folder, "41")
    assert (done.state, done.paths[0].bytes) == (fr.RecordState.DONE, 5)
    assert (tmp_path / "proj" / "out" / "result.txt").read_text() == "from the job"
    assert lines == ["[fetch] site-b job 41: done"]
    assert ">f+++++++++ result.txt" in (folder / "41.log").read_text()
    sacct = [c for c in there.calls if "sacct" in " ".join(c)]
    assert len(sacct) == len(("waiting", "done"))  # one sacct per run for every record
    there.calls.clear()
    assert fb.run_site("site-b", SETTINGS, ctx) == []
    assert there.calls == []  # a final record costs nothing


def test_a_second_run_leaves_a_locked_remote_alone(there: Remote, tmp_path: Path) -> None:
    added(there, tmp_path)
    ctx = context(there, tmp_path)
    there.calls.clear()
    store = fr.store_dir("site-b", ctx.env)
    (store.parent / "alias").mkdir()  # another name for the same host: one connection to a host at a time
    fr.save(dataclasses.replace(fr.find(store, "41"), site="alias"), store.parent / "alias")
    with (store.parent / f".{SETTINGS.host}.lock").open("w") as held:
        fcntl.flock(held, fcntl.LOCK_EX)
        assert "another run" in fb.run_site("site-b", SETTINGS, ctx)[0]
        assert "another run" in fb.run_site("alias", SETTINGS, ctx)[0]
    assert there.calls == []


def test_an_expired_login_blocks_once_with_the_remedy_and_resumes_after_renewal(there: Remote, tmp_path: Path) -> None:
    added(there, tmp_path)
    notices: list = []
    ctx = context(there, tmp_path, notices)
    there.reachable, there.error = False, "alice@site-b: Permission denied (publickey)."
    fb.run_site("site-b", SETTINGS, ctx)
    there.now += RENEWED_AFTER_S
    fb.run_site("site-b", SETTINGS, ctx)
    record = fr.find(fr.store_dir("site-b", ctx.env), "41")
    assert record.state == fr.RecordState.BLOCKED and "run the renew command" in record.note
    assert [n["GPUJOBS_EVENT"] for n in notices] == ["fetch_blocked"]  # told once, not on every run
    assert notices[0]["GPUJOBS_JOB"] == "41"
    there.reachable, there.states["41"] = True, "COMPLETED"
    there.now += RENEWED_AFTER_S * 10
    fb.run_site("site-b", SETTINGS, ctx)
    assert fr.find(fr.store_dir("site-b", ctx.env), "41").state == fr.RecordState.DONE


@pytest.mark.parametrize(
    ("change", "fragment"),
    [
        (lambda r, a: setattr(r, "user", "bob"), "belongs to bob"),
        (lambda r, a: setattr(r, "workdir", "/home/alice/other"), "outside /home/alice/gpujobs-sync/proj"),
        (lambda r, a: a.update(sources=["../../etc"]), "no '..'"),
        (lambda r, a: a.update(targets=["relative/out"]), "absolute path"),
        (lambda r, a: a.update(jobs=["41;rm"]), "not a slurm job id"),
        (lambda r, a: a.update(sources=[""]), "not the login home or the root"),
        (lambda r, a: a.update(sources=["/"]), "not the login home or the root"),
    ],
)
def test_add_refuses_another_persons_job_and_paths_that_leave_the_folders(there: Remote, tmp_path: Path, change, fragment) -> None:
    given = {"jobs": ["41"], "sources": [f"{ROOT_THERE}/out"], "targets": [str(tmp_path / "proj" / "out")]}
    change(there, given)
    with pytest.raises(fb.FetchRefused, match=re.escape(fragment)):
        fb.add_record("site-b", SETTINGS, given["jobs"], list(zip(given["sources"], given["targets"], strict=True)),
                      fb.Options(), context(there, tmp_path), repo=tmp_path / "proj", workdir_root="gpujobs-sync/proj")
    assert not fr.store_dir("site-b", {"XDG_STATE_HOME": str(tmp_path / "state")}).is_dir()


def test_the_then_command_runs_once_after_a_fetch_never_after_a_skip_and_again_only_when_asked(there: Remote, tmp_path: Path) -> None:
    added(there, tmp_path, then="python3 score.py", fetch_on=fr.FetchOn.COMPLETED)
    notices: list = []
    ctx = context(there, tmp_path, notices)
    there.states["41"] = "FAILED"
    fb.run_site("site-b", SETTINGS, ctx)
    folder = fr.store_dir("site-b", ctx.env)
    assert fr.find(folder, "41").state == fr.RecordState.SKIPPED
    assert not [c for c in there.calls if c[0] == "python3"]
    there.then_exit = 2
    fb.run_site("site-b", SETTINGS, ctx, force=frozenset({"41"}))
    fb.run_site("site-b", SETTINGS, ctx, force=frozenset({"41"}))
    assert len([c for c in there.calls if c[0] == "python3"]) == 1
    assert fr.find(folder, "41").then_result["exit"] == there.then_exit
    assert [n["GPUJOBS_EVENT"] for n in notices] == ["fetch_then_failed"]
    fb.run_site("site-b", SETTINGS, ctx, force=frozenset({"41"}), then_again=True)
    assert len([c for c in there.calls if c[0] == "python3"]) == len(("first", "asked again"))
    assert fb.summary_line("site-b", ctx.env) == "[fetch] fetch-back: 1 done"


def test_wait_ends_with_the_fetch_and_says_whether_the_folders_arrived(there: Remote, tmp_path: Path, monkeypatch) -> None:
    site = site_config.load(Path(__file__).resolve().parent / "fixtures" / "site.toml")
    site = dataclasses.replace(site, remotes={"site-b": site_config.Remote("site-b", "gpujobs-sync")})
    monkeypatch.setattr(gpu_jobs, "load_site", lambda: site)
    added(there, tmp_path)
    ctx = context(there, tmp_path)
    pauses: list = []

    def complete(seconds: float) -> None:
        pauses.append(seconds)
        there.states["41"] = "COMPLETED"
        there.now += seconds

    assert fb.main(["wait", "41", "--site", "site-b"], ctx, sleep=complete) == 0
    assert pauses == [site.tuning.fetch_every_s]
    assert fb.main(["wait", "99", "--site", "site-b"], ctx, sleep=complete) == 1


def test_a_submitted_job_gets_its_record_or_the_exact_command_that_writes_it(there: Remote, tmp_path: Path) -> None:
    repo = tmp_path / "proj"
    repo.mkdir()
    site = SimpleSite({"site-b": site_config.Remote("site-b", "gpujobs-sync", fetch_exclude=("snapshot-*.ckpt",))})
    given = argparse.Namespace(site="site-b", project="proj", repo=repo, fetch_to=[], fetch_filters=[("+", "*resume_*"), ("-", "*")],
                               fetch_on=fr.FetchOn.COMPLETED, fetch_existing=Existing.UPDATE, fetch_max_size=None,
                               fetch_keep_free=None, fetch_wait=None, fetch_then=None)
    pairs = [("gpujobs-sync/proj/out", str(repo / "out"))]
    there.states = {"41": "PENDING"}
    there.workdir = "/home/alice/gpujobs-sync/proj"
    ctx = context(there, tmp_path)
    said = fb.record_after_submit(given, site, "[submit] job 41 (normal)\n41\n", pairs, ctx)
    assert said.startswith("[fetch] job 41: 1 folder(s) come home") and "BUT" not in said
    assert there.calls[-1] == ["systemctl", "--user", "enable", "--now", fb.TIMER]  # without it nothing ever comes home, and nobody was told
    there.then_exit, there.states["42"] = 1, "PENDING"
    assert f"did not start (systemctl ended with 1): `systemctl --user enable --now {fb.TIMER}`" in fb.record_after_submit(given, site, "42\n", pairs, ctx)
    record = fr.find(fr.store_dir("site-b", ctx.env), "41")
    assert record.paths[0].filters == (("-", "snapshot-*.ckpt"), ("+", "*resume_*"), ("-", "*"))
    assert record.workdir_root == "/home/alice/gpujobs-sync/proj" and record.repo == str(repo.resolve())
    failed = fb.record_after_submit(given, site, "[submit] something else\n", pairs, ctx)
    assert failed.startswith("[fetch] NOT RECORDED") and "the job is queued" in failed
    assert "--from gpujobs-sync/proj/out --to" in failed and "--fetch-include '*resume_*' --fetch-exclude '*'" in failed


class SimpleSite:
    def __init__(self, remotes: dict) -> None:
        self.remotes, self.notify_command = remotes, ()
        self.tuning = site_config.Tuning()


def test_one_record_that_cannot_be_processed_does_not_stop_the_others(there: Remote, tmp_path: Path, monkeypatch) -> None:
    ctx = context(there, tmp_path)
    repo = tmp_path / "proj"
    repo.mkdir()
    (repo / "out").write_text("a file where the folder should go")
    there.states = {"40": "COMPLETED", "41": "COMPLETED", "42": "COMPLETED"}
    for job, target in (("40", repo / "out"), ("41", repo / "fine"), ("42", repo / "other")):
        fb.add_record("site-b", SETTINGS, [job], [(f"{ROOT_THERE}/out", str(target))], fb.Options(), ctx, repo=repo)
    real_step = fb.step
    monkeypatch.setattr(fb, "step", lambda record, *a, **k: (_ for _ in ()).throw(ValueError("odd")) if record.jobs == ("42",)
                        else real_step(record, *a, **k))
    fb.run_site("site-b", SETTINGS, ctx)
    folder = fr.store_dir("site-b", ctx.env)
    blocked, fine, odd = (fr.find(folder, job) for job in ("40", "41", "42"))
    assert (blocked.state, fine.state, odd.state) == (fr.RecordState.FAILED, fr.RecordState.DONE, fr.RecordState.FAILED)
    assert "cannot make" in blocked.note and "could not be processed: odd" in odd.note
    with pytest.raises(fb.FetchRefused, match="No closing quotation"):
        fb.add_record("site-b", SETTINGS, ["43"], [(f"{ROOT_THERE}/out", str(repo / "x"))],
                      fb.Options(then="echo 'unterminated"), ctx, repo=repo)


def test_a_copy_that_keeps_failing_backs_off_and_ends_at_the_deadline(there: Remote, tmp_path: Path) -> None:
    added(there, tmp_path)
    ctx = context(there, tmp_path)
    folder = fr.store_dir("site-b", ctx.env)
    there.states["41"], there.rsync_exit = "COMPLETED", 30
    pauses = []
    for _ in range(3):
        fb.run_site("site-b", SETTINGS, ctx)
        record = fr.find(folder, "41")
        pauses.append(record.next_try - there.now)
        there.now = record.next_try
    assert pauses == [60, 300, 300]  # the backoff grows while the copy keeps failing; the last step repeats
    assert record.state == fr.RecordState.FETCHING and "timeout" in record.note
    assert there.rsync_env.get("LC_ALL") == "C"  # the size check reads rsync's numbers in one locale
    there.now = record.deadline + 1
    fb.run_site("site-b", SETTINGS, ctx)
    late = fr.find(folder, "41")
    assert late.state == fr.RecordState.EXPIRED and "it was fetching" in late.note


@pytest.mark.parametrize(("dry_out", "keep_free_gb", "expected"), [
    ("no size line\n", 0.0, fr.RecordState.FETCHING),  # fail closed: no size, no copy
    ("Total transferred file size: 5 bytes\n", 1e9, fr.RecordState.BLOCKED),  # no room here
])
def test_no_copy_starts_without_a_size_or_without_room(there: Remote, tmp_path: Path, dry_out, keep_free_gb, expected) -> None:
    added(there, tmp_path, keep_free_gb=keep_free_gb)
    notices: list = []
    ctx = context(there, tmp_path, notices)
    there.states["41"], there.dry_out = "COMPLETED", dry_out
    fb.run_site("site-b", SETTINGS, ctx)
    record = fr.find(fr.store_dir("site-b", ctx.env), "41")
    assert record.state == expected and not (tmp_path / "proj" / "out" / "result.txt").exists()
    assert [n["GPUJOBS_EVENT"] for n in notices] == (["fetch_blocked"] if expected == fr.RecordState.BLOCKED else [])


def test_a_record_that_cannot_be_saved_after_the_submit_still_leaves_the_job_id_last(there: Remote, tmp_path: Path, monkeypatch) -> None:
    repo = tmp_path / "proj"
    repo.mkdir()
    site = SimpleSite({"site-b": site_config.Remote("site-b", "gpujobs-sync")})
    given = argparse.Namespace(site="site-b", project="proj", repo=repo, fetch_to=[], fetch_filters=[], fetch_on=None,
                               fetch_existing=None, fetch_max_size=None, fetch_keep_free=None, fetch_wait=None, fetch_then=None)
    there.workdir = ROOT_THERE

    def full_disk(*_a, **_k):
        raise PermissionError("state dir not writable")

    monkeypatch.setattr(fr, "save", full_disk)
    said = fb.record_after_submit(given, site, "41\n", [("gpujobs-sync/proj/out", str(repo / "out"))], context(there, tmp_path))
    assert said.startswith("[fetch] NOT RECORDED: state dir not writable") and f"--repo {repo}" in said


def test_folders_of_a_users_own_machine_come_home_without_the_users_shell(there: Remote, tmp_path: Path, monkeypatch, capsys) -> None:
    """The timer has no XDG_CONFIG_HOME of the shell the job was sent from, and the user's file may be broken meanwhile."""
    site = dataclasses.replace(site_config.load(), remotes={})
    monkeypatch.setattr(gpu_jobs, "load_site", lambda: site)
    own = tmp_path / "shell" / "site-b.toml"
    own.parent.mkdir()
    own.touch(0o600)
    added(there, tmp_path)
    ctx = context(there, tmp_path)
    folder = fr.store_dir("site-b", ctx.env)
    fr.save(dataclasses.replace(fr.find(folder, "41"), machine_file=str(own)), folder)
    there.states["41"] = "COMPLETED"
    own.write_text("[remote.site-b]\nhost = 'site-b'\n")  # root is missing
    assert fb.main(["run"], ctx) == 1 and f"{own} cannot be used" in capsys.readouterr().err
    assert fr.find(folder, "41").state == fr.RecordState.WAITING
    own.write_text("[remote.site-b]\nhost = 'site-b'\nroot = 'gpujobs-sync'\nlink_max_mb = 0.000001\n")
    of_the_site = dataclasses.replace(fr.find(folder, "41"), jobs=("40",), machine_file="")  # made while the site file had that name
    there.states["40"] = "COMPLETED"
    fr.save(of_the_site, folder)
    assert fb.main(["run"], ctx) == 1 and "the site file no longer has the machine site-b" in capsys.readouterr().err
    assert fr.find(folder, "40") == of_the_site  # another machine's settings never fetch it
    record = fr.find(folder, "41")
    assert record.state == fr.RecordState.BLOCKED and "at most 1e-06 MB at once may go over that link" in record.note
    assert record.next_try > there.now  # not looked at every time: that costs, too
    add = ["add", "--site", "site-b", "--job", "41", "--from", f"{ROOT_THERE}/out", "--to", str(tmp_path / "proj" / "out"), "--fetch-max-size", "1M"]
    monkeypatch.setattr(gpu_jobs, "load_site", lambda: dataclasses.replace(site, remotes={"site-b": site_config.Remote("site-b", "gpujobs-sync")}))
    assert fb.main(add, ctx) == 0 and fr.find(folder, "41").paths[0].max_size == "1M"  # the way out that the note names
    assert fb.main(add, ctx) == 1 and "already has a fetch record" in capsys.readouterr().err
