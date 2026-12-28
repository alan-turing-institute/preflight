"""remote.py: what `submit.py --site` ships, checks and runs, with ssh and rsync replaced by a recording fake."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shlex
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import fetch_back
import open_files
import pytest
import remote
import site_config
import submit
from outside import submission

REMOTE = site_config.Remote("box", "sync", data_root="/data/ds")


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "lib.py").write_text("X = 1\n")
    (tmp_path / "run.py").write_text("import lib\n")
    (tmp_path / "data" / "set").mkdir(parents=True)
    return tmp_path


def arguments(repo: Path, **given: object) -> argparse.Namespace:
    base = {
        "project": "p", "what": "w", "job_class": "restart", "name": "n", "wait_limit": "1h", "level": "normal",
        "max_jobs": None, "mem": "8G", "gpus": 1, "cpus": None, "after": [], "resume_ok": False, "entry": "run.py",
        "repo": repo, "search": ["src"], "data": ["data/set"], "workdir": repo, "command": ["python", "run.py", "a b"],
        "dry_run": False, "site": "turing", "service": False, "anywhere": False, "suspend": None, "no_suspend": False,
        "log": None, "data_base": None, "data_env": None,
    }
    return argparse.Namespace(**{**base, **given})


class Box:
    """Stands in for subprocess.run: records calls; answers md5sum with the real digests unless told to differ."""

    def __init__(self, repo: Path, *, stale: bool = False, stray: str = "", old: bool = False, rsync: int = 0) -> None:
        self.calls: list[list[str]] = []
        self.sent: list[str] = []  # what was piped to the other site's Python
        self.repo, self.stale, self.stray, self.old, self.rsync = repo, stale, stray, old, rsync

    def __call__(self, argv: list[str], **kw: object) -> SimpleNamespace:
        self.calls.append(argv)
        out = ""
        if kw.get("input"):  # the import check: refused when `stray` says Python there loads a name from elsewhere
            self.sent.append(str(kw["input"]))
            return SimpleNamespace(returncode=1 if self.stray else 0, stdout="", stderr=self.stray)
        if argv[-1].endswith("gpujobs-submit --help"):
            return SimpleNamespace(returncode=0, stdout="usage: submit.py" + ("" if self.old else " [--check CMD]"), stderr="")
        if argv[0] == "rsync":
            return SimpleNamespace(returncode=self.rsync, stdout="<f.st...... run.py\n", stderr="rsync says")  # a push itemizes sent files as "<f" (rsync(1))
        if argv[0] == "ssh" and "md5sum" in argv[-1]:
            names = argv[-1].split("md5sum ")[1].replace("'", "").split()
            out = "".join(
                f"{'0' * 32 if self.stale else hashlib.md5((self.repo / n).read_bytes()).hexdigest()}  {n}\n" for n in names
            )
        elif argv[0] == "ssh" and "gpujobs-submit" in argv[-1]:
            out = "[submit] job 7 (normal); log /var/lib/gpujobs/logs/n.log\n"
        return SimpleNamespace(returncode=0, stdout=out, stderr="")


def test_sync_then_submit_in_the_same_place_with_the_same_arguments(
    repo: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    box = Box(repo)
    monkeypatch.setattr(remote.subprocess, "run", box)
    result = remote.submit(arguments(repo), SimpleNamespace(remotes={"turing": REMOTE}))
    assert result.startswith("[submit] job 7")
    assert "copied 1 changed item(s)" in capsys.readouterr().out  # the sent file counted, not "copied 0"
    rsync = next(c for c in box.calls if c[0] == "rsync")
    assert f"{repo}/./run.py" in rsync and f"{repo}/./src/lib.py" in rsync  # the import closure, deferred module included
    assert f"{repo}/./data/set/" in rsync and "--checksum" in rsync and rsync[-1] == "box:sync/p/"
    order = [c[0] if c[0] == "rsync" else c[-1].split()[0] for c in box.calls]
    assert order.index("rsync") < order.index("cd") and "md5sum" in " ".join(c[-1] for c in box.calls)  # verified before submitting
    submitted = box.calls[-1][-1]
    chosen = remote.chosen_by_its_user("gpujobs-submit")
    assert submitted.startswith(f"cd sync/p/. || exit\n{open_files.LINE}gpujobs-submit {chosen} --project p --what w --class restart --name n")
    assert "--gpus 1" in submitted and "--mem 8G" in submitted and submitted.endswith("-- python run.py 'a b'")
    assert "--max-jobs" not in submitted  # none asked: the other site decides, never the text "None"
    remote.submit(arguments(repo, gpus=0), SimpleNamespace(remotes={"turing": REMOTE}))
    assert chosen in box.calls[-1][-1]  # one without a GPU too: that site may ask every job why it stays


def test_every_call_of_a_submission_shares_one_connection_that_is_not_the_fetch_services(
    repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def sockets(runtime: str) -> set[str | None]:
        monkeypatch.setenv("XDG_RUNTIME_DIR", runtime)
        box = Box(repo)
        monkeypatch.setattr(remote.subprocess, "run", box)
        remote.submit(arguments(repo, check="true", data=[str(tmp_path / "data" / "set")], data_base=tmp_path / "data"),
                      SimpleNamespace(remotes={"turing": REMOTE}))
        assert {"rsync", "ssh"} == {call[0] for call in box.calls} and any("md5sum" in call[-1] for call in box.calls)
        return {found[1] if (found := re.search(r"ControlPath=(\S+)", " ".join(call))) else None for call in box.calls}

    (used,) = sockets(str(tmp_path))  # one socket, and no call without it
    assert used == f"{tmp_path}/gpujobs-submit-%C" != str(fetch_back.control_path({"XDG_RUNTIME_DIR": str(tmp_path)}))
    assert sockets(str(tmp_path / "gone")) == {None}  # no private folder: never a socket another user could have made


def test_data_outside_the_repo_lands_under_data_root_and_the_job_is_told_where(
    repo: Path, tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = tmp_path_factory.mktemp("store")
    (store / "gpe" / "laser").mkdir(parents=True)
    box = Box(repo)
    monkeypatch.setattr(remote.subprocess, "run", box)
    remote.submit(
        arguments(repo, data=[str(store / "gpe" / "laser")], data_base=store, data_env="DATASETS"),
        SimpleNamespace(remotes={"turing": REMOTE}),
    )
    data_sync = next(c for c in box.calls if c[0] == "rsync" and c[-2].endswith("/gpe/laser/"))
    assert data_sync[-2] == f"{store}/./gpe/laser/" and data_sync[-1] == "box:/data/ds/"  # nested name kept, fixed place
    assert "--no-implied-dirs" in data_sync and "--checksum" in data_sync  # shared parent folders are left alone
    assert box.calls[-1][-1].endswith("-- env DATASETS=/data/ds python run.py 'a b'")


def test_a_job_goes_on_to_an_account_lent_at_the_other_site(repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    box = Box(repo, stray="torch is not there")  # nor need it be: it runs elsewhere
    monkeypatch.setattr(remote.subprocess, "run", box)
    remote.submit(arguments(repo, onward="colab@carol", accel="T4", spend=["2"], setup="pip install x", fetch_back=["runs/a"], remote_python=None, also=["src/lib.py"]),
                  SimpleNamespace(remotes={"turing": REMOTE}))
    words = shlex.split(box.calls[-1][-1])
    sent = submit.parser().parse_args([word.strip("{};") for word in words[words.index("gpujobs-submit") + 1:]])
    assert (sent.site, sent.accel, sent.spend, sent.setup, sent.fetch_back, sent.also, sent.local_reason) == ("colab@carol", "T4", ["2"], "pip install x", ["runs/a"], ["src/lib.py"], None)
    assert (str(sent.repo), sent.entry, sent.data, [word for word in sent.command if word != "--"]) == (".", "run.py", ["data/set"], ["python", "run.py", "a b"]) and not box.sent


def test_a_file_that_vanished_during_the_copy_does_not_stop_the_job_and_a_failed_copy_does(repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(remote.subprocess, "run", Box(repo, rsync=24))
    assert remote.submit(arguments(repo), SimpleNamespace(remotes={"turing": REMOTE})).startswith("[submit] job 7")
    monkeypatch.setattr(remote.subprocess, "run", Box(repo, rsync=23))
    with pytest.raises(remote.RemoteRefused, match="rsync says"):
        remote.submit(arguments(repo), SimpleNamespace(remotes={"turing": REMOTE}))


def test_a_mismatch_after_the_copy_queues_nothing(repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    box = Box(repo, stale=True)
    monkeypatch.setattr(remote.subprocess, "run", box)
    with pytest.raises(remote.RemoteRefused, match="still differs"):
        remote.submit(arguments(repo), SimpleNamespace(remotes={"turing": REMOTE}))
    assert not any("gpujobs-submit" in c[-1] for c in box.calls if c[0] == "ssh")


def test_dry_run_copies_nothing_and_what_cannot_be_shipped_is_refused(repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    box = Box(repo)
    monkeypatch.setattr(remote.subprocess, "run", box)
    site = SimpleNamespace(remotes={"turing": REMOTE})
    bare = SimpleNamespace(remotes={"turing": site_config.Remote("box", "sync")})
    with pytest.raises(remote.RemoteRefused, match="needs data_root"):  # outside data with nowhere to put it
        remote.submit(arguments(repo, data=[str(repo.parent)]), bare)
    assert "nothing copied" in remote.submit(arguments(repo, dry_run=True), site) and box.calls == []
    for bad, message in (
        ({"data": ["nope"]}, "not a folder"),
        ({"data": [str(repo.parent)], "data_base": repo / "data"}, "outside --data-base"),
        ({"service": True}, "belongs to the site that owns the queue"),
        ({"entry": None}, "needs --repo and --entry"),
        ({"site": "nowhere"}, "names no such remote"),
    ):
        with pytest.raises(remote.RemoteRefused, match=message):
            remote.submit(arguments(repo, **bad), site)
    (repo / "run.py").write_text("import lib\nimport ghost_in_repo\n")
    (repo / "elsewhere").mkdir()
    (repo / "elsewhere" / "ghost_in_repo.py").write_text("")
    with pytest.raises(remote.RemoteRefused, match="closure could not be built"):  # a repo import on no search root
        remote.submit(arguments(repo), site)


def test_the_check_runs_there_after_the_copy_with_the_jobs_data_path_and_an_old_site_is_refused(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """D47 with --site: the check travels to the other site's submit.py (it runs after the copy, where the files and
    data are), under the job's own `env NAME=path`; a site whose submit.py has no --check is refused before any copy."""
    site = SimpleNamespace(remotes={"turing": REMOTE})
    box = Box(repo)
    monkeypatch.setattr(remote.subprocess, "run", box)
    remote.submit(arguments(repo, check="python -m dry_run", data_env="DATASETS"), site)
    assert "--check 'env DATASETS=/data/ds python -m dry_run'" in box.calls[-1][-1]  # one word, the data path first
    assert any(c[0] == "rsync" for c in box.calls)
    old = Box(repo, old=True)
    monkeypatch.setattr(remote.subprocess, "run", old)
    with pytest.raises(remote.RemoteRefused, match="predates submit-time checks"):
        remote.submit(arguments(repo, no_check="no inputs"), site)
    assert not any(c[0] == "rsync" for c in old.calls)  # nothing was copied
    plain = Box(repo, old=True)  # no check asked: an old site is fine, and is not asked
    monkeypatch.setattr(remote.subprocess, "run", plain)
    remote.submit(arguments(repo), site)
    assert not any(c[-1].endswith("--help") for c in plain.calls)


def test_the_synced_names_must_load_from_the_synced_folder_before_anything_is_queued(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The Python there is the job's own (named, or the command's first word), run from the job's folder; a name it loads
    from elsewhere queues nothing; a command that is not a Python needs --remote-python."""
    site = SimpleNamespace(remotes={"turing": REMOTE})
    box = Box(repo, stray="lib -> /elsewhere/src/lib.py")
    monkeypatch.setattr(remote.subprocess, "run", box)
    with pytest.raises(remote.RemoteRefused, match="/elsewhere/src/lib.py"):
        remote.submit(arguments(repo, command=[".venv/bin/python", "run.py"]), site)
    ran = next(c[-1] for c in box.calls if " - '" in c[-1])
    assert ran.startswith("cd sync/p/. || exit\n.venv/bin/python - '") and '"names": ["lib", "run"]' in ran
    assert '"roots": ["src", "."]' in ran and '"project": "."' in ran  # the roots the closure was walked with
    assert "find_spec" in box.sent[0]
    assert not any("gpujobs-submit --project" in c[-1] for c in box.calls)  # nothing was queued
    clean = Box(repo)
    monkeypatch.setattr(remote.subprocess, "run", clean)
    with pytest.raises(remote.RemoteRefused, match="--remote-python"):
        remote.submit(arguments(repo, command=["uv", "run", "python", "run.py"]), site)
    with pytest.raises(remote.RemoteRefused, match="-S.*--remote-python"):  # env -S: the program cannot be told
        remote.submit(arguments(repo, command=["env", "-S", "python run.py"]), site)
    assert clean.calls == []  # refused before any copy
    remote.submit(arguments(repo, command=["uv", "run", "python", "run.py"], remote_python=".venv/bin/python"), site)
    assert any(c[-1].startswith("cd sync/p/. || exit\n.venv/bin/python - ") for c in clean.calls)
    clean.calls.clear()  # a command led by `env NAME=value`: the check runs under the same variables (PYTHONPATH)
    remote.submit(arguments(repo, command=["env", "PYTHONPATH=/g", "py/bin/python3", "-m", "run"]), site)
    assert any(c[-1].startswith("cd sync/p/. || exit\nenv PYTHONPATH=/g py/bin/python3 - ") for c in clean.calls)


def test_python_that_would_load_a_package_from_elsewhere_is_caught_by_the_real_check(tmp_path: Path) -> None:
    """2026-11-16: `src/pkg` shipped without its `__init__.py` is a namespace portion, and a regular `pkg` later on the
    path (the venv's editable install of another checkout) wins. Run the real script under a real interpreter."""
    project, other = tmp_path / "project", tmp_path / "editable"
    (project / "src" / "pkg").mkdir(parents=True)
    (project / "src" / "pkg" / "mod.py").write_text("")
    (other / "pkg").mkdir(parents=True)
    (other / "pkg" / "__init__.py").write_text("")
    spec = json.dumps({"project": str(project), "roots": ["src"], "names": ["pkg"]})

    def run() -> subprocess.CompletedProcess[str]:
        return subprocess.run([sys.executable, "-", spec], input=remote.IMPORT_CHECK.read_text(), capture_output=True,
                              text=True, check=False, cwd=project, env={"PYTHONPATH": str(other)})

    refused = run()
    assert refused.returncode == 1 and f"pkg -> {other / 'pkg' / '__init__.py'}" in refused.stderr
    assert "add the missing __init__.py" in refused.stderr  # names the remedy
    (project / "src" / "pkg" / "__init__.py").write_text("")
    assert run().returncode == 0


def test_a_symlink_that_would_dangle_there_refuses_the_data_folder_naming_it(repo: Path) -> None:
    """2026-11-15: a link synced without its 487 MB target died in seconds. A link inside its folder travels fine."""
    outside = repo.parent / "big.bin"
    outside.write_text("x")
    folder = repo / "data" / "set"
    (folder / "real.bin").write_text("y")
    (folder / "ok.bin").symlink_to("real.bin")  # relative, stays inside
    assert remote.plan(arguments(repo), REMOTE).data == ["data/set"]
    (folder / "weights.bin").symlink_to(outside)  # absolute
    with pytest.raises(remote.RemoteRefused, match="weights.bin -> .*big.bin.*Name the folder it points at") as refused:
        remote.plan(arguments(repo), REMOTE)
    assert "ok.bin" not in str(refused.value)
    (folder / "weights.bin").unlink()
    (folder / "up.bin").symlink_to(Path("..") / ".." / ".." / "big.bin")  # relative, leaves the folder
    with pytest.raises(remote.RemoteRefused, match="up.bin"):
        remote.plan(arguments(repo), REMOTE)


def test_fetch_back_folders_must_be_inside_the_repo_and_land_where_asked(repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (repo / "out").mkdir()
    (repo / "notes.txt").write_text("x")
    pairs = remote.fetch_pairs(arguments(repo, fetch_back=["out", "runs/new"]), REMOTE)
    assert pairs == [("sync/p/out", str(repo / "out")), ("sync/p/runs/new", str(repo / "runs" / "new"))]  # may not exist yet
    moved = remote.fetch_pairs(arguments(repo, fetch_back=["out"], fetch_to=["/cache/p/out"]), REMOTE)
    assert moved == [("sync/p/out", "/cache/p/out")]
    for given, extra, fragment in [
        ("../elsewhere", {}, "inside --repo"), (".", {}, "inside --repo"), ("out/../..", {}, "inside --repo"),
        ("notes.txt", {}, "not a folder"), ("out", {"fetch_to": ["/a", "/b"]}, "one --fetch-to for each"),
        ("out", {"fetch_to": ["cache/out"]}, "absolute path"),
    ]:
        with pytest.raises(remote.RemoteRefused, match=re.escape(fragment)):
            remote.fetch_pairs(arguments(repo, fetch_back=[given], **extra), REMOTE)
    with pytest.raises(remote.RemoteRefused, match="--site needs --repo and --entry"):
        remote.fetch_pairs(argparse.Namespace(**{**vars(arguments(repo, fetch_back=["out"])), "repo": None}), REMOTE)
    box = Box(repo)
    monkeypatch.setattr(remote.subprocess, "run", box)
    fetch_only = site_config.Remote("box", "sync", submit_command="")
    with pytest.raises(remote.RemoteRefused, match="fetch_back.py add --site turing"):
        remote.submit(arguments(repo), SimpleNamespace(remotes={"turing": fetch_only}))
    assert box.calls == []


def test_a_status_read_that_hangs_is_refused_within_its_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    """`submit.py`'s Turing-first read must not wait on a dead box: the timeout reaches subprocess and its expiry is a refusal."""
    seen = []

    def hang(argv: list[str], **kw: object) -> SimpleNamespace:
        seen.append(kw["timeout"])
        raise subprocess.TimeoutExpired(argv, kw["timeout"])

    monkeypatch.setattr(subprocess, "run", hang)
    with pytest.raises(remote.RemoteRefused, match=r"gpujobs-status on box did not answer within 5 s"):
        remote.status(SimpleNamespace(remotes={"t": REMOTE}), "t", timeout=5)
    assert seen == [5]


LINKED = site_config.Remote("box", "sync", data_root="/data/ds", submit_command="~/bin/py ~/tools/submit.py", setup="source ~/x; echo hello", link_max_mb=2.0)


def test_a_sites_own_commands_run_after_its_setup_and_keep_their_output_clean(tmp_path: Path) -> None:
    """Really run by a shell: `setup` may print, end on a false test, or end in a comment, and a missing folder ends the call."""
    def run(setup: str, folder: Path) -> tuple[int, str]:
        done = subprocess.run(["sh", "-c", remote.there_line(setup, "echo $V; pwd", str(folder))], capture_output=True, text=True, check=False)
        return done.returncode, done.stdout

    for setup in ("V=1; echo noise; false", "V=1  # why", "V=1;"):
        assert run(setup, tmp_path) == (0, f"1\n{tmp_path}\n")
    piped = subprocess.run(["sh", "-c", remote.there_line("cat >/dev/null", "sh -s")], input="exit 3", capture_output=True, text=True, check=False)
    assert piped.returncode == 3  # the import check is piped to the same shell: `setup` must not eat it
    assert run("V=1", tmp_path / "gone")[1] == ""
    assert remote.there_line("", "x", "a b") == "cd 'a b' || exit\nx"


def test_every_command_of_a_site_with_a_setup_gets_it_and_the_shell_reads_its_words(repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    box = Box(repo)
    monkeypatch.setattr(remote.subprocess, "run", lambda argv, **kw: SimpleNamespace(returncode=0, stdout="[--check CMD]", stderr="")
                        if argv[-1].endswith("--help") and not box.calls.append(argv)
                        else SimpleNamespace(returncode=0, stdout="Total transferred file size: 1,999,999 bytes\n", stderr="")
                        if "--stats" in argv and not box.calls.append(argv) else box(argv, **kw))
    site = SimpleNamespace(remotes={"turing": LINKED})
    remote.submit(arguments(repo, check="true"), site)
    remote.status(site, "turing")
    ours = [call[-1] for call in box.calls if "submit.py" in call[-1] or "status" in call[-1] or " - '{" in call[-1]]
    assert len(ours) == len(("--help", "import check", "submit", "status")) and all("{ source ~/x; echo hello\n} >&2 </dev/null\n" in line for line in ours)
    assert f"\n{open_files.LINE}~/bin/py ~/tools/submit.py $(~/bin/py ~/tools/submit.py --help" in ours[2]  # not one quoted word: the shell expands ~


def test_too_much_for_the_link_is_refused_before_anything_is_copied(repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[list[str]] = []

    def run(argv: list[str], **kw: object) -> SimpleNamespace:
        calls.append(argv)
        if argv[0] == "rsync":
            assert "-n" in argv and kw["env"]["LC_ALL"] == "C"
        return SimpleNamespace(returncode=0, stdout=answer, stderr="")

    monkeypatch.setattr(remote.subprocess, "run", run)
    answer = "Total transferred file size: 1,500,000 bytes\n"
    with pytest.raises(remote.RemoteRefused, match=r"3\.0 MB to copy, and at most 2 MB at once .* --data"):  # code and data count together
        remote.sync(remote.there_of(LINKED), "sync/p", repo, ["run.py"], [], [(repo / "data", "set")])
    with pytest.raises(remote.RemoteRefused, match=r"4\.5 MB to copy"):
        remote.sync(remote.there_of(LINKED), "sync/p", repo, ["run.py"], [], [(repo / "data", "set")], [("sync/p/.from-here", repo, "data")])
    answer = "nothing"
    with pytest.raises(remote.RemoteRefused, match="no size"):
        remote.sync(remote.there_of(LINKED), "sync/p", repo, ["run.py"], [])


def test_a_connection_lost_while_queuing_says_the_job_may_be_there(repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    box = Box(repo)
    monkeypatch.setattr(remote.subprocess, "run", lambda argv, **kw: SimpleNamespace(returncode=255, stdout="", stderr="Broken pipe")
                        if "gpujobs-submit" in argv[-1] else box(argv, **kw))
    with pytest.raises(remote.AnswerLost, match="gpujobs-status --site turing"):
        remote.submit(arguments(repo), SimpleNamespace(remotes={"turing": REMOTE}))


def test_the_environment_is_built_there_after_the_copy_and_before_the_job_is_queued(repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    box = Box(repo)
    monkeypatch.setattr(remote.subprocess, "run", box)
    remote.submit(arguments(repo), SimpleNamespace(remotes={"turing": REMOTE}), ("python3 - text sync/p", "the program"))
    calls = [call[-1] for call in box.calls]
    assert calls.index("python3 - text sync/p") > next(at for at, call in enumerate(calls) if "md5sum" in call) and box.sent[0] == "the program" and "gpujobs-submit" in calls[-1]


def test_a_job_for_another_site_starts_with_the_python_of_its_lock_file(repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(submission.environment, "of", lambda *_: submission.environment.Recipe(".gpujobs-env-x", ("uv.lock",), ()))
    site = SimpleNamespace(remotes={"turing": REMOTE})
    more = {"onward": "", "setup": "", "remote_python": None, "check": "python run.py --dry"}
    built = submission.build_for(arguments(repo, **more), site)
    assert built.words.command == (".gpujobs-env-x/bin/python", "run.py", "a b") and built.words.check == ".gpujobs-env-x/bin/python run.py --dry"
    assert built.files == ("uv.lock",) and built.line.startswith("python3 - ") and built.line.endswith(" sync/p")
    for own in ({"remote_python": "x/python"}, {"command": ["/no/such/python", "run.py"]}, {"onward": "colab"}):  # its submitter sees to it
        assert submission.build_for(arguments(repo, **{**more, **own}), site) is None
