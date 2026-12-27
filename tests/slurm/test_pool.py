"""pool.py and leaving.py: a machine of one's own is added only as it can be read again, and goes only when nothing needs it."""

from __future__ import annotations

import dataclasses
import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import fetch_record as fr
import gpu_jobs
import leaving
import machines
import pool
import pytest
import site_config
import sites_view
from conftest import a_reading
from outside import files, pull_worker
from outside.driver import End, Spell
from outside.provider import Credit, Unreadable, Work
from placement import record
from placement.rules import Paid
from sites_view import Job, Reading, Sent

ADD = ["add", "far", "--kind", "slurm", "--host", "box", "--shared-account", "no", "--root", "sync", "--yes"]


@pytest.fixture(autouse=True)
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    monkeypatch.setattr(pool, "test", lambda *_a, **_k: True)
    monkeypatch.setattr(pool, "find_torch", lambda *_a: "")
    monkeypatch.setattr(pool, "_time_new", lambda *_a: None)  # tested in test_measuring.py
    monkeypatch.setattr(gpu_jobs, "read_queue", list)
    monkeypatch.setattr(pool.sys.stdin, "isatty", lambda: False, raising=False)
    site = dataclasses.replace(site_config.load(), remotes={"lab": site_config.Remote("lab", "r")}, outside={})
    monkeypatch.setattr(gpu_jobs, "load_site", lambda: site)
    return tmp_path


def reading(monkeypatch: pytest.MonkeyPatch, *jobs: Job, fails: str = "") -> list[str]:
    """What the next readings find, or why they fail; the sites asked."""
    asked: list[str] = []

    def read(name: str, there: site_config.Remote, _before: object, _tuning: object, *, now: float, run: object = None) -> Reading:
        asked.append(name)
        if fails:
            raise sites_view.NoAnswer(fails)
        return a_reading(at=now, host=there.host, jobs=jobs)

    monkeypatch.setattr(sites_view, "read", read)
    return asked


def test_a_machine_is_saved_as_the_site_file_would_hold_it(home: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert pool.main([*ADD, "--setup", "source ~/x; export A=\"1\"", "--project", "~/dev", "--ends", "2027-01-11", "--set", "fetch_retry_s=[5, 6]",
                      "--link-max-mb", "50"]) == 0
    mine = machines.mine(gpu_jobs.load_site())
    far = mine.site.remotes["far"]
    assert (far.host, far.root, far.setup, far.link_max_mb, far.fetch_retry_s) == ("box", "sync", 'source ~/x; export A="1"', 50.0, (5, 6))
    assert far.access.projects == ("~/dev",) and str(far.access.ends) == "2027-01-11" and not far.shared_account
    assert pool.main(["list"]) == 0
    shown = capsys.readouterr().out
    assert "far: another slurm, over ssh to box (your own file)" in shown and "ends 11 Jan 2027" in shown and "lab: another slurm, over ssh to lab (the site file)" in shown


def test_a_machine_that_fetches_its_jobs_adds_itself_and_takes_its_key_along(home: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    keys = home / "keys"
    monkeypatch.setattr(pool.outside_door, "KEY_FILE", keys)
    facts = json.dumps(pull_worker.facts() | {"runs": "mps"})
    words = ["add", "mac", "--kind", "pull", "--worker-key", "ssh-ed25519 AAAA gpujobs-worker-mac", "--facts", facts, "--yes"]
    assert pool.main(["add", "mac", "--kind", "pull", "--yes"]) == 1 and "adds itself" in capsys.readouterr().err
    assert pool.main([*words[:5], 'ssh-ed25519 AAAA" x\nssh-rsa B', *words[6:]]) == 1 and not keys.exists()
    assert pool.main(words) == pool.main([word.replace("AAAA", "BBBB") for word in words]) == 0  # installed there a second time
    mac = machines.mine(gpu_jobs.load_site()).site.outside["mac"]
    assert mac.kind is site_config.OutsideKind.PULL and not mac.spend_required and mac.accelerators[0].name == json.loads(facts)["name"]
    assert [kind.runs for kind in mac.accelerators][1:] == [site_config.Runs.CPU] and 1 <= mac.accelerators[1].cores <= mac.accelerators[0].cores  # its cores too, in part
    assert mac.accelerators[1].ram_gb < mac.accelerators[0].ram_gb and mac.timed == mac.accelerators[:1]
    assert keys.read_text().count("outside_door.py mac") == 1 and "BBBB" in keys.read_text()
    assert pool.main(["remove", "mac"]) == 0 and not keys.read_text() and not machines.path_of("mac").exists()


@pytest.mark.parametrize(("words", "why"), [
    (["--host=-oProxyCommand=x"], "ssh would read it as an option"),
    (["--shared-account", "maybe"], "yes or no"),
    (["--set", "hots='x'"], "unknown key"),
    (["--set", "setup=no quotes"], "as TOML writes it"),
    (["--set", "status_timeout_s"], "KEY=VALUE"),
])
def test_what_could_not_be_read_again_is_refused_and_nothing_is_written(home: Path, capsys: pytest.CaptureFixture[str], words: list[str], why: str) -> None:
    assert pool.main([*ADD, *words]) == 1
    assert why in capsys.readouterr().err and not machines.folder().exists()


def test_a_missing_answer_is_asked_for_only_on_a_terminal(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    short = ["add", "far", "--kind", "slurm", "--host", "box"]
    assert pool.main([*short, "--yes"]) == 1 and "--shared-account is missing" in capsys.readouterr().err  # never guessed: it decides whose jobs are ours
    assert pool.main([*ADD[:-1]]) == 1 and "--yes saves it" in capsys.readouterr().err and not machines.folder().exists()
    assert pool.main(["add", "gpu", "--kind", "colab", "--yes"]) == 1 and "--refuse-none" in capsys.readouterr().err
    answers = iter(["", "yes", "n"])
    monkeypatch.setattr(pool.sys.stdin, "isatty", lambda: True, raising=False)
    monkeypatch.setattr("builtins.input", lambda _: next(answers))
    assert pool.main(short) == 1 and not machines.folder().exists()  # the last answer was no
    answers = iter(["", "yes", "y"])
    assert pool.main(short) == 0 and machines.mine(gpu_jobs.load_site()).site.remotes["far"].shared_account
    monkeypatch.setattr(pool, "test", lambda *_: True)
    for name, said, day in (("one", "30", 30), ("two", "", 0)):  # the day may be left open: Enter
        answers = iter([said, "y"])
        assert pool.main(["add", name, "--kind", "colab", "--refuse-none", "--tool", "x", "--title", "Her account"]) == 0
        saved = machines.mine(gpu_jobs.load_site()).site.outside[name]
        assert (saved.renews_day, saved.access.title) == (day, "Her account")
    assert pool.main(["list"]) == 0 and "one (Her account): a service" in capsys.readouterr().out
    assert pool.main(["add", "six", "--kind", "colab", "--refuse-none", "--tool", "x", "--renews-day", "soon"]) == 1 and "--renews-day soon" in capsys.readouterr().err


def test_names_already_taken_and_machines_of_the_site_file_are_left_alone(capsys: pytest.CaptureFixture[str]) -> None:
    assert pool.main(["add", "lab", *ADD[2:]]) == 1 and "already has a machine called lab" in capsys.readouterr().err
    assert pool.main(["remove", "lab"]) == 1 and "[remote.lab]" in capsys.readouterr().err
    assert pool.main(["remove", "../far"]) == 1 and "letters, digits" in capsys.readouterr().err
    assert pool.main(ADD) == 0 and pool.main(ADD) == 1 and "remove far` first" in capsys.readouterr().err


def test_a_machine_with_a_job_there_goes_only_when_that_has_ended(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    pool.main(ADD)
    now = [leaving.time.time()]
    monkeypatch.setattr(leaving.time, "time", lambda: now[0])
    sites_view.note("far", Sent("7", "box", "p:resume:a", "w", 1, now[0]))
    reading(monkeypatch, fails="no route")
    assert pool.main(["remove", "far"]) == 0 and machines.path_of("far").exists()  # never read yet: whether the job has ended is not known
    now[0] += 1000
    asked = reading(monkeypatch, Job("7", "p:resume:a", "RUNNING"))
    assert pool.main(["remove", "far"]) == 0 and asked == ["far"]
    assert "job 7 there (p:resume:a) has not ended" in capsys.readouterr().out and machines.path_of("far").exists()
    assert machines.mine(gpu_jobs.load_site()).leaving == {"far"}
    reading(monkeypatch, fails="no route")  # the site is silent: that is no answer about the job
    now[0] += 1000
    pool.main(["list"])
    assert machines.path_of("far").exists()
    reading(monkeypatch, Job("7", "p:resume:a", "COMPLETED"))
    record = fr.Record("far", ("7",), 0.0, 9e12, fr.FetchOn.COMPLETED, fr.Existing.UPDATE, 0.0, "/r", (fr.FetchPath("o", "/r/o"),), machine_file=str(machines.path_of("far")))
    fr.save(record, fr.store_dir("far"))
    now[0] += 1000
    pool.main(["list"])
    assert machines.path_of("far").exists()  # its results are not home yet
    fr.save(dataclasses.replace(record, state=fr.RecordState.DONE), fr.store_dir("far"))
    pool.main(["list"])
    assert not machines.path_of("far").exists()


def test_stop_cancels_by_number_and_name_only_what_was_sent_from_here(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    pool.main(ADD)
    for number, name in (("7", "p:resume:a b"), ("8", "p:resume:done")):
        sites_view.note("far", Sent(number, "box", name, "w", 1, leaving.time.time()))
    sites_view.note("far", Sent("5", "box", "p:resume:long-gone", "w", 1, leaving.time.time()))
    reading(monkeypatch, Job("7", "p:resume:a b", "RUNNING"), Job("8", "p:resume:done", "FAILED"), Job("9", "p:resume:by-hand", "RUNNING"),
            Job("5", "p:resume:of-a-colleague", "RUNNING"), Job("5", "p:resume:long-gone", sites_view.GONE))  # the number was given out again
    lines: list[str] = []

    def run(argv: list[str], **_: object) -> SimpleNamespace:
        lines.append(argv[-1])
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    mine = machines.mine(gpu_jobs.load_site())
    asked = pool.parser().parse_args(["remove", "far", "--stop"])
    with pytest.raises(pool.Refused, match="nothing was cancelled"):
        pool.remove(asked, mine, run)
    assert not lines and "job 7 there: p:resume:a b, running" in capsys.readouterr().out
    asked.yes = True
    pool.remove(asked, mine, run)
    assert lines == ["r=0; scancel --name='p:resume:a b' 7 || r=1; exit $r"]
    def silent(argv: list[str], **_: object) -> None:
        raise subprocess.TimeoutExpired(argv, 30)

    with pytest.raises(pool.Refused, match="some of its jobs may be cancelled"):
        pool.remove(asked, mine, silent)
    reading(monkeypatch, fails="no route")
    with pytest.raises(pool.Refused, match="does not answer"):
        pool.remove(asked, mine, run)
    assert pool.main(["add", "store", *ADD[2:-1], "--set", "submit_command=''", "--yes"]) == 0
    assert pool.main(["remove", "store", "--stop"]) == 0 and not machines.path_of("store").exists()  # it takes no jobs: none to cancel


def test_a_job_that_runs_for_weeks_keeps_its_machine(monkeypatch: pytest.MonkeyPatch) -> None:
    pool.main(ADD)
    for number in ("7", "8"):
        sites_view.note("far", Sent(number, "box", "p:resume:a", "w", 1, leaving.time.time() - 15 * sites_view.DAY_S))
    reading(monkeypatch, Job("7", "p:resume:a", "RUNNING"))
    pool.main(["remove", "far"])
    assert machines.path_of("far").exists()
    assert [job.job for job in leaving.sent_and_open(machines.mine(gpu_jobs.load_site()).site, "far")] == ["7"]  # 8 left the queue long ago


def test_forget_gives_up_what_is_there_but_never_a_machine_that_may_cost_credit(home: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    pool.main(ADD)
    sites_view.note("far", Sent("7", "box", "p:resume:a", "w", 1, leaving.time.time()))
    record = fr.Record("far", ("7",), 0.0, 9e12, fr.FetchOn.COMPLETED, fr.Existing.UPDATE, 0.0, "/r", (fr.FetchPath("o", "/r/o"),), machine_file=str(machines.path_of("far")))
    fr.save(record, fr.store_dir("far"))
    reading(monkeypatch, fails="gone for good")
    assert pool.main(["remove", "far", "--forget"]) == 0 and not machines.path_of("far").exists()
    assert "given up: the results of job 7" in capsys.readouterr().out and fr.find(fr.store_dir("far"), "7").state == fr.RecordState.FAILED
    assert pool.main(["add", "gpu", "--kind", "colab", "--refuse-none", "--tool", "x", "--yes"]) == 0
    work = Work(id="w", project="p", site="gpu", command=("x",), accelerators=("T4",), code=home, files=(), roots=(), names=(), python=(), repo=home,
                workdir=".", machine_file=str(machines.path_of("gpu")))
    folder = files.save_work(work).parent
    files.save_spells(folder, "5", [Spell("gj-5-0", "T4", 0.0)])
    assert pool.main(["remove", "gpu", "--forget"]) == 1 and "gj-5-0" in capsys.readouterr().err and machines.path_of("gpu").exists()
    machines.path_of("gpu").rename(home / "kept")  # taken away by hand, and the name given to another account
    assert pool.main(["add", "gpu", "--kind", "colab", "--refuse-none", "--tool", "y", "--yes"]) == 1 and "gj-5-0 may still be open" in capsys.readouterr().err
    (home / "kept").rename(machines.path_of("gpu"))
    files.save_spells(folder, "5", [Spell("gj-5-0", "T4", 0.0, ended=End.DONE)])
    monkeypatch.setattr(gpu_jobs, "read_queue", lambda: None)
    pool.main(["list"])
    assert machines.path_of("gpu").exists()  # slurm is silent: a job here may need it
    monkeypatch.setattr(gpu_jobs, "read_queue", list)
    pool.main(["list"])
    assert not machines.path_of("gpu").exists()


REAL_TEST = pool.test


def test_a_test_names_what_is_missing_there(tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch) -> None:
    """Its shell line really runs here, with stand-ins for the tools there."""
    tools = tmp_path / "bin"
    tools.mkdir()

    def tool(name: str, body: str) -> None:
        (tools / name).write_text(f"#!/bin/sh\n{body}\n")
        (tools / name).chmod(0o755)

    def run(argv: list[str], **kw: object) -> subprocess.CompletedProcess:
        return subprocess.run(["sh", "-c", argv[-1]], env={"PATH": f"{tools}:/usr/bin:/bin"}, check=False, **{k: v for k, v in kw.items() if k != "check"})

    site = gpu_jobs.load_site()
    there = site_config.Remote("box", str(tmp_path / "new" / "deep"), submit_command="mysubmit", setup="false")
    reading(monkeypatch)
    tool("sinfo", "echo slurm 26.11.1")
    tool("mysubmit", "echo 'usage [--check CMD]'")
    assert not REAL_TEST("far", there, site, run)
    said = capsys.readouterr().out
    assert "NOT ok setup ended with 1" in said and said.count("NOT ok") == 1 and "ok slurm 26.11.1" in said and "`mysubmit` takes jobs" in said
    tool("mysubmit", "echo usage")
    tool("sinfo", "exit 127")
    sealed = dataclasses.replace(there, setup="", root="/proc/no/where")
    assert not REAL_TEST("far", sealed, site, run)
    said = capsys.readouterr().out
    assert "no slurm on the path there" in said and "too old to know --check" in said and "may not write" in said


@pytest.mark.parametrize(("credit", "offered", "good", "said"), [
    (Credit(5.0, "units", 0), frozenset({"T4", "A100"}), True, "A100 is offered"),
    (Credit(5.0, "units", 0), frozenset({"T4"}), False, "A100 is not offered"),
    (Unreadable("not signed in"), None, False, "NOT ok not signed in"),
])
def test_a_test_of_a_service_asks_the_service(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], credit: Credit | Exception,
                                              offered: frozenset[str] | None, good: bool, said: str) -> None:
    def ask() -> Credit:
        if isinstance(credit, Exception):
            raise credit
        return credit

    monkeypatch.setattr(pool.lenders, "lender", lambda *_: SimpleNamespace(credit=ask, offered=lambda: offered))
    kinds = tuple(site_config.Accelerator(name, site_config.Runs.CUDA, 2, 12.0) for name in ("T4", "A100"))
    assert REAL_TEST("gpu", site_config.Outside(site_config.OutsideKind.COLAB, kinds), gpu_jobs.load_site()) is good
    assert said in capsys.readouterr().out




def placed(monkeypatch: pytest.MonkeyPatch, **jobs: str) -> dict[str, Path]:
    """Placed jobs in the queue, `j<number>="project"`, each asked about and with its own `--paid no`; their folders."""
    me, folders = gpu_jobs.current_user(), {}
    for name, project in jobs.items():
        job, folder = name[1:], record.folder_of(name)
        folder.mkdir(parents=True)
        record.save_asked(folder, record.Asked(job, project, name, True, record.Shape("gpu", 1, 0, 1), False, (), {}, {}, ("cuda",), None, None, "", (), (), ""))
        record.save_state(folder, record.State(paid="no", ask="it is a lot"))
        folders[job] = folder
    monkeypatch.setattr(gpu_jobs, "read_queue", lambda: [gpu_jobs.QueuedJob(job, "gpu", "PENDING", "Resources", job, user=me) for job in folders])
    monkeypatch.setattr(gpu_jobs, "read_sidecar", lambda job, _user=None: {gpu_jobs.PLACED: {"folder": str(folders[job])}})
    return folders


def test_paid_of_one_job_is_changed_only_for_a_placed_job_and_a_reason_goes_with_now(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    folders = placed(monkeypatch, j7="a", j8="a")
    assert pool.main(["paid", "9", "no"]) == 1 and "no placed job of yours" in capsys.readouterr().err
    assert pool.main(["paid", "7", "now", "--why", "  "]) == 1 and "--why is missing" in capsys.readouterr().err
    assert record.load_state(folders["7"]).paid == "no"
    assert pool.main(["paid", "7", "now", "--why", "a talk on Friday"]) == 0 and "within a minute" in capsys.readouterr().out
    assert record.load_state(folders["7"]) == record.State(paid="now", paid_why="a talk on Friday")
    assert record.load_state(folders["8"]).ask and not record.projects()


def test_paid_of_a_project_takes_the_place_of_what_its_jobs_had(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    folders = placed(monkeypatch, j7="a", j8="b")
    assert pool.main(["paid", "a", "now", "--why", "a talk"]) == 0 and "1 job in the queue" in capsys.readouterr().out
    assert record.projects() == {"a": Paid.NOW}
    assert record.load_state(folders["7"]) == record.State(paid_why="a talk")
    assert record.load_state(folders["8"]) == record.State(paid="no", ask="it is a lot")


SINFO = """workq|gpu:h200:4(S:0-3)|288|460000|1-00:00:00|workq*
cpu|(null)|128|512000|2-00:00:00|cpu
big|gpu:h200:8|64+|512000+|12:30:00|big
old|gpu:2|64|256000|infinite|old
debug|gpu:h200:8|64+|512000+|30:00|debug
"""
CLUSTER = ["add", "hpc", "--kind", "cluster", "--host", "box", "--root", "/big/me", "--refuse-none", "--yes"]


def test_a_cluster_is_added_with_the_kinds_its_slurm_lists(home: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    answer = subprocess.CompletedProcess([], 0, SINFO, "")
    monkeypatch.setattr(pool.add, "__defaults__", (lambda *_a, **_k: answer,))
    answer.returncode, answer.stderr = 255, "no route"
    assert pool.main(CLUSTER) == 1 and "no route" in capsys.readouterr().err and not machines.path_of("hpc").exists()
    answer.returncode = 0
    assert pool.main([*CLUSTER, "--account", "proj", "--budget", "50", "--since", "2027-01-31", "--sbatch-option=--qos=x", "--max-open", "4"]) == 0
    found = machines.own(gpu_jobs.load_site()).site.outside["hpc"]
    assert [(k.name, k.cores, k.ram_gb, k.rate, k.options) for k in found.accelerators] == [
        ("h200", 72, 120.5, 0.25, ("--gres=gpu:h200:1",)), ("gpu", 32, 134.2, 0.5, ("--partition=old",)), ("h200-big", 8, 67.1, 0.125, ("--partition=big", "--gres=gpu:h200:1"))]
    assert (found.session_max_h, found.max_open, found.spend_required) == (12.5, 4, True)
    assert (found.cluster.account, found.cluster.options, found.cluster.unit, str(found.cluster.since)) == ("proj", ("--qos=x",), "node hours", "2027-01-31")


def test_a_test_of_a_cluster_asks_its_slurm_whether_it_would_take_each_kind(home: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    tools = tmp_path / "bin"
    tools.mkdir()
    taken = ("case \"$*\" in *--test-only*--partition=good*) echo 'sbatch: Job 7 to start at 2027-02-01T10:00:00 using 8 processors' >&2;; "
             "*) echo 'allocation failure: Invalid account' >&2; exit 1;; esac")
    for name, body in (("sinfo", "echo slurm 25.11.2"), ("sbatch", taken)):
        (tools / name).write_text(f"#!/bin/sh\n{body}\n")
        (tools / name).chmod(0o755)

    def run(argv: list[str], **kw: object) -> subprocess.CompletedProcess:
        return subprocess.run(["sh", "-c", argv[-1]], env={"PATH": f"{tools}:/usr/bin:/bin"}, check=False, **{k: v for k, v in kw.items() if k != "check"})

    login = site_config.Remote("box", str(tmp_path / "big"))
    kinds = tuple(site_config.Accelerator(name, site_config.Runs.CUDA, 8, 60.0, options=(f"--partition={name}",)) for name in ("good", "bad"))
    there = site_config.Outside(site_config.OutsideKind.CLUSTER, kinds, spend_required=False, cluster=site_config.Cluster(login))
    monkeypatch.setattr(pool.lenders, "lender", lambda *_: SimpleNamespace(credit=lambda: Credit(5.0, "node hours", 0), login=SimpleNamespace(works=lambda: None)))
    assert not REAL_TEST("hpc", there, gpu_jobs.load_site(), run)
    said = capsys.readouterr().out
    assert "ok good: slurm there takes such a job, and expects to start it at 2027-02-01T10:00:00" in said and "NOT ok bad: slurm there refuses such a job: allocation failure: Invalid account" in said
    assert "5.00 node hours left" in said and said.count("NOT ok") == 1
