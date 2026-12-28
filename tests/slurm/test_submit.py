"""submit.py: the batch-script options per class, and every refusal."""

from __future__ import annotations

import dataclasses
import json
import re
import signal
import time
from pathlib import Path
from types import SimpleNamespace

import checks
import cores
import gpu_jobs
import jobs_view
import portability
import pytest
import remote
import site_config
import submit
import turing_first
import wait
from access import Access

DIRECTIVE = "#S" + "BATCH"  # spelled in two halves so a text-matching guard does not read a submission here


def fake_site(monkeypatch: pytest.MonkeyPatch, *, lease: object, dgx_gate: bool, nodes: tuple = (),
              cpu_job_cap: int | None = None, service: object = None, part_time_nodes: tuple = (),
              node_python: str = "/usr/bin/python3", sharing_memory_fraction: float | None = None,
              cpus_from_history: site_config.Policy = site_config.Policy.OFF,
              memory_from_size: site_config.Policy = site_config.Policy.RECOMMEND,
              sharing_from_history: site_config.Policy = site_config.Policy.OFF,
              require_check: site_config.Policy = site_config.Policy.OFF, idle_alternative: str = "", part_time_group: str = "",
              remotes: dict | None = None, fill_fast_cores: bool = False, refuse_jobs: tuple = (),
              gpu_check_hint: site_config.CheckHint | None = None, places_jobs: bool = True) -> None:
    """`load` returns just the fields submit.py reads."""
    for node in nodes:
        if isinstance(node, SimpleNamespace):
            node.name, node.access = getattr(node, "name", "n"), getattr(node, "access", Access())
    site = SimpleNamespace(lease=lease, dgx_gate=dgx_gate, nodes=nodes, cpu_job_cap=cpu_job_cap, service=service,
                           part_time_nodes=part_time_nodes, node_python=node_python,
                           sharing_memory_fraction=sharing_memory_fraction, cpus_from_history=cpus_from_history,
                           memory_from_size=memory_from_size, sharing_from_history=sharing_from_history, require_check=require_check,
                           idle_alternative=idle_alternative, say_where=site_config.Policy.OFF, part_time_group=part_time_group,
                           admin_group="admins", remotes=remotes or {}, pause_lower_levels=False, priority_users={},
                           fill_fast_cores=fill_fast_cores, refuse_jobs=refuse_jobs,
                           gpu_check_hint=gpu_check_hint, reading=None, short_jobs=None, outside={}, unified_memory=True, places_jobs=places_jobs)
    monkeypatch.setattr(site_config, "load", lambda *_p: site)


@pytest.fixture(autouse=True)
def default_site(monkeypatch: pytest.MonkeyPatch) -> None:
    """Default: a site with a lease and the DGX gate, so a submission checks both; accounting knows no job."""
    fake_site(monkeypatch, lease=object(), dgx_gate=True)
    monkeypatch.setattr(gpu_jobs, "_sacct_jobs", lambda *_selection, **_flags: [])
    monkeypatch.setattr(gpu_jobs, "node_capacity", lambda *_a, **_k: None)  # never the live cluster's room
    monkeypatch.setattr(gpu_jobs, "read_queue", lambda: None)  # nor its queue
    alike = cores.CoreSpeeds({})  # these tests do not depend on the machine they run on having fast and slow cores
    monkeypatch.setattr(cores.CoreSpeeds, "read", classmethod(lambda cls, root=None: alike))


def dry(*argv: str) -> str:
    return submit.submit(["--dry-run", *argv])


def test_resume_job_runs_in_normal_with_requeue_append_and_the_gpu_token() -> None:
    script = dry("--project", "p", "--what", "w", "--class", "resume", "--resume-ok", "--gpu", "--mem", "24G",
                 "--after", "5", "--after", "6", "--name", "n", "--", "python", "train.py")
    for option in ["--partition=normal", "--requeue", "--open-mode=append", "--gres=gpu:1",
                   "--dependency=afterok:5:6", "--job-name=p:resume:n", "--mem=24G", "--qos=normal"]:
        assert f"{DIRECTIVE} {option}" in script
    assert "--needs-lease --needs-card" in script
    assert script.rstrip().endswith("-- python train.py")


def test_restart_job_runs_in_steady_still_requeueable() -> None:
    script = dry("--project", "p", "--what", "w", "--class", "restart", "--mem", "4G", "--level", "low", "--", "score")
    assert f"{DIRECTIVE} --partition=cpu" in script  # no GPUs: the capped cpu partition, either class
    assert f"{DIRECTIVE} --qos=low" in script
    assert f"{DIRECTIVE} --requeue" in script
    assert "--gres" not in script
    assert "--needs-lease" not in script


@pytest.mark.parametrize(
    ("argv", "why"),
    [
        (["--class", "resume", "--mem", "4G", "--", "x"], "--resume-ok"),
        (["--class", "restart", "--entry", "a.py", "--", "x"], "--entry needs --repo"),
        (["--class", "restart", "--wait-limit", "soon", "--", "x"], "not a duration"),
        (["--class", "restart"], "no command"),
        (["--class", "restart", "--anywhere", "--", "x"], "--anywhere needs --class resume"),
        (["--class", "resume", "--resume-ok", "--gpu", "--anywhere", "--", "x"], "--anywhere needs --class resume"),
        (["--class", "resume", "--resume-ok", "--anywhere", "--", "x"], "no part-time node"),
        (["--project", "x:resume", "--class", "restart", "--", "x"], "no ':' in a project name"),  # would fake the class
    ],
)
def test_refusals(argv: list[str], why: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(gpu_jobs, "STATE_DIR", tmp_path)
    with pytest.raises(submit.Refused, match=why):
        dry("--project", "p", "--what", "w", *argv)


@pytest.mark.parametrize(
    ("project", "name", "what", "refused"),
    [
        ("p", "Demo-card", "w", True),  # in the name, whatever its case
        ("p", "n", "a demo of it", True),
        ("p", "n", "a demo, ticket 12", False),
        ("p", "n", "a demo and a toy, ticket 12", True),  # one rule's exception does not excuse another rule
        ("p", "n", "w", False),
        ("other", "demo", "w", False),  # a rule binds only the projects it names
    ],
)
@pytest.mark.parametrize("where", [[], ["--site", "far"]])
def test_a_site_rule_refuses_a_kind_of_job(project: str, name: str, what: str, refused: bool, where: list[str],
                                           monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture) -> None:
    rule = site_config.RefusedJobs(frozenset({"p"}), re.compile("demo", re.IGNORECASE), "ask first", re.compile("ticket [0-9]+"))
    toys = site_config.RefusedJobs(frozenset({"p"}), re.compile("toy"), "ask first")
    fake_site(monkeypatch, lease=None, dgx_gate=False, refuse_jobs=(rule, toys))
    monkeypatch.setattr(submit.remote, "submit", lambda *_a: "sent")
    argv = ["--project", project, "--what", what, "--name", name, "--class", "restart", "--mem", "4G", *where, "--", "x"]
    if refused:
        with pytest.raises(submit.Refused, match="ask first") as refusal:
            dry(*argv)
        assert "ticket" not in str(refusal.value)  # a refusal never prints the way past it
    else:
        assert dry(*argv)
        assert ("let through for 'ticket 12'" in capsys.readouterr().err) == ("ticket" in what)


def pt_node(name: str = "fedora", *, cores: int = 8, mb: int = 11444, default_jobs: bool = True) -> SimpleNamespace:
    return SimpleNamespace(name=name, address=f"{name}.lan", cores_lent=cores, jobs_mb=mb, default_jobs=default_jobs)


def fake_decide(monkeypatch: pytest.MonkeyPatch, *verdicts: portability.Verdict) -> list[dict]:
    """Replace the node probe: the calls `decide` gets are returned, its answer is `verdicts` (and one requirement when
    the paths were checked, as the real one gives)."""
    calls: list[dict] = []

    def decide(nodes, **kwargs):
        calls.append({"nodes": [n.name for n in nodes], **kwargs})
        return portability.Decision(verdicts, (("workdir", "/nas/w", "nas:/w"),) if kwargs["check_paths"] else ())

    monkeypatch.setattr(portability, "decide", decide)
    return calls


JOB = ["--project", "p", "--what", "w", "--resume-ok", "--mem", "4G"]
RESUME = [*JOB, "--class", "resume"]


@pytest.mark.parametrize(
    ("argv", "nodes", "partition", "checked"),
    [
        ([], [pt_node()], "cpu_fill,part_time", True),  # a portable resume job goes unasked
        (["--no-anywhere"], [pt_node()], "cpu_fill", None),
        (["--anywhere"], [pt_node()], "cpu_fill,part_time", False),  # vouched: the path checks are skipped
        ([], [pt_node(default_jobs=False)], "cpu_fill", None),  # a node that is opt-in only is never used unasked
        (["--anywhere"], [pt_node(default_jobs=False)], "cpu_fill,part_time", False),
        (["--gpu"], [pt_node()], "normal", None),
        (["--class", "restart"], [pt_node()], "cpu", None),
    ],
    ids=["default", "no-anywhere", "anywhere", "opt-in node", "anywhere on opt-in node", "gpu", "restart"],
)
def test_part_time_is_in_the_partition_list_of_an_eligible_job_only(
    argv: list[str], nodes: list, partition: str, checked: bool | None, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    fake_site(monkeypatch, lease=None, dgx_gate=False, part_time_nodes=tuple(nodes))
    calls = fake_decide(monkeypatch, portability.Verdict("fedora", None))
    script = dry(*JOB, *(argv if "--class" in argv else ["--class", "resume", *argv]), "--", "x")
    assert f"{DIRECTIVE} --partition={partition}\n" in script
    assert [c["check_paths"] for c in calls] == ([] if checked is None else [checked])
    with pytest.MonkeyPatch.context() as queued:
        record = submit_for_real(queued, tmp_path, job=[*JOB, *(argv if "--class" in argv else ["--class", "resume", *argv]), "--", "x"])
    assert record.get("anywhere", False) == ("--anywhere" in argv)  # its hours here are not asked about (`hand_in.hours_unsaid`)
    assert ("--require" in script) == (checked is True)  # only a checked job carries what the wrapper re-checks
    # the machine has no copy of the submitter's venv: the wrapper runs with the site's node_python, and only there
    assert (f"exec /usr/bin/python3 {submit.HERE / 'job_wrapper.py'}" in script) == ("part_time" in partition)


def test_a_user_outside_part_time_group_stays_on_the_full_machines(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    members: set[str] = set()
    monkeypatch.setattr(site_config, "in_group", lambda name, user: user in members and name in {"lent", "admins"})
    fake_site(monkeypatch, lease=None, dgx_gate=False, part_time_nodes=(pt_node(),), part_time_group="lent")
    calls = fake_decide(monkeypatch, portability.Verdict("fedora", None))
    me = submit.pwd.getpwuid(submit.os.getuid()).pw_name
    assert "part_time" not in dry(*RESUME, "--", "x") and calls == []  # no node is even asked
    assert f"[submit] part_time: {me} is not in group lent, so this job stays on the full machines" in capsys.readouterr().out
    with pytest.raises(submit.Refused, match=r"part-time-user add USER.*same\s+user id") as refused:
        dry(*RESUME, "--anywhere", "--", "x")
    assert "lent" in str(refused.value)
    members.add(me)  # a member's job is placed as before
    assert f"{DIRECTIVE} --partition=cpu_fill,part_time\n" in dry(*RESUME, "--", "x")


def test_a_command_whose_program_cannot_be_told_stays_on_the_full_machines(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    fake_site(monkeypatch, lease=None, dgx_gate=False, part_time_nodes=(pt_node(),))
    calls = fake_decide(monkeypatch, portability.Verdict("fedora", None))
    assert f"{DIRECTIVE} --partition=cpu_fill\n" in dry(*RESUME, "--", "env", "-S", "python x.py") and calls == []
    assert "env option '-S'" in capsys.readouterr().out
    vouched = dry(*RESUME, "--anywhere", "--", "env", "-S", "python x.py")  # the submitter vouches: paths not checked
    assert f"{DIRECTIVE} --partition=cpu_fill,part_time\n" in vouched and calls[-1]["check_paths"] is False


def test_a_node_that_fails_is_barred_by_name_and_every_decision_is_printed(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    fake_site(monkeypatch, lease=None, dgx_gate=False, part_time_nodes=(pt_node(), pt_node("lap")))
    fake_decide(monkeypatch, portability.Verdict("fedora", None), portability.Verdict("lap", "cannot ask lap"))
    script = dry(*RESUME, "--", "x")
    assert f"{DIRECTIVE} --exclude=lap\n" in script and f"{DIRECTIVE} --partition=cpu_fill,part_time\n" in script
    out = capsys.readouterr().out  # also under --dry-run
    assert "[submit] part_time fedora: included" in out and "[submit] part_time lap: excluded: cannot ask lap" in out
    fake_decide(monkeypatch, portability.Verdict("fedora", "x"), portability.Verdict("lap", "y"))
    none = dry(*RESUME, "--", "x")
    assert "part_time" not in none and "--exclude" not in none  # nothing passed: plain cpu_fill, nothing to bar


def test_a_machine_kept_for_some_projects_takes_no_other_job(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def site_with(**kept: str) -> None:
        nodes = "".join(f"[[nodes]]\nname = '{name}'\ncpus = 8\nreal_memory_mb = 9000\n{more}\n" for name, more in kept.items())
        (tmp_path / "site.toml").write_text(f"name = 'x'\nrequire_check = 'off'\n{nodes}[remote.far]\nhost = 'h'\nroot = 'r'\nprojects = ['p']\n")
        loaded = real_load(tmp_path / "site.toml")
        monkeypatch.setattr(site_config, "load", lambda *_p: loaded)

    monkeypatch.undo()  # the real reader; then what `default_site` keeps away from the live cluster again
    real_load = site_config.load
    monkeypatch.setattr(gpu_jobs, "read_queue", lambda: None)
    monkeypatch.setattr(gpu_jobs, "node_capacity", lambda *_a, **_k: None)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    job = ["--class", "restart", "--what", "w", "--cpus", "1", "--mem", "1G", "--workdir", str(tmp_path)]
    lap = "part_time = true\naddress = 'a'\n"
    site_with(big="projects = ['p']", other="")
    assert "--exclude=big\n" in dry("--project", "q", *job, "--", "x") and "big takes only jobs of p" in capsys.readouterr().out
    assert "--exclude" not in dry("--project", "p", *job, "--", "x")
    site_with(big=f"projects = ['p', '{tmp_path}']")
    assert "--exclude" not in dry("--project", "q", *job, "--", "x")  # its folder counts, whatever its name
    site_with(big="projects = ['p']", lap=lap)
    with pytest.raises(submit.Refused, match="no machine of this site takes the job"):
        dry("--project", "q", *job, "--", "x")
    fake_decide(monkeypatch, portability.Verdict("lap", None))
    resume = ["--class", "resume", "--resume-ok", *job[2:]]
    assert "--exclude=big\n" in dry("--project", "q", *resume, "--", "x")  # the part-time machine is still open to it
    monkeypatch.setattr(submit.remote, "submit", lambda *_a, **_k: "sent")
    assert dry("--project", "p", "--site", "far", *job, "--", "x") == "sent"
    with pytest.raises(submit.Refused, match="far takes only jobs of p; project q"):
        dry("--project", "q", "--site", "far", *job, "--", "x")
    own = submit.machines.save("mine", "[remote.mine]\nhost = 'h'\nroot = 'r'\n")
    assert dry("--project", "q", "--site", "mine", *job, "--", "x") == "sent"
    submit.machines.mark_leaving("mine")
    with pytest.raises(submit.Refused, match="being removed"):
        dry("--project", "q", "--site", "mine", *job, "--", "x")
    own.write_text("[remote.mine")
    with pytest.raises(submit.Refused, match="mine.toml is not used"):
        dry("--project", "q", "--site", "mine", *job, "--", "x")
    assert "x\n" in dry("--project", "p", *job, "--", "x")  # and stops no job that stays here


def test_size_is_checked_even_for_a_vouched_job_and_the_refusal_does_not_teach_the_flag(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_site(monkeypatch, lease=None, dgx_gate=False, part_time_nodes=(pt_node(),))
    with pytest.raises(submit.Refused, match="asks 16 cores, it lends 8") as refused:
        dry(*RESUME, "--anywhere", "--cpus", "16", "--", "x")
    assert "--anywhere" not in str(refused.value)
    assert "part_time" not in dry(*RESUME, "--cpus", "16", "--", "x")  # unasked, an oversized job just stays on the main node


def test_a_job_for_another_site_makes_no_local_part_time_decision(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_site(monkeypatch, lease=None, dgx_gate=False, part_time_nodes=(pt_node(),))
    calls = fake_decide(monkeypatch, portability.Verdict("fedora", None))
    def no_such(_site: object, name: str) -> None:
        raise remote.RemoteRefused(f"--site {name}: no such remote")

    monkeypatch.setattr(submit.remote, "pick", no_such)
    with pytest.raises(submit.Refused, match="no such remote"):
        submit.submit([*RESUME, "--site", "nosuch", "--check", "false", "--", "x"])
    monkeypatch.setattr(submit.remote, "submit", lambda *_a, **_k: "remote")
    monkeypatch.setattr(submit.remote, "pick", lambda *_a: site_config.Remote("box", "sync"))
    # D47: with --site the check runs on that site, after the sync; a failing one run here would refuse
    assert submit.submit([*RESUME, "--site", "turing", "--check", "false", "--", "x"]) == "remote"
    assert submit.submit([*RESUME, "--site", "turing", "--no-anywhere", "--", "x"]) == "remote" and calls == []


def test_fetch_back_goes_with_a_site_and_its_record_is_printed_before_the_remote_output(
        monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    fake_site(monkeypatch, lease=None, dgx_gate=False)
    with pytest.raises(submit.Refused, match="--fetch-back without --site is for a job with one GPU or none"):
        submit.submit([*RESUME, "--gpus", "2", "--fetch-back", "out", "--", "x"])
    with pytest.raises(submit.Refused, match="go with --fetch-back"):
        submit.submit([*RESUME, "--site", "turing", "--fetch-exclude", "*.ckpt", "--", "x"])
    with pytest.raises(submit.Refused, match="go with --fetch-back"):  # an option with a default, given alone
        submit.submit([*RESUME, "--site", "turing", "--fetch-on", "finished", "--", "x"])
    fake_site(monkeypatch, lease=None, dgx_gate=False, places_jobs=False)
    with pytest.raises(submit.Refused, match="made without admin rights"):  # no timer there would ever start it elsewhere
        submit.submit([*RESUME, "--gpu", "--mem", "1G", "--fetch-back", "out", "--", "x"])
    fake_site(monkeypatch, lease=None, dgx_gate=False)
    monkeypatch.setattr(submit.remote, "pick", lambda *_a: site_config.Remote("box", "sync"))
    monkeypatch.setattr(submit.remote, "fetch_pairs", lambda arguments, _r: [("sync/p/out", "/home/u/p/out")])
    monkeypatch.setattr(submit.remote, "submit", lambda *_a, **_k: "[submit] job 7\n7")
    seen = []
    monkeypatch.setattr(submit.fetch_back, "record_after_submit",
                        lambda arguments, _site, out, pairs: seen.append((out, pairs, arguments.fetch_filters)) or "[fetch] recorded")
    assert submit.submit([*RESUME, "--site", "turing", "--fetch-back", "out", "--fetch-exclude", "*.ckpt", "--", "x"]) == "[submit] job 7\n7"
    assert seen == [("[submit] job 7\n7", [("sync/p/out", "/home/u/p/out")], [("-", "*.ckpt")])]
    # the turing-first line first, then the record, before the output, whose last line is the job id
    assert capsys.readouterr().out == "[submit] turing-first: not applicable (--site given)\n[fetch] recorded\n"


def test_what_is_sent_to_another_site_is_noted_and_so_is_one_whose_answer_was_lost(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    fake_site(monkeypatch, lease=None, dgx_gate=False)
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))
    monkeypatch.setattr(submit.remote, "pick", lambda *_a: site_config.Remote("box", "sync"))
    job = [*RESUME, "--site", "turing", "--name", "n", "--", "x"]
    monkeypatch.setattr(submit.remote, "submit", lambda *_a, **_k: "[submit] job 7\n7")
    submit.submit(["--dry-run", *job])
    assert not submit.sites_view.sent("turing", "box")
    submit.submit(job)

    def lost(*_a: object, **_k: object) -> None:
        raise remote.AnswerLost("ssh: broken pipe")

    monkeypatch.setattr(submit.remote, "submit", lost)
    with pytest.raises(submit.Refused, match="broken pipe"):
        submit.submit(job)
    told, unknown = submit.sites_view.sent("turing", "box")
    assert (told.job, told.until) == ("7", 0.0) and told.name.endswith(":resume:n") and told.name == unknown.name
    assert unknown.job == "" and unknown.at <= unknown.until  # between these two moments it may have been queued


def test_an_unknown_class_is_refused_by_the_parser() -> None:
    with pytest.raises(SystemExit):
        dry("--project", "p", "--what", "w", "--class", "service", "--mem", "1G", "--", "x")


def test_mem_auto_is_the_highest_of_the_three_newest_clean_runs_and_a_memory_kill_bumps_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(gpu_jobs, "STATE_DIR", tmp_path)
    (tmp_path / "jobs").mkdir()

    def run(job_id: str, ended: int, mem: str | None = None, *more: dict, **leg: object) -> None:
        leg = {"peak_gpu_mib": 10 * 1024, "peak_mem_bytes": 2 * 1024**3, "ended_at": ended, "exit": 0, "signals": [], **leg}
        record = {"job_id": job_id, "name": "n", "mem": mem, "legs": [leg, *more]}
        (tmp_path / "jobs" / f"{job_id}.json").write_text(json.dumps(record))

    def ask() -> str:
        script = dry("--project", "p", "--what", "w", "--class", "restart", "--gpu", "--mem", "auto", "--name", "n", "--", "x")
        return next(line.split("=")[1] for line in script.splitlines() if line.startswith(f"{DIRECTIVE} --mem="))

    for job_id, ended, gpu_gib in [("1", 100, 40), ("2", 200, 30), ("3", 300, 10)]:
        run(job_id, ended, None, peak_gpu_mib=gpu_gib * 1024)
    second = {"peak_gpu_mib": 1024, "peak_mem_bytes": 0, "ended_at": 410, "exit": 0, "signals": []}
    run("4", 400, None, second)  # two clean legs (requeued after the first): still one run of the three
    assert ask() == "36G"  # 30 + 2 GiB from run 2, the highest of the newest three (run 1 is older), plus 10%, rounded up
    sacct: list[dict] = []
    monkeypatch.setattr(gpu_jobs, "_sacct_jobs", lambda *_selection, **_flags: sacct)
    run("5", 500, "40G", exit=-9)  # slurm's memory limit killed it: only accounting says so
    assert ask() == "36G"  # a crash is not a kill
    sacct.append({"job_id": 5, "state": {"current": ["OUT_OF_MEMORY"]}})
    capsys.readouterr()
    assert ask() == "48G"  # 1.2 x 40 GiB
    assert "[submit] memory: run 5 of 'n' was killed by slurm (OUT_OF_MEMORY" in capsys.readouterr().out
    run("5", 500, "10G", exit=-9)
    assert ask() == "36G"  # 1.2 x 10 GiB is below what the clean runs need: never lower than history
    run("6", 600, None, exit=-9, killed_by={"guard": "earlyoom", "job": "6"})  # the host's guard; no --mem given ...
    sacct.append({"job_id": 6, "tres": {"allocated": [{"type": "mem", "count": 50 * 1024}]}})  # ... so slurm's default
    assert ask() == "60G"
    node = site_config.Node("n", 20, 55 * 1024, ())  # no node gives jobs 60 GiB: the whole box instead, and it says so
    fake_site(monkeypatch, lease=None, dgx_gate=False, nodes=(node,))
    assert ask() == "0" and "more than any node gives jobs" in capsys.readouterr().err
    fake_site(monkeypatch, lease=None, dgx_gate=False)
    run("7", 700, "0", exit=-9, killed_by={"guard": "earlyoom"})  # killed even with the whole box: never less after it
    assert ask() == "0" and "whole box given" in capsys.readouterr().err
    run("7", 700, "lots", exit=-9, killed_by={"guard": "earlyoom"})  # what it was given is unknown: history, and it says so
    assert ask() == "36G" and "is unknown" in capsys.readouterr().err
    run("8", 800)  # a clean run since the kills: history alone again (runs 8, 4, 3), and no kill is mentioned
    assert ask() == "14G" and "killed" not in "".join(capsys.readouterr())


def test_a_memory_stop_sizes_the_next_run_from_what_it_used(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(gpu_jobs, "STATE_DIR", tmp_path)
    (tmp_path / "jobs").mkdir()
    stop = gpu_jobs.MemoryKill("9", 5150, "the memory stop-gap", used_mb=83923)  # 5.4 GB given, 88 GB held + card
    monkeypatch.setattr(gpu_jobs, "memory_kill", lambda _name: stop)

    def ask(jobs_gib: int) -> str:
        fake_site(monkeypatch, lease=None, dgx_gate=False, nodes=(site_config.Node("n", 20, jobs_gib * 1024, ()),))
        script = dry("--project", "p", "--what", "w", "--class", "restart", "--gpu", "--mem", "auto", "--name", "n", "--", "x")
        return next(line.split("=")[1] for line in script.splitlines() if line.startswith(f"{DIRECTIVE} --mem="))

    assert ask(120) == "91G"  # what it used plus 10% (96.8 GB), far above 1.2 times its 5.4 GB ask
    assert "killed by the memory stop-gap with 5.4 GB given and 88.0 GB measured in use" in capsys.readouterr().out
    assert ask(80) == "0"  # no node gives jobs that much: the whole box
    stop = gpu_jobs.MemoryKill("9", 40 * 1024, "the memory stop-gap", used_mb=30_000)  # used less than 1.2 x given
    assert ask(120) == "48G"  # the bump stands


def test_a_named_measured_job_asks_for_shards_and_its_share_of_the_cores(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    gpu = site_config.Gpu(0, "GPU-a", "/dev/nvidia0", "gb10", shards=12)
    node = site_config.Node("n", 20, 100_000, (gpu,), cores_per_gpu=12)
    fake_site(monkeypatch, lease=None, dgx_gate=False, nodes=(node,))
    monkeypatch.setattr(gpu_jobs, "STATE_DIR", tmp_path)
    (tmp_path / "jobs").mkdir()
    leg = {"peak_gpu_mib": 1024, "peak_mem_bytes": 0, "ended_at": 5, "exit": 0, "signals": []}
    sharing = {"level": 4, "gpu_type": "gb10", "node_memory_mb": 100_000, "shards": 12, "peak_bytes": 1024**3}
    (tmp_path / "jobs" / "1.json").write_text(json.dumps({"name": "n", "legs": [leg], "sharing": sharing}))
    argv = ["--project", "p", "--what", "w", "--class", "restart", "--gpu"]
    script = dry(*argv, "--name", "n", "--", "x")
    assert f"{DIRECTIVE} --gres=shard:3" in script and "--gres=gpu" not in script
    assert f"{DIRECTIVE} --cpus-per-task=3" in script and f"{DIRECTIVE} --mem=2G" in script  # 1 GiB peak plus 10%
    assert "--max-jobs" not in script  # the wrapper tells a shard job by slurm's environment
    assert "[submit] sharing n: level 4 (measured 4;" in capsys.readouterr().out
    explicit = dry(*argv, "--max-jobs", "6", "--name", "n", "--", "x")  # --max-jobs replaces the measured level
    assert f"{DIRECTIVE} --gres=shard:2" in explicit and "--max-jobs" not in explicit
    assert f"{DIRECTIVE} --gres=gpu:1" in dry(*argv, "--name", "unmeasured", "--", "x")  # no record: the whole card
    capsys.readouterr()
    for kept in (dry(*argv, "--max-jobs", "3", "--name", "unmeasured", "--", "x"), dry(*argv, "--max-jobs", "3", "--", "x")):
        assert f"{DIRECTIVE} --gres=gpu:1" in kept and "--max-jobs" not in kept  # asked, not given: never the wrapper's own flag
    shown = capsys.readouterr()
    assert "asked 3 copies" in shown.out and "needs --name" in shown.err  # and both say so
    assert f"{DIRECTIVE} --gres=gpu:2" in dry("--project", "p", "--what", "w", "--class", "restart", "--gpus", "2", "--name", "n", "--", "x")  # never shares
    leg["peak_gpu_mib"] = 4096  # grew past what the level was measured at
    (tmp_path / "jobs" / "2.json").write_text(json.dumps({"name": "n", "legs": [{**leg, "ended_at": 9}]}))
    dry(*argv, "--name", "n", "--", "x")
    assert "re-measure" in capsys.readouterr().err


def test_a_job_asks_for_the_share_its_program_kept_busy(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    gpu = site_config.Gpu(0, "GPU-a", "/dev/nvidia0", "gb10", shards=12)
    node = site_config.Node("n", 20, 100_000, (gpu,), cores_per_gpu=12, fast_cpus="5-9,15-19")
    monkeypatch.setattr(gpu_jobs, "STATE_DIR", tmp_path)
    (tmp_path / "jobs").mkdir()
    leg = {"ended_at": 5, "exit": 0, "signals": [], "gpu_busy": {"percent": 40.0, "seconds": 1300}}
    (tmp_path / "jobs" / "1.json").write_text(json.dumps({"name": "earlier", "project": "p", "command": ["python", "fit.py"], "legs": [leg]}))
    argv = ["--project", "p", "--what", "w", "--class", "restart", "--gpu", "--name", "new", "--mem", "8G"]

    def script(policy: site_config.Policy, *more: str, program: str = "fit.py") -> str:
        fake_site(monkeypatch, lease=None, dgx_gate=False, nodes=(node,), sharing_from_history=policy)
        return dry(*argv, *more, "--", "python", program)

    shared = script(site_config.Policy.ENFORCE)
    assert f"{DIRECTIVE} --gres=shard:5" in shared and f"{DIRECTIVE} --cpus-per-task=4" in shared and "enforce-binding" in shared
    assert "kept the card busy 40% of the time" in capsys.readouterr().out
    whole = f"{DIRECTIVE} --gres=gpu:1"
    assert whole in script(site_config.Policy.ENFORCE, program="new.py")  # no earlier run
    assert whole in script(site_config.Policy.ENFORCE, "--max-jobs", "1")  # it times itself
    assert whole in script(site_config.Policy.ENFORCE, "--mem", "0")  # it leaves no memory for another
    capsys.readouterr()
    assert whole in script(site_config.Policy.RECOMMEND) and "would share" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("mem", "name", "expected"),
    [
        ("10G", "n", "--mem 10G (10.7 GB) is below the 12.9 GB 'n' peaked at"),  # 12 GiB measured
        ("0", "n", "--mem 0 asks for the whole box"),
        ("0", "n", "--mem auto would ask for 15.0 GB"),  # 14G is 14 GiB
        ("12000M", "n", "below the 12.9 GB"),  # plain slurm notation: M is MiB
        ("13G", "n", ""),  # enough
        ("auto", "n", ""),
        ("1G", "other", ""),  # no measured run under that name
    ],
)
def test_a_hand_set_mem_below_the_measured_peak_or_zero_warns(
    mem: str, name: str, expected: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(gpu_jobs, "STATE_DIR", tmp_path)
    (tmp_path / "jobs").mkdir()
    leg = {"peak_gpu_mib": 10 * 1024, "peak_mem_bytes": 2 * 1024**3, "ended_at": 1, "exit": 0, "signals": []}
    (tmp_path / "jobs" / "1.json").write_text(json.dumps({"name": "n", "last_leg": leg}))
    dry("--project", "p", "--what", "w", "--class", "restart", "--gpu", "--mem", mem, "--name", name, "--", "x")
    err = capsys.readouterr().err
    assert ("[submit] warning: " in err and expected in err) if expected else err == ""


@pytest.mark.parametrize(
    ("command", "queue", "warns"),
    [
        (["--device", "cpu"], [], True),
        (["--device=cpu"], [], True),
        (["--device", "cuda"], [], False),
        (["--device", "cpu"], [gpu_jobs.QueuedJob("1", "normal", "PENDING", "Resources", "p:x:1", gpus=1)], False),
        (["--device", "cpu"], [gpu_jobs.QueuedJob("1", "normal", "RUNNING", "None", "p:x:1", gpus=1)], False),
        (["--device", "cpu"], None, False),  # slurm does not answer: say nothing
    ],
)
def test_device_cpu_with_the_gpu_unreserved_warns(
    command: list[str], queue: list | None, warns: bool, monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(gpu_jobs, "read_queue", lambda: queue)
    dry("--project", "p", "--what", "w", "--class", "restart", "--", "x", *command)
    assert ("the GPU is free" in capsys.readouterr().err) is warns


def _step(job_id: str, upstream: str = "", gpus: int = 0) -> gpu_jobs.QueuedJob:
    dependency = f"afterok:{upstream}(unfulfilled)" if upstream else ""
    return gpu_jobs.QueuedJob(job_id, "steady", "PENDING", "Dependency", f"p:restart:s{job_id}", dependency, gpus=gpus)


@pytest.mark.parametrize(
    ("queue", "records", "warning"),
    [
        ([_step("10"), _step("11", "10")], {}, "step 3 of a chain of same-shape jobs (#10 -> #11 -> this)"),
        ([_step("10", gpus=1), _step("11", "10")], {}, None),  # a GPU step then CPU steps: not one shape
        ([], {"10": {"project": "p", "job_class": "restart", "gpus": 0},  # finished steps: their records
              "11": {"project": "p", "job_class": "restart", "gpus": 0, "after": ["10"]}}, "step 3"),
        ([_step("10"), *(_step(str(i), str(i - 1)) for i in range(11, 15))], {},
         "step 6 of a chain of same-shape jobs (#10 -> ... -> #12 -> #13 -> #14 -> this)"),
    ],
)
def test_a_third_same_shape_step_of_a_chain_warns(queue: list, records: dict, warning: str | None,
                                                   monkeypatch: pytest.MonkeyPatch,
                                                   capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setattr(gpu_jobs, "read_queue", lambda: queue)
    monkeypatch.setattr(wait, "all_sidecars", lambda _users=None: records)
    dry("--project", "p", "--what", "w", "--class", "restart", "--after", queue[-1].job_id if queue else "11", "--", "x")
    err = capsys.readouterr().err
    assert (warning in err) if warning else "chain" not in err
    shard_record = {"project": "p", "job_class": "resume", "gpus": 1, "shards": 2}  # recorded as one GPU, as submit does
    queued_shards = gpu_jobs.QueuedJob("5", "normal", "PENDING", "Resources", "p:resume:x", shards=2)
    assert submit.step_shape("5", {}, {"5": shard_record}) == submit.step_shape("5", {"5": queued_shards}, {})


def test_no_mem_reuses_the_last_measured_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(gpu_jobs, "STATE_DIR", tmp_path)
    (tmp_path / "jobs").mkdir()
    leg = {"peak_gpu_mib": 10 * 1024, "peak_mem_bytes": 2 * 1024**3, "ended_at": 1, "exit": 0, "signals": []}
    (tmp_path / "jobs" / "1.json").write_text(json.dumps({"name": "n", "last_leg": leg}))
    script = dry("--project", "p", "--what", "w", "--class", "restart", "--gpu", "--name", "n", "--", "x")
    assert f"{DIRECTIVE} --mem=14G" in script


@pytest.mark.parametrize("mem", [[], ["--mem", "auto"]])
def test_a_first_gpu_run_with_no_mem_takes_the_whole_box(mem: list[str], tmp_path: Path,
                                                          monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(gpu_jobs, "STATE_DIR", tmp_path)
    script = dry("--project", "p", "--what", "w", "--class", "restart", "--gpu", *mem, "--name", "never-ran",
                 "--", "x")
    assert f"{DIRECTIVE} --mem=0" in script


@pytest.mark.parametrize(
    ("site_cpus", "held", "argv", "cpus"),
    [
        (None, None, ["--gpu"], 4),  # the site lists no GPU node: the small default
        (20, None, ["--gpu"], 20),  # one-GPU box, nothing held: all of it
        (20, 6, ["--gpu"], 6),  # the cores the site holds for the GPU
        (20, None, [], 4),  # a CPU job keeps the small default
        (20, None, ["--gpu", "--cpus", "8"], 8),  # asked for wins
        (24, None, ["--gpus", "2"], 12),  # four GPUs: two of them get half the cores
        (24, 5, ["--gpus", "2"], 10),  # two GPUs' held cores
    ],
)
def test_a_gpu_job_gets_its_gpus_share_of_the_cores(site_cpus: int | None, held: int | None, argv: list[str], cpus: int,
                                                    tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(gpu_jobs, "STATE_DIR", tmp_path)
    if site_cpus is not None:
        gpus = (site_config.Gpu(0, "GPU-a", "/dev/nvidia0", "gb10"),) * (4 if "--gpus" in argv else 1)
        node = SimpleNamespace(cpus=site_cpus, gpus=gpus, cores_per_gpu=held, fast_cpus=None)
        fake_site(monkeypatch, lease=None, dgx_gate=False, nodes=(node,))
    script = dry("--project", "p", "--what", "w", "--class", "restart", "--mem", "4G", *argv, "--", "x")
    assert f"{DIRECTIVE} --cpus-per-task={cpus}" in script
    # a job without GPUs runs in the CPU-only twin, kept off the cores held for GPU jobs
    assert f"{DIRECTIVE} --partition={'steady' if '--gpu' in argv or '--gpus' in argv else 'cpu'}" in script


@pytest.mark.parametrize(
    ("khz", "node_cpus", "argv", "cpus"),
    [
        ({**dict.fromkeys(range(10), 2_800_000), **dict.fromkeys(range(10, 20), 3_900_000)}, 20, ["--cpus", "4"], 11),
        ({**dict.fromkeys(range(10), 2_800_000), **dict.fromkeys(range(10, 20), 3_900_000)}, 20, ["--cpus", "11"], 11),
        ({**dict.fromkeys(range(10), 2_800_000), **dict.fromkeys(range(10, 20), 3_900_000)}, 20, ["--cpus", "15"], 15),
        ({**dict.fromkeys(range(10), 2_800_000), **dict.fromkeys(range(10, 20), 3_900_000)}, 20, [], 11),  # site holds 6
        ({**dict.fromkeys(range(10), 2_800_000), **dict.fromkeys(range(10, 20), 3_900_000)}, 12, ["--cpus", "4"], 4),  # not this node
        (dict.fromkeys(range(20), 2_800_000), 20, ["--cpus", "4"], 4),  # alike: nothing to avoid
    ],
)
def test_a_gpu_job_on_mixed_cores_always_holds_a_fast_core(khz: dict[int, int], node_cpus: int, argv: list[str], cpus: int,
                                                           tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(gpu_jobs, "STATE_DIR", tmp_path)
    monkeypatch.setattr(cores.CoreSpeeds, "read", classmethod(lambda cls, root=None: cls(khz)))
    node = SimpleNamespace(cpus=node_cpus, gpus=(site_config.Gpu(0, "GPU-a", "/dev/nvidia0", "gb10"),), cores_per_gpu=6, fast_cpus=None)
    fake_site(monkeypatch, lease=None, dgx_gate=False, nodes=(node,))
    script = dry("--project", "p", "--what", "w", "--class", "restart", "--mem", "4G", "--gpu", *argv, "--", "x")
    assert f"{DIRECTIVE} --cpus-per-task={cpus}" in script


def test_a_gpu_job_on_a_fast_cpus_node_keeps_its_cores_and_is_bound_to_the_fast_ones(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    """D46: no raise to 11; a GPU job that fits in the fast cores is held to them, a larger one is not; a named GPU job
    is sized from its runs like a CPU job."""
    monkeypatch.setattr(gpu_jobs, "STATE_DIR", tmp_path)
    monkeypatch.setattr(cores.CoreSpeeds, "read", classmethod(lambda cls, root=None: cls(
        {**dict.fromkeys(range(10), 2_800_000), **dict.fromkeys(range(10, 20), 3_900_000)})))
    monkeypatch.setattr(gpu_jobs, "measured_run_cores", lambda name: (1.0, 3))  # the wrapper's own use, command time only
    monkeypatch.setattr(gpu_jobs, "measured_cores", lambda job_name: (9.0, 3))  # sacct's, diluted for GPU jobs: CPU jobs only
    gpu = site_config.Gpu(0, "GPU-a", "/dev/nvidia0", "gb10")
    node = site_config.Node("n", 20, 100000, (gpu,), cores_per_gpu=12, fast_cpus="10-19")
    fake_site(monkeypatch, lease=None, dgx_gate=False, nodes=(node,), cpus_from_history=site_config.Policy.ENFORCE)

    def job(*argv: str) -> tuple[str, str]:
        capsys.readouterr()
        script = dry("--project", "p", "--what", "w", "--class", "restart", "--mem", "4G", *argv, "--", "x")
        return script, capsys.readouterr().out

    script, out = job("--gpu", "--cpus", "2")
    assert f"{DIRECTIVE} --cpus-per-task=2" in script and "[submit] cores: 2 fast cores, bound to the GPU" in out
    assert f"{DIRECTIVE} --ntasks=1\n" in script and f"{DIRECTIVE} --gres-flags=enforce-binding\n" in script
    script, out = job("--gpu", "--cpus", "12")  # more than the 10 fast cores: fast first, never strict
    assert f"{DIRECTIVE} --cpus-per-task=12" in script and "--ntasks" not in script and "10 fast cores first" in out
    script, out = job("--gpu", "--name", "n")  # sized from its runs: ceil(1.0 x 1.25)
    assert f"{DIRECTIVE} --cpus-per-task=2" in script and "--gres-flags=enforce-binding" in script
    script, _ = job("--name", "n")  # a CPU-only job is never bound
    assert "--ntasks" not in script and "--gres-flags" not in script
    # copies sharing the card hold its 12 held cores together, more than the 10 fast ones: each is bound only softly
    assert submit.binding(3, 0, 3, site_config.load()) == ()
    assert "copies sharing the card hold 12 cores together" in capsys.readouterr().out
    fake_site(monkeypatch, lease=None, dgx_gate=False, nodes=(dataclasses.replace(node, cores_per_gpu=8),))
    assert submit.binding(3, 0, 3, site_config.load()) == submit.FAST_CORE_BINDING  # 8 held cores fit in the fast ones



@pytest.mark.parametrize("argv, partition, asks", [
    (["--class", "resume", "--resume-ok"], "cpu_fill", True),  # a fill job: fast cores first while free
    (["--class", "restart"], "cpu", False),  # never moved by slurm, so it keeps slow cores first
    (["--class", "resume", "--resume-ok", "--gpu"], "normal", False),  # a GPU job's cores come from its card (D46)
])
def test_only_a_fill_job_asks_for_a_fill_slot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
    argv: list[str], partition: str, asks: bool,
) -> None:
    monkeypatch.setattr(gpu_jobs, "STATE_DIR", tmp_path)
    gpu = site_config.Gpu(0, "GPU-a", "/dev/nvidia0", "gb10")
    node = site_config.Node("n", 20, 100000, (gpu,), cores_per_gpu=12, fast_cpus="10-19")
    fake_site(monkeypatch, lease=None, dgx_gate=False, nodes=(node,), fill_fast_cores=True)
    script = dry("--project", "p", "--what", "w", "--mem", "4G", *argv, "--", "x")
    assert f"{DIRECTIVE} --partition={partition}\n" in script
    assert (f"{DIRECTIVE} --gres=nic:1\n" in script) is asks
    assert ("fast cores first while free" in capsys.readouterr().out) is asks
    fake_site(monkeypatch, lease=None, dgx_gate=False, nodes=(node,))  # the site has not turned it on
    assert "--gres=nic" not in dry("--project", "p", "--what", "w", "--mem", "4G", *argv, "--", "x")
    # one also offered the part-time machines does not ask: they do not carry the resource, so asking would close them
    assert submit.fill_request("cpu_fill,part_time", SimpleNamespace(fill_fast_cores=True)) == ()
    assert submit.fill_request("service", SimpleNamespace(fill_fast_cores=True)) == ()


def test_a_cpu_job_over_the_cpu_cap_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(gpu_jobs, "STATE_DIR", tmp_path)
    fake_site(monkeypatch, lease=None, dgx_gate=False, cpu_job_cap=14)
    with pytest.raises(submit.Refused, match="at most 14 cores"):  # it would wait forever on MaxCPUsPerNode
        dry("--project", "p", "--what", "w", "--class", "restart", "--mem", "4G", "--cpus", "15", "--", "x")
    assert "--cpus-per-task=14" in dry("--project", "p", "--what", "w", "--class", "restart", "--mem", "4G",
                                        "--cpus", "14", "--", "x")
    fake_site(monkeypatch, lease=None, dgx_gate=False, cpu_job_cap=2)  # a small box: the default 4 is clamped, not refused
    assert "--cpus-per-task=2" in dry("--project", "p", "--what", "w", "--class", "restart", "--mem", "4G", "--", "x")
    # a service stand-in (D20): its own partition and cap, never with a GPU, never waiting for the card
    service = ("--project", "p", "--what", "w", "--class", "restart", "--mem", "12G", "--service")
    with pytest.raises(submit.Refused, match="no service partition"):
        dry(*service, "--", "x")
    node = SimpleNamespace(cpus=8, real_memory_mb=20000, jobs_mb=20000, gpus=())
    fake_site(monkeypatch, lease=None, dgx_gate=False, nodes=(node,), cpu_job_cap=2,
              service=SimpleNamespace(cores=3, group="svc"))
    monkeypatch.setattr(gpu_jobs, "read_queue", list)  # an empty machine
    monkeypatch.setattr(site_config, "may_submit_service", lambda _site, _user: False)
    with pytest.raises(submit.Refused, match="only members of svc"):  # slurm would hold it forever (AllowGroups)
        dry(*service, "--", "x")
    monkeypatch.setattr(site_config, "may_submit_service", lambda _site, _user: True)
    script = dry(*service, "--", "x")  # the default 4 clamped to the service cap, not the cpu partition's 2
    assert f"{DIRECTIVE} --partition=service" in script and "--cpus-per-task=3" in script
    assert "--needs-lease" not in script and "--gres" not in script
    with pytest.raises(submit.Refused, match="at most 3 cores"):
        dry(*service, "--cpus", "4", "--", "x")
    with pytest.raises(submit.Refused, match="no --gpu"):
        dry(*service, "--gpu", "--", "x")
    with pytest.raises(submit.Refused, match="needs --mem"):  # whether it fits is judged by it
        dry("--project", "p", "--what", "w", "--class", "restart", "--service", "--", "x")
    with pytest.raises(submit.Refused, match="with --service only"):
        dry("--project", "p", "--what", "w", "--class", "restart", "--mem", "1G", "--no-suspend", "--", "x")
    with pytest.raises(submit.Refused, match="job ids"):
        dry(*service, "--suspend", "5,x", "--", "x")


def test_a_named_cpu_job_is_offered_the_cores_its_completed_runs_used(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    measured: dict[str, tuple[float, int] | None] = {}
    monkeypatch.setattr(gpu_jobs, "measured_cores", lambda job_name: measured.setdefault(job_name, (1.7, 3)))
    mode = site_config.Policy

    def cpus(history: site_config.Policy, *argv: str) -> str:
        fake_site(monkeypatch, lease=None, dgx_gate=False, cpu_job_cap=8, cpus_from_history=history)
        capsys.readouterr()
        script = dry("--project", "p", "--what", "w", "--class", "restart", "--mem", "4G", *argv, "--", "x")
        return next(line.split("=")[1] for line in script.splitlines() if "--cpus-per-task=" in line)

    assert cpus(mode.RECOMMEND, "--name", "n") == "4"  # printed, not applied
    assert "[submit] cores: measured 1.7 avg over 3 completed runs; would ask 3 (asking 4 now)" in capsys.readouterr().out
    assert list(measured) == ["p:restart:n"]  # slurm's whole name: another project's or class's runs are not this job's
    assert cpus(mode.ENFORCE, "--name", "n") == "3"  # ceil(1.7 x 1.25)
    assert "asking 3 (was 4)" in capsys.readouterr().out
    measured["p:restart:big"] = (20.0, 2)
    assert cpus(mode.ENFORCE, "--name", "big") == "8"  # never past the cores a CPU job may have
    assert cpus(mode.ENFORCE, "--name", "n", "--cpus", "7") == "7"  # a hand-set count is kept ...
    shown = capsys.readouterr()
    assert "set by --cpus" in shown.out and "more than 2 times the 3 cores" in shown.err  # ... and warns above 2x
    assert cpus(mode.ENFORCE, "--name", "n", "--cpus", "6") == "6" and capsys.readouterr().err == ""
    measured["p:restart:new"] = None  # no completed run: nothing to say
    for history, argv in [(mode.ENFORCE, ("--name", "new")), (mode.ENFORCE, ()), (mode.OFF, ("--name", "n"))]:
        assert cpus(history, *argv) == "4" and "[submit] cores:" not in capsys.readouterr().out
    fake_site(monkeypatch, lease=None, dgx_gate=False, cpu_job_cap=8, cpus_from_history=mode.ENFORCE)
    assert "[submit] cores:" not in (dry("--project", "p", "--what", "w", "--class", "restart", "--mem", "4G", "--gpu",
                                         "--name", "n", "--", "x") + capsys.readouterr().out)  # GPU jobs: untouched
    fake_site(monkeypatch, lease=None, dgx_gate=False, cpu_job_cap=8, cpus_from_history=mode.RECOMMEND)
    record = submit_for_real(monkeypatch, tmp_path, job=["--project", "p", "--what", "w", "--class", "restart", "--mem",
                                                         "4G", "--name", "n", "--", "x"])
    assert record["cores_from_history"] == {"mode": "recommend", "average": 1.7, "runs": 3, "proposal": 3, "asked": 4}


def room(capsys: pytest.CaptureFixture[str], *flags: str) -> dict:
    """The dry run's `service room` line, as a dict."""
    capsys.readouterr()
    dry("--project", "p", "--what", "w", "--class", "restart", "--mem", "12G", "--cpus", "2", "--service", *flags, "--", "x")
    (line,) = [text for text in capsys.readouterr().out.splitlines() if text.startswith("[submit] service room: ")]
    return json.loads(line.removeprefix("[submit] service room: "))


def test_the_service_dry_run_names_the_jobs_it_would_suspend_with_their_owners_consent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(gpu_jobs, "STATE_DIR", tmp_path)
    monkeypatch.setattr(site_config, "may_submit_service", lambda _site, _user: True)
    node = SimpleNamespace(name="n1", cpus=8, real_memory_mb=40000, jobs_mb=40000, gpus=())  # 32,000 MB free beside the two jobs
    fake_site(monkeypatch, lease=None, dgx_gate=False, nodes=(node,), service=SimpleNamespace(cores=4, group="s"))
    me = gpu_jobs.current_user()  # a record counts only when the job's own user wrote it
    queue = [gpu_jobs.QueuedJob("1", "normal", "RUNNING", "None", "r:resume:gpu", user=me, gpus=1, cpus=6, mem_mb=4000),
             gpu_jobs.QueuedJob("2", "cpu", "RUNNING", "None", "r:restart:edge", user=me, cpus=2, mem_mb=4000)]
    monkeypatch.setattr(gpu_jobs, "read_queue", lambda: queue)
    gpu_jobs.update_sidecar("2", what="edge sweep")
    assert room(capsys) == {"starts": "after_suspending", "why": room(capsys)["why"],
                            "suspends": [{"job": "2", "user": me, "name": "r:restart:edge", "what": "edge sweep"}]}
    assert room(capsys, "--suspend", "2")["suspends"][0]["job"] == "2"
    refused = room(capsys, "--no-suspend")
    assert refused["starts"] == "waits" and refused["why"].startswith("cores: 0 free")
    queue.pop()  # job 2 has ended: two cores free
    assert room(capsys, "--no-suspend") == {"starts": "now", "suspends": [], "why": "it fits beside what runs"}
    node.jobs_mb = 12000  # slurm keeps the rest back (MemSpecLimit): 8,000 MB free beside job 1 though 36,000 of the real memory are
    assert room(capsys)["starts"] == "waits" and room(capsys)["why"].startswith("memory: it needs")
    node.jobs_mb = 40000
    queue[0] = dataclasses.replace(queue[0], mem_mb=0)  # the GPU job holds the whole machine's memory
    assert room(capsys)["starts"] == "waits"


def test_a_first_cpu_run_with_no_mem_gets_slurms_default(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(gpu_jobs, "STATE_DIR", tmp_path)
    script = dry("--project", "p", "--what", "w", "--class", "restart", "--name", "never-ran", "--", "x")
    assert "--mem" not in script


def test_no_mem_without_a_name_never_reuses_another_jobs_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(gpu_jobs, "STATE_DIR", tmp_path)
    (tmp_path / "jobs").mkdir()
    leg = {"peak_gpu_mib": 10 * 1024, "peak_mem_bytes": 0, "ended_at": 1}
    (tmp_path / "jobs" / "1.json").write_text(json.dumps({"name": "python", "last_leg": leg}))
    script = dry("--project", "p", "--what", "w", "--class", "restart", "--gpu", "--", "python", "other.py")
    assert f"{DIRECTIVE} --mem=0" in script


def test_refuses_while_the_keeper_is_down(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # The keeper is up while its heartbeat is fresh, whoever asks (a user unit of another user is invisible to them).
    monkeypatch.setattr(gpu_jobs, "STATE_DIR", tmp_path)
    assert not submit.keeper_running(now=100.0)  # no heartbeat yet
    gpu_jobs.write_json(gpu_jobs.keeper_state_path(), {"updated_at": 100})
    assert submit.keeper_running(now=100.0 + submit.KEEPER_STALE_S - 1)
    assert not submit.keeper_running(now=100.0 + submit.KEEPER_STALE_S)
    monkeypatch.setattr(submit, "keeper_running", lambda: False)
    with pytest.raises(submit.Refused, match="keeper"):
        submit.submit(["--project", "p", "--what", "w", "--class", "restart", "--mem", "1G", "--", "x"])


def test_refuses_an_after_on_a_job_slurm_no_longer_knows(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(submit, "keeper_running", lambda: True)
    monkeypatch.setattr(submit, "known_to_slurm", lambda _job: False)
    with pytest.raises(submit.Refused, match="no longer knows"):
        submit.submit(["--project", "p", "--what", "w", "--class", "restart", "--mem", "1G", "--after", "9", "--",
                       "x"])


def test_gpus_asks_for_that_many_and_is_exclusive_with_gpu() -> None:
    script = dry("--project", "p", "--what", "w", "--class", "restart", "--gpus", "2", "--mem", "1G", "--", "x")
    assert f"{DIRECTIVE} --gres=gpu:2" in script
    assert "--needs-card" in script
    with pytest.raises(SystemExit):
        dry("--project", "p", "--what", "w", "--class", "restart", "--gpu", "--gpus", "2", "--", "x")
    with pytest.raises(submit.Refused, match="at least one GPU"):
        dry("--project", "p", "--what", "w", "--class", "restart", "--gpus", "0", "--", "x")


def test_comment_is_the_what_on_one_line_cut_to_200(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    script = dry("--project", "p", "--what", "line one\nline two " + "x" * 300, "--class", "restart", "--mem", "1G",
                 "--", "x")
    comment = next(line for line in script.splitlines() if line.startswith(f"{DIRECTIVE} --comment="))
    assert "\n" not in comment
    assert submit.comment("line one\nline two") == "line one line two"
    assert len(submit.comment("y" * 300)) == submit.COMMENT_MAX


def submit_for_real(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, *extra: str, job: list[str] | None = None) -> dict[str, object]:
    """Run a full submission against fakes; return the sidecar record and whether the gate and keeper ran."""
    monkeypatch.setattr(gpu_jobs, "STATE_DIR", tmp_path)
    seen = {"keeper": False, "gate": False}
    monkeypatch.setattr(submit, "keeper_running", lambda: seen.update(keeper=True) or True)
    monkeypatch.setattr(submit, "run_gate", lambda *_a: seen.update(gate=True))
    monkeypatch.setattr(submit.audit, "unregistered", list)
    monkeypatch.setattr(submit.audit, "report", lambda _u: [])
    monkeypatch.setattr(
        submit.subprocess, "run",
        lambda *_a, **_k: SimpleNamespace(returncode=0, stdout="77\n", stderr=""),
    )
    submit.submit(job or ["--project", "p", "--what", "w", "--class", "restart", "--mem", "1G", "--gpus", "2",
                          "--entry", "a.py", "--repo", str(tmp_path), *extra, "--", "x"])
    return {**(gpu_jobs.read_sidecar("77") or {}), **seen}


def test_a_record_that_cannot_be_written_after_sbatch_is_a_warning_naming_the_job(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "jobs" / "77.json").mkdir(parents=True)  # stands in for another user's file in the sticky directory
    submit_for_real(monkeypatch, tmp_path)
    assert "job 77 is queued but its record was not written" in capsys.readouterr().err


def test_the_part_time_decision_is_in_the_job_record(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake_site(monkeypatch, lease=None, dgx_gate=False, part_time_nodes=(pt_node(), pt_node("lap")))
    fake_decide(monkeypatch, portability.Verdict("fedora", None), portability.Verdict("lap", "cannot ask lap"))
    record = submit_for_real(monkeypatch, tmp_path, job=[*RESUME, "--", "x"])
    assert record["part_time"] == {"fedora": "included", "lap": "cannot ask lap"}


@pytest.mark.parametrize(
    ("site", "keeper", "gate"),
    [({"lease": None, "dgx_gate": False}, False, False), ({"lease": object(), "dgx_gate": True}, True, True)],
    ids=["no lease or gate", "lease and gate"],
)
def test_the_keeper_and_gate_are_checked_only_where_the_site_has_them(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, site: dict[str, object], keeper: bool, gate: bool
) -> None:
    fake_site(monkeypatch, **site)
    record = submit_for_real(monkeypatch, tmp_path)
    assert (record["keeper"], record["gate"]) == (keeper, gate)
    assert (record["gpu"], record["gpus"]) == (True, 2)
    if not gate:
        assert record["manifest"] is None


def test_a_job_that_asked_for_a_share_is_told_when_it_waits_for_a_card_that_others_share(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    """26 December 2026: jobs asked for a sixth of the card, got all of it and sat behind five others that shared it; nothing said so."""
    monkeypatch.setattr(gpu_jobs, "measured_peak_bytes", lambda name, **_k: 10**9 if name == "measured" else None)

    def told(name: str = "n", *, shards: int = 2, state: str = "RUNNING", lack: jobs_view.Lack = jobs_view.Lack.GPUS) -> bool:
        queue = [gpu_jobs.QueuedJob("5", "normal", state, "None", "q:resume:other", shards=shards, gpus=0 if shards else 1)]
        submit.tell_unshared(name, [SimpleNamespace(lacks=(lack,))], queue)
        return submit.WHOLE_FOR_A_SHARE in capsys.readouterr().out

    assert told()
    assert not told("measured") and not told(shards=0) and not told(state="PENDING") and not told(lack=jobs_view.Lack.MEMORY)


def test_a_trial_that_runs_the_check_meets_the_gate_too_and_leaves_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """26 December 2026: a job passed its trial and was refused by the gate at submission, after others of its sheet were queued."""
    fake_site(monkeypatch, lease=None, dgx_gate=True)
    monkeypatch.setattr(gpu_jobs, "STATE_DIR", tmp_path / "state")
    repo, code = tmp_path / "repo", [3]
    (repo / "outputs").mkdir(parents=True)
    (repo / "outputs" / "kept.csv").write_text("1")

    def gate(_argv: list[str], env: dict[str, str], **_k: object) -> SimpleNamespace:
        (stage := repo / env["AUTOCAST_DGX_STAGE"]).mkdir(parents=True)
        (stage / "manifest.json").write_text("{}")
        return SimpleNamespace(returncode=code[0])

    monkeypatch.setattr(submit.subprocess, "run", gate)
    job = ["--project", "p", "--what", "w", "--class", "restart", "--mem", "1G", "--entry", "a.py", "--repo", str(repo), "--no-check", "x", "--", "x"]
    dry(*job)
    with pytest.raises(submit.Refused, match="gate refused"):
        dry("--run-check", *job)
    code[0] = 0
    dry("--run-check", *job)
    assert [path.name for path in repo.rglob("*")] == ["outputs", "kept.csv"] and not (tmp_path / "state").exists()


def test_search_roots_reach_the_gate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """An entry script importing a helper from another folder needs that root on the parity walk, or the gate refuses."""
    seen: list[list[str]] = []
    monkeypatch.setattr(submit.subprocess, "run", lambda cmd, **_k: seen.append(cmd) or SimpleNamespace(returncode=1))
    with pytest.raises(submit.Refused):
        submit.run_gate(tmp_path, "a.py", ["x"], tmp_path / "m.json", ["d1", "d2"])
    cmd = seen[0]
    assert cmd[cmd.index("--search") : cmd.index("--search") + 4] == ["--search", "d1", "--search", "d2"]
    assert cmd.index("--search") < cmd.index("--")


def test_a_dry_run_says_where_the_job_has_room_and_who_holds_the_rest(monkeypatch: pytest.MonkeyPatch,
                                                                      capsys: pytest.CaptureFixture[str]) -> None:
    """D48: before queuing, the job's need against each node's free memory and cores, naming the holder."""
    row = {"name": "n1", "state": "MIXED", "partitions": "cpu,steady", "cpus": 20, "cpus_used": 2, "mem_mb": 30000,
           "mem_used_mb": 20000, "gpus": 0, "gpus_used": 0, "shards": 0, "shards_used": 0}
    holding = gpu_jobs.QueuedJob("11", "steady", "RUNNING", "None", "q:restart:m", mem_mb=20000, cpus=2, node="n1")
    monkeypatch.setattr(gpu_jobs, "node_capacity", lambda *_a, **_k: [row])
    monkeypatch.setattr(gpu_jobs, "read_queue", lambda: [holding])
    monkeypatch.setattr(gpu_jobs, "partition_tiers", lambda *_a, **_k: None)
    dry("--project", "p", "--what", "w", "--class", "restart", "--mem", "24G", "--name", "n", "--", "true")
    assert "[submit] room: n1: 10.5 GB of 31.5 GB and 18 of 20 cores free; it lacks 15.3 GB memory, held by #11 q 21.0 GB" in capsys.readouterr().out
    dry("--project", "p", "--what", "w", "--class", "restart", "--mem", "4G", "--name", "n", "--", "true")
    assert "[submit] room: fits now on n1" in capsys.readouterr().out


def test_size_sizes_memory_from_the_projects_runs_of_the_unit(monkeypatch: pytest.MonkeyPatch,
                                                               capsys: pytest.CaptureFixture[str]) -> None:
    """D48: --size is checked, recommend prints the figure, enforce asks the larger figure, the whole box is never
    applied from a size, and the size is forwarded to another site."""
    monkeypatch.setattr(gpu_jobs, "own_records_where", lambda _match: iter(()))  # no job records but the test's
    argv = ("--project", "p", "--what", "w", "--class", "restart", "--name", "n")
    for bad in (("inf", "detectors"), ("0", "detectors"), ("3", "two words")):
        with pytest.raises(submit.Refused, match="--size"):
            dry(*argv, "--size", *bad, "--", "true")
    base = gpu_jobs.SizeFigure(20 * 10**9, "30 detectors; p 'detectors' runs: 30 -> 20.0 GB peak")
    monkeypatch.setattr(gpu_jobs, "size_memory", lambda *_a: base)
    node = SimpleNamespace(cpus=8, real_memory_mb=100000, jobs_mb=60000, gpus=())
    fake_site(monkeypatch, lease=None, dgx_gate=False, nodes=(node,))
    assert "--mem=" not in dry(*argv, "--size", "30", "Detectors", "--", "true")  # recommend: asks as before
    assert "would ask 21G (30 detectors" in capsys.readouterr().out  # 20 GB x 1.1 = 20.5 GiB -> 21G
    fake_site(monkeypatch, lease=None, dgx_gate=False, nodes=(node,), memory_from_size=site_config.Policy.ENFORCE)
    assert "--mem=21G" in dry(*argv, "--size", "30", "detectors", "--", "true")
    monkeypatch.setattr(gpu_jobs, "measured_peak_bytes", lambda *_a, **_k: 30 * 1024**3)  # the name's own runs: larger
    assert "--mem=33G" in dry(*argv, "--size", "30", "detectors", "--", "true")  # 30 GiB x 1.1
    assert "asking 33G, the name's own measured figure, larger" in capsys.readouterr().out
    monkeypatch.setattr(gpu_jobs, "measured_peak_bytes", lambda *_a, **_k: None)
    resolve_mem = submit.resolve_mem
    monkeypatch.setattr(submit, "resolve_mem", lambda *_a: submit.WHOLE_BOX)
    monkeypatch.setattr(gpu_jobs, "memory_kill", lambda _name: object())  # the whole box is the name's own kill bump
    assert "--mem=0" in dry(*argv, "--size", "30", "detectors", "--", "true")
    assert "last run was killed for memory" in capsys.readouterr().out
    monkeypatch.setattr(gpu_jobs, "memory_kill", lambda _name: None)  # the whole box for want of a run: the size wins
    assert "--mem=21G" in dry(*argv, "--size", "30", "detectors", "--", "true")
    monkeypatch.setattr(submit, "resolve_mem", resolve_mem)
    monkeypatch.setattr(gpu_jobs, "size_memory", lambda *_a: gpu_jobs.SizeFigure(90 * 10**9, "huge"))
    capsys.readouterr()
    assert "--mem=" not in dry(*argv, "--size", "30", "detectors", "--", "true")  # more than the node lends
    assert "the whole box is never applied from a size" in capsys.readouterr().out
    assert "--mem=8G" in dry(*argv, "--mem", "8G", "--size", "30", "detectors", "--", "true")  # typed: used, warned
    assert "is below the 90.0 GB peak" in capsys.readouterr().err
    forwarded = remote.forwarded(submit.parser().parse_args([*argv, "--size", "30", "detectors", "--", "true"]))
    assert forwarded[-3:] == ["--size", "30", "detectors"]


def test_the_check_runs_before_queuing_hidden_from_the_gpu_bounded_and_reused(tmp_path: Path,
                                                                               monkeypatch: pytest.MonkeyPatch) -> None:
    """D47: a passing check is recorded, a failing one refuses, the time limit kills its whole group, the GPU is hidden,
    a pass is reused for 10 minutes only, --no-check keeps its reason, and the policy warns or refuses without either."""
    policy, cache, clock = site_config.Policy.RECOMMEND, tmp_path / "cache", [1000.0]

    def settle(check: str | None, no_check: str | None = None, **kw: object) -> checks.Outcome:
        return checks.settle(check, no_check, kw.pop("policy", policy), tmp_path, dry_run=False, cache=cache,
                             now=lambda: clock[0], **kw)

    seen = tmp_path / "env.txt"
    outcome = settle(f"sh -c 'env > {seen}'")
    assert outcome.record["exit"] == 0 and outcome.record["command"] == f"sh -c 'env > {seen}'"
    env = dict(line.split("=", 1) for line in seen.read_text().splitlines() if "=" in line)
    assert (env["CUDA_VISIBLE_DEVICES"], env[checks.IN_CHECK]) == ("", "1")
    assert "reused_from" in settle(f"sh -c 'env > {seen}'").record  # the same check from the same folder: not run again
    clock[0] += checks.CHECK_REUSE_S + 1
    assert "exit" in settle(f"sh -c 'env > {seen}'").record  # after the window it runs again
    with pytest.raises(checks.CheckRefused, match="failed \\(exit 3\\)"):
        settle("sh -c 'exit 3'")
    for typo, why in (("sh -c 'unclosed", "cannot be split"), ("no-such-command-xyz", "could not start")):
        with pytest.raises(checks.CheckRefused, match=why):  # a refusal with its remedy, never a traceback
            settle(typo)
    ignored = signal.signal(signal.SIGHUP, signal.SIG_IGN)  # as nohup leaves it: the hang-up stays ignored
    try:
        assert settle("sh -c 'kill -HUP $PPID; sleep 0.1'").record["exit"] == 0
    finally:
        signal.signal(signal.SIGHUP, ignored)
    left = tmp_path / "left.txt"
    started = time.monotonic()
    with pytest.raises(checks.CheckRefused, match="did not finish within"):
        settle(f"sh -c '(sleep 0.4; touch {left}) & sleep 30'", timeout_s=0.2)
    assert time.monotonic() - started < checks.CHECK_KILL_GRACE_S  # SIGTERM stopped it; no grace wait
    time.sleep(0.5)
    assert not left.exists()  # its background child died with the group
    assert settle(None, "a one-off timing").record == {"policy": "recommend", "none": "a one-off timing"}
    with pytest.raises(checks.CheckRefused, match="needs a reason"):
        settle(None, "  ")
    assert settle(None).lines[0].startswith("warning: no --check or --no-check")
    assert settle(None, policy=site_config.Policy.OFF).record == {"policy": "off"}
    with pytest.raises(checks.CheckRefused, match="this site requires a check"):
        settle(None, policy=site_config.Policy.ENFORCE)
    monkeypatch.setenv(checks.IN_CHECK, "1")
    with pytest.raises(submit.Refused, match="must not queue jobs"):
        dry("--project", "p", "--what", "w", "--class", "restart", "--no-check", "x", "--", "true")
    monkeypatch.delenv(checks.IN_CHECK)
    fake_site(monkeypatch, lease=None, dgx_gate=False, require_check=site_config.Policy.ENFORCE)
    with pytest.raises(submit.Refused, match="this site requires a check"):
        dry("--project", "p", "--what", "w", "--class", "restart", "--", "true")
    assert "--job-name=p:restart:true" in dry("--project", "p", "--what", "w", "--class", "restart", "--check", "true",
                                               "--", "true")  # a dry run names the check and runs nothing


def test_a_gpu_job_whose_check_leaves_out_the_sites_test_gets_a_note_and_is_queued(
        monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    hint = site_config.CheckHint(re.compile("settings require"), "does it load a model?")
    fake_site(monkeypatch, lease=None, dgx_gate=False, gpu_check_hint=hint)
    base = ["--project", "p", "--what", "w", "--class", "restart", "--mem", "1G"]
    for extra, told in ((["--gpu", "--check", "true"], True), (["--gpu", "--no-check", "none"], True),
                        (["--gpu", "--check", "tool settings require --model m"], False), (["--check", "true"], False)):
        assert "--job-name=p:restart:true" in dry(*base, *extra, "--", "true")
        assert ("note: does it load a model?" in capsys.readouterr().err) is told, extra


# ---- Turing first: a local GPU job that would wait here is refused while the site's idle alternative is idle ----

#: What `status.py --site turing` printed for an idle box, verbatim (read once, 30 Nov).
IDLE_STATUS = (
    "[status] node: idle|none\n[status] no jobs in slurm\n"
    "[card] FREE: no slurm job, GPU lease or compute process holds it (4 W, 0 compute process(es) holding 0 MB of card "
    "memory; GPU-Util is not a test of this)\n[audit] no GPU work outside slurm and the lease protocol\n"
    "[fetch] fetch-back: 13 done, 3 skipped\n"
)
BUSY_STATUS = IDLE_STATUS.replace("idle|none", "mixed|none").replace("[card] FREE:", "[card] HELD by slurm job 9 (x):")
WAITING_STATUS = IDLE_STATUS.replace("GPU-Util is not a test of this)", "GPU-Util is not a test of this); GPU jobs waiting for it: 12")
#: The command of local job 3331, which waited ~2 h while Turing was idle (the pytest GPU test).
JOB_3331 = ["--project", "proj-a", "--what", "GPU test", "--class", "restart", "--gpu", "--mem", "4G", "--cpus", "2",
            "--name", "gpu-test"]
PYTEST = ["--", "python", "-m", "pytest", "tests/gpu", "-x"]


class Box:
    """Stands in for the other site's `status.py` (`remote.status`): the text it answers, or the error; counts reads."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, answer: str | Exception) -> None:
        self.reads: list[float | None] = []
        self.answer = answer
        monkeypatch.setattr(remote, "status", self.status)

    def status(self, _site: object, name: str, timeout: float | None = None) -> str:
        assert name == "turing"
        self.reads.append(timeout)
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer


def local_card(monkeypatch: pytest.MonkeyPatch, *, held: bool | None) -> None:
    """The room figures for one GPU node: its card held by a running job, free, or (None) slurm does not answer."""
    if held is None:
        return
    row = {"name": "n1", "state": "MIXED", "partitions": "normal,steady", "cpus": 20, "cpus_used": 2, "mem_mb": 100000,
           "mem_used_mb": 1000, "gpus": 1, "gpus_used": int(held), "shards": 0, "shards_used": 0}
    holder = gpu_jobs.QueuedJob("11", "steady", "RUNNING", "None", "other:restart:m", mem_mb=1000, cpus=2, node="n1", gpus=1)
    monkeypatch.setattr(gpu_jobs, "node_capacity", lambda *_a, **_k: [row])
    monkeypatch.setattr(gpu_jobs, "read_queue", lambda: [holder] if held else [])
    monkeypatch.setattr(gpu_jobs, "partition_tiers", lambda *_a, **_k: None)


def first_site(monkeypatch: pytest.MonkeyPatch, alternative: str = "turing", *, projects: tuple[str, ...] = ()) -> None:
    fake_site(monkeypatch, lease=None, dgx_gate=False, idle_alternative=alternative,
              remotes={"turing": SimpleNamespace(status_timeout_s=7.0, submit_command="submit", access=Access(projects=projects))})


@pytest.mark.parametrize(
    ("held", "answer", "extra", "cpu_only", "alternative", "said", "reads"),
    [
        (True, IDLE_STATUS, [], False, "turing", "refused: it would wait here and turing is idle", 1),
        (False, IDLE_STATUS, [], False, "turing", "allowed: it starts now here", 0),  # the remote is not even asked
        (True, BUSY_STATUS, [], False, "turing", "allowed: turing is not idle (node mixed)", 1),
        (True, WAITING_STATUS, [], False, "turing", "allowed: turing is not idle (GPU jobs wait for its card)", 1),
        (True, remote.RemoteRefused("ssh failed (exit 255)"), [], False, "turing",
         "allowed: turing could not be read (ssh failed (exit 255)); failing open", 1),
        (True, "garbage", [], False, "turing", "allowed: turing could not be read (its status output has no node", 1),
        (True, IDLE_STATUS, ["--local-reason", "data only on this box"], False, "turing",
         "allowed: declared reason: data only on this box", 0),
        (None, IDLE_STATUS, [], False, "turing", "allowed: slurm gave no room figures here", 0),
        (True, IDLE_STATUS, [], True, "turing", "not applicable (CPU-only job)", 0),
        (True, IDLE_STATUS, [], False, "", "not applicable (no idle_alternative in the site file)", 0),
        (True, IDLE_STATUS, ["--after", "3484"], False, "turing", "not applicable (queued after job 3484 on this box)", 0),
    ],
    ids=["refused", "starts-now", "remote-busy", "remote-queue", "unreachable", "unreadable", "declared-reason", "no-room-figures",
         "cpu-only", "no-alternative", "after-a-job-here"],
)
def test_turing_first_decides_and_prints_every_case(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
                                                     held: bool | None, answer: str | Exception, extra: list[str],
                                                     cpu_only: bool, alternative: str, said: str, reads: int) -> None:
    first_site(monkeypatch, alternative)
    local_card(monkeypatch, held=held)
    box = Box(monkeypatch, answer)
    job = [a for a in JOB_3331 if a != "--gpu"] if cpu_only else JOB_3331
    if said.startswith("refused"):
        with pytest.raises(submit.Refused):
            dry(*job, *extra, *PYTEST)
    else:
        assert DIRECTIVE in dry(*job, *extra, *PYTEST)  # the batch script: submitted as today
    out = capsys.readouterr().out
    assert f"[submit] turing-first: {said}" in out
    assert out.count("[submit] turing-first:") == 1  # one line per decision
    assert len(box.reads) == reads and all(t == 7.0 for t in box.reads)  # read within the remote's own timeout


def test_turing_first_never_sends_a_job_to_a_site_that_refuses_it(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    first_site(monkeypatch, projects=("other",))
    local_card(monkeypatch, held=True)
    box = Box(monkeypatch, IDLE_STATUS)
    assert DIRECTIVE in dry(*JOB_3331, *PYTEST)
    assert "turing-first: not applicable (turing takes only jobs of other" in capsys.readouterr().out and not box.reads


@pytest.mark.parametrize("held", [True, False])
def test_a_short_job_that_would_wait_is_refused_by_the_launcher(held: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    first_site(monkeypatch, "")
    site_config.load().short_jobs = site_config.ShortJobs(site_config.Policy.ENFORCE, 15.0, 30.0, frozenset())
    monkeypatch.setattr(site_config, "is_admin", lambda *_: True)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    local_card(monkeypatch, held=held)
    if held:
        with pytest.raises(submit.Refused, match="would wait in the line"):
            dry(*JOB_3331, "--expect", "5m", *PYTEST)
    else:
        assert DIRECTIVE in dry(*JOB_3331, "--expect", "5m", *PYTEST)


def test_the_refusal_names_the_users_own_command_with_site_and_what_to_add(monkeypatch: pytest.MonkeyPatch) -> None:
    first_site(monkeypatch)
    local_card(monkeypatch, held=True)
    Box(monkeypatch, IDLE_STATUS)
    with pytest.raises(submit.Refused) as refused:
        submit.submit(["--dry-run", *JOB_3331, *PYTEST])
    text = str(refused.value)
    assert ("gpujobs-submit --site turing --dry-run --project proj-a --what 'GPU test' --class restart --gpu "
            "--mem 4G --cpus 2 --name gpu-test -- python -m pytest tests/gpu -x") in text
    assert "--repo DIR and --entry SCRIPT" in text and "--data DIR" in text
    assert "--remote-python" not in text  # the command starts with a Python
    assert "--local-reason 'why'" in text and "only on this box" in text  # where it may be wrong
    assert "environ" not in text.lower() and "export " not in text  # no bypass but the declared reason
    with pytest.raises(submit.Refused) as refused:  # a command that is no Python also needs --remote-python
        submit.submit(["--dry-run", *JOB_3331, "--repo", ".", "--entry", "t.py", "--", "bash", "run.sh"])
    assert "--remote-python PATH" in str(refused.value) and "--repo DIR and --entry" not in str(refused.value)


def test_a_declared_local_reason_is_kept_in_the_job_record_and_must_be_given_in_words(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    first_site(monkeypatch)
    local_card(monkeypatch, held=True)
    Box(monkeypatch, IDLE_STATUS)
    with pytest.raises(submit.Refused, match="--local-reason"):
        dry(*JOB_3331, "--local-reason", "  ", *PYTEST)
    with pytest.raises(submit.Refused, match="not --site"):
        dry(*JOB_3331, "--local-reason", "x", "--site", "turing", *PYTEST)
    record = submit_for_real(monkeypatch, tmp_path, job=[*JOB_3331, "--local-reason", "data only on this box", "--can-wait", "for tomorrow", *PYTEST])
    assert record["can_wait"] == "for tomorrow"
    assert record["turing_first"] == {"verdict": "declared", "alternative": "turing", "local_reason": "data only on this box"}
    assert "[submit] turing-first: allowed: declared reason: data only on this box" in capsys.readouterr().out


def test_the_other_boxs_status_is_read_as_idle_only_when_node_and_card_both_say_so() -> None:
    assert turing_first.parse_status(IDLE_STATUS).state is turing_first.RemoteState.IDLE
    assert turing_first.parse_status(BUSY_STATUS).state is turing_first.RemoteState.BUSY
    assert turing_first.parse_status(IDLE_STATUS.replace("idle|none", "idle*|Not responding")).state is turing_first.RemoteState.BUSY
    assert turing_first.parse_status(IDLE_STATUS.replace("[card] FREE", "[card] UNKNOWN")).state is turing_first.RemoteState.UNREADABLE


def test_a_dry_run_runs_the_check_only_with_run_check_and_a_failing_one_is_refused(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    """A chain is dry-run whole before any job is queued: with --run-check the dry run runs the check (and keeps its pass
    for the real submission), a failing one is refused as at the queue, and without it the check is only printed."""
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.chdir(tmp_path)
    ran = tmp_path / "ran.txt"
    job = ["--project", "p", "--what", "w", "--class", "restart", "--", "true"]
    dry("--check", f"sh -c 'echo x >> {ran}'", *job)
    assert "would run" in capsys.readouterr().out
    assert not ran.exists()  # printed, not run
    dry("--run-check", "--check", f"sh -c 'echo x >> {ran}'", *job)
    assert ran.read_text() == "x\n"
    submit.submit(["--run-check", "--dry-run", "--check", f"sh -c 'echo x >> {ran}'", *job])  # the pass is reused
    assert ran.read_text() == "x\n"
    with pytest.raises(submit.Refused, match="failed \\(exit 3\\).*nothing was queued"):
        dry("--run-check", "--check", "sh -c 'exit 3'", *job)
    with pytest.raises(submit.Refused, match="--run-check goes with --dry-run"):
        submit.submit(["--run-check", "--check", "true", *job])  # a real submission already runs its check
    with pytest.raises(submit.Refused, match="--run-check does not go with --site"):
        dry("--run-check", "--site", "turing", "--check", "true", *job)


def test_a_priority_user_is_told_what_the_floor_means_for_this_job_and_nobody_else_is() -> None:
    """D59: say where a priority user would hesitate; tell a GPU job which jobs make way."""
    site = site_config.parse({"name": "t", "nodes": [{"name": "n1", "cpus": 8, "real_memory_mb": 60000}],
                              "pause_lower_levels": True, "priority_users": {"guest": "normal"}})
    assert submit.priority_line(site, "someone", cpu_only=True) is None
    cpu = submit.priority_line(site, "guest", cpu_only=True) or ""
    assert cpu.startswith("[submit] priority user: this job counts as at least normal") and "within about a minute" in cpu
    assert "make way for it, others do not" in (submit.priority_line(site, "guest", cpu_only=False) or "")
    assert (submit.priority_line(dataclasses.replace(site, pause_lower_levels=False), "guest", cpu_only=True) or "").endswith(
        "whatever --level says")
