"""A job for the best machine that is free: handed in through `submit.py`, then looked after by the placer, against a stand-in slurm."""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import subprocess
import time
from collections.abc import Callable
from datetime import date
from pathlib import Path
from types import SimpleNamespace

import busy
import gpu_jobs
import jobs_view
import levels
import machines
import pauses
import pytest
import remote
import site_config
import sites_view
import slurm_release
import specs
import submit
from conftest import a_reading, a_record
from outside import book, files, slurm_job, submission
from outside.arrivals import Arrivals
from outside.driver import End, Spell
from outside.lenders import ANY_GPU, CORES
from outside.provider import PROJECT, Credit
from outside.slurm_job import WISH, SlurmJob
from placement import hand_in, placer, places, record
from placement.placer import Pass
from placement.rules import HOUR_S, Paid

ME = gpu_jobs.current_user()
#: Milliseconds a step of the larger network, as measured on 24 December 2026.
MS = {"here": 49.9, "A100": 17.5, "L4": 38.0, "T4": 64.6}
KINDS = tuple(site_config.Accelerator(name, site_config.Runs.CUDA, 4, 50.0, memory, rate=rate) for name, memory, rate in (("A100", 43, 9.67), ("L4", 24, 2.73), ("T4", 16, 1.32)))
PAID = site_config.Outside(site_config.OutsideKind.COLAB, KINDS, max_open=2, cheap=("L4", "T4"))
FREE = dataclasses.replace(PAID, spend_required=False, accelerators=(dataclasses.replace(KINDS[2], rate=0.0),), cheap=())


def marked(extra: str) -> dict[str, object]:
    """What slurm's mark on a job says, as `gpu_jobs.parse_squeue` reads it."""
    name = extra.removeprefix(site_config.OUTSIDE_MARK)
    return {"outside": "" if name == site_config.NOWHERE else name, "nowhere": name == site_config.NOWHERE}


class World:
    """Slurm, the services' last answers and the clock."""

    def __init__(self, repo: Path, site: site_config.Site) -> None:
        self.repo, self.site, self.jobs, self.now, self.number = repo, site, {}, time.time(), 100
        self.gpu_free, self.left, self.refuse_updates = True, {"paid": 100.0, "free": 30.0}, False
        self.core_free, self.version, self.keeps_gpu = True, (26, 11, 1), False
        self.cores_free = True  # for more than a driver's one
        self.asked: list[list[str]] = []
        self.parts_free = 0

    # slurm
    def queue(self) -> list[gpu_jobs.QueuedJob]:
        return list(self.jobs.values())

    def rooms(self, *_: object) -> Callable[[jobs_view.Need], list[jobs_view.NodeRoom]]:
        no_gpu, no_core = () if self.gpu_free else (jobs_view.Lack.GPUS,), () if self.core_free else (jobs_view.Lack.PARTITION_CORES,)
        return lambda need: [jobs_view.NodeRoom("n1", 10**6, 10**6, 20, 20, int(self.gpu_free), self.parts_free, None, None,
                                                   no_gpu if need.gpus else (jobs_view.Lack.SHARDS,) if need.shards > self.parts_free else
                                                   no_core if need.cpus == 1 else () if self.cores_free else (jobs_view.Lack.CORES,), ())]

    def run(self, argv: list[str]) -> int:
        self.asked.append(argv)
        if argv[1] == "requeuehold":
            self.change(argv[2], state="PENDING", reason=gpu_jobs.Reason.HELD_REQUEUE.value, priority=0, start=0)
            return 0
        job = argv[2].removeprefix("JobId=")
        if self.refuse_updates or self.jobs[job].active:
            return 1
        words = dict(word.partition("=")[::2] for word in argv[3:])
        shape = {"partition": words["Partition"], "cpus": int(words["NumCPUs"]), "mem_mb": int(words["MinMemoryNode"]), "gpus": gpu_jobs.parse_gpus(words["TresPerNode"]), "shards": gpu_jobs.parse_shards(words["TresPerNode"]),
                 **marked(words["Extra"])} if "Partition" in words else {}
        if self.keeps_gpu and shape:
            shape["gpus"] = self.jobs[job].gpus or shape["gpus"]
        self.change(job, **shape, **({"dependency": words["Dependency"]} if "Dependency" in words else {}))
        return 0

    def change(self, job: str, **fields: object) -> None:
        self.jobs[job] = dataclasses.replace(self.jobs[job], **fields)

    def start(self, job: str) -> None:
        self.change(job, state="RUNNING", reason="None", start=int(self.now), priority=5)

    def release(self) -> None:
        """What the agent does with a pause whose end has come."""
        for pause in pauses.read(pauses.folder()):
            if (end := pause.read_end()) and end.at is not None and end.at <= time.time() and pause.job in self.jobs:
                self.change(pause.job, reason="Priority", priority=5)
                pause.path.unlink()

    def step(self) -> Pass:
        done = Pass(machines.Mine(self.site), self.queue(), self.now, run=self.run, read=self.queue, out=print)
        done.step()
        self.release()
        return done

    # what a driver writes
    def folder(self, job: str) -> Path:
        return files.of_job(gpu_jobs.read_sidecar(job))

    def at_work(self, job: str, kind: str, *, for_s: float = 0.0, setup_s: float = 100.0) -> None:
        self.start(job)
        folder, spells = self.folder(job), files.spells(self.folder(job))[1]
        begun = self.now - for_s
        files.save_spells(folder, job, [*spells, Spell(f"gj-{job}-{len(spells)}", kind, begun - setup_s, until=9e12, begun=begun)])

    def leaves(self, job: str, how: End = End.MOVED) -> None:
        """Its driver does as it is told: its last machine is given back, and the job holds itself."""
        folder, spells = self.folder(job), files.spells(self.folder(job))[1]
        files.save_spells(folder, job, [*spells[:-1], dataclasses.replace(spells[-1], ended=how)])
        SlurmJob(job, folder, self.jobs[job].outside, placed=True).park(time.time() + 1800, "x")
        self.change(job, state="PENDING", reason=gpu_jobs.Reason.HELD_REQUEUE.value, priority=0, start=0)

    def other(self, *, gpus: int = 1, reason: str = "Resources") -> str:
        self.number += 1
        self.jobs[str(self.number)] = gpu_jobs.QueuedJob(str(self.number), "normal", "PENDING", reason, "q:resume:other", user="sam", priority=9, gpus=gpus)
        return str(self.number)

    def hand_in(self, *extra: str, spend: str = "5", job_class: str = "resume", cpus: str = "4", gpu: bool = True, mem: str = "10G") -> str:
        argv = ["--project", "p", "--what", "w", "--class", job_class, *(["--resume-ok"] if job_class == "resume" else []), *(["--gpu"] if gpu else []), *(["--spend", spend] if gpu and spend else []), *(["--mem", mem] if mem else []), "--repo", str(self.repo),
                "--entry", "run.py", "--workdir", str(self.repo), "--fetch-back", "results", "--no-check", "x", *(["--cpus", cpus] if cpus else []), "--name", f"j{self.number}"]
        return submit.submit([*argv, *extra, "--", "python", "run.py"])

    def where(self, job: str) -> str:
        """The shape the job has: "here", the machine it drives, or "" when it holds itself."""
        shown = self.jobs[job]
        assert not (shown.gpus and shown.outside)
        return "here" if shown.gpus else shown.outside

    def state(self, job: str) -> record.State:
        return record.load_state(record.of_job(gpu_jobs.read_sidecar(job)))


@pytest.fixture
def world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> World:
    repo = tmp_path / "repo"
    (repo / "results").mkdir(parents=True)
    (repo / "run.py").write_text("X = 1\n")
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    state = tmp_path / "gj"
    for sub in ("logs", "scripts", "jobs", "requests", "events", "manifests"):
        (state / sub).mkdir(parents=True)
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    monkeypatch.setattr(gpu_jobs, "STATE_DIR", state)
    node = site_config.Node("n1", 20, 1000, (site_config.Gpu(0, "GPU-1", "/dev/nvidia0", "x"),))
    site = dataclasses.replace(site_config.load(), nodes=(node,), outside={"paid": PAID, "free": FREE}, remotes={}, lease=None, dgx_gate=False, idle_alternative="",
                               require_check=site_config.Policy.OFF, refuse_jobs=(), reading=None)
    world = World(repo, site)
    monkeypatch.setattr(gpu_jobs, "load_site", lambda: world.site)
    monkeypatch.setattr(gpu_jobs, "read_queue", world.queue)
    monkeypatch.setattr(gpu_jobs, "run_slurm", world.run)
    monkeypatch.setattr(gpu_jobs, "_sacct_jobs", lambda *_a, **_k: [])
    monkeypatch.setattr(jobs_view, "rooms_now", world.rooms)
    monkeypatch.setattr(slurm_release, "installed", lambda _run: world.version)
    monkeypatch.setattr(submit.audit, "unregistered", list)
    monkeypatch.setattr(submit.guard, "switch_on", lambda **_: "")
    kept = [a_record(key, gpu=specs.OnGpu("X", 2.0, ms, 1.0)) for key, ms in (("n1", MS["here"]), *((f"colab@{kind}", MS[kind]) for kind in ("A100", "L4", "T4")))]
    monkeypatch.setattr(specs, "load", lambda: tuple(kept))
    monkeypatch.setattr(sites_view, "refresh", lambda *_a, **_k: {})

    def saved(name: str, _identity: str) -> sites_view.View:
        if name in world.site.remotes:
            return sites_view.View(world.lent)
        return sites_view.View(sites_view.Balance(world.now, Credit(world.left[name], "units", 0, free=name == "free")))

    monkeypatch.setattr(sites_view, "saved", saved)
    real = subprocess.run

    def queue_it(argv: list[str], **more: object) -> object:
        if argv[0] != "sbatch":
            return real(argv, **more)
        world.number += 1
        asked = dict(line.removeprefix("#SBATCH --").partition("=")[::2] for line in Path(argv[-1]).read_text().splitlines() if line.startswith("#SBATCH --"))
        world.script = Path(argv[-1]).read_text()
        waits = "dependency" in asked
        world.jobs[str(world.number)] = gpu_jobs.QueuedJob(
            str(world.number), asked["partition"], "PENDING", "Dependency" if waits else "Priority", asked["job-name"], user=ME, priority=5, cpus=int(asked["cpus-per-task"]),
            gpus=gpu_jobs.parse_gpus(asked.get("gres", "")), shards=gpu_jobs.parse_shards(asked.get("gres", "")), **marked(asked.get("extra", "")), dependency=asked.get("dependency", ""))
        return SimpleNamespace(returncode=0, stdout=f"{world.number}\n", stderr="")

    monkeypatch.setattr(submit.subprocess, "run", queue_it)
    return world


def checkpoint(world: World, age_s: float) -> None:
    path = world.repo / "results" / "last.ckpt"
    path.write_bytes(b"x" * 100)
    os.utime(path, (world.now - age_s, world.now - age_s))


def test_a_job_starts_on_the_fastest_machine_that_is_free_and_costs_nothing(world: World, capsys: pytest.CaptureFixture[str]) -> None:
    assert world.where(world.hand_in()) == "here"
    assert "--placed" in world.script and "--gres=gpu:1" in world.script and "--needs-card" in world.script
    said = capsys.readouterr().out
    rows = [line for line in said.splitlines() if " x  " in line]
    assert [next(name for name in ("A100", "L4", "T4", "n1") if name in row) for row in rows] == ["A100", "L4", "n1", "T4", "T4"]  # the free T4 before the paid one
    assert "2.9 x" in rows[0] and "--accel A100" in rows[0] and "9.67 units an hour" in rows[0]
    world.gpu_free = False
    job = world.hand_in()
    assert world.where(job) == "free" and world.jobs[job].partition == "cpu" and "--gres" not in world.script
    work = files.load_work(world.folder(job) / "work.json")
    assert work.placed and work.command == ("python3", "run.py") and (work.code / "run.py").read_text() == "X = 1\n"
    assert world.jobs[job].name == "p:resume:j101"  # its own name, wherever it runs


def test_a_paid_machine_is_used_after_an_hour_or_at_once_and_its_last_place_is_kept(world: World) -> None:
    world.gpu_free, world.left = False, {"free": 0.0, "paid": 1000.0}
    job = world.hand_in()
    world.step()
    assert world.where(job) == "here"
    world.now += HOUR_S + 1
    world.step()
    assert world.where(job) == "paid" and files.load_work(world.folder(job) / "work.json").accelerators == ("L4", "T4")
    assert files.load_work(world.folder(job) / "work.json").leaves_free == 1
    second = world.hand_in()
    world.now += HOUR_S + 1
    world.step()
    assert world.where(second) == "here"  # one place is left, and that stays free
    third = world.hand_in("--paid", "now", "--paid-why", "the paper")
    assert world.where(third) == "paid"
    taken = slurm_job.places_taken("paid", world.queue())
    assert slurm_job.places_taken("paid", world.queue(), third) == taken - 1  # its own place is not one that somebody else has
    assert world.where(world.hand_in("--paid", "no")) == "here"


def test_credit_that_is_lost_soon_is_used_as_if_it_cost_nothing_until_the_day_it_renews(world: World, capsys: pytest.CaptureFixture[str]) -> None:
    world.gpu_free, world.left = False, {"free": 0.0, "paid": 100.0}
    tomorrow = date.fromtimestamp(world.now + placer.rules.DAY_S)
    world.site = dataclasses.replace(world.site, outside={**world.site.outside, "paid": dataclasses.replace(PAID, renews_day=tomorrow.day, use_up_days=1)})
    jobs = [world.hand_in(spend="") for _ in range(3)]  # none says what it may use there
    world.step()
    assert [world.where(job) for job in jobs] == ["paid", "paid", "here"]  # at once, and the last place too
    first = files.load_work(world.folder(jobs[0]) / "work.json")
    assert first.accelerators == ("A100", "L4", "T4") and (first.spend, first.leaves_free) == (None, 0)
    assert "credit that is lost soon" in capsys.readouterr().out
    assert world.where(world.hand_in(job_class="restart", spend="")) == "here"  # the service would end it half-way
    world.site = dataclasses.replace(world.site, outside={**world.site.outside, "paid": dataclasses.replace(PAID, renews_day=tomorrow.day, max_open=9)})
    late = world.hand_in(spend="")
    world.now += HOUR_S + 1
    world.step()
    assert world.where(late) == "here" and "--spend paid=N" in capsys.readouterr().out


def test_a_job_that_names_its_only_machines_waits_for_them_and_stays(world: World, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(submit, "known_to_slurm", lambda _job: True)
    job = world.hand_in("--only", "paid@A100", "--accel", "A100", "--paid", "now", "--paid-why", "compared")  # though this machine is free
    assert world.where(job) == "paid" and files.load_work(world.folder(job) / "work.json").accelerators == ("A100",)
    world.at_work(job, "A100", for_s=9000)
    checkpoint(world, 10)
    world.step()
    assert not (world.folder(job) / WISH).exists()
    files.note_refusal("paid", "A100", world.now)
    late = world.hand_in("--only", "paid@A100", "--accel", "A100", "--paid", "now", "--paid-why", "compared")
    world.step()
    assert world.where(late) == "" and world.where(world.hand_in("--only", "here,free")) == "here"
    behind = world.hand_in("--only", "free", "--after", late)
    assert world.where(behind) == "" and not world.jobs[behind].gpus  # else it would start here the moment the other one ends
    with pytest.raises(submit.Refused, match="paid@A100"):
        world.hand_in("--only", "paid@H100")


def test_a_setup_that_makes_the_projects_environment_brings_its_files_and_its_python(world: World) -> None:
    world.gpu_free, world.site = False, dataclasses.replace(world.site, outside={"free": dataclasses.replace(FREE, max_open=9)})
    setup = "pip install -q uv && uv sync -q --frozen"
    with pytest.raises(submit.Refused, match="pyproject.toml"):
        world.hand_in("--setup", setup)
    (world.repo / "pyproject.toml").write_text('[project]\nname = "x"\nreadme = "README.md"\nlicense = {file = "GONE"}\n')
    for name in ("uv.lock", "README.md"):
        (world.repo / name).write_text("version = 1")
    work = files.load_work(world.folder(world.hand_in("--setup", setup)) / "work.json")
    assert work.command[0] == work.python[0] == ".venv/bin/python" and {"pyproject.toml", "uv.lock", "README.md"} <= set(work.files) and "GONE" not in work.files
    named = files.load_work(world.folder(world.hand_in("--setup", setup, "--remote-python", "free=mine/python")) / "work.json")
    other = files.load_work(world.folder(world.hand_in("--setup", "pip install -q einops")) / "work.json")
    assert (named.command[0], other.command[0]) == ("mine/python", "python3") and not other.environment
    assert submission.made_python(setup, world.repo, world.repo / "a" / "b") == "../../.venv/bin/python"
    assert submission.made_python("UV_PROJECT_ENVIRONMENT=/x uv sync", world.repo, world.repo) == ""


def test_each_machine_gets_the_environment_of_the_lock_file_and_one_that_cannot_is_left_out(world: World, monkeypatch: pytest.MonkeyPatch) -> None:
    world.gpu_free, world.site = False, dataclasses.replace(world.site, outside={"free": dataclasses.replace(FREE, max_open=9)})
    monkeypatch.setattr(submission.environment, "of", lambda *_: submission.environment.Recipe(".gpujobs-env-x", (), ()))
    work = files.load_work(world.folder(world.hand_in()) / "work.json")
    assert work.command[0] == work.python[0] == ".gpujobs-env-x/bin/python" and work.environment
    old = world.folder(world.hand_in("--remote-python", "free=mine/python")) / "work.json"
    old.write_text(json.dumps(json.loads(old.read_text()) | {"packages": [["a", "a==1"]]}))  # as older tools queued it
    assert not files.load_work(old).environment and files.load_work(old).command[0] == "mine/python"
    assert submission.recipe_of(["torchrun", "run.py"], None, "", None, "") is None  # else it would run with that machine's own packages
    monkeypatch.setattr(submission.environment, "without_build", lambda *_: "jaxlib")
    assert world.where(world.hand_in()) != "free"


def test_a_service_that_gives_its_hours_for_nothing_needs_no_spend(world: World) -> None:
    world.gpu_free = False
    world.site = dataclasses.replace(world.site, outside={"free": dataclasses.replace(FREE, spend_required=True, accelerators=(KINDS[2],))})
    assert world.where(world.hand_in(spend="")) == "free"


def test_somebody_elses_cluster_takes_a_job_only_by_name_unless_its_table_says_so(world: World) -> None:
    world.gpu_free, theirs = False, dataclasses.replace(FREE, kind=site_config.OutsideKind.CLUSTER, max_open=9)
    world.site = dataclasses.replace(world.site, outside={"free": theirs})
    assert world.where(world.hand_in()) != "free" and world.where(world.hand_in("--accel", "T4")) == "free"
    world.site = dataclasses.replace(world.site, outside={"free": dataclasses.replace(theirs, cheap=("T4",))})
    assert world.where(world.hand_in()) == "free"


def test_an_accounts_only_place_is_not_kept_for_later(world: World) -> None:
    world.gpu_free, world.left["free"] = False, 0.0
    world.site = dataclasses.replace(world.site, outside={**world.site.outside, "paid": dataclasses.replace(PAID, max_open=1)})
    job = world.hand_in("--accel", "A100", "--paid-why", "x")
    world.now += HOUR_S + 1
    world.step()
    assert world.where(job) == "paid"
    world.at_work(job, "T4", for_s=9000)
    checkpoint(world, 10)
    world.step()
    assert not (world.folder(job) / WISH).exists()  # the faster A100 could only be opened beside its machine


def test_a_refused_job_goes_back_to_the_line_and_keeps_its_hour(world: World) -> None:
    world.gpu_free, world.left["free"] = False, 0.0
    job = world.hand_in()
    world.now += HOUR_S + 1
    world.step()
    world.start(job)
    world.step()  # its driver asks for a machine
    files.save_spells(world.folder(job), job, [Spell(f"gj-{job}-0", "L4", world.now)])
    for kind in ("L4", "T4"):
        files.note_refusal("paid", kind, world.now)
    world.leaves(job, End.NOT_OPENED)
    world.step()
    assert world.where(job) == "here" and world.jobs[job].waiting and world.jobs[job].priority  # let go, not held
    world.now += PAID.retry_no_machine_s + 1
    world.step()
    assert world.where(job) == "paid"


def test_a_place_that_cannot_serve_the_job_is_never_tried_again(world: World) -> None:
    world.gpu_free = False
    job = world.hand_in()
    world.start(job)
    SlurmJob(job, world.folder(job), "free").leave("no package")
    files.save_spells(world.folder(job), job, [Spell(f"gj-{job}-0", "T4", world.now)])
    world.leaves(job, End.REFUSED)
    world.step()
    assert world.where(job) == "here"
    world.step()
    assert world.where(job) == "here"


def test_a_running_job_moves_up_only_when_it_pays_and_nobody_waits(world: World) -> None:
    world.gpu_free = False
    job = world.hand_in()
    world.at_work(job, "T4", for_s=1000)
    checkpoint(world, 100)
    world.gpu_free = True
    folder = world.folder(job)
    world.step()
    assert not (folder / WISH).exists()  # 23% of 1000 s would be saved, against 160 s and 77% of the 100 s done again
    world.now += 600
    checkpoint(world, 100)
    waiting = world.other()
    world.step()
    assert not (folder / WISH).exists()  # somebody waits for it
    del world.jobs[waiting]
    world.step()
    assert gpu_jobs.read_json(folder / WISH) == {"to": ""}
    assert world.state(job).begun_on == "cuda"  # a T4 and the card here are one kind: the move went on
    world.leaves(job)
    world.step()
    assert world.where(job) == "here" and not world.jobs[job].held
    assert "leaves for n1" in Path(gpu_jobs.read_sidecar(job)["log"]).read_text()
    world.gpu_free = False
    world.step()
    assert world.where(job) == "free" and not (folder / WISH).exists()  # else it would leave again at once


def test_a_run_that_has_begun_stays_on_its_kind_of_hardware(world: World) -> None:
    xpu = dataclasses.replace(FREE, accelerators=(dataclasses.replace(FREE.accelerators[0], runs=site_config.Runs.XPU),))
    world.site = dataclasses.replace(world.site, outside={"free": xpu})
    world.gpu_free = False
    job = world.hand_in("--runs", "cuda,xpu")
    assert world.where(job) == "free"
    world.at_work(job, "T4", for_s=1000)
    world.leaves(job)  # before the placer ever saw it at work
    world.gpu_free = True
    world.step()
    assert world.where(job) == "free" and world.state(job).begun_on == "xpu"
    kept = record.of_job(gpu_jobs.read_sidecar(job)) / record.STATE
    gpu_jobs.write_json(kept, {**gpu_jobs.read_json(kept), "of_a_later_version": 1})  # after a way back to older tools
    assert world.state(job).begun_on == "xpu"
    world.start(job)
    files.note_refusal("free", "T4", world.now)
    world.leaves(job, End.NOT_OPENED)
    world.step()
    assert world.where(job) == ""  # this machine's free card is of another kind


def test_a_job_without_a_checkpoint_stays(world: World) -> None:
    world.gpu_free = False
    job = world.hand_in()
    world.at_work(job, "T4", for_s=7200)
    checkpoint(world, 9000)  # from before it came here
    results = (str(world.repo / "results"),)
    assert placer.checkpoint_age(results, world.now - 7200, world.now) is None and placer.checkpoint_age(results, world.now - 9999, world.now) == pytest.approx(9000)
    checkpoint(world, 100)
    world.gpu_free = True
    arrivals = Arrivals.of(files.load_work(world.folder(job) / "work.json"))
    arrivals.note_sent([world.repo / "results"])
    world.step()
    assert not (world.folder(job) / WISH).exists()  # another job that shares the folder wrote it
    (parts := arrivals.parts(world.repo / "results")).mkdir(parents=True)
    checkpoint(world, 100)
    os.replace(world.repo / "results" / "last.ckpt", parts / "last.ckpt")
    arrivals.put(world.repo / "results", parts, ["last.ckpt"])
    world.step()
    assert (world.folder(job) / WISH).exists()


def test_a_job_whose_checkpoint_is_old_stays(world: World) -> None:
    world.gpu_free = False
    job = world.hand_in()
    world.at_work(job, "T4", for_s=7200)
    checkpoint(world, 9000)
    world.gpu_free = True
    world.step()
    assert not (world.folder(job) / WISH).exists()


def test_a_job_on_a_paid_machine_goes_home_unless_it_was_sent_there_at_once(world: World) -> None:
    world.gpu_free, world.left["free"] = False, 0.0
    jobs = [world.hand_in("--paid", "now", "--paid-why", "the paper"), world.hand_in()]
    record.save_state(record.of_job(gpu_jobs.read_sidecar(jobs[1])), record.State(waiting_since=world.now - 2 * HOUR_S))
    world.site = dataclasses.replace(world.site, outside={**world.site.outside, "paid": dataclasses.replace(PAID, max_open=3)})
    world.step()
    assert [world.where(job) for job in jobs] == ["paid", "paid"]
    for job in jobs:
        world.at_work(job, "L4", for_s=1000)
    world.gpu_free = True
    world.step()
    assert [(world.folder(job) / WISH).exists() for job in jobs] == [False, True]


def lend(world: World, **reading: object) -> None:
    """Another slurm with a GPU faster than ours, and nothing else."""
    world.lent = a_reading(**{"at": world.now, "host": "box", "gpus_free": 0, "mem_mb": 10**5, "mem_free_mb": 10**5, "cards": (gpu_jobs.Card("NVIDIA A100", 80.0, "1"),), **reading})
    world.site = dataclasses.replace(world.site, remotes={"lent": site_config.Remote("box", "sync")}, outside={})
    kept = (*specs.load(), a_record("lent", identity="box", gpu=specs.OnGpu("X", 2.0, MS["A100"], 1.0)))
    specs.load = lambda: kept  # restored with the fixture's own patch


def left_alone(world: World, job: str) -> None:
    """Its driver holds the job while its run works on."""
    folder = world.folder(job)
    SlurmJob(job, folder, world.jobs[job].outside, placed=True).park(time.time() + 1800, "x", left=gpu_jobs.RunThere(1.0, True, stays=False))
    world.change(job, state="PENDING", reason=gpu_jobs.Reason.HELD_REQUEUE.value, priority=0, start=0)


def test_a_job_that_holds_itself_while_its_run_works_moves_like_one_that_is_watched(world: World) -> None:
    world.gpu_free, world.left["free"] = False, 0.0
    job = world.hand_in()
    record.save_state(record.of_job(gpu_jobs.read_sidecar(job)), record.State(waiting_since=world.now - 2 * HOUR_S))
    world.step()
    world.at_work(job, "L4", for_s=1000)
    left_alone(world, job)
    world.step()
    assert world.jobs[job].held and world.where(job) == "paid" and not world.state(job).waiting_since  # it does not count as one that waits
    world.gpu_free = True
    world.step()
    assert gpu_jobs.read_json(world.folder(job) / WISH) == {"to": ""} and not world.jobs[job].held  # its driver starts, reads that, and brings it home


def test_a_job_whose_run_works_unwatched_takes_no_machine_before_one_that_waits_and_its_checkpoint_ages_from_the_last_look(world: World) -> None:
    world.gpu_free = False
    works = world.hand_in()
    world.at_work(works, "T4", for_s=7200)
    left_alone(world, works)
    checkpoint(world, 2500)  # too old for a move, had it been looked at just now
    parked = world.folder(works) / slurm_job.PARKED
    os.utime(parked, (world.now - 1800, world.now - 1800))
    outside = world.site.outside
    lend(world)
    world.site = dataclasses.replace(world.site, outside=outside)
    waits = world.hand_in()
    world.lent = dataclasses.replace(world.lent, gpus_free=1)
    world.step()
    assert world.where(waits) == "lent" and not (world.folder(works) / WISH).exists()  # the one free GPU is for the job that runs nowhere
    world.lent, world.gpu_free = dataclasses.replace(world.lent, gpus_free=0), True
    world.step()
    assert world.where(waits) == "here" and not (world.folder(works) / WISH).exists()  # so it is with the next one
    del world.jobs[waits]
    world.step()
    assert (world.folder(works) / WISH).exists()


def by_hand(world: World, job: str) -> None:
    pauses.arm(job, pauses.PauseEnd())
    world.change(job, reason=gpu_jobs.Reason.HELD_USER.value, priority=0)


def test_a_job_here_leaves_for_a_faster_machine_by_the_pause_that_only_it_may_end(world: World) -> None:
    lend(world)
    job = world.hand_in()
    world.start(job)
    world.now += 3000
    checkpoint(world, 60)
    world.lent = dataclasses.replace(world.lent, gpus_free=1, at=world.now)
    world.step()
    assert world.jobs[job].held and slurm_job.own_pause(job, record.of_job(gpu_jobs.read_sidecar(job)))
    world.step()
    assert world.where(job) == "lent" and not world.jobs[job].held
    assert files.load_work(world.folder(job) / "work.json").asks[:2] == ("--project", "p")
    by_hand(world, job)
    world.step()
    assert world.jobs[job].held and world.where(job) == "" and world.folder(job) is None  # its driver would go there at its release, whatever holds then
    world.asked.clear()
    world.step()
    assert not world.asked and world.jobs[job].held and not world.state(job).waiting_since


def test_another_slurm_that_would_not_start_the_job_is_not_asked_again_and_again(world: World) -> None:
    lend(world, gpus_free=1, mem_free_mb=5000)
    world.gpu_free = False
    job = world.hand_in()  # it needs 10 GB
    assert world.where(job) == "here"
    world.lent = dataclasses.replace(world.lent, mem_free_mb=10**5)
    files.note_refusal("lent", ANY_GPU, world.now)
    world.step()
    assert world.where(job) == "here"
    world.now += site_config.Outside.retry_no_machine_s + 1
    world.lent = dataclasses.replace(world.lent, at=world.now)
    world.step()
    assert world.where(job) == "lent"
    world.asked.clear()
    world.step()
    assert world.where(job) == "lent" and not world.asked  # the job on its way there is itself


def cores(world: World, job: str) -> str:
    """Where a job without a GPU is, as `World.where` says it of one with a GPU."""
    shown = world.jobs[job]
    assert not (shown.outside and shown.nowhere) and shown.cpus == (1 if shown.outside or shown.nowhere else 4)
    return shown.outside or ("" if shown.nowhere else "here")


def test_a_job_without_a_gpu_goes_to_a_machine_that_fetches_its_work(world: World, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    """27 December 2026: the MacBook and the laptop stood ready, and of 254 such jobs none was ever offered to either."""
    mine = site_config.Outside(site_config.OutsideKind.PULL, (site_config.Accelerator("M2", site_config.Runs.MPS, 10, 34.0, rate=1), site_config.Accelerator(CORES, site_config.Runs.CPU, 4, 14.0, rate=1)),
                               spend_required=False, access=site_config.Access(title="My Mac"))
    world.site = dataclasses.replace(world.site, outside={**world.site.outside, "mac": mine, "dear": dataclasses.replace(mine, spend_required=True)}, say_where=site_config.SayWhere.WAITING)
    monkeypatch.setattr(sites_view, "saved", lambda *_a: sites_view.View(sites_view.Balance(world.now, Credit(30.0, "units", 0, free=True))))
    asleep: list[str] = []
    monkeypatch.setattr(places.lenders, "away", lambda *_a: "its lid is closed" if asleep else "")
    here = world.hand_in(gpu=False)
    assert cores(world, here) == "here"  # there is room here
    del world.jobs[here]
    world.cores_free = False
    away = world.hand_in(gpu=False)
    assert cores(world, away) == "mac" and files.load_work(world.folder(away) / "work.json").accelerators == (CORES,)
    assert set(record.load_asked(record.of_job(gpu_jobs.read_sidecar(away))).works) == {"mac"}  # nothing that costs credit
    del world.jobs[away]
    asleep.append("closed")
    assert cores(world, world.hand_in(gpu=False)) != "mac"
    asleep.clear()
    capsys.readouterr()
    assert cores(world, world.hand_in(gpu=False, mem="20G")) != "mac" and "it needs 21 GB of memory, and that machine has 14" in capsys.readouterr().out
    assert cores(world, few := world.hand_in("--cpus", "3", gpu=False)) == "mac"
    del world.jobs[few]
    world.site = dataclasses.replace(world.site, outside={"mac": dataclasses.replace(mine, accelerators=(dataclasses.replace(mine.accelerators[1], cores=3),))})
    assert cores(world, world.hand_in(gpu=False)) != "mac" and "it needs 4 cores, and that machine lends 3" in capsys.readouterr().out
    now = time.time()
    for number, day, more in (("901", 1, {}), ("902", 1, {"local_reason": "x"}), ("903", 9, {}), ("904", 1, {"project": "q"}), ("905", 1, {"gpus": 4}), ("906", 1, {"asked_node": "n1"}), ("907", 1, {"may_suspend": []}), ("908", 1, {"anywhere": True})):
        gpu_jobs.update_sidecar(number, **{"project": "p", "submitted_at": now - day * 86400, "legs": [{"started_at": 1, "ended_at": 1 + 4.25 * 3600}], **more})
    submit.submit(["--project", "p", "--what", "w", "--class", "restart", "--mem", "1G", "--workdir", str(world.repo), "--no-check", "x", "--name", "n", "--", "true"])
    said = capsys.readouterr().err
    assert "could also run on mac" in said and "week 4.2 hours of this project's jobs stayed" in said


def test_a_job_without_a_gpu_goes_elsewhere_only_for_room_and_stays_there(world: World, capsys: pytest.CaptureFixture[str]) -> None:
    lend(world, gpus_free=1, cpus=20, cpus_free=20)
    stays = world.hand_in(gpu=False)
    assert cores(world, stays) == "here" and world.jobs[stays].partition == gpu_jobs.Partition.CPU_FILL  # there is room here
    assert not {"paid", "free"} & set(record.load_asked(record.of_job(gpu_jobs.read_sidecar(stays))).works)  # no service's machine
    world.cores_free = False
    away = world.hand_in(gpu=False)
    assert cores(world, away) == "lent" and "runs here only" not in capsys.readouterr().out
    work = files.load_work(world.folder(away) / "work.json")
    assert work.accelerators == (CORES,) and "--gpus" not in work.asks and work.asks[work.asks.index("--level") + 1] == "low" and work.asks[work.asks.index("--cpus") + 1] == "4"
    world.lent = dataclasses.replace(world.lent, cpus_free=7)  # 4 of them are for the one on its way
    world.step()
    assert cores(world, stays) == "here"
    world.lent = dataclasses.replace(world.lent, cpus_free=8, waiting_others=2, waiting_cores=1)
    world.step()
    assert cores(world, stays) == cores(world, away) == "here"  # somebody waits there for cores
    world.lent = dataclasses.replace(world.lent, waiting_cores=0, mem_free_mb=15_000)  # the others wait for a GPU, or for another job
    world.step()
    assert sorted((cores(world, stays), cores(world, away))) == ["here", "lent"]  # its memory would do for one of the two
    world.lent = dataclasses.replace(world.lent, mem_free_mb=10**5)
    world.step()
    assert cores(world, stays) == cores(world, away) == "lent"
    world.at_work(stays, CORES, for_s=9999)
    checkpoint(world, 10)
    world.cores_free, world.gpu_free = True, True
    world.step()
    assert not (world.folder(stays) / WISH).exists() and cores(world, away) == "here"  # one at work stays, one that waits still comes back


def closed_to_us(world: World, **changed: object) -> None:
    """The other slurm is for another project only, and takes guests."""
    lend(world, cpus=20, cpus_free=20)
    there = dataclasses.replace(world.site.remotes["lent"], access=site_config.Access(owner="ann", projects=("its-own",)), guests=True, storage="mine")
    world.site = dataclasses.replace(world.site, remotes={"lent": dataclasses.replace(there, **changed)})
    world.cores_free = False


@pytest.mark.parametrize(("job_class", "changed", "guest"), [("resume", {}, True), ("restart", {}, False), ("resume", {"guests": False}, False)])
def test_a_project_the_machine_is_not_for_goes_there_only_as_a_guest(world: World, job_class: str, changed: dict[str, object], guest: bool,
                                                                     capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch) -> None:
    closed_to_us(world, **changed)
    checks_under: list[list[str]] = []
    forwarded = remote.forwarded
    monkeypatch.setattr(remote, "forwarded", lambda asked, env=(), takes_reading=False: (checks_under.append(list(env)), forwarded(asked, env))[1])
    job = world.hand_in("--data-env", "DATA_ROOT", gpu=False, job_class=job_class)
    assert (cores(world, job) == "lent") is guest and ("as a guest" in capsys.readouterr().out) is guest
    if guest:
        work = files.load_work(world.folder(job) / "work.json")
        assert work.guest and ["env", "DATA_ROOT=@DATA@"] in checks_under  # its data lands in the run's own folder


def test_who_is_a_guest(world: World, tmp_path: Path) -> None:
    closed_to_us(world)
    there, asked = world.site.remotes["lent"], argparse.Namespace(gpus=0, job_class="resume", project="p")
    assert hand_in._guest(asked, there, ME, tmp_path)
    for changed, other in (({"gpus": 1}, there), ({"project": "its-own"}, there), ({}, dataclasses.replace(there, access=dataclasses.replace(there.access, users=("sam",))))):
        assert not hand_in._guest(argparse.Namespace(**{**vars(asked), **changed}), other, ME, tmp_path), changed


def test_a_setup_line_without_a_gpu_is_for_a_machine_that_takes_guests(world: World) -> None:
    closed_to_us(world, guests=False, access=site_config.Access())
    with pytest.raises(submit.Refused, match="takes guests"):
        world.hand_in("--setup", "true", gpu=False)


def test_a_job_without_a_gpu_that_can_run_nowhere_now_holds_itself_until_it_can(world: World) -> None:
    lend(world, cpus=20, cpus_free=20)
    world.cores_free = False
    job = world.hand_in(gpu=False)
    (world.repo / "run.py").write_text("X = 2\n")
    world.at_work(job, CORES, for_s=100)
    slurm_job.SlurmJob(job, world.folder(job), "lent").leave("no such Python there")
    world.leaves(job)
    world.step()
    assert cores(world, job) == "" and world.jobs[job].held  # its code changed here, and that machine cannot run it
    (world.repo / "run.py").write_text("X = 1\n")
    world.step()
    assert cores(world, job) == "here" and not world.jobs[job].held


@pytest.mark.parametrize("extra", [("--paid", "no"), ("--accel", "T4"), ("--spend", "3"), ("--card-gb", "3"), ("--gpus", "2")])
def test_a_job_without_a_gpu_has_no_word_on_gpus_and_credit(world: World, extra: tuple[str, ...]) -> None:
    with pytest.raises(submit.Refused, match="for a job with a GPU|one GPU or none"):
        world.hand_in(*extra, gpu=False)


def test_a_job_without_a_gpu_that_names_no_size_asks_for_slurms_default_everywhere(world: World) -> None:
    lend(world, cpus=20, cpus_free=20)
    world.cores_free = False
    job = world.hand_in(gpu=False, mem="", cpus="")
    here = record.load_asked(record.of_job(gpu_jobs.read_sidecar(job))).here
    assert here.mem_mb == world.site.default_mem_mb > 0  # 0 would be the whole machine
    asks = files.load_work(world.folder(job) / "work.json").asks
    assert cores(world, job) == "lent" and asks[asks.index("--cpus") + 1] == str(here.cpus) and asks[asks.index("--mem") + 1] == f"{here.mem_mb}M"


def test_a_job_whose_files_are_still_copied_counts_where_it_goes(world: World) -> None:
    lend(world, cpus=20, cpus_free=4)
    world.cores_free = False
    first = world.hand_in(gpu=False)
    world.start(first)
    folder = world.folder(first)
    opened = Spell("gj-x-0", CORES, world.now, until=9e12)
    files.save_spells(folder, first, [opened])
    world.lent = dataclasses.replace(world.lent, at=world.now + 60)  # read since: nothing of ours is in its queue yet
    second = world.hand_in(gpu=False)
    assert (cores(world, first), cores(world, second)) == ("lent", "here")
    files.save_spells(folder, first, [dataclasses.replace(opened, begun=world.now + 30)])
    world.step()
    assert cores(world, second) == "lent"  # the reading shows the first at work, and what it has left free


def test_a_node_that_slurm_bars_from_the_job_is_no_room_here(world: World, monkeypatch: pytest.MonkeyPatch) -> None:
    lend(world, cpus=20, cpus_free=20)
    monkeypatch.setattr(jobs_view, "rooms_now", lambda *_: lambda need: [] if "n1" in need.excluded and need.cpus > 1 else world.rooms()(need))
    job = world.hand_in(gpu=False)
    world.step()
    assert cores(world, job) == "here"
    world.change(job, excluded="n1")  # what the node's own check does once the job was refused at its start there
    world.step()
    assert cores(world, job) == "lent"


def test_the_way_back_to_its_own_shape_asks_for_the_fast_cores_again() -> None:
    own = record.Shape("cpu_fill,part_time", 4, 10_240, fills=True)
    assert "MinCPUsNode=1" in record.DRIVER.words("lent")  # else its driver waits for all the cores the job itself asks for
    assert f"TresPerNode=gres/{site_config.FILL_GRES_REQUEST}" in own.words() and "TresPerNode=" in record.DRIVER.words("lent")


def test_a_lent_machine_is_asked_for_the_folders_a_job_names(world: World, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    lent = dataclasses.replace(world.site.nodes[0], name="n2", gpus=(), part_time=True, address="n2")
    world.site = dataclasses.replace(world.site, nodes=(*world.site.nodes, lent))
    judged: list[str] = []

    def decide(_nodes: object, *, needs: list[submit.portability.Need], **_more: object) -> submit.portability.Decision:
        judged.extend(need.path for need in needs if need.role is submit.portability.Role.FILE)
        return submit.portability.Decision((submit.portability.Verdict("n2", "x"),), ())

    monkeypatch.setattr(submit.portability, "decide", decide)
    for name in ("in", "out"):
        (tmp_path / "far" / name).mkdir(parents=True)
    world.hand_in("--data", str(tmp_path / "far" / "in"), "--fetch-back", str(tmp_path / "far" / "out"), gpu=False)
    assert {str(tmp_path / "far" / "in"), str(tmp_path / "far" / "out")} <= set(judged) and not any(path.endswith("results") for path in judged)


def test_a_job_that_finds_no_core_to_drive_with_takes_our_free_gpu(world: World) -> None:
    lend(world, gpus_free=1)
    job = world.hand_in()
    assert world.where(job) == "lent"
    world.core_free = False
    world.step()
    assert world.where(job) == "here"
    world.core_free = True
    world.step()
    world.at_work(job, ANY_GPU)
    world.core_free = False
    world.step()
    assert not (world.folder(job) / WISH).exists()  # it has its core


def test_a_full_machine_here_rules_no_other_out_when_a_running_job_can_make_way(world: World) -> None:
    lend(world, gpus_free=1)
    world.gpu_free = world.core_free = False
    job = world.hand_in()
    assert world.where(job) == "here"
    node = world.site.full_nodes[0].name
    world.jobs["50"] = gpu_jobs.QueuedJob("50", "cpu_fill", "RUNNING", "None", "q:resume:other", user="sam", cpus=5, level=levels.Level.HIGH, node=node)
    world.site = dataclasses.replace(world.site, pause_lower_levels=True)
    world.step()
    assert world.where(job) == "here"  # that one ranks above it
    world.change("50", level=levels.Level.NORMAL)
    world.step()
    assert world.where(job) == "lent"


def test_a_job_that_cannot_run_here_waits_for_its_core_in_its_turn(world: World) -> None:
    world.gpu_free = False
    job = world.hand_in()
    world.at_work(job, "T4", for_s=9000)
    world.leaves(job)
    (world.repo / "run.py").write_text("X = 2\n")
    world.core_free = False
    world.step()
    assert world.where(job) == "free" and not world.jobs[job].held


def test_what_a_user_does_not_ask_for_is_left_to_the_other_slurm(world: World) -> None:
    lend(world, gpus_free=1)
    for cpus in ((), ("--cpus", "7")):
        job = world.hand_in(*cpus, cpus="")
        asks = files.load_work(world.folder(job) / "work.json").asks
        assert ("--cpus" in asks) == bool(cpus)
        del world.jobs[job]


def test_the_first_choice_is_waited_for_only_until_the_job_has_run(world: World) -> None:
    world.gpu_free = False
    job = world.hand_in("--wait-first", "2h", "--accel", "A100", "--paid-why", "the paper")
    world.step()
    assert world.where(job) == ""  # its first choice costs credit, and it has not waited an hour
    world.now += HOUR_S / 2
    folder = record.of_job(gpu_jobs.read_sidecar(job))
    gpu_jobs.update_sidecar(job, legs=[{"started_at": int(world.now) - 900, "ended_at": int(world.now) - 60}])
    record.save_state(folder, dataclasses.replace(record.load_state(folder), waiting_since=0.0))
    world.step()
    assert world.where(job) == "free"


def test_a_high_level_does_not_go_home_to_a_gpu_that_a_waiting_job_gets(world: World) -> None:
    world.gpu_free = False
    job = world.hand_in("--level", "high")
    world.change(job, level=gpu_jobs.Level.HIGH)
    world.at_work(job, "T4", for_s=9000)
    checkpoint(world, 10)
    world.gpu_free, waiting = True, world.other()
    world.step()
    assert not (world.folder(job) / WISH).exists()
    del world.jobs[waiting]
    world.step()
    assert (world.folder(job) / WISH).exists()


def test_a_job_that_may_use_no_credit_any_more_leaves_a_paid_machine(world: World) -> None:
    world.gpu_free, world.left["free"] = False, 0.0
    job = world.hand_in("--paid", "now", "--paid-why", "the paper")
    world.at_work(job, "L4", for_s=100)
    world.step()
    assert not (world.folder(job) / WISH).exists()
    record.save_state(record.of_job(gpu_jobs.read_sidecar(job)), dataclasses.replace(world.state(job), paid=str(Paid.NO)))
    world.step()
    assert gpu_jobs.read_json(world.folder(job) / WISH) == {"to": ""}


def test_no_dearer_machine_is_wished_for_with_too_little_left_to_spend(world: World) -> None:
    world.gpu_free, world.left["free"] = False, 0.0
    job = world.hand_in("--paid", "now", "--paid-why", "the paper", "--accel", "L4,T4", spend="0.1")
    world.at_work(job, "T4", for_s=9000)
    checkpoint(world, 10)
    world.step()
    assert not (world.folder(job) / WISH).exists()  # an L4 uses 0.1 in 132 s, and the move takes 160
    folder = world.folder(job)
    files.save_work(dataclasses.replace(files.load_work(folder / "work.json"), spend=5.0))
    world.step()
    assert gpu_jobs.read_json(folder / WISH) == {"to": "L4"}


def test_a_pause_by_hand_made_while_the_job_is_let_go_stays_the_newest(world: World) -> None:
    folder = world.repo / "placed"
    folder.mkdir()
    world.jobs["7"] = gpu_jobs.QueuedJob("7", "cpu", "RUNNING", "None", "p:resume:x", user=ME)
    assert SlurmJob("7", folder, "", placed=True).park(world.now + 1800, "x")
    own, _ = slurm_job.own_pause("7", folder)
    hand = pauses.arm("7", pauses.PauseEnd())
    slurm_job.end_pause("7", folder)
    assert pauses.PauseEnd.parse(gpu_jobs.read_json(own)).at > world.now + 1000  # there already: its own is left as it is
    hand.unlink()
    before = own.stat().st_mtime_ns
    slurm_job.end_pause("7", folder)
    assert own.stat().st_mtime_ns == before and pauses.PauseEnd.parse(gpu_jobs.read_json(own)).at <= time.time()  # or it comes this moment


def test_a_slurm_that_keeps_the_gpu_takes_no_placed_job_and_never_a_mix(world: World) -> None:
    lend(world)
    world.gpu_free = False
    job = world.hand_in()
    world.lent, world.keeps_gpu = dataclasses.replace(world.lent, gpus_free=1), True
    world.step()
    assert world.where(job) == "here" and world.jobs[job].partition != "cpu" and world.folder(job) is None
    world.version = (23, 11, 4)
    with pytest.raises(submit.Refused, match="23.11.4.*--site"):
        world.hand_in()


@pytest.mark.parametrize("ended", [End.OPEN, End.NOT_HOME])
def test_what_a_job_asks_for_never_changes_while_a_machine_may_be_open_or_results_are_away(world: World, ended: End) -> None:
    world.gpu_free = False
    job = world.hand_in()
    files.save_spells(world.folder(job), job, [Spell(f"gj-{job}-0", "T4", world.now, begun=world.now, ended=ended)])
    SlurmJob(job, world.folder(job), "free", placed=True).park(time.time() + 1800, "x")
    world.gpu_free = True
    world.asked.clear()
    world.step()
    assert not world.asked and world.where(job) == "free"


def test_a_job_whose_run_is_done_is_never_run_again(world: World) -> None:
    """The guard brought its results home while no core was free here (jobs 5376, 5413 and 5415, 26 December 2026)."""
    lend(world, gpus_free=1, cpus=20, cpus_free=20)
    world.cores_free = False
    job = world.hand_in(gpu=False)
    world.at_work(job, CORES, for_s=9999)
    folder, before = world.folder(job), world.jobs[job]
    files.save_spells(folder, job, [dataclasses.replace(files.spells(folder)[1][0], ended=End.DONE, exit=3)])
    world.change(job, state="PENDING", reason="Priority", start=0)
    world.core_free = False
    world.step()
    world.cores_free = True  # room for all of it, here
    world.step()
    assert cores(world, job) == "lent" and world.jobs[job].cpus == before.cpus == 1
    assert SlurmJob(job, folder, "lent", placed=True).spells()[0].exit == 3
    world.run(["scontrol", "update", f"JobId={job}", *record.load_asked(record.of_job(gpu_jobs.read_sidecar(job))).here.words()])  # put in line here before this was mended
    gpu_jobs.update_sidecar(job, **{gpu_jobs.OUTSIDE: None})
    world.step()
    assert cores(world, job) == "lent" and world.folder(job) == folder and world.jobs[job].cpus == 1


def test_a_change_that_slurm_refuses_leaves_the_record_as_slurm_shows_the_job(world: World) -> None:
    world.gpu_free, world.left["free"] = False, 0.0
    job = world.hand_in()
    world.left["free"], world.refuse_updates = 30.0, True
    world.step()
    assert world.where(job) == "here" and world.folder(job) is None
    world.refuse_updates = False
    world.step()
    assert world.where(job) == "free" and world.folder(job).parent.name == "free"


@pytest.mark.parametrize("record_says", ["paid", ""])
def test_a_record_that_a_cut_left_behind_is_put_right_before_the_job_starts(world: World, record_says: str) -> None:
    world.gpu_free = False
    job = world.hand_in()
    right = world.folder(job)
    gpu_jobs.update_sidecar(job, outside=placer.points_at(right.parents[1] / "paid" / right.name, files.load_work(right / "work.json")) if record_says else None)
    SlurmJob(job, record.of_job(gpu_jobs.read_sidecar(job)), "", placed=True).park(time.time() + 1800, "x")
    world.step()
    assert world.where(job) == "free" and not world.jobs[job].held and world.folder(job) == right


def test_a_restart_job_waits_for_its_first_choice_and_is_never_moved(world: World) -> None:
    world.site = dataclasses.replace(world.site, outside={"free": FREE})
    world.gpu_free = False
    job = world.hand_in("--wait-first", "2h", job_class="restart")
    assert world.where(job) == "here"  # its first choice, and slurm starts it when that frees
    world.now += 7201
    world.step()
    assert world.where(job) == "here"  # there it would be cut off after 12 h
    world.site = dataclasses.replace(world.site, outside={"free": dataclasses.replace(FREE, session_max_h=float("inf"))})
    world.step()
    assert world.where(job) == "free"
    world.at_work(job, "T4", for_s=9000)
    checkpoint(world, 10)
    world.gpu_free = True
    world.step()
    assert not (world.folder(job) / WISH).exists()


def test_a_job_that_can_run_only_here_keeps_its_turn(world: World) -> None:
    world.gpu_free, world.left = False, {"paid": 0.0, "free": 0.0}
    first = world.other(gpus=1)
    job = world.hand_in()
    world.step()
    assert world.jobs[job].dependency == f"after:{first}" and world.state(job).behind == first
    world.left["free"] = 30.0
    world.step()
    assert world.where(job) == "free" and not world.jobs[job].dependency  # it may still go elsewhere
    second = world.hand_in("--paid", "no", spend="paid=5")
    world.refuse_updates = True
    world.left["free"] = 0.0
    world.step()
    assert not world.jobs[second].dependency
    world.refuse_updates = False
    world.step()
    assert world.jobs[second].dependency == f"after:{first}"  # what slurm refused once is asked again
    world.refuse_updates = True
    world.change(first, reason="Priority")
    world.step()
    assert world.jobs[second].dependency
    world.change(first, reason="Resources")
    world.refuse_updates = False
    world.left["free"] = 0.0
    world.step()
    world.change(first, reason="Priority")
    world.step()
    assert not world.jobs[second].dependency


def test_code_that_changed_here_keeps_a_job_that_ran_elsewhere_away(world: World) -> None:
    world.gpu_free = False
    job = world.hand_in()
    world.at_work(job, "T4", for_s=9000)
    world.leaves(job)
    (world.repo / "run.py").write_text("X = 2\n")
    world.gpu_free, world.left["free"] = True, 0.0
    world.step()
    assert world.where(job) == "" and "run.py was changed here" not in world.state(job).why  # it waits for the others
    world.left["free"] = 30.0
    world.step()
    assert world.where(job) == "free"


def test_the_owner_is_asked_before_much_of_the_credit_goes(world: World, capsys: pytest.CaptureFixture[str]) -> None:
    world.gpu_free, world.left = False, {"paid": 100.0, "free": 0.0}
    now = ("--paid", "now", "--paid-why")
    job = world.hand_in(*now, "the paper", spend="11")
    assert world.where(job) == "here" and "over 10% of it" in capsys.readouterr().out and world.state(job).ask
    assert world.where(world.hand_in(*now, "owner: 'yes, use it'", spend="11")) == "paid"
    record.save_state(record.of_job(gpu_jobs.read_sidecar(job)), record.State(paid=str(Paid.NOW)))
    world.site = dataclasses.replace(world.site, outside={"paid": dataclasses.replace(PAID, max_open=3)})
    world.step()
    assert world.where(job) == "paid"


@pytest.mark.parametrize(("extra", "word"), [
    (("--paid", "now"), "--paid-why"), (("--accel", "A100"), "--paid-why"), (("--accel", "H100"), "your machines have"), (("--gpus", "2"), "not allowed"),
    (("--fetch-to", "/x"), "--fetch-to does not go"), (("--runs", "abacus"), "--runs"), (("--spend", "nowhere=3"), "your machines are"), (("--remote-python", "python3"), "NAME=PATH"), (("--remote-python", "paid=$HOME/env/bin/python"), "no variable is filled in"),
    (("--data", "sets", "--fetch-back", "sets/out"), "lie in each other"), (("--data", "sets/out", "--fetch-back", "sets"), "lie in each other"),
    (("--data", "sets/env", "--data-base", "REPO/sets", "--fetch-back", "sets/out"), "sets lie in each other, and the data"), (("--fetch-back", ".git/hooks"), "programs are started"), (("--fetch-back", "sets/env/lib"), "programs are started"),
])
def test_what_a_placed_job_cannot_ask_for_is_refused_before_anything_is_written(world: World, extra: tuple[str, ...], word: str, capsys: pytest.CaptureFixture[str]) -> None:
    (world.repo / "sets" / "out").mkdir(parents=True)
    (world.repo / "sets" / "env").mkdir()
    (world.repo / "sets" / "env" / "pyvenv.cfg").touch()
    with pytest.raises((submit.Refused, SystemExit)) as refused:
        world.hand_in(*(each.replace("REPO", str(world.repo)) for each in extra))
    assert word in str(refused.value) + capsys.readouterr().err and not world.jobs and not record.base().exists()


def test_a_sent_folder_that_a_settings_file_names_from_the_home_is_found_there_unasked(world: World, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    home = tmp_path / "home"
    (home / "cache" / "data").mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    (world.repo / "set.yaml").write_text("root: ~/cache/data\n")
    world.gpu_free = False
    settings, there = ("--also", "set.yaml"), f"HOME={PROJECT}/.from-here{home}"

    def command(*extra: str) -> tuple[str, ...]:
        job = world.hand_in(*settings, *extra)
        del world.jobs[job]  # the machine is free again for the next
        return files.load_work(world.folder(job) / "work.json").command

    assert there in command("--data", "~/cache/data") and "what is sent as ~/cache/data (set.yaml)" in capsys.readouterr().out
    assert there not in command("--data", "~/cache/data", "--no-same-home") and "does not have: ~/cache/data (set.yaml)" in capsys.readouterr().out
    assert there not in command() and "does not have: ~/cache/data (set.yaml)" in capsys.readouterr().out  # not sent: no home finds it


def test_a_dry_run_shows_the_table_and_leaves_nothing(world: World, capsys: pytest.CaptureFixture[str]) -> None:
    world.hand_in("--dry-run")
    assert "->" in capsys.readouterr().out and not world.jobs and not list(record.base().glob("*/job.json"))


def test_a_run_in_a_services_queue_comes_back_when_home_is_free(world: World) -> None:
    world.gpu_free = False
    job = world.hand_in()
    files.save_spells(world.folder(job), job, [Spell(f"gj-{job}-0", "T4", world.now, begun=world.now, queued=True)])
    SlurmJob(job, world.folder(job), "free", placed=True).park(time.time() + 1800, "x")
    world.gpu_free = True
    world.step()
    assert gpu_jobs.read_json(world.folder(job) / WISH) == {"to": ""} and not world.jobs[job].held  # its driver takes it back
    SlurmJob(job, world.folder(job), "free", placed=True).park(time.time() + 1800, "its results do not come home")
    world.step()
    assert world.jobs[job].held  # it could not: not let go at every pass


def test_the_time_on_a_machine_counts_its_starts_together(world: World) -> None:
    world.gpu_free = False
    job = world.hand_in()
    world.at_work(job, "T4", for_s=5000)
    name = files.spells(world.folder(job))[1][0].name
    book.write(book.path_of("free"), book.Entry(name, "w", job, "p", "T4", world.now - 5100, world.now - 1000))
    files.save_spells(world.folder(job), job, [dataclasses.replace(files.spells(world.folder(job))[1][0], ended=End.LOST)])
    world.at_work(job, "T4", for_s=500)
    one = record.queued(world.queue())[0]
    works = placer.works_of(one)
    assert placer.rules.ran_there(placer.stays(one, works, world.now)) == pytest.approx(4500)
    assert placer.move_cost(works, world.site.tuning) == pytest.approx(100 + placer.REQUEUE_S)


def test_a_job_that_shares_our_card_counts_in_parts_of_it_and_takes_its_share_when_it_comes_back(world: World) -> None:
    node = site_config.Node("n1", 20, 1000, (site_config.Gpu(0, "GPU-1", "/dev/nvidia0", "x", shards=12),))
    world.site = dataclasses.replace(world.site, nodes=(node,), sharing_from_history=site_config.Policy.ENFORCE, unified_memory=True)
    leg = {"exit": 0, "signals": [], "ended_at": 5, busy.BUSY: {"percent": 50.0, "seconds": 1300}}
    (gpu_jobs.STATE_DIR / "jobs" / "1.json").write_text(json.dumps({"project": "p", "command": ["python", "run.py"], "legs": [leg]}))
    world.gpu_free, world.parts_free = False, 6  # another job has half the card
    first = world.hand_in()
    assert "--gres=shard:6" in world.script and world.jobs[first].shards == 6 and not world.jobs[first].outside
    second = world.hand_in()
    assert world.jobs[second].shards == 6  # the machine looks free while the first one has not started
    world.step()
    assert world.jobs[first].shards == 6 and world.jobs[second].outside  # the half that is free is the first one's
    assert world.jobs[second].shards == 0
    world.change(first, state="RUNNING", reason="None")
    world.parts_free = 0
    for name in ("paid", "free"):
        world.left[name] = 0.0  # nothing left elsewhere, so it is to come back once there is room
    world.parts_free = 6
    world.step()
    assert world.jobs[second].shards == 6 and "TresPerNode=gres/shard:6" in world.asked[-1]


def test_the_share_found_while_it_waits_is_kept_for_a_job_of_several_machines(world: World) -> None:
    node = site_config.Node("n1", 20, 1000, (site_config.Gpu(0, "GPU-1", "/dev/nvidia0", "x", shards=12),))
    world.site = dataclasses.replace(world.site, nodes=(node,), sharing_from_history=site_config.Policy.ENFORCE, unified_memory=True)
    world.gpu_free, world.parts_free = True, 12
    here = world.hand_in()
    assert world.jobs[here].gpus == 1  # its program is not known yet
    world.gpu_free = False
    there = world.hand_in()
    assert world.jobs[there].outside
    record_1 = {"project": "p", "command": ["python", "run.py"], busy.BUSY: {"percent": 30.0, "seconds": 1200, "at": 5}}
    (gpu_jobs.STATE_DIR / "jobs" / "1.json").write_text(json.dumps(record_1))
    assert busy.tell_waiting("p", ["python", "run.py"], world.site, run=lambda argv: world.asked.append(argv) or 0) == [here, there]
    assert [argv[2] for argv in world.asked if "TresPerNode=gres/shard:4" in argv] == [f"JobId={here}"]  # the other has no card to change
    for job in (here, there):
        assert record.load_asked(record.of_job(gpu_jobs.read_sidecar(job))).here.shards == 4


def test_a_job_takes_its_folders_from_outside_the_repository_along(world: World, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    far, repo = tmp_path / "far", world.repo
    for name in ("mine", "theirs"):
        (far / name).mkdir(parents=True)
    (repo / "pkg").mkdir()
    (repo / "pkg" / "__init__.py").write_text("")
    (repo / "pkg" / "go.py").write_text("import run\n")
    (repo / "a.yaml").write_text("")
    subprocess.run(["git", "-C", str(repo), "add", "."], check=True)
    world.gpu_free = False
    words = ["--project", "p", "--what", "w", "--class", "resume", "--resume-ok", "--gpu", "--mem", "10G", "--workdir", str(repo), "--no-check", "x", "--spend", "5"]
    command = ["env", f"ROOT={far}", "python", "-m", "pkg.go", "--config", "a.yaml"]
    job = submit.submit([*words, "--name", "far", "--fetch-back", str(far / "mine"), "--data", str(far / "theirs"), "--", *command])
    work = files.load_work(world.folder(job) / "work.json")
    assert work.command == ("env", f"ROOT=@PROJECT@/.from-here{far}", "python3", "-m", "pkg.go", "--config", "a.yaml")
    assert work.carried == ((".from-here", "/", str(far / "theirs")[1:]),) and work.fetch == ((f".from-here{far}/mine", str(far / "mine")),)
    assert set(work.files) == {"pkg/__init__.py", "pkg/go.py", "run.py", "a.yaml"} and (work.code / "a.yaml").exists()
    kept = json.loads((world.folder(job) / "work.json").read_text())
    assert "carried" in kept and "data_outside" not in kept  # tools older than a field read what does not need it
    (repo / "old.ckpt").write_text("")  # git does not track it
    unsent = submit.submit([*words, "--name", "unsent", "--fetch-back", str(far / "mine"), "--", *command, "--init=old.ckpt"])
    assert "old.ckpt, not sent there" in record.load_asked(record.of_job(gpu_jobs.read_sidecar(unsent))).out["free"]
    left_out = submit.submit([*words, "--name", "left-out", "--fetch-back", str(far / "mine"), "--", *command, str(far / "theirs")])
    assert world.where(left_out) == "here"  # it names a folder that is not sent
    asked = record.load_asked(record.of_job(gpu_jobs.read_sidecar(left_out)))
    assert set(asked.out) == {"paid", "free"} and "theirs, not sent there" in asked.out["free"]
    (repo / "train").mkdir()
    (far / "mine" / "last").symlink_to(tmp_path / "nowhere")
    capsys.readouterr()
    unfit = submit.submit([*words, "--name", "unfit", "--fetch-back", str(far / "mine"), "--", *command, "train"])
    assert world.where(unfit) == "here" and "holds a link that would lead nowhere there" in record.load_asked(record.of_job(gpu_jobs.read_sidecar(unfit))).out["free"]
    (far / "mine" / "last").unlink()
    (repo / "pkg" / "big.npy").write_text("")
    submit.submit([*words, "--name", "mode", "--fetch-back", str(far / "mine"), "--", *command, "train", "--dir=pkg"])
    said = capsys.readouterr().out
    assert "note: train: in the command, and also a folder here that does not go" in said and "of pkg only what git tracks goes (big.npy does not)" in said


REFUSED, TOLD, NOTHING = "refused", "told", "nothing"


@pytest.mark.parametrize(("policy", "extra", "busy_here", "becomes"), [
    ("enforce", ("--gpu",), False, REFUSED),  # also one that would start at once
    ("enforce", (), False, REFUSED),  # also one without a GPU
    ("enforce", ("--gpu", "--max-jobs", "2"), False, REFUSED),
    ("enforce", ("--gpu", "--after", "77"), True, REFUSED),
    ("enforce", ("--gpu", "--local-reason", "it times this machine"), True, NOTHING),
    ("enforce", ("--gpu", "--node", "n1"), True, NOTHING),
    ("waiting", ("--gpu",), True, REFUSED),
    ("waiting", ("--gpu",), False, TOLD),
    ("waiting", ("--gpu", "--after", "77"), True, TOLD),
    ("waiting", ("--gpu", "--max-jobs", "2"), True, TOLD),  # it has chosen to share this card
    ("waiting", (), True, TOLD),
    ("recommend", ("--gpu",), True, TOLD),
    ("off", ("--gpu",), True, NOTHING),
])
def test_a_job_says_where_its_results_go_or_why_it_stays(
        world: World, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch, tmp_path: Path, policy: str, extra: tuple[str, ...], busy_here: bool, becomes: str) -> None:
    shared = site_config.Node("n1", 20, 1000, (site_config.Gpu(0, "GPU-1", "/dev/nvidia0", "x", shards=12),))  # there a job without --max-jobs has a level too
    world.site, world.gpu_free = dataclasses.replace(world.site, say_where=site_config.SayWhere(policy), nodes=(shared,)), not busy_here
    monkeypatch.setattr(submit, "known_to_slurm", lambda _: True)
    read: list[str] = []
    monkeypatch.setattr(submit, "settle_reading", lambda *_a, **_k: read.append("read"))
    others = "paid, free" if "--gpu" in extra else "lent"
    if "--gpu" not in extra:
        lend(world, gpus_free=1)
    argv = ["--project", "p", "--what", "w", "--class", "restart", "--mem", "10G", "--workdir", str(world.repo), "--no-check", "x", "--name", "n", *extra,
            "--", str(tmp_path / "env" / "python"), "run.py", f"--out={tmp_path}/far.csv", f"{tmp_path}"]
    (tmp_path / "env").mkdir()
    (tmp_path / "env" / "python").touch()  # each machine has its own: no folder to name
    if becomes == REFUSED:
        with pytest.raises(submit.Refused, match=f"could also run on .*{others}") as refused:
            submit.submit(argv)
        assert "--fetch-back DIR" in str(refused.value) and "--local-reason" in str(refused.value) and f"names {tmp_path}." in str(refused.value)
        assert ("without --max-jobs, which such a job cannot have" in str(refused.value)) == ("--max-jobs" in extra)
        assert bool(read) == (policy == "waiting")  # one always refused is not read first, which takes minutes
        world.site = dataclasses.replace(world.site, outside={}, remotes={})  # a user with no other machine is asked nothing
    capsys.readouterr()
    job = submit.submit(argv)
    assert ("could also run on" in capsys.readouterr().err) == (becomes == TOLD)
    assert gpu_jobs.read_sidecar(job).get("local_reason") == (extra[-1] if "--local-reason" in extra else None)


def test_memory_that_nobody_shared_out_is_counted_once_and_the_submitter_is_told(world: World, capsys: pytest.CaptureFixture[str]) -> None:
    """25 December 2026: 60 GB asked was read as 60 of the GPU's and 60 beside it, so a machine of 117 GB whose GPU has none of its own was refused."""
    world.gpu_free = False
    big = world.hand_in(mem="40G")
    asked = record.load_asked(record.of_job(gpu_jobs.read_sidecar(big)))
    assert not asked.split_known and asked.total_gb == asked.card_gb == asked.other_gb
    assert places.short_of_memory(asked, None, 50.0) == "" and "needs 43 GB of memory" in places.short_of_memory(asked, None, 40.0)
    assert "until --card-gb N says what the job needs" in capsys.readouterr().out and world.where(big) != "free"
    told = record.load_asked(record.of_job(gpu_jobs.read_sidecar(job := world.hand_in("--card-gb", "9", mem="40G"))))
    assert told.split_known and told.total_gb == pytest.approx(42.9, abs=0.1) and world.where(job) == "free"


def test_a_waiting_job_is_told_of_a_free_machine_that_only_its_wording_rules_out(world: World, capsys: pytest.CaptureFixture[str]) -> None:
    """26 December 2026: a job's Python stood inside `bash -c`, so it waited here beside a free machine, and only the table of a submission said why."""
    lend(world, gpus_free=1)

    def told(*command: str) -> list[str]:
        submit.submit(["--project", "p", "--what", "w", "--class", "resume", "--resume-ok", "--gpu", "--mem", "10G", "--repo", str(world.repo), "--entry", "run.py", "--workdir", str(world.repo),
                       "--fetch-back", "results", "--no-check", "x", "--name", "n", "--dry-run", "--", *command])
        return [line for line in capsys.readouterr().out.splitlines() if hand_in.ONLY_THE_WORDING in line]

    hidden = ("bash", "-c", "python run.py && python run.py")
    assert told(*hidden) == []  # the GPU here is free
    world.gpu_free = False
    (line,) = told(*hidden)
    assert "lent" in line and "--remote-python NAME=PATH" in line
    assert told("python", "run.py") == []  # it goes there
    world.lent = dataclasses.replace(world.lent, gpus_free=0)
    assert told(*hidden) == []  # not free either
    world.lent = dataclasses.replace(world.lent, gpus_free=1)
    others = dataclasses.replace(world.site.remotes["lent"], access=site_config.Access(owner="ann", projects=("its-own",)))
    world.site = dataclasses.replace(world.site, remotes={"lent": others})
    assert told(*hidden) == []  # no other wording would open it
    world.site = dataclasses.replace(world.site, remotes={}, outside={"free": FREE})
    assert len(told(*hidden)) == 1
    files.note_refusal("free", FREE.accelerators[0].name, world.now)
    assert told(*hidden) == []  # it had no machine a while ago
    named = dataclasses.replace(FREE, kind=site_config.OutsideKind.CLUSTER, max_open=9)
    world.site = dataclasses.replace(world.site, outside={"named": named})
    world.left["named"] = 100.0
    assert told(*hidden) == []  # only for a job that names it


def test_a_waiting_job_is_told_once_of_a_free_gpu_that_nvidia_code_does_not_run_on(world: World, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch) -> None:
    mac = site_config.Outside(site_config.OutsideKind.PULL, (site_config.Accelerator("M2", site_config.Runs.MPS, 10, 34.0, rate=1),),
                              spend_required=False, access=site_config.Access(title="My Mac"))
    world.site = dataclasses.replace(world.site, outside={"mac": mac})
    monkeypatch.setattr(sites_view, "saved", lambda *_a: sites_view.View(sites_view.Balance(world.now, Credit(30.0, "units", 0, free=True))))
    shut: list[str] = []
    monkeypatch.setattr(places.lenders, "away", lambda *_a: "its lid is closed" if shut else "")
    monkeypatch.setattr(submit, "known_to_slurm", lambda _job: True)
    line = "My Mac (M2, an Apple GPU). If its code runs there too, and it is not compared with runs on another kind of GPU: --runs cuda,mps"

    def ordinary(*extra: str, mem: str = "10G") -> str:
        return submit.submit(["--project", "p", "--what", "w", "--class", "restart", "--gpu", "--mem", mem, "--repo", str(world.repo), "--workdir", str(world.repo),
                              "--no-check", "x", "--name", "n", *extra, "--", "python", "run.py"])

    def told() -> str:
        return "".join(f"{said}\n" for said in capsys.readouterr().out.splitlines() if "If its code runs there too" in said)

    world.hand_in()
    ordinary()
    assert told() == ""  # the GPU here is free
    world.gpu_free = False
    world.hand_in()
    assert told() == f"[submit] place: free now, and this job waits: {line}\n"
    ordinary()
    assert told() == f"[submit] free now, and this job waits: {line}, with --fetch-back RESULTS\n"
    world.hand_in(mem="40G")  # more than its 34 GB
    ordinary(mem="40G")
    world.hand_in("--after", "77")
    ordinary("--after", "77")
    world.hand_in("--only", "here")
    world.hand_in("--runs", "cuda,xpu")  # it has said what its code runs on, and waits
    ordinary("--local-reason", "it times this machine")
    shut.append("closed")
    world.hand_in()
    ordinary()
    assert told() == ""
    shut.clear()
    for job_class in ("resume", "restart"):  # one that starts from nothing too: no service ends a machine of one's own
        assert world.where(job := world.hand_in("--runs", "cuda,mps", job_class=job_class, spend="")) == "mac" and told() == ""
        del world.jobs[job]
