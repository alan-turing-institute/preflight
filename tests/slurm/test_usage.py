"""usage.py: hours by person, machine and project, from this slurm, the user's account books and what is kept of other slurms."""

from __future__ import annotations

import dataclasses
import getpass
import json
import os
from datetime import datetime
from pathlib import Path

import gpu_jobs
import jobs_view
import pytest
import site_config
import sites_view
import usage
from conftest import a_reading
from outside import book
from outside.lenders import CORES
from outside.provider import Credit
from placement import record as placed
from sites_view import Balance, Job, View

SINCE, UNTIL = datetime(2026, 3, 1), datetime(2026, 3, 8)  # noqa: DTZ001 - local, like the times sacct prints
T0 = int(SINCE.timestamp())
HOUR = 3600
NOW = T0 + 30 * 24 * HOUR
NODE = "gpu-node-1"  # of the fixture's site file: one GPU cut into 12 shards


@pytest.fixture(autouse=True)
def state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    return tmp_path


def tres(cpus: int, gpus: int = 0, shards: int = 0, node: bool = True) -> list[dict]:
    found = [("cpu", "", cpus), ("node", "", int(node)), ("gres", "gpu", gpus), ("gres", "shard", shards)]
    return [{"type": kind, "name": name, "count": count} for kind, name, count in found if count]


def leg(start: float, hours: float, allocated: list[dict], *, user: str = "ann", project: str = "p", nodes: str = NODE, running: float | None = None,
        requested: list[dict] | None = None, state: str = "COMPLETED", spent_h: float = 0.0) -> dict:
    """One record of `sacct --json -D`; `running` is its elapsed time in hours when slurm had suspended it for the rest."""
    return {"job_id": 1, "name": f"{project}:resume:x", "user": user, "nodes": nodes, "state": {"current": [state]},
            "time": {"start": int(start), "end": 0 if state in {"RUNNING", "SUSPENDED"} else int(start + hours * HOUR), "elapsed": int((hours if running is None else running) * HOUR),
                     "total": {"seconds": int(spent_h * HOUR), "microseconds": 0}},
            "tres": {"allocated": allocated, "requested": requested or allocated}}


def read(*legs: dict) -> list[usage.Use]:
    return usage.here(gpu_jobs.load_site(), SINCE, UNTIL, NOW, lambda _argv: json.dumps({"jobs": list(legs)}))


def hours(uses: list[usage.Use], by: usage.By = usage.By.PERSON) -> dict[str, tuple[float, float]]:
    return {total.key[0]: (total.gpu_hours, total.core_hours) for total in usage.totals(uses, [by])}


def test_a_use_counts_in_each_day_for_the_hours_it_had_there(state: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    evening = T0 + 22 * HOUR  # Sunday 1 March, 22:00: two hours of it, two of Monday
    def read(*legs: dict) -> list[usage.Use]:
        return usage.here(gpu_jobs.load_site(), SINCE, UNTIL, evening + 4 * HOUR, lambda _argv: json.dumps({"jobs": list(legs)}))

    uses = read(leg(evening, 4, tres(4, 1), spent_h=8), leg(evening, 4, tres(2), project="q", state="RUNNING", spent_h=3))
    still = usage.by_period(read(leg(T0, 1, tres(4, 1), state="SUSPENDED")), usage.Bucket.DAY)
    assert [(str(r.first), r.gpu_hours, r.ended_core_hours) for r in still] == [("2026-03-01", 1.0, 0.0)]  # its hours stay on the day it ran
    rows = usage.by_period(uses, usage.Bucket.DAY)
    assert [(str(r.first), r.project, r.gpu_hours, r.core_hours, r.ended_core_hours, r.spent_core_hours) for r in rows] == [
        ("2026-03-01", "p", 2.0, 8.0, 8.0, 4.0), ("2026-03-01", "q", 0.0, 4.0, 0.0, 0.0),  # what a running job used is not known yet
        ("2026-03-02", "p", 2.0, 8.0, 8.0, 4.0), ("2026-03-02", "q", 0.0, 4.0, 0.0, 0.0)]
    weeks = usage.by_period(uses, usage.Bucket.WEEK)
    assert [(str(r.first), r.project, r.gpu_hours) for r in weeks] == [("2026-02-23", "p", 2.0), ("2026-02-23", "q", 0.0), ("2026-03-02", "p", 2.0), ("2026-03-02", "q", 0.0)]
    before = usage.by_period(read(leg(T0 - 3 * HOUR, 4, tres(2, 1), spent_h=4)), usage.Bucket.DAY)  # an hour of it lies in the window
    assert [(str(r.first), r.gpu_hours, r.spent_core_hours) for r in before] == [("2026-03-01", 1.0, 1.0)]
    assert read(leg(T0, 0, tres(2, 1)), leg(T0, 1, tres(2, 1), nodes=jobs_view.NO_NODE)) == []  # never started
    (shared,) = read(leg(T0, 6, tres(3, shards=3)))
    assert (shared.gpu_hours, shared.kind) == (1.5, "gb10")  # 3 of the card's 12 shards

    monkeypatch.setattr(gpu_jobs, "STATE_DIR", state / "jobs-state")

    def kept(job: str, project: str, handed_in: float, started: float | None = None, stayed: object = None) -> None:
        legs = {} if started is None else {"legs": [{"started_at": int(started + HOUR)}, {"started_at": int(started)}]}
        gpu_jobs.write_json(gpu_jobs.sidecar_path(job), {"job_id": job, "project": project, "submitted_at": int(handed_in),
                                                         "stayed": {"free": ["far"], "at": handed_in} if stayed is None else stayed, **legs})

    kept("1", "p", T0 - HOUR, T0 + 2 * HOUR)  # an hour of its wait lies before the window
    kept("2", "p", T0, T0 + HOUR)
    for job in ("3", "4", "5", "6"):
        kept(job, "q", T0)
    kept("7", "p", T0, T0 + HOUR, stayed={"free": "far"})  # a note that cannot be read counts as none
    asked: list[str] = []

    def accounting(argv: list[str]) -> str:
        asked.append(argv[-1])
        found = [("3", "PENDING", NODE, 0, 0), ("4", "CANCELLED", jobs_view.NO_NODE, 4294967294, T0 + 3 * HOUR),
                 ("5", "RUNNING", NODE, T0 + 5 * HOUR, 0)]  # nothing is known of job 6
        return json.dumps({"jobs": [{"job_id": int(job), "state": {"current": [word]}, "nodes": jobs_view.NO_NODE if word == "PENDING" else where,
                                     "time": {"start": start, "end": end}} for job, word, where, start, end in found]})

    assert usage.waited(SINCE, UNTIL, T0 + 10 * HOUR, accounting) == [usage.Waited("q", 18.0, 3), usage.Waited("p", 3.0, 2)]
    assert asked == ["3,4,5,6"]


def test_an_account_book_counts_the_borrower_and_outlives_its_site() -> None:
    kind = site_config.Accelerator("T4", site_config.Runs.CUDA, 2, 12.0, count=2)
    lent = site_config.Outside(site_config.OutsideKind.COLAB, (kind, site_config.Accelerator("HighMem", site_config.Runs.CPU, 8, 50.0)), tool="t")
    site = dataclasses.replace(gpu_jobs.load_site(), outside={"acct": lent})

    def note(where: str, machine: str, accelerator: str, user: str = "") -> None:
        book.write(book.path_of(where), book.Entry(machine, "w", "1", "p", accelerator, T0 - HOUR, T0 + 2 * HOUR, rate=3.0, user=user))

    note("acct", "a", "T4", user="bea")
    note("acct", "b", "HighMem")
    note("gone", "c", "A9")
    note("gone", "d", "CPU")
    found = {(use.machine, use.kind): use for use in usage.accounts(site, "me", SINCE, UNTIL)}
    assert {key: (use.person, use.gpu_hours, use.core_hours, use.credit, use.unit) for key, use in found.items()} == {
        ("acct", "T4"): ("bea", 4.0, 4.0, 6.0, "units"), ("acct", ""): ("me", 0.0, 16.0, 6.0, "units"),
        ("gone", "A9"): ("me", 2.0, 0.0, 6.0, "units"), ("gone", ""): ("me", 0.0, 0.0, 6.0, "units")}
    sites_view._save("acct", sites_view.identity(lent), View(Balance(T0, Credit(1.0, "hours", 0, free=True))))
    free = [use for use in usage.accounts(site, "me", SINCE, UNTIL) if use.machine == "acct"]
    assert [use.credit for use in free] == [0.0, 0.0]  # nobody pays for it
    assert {r.gpu_hours for r in usage.by_period(free, usage.Bucket.DAY)} == {4.0}


def test_a_run_at_another_slurm_of_ours_holds_the_cores_its_job_asked_for(state: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(gpu_jobs, "STATE_DIR", state / "jobs-state")
    me = getpass.getuser()
    for job, cpus in (("1", 4), ("2", 6)):  # job 3 left no record
        folder = state / "placed" / job
        placed.save_asked(folder, placed.Asked(job, "p", "n", True, placed.Shape("cpu", cpus, 0), False, (), {}, {}, (), None, None, "", (), (), ""))
        gpu_jobs.write_json(gpu_jobs.sidecar_path(job), {gpu_jobs.PLACED: {"folder": str(folder)}})
    for job, kind in (("1", CORES), ("2", "GPU"), ("3", CORES)):
        book.write(book.path_of("far"), book.Entry(f"run{job}", "w", job, job, kind, T0, T0 + 2 * HOUR))
    site = dataclasses.replace(gpu_jobs.load_site(), remotes={"far": site_config.Remote("box", "sync")}, outside={})
    found = {use.project: (use.gpu_hours, use.core_hours) for use in usage.accounts(site, me, SINCE, UNTIL)}
    assert found == {"1": (0.0, 8.0), "2": (2.0, 12.0), "3": (0.0, 0.0)}


def test_another_slurm_counts_what_was_kept_and_what_still_runs(state: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    ended = Job("1", "q:resume:old", "COMPLETED", gpus=2, cpus=4, started=T0, ended=T0 + 5 * HOUR, elapsed_s=HOUR)
    running = Job("2", "q:resume:new", "RUNNING", gpus=1, cpus=2, started=T0 + HOUR)
    placed = Job("3", "q:resume:acct-run.cluster-user", "RUNNING", gpus=1, cpus=2, started=T0)
    book.write(book.path_of("far"), book.Entry("acct-run", "w", "3", "q", "A9", T0, T0, user=""))
    reading = a_reading(at=T0 + 4 * HOUR, host="box", cards=(gpu_jobs.Card("A100", 80.0),), jobs=(ended, running, placed))
    sites_view._keep_used("far", reading)
    sites_view._save("far", "box", View(reading))
    site = dataclasses.replace(gpu_jobs.load_site(), remotes={"far": site_config.Remote("box", "sync")})
    found = usage.elsewhere(site, "me", SINCE, UNTIL, NOW)
    assert [(use.project, use.kind, use.gpu_hours, use.core_hours) for use in found] == [("q", "A100", 2.0, 4.0), ("q", "A100", 3.0, 6.0)]
    assert [r.gpu_hours for r in usage.by_period(found, usage.Bucket.DAY)] == [pytest.approx(5.0)]
    gone = usage.elsewhere(dataclasses.replace(site, remotes={}), "me", SINCE, UNTIL, NOW)
    assert [(use.machine, use.gpu_hours) for use in gone] == [("far", 2.0)]  # the machine is gone, its ended jobs are not

    (state / "bin").mkdir()
    (state / "bin" / "sacct").write_text(f"#!/bin/sh\necho '{json.dumps({'jobs': [leg(T0, 12, tres(4, 1))]})}'\n")
    (state / "bin" / "sacct").chmod(0o755)
    monkeypatch.setenv("PATH", f"{state / 'bin'}:{os.environ['PATH']}")
    assert usage.main(["--since", "2026-03-01", "--until", "2026-03-08", "--by", "person"]) == 0
    printed = capsys.readouterr().out.splitlines()
    assert printed[0] == "Used from 2026-03-01 up to, not including, 2026-03-08." and printed[-1] == usage.NOT_IN_IT
    assert printed[3].split() == ["ann", "12", "48"]
    assert usage.main(["--since", "2026-03-01", "--until", "2026-03-08", "--by", "machine", "--csv"]) == 0
    assert capsys.readouterr().out.splitlines()[:2] == ["machine,gpu_hours,core_hours,credit,unit", f"{NODE},12.0,48.0,0.0,"]
