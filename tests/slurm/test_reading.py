"""A long job is read by somebody else before it is queued: what is read, what passes, and that no option goes round it."""

from __future__ import annotations

import functools
import json
import subprocess
from argparse import Namespace
from pathlib import Path

import gpu_jobs
import pytest
import reading
import submit
import urgent
from site_config import Policy, Reading

KEEP = {"part": "the fit", "verdict": "KEEP", "reason": "it decides the count"}
CUT = {"part": "four more fits", "verdict": "CUT", "reason": "0.025 can not reach 0.055"}


def settings(**kept: object) -> Reading:
    return Reading(**{"policy": Policy.ENFORCE, "command": ("reader",), "over_minutes": 60, "wait_minutes": 1, "keep_days": 7, "projects": frozenset(),
                      "users": frozenset(), "leave_out": frozenset(), "stop_share": 0.25, **kept})


class Reader:
    def __init__(self, *parts: dict[str, str], out: str | None = None) -> None:
        self.asked: list[dict] = []
        self.out = json.dumps({"parts": parts, "job": "GO", "in_one_sentence": "so"}) if out is None else out

    def __call__(self, argv: list[str], **given: object) -> subprocess.CompletedProcess[str]:
        self.asked.append(json.loads(str(given["input"])))
        return subprocess.CompletedProcess(argv, 0, self.out, "")


@pytest.fixture(autouse=True)
def own_folders(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.setattr(gpu_jobs, "STATE_DIR", tmp_path / "state")
    (tmp_path / "state" / "jobs").mkdir(parents=True)
    (tmp_path / "run.sh").write_text("echo one")


def job(tmp_path: Path, **kept: object) -> Namespace:
    return Namespace(**{"project": "p", "name": "n", "what": "decides the count", "command": ["bash", "run.sh"], "workdir": tmp_path, "expect": None, "reading": None, **kept})


def ran(tmp_path: Path, hours: float) -> None:
    leg = {"started_at": 0.1, "ended_at": 0.1 + hours * 3600, "exit": 0}
    # as the job wrapper writes it: the last leg is among the legs
    (tmp_path / "state" / "jobs" / "1.json").write_text(json.dumps({"project": "p", "name": "n", "last_leg": leg, "legs": [leg]}))


def test_a_long_or_unknown_job_is_read_once_and_a_changed_script_again(tmp_path: Path) -> None:
    reader = Reader(KEEP)
    for _ in range(2):
        reading.settle(job(tmp_path), settings(), submit.seconds, run=reader)
    assert len(reader.asked) == 1
    assert reader.asked[0]["files"] == [str(tmp_path / "run.sh")]
    (tmp_path / "run.sh").write_text("echo two")
    reading.settle(job(tmp_path), settings(), submit.seconds, run=reader)
    assert len(reader.asked) == 2


def test_a_cut_part_refuses_the_job_and_asking_again_changes_nothing(tmp_path: Path) -> None:
    reader = Reader(KEEP, CUT)
    for _ in range(2):
        with pytest.raises(reading.ReadingRefused, match=r"0\.025 can not reach"):
            reading.settle(job(tmp_path), settings(), submit.seconds, run=reader)
    assert len(reader.asked) == 1


def test_a_small_part_cut_does_not_stop_the_job(tmp_path: Path) -> None:
    lines = reading.settle(job(tmp_path), settings(), submit.seconds, run=Reader(KEEP, {**CUT, "share_of_time": 0.1}))
    assert "0.025 can not reach" in lines[1]
    with pytest.raises(reading.ReadingRefused):
        reading.settle(job(tmp_path, what="more"), settings(), submit.seconds, run=Reader(KEEP, {**CUT, "share_of_time": 0.1}, {**CUT, "share_of_time": 0.4}))


@pytest.mark.parametrize("out", ["", "{}", '{"parts": []}', '{"parts": [{"part": "a", "verdict": "YES", "reason": "b"}]}', '{"parts": [{"part": "a", "verdict": "CUT", "reason": "b", "share_of_time": NaN}]}', "[1]"])
def test_a_reader_without_an_answer_refuses(tmp_path: Path, out: str) -> None:
    with pytest.raises(reading.ReadingRefused, match="gave no answer"):
        reading.settle(job(tmp_path), settings(), submit.seconds, run=Reader(out=out))


def test_a_short_job_is_not_read_and_an_earlier_long_run_outweighs_the_statement(tmp_path: Path) -> None:
    reader, short = Reader(KEEP), job(tmp_path, expect="10m")
    reading.settle(short, settings(), submit.seconds, run=reader)
    assert not reader.asked
    ran(tmp_path, 3)
    reading.settle(job(tmp_path, expect="10m"), settings(), submit.seconds, run=reader)
    assert len(reader.asked) == 1


def test_an_urgent_job_is_judged_by_its_own_limit_and_a_run_counts_once(tmp_path: Path) -> None:
    assert [reading.slurm_time_s(t) for t in ("90", "30:00", "2:00:00", "1-0", "1-2:30", "UNLIMITED")] == [5400, 1800, 7200, 86400, 95400, 0]
    reader, loose = Reader(KEEP), job(tmp_path, expect="10m", time="10:00:00")
    reading.settle(loose, settings(), submit.seconds, run=reader)
    assert not reader.asked and loose.time == "10:00:00"  # its own limit stays as given
    ran(tmp_path, 0.6)
    reading.settle(job(tmp_path), settings(), submit.seconds, run=reader)
    assert not reader.asked
    reading.settle(job(tmp_path, name="other", time="2:00:00"), settings(), submit.seconds, run=reader)
    assert len(reader.asked) == 1


def test_a_sheet_that_is_not_there_does_not_make_two_jobs_one(tmp_path: Path) -> None:
    reader = Reader(KEEP)
    for word in ("one", "x" * 5000):
        reading.settle(job(tmp_path, what=f"{word}; sheet: /no/such/sheet.yaml", command=["bash", "-c", word]), settings(), submit.seconds, run=reader)
    assert len(reader.asked) == 2


def test_a_site_without_a_reader_takes_only_what_was_read_where_it_came_from(tmp_path: Path) -> None:
    there = settings(command=())
    with pytest.raises(reading.ReadingRefused, match="has no reader"):
        reading.settle(job(tmp_path), there, submit.seconds)
    sent = job(tmp_path)
    reading.settle(sent, settings(), submit.seconds, run=Reader(KEEP))
    assert "read before it was sent" in reading.settle(job(tmp_path, reading=sent.reading), there, submit.seconds)[0]
    with pytest.raises(reading.ReadingRefused):
        reading.settle(job(tmp_path, what="another", reading=sent.reading), there, submit.seconds)
    reader = Reader(CUT)  # and one with a reader does not take a note
    with pytest.raises(reading.ReadingRefused):
        reading.settle(job(tmp_path, what="third", reading=sent.reading.replace("decides the count", "third")), settings(), submit.seconds, run=reader)
    assert reader.asked


@pytest.mark.parametrize(("lacks", "told"), [({"job_class": "resume", "resume_ok": False}, "--resume-ok"), ({"no_check": None}, "requires a check"), ({}, "")])
def test_what_is_refused_for_a_cheaper_reason_never_waits_for_the_reader(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
                                                                         lacks: dict[str, object], told: str) -> None:
    reader = Reader(KEEP)
    monkeypatch.setattr(reading, "settle", functools.partial(reading.settle, run=reader))
    here = Namespace(reading=settings(), require_check=Policy.ENFORCE, remotes={})
    asked = job(tmp_path, **{"dry_run": False, "job_class": "restart", "resume_ok": False, "check": None, "no_check": "none is possible", **lacks})
    if told:
        with pytest.raises(submit.Refused, match=told):
            submit.settle_reading(asked, here)
    else:
        submit.settle_reading(asked, here)
        assert "do not cut this command off" in capsys.readouterr().out
    assert bool(reader.asked) == (not told)


@pytest.mark.parametrize(("given", "sent"), [([], "1800"), (["--expect", "20m"], "20m")])
def test_an_urgent_job_handed_on_says_how_long_it_takes(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, given: list[str], sent: str) -> None:
    seen: list[list[str]] = []
    monkeypatch.setattr(submit, "submit", lambda argv: seen.append(argv) or "")
    arguments = urgent.parser().parse_args(["--project", "p", "--what", "w", "--time", "30", "--repo", str(tmp_path), "--entry", "run.py", *given, "--", "python", "run.py"])
    assert urgent.elsewhere(arguments, [], None) == 0
    assert seen[0][seen[0].index("--expect") + 1] == sent
