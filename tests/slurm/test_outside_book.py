"""outside/book.py: who used an outside site's credit, and what is still promised."""

from __future__ import annotations

import multiprocessing
import time
from dataclasses import replace
from pathlib import Path

import pytest
from outside import book

T4 = book.Entry("gj-a-0", "a", "7", "p", "T4", opened_at=0.0, at=0.0)


def test_the_newest_reading_of_a_machine_counts_once_and_a_cut_line_costs_only_itself(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = book.path_of("c", {"XDG_STATE_HOME": str(tmp_path)})
    for used, at in ((0.0, 0.0), (0.5, 1800.0), (1.25, 3600.0)):
        book.write(path, replace(T4, used=used, at=at))
    with path.open("a") as out:
        out.write('{"machine": "gj-a-0", "used": 9')
    entries = book.read(path)
    assert entries == {"gj-a-0": replace(T4, used=1.25, at=3600.0)}
    assert "skipping line 4" in capsys.readouterr().err
    assert path.stat().st_mode & 0o777 == 0o600 and path.parent.stat().st_mode & 0o077 == 0
    assert book.read(tmp_path / "none.jsonl") == {}


def test_promised_is_what_live_work_may_still_use_over_all_its_machines() -> None:
    entries = [replace(T4, used=2.0), replace(T4, machine="gj-a-1", used=1.0), replace(T4, machine="gj-b-0", work="b", used=6.0),
               replace(T4, machine="gj-old-0", work="ended", used=50.0)]
    assert book.promised(entries, {"a": 5.0, "b": 5.0, "queued": 4.0}) == 2.0 + 0.0 + 4.0  # b went over its cap: never negative


def test_a_rate_comes_from_long_machines_measured_alone() -> None:
    hour = replace(T4, at=3600.0, measured=book.Measured.BALANCE)
    entries = [replace(hour, used=9.0), *(replace(hour, used=used) for used in (1.2, 1.4, 1.3)),
               replace(hour, used=80.0, measured=book.Measured.RATE), replace(hour, used=70.0, accelerator="L4"),
               replace(hour, used=1.0, at=60.0)]
    assert book.rate(entries, "T4", newest=3, least_s=600) == pytest.approx(1.3)
    assert book.rate(entries, "A100", newest=3, least_s=600) is None
    assert book.by_project([*entries, replace(hour, project="q", used=500.0)], since=3600.0) == {"q": 500.0, "p": pytest.approx(162.9)}


def _claim(path: Path, balance: float, cap: float) -> None:
    with book.locked(path):
        left = balance - sum(entry.used for entry in book.read(path).values())
        time.sleep(0.05)
        if left >= cap:
            book.write(path, replace(T4, machine=multiprocessing.current_process().name, used=cap))


def test_two_that_start_together_cannot_both_claim_the_last_credit(tmp_path: Path) -> None:
    path = tmp_path / "c.jsonl"
    both = [multiprocessing.Process(target=_claim, args=(path, 5.0, 4.0)) for _ in range(2)]
    for one in both:
        one.start()
    for one in both:
        one.join(10)
    assert len(book.read(path)) == 1
