"""outside/book.py: who used an outside site's credit, and what is still promised."""

from __future__ import annotations

import multiprocessing
import time
from dataclasses import replace
from multiprocessing.synchronize import Barrier
from pathlib import Path

import pytest
from outside import book

T4 = book.Entry("gj-a-0", "a", "7", "p", "T4", opened_at=0.0, at=3600.0)


def test_the_newest_reading_of_a_machine_counts_once_and_a_cut_line_costs_only_itself(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = book.path_of("c", {"XDG_STATE_HOME": str(tmp_path)})
    for at in (0.0, 1800.0, 3600.0):
        book.write(path, replace(T4, rate=1.25, at=at))
    book.write(path, replace(T4, rate="much", at=9000.0))
    with path.open("ab") as out:
        out.write(b'{"machine": "gj-a-0", "rate": 9\xff')
    entries = book.read(path)
    assert entries == {"gj-a-0": replace(T4, rate=1.25)} and entries["gj-a-0"].used == 1.25
    said = capsys.readouterr().err
    assert "skipping line 4" in said and "Entry.rate" in said and "skipping line 5" in said
    assert path.stat().st_mode & 0o777 == 0o600 and path.parent.stat().st_mode & 0o077 == 0
    assert book.read(tmp_path / "none.jsonl") == {}


def test_promised_is_what_live_work_may_still_use_over_all_its_machines() -> None:
    entries = [replace(T4, rate=2.0), replace(T4, machine="gj-a-1", rate=1.0), replace(T4, machine="gj-b-0", work="b", rate=6.0),
               replace(T4, machine="gj-old-0", work="ended", rate=50.0)]
    assert book.promised(entries, {"a": 5.0, "b": 5.0, "queued": 4.0}) == 2.0 + 0.0 + 4.0  # b went over its cap: never negative
    assert book.by_project([*entries, replace(T4, project="q", rate=500.0), replace(T4, project="old", at=1.0)], since=3600.0) == {
        "q": 500.0, "p": 59.0}


def test_a_machine_that_was_not_to_be_had_used_nothing() -> None:
    refused = replace(T4, rate=2.0, ended=book.NOT_OPENED)
    assert (refused.used, replace(refused, measured=True).used, replace(refused, ended="").used) == (0.0, 2.0, 2.0)  # measured: it was open


def test_a_rate_is_the_services_newest_figure_never_the_listed_one() -> None:
    entries = [replace(T4, rate=1.2, measured=True), replace(T4, rate=1.3, measured=True), replace(T4, rate=9.0),
               replace(T4, rate=7.0, accelerator="L4", measured=True)]
    assert (book.rate(entries, "T4"), book.rate(entries, "A100")) == (1.3, None)


def _claim(path: Path, balance: float, cap: float, together: Barrier) -> None:
    together.wait(10)
    with book.locked(path):
        left = balance - sum(entry.used for entry in book.read(path).values())
        time.sleep(0.05)
        if left >= cap:
            book.write(path, replace(T4, machine=multiprocessing.current_process().name, rate=cap))


def test_two_that_start_together_cannot_both_claim_the_last_credit(tmp_path: Path) -> None:
    path = tmp_path / "c.jsonl"
    together = multiprocessing.Barrier(2)
    both = [multiprocessing.Process(target=_claim, args=(path, 5.0, 4.0, together)) for _ in range(2)]
    for one in both:
        one.start()
    for one in both:
        one.join(10)
    assert len(book.read(path)) == 1
