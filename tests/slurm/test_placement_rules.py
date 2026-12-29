"""The rules by which a job gets its machine, on the figures of the benchmark (milliseconds a step, the larger network)."""

from __future__ import annotations


import pytest
from placement import rules
from placement.rules import HOUR_S, Paid, Place

HERE = Place("", "ours", 49.9)
A100, L4, T4 = (Place(f"colab@{kind}", kind, ms, price, "units", cheap=cheap, session_s=12 * HOUR_S)
                for kind, ms, price, cheap in (("A100", 17.5, 9.67, False), ("L4", 38.0, 2.73, True), ("T4", 64.6, 1.32, True)))
@pytest.mark.parametrize(("place", "paid", "waited_s", "word"), [
    (HERE, Paid.NO, 0, ""),
    (L4, Paid.DEFAULT, 3599, "waited 1 h"), (L4, Paid.DEFAULT, 3600, ""), (L4, Paid.NOW, 0, ""), (L4, Paid.NO, 9999, "--paid no"),
    (A100, Paid.DEFAULT, 9999, "--accel A100"), (A100, Paid.NOW, 9999, "--accel A100"),
    (Place("colab@A100", "", 17.5, 9.67, named=True), Paid.DEFAULT, 0, "waited 1 h"),
    (Place("colab@A100", "", 17.5, 9.67, named=True), Paid.NOW, 0, ""),
])
def test_credit_is_used_only_by_a_job_that_may(place, paid, waited_s, word):
    why = rules.waits_to_pay(place, paid, waited_s, HOUR_S)
    assert word in why if word else not why
