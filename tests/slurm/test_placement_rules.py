"""The rules by which a job gets its machine, on the figures of the benchmark (milliseconds a step, the larger network)."""

from __future__ import annotations

import math

import pytest
from placement import rules
from placement.rules import HOUR_S, Paid, Place

HERE = Place("", "ours", 49.9)
A100, L4, T4 = (Place(f"colab@{kind}", kind, ms, price, "units", cheap=cheap, session_s=12 * HOUR_S)
                for kind, ms, price, cheap in (("A100", 17.5, 9.67, False), ("L4", 38.0, 2.73, True), ("T4", 64.6, 1.32, True)))
LENT = Place("lent", "lent A100", 17.5)
TWIN = Place("twin", "the same machine elsewhere", 49.9)
UNTIMED = Place("new", "new")


def test_the_fastest_comes_first_then_the_one_without_a_price_then_our_own_and_an_untimed_one_last():
    assert rules.ranked([UNTIMED, T4, TWIN, A100, HERE, L4, LENT]) == [LENT, A100, L4, HERE, TWIN, T4, UNTIMED]
    assert rules.home([A100, L4, HERE, TWIN]) == HERE
    assert rules.home([Place("lent", "", 17.5, out="busy with others"), TWIN]) == TWIN
    assert rules.home([L4]) is None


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


def test_the_last_place_is_kept_for_a_job_that_cannot_wait_and_for_a_move():
    assert rules.keeps_a_place_free(Paid.DEFAULT, moving=False)
    assert not rules.keeps_a_place_free(Paid.NOW, moving=False)
    assert not rules.keeps_a_place_free(Paid.DEFAULT, moving=True)


@pytest.mark.parametrize(("ran_min", "lost_min", "moves"), [(11, 0, False), (12, 0, True), (12, 5, False), (17, 5, True)])
def test_a_move_pays_once_the_time_run_would_save_more_than_it_costs(ran_min, lost_min, moves):
    """From the L4 to the A100 (2.17 times as fast) with a move of 6 minutes the break-even is at 11.1 minutes; five lost minutes, done
    again in 2.3 there, put it at 15.4."""
    assert rules.pays_to_move(ran_min * 60, L4, LENT, 360, lost_min * 60) is moves


@pytest.mark.parametrize("there", [L4, TWIN, T4, UNTIMED])
def test_no_time_run_makes_a_job_move_to_a_machine_that_is_not_known_to_be_faster(there):
    assert not rules.pays_to_move(1e9, L4, there, 0, 0)


def test_a_job_goes_home_after_the_time_a_move_takes_unless_it_was_sent_to_stay():
    assert not rules.goes_home(Paid.DEFAULT, 360, 360)
    assert rules.goes_home(Paid.DEFAULT, 361, 360)
    assert not rules.goes_home(Paid.NOW, 1e9, 360)


def test_a_job_without_checkpoints_takes_a_machine_with_an_end_only_when_its_own_limit_comes_first():
    free = Place("kaggle@T4", "", 70, session_s=12 * HOUR_S)
    assert not rules.cut_off(HERE, 0.0, None)
    assert "12 h" in rules.cut_off(L4, 2.73, None) and "--spend below 32.76" in rules.cut_off(L4, 2.73, None)
    assert not rules.cut_off(L4, 2.73, 2.73 * 11.9)
    assert rules.cut_off(L4, 2.73, 2.73 * 12)
    assert not rules.cut_off(free, 1.0, 5) and rules.cut_off(free, 1.0, 12)  # an hour of free hours each hour: --spend ends it there too
    assert "--spend" not in rules.cut_off(free, 0.0, 5)  # nothing there says when the job ends


@pytest.mark.parametrize(("may_use", "used", "word"), [(59.9, 0, ""), (60.1, 0, "over 10%"), (1, 139, ""), (1, 141, "30 days")])
def test_the_owner_is_asked_before_much_of_the_credit_goes(may_use, used, word):
    why = rules.must_ask(project_may_use=may_use, left=600, used=used, over_days=7, share=0.1, days=30)
    assert word in why if word else not why


def test_a_place_without_an_end_is_never_cut_off():
    assert math.isinf(HERE.session_s)
    assert rules.times_as_fast(LENT, HERE) == pytest.approx(2.85, abs=0.01)
    assert rules.times_as_fast(UNTIMED, HERE) is None
