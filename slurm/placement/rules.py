"""The rules by which a job gets its machine: figures in, answers out, nothing read and nothing done.

A job starts at once on the fastest machine that can take it now. It moves when a better one frees up, no waiting job can use that
one, and the move pays for itself by the time the job has already run: no run time is ever estimated. A machine that costs credit
is used by default only for a job that has waited, never for the account's last free place, and a job there goes home when it can.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from enum import StrEnum

HOUR_S = 3600
DAY_S = 86400


class Paid(StrEnum):
    """`--paid`: may the job use machines that cost credit."""

    DEFAULT = "default"  # a cheap kind, once it has waited
    NOW = "now"  # at once when no machine without a price is free, and it stays there
    NO = "no"


class Network(StrEnum):
    """`--network`: which of the two timed networks the job is most like."""

    LARGE = "large"  # it keeps the GPU busy
    SMALL = "small"


@dataclass(frozen=True)
class Place:
    """One machine, or one kind of machine at a service, for one job."""

    name: str  # "" for this slurm's own; a `[remote.NAME]`; `NAME@KIND` at a service
    title: str
    ms: float | None = None  # a training step of the timing the job is most like (`specs.OnGpu`); None: not timed
    price: float = 0.0  # of the service's unit an hour; 0: nothing, or credit that fills up again by itself
    unit: str = ""
    cheap: bool = False  # its account's owner lets jobs use it without being named
    named: bool = False  # the job names it (`--accel`)
    session_s: float = math.inf  # the service ends the machine after this long
    out: str = ""  # why it cannot take this job, "" when it can

    @property
    def here(self) -> bool:
        return not self.name

    @property
    def paid(self) -> bool:
        return self.price > 0


def ranked(places: Iterable[Place]) -> list[Place]:
    """The fastest first; of two alike, the one without a price, then this slurm's own. One that was not timed comes last."""
    return sorted(places, key=lambda place: (place.ms is None, place.ms or 0.0, place.price, not place.here, place.name))


def choose(free: Iterable[Place]) -> Place | None:
    """Of the places a waiting job can have at once: the fastest without a price, else the fastest it may pay for."""
    order = ranked(free)
    return next((place for place in order if not place.paid), order[0] if order else None)


def times_as_fast(place: Place, other: Place) -> float | None:
    return None if place.ms is None or other.ms is None else other.ms / place.ms


def waits_to_pay(place: Place, paid: Paid, waited_s: float, after_s: float) -> str:
    """Why the job may not use a machine that costs credit now, "" when it may."""
    if not place.paid:
        return ""
    if paid is Paid.NO:
        return "it may use no credit (--paid no, or until its owner says so)"
    if not (place.cheap or place.named):
        return f"only for a job that names it: --accel {place.name.partition('@')[2]}"
    if paid is Paid.DEFAULT and waited_s < after_s:
        return f"once the job has waited {after_s / HOUR_S:g} h"
    return ""


def keeps_a_place_free(paid: Paid, *, moving: bool) -> bool:
    """Whether the account's last free place is not for this job: it is kept for one that cannot wait, and for a move."""
    return paid is Paid.DEFAULT and not moving


def pays_to_move(ran_s: float, now: Place, there: Place, move_s: float, lost_s: float) -> bool:
    """Whether the time the job has run on its machine, run again on the faster one, would save more than the move costs: the copy
    and set-up, and the work since its last checkpoint, which is done again there."""
    if now.ms is None or there.ms is None or there.ms >= now.ms:
        return False
    share = there.ms / now.ms
    return ran_s * (1 - share) > move_s + lost_s * share


def home(places: Iterable[Place]) -> Place | None:
    """The fastest machine without a price that can take the job."""
    return next((place for place in ranked(places) if not place.paid and not place.out), None)


def goes_home(paid: Paid, ran_s: float, move_s: float) -> bool:
    """Whether a job on a machine that costs credit leaves it for its home, which is free."""
    return paid is not Paid.NOW and ran_s > move_s


def cut_off(place: Place, rate: float, spend: float | None) -> str:
    """Why a job that cannot go on from a checkpoint would be ended there by the service, "" when its own limit comes first. `rate`: what an hour
    there takes of the credit, also where that counts as costing nothing."""
    if math.isinf(place.session_s) or (rate > 0 and spend is not None and spend / rate * HOUR_S < place.session_s):
        return ""
    most = f": it may go there with a --spend below {place.session_s / HOUR_S * rate:g}, if that is enough for it" if rate > 0 else ""
    return f"the service ends the machine after {place.session_s / HOUR_S:g} h, and this job would start from nothing{most}"


def must_ask(*, project_may_use: float, left: float, used: float, over_days: float, share: float, days: float) -> str:
    """Why the owner is asked before more of a project's jobs may use an account's credit, "" when nobody is: `project_may_use` by
    all its queued jobs together is over `share` of what is left, or at the rate of the last `over_days` it is gone within `days`."""
    if project_may_use > share * left:
        return f"this project's queued jobs could use {project_may_use:.1f} of the {left:.1f} left, over {share:.0%} of it"
    if used > 0 and left / (used / over_days) < days:
        return f"at the rate of the last {over_days:g} days the {left:.1f} left are gone in {left / (used / over_days):.0f} days"
    return ""


@dataclass(frozen=True)
class Stay:
    """A time the job spent on one machine, waiting for it left out."""

    start: float
    end: float
    where: str  # `Place.name`


def ran_there(stays: Sequence[Stay]) -> float:
    """How long the job has run on the machine it is on now, all its starts there since it was on another one."""
    order = sorted(stays, key=lambda stay: stay.start)
    total = 0.0
    for stay in reversed(order):
        if stay.where != order[-1].where:
            break
        total += max(stay.end - stay.start, 0.0)
    return total
