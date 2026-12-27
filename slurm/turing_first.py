"""Turing first: a local GPU job that would wait here is refused while the site's idle alternative is idle.

Owner's rule, 30 Nov: check the other box (the site file's `idle_alternative`, a `[remote.NAME]`) before queuing on this
one. It lived only in memory and was skipped (a pytest GPU job waited ~2 h behind another project's job while the
other box sat idle). `submit.py` calls this; the decision is a small pure function so it can be tested alone.

The three inputs of the decision: whether the job can start here now (`local_verdict`, from the same room figures
`submit.py` prints), what the other box's own status output says (`read`, through `remote.status`), and a declared
reason (`--local-reason`). Nothing here moves a job: a refusal names the remedy and the user re-runs it.
"""

from __future__ import annotations

import re
import shlex
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import StrEnum

import jobs_view
import remote
import site_config

#: The submit command as installed (README quick start); the remedy shows the user's own arguments after it.
SUBMIT_COMMAND = "gpujobs-submit"
PREFIX = "[submit] turing-first:"  # the label every decision line carries (the owner's name for the rule)
WHERE = "[submit] where:"  # ... on a site that names no idle alternative (`say_where`)
# status.py's own line formats (`status.lines`, `card_lines`): a file format fact of the other site's tool.
_NODE = re.compile(r"^\[status\] node: ([^|\s]+)", re.MULTILINE)
_CARD = re.compile(r"^\[card\] (FREE|HELD|UNKNOWN)\b(.*)$", re.MULTILINE)
_NODE_IDLE = "idle"  # sinfo's %T for a node with nothing on it
_WAITING = "GPU jobs waiting"  # status.py's card line when jobs queue for a card that reads free


class Local(StrEnum):
    STARTS_NOW = "starts_now"
    WAITS = "waits"
    UNKNOWN = "unknown"  # slurm gave no figures


class RemoteState(StrEnum):
    IDLE = "idle"
    BUSY = "busy"
    UNREADABLE = "unreadable"  # unreachable, slow, or an output this reader does not know


class Verdict(StrEnum):
    NOT_APPLICABLE = "not_applicable"
    STARTS_HERE = "starts_here"
    ROOM_UNKNOWN = "room_unknown"
    DECLARED = "declared"
    REMOTE_BUSY = "remote_busy"
    REMOTE_UNREADABLE = "remote_unreadable"
    REFUSED = "refused"
    UNSAID = "unsaid"  # it says neither where its results go nor why it stays, and the site refuses one that waits (`say_where`)


@dataclass(frozen=True)
class Reading:
    state: RemoteState
    detail: str = ""


@dataclass(frozen=True)
class Decision:
    verdict: Verdict
    detail: str = ""  # why not applicable, the reason given, or what the other box said

    def line(self, alternative: str) -> str:
        text = {
            Verdict.NOT_APPLICABLE: f"not applicable ({self.detail})",
            Verdict.STARTS_HERE: "allowed: it starts now here",
            Verdict.ROOM_UNKNOWN: "allowed: slurm gave no room figures here, so whether it waits could not be judged",
            Verdict.DECLARED: f"allowed: declared reason: {self.detail}",
            Verdict.REMOTE_BUSY: f"allowed: {alternative} is not idle ({self.detail})",
            Verdict.REMOTE_UNREADABLE: f"allowed: {alternative} could not be read ({self.detail}); failing open",
            Verdict.REFUSED: f"refused: it would wait here and {alternative} is idle ({self.detail})",
            Verdict.UNSAID: "refused: it would wait here, and it says neither where its results go nor why it must stay",
        }[self.verdict]
        return f"{PREFIX if alternative or self.verdict is Verdict.NOT_APPLICABLE else WHERE} {text}"


def local_verdict(rooms: list[jobs_view.NodeRoom] | None) -> Local:
    """From `jobs_view.rooms_now`'s answer for this job's need: a node with nothing lacking starts it now."""
    if rooms is None:
        return Local.UNKNOWN
    return Local.STARTS_NOW if any(not room.lacks for room in rooms) else Local.WAITS


def parse_status(text: str) -> Reading:
    """The other site's `status.py` output as idle (its node idle and its card free with no GPU job waiting) or busy;
    unreadable when it has no node line or its card verdict is unknown."""
    node, card = _NODE.search(text), _CARD.search(text)
    if node is None or card is None:
        return Reading(RemoteState.UNREADABLE, "its status output has no node and card line")
    if card.group(1) == "UNKNOWN":
        return Reading(RemoteState.UNREADABLE, "its card state is unknown")
    if node.group(1) != _NODE_IDLE:
        return Reading(RemoteState.BUSY, f"node {node.group(1)}")
    if card.group(1) == "HELD":
        return Reading(RemoteState.BUSY, "its card is held")
    if _WAITING in card.group(2):
        return Reading(RemoteState.BUSY, "GPU jobs wait for its card")
    return Reading(RemoteState.IDLE, "node idle, card free")


def read(site: site_config.Site, name: str) -> Reading:
    """Read `name`'s status within its `status_timeout_s` (site file), through the reader `status.py --site` uses."""
    try:
        timeout = remote.pick(site, name).status_timeout_s
        return parse_status(remote.status(site, name, timeout=timeout))
    except (remote.RemoteRefused, OSError) as error:  # no ssh program at all is as unreachable as a dead host
        return Reading(RemoteState.UNREADABLE, str(error))


def decide(*, alternative: str, gpus: int, via_site: bool, after: Sequence[str], local: Local, reason: str,
           read_remote: Callable[[], Reading], closed: str = "", asks: bool = False) -> Decision:
    """The rule. `read_remote` is called only when the answer depends on it (the job would wait here, no reason given).
    `closed`: why the alternative does not take this job (`access.py`), "" when it does. `asks`: the job says neither where
    its results go nor why it stays, has another machine to run on, and the site refuses such a job when it would wait.

    A job queued `--after` a job of this box's slurm is not the rule's: a slurm dependency does not cross boxes, and
    such a job usually reads its upstream's output here. It is also the case the room figures misread, since the card
    it waits for is often held by its own upstream (5 Dec 2026: a chain's rank step was refused behind its own training
    job, leaving the chain half queued)."""
    if via_site:
        return Decision(Verdict.NOT_APPLICABLE, "--site given")
    if not gpus:
        return Decision(Verdict.NOT_APPLICABLE, "CPU-only job")
    if after:
        return Decision(Verdict.NOT_APPLICABLE, f"queued after job {', '.join(after)} on this box")
    if not alternative and not asks:
        return Decision(Verdict.NOT_APPLICABLE, "no idle_alternative in the site file")
    if closed and not asks:
        return Decision(Verdict.NOT_APPLICABLE, closed)
    if local is Local.STARTS_NOW:
        return Decision(Verdict.STARTS_HERE)
    if local is Local.UNKNOWN:
        return Decision(Verdict.ROOM_UNKNOWN)
    if reason:
        return Decision(Verdict.DECLARED, reason)
    unsaid = Decision(Verdict.UNSAID)
    if closed or not alternative:
        return unsaid
    reading = read_remote()
    if reading.state is RemoteState.IDLE:
        return Decision(Verdict.REFUSED, reading.detail)
    if asks:
        return unsaid
    if reading.state is RemoteState.BUSY:
        return Decision(Verdict.REMOTE_BUSY, reading.detail)
    return Decision(Verdict.REMOTE_UNREADABLE, reading.detail)


#: Where a job that names its results folder starts; an urgent one with a GPU, and one without, which goes nowhere by itself.
ON_THE_BEST = "It then starts on the best machine that is free, this one included"
HERE_OR_ELSEWHERE = "It starts here, or on the best machine that is free when what runs here cannot be paused"
AS_AN_ORDINARY_JOB = f"For that hand it in with {SUBMIT_COMMAND} --level high, not as urgent work. It then starts on the best machine that is free, this one included"


def both_ways(others: Sequence[str], folders: Sequence[str], *, pays: Sequence[str] = (), then: str = ON_THE_BEST, without: str = "") -> str:
    """What a job says instead of nothing. `folders`: those outside the repository that its own command names. `pays`: those of `others` that cost credit.
    `without`: an option of the job that one for any machine cannot have."""
    named = f" Its command names {', '.join(folders)}." if folders else ""
    first = f"without {without}, which such a job cannot have, " if without else ""
    credit = f" One that costs credit ({', '.join(pays)}) also needs --spend N." if pays else ""
    return (f"this job says neither where its results go nor why it stays here, and it could also run on {', '.join(others)}. Say one of two things.\n"
            f"  1. Where its results go: {first}--fetch-back DIR for each folder it writes, and --data DIR for each it only reads (inside the project or not). "
            f"{then}; code, data and settings are sent, the command's paths follow, and the results come home.{credit}{named}\n"
            "  2. Why it must run here: --local-reason 'why' (it times this machine, it talks to a program here, it takes a minute). "
            "Data or earlier results that lie on this machine are no reason: --data sends them.")


def remedy(argv: list[str], alternative: str, arguments: object) -> str:
    """The refusal's text: the user's own arguments with `--site NAME` put first, what they must add for a remote
    submission, and where the refusal may be wrong. Names no way around the rule other than `--local-reason`."""
    again = shlex.join([SUBMIT_COMMAND, "--site", alternative, *argv])
    must = []
    if getattr(arguments, "repo", None) is None or not getattr(arguments, "entry", None):
        must.append("--repo DIR and --entry SCRIPT (the entry script's imports decide which files are sent)")
    try:
        remote.interpreter(arguments)
    except remote.RemoteRefused:
        must.append("--remote-python PATH (the command does not start with a Python; PATH is the one the job runs there)")
    must.append("--data DIR for each data folder the job reads (inside --repo; one outside it also needs --data-base "
                "and --data-env)")
    return (f"this GPU job cannot start now on this box and {alternative} is idle. Run it there instead:\n  {again}\n"
            f"with, if not already given: {'; '.join(must)}.\n"
            "The refusal may be wrong when the job's data exists only on this box or the job must run on this box: "
            "then add --local-reason 'why', and it is queued here with that reason kept in its record.")
