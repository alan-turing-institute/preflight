#!/usr/bin/env python3
"""Our jobs at the other slurm sites (`[remote.NAME]`), how busy those sites are, and what is left on our accounts at a service
(`[outside.NAME]`).

    sites_view.py refresh [--accounts] [NAME...]    # read the sites that are due (and the accounts), or the named ones now

Each reading is one call (ssh, or the service's own tool) and is kept in `<user state>/gpujobs/sites/NAME.json`: the last good one, and beside it since when
there has been no answer. A page or a list shows what is kept and never waits: it starts a refresh of its own
(`start_refresh`) for the next look, and nothing is read while nobody looks.

Which jobs are ours: all of the login's own account; on an account that several people share (`shared_account`), those that
`submit.py --site` noted (`<user state>/gpujobs/sent/NAME.jsonl`) when number, name and host agree, since numbers come round
again, those of the site's `my_projects`, and those that run in one of its `my_folders`. Other jobs are counted, never named.

Each of ours that has ended is also written once to `<user state>/gpujobs/used/NAME.jsonl`, which outlives the reading and the
site's entry: `usage.py` counts hours from it. Of one that failed, the end of its log is brought with the same call, once, and kept in
`<user state>/gpujobs/logs/NAME/` (`failed_log`): slurm there says itself where it is.
"""

from __future__ import annotations

import contextlib
import dataclasses
import gzip
import json
import math
import os
import shlex
import subprocess
import sys
import time
import uuid
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import AbstractContextManager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import endings
import fetch_record
import gpu_jobs
import jobs_view
import machines
import measure
import remote
import site_config
import specs
import transfer
from outside import borrowed, lenders
from outside.provider import UNIT, Credit, Refused, Unreadable

SENT, SITES, USED, LOGS = Path("gpujobs") / "sent", Path("gpujobs") / "sites", Path("gpujobs") / "used", Path("gpujobs") / "logs"
DAY_S = 86400
SYSTEMD_RUN_S = 10  # seconds to wait for the user's systemd to take a reading that nobody waits for
#: How far the clock of another machine may be off when a job is known by its name and time only.
CLOCK_SLACK_S = 120
#: `refresh`'s option for reading the accounts as well.
ACCOUNTS = "--accounts"
#: How much of a failed read's error is kept.
ERROR_TAIL_CHARS = 300
#: The state of a job that has left the queue there, while the accounting does not say how it ended.
GONE = "GONE"
#: One part of a reading: its output, whole and with its exit code, after a line that no output can hold (`mark` is new each time).
#: A pipe would hide that the command failed, and an error would read as an empty queue.
PART = 'part() { name=$1; shift; out=$("$@"); printf \'\\n%s %s %s\\n%s\' {mark} "$name" "$?" "$out"; }'
#: The name of a part that is the log of a job, before its number; and of the one after the last of them, without which that one may be cut off.
LOG, LOGS_WHOLE = "log:", "logs"
#: How long the logs of a reading may take there: slow ones cost themselves, never the queue.
LOGS_WAIT_S = 10
#: ... and one of them, so that a file on a disk that hangs keeps no other waiting; and how timeout(1) says that it was too long.
LOG_WAIT_S, TOO_LONG = 2, 124
#: Run there: of the jobs `{jobs}`, the ends of the logs of those that failed, the newest first. Where a job's output went slurm's accounting tells
#: (since 24.05), else its controller, as long as that remembers the job. Before a log stand the end and the name of its job: a number comes round again.
FAILED_LOGS = """{part}
end_of() {{
  SLURM_TIME_FORMAT=%s sacct -X -n -P -j "$1" -o End,JobName | tail -n 1
  at=$(sacct -X -n -P --expand-patterns -j "$1" -o StdOut 2>/dev/null | tail -n 1)
  [ -n "$at" ] || at=$(scontrol show job "$1" 2>/dev/null | sed -n 's/^ *StdOut=//p')
  timeout {each} sh -c '[ -f "$1" ] && tail -c {size} "$1"' sh "$at" 2>/dev/null
}}
sacct -X -n -P -j {jobs} -o JobID,State | grep -E '[|]({failed})$' | cut -d '|' -f 1 | sort -rn | head -n {most} |
while read -r job; do part {log}"$job" end_of "$job" </dev/null; done
part {whole} true"""
Runner = Callable[..., subprocess.CompletedProcess]


class NoAnswer(Exception):
    """The site did not answer, or not with a whole reading."""


@dataclass(frozen=True)
class Sent:
    """One job `submit.py --site` queued there, or one of ours first seen in its queue."""

    job: str  # its number there; "" when the connection broke before that was told
    host: str
    name: str  # as slurm there knows it: project:class:name
    what: str
    gpus: int
    at: float
    until: float = 0.0  # with no number: when the connection broke


@dataclass(frozen=True)
class Job:
    """One of ours there."""

    job: str
    name: str
    state: str
    reason: str = ""
    node: str = ""
    gpus: int = 0  # on all its nodes
    cpus: int = 0
    what: str = ""
    submitted: float = 0.0
    started: float = 0.0
    ended: float = 0.0
    shards: int = 0
    elapsed_s: float = 0.0  # what it ran, over all its legs, without the time it was suspended; known once it has ended
    exit_code: str = ""  # as `sacct` writes it, "1:0"; "" where it was not asked for

    @property
    def over(self) -> bool:
        return self.state == GONE or transfer.end_state(self.state) is not None

    @property
    def failed(self) -> bool:
        return self.state != GONE and self.over and endings.outcome(self.state) is endings.Outcome.FAILED


@dataclass(frozen=True)
class Used:
    """One of ours that has ended there, as kept for the usage report."""

    host: str
    job: str
    name: str
    gpus: int
    cpus: int
    started: float
    ended: float
    elapsed_s: float
    state: str = ""  # how it ended; "" in what was kept before 27 December 2026, until it is read once more
    what: str = ""
    submitted: float = 0.0
    exit_code: str = ""


@dataclass(frozen=True)
class Reading:
    at: float
    host: str
    login: str
    gpus: int  # this and the figures below: on nodes that take jobs, or on all when none does
    gpus_free: int
    gpus_ours: int  # held by our jobs, a card they have in shares too
    gpus_others: int  # held by anybody else
    cpus: int
    cpus_free: int
    waiting_others: int
    mem_mb: int  # what jobs there may have, in slurm MB
    mem_free_mb: int
    cards: tuple[gpu_jobs.Card, ...]  # empty where the login machine is not the one with the GPUs
    facts: specs.Facts | None  # what the machine is made of; None where the login machine is none of those that run jobs
    torch_package: str  # the version of the PyTorch it is timed with; "" where there is none
    facts_at: float  # when these three were read: once a day, the rest each time
    closed: tuple[str, ...]  # nodes that take no job now
    all_closed: bool
    jobs: tuple[Job, ...]
    accounts: tuple[str, ...] = ()  # those this login may use through that site (`--site NAME/ACCOUNT`), a line each, as its own tools say it
    waiting_cores: int = 0  # of `waiting_others`, those that only lack cores or memory (`_wants_cores`)


@dataclass(frozen=True)
class Balance:
    """What a service said is left on this user's account."""

    at: float
    credit: Credit


@dataclass(frozen=True)
class Failure:
    since: float  # the first read without an answer since the last good one
    at: float
    why: str


@dataclass(frozen=True)
class View:
    """What is kept about one site."""

    good: Reading | Balance | None = None
    failure: Failure | None = None

    @property
    def at(self) -> float:
        return max(self.good.at if self.good else 0.0, self.failure.at if self.failure else 0.0)


# -- what was sent ------------------------------------------------------------------------------------------------------


def _sent_path(name: str) -> Path:
    return fetch_record.user_state_home() / SENT / f"{name}.jsonl"


def _append(path: Path, record: Sent | Used) -> None:
    """Append one line, in one write, private to this user."""
    path.parent.mkdir(parents=True, exist_ok=True, mode=fetch_record.PRIVATE_DIR)
    handle = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, fetch_record.PRIVATE_FILE)
    try:
        os.write(handle, (json.dumps(dataclasses.asdict(record)) + "\n").encode())
    finally:
        os.close(handle)


def _records[Record: (Sent, Used)](path: Path, kind: type[Record]) -> list[Record]:
    """The records of a file, oldest first; a line that cannot be read is skipped."""
    found: list[Record] = []
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return found
    for line in lines:
        with contextlib.suppress(ValueError, TypeError):
            found.append(gpu_jobs.typed(kind(**json.loads(line))))
    return found


def note(name: str, entry: Sent) -> None:
    _append(_sent_path(name), entry)


def sent(name: str, host: str) -> list[Sent]:
    """What was sent to the site while its name meant this host, oldest first."""
    return [entry for entry in _records(_sent_path(name), Sent) if entry.host == host]


def used(name: str) -> list[Used]:
    """What has ended there of ours, on whatever hosts its name has meant; of a job written twice, what was written last."""
    return list({(entry.host, entry.job, entry.name): entry for entry in _records(fetch_record.user_state_home() / USED / f"{name}.jsonl", Used)}.values())


def ended(name: str, reading: Reading | None) -> tuple[Job, ...]:
    """Ours that have ended there, of any age: a reading forgets them after `sent_days`."""
    found = {(entry.job, entry.name): Job(entry.job, entry.name, entry.state or GONE, gpus=entry.gpus, cpus=entry.cpus, what=entry.what, submitted=entry.submitted,
                                          started=entry.started, ended=entry.ended, elapsed_s=entry.elapsed_s if entry.started else 0.0, exit_code=entry.exit_code) for entry in used(name)}
    return tuple((found | {(job.job, job.name): job for job in (reading.jobs if reading else ()) if job.over}).values())


def used_names() -> list[str]:
    """The sites something is kept about, those that are gone from the site file too."""
    return sorted(path.stem for path in (fetch_record.user_state_home() / USED).glob("*.jsonl"))


def _keep_used(name: str, reading: Reading) -> None:
    """Write each job of the reading that has ended, once, and again when more is known of it. One the accounting never told of (`GONE`) has no times to count."""
    kept = set(used(name))
    for job in reading.jobs:
        if not job.over or job.state == GONE:
            continue
        entry = Used(reading.host, job.job, job.name, job.gpus, job.cpus, job.started, job.ended, job.elapsed_s or (max(job.ended - job.started, 0.0) if job.started else 0.0),
                     job.state, job.what, job.submitted, job.exit_code)
        if entry not in kept:
            _append(fetch_record.user_state_home() / USED / f"{name}.jsonl", entry)


def _log_path(name: str, job: Job) -> Path:
    """By its end too: a number comes round again, and a job that is run again fails again."""
    return fetch_record.user_state_home() / LOGS / name / f"{job.job}-{job.ended:.0f}.gz"


def _keep_log(name: str, job: Job, log: str | None) -> None:
    """`log`: None when there was none, which is kept as well, as an empty file: it is not asked for again."""
    path = _log_path(name, job)
    path.parent.mkdir(parents=True, exist_ok=True, mode=fetch_record.PRIVATE_DIR)
    fresh = path.with_name(f".{path.name}.{uuid.uuid4().hex}")
    fresh.touch(mode=fetch_record.PRIVATE_FILE)
    fresh.write_bytes(b"" if log is None else gzip.compress(log.encode()))
    fresh.replace(path)


def failed_log(name: str, job: Job) -> str | None:
    """The end of a failed job's log there, `jobs_view.NO_LOG` when it left none; None while it has not come."""
    try:
        kept = _log_path(name, job).read_bytes()
        return gzip.decompress(kept).decode(errors="replace") if kept else jobs_view.NO_LOG
    except (OSError, EOFError):
        return None


# -- one reading --------------------------------------------------------------------------------------------------------


def python_line(path: str, code: str) -> str:
    """The shell words that run a line of Python there; a leading `~/` is the login's home, as in a path typed there."""
    program = f'"$HOME"/{shlex.quote(path[2:])}' if path.startswith("~/") else shlex.quote(path)
    return f"{program} -c {shlex.quote(code)}"


def script(there: site_config.Remote, asked: Sequence[str], mark: str, *, facts: bool = False, logs: int = 0) -> str:
    """The shell line of one reading, compressed there: a queue is hundreds of kilobytes of JSON, and the link may be metered.
    `logs`: of how many of the jobs `asked` about that failed the log may come."""
    told = PART.replace("{mark}", mark)
    parts = ["part who id -un", "part queue squeue --json", "part nodes scontrol show nodes -o"]
    if asked:  # never with an empty list: `sacct -j ''` is not "nothing"
        parts.append(f"part ended env SLURM_TIME_FORMAT=%s sacct -X -D -n -P -j {shlex.quote(','.join(asked))} -o JobID,State,Start,End,AllocCPUS,ElapsedRaw,ExitCode,JobName")
        failed = "|".join(state for state in transfer.EndState if endings.outcome(state) is endings.Outcome.FAILED)
        ends = FAILED_LOGS.format(part=told, each=LOG_WAIT_S, size=jobs_view.LOG_END_BYTES, jobs=shlex.quote(",".join(asked)), failed=failed, most=logs, log=LOG, whole=LOGS_WHOLE)
        parts.append(f"timeout {LOGS_WAIT_S} sh -c {shlex.quote(ends)}")
    if there.submit_command and not there.shared_account:  # tools there that are too old say nothing, which is no fault
        parts.append(f"part accounts timeout {gpu_jobs.CARDS_WAIT_S} gpujobs-pool list --accounts 2>/dev/null")
    if facts:
        asks = {**{name: shlex.join(argv) for name, argv in measure.FACTS.items()},
                "torch": python_line(there.access.torch_python or "python3", measure.TORCH_PACKAGE)}
        # a machine without a GPU or a PyTorch is no fault: what these say of it must not hide what the queue's command says
        parts += ["part host uname -n", *(f"part {name} timeout {gpu_jobs.CARDS_WAIT_S} {words} 2>/dev/null" for name, words in asks.items())]
    line = "; ".join([told, *parts, "part whole true"])
    return remote.there_line(there.setup, f"{{ {line}; }} | gzip -c")


def split(blob: bytes, mark: str) -> dict[str, tuple[int, str]]:
    """Each part's exit code and output; raises `NoAnswer` when the end is missing."""
    try:
        text = gzip.decompress(blob).decode(errors="replace")
    except (OSError, EOFError) as error:
        raise NoAnswer(f"what came back is not whole ({error})") from None
    found = {}
    for piece in text.split(f"\n{mark} ")[1:]:
        head, _, out = piece.partition("\n")
        name, code = head.split()
        found[name] = (int(code), out)
    if "whole" not in found:
        raise NoAnswer("what came back is not whole")
    return found


def _made_of(parts: Mapping[str, tuple[int, str]], nodes: Sequence[Mapping[str, int | str]], now: float) -> dict[str, Any]:
    """The fields of a `Reading` about the machine itself. The login machine speaks only for itself: its facts count where it is one of
    the machines that run jobs, and its GPUs where they are all there are."""
    host = parts["host"][1].strip().partition(".")[0]
    found = specs.facts({name: parts[name][1] for name in measure.FACTS if not parts[name][0]})
    whole = len(found.cards) == sum(int(node["gpus"]) for node in nodes)
    found = found if whole else dataclasses.replace(found, cards=())
    return {"cards": found.cards, "facts": found if host in {str(node["name"]) for node in nodes} else None,
            "torch_package": "" if parts["torch"][0] else parts["torch"][1].strip(), "facts_at": now}


def _epoch(text: str) -> float:
    """A time of `sacct`'s; 0 for "None" or "Unknown", as for a job that never started."""
    return float(text) if text.isdigit() else 0.0


def _ended(text: str, noted: Mapping[str, Sent]) -> dict[str, Job]:
    """The jobs that have ended, by `sacct`; one whose name is not the one we sent under is somebody else's. A requeued job has a
    line for each leg: it ended as the leg that started last did, and ran what they ran together."""
    legs: dict[str, list[tuple[str, float, float, int, float, str]]] = {}
    for line in text.splitlines():
        number, state, start, end, cpus, elapsed, code, name = (line.split("|", 7) + [""] * 7)[:8]  # the name is last and may itself hold a '|'
        entry = noted.get(number)
        if entry and entry.name == name:
            legs.setdefault(number, []).append((state, _epoch(start), _epoch(end), int(_epoch(cpus)), _epoch(elapsed), code))
    found = {}
    for number, its in legs.items():
        state, started, ended, cpus, _, code = max(reversed(its), key=lambda leg: leg[1])
        entry, over = noted[number], transfer.end_state(state)
        if over:
            found[number] = Job(number, entry.name, over, gpus=entry.gpus, cpus=cpus, what=entry.what, submitted=entry.at,
                                started=started, ended=ended, elapsed_s=sum(leg[4] for leg in its), exit_code=code)
    return found


def _found_again(name: str, noted: list[Sent], queue: Iterable[gpu_jobs.QueuedJob], login: str) -> list[Sent]:
    """The jobs whose number was never told, found by their name and the time they were sent, and noted from now on."""
    known = {entry.job for entry in noted if entry.job}
    lost = [entry for entry in noted if not entry.job and not any(e.job and (e.name, e.at) == (entry.name, entry.at) for e in noted)]
    again = []
    for entry in lost:
        job = next((j for j in queue if j.user == login and j.name == entry.name and j.job_id not in known
                    and entry.at - CLOCK_SLACK_S <= j.submitted <= entry.until + CLOCK_SLACK_S), None)
        if job:
            known.add(job.job_id)
            again.append(dataclasses.replace(entry, job=job.job_id))
            note(name, again[-1])
    return again


def _claimed(there: site_config.Remote, job: gpu_jobs.QueuedJob) -> bool:
    """Whether the site file says that a job of the shared account is ours, however it was sent."""
    return jobs_view.project_of(job.name) in there.my_projects or any(f"{job.folder}/".startswith(f"{folder}/") for folder in there.my_folders)


def read(name: str, there: site_config.Remote, before: Reading | None, tuning: site_config.Tuning, *, now: float, run: Runner = subprocess.run) -> Reading:
    """Ask the site once. `before`: the last good reading, so that how a job ended is asked for only once, and what the machine is
    made of once a day."""
    noted = sent(name, there.host)  # of any age: a job may run for weeks
    by_number = {entry.job: entry for entry in noted if entry.job}
    recent = {number for number, entry in by_number.items() if entry.at > now - tuning.sent_days * DAY_S}
    over = {job.job: job for job in (before.jobs if before else ()) if job.over and job.state != GONE and job.job in recent}
    # one that was read before its run time was kept is asked about once more, and one that failed until its log has come
    complete = {number for number, job in over.items() if (job.elapsed_s or job.ended <= job.started) and not (job.failed and not _log_path(name, job).exists())}
    mark = uuid.uuid4().hex
    asks = not before or now - before.facts_at >= tuning.facts_every_s
    try:
        done = run([*remote.shared_ssh(), there.host, script(there, sorted(recent - complete), mark, facts=asks, logs=tuning.logs_a_reading)], capture_output=True, check=False,
                   stdin=subprocess.DEVNULL, timeout=there.status_timeout_s)
    except subprocess.TimeoutExpired:
        raise NoAnswer(f"no answer within {there.status_timeout_s:g} s") from None
    said = " ".join(done.stderr.decode(errors="replace").split())[-ERROR_TAIL_CHARS:]
    if done.returncode:
        raise NoAnswer(said or f"ssh ended with {done.returncode}")
    parts = split(done.stdout, mark)
    for part in ("who", "queue", "nodes"):
        if parts[part][0]:
            raise NoAnswer(f"its {part} could not be read (exit {parts[part][0]}): {said}")
    login = parts["who"][1].strip()
    try:
        queue = gpu_jobs.parse_squeue(parts["queue"][1])
    except (ValueError, KeyError, TypeError, AttributeError) as error:
        raise NoAnswer(f"its queue is not readable ({type(error).__name__}: {error})") from None
    nodes = gpu_jobs.node_capacity(lambda argv, **_: subprocess.CompletedProcess(argv, 0, parts["nodes"][1])) or []
    if not there.shared_account:  # where others work under the same login, a job of the same name may well be theirs
        again = {entry.job: entry for entry in _found_again(name, noted, queue, login)}
        by_number, recent = by_number | again, recent | again.keys()
    ours, others = [], []
    for job in queue:
        entry = by_number.get(job.job_id)
        sent_by_us = entry is not None and entry.name == job.name
        mine = job.user == login and (not there.shared_account or sent_by_us or _claimed(there, job))
        if mine:
            what = entry.what if sent_by_us else job.comment
            if there.shared_account and not sent_by_us:  # noted like one sent from here, so that its end is asked for too
                note(name, Sent(job.job_id, there.host, job.name, what, max(job.gpus, job.gpus_total), job.submitted))
            ours.append(Job(job.job_id, job.name, job.state, job.reason, job.node, max(job.gpus, job.gpus_total), job.cpus, what, job.submitted, job.start,
                            shards=job.shards))
        else:
            others.append(job)
    if "ended" in parts and not parts["ended"][0]:  # a site may keep no accounting: then a job is just gone
        over |= _ended(parts["ended"][1], by_number)
    logs = [part for part in parts if part.startswith(LOG)]
    for part in logs if LOGS_WHOLE in parts else logs[:-1]:
        job = over.get(part.removeprefix(LOG))
        code, (whose, _, log) = parts[part][0], parts[part][1].partition("\n")
        if job and job.failed and code != TOO_LONG:
            _keep_log(name, job, None if code or whose != f"{job.ended:.0f}|{job.name}" else log)
    queued = {(job.job, job.name) for job in ours}
    gone = {n: Job(n, e.name, GONE, gpus=e.gpus, what=e.what, submitted=e.at) for n, e in by_number.items() if n in recent and n not in over}
    ended = sorted((job for job in {**over, **gone}.values() if (job.job, job.name) not in queued), key=lambda job: -job.submitted)
    usable = [node for node in nodes if gpu_jobs.takes_jobs(node)]
    shown = usable or nodes
    has, free_gpus = gpu_jobs.total_capacity(shown), sum(map(gpu_jobs.whole_cards_free, usable))
    holding, per_card = [job for job in ours if job.state in gpu_jobs.ACTIVE_STATES], has["shards"] // has["gpus"] if has["gpus"] else 0
    held = sum(job.gpus for job in holding) + (math.ceil(sum(job.shards for job in holding) / per_card) if per_card else 0)
    in_use = has["gpus"] - sum(map(gpu_jobs.whole_cards_free, shown))
    return Reading(
        at=now, host=there.host, login=login, gpus=has["gpus"], gpus_free=free_gpus, gpus_ours=min(held, in_use), gpus_others=max(in_use - held, 0),
        cpus=has["cpus"], cpus_free=has["cpus"] - has["cpus_used"] if usable else 0,
        mem_mb=has["mem_mb"], mem_free_mb=has["mem_mb"] - has["mem_used_mb"] if usable else 0,
        **(_made_of(parts, nodes, now) if asks else {key: getattr(before, key) for key in ("cards", "facts", "torch_package", "facts_at")}),
        all_closed=not usable,
        waiting_others=sum(job.waiting for job in others), waiting_cores=sum(map(_wants_cores, others)), closed=tuple(str(n["name"]) for n in nodes if n not in usable),
        jobs=(*ours, *ended),
        accounts=tuple(parts["accounts"][1].splitlines()) if "accounts" in parts and not parts["accounts"][0] else ())


# -- what is kept -------------------------------------------------------------------------------------------------------


def _folder() -> Path:
    return fetch_record.user_state_home() / SITES


def identity(there: machines.Machine) -> str:
    """What a reading is kept under beside the name, which may be given to another machine or account later."""
    return there.host if isinstance(there, site_config.Remote) else " ".join((there.kind, there.tool, there.env_file, *filter(None, [there.cluster and there.cluster.login.host, borrowed.owner_of(there.access.file)])))


def unit(name: str, there: machines.Machine) -> str:
    """What an account counts its credit in."""
    good = saved(name, identity(there)).good
    return good.credit.unit if isinstance(good, Balance) else UNIT


def _cards(raw: Iterable[Mapping[str, Any]]) -> tuple[gpu_jobs.Card, ...]:
    return tuple(gpu_jobs.typed(gpu_jobs.Card(**card)) for card in raw)


def _facts(raw: Mapping[str, Any] | None) -> specs.Facts | None:
    return gpu_jobs.typed(specs.Facts(**{**raw, "cards": _cards(raw["cards"]),
                                         "cores": tuple(gpu_jobs.typed(specs.CoreKind(**kind)) for kind in raw["cores"])})) if raw else None


def _good(raw: Mapping[str, Any]) -> Reading | Balance:
    if "credit" in raw:
        return gpu_jobs.typed(Balance(raw["at"], gpu_jobs.typed(Credit(**raw["credit"]))))
    return gpu_jobs.typed(Reading(**{**raw, "closed": tuple(map(str, raw["closed"])), "cards": _cards(raw["cards"]), "facts": _facts(raw["facts"]),
                                     "accounts": tuple(map(str, raw.get("accounts", ()))),
                                     "jobs": tuple(gpu_jobs.typed(Job(**job)) for job in raw["jobs"])}))


def saved(name: str, host: str) -> View:
    """What is kept about the site or account; nothing when that was another's (`identity`)."""
    raw = gpu_jobs.read_json(_folder() / f"{name}.json") or {}
    try:
        good = _good(raw["good"]) if raw.get("good") else None
        failure = gpu_jobs.typed(Failure(**raw["failure"])) if raw.get("failure") else None
    except (TypeError, KeyError):  # of another version of these tools, or damaged: it is read afresh
        return View()
    return View(good, failure) if raw.get("host") == host else View()


def _save(name: str, host: str, view: View) -> None:
    _folder().mkdir(parents=True, exist_ok=True, mode=fetch_record.PRIVATE_DIR)
    gpu_jobs.write_json(_folder() / f"{name}.json", {"host": host, **dataclasses.asdict(view)})


def viewed(site: site_config.Site, *, accounts: bool = False) -> dict[str, machines.Machine]:
    """The sites this user may use whose queue is looked at: those that take jobs from here. With `accounts`, their accounts too."""
    user = gpu_jobs.current_user()
    found = {name: there for name, there in site.remotes.items() if there.submit_command} | (site.outside if accounts else {})
    return {name: there for name, there in found.items() if there.access.admits(user)}


def every_s(tuning: site_config.Tuning, there: machines.Machine) -> float:
    """How old a reading may get; over a link with a limit a site is read less often."""
    if isinstance(there, site_config.Outside):
        return tuning.credit_every_s
    return tuning.sites_metered_every_s if there.link_max_mb else tuning.sites_every_s


def due(site: site_config.Site, now: float, *, accounts: bool = False) -> list[str]:
    """The sites, and with `accounts` the accounts, whose reading is old."""
    return [name for name, there in viewed(site, accounts=accounts).items()
            if now - saved(name, identity(there)).at >= every_s(site.tuning, there)]


def _balance(name: str, there: site_config.Outside, now: float) -> Balance:
    try:
        return Balance(now, lenders.lender(name, there).credit())
    except (Refused, Unreadable) as error:
        raise NoAnswer(str(error)) from None


def _alone(*, wait: bool) -> AbstractContextManager[bool]:
    """Whether this is the only refresh of this user now; with `wait`, once it is."""
    return fetch_record.alone_in(_folder(), wait=wait)


def refresh(site: site_config.Site, names: Iterable[str] = (), *, accounts: bool = False, clock: Callable[[], float] = time.time,
            run: Runner = subprocess.run) -> dict[str, View]:
    """Read the named sites or accounts now, or without a name those that are `due` unless a refresh runs already; each on its own,
    so one that hangs keeps no other waiting. What is kept about each afterwards."""
    names, known = tuple(names), viewed(site, accounts=True)

    def one(name: str) -> View:
        there, now = known[name], clock()
        view = saved(name, identity(there))
        try:
            view = View(_balance(name, there, now) if isinstance(there, site_config.Outside)
                        else read(name, there, view.good, site.tuning, now=now, run=run))
        except Exception as error:  # noqa: BLE001  nobody sees this process: what is not kept here is never known, and asked again at each look
            why = str(error) if isinstance(error, NoAnswer | OSError) else f"{type(error).__name__}: {error}"
            view = View(view.good, Failure(view.failure.since if view.failure else now, clock(), why))
        _save(name, identity(there), view)
        if isinstance(view.good, Reading) and not view.failure:
            _keep_used(name, view.good)
        return view

    with _alone(wait=bool(names)) as alone:
        wanted = [name for name in names or due(site, clock(), accounts=accounts) if name in known] if alone else []
        if not wanted:
            return {}
        with ThreadPoolExecutor(len(wanted)) as pool:
            return dict(zip(wanted, pool.map(one, wanted), strict=True))


def _wants_cores(job: gpu_jobs.QueuedJob | Job) -> bool:
    """It could start now if there were cores or memory for it: it needs no GPU, and waits neither for another job nor for a person."""
    return (job.state == gpu_jobs.State.PENDING and not (job.gpus or job.shards) and job.reason != gpu_jobs.Reason.DEPENDENCY
            and job.reason not in gpu_jobs.HELD_REASONS)


def busy(name: str, there: site_config.Remote, *, gpu: bool = True, run: Runner = subprocess.run) -> str:
    """Why no GPU can be had at that slurm at once, "" when one can: one is free, and nobody waits there. Without `gpu`, the same of a core.
    Asked again when the last answer is old."""
    tuning, now = gpu_jobs.TUNING, time.time()
    view = saved(name, identity(there))
    if now - view.at >= every_s(tuning, there):
        view = refresh(site_config.with_remote(gpu_jobs.load_site(), name, there), [name], run=run)[name]
    if view.failure or not isinstance(view.good, Reading):
        return f"no answer: {view.failure.why}" if view.failure else "it was never read"
    good = view.good
    if not (good.gpus_free if gpu else good.cpus_free):
        return "closed" if good.all_closed else f"all its {'GPUs' if gpu else 'cores'} are in use"
    if gpu:
        waiting = good.waiting_others + sum(job.state == gpu_jobs.State.PENDING for job in good.jobs)
    else:
        waiting = good.waiting_cores + sum(map(_wants_cores, good.jobs))
    return f"{jobs_view.counted(waiting, 'job')} already waiting there" if waiting else ""


def start_refresh(site: site_config.Site, python: str = sys.executable, *, accounts: bool = False) -> bool:
    """Start a refresh that nobody waits for, when something is due and none runs; whether one was started."""
    if not due(site, time.time(), accounts=accounts):
        return False
    with _alone(wait=False) as alone:
        if not alone:
            return False
    command = [python, str(Path(__file__).resolve()), "refresh", *([ACCOUNTS] if accounts else [])]
    if not start_apart(command):
        subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
    return True


def start_apart(command: list[str], *options: str) -> bool:
    """Start `command` through the user's own systemd, with these `options` of systemd-run; whether that took it. A page's service may be allowed to reach only a few
    hosts, and what it starts itself inherits that: a reading started there finds no service at all."""
    runtime = os.environ.get("XDG_RUNTIME_DIR") or f"/run/user/{os.getuid()}"
    try:
        done = subprocess.run(["systemd-run", "--user", "--collect", "--quiet", *options, "--", *command], env={**os.environ, "XDG_RUNTIME_DIR": runtime},
                              stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=SYSTEMD_RUN_S, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return False
    return done.returncode == 0


def clock(at: float) -> str:
    """A time of today as the hour, an older one with its day."""
    return time.strftime("%H:%M" if time.time() - at < DAY_S / 2 else "%d %b %H:%M", time.localtime(at))


def describe(view: View) -> str:
    """How busy the site is, or what is left on the account, and when that was read, in one line."""
    parts, good = [], view.good
    if isinstance(good, Balance):
        parts += [good.credit.said, f"read {clock(good.at)}"]
    elif good:
        running = sum(job.state == gpu_jobs.State.RUNNING for job in good.jobs)
        waiting = sum(job.state == gpu_jobs.State.PENDING for job in good.jobs)
        if good.gpus:
            parts.append(f"{good.gpus_free} of {jobs_view.counted(good.gpus, 'GPU')} free ({good.gpus_ours} in use by us, {good.gpus_others} by others)")
        parts.append(f"{good.cpus_free} of {jobs_view.counted(good.cpus, 'core')} free")
        parts.append(f"our jobs: {running} running, {waiting} waiting; others waiting: {good.waiting_others}")
        parts += [f"closed: {', '.join(good.closed)}"] if good.closed else []
        parts.append(f"read {clock(good.at)}")
    if view.failure:
        parts.append(f"no answer since {clock(view.failure.since)}: {view.failure.why}")
    if not parts:
        parts.append("not read yet")
    return gpu_jobs.printable("; ".join(parts))


def main(argv: list[str]) -> int:
    if argv[:1] != ["refresh"]:
        print(__doc__, file=sys.stderr)
        return 2
    refresh(machines.mine(gpu_jobs.load_site()).site, [word for word in argv[1:] if word != ACCOUNTS], accounts=ACCOUNTS in argv)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
