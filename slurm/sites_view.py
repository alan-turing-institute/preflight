#!/usr/bin/env python3
"""Our jobs at the other slurm sites (`[remote.NAME]`), and how busy those sites are.

    sites_view.py refresh [NAME...]    # read the sites that are due, or the named ones now

Each reading is one ssh call and is kept in `<user state>/gpujobs/sites/NAME.json`: the last good one, and beside it since when
there has been no answer. A page or a list shows what is kept and never waits: it starts a refresh of its own
(`start_refresh`) for the next look, and nothing is read while nobody looks.

Which jobs are ours: all of the login's own account; on an account that several people share (`shared_account`), those that
`submit.py --site` noted (`<user state>/gpujobs/sent/NAME.jsonl`) when number, name and host agree, since numbers come round
again, and those of the site's `my_projects`. Other jobs are counted, never named.
"""

from __future__ import annotations

import contextlib
import dataclasses
import fcntl
import gzip
import json
import os
import shlex
import subprocess
import sys
import time
import uuid
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import fetch_record
import gpu_jobs
import jobs_view
import machines
import remote
import site_config
import transfer

SENT, SITES = Path("gpujobs") / "sent", Path("gpujobs") / "sites"
DAY_S = 86400
#: How far the clock of another machine may be off when a job is known by its name and time only.
CLOCK_SLACK_S = 120
#: How much of a failed read's error is kept.
ERROR_TAIL_CHARS = 300
#: The state of a job that has left the queue there, while the accounting does not say how it ended.
GONE = "GONE"
#: One part of a reading: its output, whole and with its exit code, after a line that no output can hold (`mark` is new each time).
#: A pipe would hide that the command failed, and an error would read as an empty queue.
PART = 'part() { name=$1; shift; out=$("$@"); printf \'\\n%s %s %s\\n%s\' {mark} "$name" "$?" "$out"; }'
Runner = Callable[..., subprocess.CompletedProcess]


class NoAnswer(Exception):
    """The site did not answer, or not with a whole reading."""


@dataclass(frozen=True)
class Sent:
    """One job `submit.py --site` queued there."""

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
    gpus: int = 0
    cpus: int = 0
    what: str = ""
    submitted: float = 0.0
    started: float = 0.0
    ended: float = 0.0

    @property
    def over(self) -> bool:
        return self.state == GONE or transfer.end_state(self.state) is not None


@dataclass(frozen=True)
class Reading:
    at: float
    host: str
    login: str
    gpus: int
    gpus_free: int  # on nodes that take jobs
    gpus_others: int  # held by jobs that are not ours
    cpus: int
    cpus_free: int
    waiting_others: int
    closed: tuple[str, ...]  # nodes that take no job now
    jobs: tuple[Job, ...]


@dataclass(frozen=True)
class Failure:
    since: float  # the first read without an answer since the last good one
    at: float
    why: str


@dataclass(frozen=True)
class View:
    """What is kept about one site."""

    good: Reading | None = None
    failure: Failure | None = None

    @property
    def at(self) -> float:
        return max(self.good.at if self.good else 0.0, self.failure.at if self.failure else 0.0)


# -- what was sent ------------------------------------------------------------------------------------------------------


def _sent_path(name: str) -> Path:
    return fetch_record.user_state_home() / SENT / f"{name}.jsonl"


def note(name: str, entry: Sent) -> None:
    """Append one line, in one write, private to this user."""
    path = _sent_path(name)
    path.parent.mkdir(parents=True, exist_ok=True, mode=fetch_record.PRIVATE_DIR)
    handle = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, fetch_record.PRIVATE_FILE)
    try:
        os.write(handle, (json.dumps(dataclasses.asdict(entry)) + "\n").encode())
    finally:
        os.close(handle)


def sent(name: str, host: str) -> list[Sent]:
    """What was sent to the site while its name meant this host, oldest first; a line that cannot be read is skipped."""
    found = []
    try:
        lines = _sent_path(name).read_text(encoding="utf-8").splitlines()
    except OSError:
        return found
    for line in lines:
        with contextlib.suppress(ValueError, TypeError):
            entry = Sent(**json.loads(line))
            found += [entry] if entry.host == host else []
    return found


# -- one reading --------------------------------------------------------------------------------------------------------


def script(there: site_config.Remote, asked: Sequence[str], mark: str) -> str:
    """The shell line of one reading, compressed there: a queue is hundreds of kilobytes of JSON, and the link may be metered."""
    parts = ["part who id -un", "part queue squeue --json", "part nodes scontrol show nodes -o"]
    if asked:  # never with an empty list: `sacct -j ''` is not "nothing"
        parts.append(f"part ended env SLURM_TIME_FORMAT=%s sacct -X -n -P -j {shlex.quote(','.join(asked))} -o JobID,State,End,JobName")
    line = "; ".join([PART.replace("{mark}", mark), *parts, "part whole true"])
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


def _ended(text: str, noted: Mapping[str, Sent]) -> dict[str, Job]:
    """The jobs that have ended, by `sacct`; one whose name is not the one we sent under is somebody else's."""
    found = {}
    for line in text.splitlines():
        number, state, end, name = (line.split("|", 3) + ["", "", ""])[:4]  # the name is last and may itself hold a '|'
        entry, over = noted.get(number), transfer.end_state(state)
        if entry and over and entry.name == name:
            found[number] = Job(number, name, over, gpus=entry.gpus, what=entry.what, submitted=entry.at, ended=float(end) if end.isdigit() else 0.0)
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


def read(name: str, there: site_config.Remote, before: Reading | None, sent_days: float, *, now: float, run: Runner = subprocess.run) -> Reading:
    """Ask the site once. `before`: the last good reading, so that how a job ended is asked for only once."""
    noted = sent(name, there.host)  # of any age: a job may run for weeks
    by_number = {entry.job: entry for entry in noted if entry.job}
    recent = {number for number, entry in by_number.items() if entry.at > now - sent_days * DAY_S}
    over = {job.job: job for job in (before.jobs if before else ()) if job.over and job.state != GONE and job.job in recent}
    mark = uuid.uuid4().hex
    try:
        done = run([*remote.shared_ssh(), there.host, script(there, sorted(recent - over.keys()), mark)], capture_output=True, check=False,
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
        mine = job.user == login and (not there.shared_account or sent_by_us or jobs_view.project_of(job.name) in there.my_projects)
        if mine:
            what = entry.what if sent_by_us else ""
            ours.append(Job(job.job_id, job.name, job.state, job.reason, job.node, job.gpus, job.cpus, what, job.submitted, job.start))
        else:
            others.append(job)
    if "ended" in parts and not parts["ended"][0]:  # a site may keep no accounting: then a job is just gone
        over |= _ended(parts["ended"][1], by_number)
    queued = {(job.job, job.name) for job in ours}
    gone = {n: Job(n, e.name, GONE, gpus=e.gpus, what=e.what, submitted=e.at) for n, e in by_number.items() if n in recent and n not in over}
    ended = sorted((job for job in {**over, **gone}.values() if (job.job, job.name) not in queued), key=lambda job: -job.submitted)
    usable = [node for node in nodes if not set(str(node["state"]).split("+")) & set(gpu_jobs.NodeFlag)]
    free = {kind: sum(int(node[kind]) - int(node[f"{kind}_used"]) for node in usable) for kind in ("gpus", "cpus")}
    return Reading(
        at=now, host=there.host, login=login, gpus=sum(int(n["gpus"]) for n in nodes), gpus_free=free["gpus"],
        gpus_others=sum(job.gpus for job in others if job.active), cpus=sum(int(n["cpus"]) for n in nodes), cpus_free=free["cpus"],
        waiting_others=sum(job.state == gpu_jobs.State.PENDING for job in others), closed=tuple(str(n["name"]) for n in nodes if n not in usable),
        jobs=(*ours, *ended))


# -- what is kept -------------------------------------------------------------------------------------------------------


def _folder() -> Path:
    return fetch_record.user_state_home() / SITES


def saved(name: str, host: str) -> View:
    """What is kept about the site; nothing when that was another host's."""
    raw = gpu_jobs.read_json(_folder() / f"{name}.json") or {}
    try:
        good = raw.get("good") and Reading(**{**raw["good"], "closed": tuple(raw["good"]["closed"]), "jobs": tuple(Job(**job) for job in raw["good"]["jobs"])})
        failure = raw.get("failure") and Failure(**raw["failure"])
    except (TypeError, KeyError):  # of another version of these tools
        return View()
    return View(good or None, failure or None) if raw.get("host") == host else View()


def _save(name: str, host: str, view: View) -> None:
    _folder().mkdir(parents=True, exist_ok=True, mode=fetch_record.PRIVATE_DIR)
    gpu_jobs.write_json(_folder() / f"{name}.json", {"host": host, **dataclasses.asdict(view)})


def viewed(site: site_config.Site) -> dict[str, site_config.Remote]:
    """The sites whose queue is looked at: those that take jobs from here."""
    return {name: there for name, there in site.remotes.items() if there.submit_command}


def due(site: site_config.Site, now: float) -> list[str]:
    """The sites whose reading is old; over a link with a limit they are read less often."""
    tuning = site.tuning
    return [name for name, there in viewed(site).items()
            if now - saved(name, there.host).at >= (tuning.sites_metered_every_s if there.link_max_mb else tuning.sites_every_s)]


@contextlib.contextmanager
def _alone(*, wait: bool) -> Iterator[bool]:
    """Whether this is the only refresh of this user now; with `wait`, once it is."""
    _folder().mkdir(parents=True, exist_ok=True, mode=fetch_record.PRIVATE_DIR)
    with (_folder() / ".lock").open("w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | (0 if wait else fcntl.LOCK_NB))
        except BlockingIOError:
            yield False
        else:
            yield True


def refresh(site: site_config.Site, names: Iterable[str] = (), *, clock: Callable[[], float] = time.time, run: Runner = subprocess.run) -> dict[str, View]:
    """Read the named sites now, or without a name those that are due unless a refresh runs already; each site on its own, so one
    that hangs keeps no other waiting. What is kept about each afterwards."""
    names = tuple(names)

    def one(name: str) -> View:
        there, now = site.remotes[name], clock()
        view = saved(name, there.host)
        try:
            view = View(read(name, there, view.good, site.tuning.sent_days, now=now, run=run))
        except (NoAnswer, OSError) as error:
            view = View(view.good, Failure(view.failure.since if view.failure else now, clock(), str(error)))
        _save(name, there.host, view)
        return view

    with _alone(wait=bool(names)) as alone:
        wanted = [name for name in names or due(site, clock()) if name in viewed(site)] if alone else []
        if not wanted:
            return {}
        with ThreadPoolExecutor(len(wanted)) as pool:
            return dict(zip(wanted, pool.map(one, wanted), strict=True))


def start_refresh(site: site_config.Site, python: str = sys.executable) -> bool:
    """Start a refresh that nobody waits for, when a site is due and none runs; whether one was started."""
    if not due(site, time.time()):
        return False
    with _alone(wait=False) as alone:
        if not alone:
            return False
    subprocess.Popen([python, str(Path(__file__).resolve()), "refresh"], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                     stderr=subprocess.DEVNULL, start_new_session=True)
    return True


def _clock(at: float) -> str:
    return time.strftime("%H:%M" if time.time() - at < DAY_S / 2 else "%d %b %H:%M", time.localtime(at))


def describe(view: View) -> str:
    """How busy the site is and when that was read, in one line."""
    parts, good = [], view.good
    if good:
        running = sum(job.state == gpu_jobs.State.RUNNING for job in good.jobs)
        waiting = sum(job.state == gpu_jobs.State.PENDING for job in good.jobs)
        if good.gpus:
            held = sum(job.gpus for job in good.jobs if job.state in gpu_jobs.ACTIVE_STATES)
            parts.append(f"{good.gpus_free} of {jobs_view.counted(good.gpus, 'GPU')} free ({held} in use by us, {good.gpus_others} by others)")
        parts.append(f"{good.cpus_free} of {jobs_view.counted(good.cpus, 'core')} free")
        parts.append(f"our jobs: {running} running, {waiting} waiting; others waiting: {good.waiting_others}")
        parts += [f"closed: {', '.join(good.closed)}"] if good.closed else []
        parts.append(f"read {_clock(good.at)}")
    if view.failure:
        parts.append(f"no answer since {_clock(view.failure.since)}: {view.failure.why}")
    if not parts:
        parts.append("not read yet")
    return gpu_jobs.printable("; ".join(parts))


def main(argv: list[str]) -> int:
    if argv[:1] != ["refresh"]:
        print(__doc__, file=sys.stderr)
        return 2
    refresh(machines.mine(gpu_jobs.load_site()).site, argv[1:])
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
