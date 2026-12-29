"""The GPU jobs page for Open OnDemand: a stdlib WSGI app that runs as the viewing user.

Design: `plan notes` section 3.7. Reads come from `jobs_view` and
`gpu_jobs`; pause, resume and kill run the same command-line tools a person would (`pause.py`, `resume.py`,
`kill.py`), so slurm's own rules decide what is allowed. Every URL in a page is relative, because OOD serves
a system app under `/pun/sys/<name>/`.
"""

from __future__ import annotations

import contextlib
import html
import json
import math
import os
import pwd
import re
import shlex
import stat
import subprocess
import sys
import time
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from datetime import date, datetime, timedelta
from enum import StrEnum
from pathlib import Path
from string import Template
from typing import Any
from urllib.parse import parse_qs, urlencode, urlsplit

import agent
import endings
import fetch_record
import gpu_jobs
import jobs_view
import levels
import machines
import measure
import measuring
import node_check
import pauses
import pool_view
import private_machines
import site_config
import sites_view
import specs
import usage
from endings import Outcome
from gpu_jobs import QueuedJob
from outside import book, borrowed, guard, lenders, other_slurm
from placement import record as placed

APP_DIR = Path(__file__).resolve().parent
SLURM_DIR = APP_DIR.parent
TEMPLATES = APP_DIR / "templates"
STATIC = {"app.js": "text/javascript; charset=utf-8", "app.css": "text/css; charset=utf-8"}
JSON_TYPE = "application/json"
HTML_TYPE = "text/html; charset=utf-8"
MAX_BODY = 4096
MAX_SCRIPT_BYTES = 65536
NOT_SHOWN = "(job script not shown: not a regular file, or unreadable)"
ACTION_TIMEOUT_S = 60
DEFAULT_WINDOW_DAYS = 7
PROJECTS_DEFAULT_DAYS = 7
PRESET_DAYS = (7, 30, 90)
DAY = timedelta(days=1)  # what History shows unasked, and what "Last finished" does
DAY_WORDS = "24 hours"
CAUSES_IN_SIGHT, CAUSES_SHOWN, JOBS_OF_A_CAUSE = 5, 25, 8
LAST_LINE_CHARS = 400
NO_RECORDS = "Slurm's records do not answer"
LOG_READERS = 8  # reading a log is waiting for a disk or the network
HISTORY_PAGE = 50
OF_A_MACHINE, OF_A_MACHINE_ON_A_PHONE = 10, 5  # History's newest jobs under each machine; a link leads to the rest
LONG_NUMBER = 1000  # from four digits on, a phone's columns need smaller figures
RECENT_ROWS, RECENT_ON_A_PHONE = 10, 5  # the queue page's last finished jobs; History has them all
#: The queue page's list of jobs: where a heading, Apply, Clear and the skip link lead.
QUEUE_ANCHOR = "h-queue"
#: A job handed in this long before slurm's own submit time was put back since: the record is written within seconds of the
#: hand-in, and slurm restarts its submit time when it puts a job back.
PUT_BACK_AFTER = timedelta(minutes=1)
#: Times a job has to have given way before its history folds them into one line.
FOLD_FROM = 2
#: A line of a log that names what went wrong, where it holds no traceback.
WHY_LINE = re.compile(r"^[\w.]*(?:Error|Exception|Interrupt)\b|(?i:\berror:|out of memory|\bkilled\b)")
TRACEBACK_HEAD = "Traceback (most recent call last):"
#: A restart planned within this long is told at the top of the queue page, a later one below the jobs.
RESTART_NEAR = timedelta(days=1)
#: What others use of a machine, as a share of it, from which its bar says so in words; less than a twentieth is no news.
OTHERS_SAID = 0.05
PALETTE_SLOTS = 8  # the categorical slots c1..c8 in static/app.css; the projects using the machine most hold them
#: what each submit.py class means, shown when hovering its label
CLASS_HELP = {
    "resume": "If paused or pre-empted it continues from its last checkpoint.",
    "restart": "Never pre-empted; if stopped it starts again from the beginning.",
    "urgent": "Submitted with urgent.py: it jumps the queue.",
}
LEVEL_HELP = {
    "high": "Waits ahead of normal and low jobs.",
    "normal": "The default place in line.",
    "low": "Waits behind normal and high jobs.",
}
#: project -> palette slot for the request being served (set in `handle`)
_SLOTS: ContextVar[Mapping[str, int] | None] = ContextVar("slots", default=None)
#: Open OnDemand's own address for ending a session (its `logout_uri` default); the sign-in page follows.
SIGN_OUT_PATH = "/logout"
#: slurm's reasons for a job that somebody or something holds
HOLDS = frozenset({gpu_jobs.Reason.HELD_USER, gpu_jobs.Reason.HELD_REQUEUE, gpu_jobs.Reason.HELD_ADMIN})
CLOCK_FIELDS = 3  # H:MM:SS
MINUTE_S, HOUR_MIN, DAY_H = 60, 60, 24
SMALLEST_HOURS = 0.05  # below this a total reads "under 0.1 h", not "0.0 h"

METER_WARN = 0.9
GB, MB = 10**9, 10**6  # every size shown is in these decimal units
CANNOT_ACT = "Only the job's owner or an admin can pause or cancel it."
class Kind(StrEnum):
    """How a job's state is drawn: each is a badge class in static/app.css."""

    RUNNING = "running"
    WAITING = "waiting"
    PAUSED = "paused"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"
    TIMEOUT = "timeout"
    OOM = "oom"
    NODE_FAIL = "node-fail"
    PREEMPTED = "preempted"
    REQUEUED = "requeued"
    OTHER = "other"


#: slurm accounting state -> (kind, words); anything else is shown as slurm names it
RESULTS = {
    "COMPLETED": (Kind.COMPLETED, "Completed"),
    "FAILED": (Kind.FAILED, "Failed"),
    "CANCELLED": (Kind.CANCELLED, "Cancelled"),
    "TIMEOUT": (Kind.TIMEOUT, "Timed out"),
    "OUT_OF_MEMORY": (Kind.OOM, "Out of memory"),
    "NODE_FAIL": (Kind.NODE_FAIL, "Node failed"),
    "PREEMPTED": (Kind.PREEMPTED, "Preempted"),
    "REQUEUED": (Kind.REQUEUED, "Requeued"),
    "RUNNING": (Kind.RUNNING, "Running"),
    "PENDING": (Kind.WAITING, "Queued"),
    "SUSPENDED": (Kind.PAUSED, "Paused"),
}
BAD_RESULTS = {Kind.FAILED, Kind.TIMEOUT, Kind.OOM, Kind.NODE_FAIL}
SECURITY_HEADERS = [
    ("X-Content-Type-Options", "nosniff"),
    ("Content-Security-Policy", "default-src 'self'; frame-ancestors 'self'"),
    ("Cache-Control", "no-store"),
]
JOB_ID = re.compile(r"\d+")
WHEN = re.compile(r"\d{4}-\d{2}-\d{2}(T\d{2}:\d{2}:\d{2})?")
ROUTE_JOB = re.compile(r"/job/(\d+)")
ROUTE_API = re.compile(r"/api/job/([^/]+)/([a-z-]+)")
ROUTE_PART_TIME = re.compile(r"/api/part-time/([^/]+)/([a-z_]+)")
ROUTE_MAINTENANCE = re.compile(r"/api/maintenance/([a-z_]+)")


class Action(StrEnum):
    """The POST actions and the tool each runs."""

    PAUSE = "pause"
    RESUME = "resume"
    KILL = "kill"


class Tab(StrEnum):
    """The pages in the top bar: (relative path, label)."""

    QUEUE = "./"
    HISTORY = "history"
    PROJECTS = "projects"
    MACHINES = "machines"
    SPECIFICATIONS = "specifications"

    @property
    def path(self) -> str:
        return self.value

    @property
    def label(self) -> str:
        return {"./": "Queue", "history": "History", "projects": "Use", "machines": "Machines", "specifications": "Specifications"}[self.value]


PREVIEW = "pause-preview"
LOG = "log"


class Refused(Exception):
    """A request the app will not act on; carries the HTTP status."""

    def __init__(self, status: str, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.message = message


Run = Callable[[list[str]], tuple[int, str]]


def run_tool(argv: list[str]) -> tuple[int, str]:
    """Run a tool without a shell; (return code, stdout + stderr)."""
    try:
        done = subprocess.run(argv, capture_output=True, text=True, timeout=ACTION_TIMEOUT_S, check=False)
    except subprocess.TimeoutExpired:
        return 1, f"timed out after {ACTION_TIMEOUT_S} s"
    except OSError as exc:
        return 1, str(exc)
    return done.returncode, done.stdout + done.stderr


def _elapsed_by_job() -> dict[str, str]:
    out = jobs_view.run_command(["squeue", "-h", "-o", "%i|%M"])
    return dict(line.split("|", 1) for line in out.splitlines() if "|" in line)


def _viewer() -> str:
    return pwd.getpwuid(os.getuid()).pw_name


def _site() -> site_config.Site | None:
    try:
        return site_config.load()
    except site_config.SiteError:
        return None


def _pool_site() -> site_config.Site | None:
    """The site with the viewer's own machines in it: the app runs as the viewer."""
    site = _site()
    return machines.mine(site).site if site else None


def _elsewhere() -> dict[str, guard.Elsewhere]:
    site = _pool_site()  # so these are the viewer's own accounts
    return {name: seen for name in (site.outside if site else ()) if (seen := guard.elsewhere(name))}


@dataclass(frozen=True)
class OtherSite:
    """Another slurm this one sends jobs to, as last read."""

    name: str
    jobs: tuple[sites_view.Job, ...] = ()  # ours there
    ended: tuple[sites_view.Job, ...] = ()  # and those that have ended, of any age
    silent: bool = False  # it does not answer now
    read_at: float = 0.0  # its last answer


def _other_sites() -> list[OtherSite]:
    """What is kept about the other sites. No page waits for one: a reading that is old is renewed for the next look."""
    site = _pool_site()
    if site is None:
        return []
    with contextlib.suppress(OSError):  # the page is worth more than a fresh figure
        sites_view.start_refresh(site)
    views = [(name, sites_view.saved(name, there.host)) for name, there in sites_view.viewed(site).items()]
    return [OtherSite(name, view.good.jobs if view.good else (), sites_view.ended(name, view.good), bool(view.failure), view.good.at if view.good else 0.0) for name, view in views]


def _pool() -> pool_view.Pool | None:
    """The machines the viewer may use. No page waits for another machine or a service: an old reading is renewed for the next look."""
    site = _site()
    if site is None:
        return None
    mine = machines.mine(site)
    with contextlib.suppress(OSError):  # the page is worth more than a fresh figure
        sites_view.start_refresh(mine.site, accounts=True)
        measuring.start_settle(time.time())
    return pool_view.pool(mine, _viewer(), gpu_jobs.read_queue() or [], now=time.time())


def _github_marker() -> Path:
    """The viewer's own file that says they have signed in with GitHub; the app runs as the viewer."""
    return fetch_record.user_state_home() / "gpujobs" / "signed-in-with-github"


def _used_github() -> bool:
    return _github_marker().exists()


def _note_github() -> None:
    marker = _github_marker()
    try:
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.touch()
    except OSError:
        pass  # a home that cannot be written: the offer stays, and nothing else depends on it


def _is_admin(user: str) -> bool:
    site = _site()
    return site is not None and site_config.is_admin(site, user)


def _host() -> str:
    site = _site()
    return site.name if site is not None else os.uname().nodename


def _keeper() -> Mapping[str, object]:
    return gpu_jobs.read_json(gpu_jobs.keeper_state_path()) or {}


def _metrics_on() -> bool:
    site = _site()
    return site is not None and site.metrics.mode != site_config.MetricsMode.OFF


@dataclass
class Backend:
    """Everything the app reads or runs, so a test can replace it with fakes."""

    queue: Callable[[], list[QueuedJob] | None] = gpu_jobs.read_queue
    record: Callable[..., Mapping[str, object] | None] = gpu_jobs.read_sidecar  # (job id, user=None)
    events: Callable[[str | None], list[gpu_jobs.Event]] = gpu_jobs.events
    elapsed: Callable[[], Mapping[str, str]] = _elapsed_by_job
    efficiency: Callable[..., jobs_view.Efficiency] = jobs_view.efficiency
    history: Callable[..., list[jobs_view.HistoryRow] | None] = jobs_view.history  # None: slurm does not answer
    recorded: Callable[[str], float | None] = usage.recorded_since  # (a machine outside this slurm, or ""): since when its jobs are kept
    failures: dict[tuple[object, ...], tuple[str, str]] = field(default_factory=dict)  # why each job failed, once read: its log no longer changes
    ran: dict[tuple[object, ...], tuple[str, str]] = field(default_factory=dict)  # of an ended job, its description and the machine it drove: neither changes any more
    log_tail: Callable[..., str] = jobs_view.log_tail
    log_there: Callable[[str, sites_view.Job], str | None] = sites_view.failed_log  # (machine, job) of a failed one at another slurm
    viewer: Callable[[], str] = _viewer
    is_admin: Callable[[str], bool] = _is_admin
    private: Callable[[], list[private_machines.Private]] = lambda: list(private_machines.everybodys())
    metrics_on: Callable[[], bool] = _metrics_on
    host: Callable[[], str] = _host
    keeper: Callable[[], Mapping[str, object]] = _keeper
    idle: Callable[[], list[dict[str, object]]] = lambda: agent.read_idle()  # the agent's idle-resource findings
    elsewhere: Callable[[], Mapping[str, guard.Elsewhere]] = lambda: _elsewhere()  # by outside site: the viewer's machines there this pool did not open
    other_sites: Callable[[], list[OtherSite]] = _other_sites
    pool: Callable[[], pool_view.Pool | None] = _pool
    pool_site: Callable[[], site_config.Site | None] = lambda: _pool_site()  # with the viewer's own machines
    live_memory: Callable[[str], Mapping[str, int]] = lambda job_id: _live_memory(job_id)
    finished: Callable[[str], jobs_view.HistoryRow | None] = jobs_view.finished_job
    now: Callable[[], datetime] = datetime.now
    project_slots: Callable[[], Mapping[str, int]] = lambda: _project_slots()
    used: Callable[..., list[usage.Use]] = usage.of  # (site, user, since, until, now): by person and machine
    waited: Callable[..., list[usage.Waited]] = usage.waited  # (since, until, now): by project, the viewer's own jobs
    capacity: Callable[[], Mapping[str, int]] = gpu_jobs.capacity
    node_capacity: Callable[[], list[dict[str, int | str]] | None] = gpu_jobs.node_capacity
    partition_tiers: Callable[[], Mapping[str, gpu_jobs.PartitionTier] | None] = gpu_jobs.partition_tiers
    machine: Callable[[], Mapping[str, float]] = gpu_jobs.machine_use
    card: Callable[[], gpu_jobs.CardReading | None] = gpu_jobs.card_reading
    run: Run = run_tool
    python: str = field(default_factory=lambda: sys.executable)
    slurm_dir: Path = SLURM_DIR
    site: Callable[[], site_config.Site | None] = _site
    part_time_state: Callable[[list[str]], Mapping[str, PartTimeState]] = lambda names: _part_time_state(names)
    requests_dir: Path = field(default_factory=lambda: gpu_jobs.STATE_DIR / "requests")
    maintenance_status: Callable[[str], Mapping[str, object] | None] = lambda path: gpu_jobs.read_json(Path(path))
    can_write: Callable[[str], bool] = lambda path: os.access(path, os.W_OK)
    used_github: Callable[[], bool] = _used_github
    note_github: Callable[[], None] = _note_github


def _checked(check: object) -> str:
    """D47: what a job's record says about its check before queuing; "—" for a job from before the field."""
    if not isinstance(check, dict):
        return "—"
    if check.get("none"):
        return f"no check: {check['none']}"
    command = check.get("command")
    if command and check.get("reused_from"):
        return f"`{command}` passed earlier (reused)"
    if command and "exit" in check:
        return f"`{command}` passed in {check.get('seconds', '?')} s"
    if command:
        return f"`{command}` (a dry run: not run)"
    return f"not stated (policy {check.get('policy', '?')})"


def _rooms(backend: Backend, by_id: Mapping[str, QueuedJob]) -> Callable[[jobs_view.Need], list[jobs_view.NodeRoom]] | None:
    """`jobs_view.room` over slurm's node figures read once (D48); None when slurm or the site file does not answer."""
    rows, site = backend.node_capacity(), backend.site()
    if not rows or site is None:
        return None
    tiers, now = backend.partition_tiers(), backend.now().timestamp()
    return lambda need: jobs_view.room(need, by_id, rows, site, tiers, now)


def esc(value: object) -> str:
    return html.escape(str(value), quote=True)


def _template(name: str) -> Template:
    return Template((TEMPLATES / name).read_text(encoding="utf-8"))


def _titles(site: site_config.Site | None) -> dict[str, str]:
    """What each machine is called on the pages, by the name commands use."""
    if site is None:
        return {}
    named = {**{node.name: node for node in site.nodes}, **site.remotes, **site.outside}
    return {name: machine.access.title or name for name, machine in named.items()}


def _seen_as(backend: Backend) -> Callable[[str, str], str]:
    """What this viewer is told of the machine outside this slurm that a user's job drives: its name when the site file has it, or when
    the job or the machine is the viewer's; another user's own machine is private to them."""
    viewer, site = backend.viewer(), backend.site()
    public = {*site.remotes, *site.outside} if site else set()

    def seen(user: str, outside: str) -> str:
        known = not outside or user == viewer or outside in public or outside.endswith(f"{borrowed.AT}{viewer}")
        return outside if known else f"a machine only {user} may use"

    return seen


def _records(backend: Backend, queue: list[QueuedJob]) -> dict[str, Mapping[str, object]]:
    return {j.job_id: rec for j in queue if (rec := backend.record(j.job_id, user=j.user))}


def job_rows(backend: Backend) -> list[dict[str, object]]:
    """One dict per unfinished job, the shape the queue page and `api/jobs` share."""
    return [row for row, _job, _record in _job_rows(backend, backend.events(None))]


def _job_rows(backend: Backend, events: list[gpu_jobs.Event]) -> list[tuple[dict[str, object], QueuedJob, Mapping[str, object]]]:
    """Each unfinished job's dict, with slurm's row and the job's record it was made from."""
    queue = backend.queue() or []
    by_id = {j.job_id: j for j in queue}
    records = _records(backend, queue)
    elapsed = backend.elapsed()
    site = backend.site()
    titles, seen_as = _titles(backend.pool_site() or site), _seen_as(backend)
    rows = []
    for job in _ordered(queue):
        record = records.get(job.job_id, {})
        run = jobs_view.run_there(job, events)
        kind, label = _state_of(job, events, run)
        since = int(run.since) if run and run.works else 0
        ran = f"{int(max(0.0, backend.now().timestamp() - since)) // MINUTE_S}:00" if since else elapsed.get(job.job_id, "")
        outside = seen_as(job.user, job.outside)
        live = backend.live_memory(job.job_id) if kind == Kind.RUNNING else {}
        rows.append((
            {
                "id": job.job_id,
                "short": _short(job.name),
                "kind": kind,
                "state_label": label,
                "elapsed_s": _seconds(ran),
                "started": since or job.start,
                "submitted": job.submitted,
                "user": job.user,
                "level": str(job.level),
                "gives_way": jobs_view.pauses_for(job, site) if site is not None else "",
                "project": jobs_view.project_of(job.name),
                "class": str(record.get("job_class") or job.partition),
                "name": job.name,
                "description": str(record.get("what") or ""),
                "state": job.state,
                "reason": str(job.reason),
                "waiting": jobs_view.waiting_reason(job, by_id, records, events),
                "waits_on": _waits_on(job, by_id, records),
                "elapsed": ran,
                "gpus": job.gpus,
                "shards": job.shards,
                "cpus": job.cpus,
                "mem_mb": jobs_view.requested_mem_mb(job, record),
                "mem_used": live.get("cpu"),
                "mem_gpu": live.get("gpu"),
                "mem_peak": live.get("mem_peak"),
                "mem_avg": live.get("mem_avg"),
                "cores_peak": live["cores_peak_milli"] / 1000 if "cores_peak_milli" in live else None,
                "cores_now": live["cores_now_milli"] / 1000 if "cores_now_milli" in live else None,
                "cores_used": live["cpu_ms"] / 1000 / max(_seconds(elapsed.get(job.job_id, "")) or 0, 1) if "cpu_ms" in live else None,
                "node": job.node,
                "outside": outside,  # the machine it drives, when that is not of this slurm
                "place": _place(job.node, outside, titles) if job.node else "",
                "accelerator": ", ".join(jobs_view.accelerators(record)) if job.outside else "",
            }, job, record))
    return rows


def _page(backend: Backend, title: str, body: str, *, root: str, tab: Tab | None = None) -> str:
    viewer = backend.viewer()
    tabs = "".join(
        f'<a href="{root}{t.path}"{" aria-current=\"page\"" if t is tab else ""}>{esc(t.label)}</a>' for t in Tab
    )
    role = '<span class="role">admin</span>' if backend.is_admin(viewer) else ""
    site = backend.site()
    installed = site is not None and site.portal.mode is site_config.PortalMode.INSTALL
    sign_out = f'<a href="{SIGN_OUT_PATH}">Sign out</a>' if installed and site.portal.auth.signs_in else ""
    return _template("layout.html").substitute(
        title=esc(title), root=root, body=body, viewer=esc(viewer), role=role, sign_out=sign_out, tabs=tabs, host=esc(backend.host()),
        assets=_assets_version(),
        jobs=f"#{QUEUE_ANCHOR}" if tab is Tab.QUEUE else f"#{HISTORY_ANCHOR}" if tab is Tab.HISTORY else f"{root}{Tab.QUEUE}#{QUEUE_ANCHOR}",
    )


def _assets_version() -> str:
    """Changes whenever an installed static file does, so a browser that kept an old copy (2026-10-23: a page with the
    new markup drawn with the old app.css, despite no-store) fetches the new one."""
    return str(max((APP_DIR / "static" / name).stat().st_mtime_ns for name in STATIC))


# --- formatting: every number a person reads goes through one of these -------------------------------------------


def _seconds(squeue_elapsed: str) -> int | None:
    """squeue's %M (`M:SS`, `H:MM:SS` or `D-HH:MM:SS`) in seconds; None when it is not one of those."""
    days, _, clock = squeue_elapsed.rpartition("-")
    parts = clock.split(":")
    if not all(p.isdigit() for p in parts) or not 1 < len(parts) <= CLOCK_FIELDS or (days and not days.isdigit()):
        return None
    seconds = 0
    for part in parts:
        seconds = seconds * 60 + int(part)
    return seconds + int(days or 0) * 86400


def _duration(seconds: int | None) -> str:
    if seconds is None:
        return "—"
    if seconds < MINUTE_S:
        return f"{seconds} s"
    minutes, secs = divmod(seconds, MINUTE_S)
    if minutes < HOUR_MIN:
        return f"{minutes} min {secs:02d} s"
    hours, minutes = divmod(minutes, HOUR_MIN)
    if hours < DAY_H:
        return f"{hours} h {minutes:02d} min"
    days, hours = divmod(hours, DAY_H)
    return f"{days} d {hours} h"


def _clock(moment: datetime | None, now: datetime) -> str:
    """'Today 16:23', 'Yesterday 09:10', 'Mon 13 Oct 16:23' (local time, as slurm prints it)."""
    if moment is None:
        return "—"
    days = (now.date() - moment.date()).days
    day = "Today" if days == 0 else "Yesterday" if days == 1 else moment.strftime("%a %-d %b")
    return f"{day} {moment:%H:%M}"


def _today() -> date:
    return date.today()  # noqa: DTZ011 - the box's local day, the same clock slurm prints times in


def _size(value: float | None) -> str:
    """Bytes in decimal units, GB or MB (10^9, 10^6), the standard ones a reader expects."""
    if value is None:
        return "—"
    return f"{value / GB:.1f} GB" if value >= GB else f"{value / MB:.0f} MB"


def _hours(value: float) -> str:
    return f"{value:.1f} h" if value >= SMALLEST_HOURS else "under 0.1 h"


def _why(text: str) -> str:
    """A waiting reason with each `job 259 (project:class:name)` shortened to `#259 name`."""
    return re.sub(r"job (\d+) \(([^)]*)\)", lambda m: f"#{m[1]} {_short(m[2])}", text)


def _after_others(job: QueuedJob) -> bool:
    """Whether other jobs must end before it, also while a hold for a moment is what slurm names as its reason. `after:` is no such wait:
    the job only lets the first in line for the card start before it (D83)."""
    return bool(job.depends_on) and not job.dependency.startswith("after:") and job.state == gpu_jobs.State.PENDING and job.reason != gpu_jobs.Reason.DEPENDENCY_NEVER


def _waits_on(job: gpu_jobs.QueuedJob, by_id: dict[str, gpu_jobs.QueuedJob],
              records: dict[str, dict[str, object]]) -> list[dict[str, str]]:
    """The jobs a job waits on to finish (slurm's dependency), each with its short name and its description."""
    if not _after_others(job):
        return []
    return [{"id": dep, "short": _short(by_id[dep].name if dep in by_id else str(records.get(dep, {}).get("name") or "")),
             "what": str(records.get(dep, {}).get("what") or "")} for dep in job.depends_on]


def _waits_cell(waits_on: list[dict[str, str]], root: str, job_id: str = "") -> str:
    """The jobs waited on: "after" the one, linked to its page; more than one fold behind "after N jobs"."""
    links = [(f'<a href="{root}job/{esc(d["id"])}">{esc(d["short"] or "job " + d["id"])}</a>', d["id"]) for d in waits_on]
    if len(links) == 1:
        return f"after&nbsp;{links[0][0]}"
    items = "".join(f'<li>{link} <span class="jobid">#{esc(other)}</span></li>' for link, other in links)
    return f'<details class="waits" data-key="waits-{esc(job_id)}"><summary>after {len(links)} jobs</summary><ul class="waits">{items}</ul></details>'


#: The signal slurm shows of a job that ran out of memory: its SIG_OOM, 253, less the bit for a core dump (128).
OOM_SIGNAL = "125"


def _exit_words(exit_code: str) -> str:
    """sacct's `code:signal` in words, '' for a clean exit: '1:0' is 'exit code 1', '0:9' is 'ended by signal 9'."""
    code, _, signal = exit_code.partition(":")
    if signal == OOM_SIGNAL:
        return ""  # slurm's mark for a job that ran out of memory, which its state says in words
    words = [f"exit code {code}"] if code not in {"", "0"} else []
    words += [f"ended by signal {signal}"] if signal not in {"", "0"} else []
    return ", ".join(words)


def _class_pill(job_class: object) -> str:
    text = str(job_class or "—")
    help_text = CLASS_HELP.get(text)
    title = f' title="{esc(help_text)}"' if help_text else ""
    return f'<span class="pill"{title}>{esc(text)}</span>'



def _level_pill(level: object) -> str:
    text = str(level or "")
    if text not in LEVEL_HELP:
        return "—"
    return f'<span class="pill level-{esc(text)}" title="{esc(LEVEL_HELP[text])}">{esc(text)}</span>'


def _asked_memory(mb: int | None) -> str:
    """A memory request (`jobs_view.requested_mem_mb`) in words: '51.5 GB' (for 48G), or 'whole box' for slurm's 0."""
    if mb is None:
        return "—"
    return "whole box" if mb == 0 else _size(mb * 1024**2)


def _short(name: str) -> str:
    """The part of a `project:class:name` job name a person chose; the whole name otherwise."""
    parts = name.split(":", 2)
    return parts[2] if len(parts) == len(("project", "class", "name")) and parts[2] else name


#: The grey segment of a stacked chart: every project without a colour of its own.
OTHER_PROJECTS = "other projects"
#: How often the colour replay looks again at who uses the machine most, and how far back it starts (see
#: `project_slots`): a year of weekly steps keeps colours steady and the work bounded.
SLOT_STEP, SLOT_REPLAY = timedelta(days=7), timedelta(days=365)


def project_slots(jobs: Iterable[tuple[datetime, str, float]], now: datetime) -> dict[str, int]:
    """Each project's palette slot from its jobs' (submitted, project, core-hours held). Replayed a week at a time over
    the history: the projects with the most core-hours over the longest view (90 days) hold the eight colours; one
    keeps its colour while it stays among them, one entering takes the lowest free colour, and `(other)` never takes
    one. So a colour follows its project, never its rank, no two projects share one, and the rest are grey."""
    window = timedelta(days=max(PRESET_DAYS))
    jobs = sorted(j for j in jobs if j[1] != jobs_view.OTHER_PROJECT and j[0] >= now - SLOT_REPLAY - window)
    if not jobs:
        return {}
    start, held, times = max(jobs[0][0], now - SLOT_REPLAY), {}, [j[0] for j in jobs]
    moments = [start + SLOT_STEP * k for k in range(1, int((now - start) / SLOT_STEP) + 1)] + [now]
    for moment in moments:
        use: dict[str, float] = {}
        for _when, project, hours in jobs[bisect_left(times, moment - window):bisect_right(times, moment)]:
            use[project] = use.get(project, 0.0) + hours
        top = sorted(use, key=lambda p: (-use[p], p))[:PALETTE_SLOTS]
        held = {p: slot for p, slot in held.items() if p in top}
        for project in (p for p in top if p not in held):
            held[project] = min(set(range(PALETTE_SLOTS)) - set(held.values()))
    return held


def _project_slots() -> dict[str, int]:
    """`project_slots` from what ended of ours at other slurms, and this slurm's accounting (`sacct -X -P`; a name with `|` stays whole: it is the last field)."""
    now = datetime.now()  # noqa: DTZ005 - local, like the times sacct prints
    since = (now - SLOT_REPLAY - timedelta(days=max(PRESET_DAYS))).strftime("%Y-%m-%dT%H:%M:%S")
    out = jobs_view.run_command(["sacct", "-a", "-n", "-X", "-P", "-S", since, "-o", "Submit,ElapsedRaw,AllocCPUS,JobName"])
    jobs = []
    for line in out.splitlines():
        submit, elapsed, cpus, name = (line.split("|", 3) + ["", "", ""])[:4]
        try:
            jobs.append((datetime.fromisoformat(submit), jobs_view.project_of(name), int(elapsed or 0) * int(cpus or 0) / 3600))
        except ValueError:
            continue  # a field slurm left "Unknown"
    jobs += [(_at(job.started) or now, jobs_view.project_of(job.name), job.cpus * job.elapsed_s / jobs_view.SECONDS_PER_HOUR)
             for name in sites_view.used_names() for job in sites_view.used(name) if job.started]
    return project_slots(jobs, now)


def _colour(project: str) -> str:
    """The project's palette slot, the same on every page; grey past the palette's eight."""
    slot = (_SLOTS.get() or {}).get(project)
    return f"c{slot + 1}" if slot is not None and slot < PALETTE_SLOTS else ""


def _project(project: str) -> str:
    return f'<span class="project"><span class="dot {_colour(project)}" aria-hidden="true"></span>{esc(project)}</span>'


def _wraps(text: str) -> str:
    """Escaped, and free to break after the marks of a path or a long name (no escape of a character holds one)."""
    return re.sub(r"([/_.=:@-])", r"\1<wbr>", esc(text))


def _badge(kind: str, label: str) -> str:
    return f'<span class="badge {kind}">{esc(label)}</span>'


def _queue_state(job: QueuedJob | sites_view.Job, *, run: gpu_jobs.RunThere | None = None, for_a_moment: bool = False) -> tuple[str, str]:
    """(css kind, words) for a queued job. `run`: its run on another machine; the job here may hold itself meanwhile. `for_a_moment`: no
    person holds it: it tries again by itself, or the agent keeps room for a higher job, so it is queued like any other."""
    if (run and not run.works and job.state == gpu_jobs.State.PENDING) or (for_a_moment and not run):
        return Kind.WAITING, "Queued"
    if run or job.state in {gpu_jobs.State.RUNNING, gpu_jobs.State.CONFIGURING, gpu_jobs.State.COMPLETING}:
        return Kind.RUNNING, "Running"
    if job.state == gpu_jobs.State.SUSPENDED:  # slurm stopped it for higher work (D20): it keeps its memory
        return Kind.PAUSED, "Paused (goes on by itself)"
    if job.reason in {gpu_jobs.Reason.HELD_USER, gpu_jobs.Reason.HELD_REQUEUE}:
        return Kind.PAUSED, "Paused"
    if job.reason == gpu_jobs.Reason.HELD_ADMIN:
        return Kind.PAUSED, "Paused by an admin"
    return Kind.WAITING, "Queued"


def _state_of(job: QueuedJob, events: Sequence[gpu_jobs.Event], run: gpu_jobs.RunThere | None) -> tuple[str, str]:
    """`_queue_state` of a job of this slurm, with what its events tell of who holds it."""
    held = job.state == gpu_jobs.State.PENDING and job.reason in HOLDS
    kept = held and (jobs_view.room_hold(job.job_id, events) or jobs_view.urgent_hold(job.job_id, events))
    return _queue_state(job, run=run, for_a_moment=bool(kept) or jobs_view.own_wait(job, events) is not None)


def _badge_word(r: Mapping[str, object]) -> str:
    """The word on a job's badge, and in the state filter: who holds a paused job is told beside it."""
    return "Paused" if r["kind"] == Kind.PAUSED else str(r["state_label"])


def _result(state: str) -> tuple[str, str]:
    """(css kind, words) for slurm's accounting state."""
    return RESULTS.get(state, (Kind.OTHER, state.replace("_", " ").capitalize()))


def _live_memory(job_id: str) -> dict[str, int]:
    """The agent's latest per-job samples (`metrics/job_<id>.prom`): {'gpu': bytes, 'cpu': bytes}, either may be missing."""
    try:
        text = (gpu_jobs.STATE_DIR / "metrics" / f"job_{job_id}.prom").read_text(encoding="utf-8")
    except OSError:
        return {}
    found = {}
    for kind in ("gpu", "cpu"):
        match = re.search(rf"^gpujobs_job_{kind}_memory_bytes\{{[^}}]*\}} (\d+)$", text, re.MULTILINE)
        if match:
            found[kind] = int(match[1])
    seconds = re.search(r"^gpujobs_job_cpu_seconds_total\{[^}]*\} ([0-9.]+)$", text, re.MULTILINE)
    if seconds:
        found["cpu_ms"] = round(float(seconds[1]) * 1000)
    for key, name in (("mem_peak", "cpu_memory_peak_bytes"), ("mem_avg", "cpu_memory_avg_bytes"), ("cores_peak_milli", "cpu_cores_peak")):
        hit = re.search(rf"^gpujobs_job_{name}\{{[^}}]*\}} ([0-9.]+)$", text, re.MULTILINE)
        if hit:
            found[key] = round(float(hit[1]) * (1000 if key == "cores_peak_milli" else 1))
    now = re.search(r"^gpujobs_job_cpu_cores\{[^}]*\} ([0-9.]+)$", text, re.MULTILINE)
    if now:
        found["cores_now_milli"] = round(float(now[1]) * 1000)
    return found


# --- sorting, search and filters (queue and history) -----------------------------------------------------------------


class Order(StrEnum):
    ASC = "asc"
    DESC = "desc"


@dataclass(frozen=True)
class Column:
    """A table column: its heading and header class, and, when it sorts, its name in the URL and the value it sorts by
    (None: the row has no value and goes last, whichever way round)."""

    label: str
    css: str = ""
    key: str = ""
    value: Callable[[Any], object] | None = None
    then: Callable[[Any], object] | None = None  # orders the rows that have no `value`, after those that have one


def _first(query: Mapping[str, list[str]], name: str) -> str:
    return (query.get(name) or [""])[0].strip()


def _num(value: object) -> float | None:
    try:
        return float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None


def _stamp(when: datetime | None) -> float | None:
    return when.timestamp() if when else None


def _matches(text: str, *fields: object) -> bool:
    """Whether every word of the search `text` appears in the fields, case ignored; an empty search matches all."""
    hay = " ".join(str(f) for f in fields if f).casefold()
    return all(word.removeprefix("#") in hay for word in text.casefold().split())  # a number may be written as the pages write it


@dataclass(frozen=True)
class Filter:
    """A dropdown keeping the rows whose `value` is the one chosen; `shown` words a value in the list."""

    name: str
    label: str
    every: str
    value: Callable[[Any], str]
    shown: Callable[[str], str] = str


@dataclass(frozen=True)
class TableView:
    """How a table is sorted (its headings), searched and filtered. The settings live in the page address under
    `prefix`, so two tables on one page keep apart, and a refresh or a bookmark keeps the view."""

    columns: tuple[Column, ...]
    filters: tuple[Filter, ...]
    searched: Callable[[Any], Iterable[object]]  # the fields the search box looks in
    prefix: str = ""
    anchor: str = ""  # where on the page the table is; its links and its form lead back there

    def _lead(self) -> str:
        return f"#{self.anchor}" if self.anchor else ""

    def setting(self, query: Mapping[str, list[str]], name: str) -> str:
        return _first(query, self.prefix + name)

    def chosen(self) -> frozenset[str]:
        """The address names this view's form sets (its sort is set by the headings)."""
        return frozenset(self.prefix + n for n in ("q", *(f.name for f in self.filters)))

    def kept(self, rows: list[Any], query: Mapping[str, list[str]]) -> list[Any]:
        """The rows the filters and the search keep, as given."""
        text = self.setting(query, "q")
        return [r for r in rows
                if all(not self.setting(query, f.name) or f.value(r) == self.setting(query, f.name) for f in self.filters)
                and _matches(text, *self.searched(r))]

    def rows(self, rows: list[Any], query: Mapping[str, list[str]]) -> list[Any]:
        """The kept rows in the order the headings ask for (as given otherwise; rows with no value for the sorted column
        last, whichever way round, among themselves by the column's `then`)."""
        kept = self.kept(rows, query)
        column = {c.key: c for c in self.columns if c.key}.get(self.setting(query, "sort"))
        if column is None or column.value is None:
            return kept
        down = self.setting(query, "order") == Order.DESC
        ordered: list[Any] = []
        for by in (column.value, column.then):
            if by is None:
                continue
            have = [r for r in kept if by(r) is not None]
            ordered += sorted(have, key=by, reverse=down)
            kept = [r for r in kept if by(r) is None]
        return ordered + kept

    def head(self, query: Mapping[str, list[str]] | None = None, base: str = "") -> str:
        """The <thead>. With a query, each sortable heading links to the same page, everything else kept, sorted by it
        (the current one the other way round); without, plain headings."""
        sort, order = self.prefix + "sort", self.prefix + "order"
        current, down = (self.setting(query, "sort"), self.setting(query, "order") == Order.DESC) if query is not None else ("", False)
        keep = _kept(query or {}, {sort, order, "page"})
        cells = []
        for c in self.columns:
            css = f' class="{c.css}"' if c.css else ""
            if query is None or c.value is None:
                cells.append(f'<th scope="col"{css}>{esc(c.label)}</th>')
                continue
            on = current == c.key
            href = f"{base}?{urlencode({**keep, sort: c.key, order: Order.ASC if on and down else Order.DESC if on else Order.ASC})}{self._lead()}"
            mark = f' aria-sort="{"descending" if down else "ascending"}"' if on else ""
            arrow = f' <span aria-hidden="true">{"▼" if down else "▲"}</span>' if on else ""
            cells.append(f'<th scope="col"{css}{mark}><a class="sort" href="{esc(href)}" title="Sort by {esc(c.label.lower())}">'
                         f"{esc(c.label)}{arrow}</a></th>")
        return f"<thead><tr>{''.join(cells)}</tr></thead>"

    def fields(self, rows: Iterable[Any], query: Mapping[str, list[str]]) -> str:
        """The search box and a dropdown per filter, listing the values in `rows` (all of them, not only those shown)."""
        rows = list(rows)
        search = (f'<label class="field">Search <input type="search" name="{self.prefix}q" '
                  f'value="{esc(self.setting(query, "q"))}" placeholder="name, number, node…"></label>')
        return search + "".join(
            f'<label class="field">{esc(f.label)} <select name="{self.prefix}{f.name}">'
            f'{_options((v for r in rows if (v := f.value(r))), self.setting(query, f.name), f.every, f.shown)}</select></label>'
            for f in self.filters)

    def set_words(self, query: Mapping[str, list[str]]) -> list[str]:
        """What the search and the filters are set to, a few words each."""
        said = [f"{f.label}: {f.shown(value)}" for f in self.filters if (value := self.setting(query, f.name))]
        return said + ([f"Search: {text}"] if (text := self.setting(query, "q")) else [])

    def clear(self, query: Mapping[str, list[str]], action: str) -> str:
        """A link that clears the search and the filters and keeps every other setting; "" when none is set."""
        if not self.set_words(query):
            return ""
        others = urlencode(_kept(query, self.chosen() | {"page"}))
        href = action + (f"?{others}" if others or not self.anchor else "") + self._lead()
        return f'<a class="meta clear" href="{esc(href)}">Clear</a>'

    def form(self, rows: Iterable[Any], query: Mapping[str, list[str]], action: str, label: str) -> str:
        """A GET form of `fields` that keeps every other setting in the address, with a link clearing its own."""
        others = _kept(query, self.chosen() | {"page"})
        return (f'<form method="get" action="{action}{self._lead()}" class="toolbar" aria-label="{esc(label)}">'
                f'{self.fields(rows, query)}{_hidden(others)}<button type="submit" class="primary">Apply</button>'
                f'{self.clear(query, action)}</form>')


def _kept(query: Mapping[str, list[str]], drop: Iterable[str]) -> dict[str, str]:
    """The query's settings (first value of each, empty ones left out) except those named in `drop`."""
    drop = set(drop)
    return {k: v[0] for k, v in query.items() if v and v[0] and k not in drop}


def _hidden(settings: Mapping[str, str]) -> str:
    return "".join(f'<input type="hidden" name="{esc(k)}" value="{esc(v)}">' for k, v in settings.items())


def _card_head(heading: str, title: str, shown: int, every: int, link: str = "") -> str:
    """A table card's heading with how many rows show ("3 of 24 jobs" under a filter), and an optional link."""
    counts = f"{shown} of {jobs_view.counted(every, 'job')}" if shown != every else jobs_view.counted(every, "job") if every else "none"
    return (f'<div class="card-head"><h2 id="{heading}">{esc(title)}</h2>'
            f'<span class="meta">{counts}{" · " + link if link else ""}</span></div>')


# --- queue page ------------------------------------------------------------------------------------------------------


def _ordered(queue: list[QueuedJob]) -> list[QueuedJob]:
    """Running first, then waiting jobs in the order slurm starts them (priority, then submission)."""
    def key(job: QueuedJob) -> tuple[int, int, int]:
        running = _queue_state(job)[0] == Kind.RUNNING
        return (0 if running else 1, -job.priority, int(job.job_id) if job.job_id.isdigit() else 0)

    return sorted(queue, key=key)


#: Where a job stands that may still start on more than one machine: under this line, and in its row.
NO_MACHINE_YET = "No machine yet"


class Cause(StrEnum):
    """What a queued job waits for, as the page counts it and as its row says it."""

    JOB = "Another job to finish"
    GPU = "A free GPU"
    ROOM = "Free cores or memory"
    OTHER = "Another reason"

    @property
    def within(self) -> str:
        """As it stands inside a sentence."""
        return f"{self[0].lower()}{self[1:]}"


#: slurm's reasons of a job that is short of a GPU, cores or memory, whatever slurm calls it: its turn, a hold for a moment, a queue at another machine
SHORT_OF_ROOM = HOLDS | {gpu_jobs.Reason.RESOURCES, gpu_jobs.Reason.PRIORITY, gpu_jobs.Reason.BEGIN_TIME, gpu_jobs.Reason.DEPENDENCY, gpu_jobs.Reason.NONE, ""}
#: ... and the end of slurm's sentence for one that jobs of a partition above it go before
TAKEN_ABOVE = "higher priority partitions"


def _cause_of(r: Mapping[str, object]) -> Cause:
    """The one rule for why a queued job waits: for the count, the filter and its row."""
    reason = str(r["reason"])
    if r["after_others"]:
        return Cause.JOB
    if r["no_place"] or not (reason in SHORT_OF_ROOM or TAKEN_ABOVE in reason):
        return Cause.OTHER
    return Cause.ROOM if r["runs_on"] == CPU else Cause.GPU


def _precisely(r: Mapping[str, object], cores_free: int | None) -> str:
    """slurm's own reason in a few words, for a press or the hover; "" where the row says it all. `cores_free`: the most cores any
    machine of this slurm has left; None when slurm has not said."""
    reason = str(r["reason"])
    if reason == gpu_jobs.Reason.PRIORITY:
        return "other jobs go first"
    if reason == gpu_jobs.Reason.RESOURCES and _cause_of(r) == Cause.ROOM and not r["elsewhere"] and cores_free is not None:
        return "needs free cores" if int(r["cpus"]) > cores_free else "needs free memory"  # type: ignore[call-overload]
    return ""


Tally = Counter[tuple[str, str]]  # how many jobs stand in each line, by (line, kind)


def _tally(rows: Iterable[Mapping[str, object]]) -> Tally:
    return Counter((str(r["line"]), str(r["kind"])) for r in rows)


def _day_words(finished: Sequence[str]) -> str:
    """How many jobs ended in the last 24 hours; `finished`: the slurm state of each."""
    failed = sum(1 for state in finished if _result(state)[0] in BAD_RESULTS)
    return f"{len(finished)} in 24 hours, {failed or 'none'} failed" if finished else "none in 24 hours"


def _elsewhere_open(backend: Backend) -> list[str]:
    """Machines of the viewer's own accounts that no job here looks after: they cost credit, and only the viewer can close them."""
    lines = []
    for site, seen in backend.elsewhere().items():
        names = ", ".join(name or "one without a name (opened in a browser?)" for name in seen.since)
        lines += [f"{site}: {names}, seen since {datetime.fromtimestamp(min(seen.since.values())):%d %b %H:%M}, "
                  f"last looked at {datetime.fromtimestamp(seen.at):%d %b %H:%M}. Close what you do not use: it costs credit."] if seen.since else []
    return lines


OPEN_ELSEWHERE = "Open on your account, outside this pool"


def _alert_line(label: str, texts: Sequence[str]) -> str:
    """A notice above the machines: one line, the rest on a press."""
    if not texts:
        return ""
    more = "".join(f"<p>{esc(text)}</p>" for text in texts)
    return (f'<details class="alert" data-key="alert-{esc(label)}"><summary><b>{esc(label)}</b> <span>{esc(texts[0])}</span></summary>{more}</details>')


def _alert_card(label: str, texts: list[str]) -> str:
    if not texts:
        return ""
    return _notice_card(label, [esc(t) for t in texts])


def _notice_card(label: str, lines: list[str], *, icon: str = "") -> str:
    """A card with an icon (a warning unless `icon` says "busy", a tick, or "plain", a clock), a label and lines that are HTML already."""
    shown = "".join(f'<div class="now-desc">{line}</div>' for line in lines)
    drawn = {"busy": '<path d="M20 6L9 17l-5-5"/>', "plain": '<path d="M12 7v5l3 2"/><circle cx="12" cy="12" r="9"/>'}.get(
        icon, '<path d="M12 8v5M12 16h.01"/><circle cx="12" cy="12" r="9"/>')
    return (
        f'<section class="card now" aria-label="{esc(label)}">'
        f'<div class="now-icon {icon or "blocked"}"><svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" aria-hidden="true">'
        f'{drawn}</svg></div>'
        f'<div><div class="now-label">{esc(label)}</div>{shown}</div></section>'
    )


def _in_use(per_node: Sequence[Mapping[str, int | str]], card: gpu_jobs.CardReading | None, use: Mapping[str, float]) -> dict[str, dict[str, float]]:
    """What is really in use on each machine of this slurm, by its own health check; {} for one that has not reported. The page's own
    machine falls back to its live readings (`nvidia-smi`, /proc), which are of the host the page runs on."""
    found = {}
    for node in per_node:
        reading = _reading(node.get("comment")) or (dict(use) if node["here"] else {})
        found[str(node["name"])] = _with_card(reading, card) if reading and node["here"] else reading
    return found


def _with_card(reading: Mapping[str, float], card: gpu_jobs.CardReading | None) -> dict[str, float]:
    """A machine's reading with this host's live card reading added where its health check gave none. The health
    check's is preferred: it runs as root and sees every service's lease, which a page running as another user cannot."""
    if gpu_jobs.CardReading.from_fields(reading) is not None or card is None:
        return dict(reading)
    return {**reading, **card.fields()}


def _card_state(use: Mapping[str, float], rows: list[dict[str, object]]) -> gpu_jobs.CardState:
    """`gpu_jobs.card_state` (status.py's rule too) from the machine's card reading and its jobs that hold a GPU or
    shards, suspended ones included. Never from GPU-Util, which reads about 96% on an idle GB10."""
    jobs = sum(1 for r in rows if (r["kind"] == Kind.RUNNING or r.get("state") in gpu_jobs.ACTIVE_STATES)
               and (r["gpus"] or r.get("shards")))
    return gpu_jobs.card_state(gpu_jobs.CardReading.from_fields(use), jobs)


_NOTHING = '<span class="muted">—</span>'


def _offered(offer: pool_view.Offer) -> str:
    """The GPU of a kind of machine, by the name it gives itself where that is known."""
    return f"{f'{offer.count} × ' if offer.count > 1 else ''}{pool_view.gpu_name(offer.spec.gpu.name) if offer.spec.gpu else offer.name}"


#: The line of this slurm's machine where the site describes no pool
THIS_MACHINE = "here"


class Group(StrEnum):
    """The three groups of the machines' list, in the order shown."""

    OURS = "Our machines"
    SLURMS = "Other slurm clusters"
    SERVICES = "Services and other computers"


class Card(StrEnum):
    """Who has a GPU."""

    JOBS = "jobs"
    OTHERS = "others"
    FREE = "free"


@dataclass(frozen=True)
class Gauge:
    """One resource of a machine, for a bar. `busy` is what is really in use, where that is known; `other` (of it, what programs that
    are no job of ours use) only where every job's own use is measured too."""

    total: float
    held: float
    words: str
    other: float | None = None
    busy: float | None = None


@dataclass(frozen=True)
class Line:
    """A machine or an account in the queue page's list. Fields named `..._html` are escaped already."""

    group: Group
    name: str
    title: str
    state: pool_view.State
    label: str
    note: str = ""
    under_html: str = ""  # below the name: credit, the switch, the limits
    gpus: tuple[tuple[Card, float], ...] = ()  # a block each: who has it, and how much of it
    gpu: str = ""
    cores: Gauge | None = None
    memory: Gauge | None = None
    jobs_html: tuple[str, ...] = ()
    also_html: str = ""  # below the jobs
    ours_there: bool = False
    line: str = ""  # what `_stand` calls it
    running: int = 0  # our jobs there, everybody's of this slurm
    paused: int = 0
    queued: int = 0  # those that stand in line for it alone, or wait at it

    @property
    def has_jobs(self) -> bool:
        return bool(self.running or self.paused or self.queued)

    @property
    def silent(self) -> bool:
        return self.state in {pool_view.State.SILENT, pool_view.State.UNREAD}

    @property
    def anchor(self) -> str:
        return "m-" + re.sub(r"[^\w-]", "-", self.line or "here")

    @property
    def idle(self) -> bool:
        """Nothing of anyone's is held or running there, as far as is known: a phone shows such a machine in one line."""
        return (not self.jobs_html and not self.has_jobs and not self.ours_there and all(who == Card.FREE for who, _share in self.gpus)
                and all(gauge is None or not gauge.held for gauge in (self.cores, self.memory)))


def _cards_of(count: int, free: int, jobs: int, shared: float = 0.0) -> tuple[tuple[Card, float], ...]:
    """A block for each of `count` GPUs, of which `free` are whole and unused and `jobs` held by jobs (the rest by others); `shared`
    is the cards' worth that jobs hold in parts."""
    whole = min(jobs, count - free)
    parts = [(Card.JOBS, 1.0)] * whole
    while shared > 0 and len(parts) < count:
        parts.append((Card.JOBS, min(shared, 1.0)))
        shared -= 1.0
    parts += [(Card.OTHERS, 1.0)] * max(0, count - free - len(parts))
    return tuple(parts + [(Card.FREE, 0.0)] * (count - len(parts)))


def _gauge(total: float, held: float, words: Callable[[float, float], str], used: float | None, jobs_use: float | None) -> Gauge:
    other = None if used is None or jobs_use is None else min(max(used - jobs_use, 0.0), max(total - held, 0.0))
    return Gauge(total, held, words(held, total), other, used)


def _core_words(held: float, total: float) -> str:
    return f"{held:.0f} of {total:.0f} cores held"


def _memory_words(held: float, total: float) -> str:
    return f"{_of(held, total)} held"


def _summed(jobs: Sequence[Mapping[str, object]] | None, *keys: str) -> float | None:
    """What the jobs themselves use: the first key of each job must be measured; None when any job's is not."""
    if jobs is None or any(r["kind"] != Kind.RUNNING or r.get(keys[0]) is None for r in jobs):
        return None
    return float(sum(r.get(key) or 0 for r in jobs for key in keys))  # type: ignore[misc]


def _gauges(have: Mapping[str, int | str], use: Mapping[str, float], jobs: Sequence[Mapping[str, object]] | None, *, lent: bool,
            unified: bool) -> tuple[Gauge, Gauge]:
    """Cores and memory of a machine of this slurm. `have` is slurm's totals, `use` the machine's own reading and `jobs` the jobs
    holding it, None when their use is not measured. Of a lent machine only what it lends is shown, so what its owner uses is not."""
    mib = 1024**2  # slurm's "MB" is 2^20 bytes
    use = {} if lent else use
    cores = _gauge(float(use.get("cores") or have["cpus"]), float(have["cpus_used"]), _core_words,
                   use.get("cores_busy"), _summed(jobs, "cores_now"))
    memory = _gauge(float(use.get("mem_total") or int(have["mem_mb"]) * mib), float(int(have["mem_used_mb"]) * mib), _memory_words,
                    use.get("mem_used"), _summed(jobs, "mem_used", *(("mem_gpu",) if unified else ())))
    return cores, memory


def _by_machine(rows: list[dict[str, object]], viewer: str) -> dict[str, list[dict[str, object]]]:
    """For each machine, everybody's jobs that run there, those on a GPU first; one pass over the rows, however many machines. An
    account or a machine outside this slurm is each user's own, whatever its name: on the viewer's work their jobs and those of
    people they lend it to."""
    found: dict[str, list[dict[str, object]]] = {}
    for r in sorted((r for r in rows if r["kind"] == Kind.RUNNING), key=lambda r: not (r["gpus"] or r["shards"])):
        outside = str(r["outside"])
        if not outside:
            names = gpu_jobs.hostnames(str(r["node"])) or [str(r["node"])]
        else:
            lent = outside.removesuffix(f"{borrowed.AT}{viewer}")
            names = [name for name, mine in ((outside, r["user"] == viewer), (lent, lent != outside)) if mine]
        for name in names:
            found.setdefault(name, []).append(r)
    return found


def _named(jobs: Sequence[Mapping[str, object]], root: str) -> tuple[str, ...]:
    return tuple(_name_of(r, root, str(r["description"])) for r in jobs)


def _local_line(name: str, terms_title: str, state: pool_view.State, label: str, note: str, have: Mapping[str, int | str],
                free: int, use: Mapping[str, float], there: list[dict[str, object]], root: str,
                *, paused: bool, lent: bool, unified: bool, gpu: str, under: str = "") -> Line:
    """A machine of this slurm. `there` is what runs on it; `paused`: some job is suspended, and holds memory that nothing measures."""
    cores, memory = _gauges(have, use, there if have.get("here", 1) and not paused else None, lent=lent, unified=unified)
    gpus, shards = int(have["gpus"]), int(have.get("shards") or 0)
    shared = int(have.get("shards_used") or 0) * gpus / shards if shards else 0.0
    watts = use.get(gpu_jobs.CardKey.WATTS) if gpus else None
    named = ", ".join(filter(None, (gpu, "" if watts is None else f"{watts:.0f} W")))
    return Line(Group.OURS, name, terms_title, state, label, note, under, _cards_of(gpus, free, int(have["gpus_used"]), shared), named,
                cores, memory, _named(there, root), ours_there=bool(there))


def _ours_wait(queued: int) -> str:
    return f"{queued} of ours {'waits' if queued == 1 else 'wait'}" if queued else ""


def _group_of(m: pool_view.Machine) -> Group:
    return Group.SLURMS if m.host else Group.SERVICES if m.accel else Group.OURS


def _pool_line(m: pool_view.Machine, rows: Sequence[Mapping[str, object]], root: str) -> Line:
    """A machine of another slurm, or one that calls here: what it last said. `rows`: all of ours that stand in its line, from here or there."""
    listed, there = {str(r["id"]) for r in rows}, [r for r in rows if r["kind"] == Kind.RUNNING]
    queued = sum(r["kind"] == Kind.WAITING for r in rows)
    held = [f'{_wraps(h.label)} <span class="jobid">#{esc(h.job)}</span>' for h in m.ours if not listed & {h.job, _helped(h.label)}]
    jobs = max(0, m.gpus - m.gpus_free - m.others) if m.ours or there else 0
    others = max(0, m.waiting - m.ours_waiting)
    also = ", ".join(filter(None, (_ours_wait(queued), f"{jobs_view.counted(others, 'job')} of others {'waits' if others == 1 else 'wait'}" if others and m.host else "",
                                   f"goes away {m.terms.ends:%-d&nbsp;%b&nbsp;%Y}" if m.terms.ends else "")))
    known = bool(m.cores) and m.state not in {pool_view.State.SILENT, pool_view.State.UNREAD}
    return Line(
        _group_of(m), m.name, m.terms.title, m.state, m.label, m.note,
        gpus=_cards_of(m.gpus, m.gpus_free, jobs), gpu=m.gpu,
        cores=Gauge(m.cores, m.cores - m.cores_free, _core_words(m.cores - m.cores_free, m.cores)) if known else None,
        memory=Gauge(m.memory_gb, m.memory_gb - m.memory_free_gb,
                     _memory_words((m.memory_gb - m.memory_free_gb) * GB, m.memory_gb * GB)) if known and m.memory_gb else None,
        jobs_html=(*_named(there, root), *held), also_html=_under(also), ours_there=bool(there or m.ours))


def _account_line(a: pool_view.Account, there: list[dict[str, object]], queued: int, root: str) -> Line:
    state, label = a.now
    kinds = dict.fromkeys(_offered(o) for o in sorted(a.offers, key=lambda o: o.rate) if o.runs != site_config.Runs.CPU)
    left = f"credit left: {a.left:.1f} {a.credit.unit}{f', expires {a.lapses:%-d %b}' if a.lapses else f', renews {a.renews:%-d %b}' if a.renews else ''}" if a.left is not None and not a.endless and a.credit else ""
    given = a.open_here - a.asked_here + a.open_lent
    opened = ", ".join(filter(None, (f"{jobs_view.counted(given, 'machine')} open" if given else "", f"{a.asked_here} asked for" if a.asked_here else "")))
    if queued and not there and a.open_here and not a.open_lent and state in {pool_view.State.BUSY, pool_view.State.FREE}:
        state, label, opened = pool_view.State.BUSY, "Queued there", f"{a.open_here} asked for"  # the service has not given them yet
    return Line(
        Group.SERVICES, a.name, a.terms.title, state, label, ", ".join(filter(None, (a.failure or opened, left))),
        gpu=" or ".join(filter(None, (", ".join([*kinds][:-1]), *[*kinds][-1:]))), jobs_html=_named(there, root),
        also_html=_under(_ours_wait(queued), f"{a.open_lent} for people you lend the account to" if a.open_lent else ""),
        ours_there=bool(there or a.open_here or a.open_lent))


def _lent_controls(backend: Backend) -> dict[str, str]:
    """For each lent machine of this slurm, its switch and its limits; {} for a viewer who may not use them (only an admin may)."""
    site = backend.site()
    if site is None or not site.part_time_nodes or not backend.is_admin(backend.viewer()):
        return {}
    states = backend.part_time_state([n.name for n in site.part_time_nodes])
    return {node.name: _lent_control(node, states.get(node.name), site.shared_state) for node in site.part_time_nodes}


def _machine_lines(backend: Backend, per_node: Sequence[Mapping[str, int | str]], rows: list[dict[str, object]], every: Sequence[Mapping[str, object]],
                   root: str) -> list[Line]:
    """`_known_lines` with how many jobs stand in each, and a line for every other machine that a job names, so the counts add up.
    `rows`: this slurm's jobs; `every`: ours at other slurms as well."""
    tally = _tally(every)
    lines = _known_lines(backend, per_node, rows, every, root)
    known = {x.line for x in lines}
    lines += [Line(Group.SERVICES, "", title, pool_view.State.BUSY, "In use", line=line)
              for line, title in {str(r["line"]): str(r["machine"]) for r in every if r["line"] != NO_MACHINE_YET}.items() if line not in known]
    return [replace(x, running=tally[x.line, Kind.RUNNING], paused=tally[x.line, Kind.PAUSED], queued=tally[x.line, Kind.WAITING]) for x in lines]


def _known_lines(backend: Backend, per_node: Sequence[Mapping[str, int | str]], rows: list[dict[str, object]], every: Sequence[Mapping[str, object]], root: str) -> list[Line]:
    """The pool, a line a machine or account, in the site file's order; without a pool, this machine. `per_node` is slurm's own
    reading of its nodes."""
    pool, viewer = backend.pool(), backend.viewer()
    paused = any(r["state"] == gpu_jobs.State.SUSPENDED for r in rows)
    in_use = _in_use(per_node, backend.card(), backend.machine())
    if pool is None:
        have = backend.capacity()
        if not have:
            return [Line(Group.OURS, "", "This machine", pool_view.State.SILENT, "No answer", "slurm does not answer", line=THIS_MACHINE)]
        use = in_use.get(str(per_node[0]["name"]), {}) if per_node else _with_card(backend.machine(), backend.card())
        there = [r for r in rows if r["kind"] == Kind.RUNNING and not r["outside"]]
        free = int(have["gpus"]) - int(have["gpus_used"])
        if have["gpus"] and not there and _card_state(use, rows) == gpu_jobs.CardState.HELD:
            free = 0
        state = pool_view.State.FREE if (free or not have["gpus"]) and have["cpus"] > have["cpus_used"] else pool_view.State.BUSY
        return [replace(_local_line("", "This machine", state, "Free" if state == pool_view.State.FREE else "Busy", "", have, free, use, there,
                                    root, paused=paused, lent=False, unified=False, gpu=""), line=THIS_MACHINE)]
    controls = _lent_controls(backend)
    nodes = {str(row["name"]): row for row in per_node}
    running, tally = _by_machine(rows, viewer), _tally(every)
    lines = []
    for m in pool.machines:
        row = nodes.get(m.name)
        if row is None or m.host or m.accel:
            line = _pool_line(m, sorted((r for r in every if r["line"] == m.name), key=lambda r: r["runs_on"] == CPU), root)
            lines.append(line if m.host or m.accel else replace(line, under_html=controls.get(m.name, "")))
        else:
            lines.append(_local_line(m.name, m.terms.title, m.state, m.label, m.note, row, m.gpus_free, in_use.get(m.name, {}),
                                     running.get(m.name, []), root, paused=paused, lent=m.lent, unified=m.unified, gpu=m.gpu,
                                     under=controls.get(m.name, "")))
    lines += [_account_line(a, running.get(a.name, []), tally[a.name, Kind.WAITING], root) for a in pool.accounts]
    shown = {x.name for x in lines}  # an admin may switch a lent machine that takes none of their own jobs
    others = [Line(Group.OURS, "", name, pool_view.State.CLOSED, "Not for your jobs", under_html=control, line=name)
              for name, control in controls.items() if name not in shown]
    return [replace(x, line=x.name) for x in lines] + others


def _gpu_blocks(line: Line) -> str:
    if not line.gpus:
        return f'<div class="why">{esc(line.gpu)}</div>' if line.gpu else _NOTHING
    blocks = []
    for who, share in line.gpus:
        width = f'<rect class="{who}" x="1" y="1" width="{14 * share:.1f}" height="14"/>' if who != Card.FREE else ""
        blocks.append(f'<svg class="block" viewBox="0 0 16 16" aria-hidden="true">{width}<rect class="edge" x="1" y="1" width="14" height="14"/></svg>')
    count = Counter(who for who, _share_held in line.gpus)
    held = sum(share for who, share in line.gpus if who == Card.JOBS)
    if len(line.gpus) == 1:
        words = {Card.JOBS: "held" if held >= 1 else f"{held:.0%} held", Card.OTHERS: "held by others", Card.FREE: "free"}[line.gpus[0][0]]
    else:
        words = ", ".join(f"{count[who]} {said}" for who, said in ((Card.JOBS, "held"), (Card.OTHERS, "by others"), (Card.FREE, "free")) if count[who])
    named = f"{len(line.gpus)} × {line.gpu}" if len(line.gpus) > 1 and line.gpu else line.gpu
    chip = f' <span class="why">{esc(named)}</span>' if named else ""
    return f'<div class="blocks">{"".join(blocks)} <span>{words}</span>{chip}</div>'


def _gauge_cell(gauge: Gauge | None, label: str) -> str:
    if gauge is None:
        return f'<td class="res none" data-k="{label}">{_NOTHING}</td>'
    return f'<td class="res" data-k="{label}">{_gauge_html(gauge)}</td>'


def _gauge_html(gauge: Gauge) -> str:
    words = gauge.words
    if gauge.busy is not None:
        words += f", {gauge.busy / gauge.total:.0%} really busy"
        if gauge.other is not None and gauge.other >= OTHERS_SAID * gauge.total:
            words += f" ({gauge.other / gauge.total:.0%} by others)"
    held, other, busy = (None if v is None or not gauge.total else v / gauge.total for v in (gauge.held, gauge.other, gauge.busy))
    return f'{_bar(held, warns=False, other=other, mark=busy)}<span class="num">{esc(words)}</span>'


def _listed(items: Sequence[str]) -> str:
    """Jobs one a line, as long as they are few."""
    shown = list(items[:HOLDERS_SHOWN])
    if len(items) > HOLDERS_SHOWN:
        shown[-1] += f' <span class="muted">and {len(items) - HOLDERS_SHOWN} more</span>'
    return f'<ul class="waits">{"".join(f"<li>{item}</li>" for item in shown)}</ul>' if shown else ""


def _silence(line: Line) -> tuple[str, str]:
    """Since when a machine has not answered, and why."""
    first, _colon, why = line.note.partition(": ")
    return f"{first[:1].lower()}{first[1:]}" if first else line.label.lower(), why


def _jobs_at(root: str, **chosen: str) -> str:
    """The address of the jobs table with these filters set."""
    return f"{root}?{urlencode({k: v for k, v in chosen.items() if v})}#{QUEUE_ANCHOR}"


def _count_cell(number: int, href: str, *, css: str = "", unknown: bool = False) -> str:
    """How many jobs, leading to them. `unknown`: the machine does not answer, so none is no figure."""
    if number:
        return f'<td class="count{css}"><a href="{esc(href)}">{number:,}</a></td>'
    return f'<td class="count none">{"—" if unknown else 0}</td>'


def _number(number: int, root: str, state: str, machine: str = "", *, unknown: bool = False) -> str:
    """How many jobs are in this state, leading to them in the jobs table."""
    return _count_cell(number, _jobs_at(root, state=state, machine=machine), unknown=unknown)


def _numbers(line: Line, root: str, *, paused: bool) -> str:
    return (_number(line.running, root, RUNNING, line.title, unknown=line.silent) + (_number(line.paused, root, PAUSED, line.title, unknown=line.silent) if paused else "")
            + _number(line.queued, root, QUEUED, line.title, unknown=line.silent))


def _machine_line(title: str, cells: str, root: str, *, name: str = "", beside: str = "", under: str = "", attrs: str = "") -> str:
    """The line of one machine in a table of any page: what it is called, leading to its row on Machines when commands know it by `name`,
    then the page's own cells. `beside` and `under`: more HTML in its first cell."""
    called = f'<a class="title" href="{root}{Tab.MACHINES}#{esc(name)}">{esc(title)}</a>' if name else f'<span class="title">{esc(title)}</span>'
    return f'<tr{attrs}><td class="lead">{called}{beside}{under}</td>{cells}</tr>'


def _machine_table(anchor: str, columns: Sequence[tuple[str, str]], first: str, lines: Sequence[tuple[object, str]], *, css: str = "", beside: str = "", last: str = "") -> str:
    """A page's table of machines for a wide screen: all of them together (`first`), then a part a group, from (group, line), in the order of `Group`."""
    groups = "".join(f'<tbody><tr class="part"><th colspan="{len(columns)}" scope="rowgroup">{group}</th></tr>{"".join(its)}</tbody>'
                     for group in Group if (its := [line for of, line in lines if of == group]))
    return (f'<section class="card pool wide-only" aria-labelledby="{anchor}"><div class="card-head"><h2 id="{anchor}">Machines</h2>{beside}</div>'
            f'<div class="table-wrap"><table class="{" ".join(filter(None, ("machines", css)))}">{_head(*columns)}<tbody>{first}</tbody>{groups}{last}</table></div></section>')


def _machine_board(label: str, words: Iterable[str], body: str, *, css: str = "", attrs: str = "") -> str:
    """A phone's own table of machines: `body` is made of `_board_row`s, each with a number under each of `words`."""
    heads = "".join(f"<span>{word}</span>" for word in ("Machine", *words))
    return f'<section class="card board{f" {css}" if css else ""}" aria-label="{esc(label)}"{attrs}><div class="brow bhead" aria-hidden="true">{heads}</div>{body}</section>'


def _line_row(line: Line, root: str, *, with_gpu: bool, paused: bool) -> str:
    css = " ".join(filter(None, ("silent" if line.silent else "", "idle" if line.idle and not line.silent else "",
                                 "stale" if line.state in {pool_view.State.OLD, pool_view.State.CLOSED} else "")))
    attrs = (f' class="{css}"' if css else "") + (SOON if line.state in BEING_ASKED else "")
    numbers = _numbers(line, root, paused=paused)
    if line.silent:
        said, why = _silence(line)
        told = f'<span class="badge {Kind.FAILED}">{esc(said)}: our job is there</span>' if line.ours_there else f"<span>{esc(said)}</span>"
        reason = f'<details data-key="silent-{esc(line.name)}"><summary>why</summary><p>{_ticks(why)}</p></details>' if why else ""
        silence = f'<td class="silence" colspan="{4 if with_gpu else 3}">{told}{reason}{line.under_html}{_listed(line.jobs_html)}</td>'
        return _machine_line(line.title, numbers + silence, root, name=line.name, attrs=attrs)
    note = _under(_ticks(line.note)) if line.note else ""
    jobs = _listed(line.jobs_html) or ("" if line.queued else '<span class="muted">nothing of ours</span>' if line.group != Group.OURS else '<span class="muted">nothing</span>')
    gpu = f'<td class="gpu" data-k="GPU">{_gpu_blocks(line)}</td>' if with_gpu else ""
    cells = f'{numbers}{gpu}{_gauge_cell(line.cores, "cores")}{_gauge_cell(line.memory, "memory")}<td class="there">{jobs}{line.also_html}{line.under_html}</td>'
    return _machine_line(line.title, cells, root, name=line.name, beside=f" {_badge(STATE_BADGES[line.state], line.label)}", under=note, attrs=attrs)


def _legend(lines: Sequence[Line]) -> str:
    """A key for each kind of mark that some line draws."""
    shown = [x for x in lines if x.state not in {pool_view.State.SILENT, pool_view.State.UNREAD}]  # those two draw nothing
    gauges = [g for x in shown for g in (x.cores, x.memory) if g is not None]
    blocks = {who for x in shown for who, _share in x.gpus}
    keys = (("held", "held by jobs", bool(gauges or blocks)), ("other", "used by others", Card.OTHERS in blocks or any(g.other for g in gauges)),
            ("free", "free", bool(gauges or blocks)), ("mark", "really busy now", any(g.busy is not None for g in gauges)))
    said = "".join(f'<span><span class="key {key}"></span>{words}</span>' for key, words, drawn in keys if drawn)
    return f'<p class="legend">{said}</p>' if said else ""


@dataclass(frozen=True)
class Totals:
    """The whole queue in numbers: every job under one state, and every queued one under one cause."""

    running: int
    paused: int
    queued: int
    no_machine: tuple[int, int, int]  # of them, those that have none yet: (running, for the moment slurm needs to name it; paused; queued)
    causes: tuple[tuple[Cause, int], ...]  # the largest first

    @classmethod
    def of(cls, rows: Sequence[Mapping[str, object]]) -> Totals:
        kinds, causes = Counter(str(r["kind"]) for r in rows), Counter(r["cause"] for r in rows if r["kind"] == Kind.WAITING)
        return cls(kinds[Kind.RUNNING], kinds[Kind.PAUSED], kinds[Kind.WAITING], tuple(_tally(rows)[NO_MACHINE_YET, kind] for kind, _word in PARTS),  # type: ignore[arg-type]
                   tuple((cause, causes[cause]) for cause in sorted(Cause, key=lambda c: -causes[c]) if causes[cause]))


def _machines(lines: list[Line], totals: Totals, root: str) -> str:
    """Every machine the viewer's jobs can go to, one line each, in three groups, below all of them together; a GPU column only where some
    machine has a GPU, one for the paused only while a job is."""
    with_gpu, paused = any(x.gpus or x.gpu for x in lines), bool(totals.paused)
    rest = 4 if with_gpu else 3
    causes = ", ".join(f'<a href="{esc(_jobs_at(root, waits=str(cause)))}">{number}</a> wait{"s" if number == 1 else ""} for {cause.within}' for cause, number in totals.causes)
    first = (f'<tr class="sum"><td class="lead">All machines</td>{_number(totals.running, root, RUNNING)}{_number(totals.paused, root, PAUSED) if paused else ""}'
             f'{_number(totals.queued, root, QUEUED)}<td colspan="{rest}">{causes}</td></tr>')
    if any(totals.no_machine):
        started, held, queued = totals.no_machine
        cells = f'{_number(started, root, RUNNING, NO_MACHINE_YET)}{_number(held, root, PAUSED, NO_MACHINE_YET) if paused else ""}{_number(queued, root, QUEUED, NO_MACHINE_YET)}<td colspan="{rest}"></td>'
        first += _machine_line(NO_MACHINE_YET, cells, root, under=_under("the first that can take it"), attrs=' class="nowhere"')
    columns = (("Machine", "name"), ("Running", "count"), *((("Paused", "count"),) if paused else ()), ("Queued", "count"),
                 *((("GPU", "gpu"),) if with_gpu else ()), ("Cores", "cores"), ("Memory", "memory"), ("What runs there", ""))
    css = " ".join([*([] if with_gpu else ["no-gpu"]), *(["many"] if len(lines) > MANY_MACHINES else [])])
    legend = _legend(lines)
    cost = ", and what they cost" if any(x.group == Group.SERVICES for x in lines) else ""  # our own machines have no price
    return _machine_table("h-pool", columns, first, [(x.group, _line_row(x, root, with_gpu=with_gpu, paused=paused)) for x in lines], css=css,
                          beside=f'{legend}<span class="meta"><a href="{root}{Tab.MACHINES}">who may use them{cost} →</a></span>')


# A phone's own layout of the same: the numbers of each machine, what the queued wait for, then a section a machine.


def _board_row(tag: str, title: str, numbers: Sequence[tuple[str, int]], *, note: str = "", href: str = "", css: str = "", unknown: bool = False, to: Sequence[str] = ()) -> str:
    """One line of the phone's table: a machine and its numbers, each with its word for who hears the page; `to`: where each number
    leads by itself, the rest of the line to `href`."""
    def cell(word: str, number: int, address: str) -> str:
        said = f'{f"{number:,}" if number else "—" if unknown else 0}<span class="sr-only"> {word}</span>'
        return f'<a class="n" href="{esc(address)}">{said}</a>' if number and address else f'<span class="n{"" if number else " none"}">{said}</span>'

    cells = "".join(cell(word, number, address) for (word, number), address in zip(numbers, to or [""] * len(numbers), strict=True))
    small = f"<small>{esc(note)}</small>" if note else ""
    if to:
        name = f'<a class="who-row" href="{esc(href)}">{esc(title)}{small}</a>' if href else f'<span class="who-row">{esc(title)}{small}</span>'
        return f'<div class="brow {css}">{name}{cells}</div>'
    link = f' href="{esc(href)}"' if href else ""
    return f'<{tag} class="brow {css}"{link}><span class="who-row">{esc(title)}{small}</span>{cells}</{tag}>'


def _about_machine(line: Line, root: str) -> str:
    """What the desktop's table tells of a machine besides its jobs."""
    told = _silence(line)[0] if line.silent else ""
    why = _silence(line)[1] if line.silent else line.note
    gauges = "".join(f'<dt>{label}</dt><dd class="res">{_gauge_html(gauge)}</dd>' for label, gauge in (("Cores", line.cores), ("Memory", line.memory)) if gauge)
    gpu = f"<dt>GPU</dt><dd>{_gpu_blocks(line)}</dd>" if line.gpus or line.gpu else ""
    there = f"<dt>There now</dt><dd>{_listed(line.jobs_html)}</dd>" if line.jobs_html and not line.has_jobs else ""
    link = f'<p><a class="go-to" href="{root}{Tab.MACHINES}#{esc(line.name)}">Who may use it, and more →</a></p>' if line.name else ""
    return (f'<div class="about"><p>{_badge(STATE_BADGES[line.state], line.label)} {esc(told)}</p>{_under(_ticks(why)) if why else ""}'
            f'<dl class="facts">{gpu}{gauges}{there}</dl>{line.also_html}{line.under_html}{link}</div>')


def _board(lines: Sequence[Line], totals: Totals, rows: Sequence[Mapping[str, object]], root: str) -> str:
    """A phone's first screen: how many run and are queued on each machine, and what the queued ones wait for."""
    paused = bool(totals.paused)

    def numbers(running: int, held: int, queued: int) -> list[tuple[str, int]]:
        return [("running", running), *([("paused", held)] if paused else []), ("queued", queued)]

    body = _board_row("div", "All machines", numbers(totals.running, totals.paused, totals.queued), css="sum")
    nowhere = _board_row("a", NO_MACHINE_YET, numbers(*totals.no_machine), href=f"#{NOWHERE_ANCHOR}") if any(totals.no_machine) else ""
    body += "".join(_board_row("a", x.title, numbers(x.running, x.paused, x.queued), href=f"#{x.anchor}", unknown=x.silent, note=_silence(x)[0] if x.silent else "")
                    for x in lines if x.has_jobs or x.silent) + nowhere
    idle = [x for x in lines if not x.has_jobs and not x.silent]
    if idle:
        inside = "".join(f"<h3>{esc(x.title)}</h3>{_about_machine(x, root)}" for x in idle)
        body += f'<details class="idle" data-key="no-jobs"><summary><span>No jobs: {esc(" · ".join(_name_and_note(x.title)[0] for x in idle))}</span></summary>{inside}</details>'
    soon = SOON if any(x.state in BEING_ASKED for x in lines) else ""
    table = _machine_board("Jobs on each machine", (RUNNING, *([PAUSED] if paused else []), QUEUED), body, css="four" if paused else "", attrs=soon)
    if not totals.causes:
        return f'<div class="phone-only">{table}</div>'
    why = "".join(
        f'<details data-key="why-{cause.name}"><summary><span>{cause}</span><b>{number}</b></summary><ul>'
        + "".join(f'<li>{_name_of(r, root)}<small>{esc(r["machine"])}</small></li>' for r in rows if r["kind"] == Kind.WAITING and r["cause"] == cause)
        + "</ul></details>" for cause, number in totals.causes)
    waits = f"What the {totals.queued} queued jobs wait for" if totals.queued > 1 else "What the queued job waits for"
    return f'<div class="phone-only">{table}<h2 class="between">{waits}</h2><section class="card why-list">{why}</section></div>'


def _machine_alerts(lines: Sequence[Line]) -> str:
    """One of our own machines that takes no job or does not answer."""
    return _alert_line("Machine closed", [f"{x.title} takes no new job: {x.note or x.label}" for x in lines
                                          if x.group == Group.OURS and x.state == pool_view.State.CLOSED and not x.under_html]) + _alert_line(
        "No answer", [f"{x.title}: {x.note or 'slurm does not answer'}" for x in lines
                      if x.group == Group.OURS and x.state == pool_view.State.SILENT])


def _of(part: float, whole: float) -> str:
    """'34.4 of 104.9 GB': both in the whole's unit, so the two numbers compare at a glance."""
    if whole >= GB:
        return f"{part / GB:.1f} of {whole / GB:.1f} GB"
    return f"{part / MB:.0f} of {whole / MB:.0f} MB"


def _share(used: float, total: float) -> float | None:
    return used / total if total else None


_REQUEUE_HINT = ' title="A requeued job counts from when it went back into the queue"'


def _queued_html(queued: datetime, until: datetime | None, now: datetime) -> str:
    """'11:47' with 'waited …' beneath, up to `until` (its start, or now while it waits)."""
    waited = f'<div class="why">waited {esc(_duration(max(0, int((until - queued).total_seconds()))))}</div>' if until else ""
    return f'<td class="num sent"{_REQUEUE_HINT}>{esc(_short_clock(queued, now))}{waited}</td>'


def _place(nodes: str, outside: str, titles: Mapping[str, str]) -> str:
    """Where a job runs or ran, in words: `outside` is the machine it drives, else it is slurm's `nodes`."""
    return ", ".join(titles.get(name, name) for name in ([outside] if outside else nodes.split(",")))


@dataclass(frozen=True)
class Figure:
    """What a job asked for or used of one thing, in words; `share`: how much of what it asked it uses, drawn as a bar."""

    words: str = "—"
    share: float | None = None
    warns: bool = True
    title: str = ""  # on hover: the other figures measured


@dataclass(frozen=True)
class JobLine:
    """One row of "Jobs" or of "Last finished". A queued job's two moments are when it was queued and when it started; a
    finished one's, when it started and when it ended."""

    job: str
    name_html: str
    kind: str
    badge: str
    project: str
    user: str
    runs_on: str
    where_html: str
    first: datetime | None
    second: datetime | None
    run_for: int | None
    cores: Figure
    memory: Figure
    short: str = ""
    place_html: str = ""  # its machine alone
    page: str = ""  # its own page's address; "" for a job that has none here
    said: str = ""  # its state in a sentence, for a phone: what it waits for, or who paused it
    about: tuple[tuple[str, str], ...] = ()  # what only a press on a phone or the hover tells: (label, HTML)
    level: str = ""
    badge_title: str = ""
    runs_title: str = ""
    where_title: str = ""
    exit_words: str = ""
    cause: str = ""  # why it failed, in a list that says it
    log_says: str = ""  # the line of its log that the reason is from
    again: str = ""  # that it ran again and completed since; `again_html`: with the way to that run
    again_html: str = ""
    waited: int | None = None  # seconds it has waited, when it has not started: told in place of the start and the run time
    sent_html: str = ""  # the cell that says when it was queued and for how long, in a list that has that column


#: The words of the three states, on the badges, in the counts and in the state filter.
RUNNING, PAUSED, QUEUED = "Running", "Paused", "Queued"
#: The highest first: a heading pressed once shows what matters most.
LEVEL_ORDER = {level: place for place, level in enumerate(LEVEL_HELP)}
NOWHERE_ANCHOR = "m-no-machine-yet"
QUEUE_COLUMNS = (
    Column("State", "state", "state", lambda r: str(r["state_label"])),
    Column("Job", "job", "job", lambda r: str(r["short"]).casefold()),
    Column("Priority", "level", "level", lambda r: LEVEL_ORDER.get(str(r["level"]))),
    Column("Project", "pj", "project", lambda r: str(r["project"]).casefold()),
    Column("User", "user", "user", lambda r: str(r["user"]).casefold()),
    Column("Runs on", "runs", "runs", lambda r: str(r["runs_on"])),
    Column("Machine", "where", "where", lambda r: (str(r["machine"]), str(r["waiting"]))),
    Column("Queued at", "num queued", "queued", lambda r: _num(r["submitted"]) if r["submitted"] else None),
    Column("Started", "num started", "started", lambda r: _num(r["started"]) if r["started"] else None),
    Column("Run for", "num took", "running", lambda r: _num(r["elapsed_s"]) if r["started"] else None,
           # what waits, by how long it has: the later it was queued, the shorter
           lambda r: -float(r["submitted"]) if not r["started"] and r["submitted"] else None),
    Column("Cores used", "res cores", "cores", lambda r: _num(r["cores"])),  # what it asked for: every job has that
    Column("Memory used", "res memory", "memory", lambda r: _num(r["memory_mb"])),
)
#: "Last finished" has the same columns; these, by their key, tell of what is over.
FINISHED_HEADS = {"queued": "Started", "started": "Ended", "cores": "Cores, average", "memory": "Memory, peak"}
QUEUE_VIEW = TableView(
    QUEUE_COLUMNS,
    (Filter("project", "Project", "Every project", lambda r: str(r["project"])),
     Filter("user", "User", "Every user", lambda r: str(r["user"])),
     Filter("state", "State", "Every state", _badge_word),
     Filter("machine", "Machine", "Every machine", lambda r: str(r["line_title"])),
     Filter("waits", "Waits for", "Anything", lambda r: str(r["cause"])),
     Filter("level", "Priority", "Every priority", lambda r: str(r["level"])),
     Filter("class", "Class", "Every class", lambda r: str(r["class"]))),
    lambda r: (r["id"], r["name"], r["project"], r["user"], r["state_label"], _badge_word(r), r["description"], r["node"], r["machine"]),
    anchor=QUEUE_ANCHOR,
)
#: The table's three parts, in the order shown.
PARTS = ((Kind.RUNNING, RUNNING), (Kind.PAUSED, PAUSED), (Kind.WAITING, QUEUED))
CPU = "CPU"  # what a job without a GPU runs on
#: How many queued jobs of a machine a phone shows before "Show N more".
QUEUED_IN_SIGHT = 3


def _short_clock(moment: datetime | None, now: datetime) -> str:
    """'08:20' today, '24 Dec 20:46' any other day."""
    if moment is None:
        return "—"
    return f"{moment:%H:%M}" if moment.date() == now.date() else f"{moment.day} {moment:%b %H:%M}"


def _at(epoch: float) -> datetime | None:
    """slurm's time as this page's; 0 is slurm's "not yet"."""
    return datetime.fromtimestamp(epoch) if epoch else None  # noqa: DTZ006 - local, as the rest of the page


def _runs_on(gpus: int, shards: int) -> str:
    if shards:
        return "part of a GPU"
    return CPU if not gpus else "GPU" if gpus == 1 else f"{gpus} GPUs"


def _parts_there(shards: int, outside: str, site: site_config.Site | None) -> int:
    """Of the parts of a GPU a job asked for, those that hold on the machine it drives: only a slurm shares a GPU among jobs, any other
    machine gives each job a whole one."""
    return shards if not outside or (site is not None and outside in site.remotes) else 0


def _driven_on(record: Mapping[str, object], site: site_config.Site | None) -> str:
    """What a job that drives a machine elsewhere computes on there; the job here is only its small driver."""
    there = record.get(gpu_jobs.OUTSIDE)
    catalogue = site.outside.get(str(there.get("site"))) if site is not None and isinstance(there, Mapping) else None
    runs = {a.name: a.runs for a in catalogue.accelerators} if catalogue else {}
    if any(runs.get(name) == site_config.Runs.TPU for name in jobs_view.accelerators(record)):
        return "TPU"
    processors = {name for name, what in runs.items() if what == site_config.Runs.CPU}
    return "GPU" if record.get("gpu") or set(jobs_view.accelerators(record)) - processors - {lenders.CORES} else CPU


def _driving(job: QueuedJob, record: Mapping[str, object]) -> bool:
    """Whether the job in this queue only drives a machine elsewhere, so that slurm's figures are the driver's."""
    return bool(job.outside) or (gpu_jobs.OUTSIDE in record and gpu_jobs.PLACED not in record)


def _paused_words(job: QueuedJob | sites_view.Job, events: Sequence[gpu_jobs.Event]) -> str:
    """Who or what paused a job, in a few words; when it goes on is on its own page."""
    if job.state == gpu_jobs.State.SUSPENDED:
        return "makes way for higher work"
    if job.reason == gpu_jobs.Reason.HELD_ADMIN:
        return "by an admin"
    pause = jobs_view.pause_in_force(job.job_id if isinstance(job, QueuedJob) else job.job, events)
    return f"by {pause.actor}" if pause else "by hand"


@dataclass(frozen=True)
class Stand:
    """The machine a job is on, or in whose line it stands."""

    line: str  # the machine's name, or NO_MACHINE_YET
    title: str
    able: str = ""  # which machines could take it, where that is more than one
    no_place: bool = False  # no machine can


def _stand(job: QueuedJob, record: Mapping[str, object], outside: str, site: site_config.Site | None, titles: Mapping[str, str], viewer: str) -> Stand:
    """Every job stands under one line. `outside`: the machine it drives, as the viewer is told of it. An account or a machine outside this
    slurm is each user's own, whatever its name: another user's has a line of its own."""
    if outside:
        lent = outside.removesuffix(f"{borrowed.AT}{viewer}")
        line = outside if job.user == viewer else lent if lent != outside else f"{outside} of {job.user}"
        return Stand(line, _place(job.node, outside, titles))
    if job.node:
        return Stand((gpu_jobs.hostnames(job.node) or [job.node])[0], _place(job.node, "", titles))
    if job.nowhere and job.state not in gpu_jobs.ACTIVE_STATES:
        return Stand(NO_MACHINE_YET, NO_MACHINE_YET, "the first that can take it")
    if site is None:
        return Stand(THIS_MACHINE, "Not known")
    wanted, excluded = set(job.partition.split(",")), set(gpu_jobs.hostnames(job.excluded) or ())
    lent_only = {gpu_jobs.Partition.PART_TIME.value}
    able = [node.name for node in site.nodes
            if node.name not in excluded and (node.gpus or not job.uses_card) and (lent_only & wanted if node.part_time else wanted - lent_only)]
    if not able:
        return Stand(NO_MACHINE_YET, NO_MACHINE_YET, no_place=True)
    if len(able) == 1 and (gpu_jobs.PLACED not in record or job.state in gpu_jobs.ACTIVE_STATES):  # it runs, and slurm has not named the machine yet
        return Stand(able[0], titles.get(able[0], able[0]))
    named = " or ".join(titles.get(name, name) for name in able)
    return Stand(NO_MACHINE_YET, NO_MACHINE_YET, f"{named}, or another" if gpu_jobs.PLACED in record else named)


def _queue_rows(backend: Backend, events: list[gpu_jobs.Event]) -> list[dict[str, object]]:
    """The queue page's jobs: this slurm's, then ours at other slurms, one dict each of one shape."""
    site, viewer = backend.site(), backend.viewer()
    titles = _titles(backend.pool_site() or site)
    rows = []
    for row, job, record in _job_rows(backend, events):
        rows.append(_with_cause({**row, **_placed_facts(job, record, _stand(job, record, str(row["outside"]), site, titles, viewer), site, row["mem_mb"]),
                                 "paused_words": _paused_words(job, events) if row["kind"] == Kind.PAUSED else ""}))
    return rows


def _placed_facts(job: QueuedJob, record: Mapping[str, object], stand: Stand, site: site_config.Site | None, mem_mb: object) -> dict[str, object]:
    """Where a job stands and what it needs there; of one that drives a machine elsewhere, its own size and not its driver's."""
    driving = _driving(job, record)
    asked = placed.asked_by(record) if driving else None  # slurm tells of the driver only
    parts = _parts_there(asked.shards, job.outside, site) if asked else 0 if driving else job.shards
    return {"elsewhere": False, "driving": driving, "machine": stand.title, "line": stand.line, "able": stand.able, "no_place": stand.no_place,
            "after_others": _after_others(job),
            "runs_on": _runs_on(asked.gpus, parts) if asked else _driven_on(record, site) if driving else _runs_on(job.gpus, parts),
            "parts": parts,
            "cores": job.cpus if not driving else asked.cpus if asked else None,
            "memory_mb": mem_mb if not driving else asked.mem_mb if asked else None}


def _with_cause(row: dict[str, object]) -> dict[str, object]:
    return {**row, "cause": _cause_of(row) if row["kind"] == Kind.WAITING else ""}


def _helped(name: str) -> str:
    """The job of this queue that drives another slurm's machine through the job of this name there, "" for any other job."""
    run = name.rpartition(":")[2].strip().partition(".")[0]  # `gj-JOB-N`, then whose installation it is
    return run.split("-")[1] if other_slurm.OURS.fullmatch(run) else ""


def _our_jobs_elsewhere(backend: Backend) -> list[tuple[str, sites_view.Job]]:
    """Ours at the other slurms, each with its machine's name. A job there that only helps a job of this queue drive that
    machine is left out: the job here tells of it."""
    return [(site.name, job) for site in backend.other_sites() for job in site.jobs
            if not _helped(job.name)]


def _class_of(name: str) -> str:
    """The class in a `project:class:name` job name; "" for any other."""
    return "" if jobs_view.project_of(name) == jobs_view.OTHER_PROJECT else name.split(":")[1]


def _elsewhere_rows(there: Sequence[tuple[str, sites_view.Job]], titles: Mapping[str, str], now: datetime, user: str) -> list[dict[str, object]]:
    """The unfinished ones of `user`'s jobs at the other slurms, whose account there may be shared by several people."""
    rows = []
    for name, job in there:
        if job.over:
            continue
        kind, label = _queue_state(job)
        project = jobs_view.project_of(job.name)
        started = job.started if job.state in gpu_jobs.ACTIVE_STATES else 0
        rows.append(_with_cause({
            "line": name, "able": "", "no_place": False, "after_others": job.reason == gpu_jobs.Reason.DEPENDENCY, "parts": job.shards,
            "id": job.job, "short": _short(job.name), "kind": kind, "state_label": label, "state": job.state, "reason": job.reason,
            "name": job.name, "description": job.what, "project": project, "user": user, "level": "",
            "class": _class_of(job.name),
            "node": job.node, "place": titles.get(name, name), "machine": titles.get(name, name), "outside": name, "elsewhere": True, "driving": False,
            "submitted": int(job.submitted), "started": started, "elapsed_s": max(0, int(now.timestamp() - started)) if started else None,
            "waiting": "", "waits_on": [], "gpus": job.gpus, "shards": job.shards, "cpus": job.cpus,
            "runs_on": _runs_on(job.gpus, job.shards), "cores": job.cpus, "mem_mb": None, "memory_mb": None,
            "paused_words": _paused_words(job, ()) if kind == Kind.PAUSED else "",
        }))
    return rows


def _all_rows(backend: Backend, now: datetime) -> list[dict[str, object]]:
    """Every unfinished job, of this slurm and ours at the others, under the machine it stands at on every page."""
    titles = _titles(backend.pool_site() or backend.site())
    return _queue_rows(backend, backend.events(None)) + _elsewhere_rows(_our_jobs_elsewhere(backend), titles, now, backend.viewer())


def _why_waits(r: Mapping[str, object], root: str) -> str:
    """Why a queued job is not running, in a few words of its `cause`; the jobs it waits for by name."""
    match r["cause"]:
        case Cause.JOB:
            return _waits_cell(r["waits_on"], root, str(r["id"])) if r["waits_on"] else "after another job"  # type: ignore[arg-type]
        case Cause.GPU | Cause.ROOM as cause:
            return f"needs {cause.within}"
    if r["no_place"]:
        return "no machine can take it"
    if "DOWN" in str(r["reason"]) or r["reason"] == "ReqNodeNotAvail":
        return "needs a machine that can take it"
    return esc(re.split(r";| \(", _why(str(r["waiting"])))[0]) or "slurm gives no reason"


def _why_plainly(r: Mapping[str, object]) -> str:
    """`_why_waits` without a link, for a line that is itself a button."""
    waits_on: list[dict[str, str]] = r["waits_on"]  # type: ignore[assignment]
    if r["cause"] == Cause.JOB and waits_on:
        more = f" and {len(waits_on) - 1} more" if len(waits_on) > 1 else ""
        return f'after {_wraps(waits_on[0]["short"] or "job " + waits_on[0]["id"])}{more}'
    return _why_waits(r, "")


def _whole(name: str) -> str:
    """A machine's name, which a phone never breaks."""
    return f'<span class="place">{esc(name)}</span>'


def _where(r: Mapping[str, object], root: str, cores_free: int | None) -> tuple[str, str]:
    """A job's machine and, below it, why it does not run; and what the cell says on hover."""
    machine = _whole(str(r["machine"]))
    if r["kind"] == Kind.RUNNING:
        return machine, ""
    if r["kind"] == Kind.PAUSED:
        said = esc(r["paused_words"])
    else:
        said = _why_waits(r, root)
    return machine + f'<div class="why">{said}</div>', _in_full(r, cores_free)


def _in_full(r: Mapping[str, object], cores_free: int | None) -> str:
    """All that is known of why a job does not run, a line each."""
    if r["kind"] == Kind.PAUSED:
        return _why(str(r["waiting"])) or ("keeps its memory, and goes on by itself" if r["state"] == gpu_jobs.State.SUSPENDED else "")
    return "\n".join(filter(None, (_precisely(r, cores_free), _why(str(r["waiting"])), f"can start on: {r['able']}" if r["able"] else "")))


def _about(what: str, job_class: str) -> str:
    """What a job is for and its class, for the hover of its name: a row has no room for them, its own page says them in full."""
    return "\n".join(filter(None, (what, f"Class {_class_words(job_class)}" if job_class else "")))


def _class_words(job_class: str) -> str:
    help_ = CLASS_HELP.get(job_class, "")
    return f"{job_class}: {help_}" if help_ else job_class


def _pressed(what: str, job_class: str) -> tuple[tuple[str, str], ...]:
    """What a press on a job adds to its columns."""
    return (*((label, _wraps(text)) for label, text in (("Description", what), ("Class", _class_words(job_class))) if text),)


def _others(**figures: str) -> str:
    """The figures of a bar that its words leave out, those that were measured."""
    return ", ".join(f"{name} {value}" for name, value in figures.items() if value)


def _name_of(r: Mapping[str, object], root: str, about: str = "") -> str:
    return (_job_named(str(r["id"]), str(r["short"]), about) if r["elsewhere"] else _job_link(root, str(r["id"]), str(r["short"]), about))


def _line(r: Mapping[str, object], root: str, now: datetime, cores_free: int | None, parts_of: int = 0) -> JobLine:
    """An unfinished job as its row of "Jobs". `parts_of`: into how many parts a shared GPU is divided here."""
    running, submitted, started = r["kind"] == Kind.RUNNING, _at(r["submitted"]), _at(r["started"])  # type: ignore[arg-type]
    asked, used = r["cores"], r.get("cores_now") if running and not r["driving"] else None
    if asked is None:
        cores = Figure()
    elif used is not None and asked:
        average, top = r["cores_used"], r["cores_peak"]
        cores = Figure(f"{used:.1f} of {asked}", used / asked, warns=False,  # type: ignore[operator]
                       title=_others(average="" if average is None else f"{average:.1f}", peak="" if top is None else f"{top:.1f}"))
    else:
        cores = Figure(f"{asked} asked")
    mb, held = r["memory_mb"], r.get("mem_used") if running and not r["driving"] else None
    if mb is None:
        memory = Figure()
    elif held is not None and mb:
        whole = mb * 1024**2  # type: ignore[operator]  # slurm's "MB" is 2^20 bytes
        average, top = r["mem_avg"], r["mem_peak"]
        memory = Figure(_of(held, whole), held / whole,  # type: ignore[arg-type, operator]
                        title=_others(average=_size(average) if average else "", peak=_size(top) if top else ""))  # type: ignore[arg-type]
    else:
        memory = Figure(f"{_asked_memory(mb)} asked")  # type: ignore[arg-type]
    what, job_class = str(r["description"]), str(r["class"])
    kind, label = str(r["kind"]), str(r["state_label"])
    badge = _badge_word(r)
    where, title = _where(r, root, cores_free)
    waited = None if running or started else max(0, int((now - submitted).total_seconds())) if submitted else None
    took = r["elapsed_s"] if started else None
    said = (esc(_duration(took)) if running else str(esc(r["paused_words"])) if kind == Kind.PAUSED else _why_plainly(r))  # type: ignore[arg-type]
    # the same words as on the row, then what slurm says
    why = "" if running else "; ".join(filter(None, (str(esc(r["paused_words"])) if kind == Kind.PAUSED else _why_waits(r, root), esc(title.replace("\n", "; ")))))
    parts = f"{r['parts']} of {parts_of} parts of a GPU" if r["parts"] and parts_of else ""
    return JobLine(str(r["id"]), _name_of(r, root, _about(what, job_class)), kind, badge, str(r["project"]), str(r["user"]), str(r["runs_on"]), where, submitted, started,
                   took, cores, memory, str(r["short"]), _whole(str(r["machine"])), "" if r["elsewhere"] else f"{root}job/{r['id']}", said,  # type: ignore[arg-type]
                   (*((("Why", why),) if why else ()), *_pressed(what, job_class)), str(r["level"]), "" if badge == label else label, parts, title, waited=waited)


def _finished_line(r: jobs_view.HistoryRow, backend: Backend, root: str, told: Told, titles: Mapping[str, str]) -> JobLine:
    """A job of this slurm that is over, as its row of "Last finished"."""
    kind, label = _result(r.state)
    record = backend.record(r.job_id, user=r.user) or {}
    outside, asked = jobs_view.ran_outside(record), placed.asked_by(record)
    there = bool(outside)
    shards = int(str(record.get("shards") or 0))
    cores = memory = Figure()
    if asked and (there or not r.start):  # slurm's figures are those of the job here that drove the machine, or waited for one
        cores, memory = Figure(f"{asked.cpus} asked"), Figure(f"{_asked_memory(asked.mem_mb)} asked")
    elif not there:
        if r.cpus is not None:
            used = r.cpu_s / r.elapsed_s if r.start and r.cpu_s is not None and r.elapsed_s else None
            cores = Figure(f"{r.cpus} asked") if used is None or not r.cpus else Figure(f"{used:.1f} of {r.cpus}", used / r.cpus, warns=False)
        if r.req_mem_bytes:
            peak = jobs_view.peak_memory(record) or r.max_rss_bytes
            memory = (Figure(_of(peak, r.req_mem_bytes), peak / r.req_mem_bytes,
                             title=_others(average=_size(r.avg_rss_bytes) if r.avg_rss_bytes else "")) if r.start and peak
                      else Figure(f"{_size(r.req_mem_bytes)} asked"))
    about = _about(told.what, str(record.get("job_class") or _class_of(r.name)))
    return JobLine(r.job_id, _job_link(root, r.job_id, _short(r.name), about), kind, label, r.project, r.user,
                   _runs_on(asked.gpus, _parts_there(asked.shards, outside, backend.site()) if there else asked.shards) if asked else _driven_on(record, backend.site()) if there else _runs_on(r.gpus, shards),
                   _whole(_place(r.node, told.outside, titles)) if r.node else "—", r.start, r.end, r.elapsed_s if r.start else None,
                   cores, memory, _short(r.name), _whole(_place(r.node, told.outside, titles)) if r.node else "", f"{root}job/{r.job_id}", _ended_words(r.end, backend.now()),
                   _pressed(told.what, str(record.get("job_class") or _class_of(r.name))), r.level, exit_words=_exit_words(r.exit_code) if kind != Kind.CANCELLED else "")


def _ended_words(ended: datetime | None, now: datetime) -> str:
    return f"at {_short_clock(ended, now)}" if ended else ""


def _elsewhere_line(name: str, job: sites_view.Job, titles: Mapping[str, str], user: str, now: datetime) -> JobLine:
    """A job of `user`'s at another slurm that is over, as its row of "Last finished"; it has no page here."""
    gone = job.state == sites_view.GONE
    kind, label = (Kind.OTHER, "Ended") if gone else _result(job.state)
    started, ended = _at(job.started), _at(job.ended)
    took = job.elapsed_s or (job.ended - job.started if job.ended and job.started else 0)
    cores = Figure(f"{job.cpus} asked") if job.cpus else Figure()  # of one cancelled in the line there it is not told
    return JobLine(job.job, _job_named(job.job, _short(job.name), _about(job.what, _class_of(job.name))), kind, label,
                   jobs_view.project_of(job.name), user, _runs_on(job.gpus, job.shards), _whole(titles.get(name, name)), started, ended,
                   int(took) if took else None, cores, Figure(), _short(job.name), _whole(titles.get(name, name)), said=_ended_words(ended, now),
                   about=_pressed(job.what, _class_of(job.name)), badge_title="how is not known" if gone else "")


def _figure_cell(css: str, label: str, figure: Figure) -> str:
    bar = "" if figure.share is None else _bar(figure.share, warns=figure.warns)
    title = f' title="{esc(figure.title)}"' if figure.title else ""
    return f'<td class="num res {css}" data-k="{label}"{title}>{bar}<span class="num">{esc(figure.words)}</span></td>'


def _job_row(line: JobLine, now: datetime, labels: Mapping[str, str], *, place: bool = True) -> str:
    """A row of either table, its cells in the order of QUEUE_COLUMNS; `labels`: its headings, by their key; `place`: with its machine."""
    def moment(css: str, key: str, at: datetime | None) -> str:
        full = f' title="{esc(_clock(at, now))}"' if at else ""
        return f'<td class="num {css}" data-k="{labels[key].lower()}"{full}>{esc(_short_clock(at, now))}</td>'

    def hover(text: str) -> str:
        return f' title="{esc(text)}"' if text else ""

    code = f'<div class="exit-bad small">{esc(line.exit_words)}</div>' if line.exit_words else ""
    why = f'<div class="{_bad(line.cause)} small"{hover(line.log_says)}>{_wraps(line.cause)}</div>' if line.cause else ""
    why += f'<div class="why">{line.again_html}</div>' if line.again_html else ""
    level = f'<td class="level">{_priority(line.level)}</td>' if not line.sent_html else ""  # History has no such column
    where = f'<td class="where"{hover(line.where_title)}>{line.where_html}</td>' if place else ""
    times = (moment("started", "started", line.second) + f'<td class="num took">{esc(_duration(line.run_for))}</td>' if line.waited is None
             else f'<td class="num waited" colspan="2">queued {esc(_duration(line.waited))}</td>')
    return (f'<tr class="job {line.kind}"><td class="state"{hover(line.badge_title)}>{_badge(line.kind, line.badge)}{code}</td>'
            f'<td class="lead">{line.name_html}{why}</td>{level}<td class="pj">{_project(line.project)}</td>'
            f'<td class="user">{esc(line.user)}</td>'
            f'<td class="runs"{hover(line.runs_title)}>{esc(line.runs_on)}</td>{where}{line.sent_html}'
            f"{moment('queued', 'queued', line.first)}{times}"
            f"{_figure_cell('cores', 'cores', line.cores)}{_figure_cell('memory', 'memory', line.memory)}</tr>")


def _bad(cause: str) -> str:
    """The class of a reason: one that is not known is no alarm."""
    return "muted" if cause.startswith(endings.NOT_KNOWN) else "exit-bad"


def _priority(level: str) -> str:
    """A job's level; the one that goes before the others stands out."""
    return f'<span class="priority {esc(level)}" title="{esc(LEVEL_HELP[level])}">{esc(level.capitalize())}</span>' if level in LEVEL_HELP else "—"


#: The key of the cards of a job that is over and stands under its machine, as an unfinished one ("job") does.
UNDER_ITS_MACHINE = "there"


def _job_card(line: JobLine, now: datetime, labels: Mapping[str, str], key: str = "job") -> str:
    """A job on a phone: its name, its state and its project, and on a press everything a row of the wide table tells."""
    def when(moment: datetime | None) -> str:
        return esc(_short_clock(moment, now)) if moment else ""

    comma = "" if line.kind != Kind.PAUSED or line.said.startswith("by ") else ","
    place = f" · {line.place_html}" if key not in {"job", UNDER_ITS_MACHINE} and line.place_html else ""
    exit_words = f', <span class="{_bad(line.cause)}">{_wraps(line.cause or line.exit_words)}</span>' if line.cause or line.exit_words else ""
    exit_words += f", {esc(line.again)}" if line.again else ""
    facts = (("Number", f"#{esc(line.job)}"), ("User", esc(line.user)), ("Runs on", esc(line.runs_title or line.runs_on)), ("Machine", line.place_html),
             (labels["queued"], when(line.first)), (labels["started"], when(line.second)), (labels["running"], esc(_duration(line.run_for)) if line.run_for is not None else ""),
             *((name, esc(figure.words) + (f" ({esc(figure.title)})" if figure.title else "")) for name, figure in (("Cores", line.cores), ("Memory", line.memory))),
             *line.about, ("Ended with", esc(line.exit_words) if key != "over" else ""), ("How", esc(line.badge_title)))
    wide = {label for label, _value in line.about}  # sentences: they take the whole width
    told = "".join(f'<dt class="long">{esc(label)}</dt><dd class="long">{value}</dd>' if label in wide else f"<dt>{esc(label)}</dt><dd>{value}</dd>" for label, value in facts if value)
    link = f'<p><a class="go-to" href="{esc(line.page)}">Log{", pause, cancel" if line.kind in {k for k, _title in PARTS} else " and details"} →</a></p>' if line.page else ""
    level = f'<span class="priority {esc(line.level)}"><span class="sr-only">Priority </span>{esc(line.level.capitalize())}</span>' if line.level in LEVEL_HELP else "<span></span>"
    return (f'<details class="jcard {line.kind}" data-key="{key}-{esc(line.job)}"><summary><span><b>{_wraps(line.short)}</b>'
            f'<small><i>{esc(line.badge)}</i>{comma} {line.said}{exit_words}<br>{esc(line.project)}{place}</small></span>{level}</summary><dl class="facts">{told}</dl>{link}</details>')


def _sections(lines: Sequence[Line], rows: Sequence[Mapping[str, object]], root: str, now: datetime, cores_free: int | None, parts_of: int) -> str:
    """A phone's list of the jobs in `rows`, a section a machine: what runs, what is paused, the first few that are queued."""
    labels = {c.key: c.label for c in QUEUE_COLUMNS}
    found = []
    places: list[tuple[str, str, str, Line | None]] = [(x.line, x.title, x.anchor, x) for x in lines]
    for name, title, anchor, line in [*places, (NO_MACHINE_YET, NO_MACHINE_YET, NOWHERE_ANCHOR, None)]:
        mine = [r for r in rows if r["line"] == name]
        if not mine and not (line and line.silent):
            continue
        cards = {kind: [_job_card(_line(r, root, now, cores_free, parts_of), now, labels) for r in mine if r["kind"] == kind] for kind, _title in PARTS}
        counts = " · ".join(f"{len(cards[kind])} {word.lower()}" for kind, word in PARTS if cards[kind]) or "no job of ours that we know of"
        silent = f" · {esc(_silence(line)[0])}" if line and line.silent else ""
        queued = cards[Kind.WAITING]
        sight = len(queued) if len(queued) <= QUEUED_IN_SIGHT + 1 else QUEUED_IN_SIGHT  # one more is no shorter than the line that hides it
        more = (f'<details class="more-jobs" data-key="more-{anchor}"><summary><span class="more-of">Show {len(queued) - sight} more queued</span><span class="fewer">Show fewer</span></summary>{"".join(queued[sight:])}</details>'
                if queued[sight:] else "")
        about = (f'<details class="tap" data-key="about-{anchor}"><summary><span>About this machine</span></summary>{_about_machine(line, root)}</details>' if line
                 else '<p class="meta">Each starts on the first machine that can take it.</p>')
        head = '<div class="jcols" aria-hidden="true"><span>Job, state and project</span><span>Priority</span></div>' if mine and not found else ""
        found.append(f'<section class="card msec" id="{anchor}"><h3>{esc(title)}</h3><p class="meta">{counts}{silent}</p>{about}{head}'
                     f'{"".join([*cards[Kind.RUNNING], *cards[Kind.PAUSED], *queued[:sight]])}{more}</section>')
    return "".join(found)


def _queue_table(rows: list[dict[str, object]], root: str, now: datetime, query: Mapping[str, list[str]] | None = None,
                 every: int | None = None, cores_free: int | None = None, lines: Sequence[Line] = (), parts_of: int = 0) -> str:
    """The queue's table of `rows` (already filtered and ordered) in three parts, and a phone's own list of them; `every`: how many jobs there are in all."""
    if not rows:
        return (_no_match("No jobs match", query or {}, root) if every
                else '<div class="empty"><strong>Nothing queued</strong>A job submitted with slurm/submit.py appears here.</div>')
    labels = {c.key: c.label for c in QUEUE_COLUMNS}
    parts = []
    for kind, title in PARTS:
        mine = [r for r in rows if r["kind"] == kind]
        if not mine:
            continue
        body = "".join(_job_row(_line(r, root, now, cores_free, parts_of), now, labels) for r in mine)
        parts.append(f'<tbody id="jobs-{kind}"><tr class="part {kind}"><th colspan="{len(QUEUE_COLUMNS)}" scope="rowgroup">'
                     f'{title} <span class="meta">{len(mine)}</span></th></tr>{body}</tbody>')
    return (f'<div class="table-wrap wide-only"><table class="jobs">{QUEUE_VIEW.head(query, root)}{"".join(parts)}</table></div>'
            f'<div class="phone-only">{_sections(lines, rows, root, now, cores_free, parts_of)}</div>')


def _no_match(words: str, query: Mapping[str, list[str]], root: str) -> str:
    return (f'<div class="empty"><strong>{words}</strong>Clear a filter or the search. {QUEUE_VIEW.clear(query, root)}</div>')


def _filters(words: list[str], key: str, form: str, clear: str, unset: str = "Filters and search") -> str:
    """The search and the filters (`form`) behind one button that says what is set (`words`), with the link that clears them beside it."""
    return f'<details class="filters{" set" if words else ""}" data-key="{key}"><summary>{esc(", ".join(words) or unset)}</summary>{form}</details>{clear}'


Ended = jobs_view.HistoryRow | tuple[str, sites_view.Job]  # a job that is over: of this slurm, or (machine, job) of another


def _ended(finished: Sequence[jobs_view.HistoryRow], there: Sequence[tuple[str, sites_view.Job]]) -> list[Ended]:
    """The jobs that ended, the newest first, wherever they ran."""
    # a job that left the queue there unseen by its accounting has no end: it was sent within the day, so it ended within it
    ended: list[tuple[float, Ended]] = [(r.end.timestamp(), r) for r in finished if r.end]
    ended += [(job.ended or job.submitted, (name, job)) for name, job in there]
    return [item for _at_, item in sorted(ended, key=lambda pair: pair[0], reverse=True)]


def _ended_row(item: Ended, backend: Backend, titles: Mapping[str, str], recorded: Callable[[jobs_view.HistoryRow], Told] | None) -> dict[str, object]:
    """A job that is over as the search and the filters read a row. `recorded` (`_told`, made once for a page, since it reads the site
    file) adds what only the job's own record says, its description and the machine outside this slurm that it ran on."""
    if isinstance(item, jobs_view.HistoryRow):
        told = recorded(item) if recorded else Told()
        job_id, name, user, node, project = item.job_id, item.name, item.user, item.node, item.project
        kind, label, level = *_result(item.state), item.level
        place, what, group = _place(node, told.outside, titles) if node else "", told.what, Group.SERVICES if told.outside else Group.OURS
    else:
        machine, job = item
        job_id, name, user, node, project = job.job, job.name, backend.viewer(), job.node, jobs_view.project_of(job.name)
        kind, label, level = *((Kind.OTHER, "Ended") if job.state == sites_view.GONE else _result(job.state)), ""
        place, what, group = titles.get(machine, machine), job.what, Group.SLURMS
    return {"id": job_id, "group": group, "name": name, "user": user, "node": node, "project": project, "kind": kind, "state_label": label,
            "place": place, "machine": place, "line_title": place, "cause": "", "description": what, "level": level, "class": _class_of(name), "item": item}


def _finished_labels() -> dict[str, str]:
    """The headings of a list of jobs that are over, by the queue's keys."""
    return {c.key: FINISHED_HEADS.get(c.key, c.label) for c in QUEUE_COLUMNS}


def _ended_line(item: Ended, backend: Backend, root: str, now: datetime, titles: Mapping[str, str], recorded: Callable[[jobs_view.HistoryRow], Told]) -> JobLine:
    """A job that is over as a row of any list."""
    return (_finished_line(item, backend, root, recorded(item), titles) if isinstance(item, jobs_view.HistoryRow)
            else _elsewhere_line(*item, titles, backend.viewer(), now))


def _last_finished(ended: Sequence[dict[str, object]], backend: Backend, root: str, now: datetime,
                   query: Mapping[str, list[str]], day: str, *, silent: bool = False) -> str:
    """The last few of the jobs in `ended` (newest first) that the search and the filters keep; `day`: how many ended in the last 24 hours;
    `silent`: slurm did not say which."""
    every = f'<a href="{root}{Tab.HISTORY}">All history →</a>'
    head = f'<div class="card-head wide-only"><h2 id="h-recent">Last finished <span class="meta">{day}</span></h2><span class="meta">{every}</span></div>'
    titles = _titles(backend.pool_site() or backend.site())
    recorded = _told(backend)
    lines = [_ended_line(r["item"], backend, root, now, titles, recorded) for r in QUEUE_VIEW.kept(list(ended), query)[:RECENT_ROWS]]
    labels = _finished_labels()
    if lines:
        table = _head(*((labels[c.key], c.css) for c in QUEUE_COLUMNS))
        rows = "".join(_job_row(line, now, labels) for line in lines)
        wide = f'<div class="table-wrap wide-only"><table class="jobs done">{table}<tbody>{rows}</tbody></table></div>'
        cards = "".join(_job_card(line, now, labels, "over") for line in lines[:RECENT_ON_A_PHONE])
    else:
        cards = _no_match("No finished job matches", query, root) if ended else f'<div class="empty">{NO_RECORDS if silent else "No job finished in the last 24 hours."}</div>'
        wide = f'<div class="wide-only">{cards}</div>'
    return (f'{head}{wide}<details class="tap phone-only" data-key="recent"><summary><span>Last finished: {day or "those the filter keeps"}</span></summary>'
            f'{cards}<p>{every.replace("<a ", "<a class=\'go-to\' ")}</p></details>')


def _job_named(job_id: str, short: str, about: str) -> str:
    """The name of a job that has no page here."""
    title = f' title="{esc(about)}"' if about else ""
    return f'<span class="title"{title}>{_wraps(short)}</span> <span class="jobid">#{esc(job_id)}</span>'


def _job_link(root: str, job_id: str, short: str, what: str) -> str:
    """A job's name linked to its page, its description on hover (2026-11-08: shown in full it made every row tall)."""
    title = f' title="{esc(what)}"' if what else ""
    return f'<a class="title" href="{root}job/{esc(job_id)}"{title}>{_wraps(short)}</a> <span class="jobid">#{esc(job_id)}</span>'


@dataclass(frozen=True)
class Told:
    """What a finished job's own record adds to slurm's."""

    what: str = ""  # its description
    outside: str = ""  # the machine its last run drove, when that was not of this slurm


def _told(backend: Backend) -> Callable[[jobs_view.HistoryRow], Told]:
    """From a finished job's record, as the user slurm says ran it; nothing without one."""
    seen_as = _seen_as(backend)

    def told(row: jobs_view.HistoryRow) -> Told:
        key = (row.job_id, row.start, row.end)
        if key not in backend.ran:
            record = backend.record(row.job_id, user=row.user) or {}
            backend.ran[key] = str(record.get("what") or ""), jobs_view.ran_outside(record)
        what, outside = backend.ran[key]
        return Told(what, seen_as(row.user, outside))

    return told


#: The words of the three ends, everywhere on History.
OUTCOMES = {Outcome.FAILED: "Failed", Outcome.WELL: "Completed", Outcome.CANCELLED: "Cancelled"}
OUTCOME_SIGNS = {Outcome.FAILED: "✕", Outcome.WELL: "✓", Outcome.CANCELLED: "⊘"}
HISTORY_ANCHOR = "h-history"
HISTORY_COLUMNS = (
    Column("Result", "state", "result", lambda r: str(r["state_label"]).casefold()),
    Column("Job", "job", "job", lambda r: _short(str(r["name"])).casefold()),
    Column("Project", "pj", "project", lambda r: str(r["project"]).casefold()),
    Column("User", "user", "user", lambda r: str(r["user"]).casefold()),
    Column("Runs on", "runs", "gpus", lambda r: _num(r["item"].gpus if isinstance(r["item"], jobs_view.HistoryRow) else r["item"][1].gpus)),
    Column("Machine", "where", "where", lambda r: str(r["place"]).casefold() or None),
    Column("Queued at", "num sent", "queued", lambda r: r["queued"]),
    Column("Started", "num queued", "started", lambda r: r["started"]),
    Column("Ended", "num started", "ended", lambda r: r["ended"]),
    Column("Run for", "num took", "took", lambda r: _num(r["took"]) if r["started"] else None),
    Column("Cores, average", "res cores", "cores", lambda r: r["cores"]),
    Column("Memory, peak", "res memory", "memory", lambda r: r["memory"]),
)


#: Where a job is counted that ended at no machine: it never had one, or slurm's record of a run names none.
NEVER_STARTED, NO_MACHINE_TOLD = "Never started", "Machine not recorded"


def _ended_at(r: Mapping[str, object]) -> str:
    """The line of History's machines under which a job that is over stands: one that waited at a machine and never began is not of it.
    Of one that left another machine unseen, it is not known whether it began."""
    if not r["started"] and r["outcome"] is not None:
        return NEVER_STARTED
    return str(r["place"]) or NO_MACHINE_TOLD


#: Whether a failed job ended well when it ran again under its name, in the address and in words.
LATER, NOT_SINCE = "completed", "not-completed"
AFTER_IT_FAILED = {LATER: "Later completed", NOT_SINCE: "Not completed since"}
HISTORY_VIEW = TableView(
    HISTORY_COLUMNS,
    (Filter("machine", "Machine", "Every machine", _ended_at),
     Filter("project", "Project", "Every project", lambda r: str(r["project"])),
     Filter("user", "User", "Every user", lambda r: str(r["user"])),
     Filter("result", "Result", "Every result", lambda r: str(r["outcome"] or ""), lambda o: OUTCOMES[Outcome(o)] if o in OUTCOMES else o),
     Filter("cause", "Why it failed", "Any reason", lambda r: str(r["why"])),
     Filter("after", "After it failed", "Either", lambda r: "" if r["outcome"] != Outcome.FAILED else LATER if r.get("later") else NOT_SINCE, lambda v: AFTER_IT_FAILED.get(v, v))),
    lambda r: (r["id"], r["name"], r["project"], r["user"], r["state_label"], r["place"], r["node"], r["description"], r["why"]),
    anchor=HISTORY_ANCHOR,
)


def _history_row(item: Ended, backend: Backend, titles: Mapping[str, str], query: Mapping[str, list[str]], recorded: Callable[[jobs_view.HistoryRow], Told] | None) -> dict[str, object]:
    """`_ended_row` with what History counts and sorts by; why it failed comes later (`_with_reasons`)."""
    row = {**_ended_row(item, backend, titles, recorded), "why": "", "last_line": ""}
    if isinstance(item, jobs_view.HistoryRow):
        return row | {"outcome": endings.outcome(item.state), "queued": _stamp(item.submit), "started": _stamp(item.start), "ended": _stamp(item.end), "took": item.elapsed_s,
                      "cores": item.cpu_s / item.elapsed_s if item.cpu_s is not None and item.elapsed_s else None, "memory": _num(((jobs_view.peak_memory(backend.record(item.job_id, user=item.user) or {}) if HISTORY_VIEW.setting(query, "sort") == "memory" else None) or item.max_rss_bytes))}
    _name, job = item
    return row | {"outcome": None if job.state == sites_view.GONE else endings.outcome(job.state), "queued": job.submitted or None, "started": job.started or None,
                  "ended": job.ended or job.submitted, "took": job.elapsed_s, "cores": None, "memory": None}


def _failure(backend: Backend, row: Mapping[str, object]) -> tuple[str, str]:
    """Why a job failed, in few words, and the line of its log that says so, or the last one when none does."""
    item = row["item"]
    here = isinstance(item, jobs_view.HistoryRow)
    key = (item.job_id, item.start, item.end) if here else (item[0], item[1].job, item[1].ended)  # type: ignore[index]
    if key not in backend.failures:
        if here:
            record = backend.record(item.job_id, user=item.user) or {}
            log = _log_text(backend, item.job_id, str(record.get("log") or ""), item.user)
        else:
            machine, item = item  # type: ignore[misc]
            there = backend.log_there(machine, item)
            if there in {None, jobs_view.NO_LOG}:  # not brought yet, or there is none
                where = "its log is on" if there is None else "no log found on"
                return endings.BY_STATE.get(item.state, f"{endings.NOT_KNOWN}: {where} {row['place']}"), ""
            log = _own_part(str(there), item.job)
        read = log not in {jobs_view.NO_LOG, jobs_view.NO_PERMISSION}
        lost = log.startswith(OVERWRITTEN)
        said = f"{endings.NOT_KNOWN}: its log was overwritten" if lost and item.state not in endings.BY_STATE else endings.cause(item.state, item.exit_code, _why_failed(log) if read else None)
        # the whole of the line the reason is taken from; without one, the last the program itself wrote
        last = (_why_failed(log) or next((line.strip() for line in reversed(log.splitlines()) if line.strip() and not line.startswith("[job]")), "")) if read else ""
        backend.failures[key] = said, last[:LAST_LINE_CHARS]
    return backend.failures[key]


def _with_reasons(rows: list[dict[str, object]], backend: Backend) -> list[dict[str, object]]:
    """The rows, those that failed with why they did."""
    failed = [r for r in rows if r["outcome"] == Outcome.FAILED]
    with ThreadPoolExecutor(LOG_READERS) as readers:
        for r, (why, last) in zip(failed, readers.map(lambda r: _failure(backend, r), failed), strict=True):
            r["why"], r["last_line"] = why, last
    return rows


def _history_lines(rows: Iterable[Mapping[str, object]], backend: Backend, root: str, now: datetime, titles: Mapping[str, str], *, why: bool) -> list[JobLine]:
    """Jobs that are over as rows, with when each was queued; `why`: each says why it failed."""
    lines, recorded = [], _told(backend)
    for r in rows:
        queued, until = _at(r["queued"] or 0), _at(r["started"] or r["ended"] or 0)  # type: ignore[arg-type]
        # how long it waited to start; one that never started, until it ended
        sent = _queued_html(queued, until, now) if queued else '<td class="num sent">—</td>'
        line = _ended_line(r["item"], backend, root, now, titles, recorded)  # type: ignore[arg-type]
        about = (*line.about, ("Priority", esc(line.level.capitalize()) if line.level in LEVEL_HELP else ""), ("Queued", f"{esc(_short_clock(queued, now))}, waited {esc(_duration(max(0, int((until - queued).total_seconds()))))}" if queued and until else ""),
                 ("Its log says", _wraps(r["last_line"]) if r["last_line"] else ""))
        if r["outcome"] == Outcome.CANCELLED and line.kind != Kind.CANCELLED:  # stopped by a program: one word for one thing, how on a press
            line = replace(line, kind=Kind.CANCELLED, badge=OUTCOMES[Outcome.CANCELLED], badge_title=line.badge)
        if later := r.get("later"):
            again = f"later completed, {_short_clock(_at(later['ended']), now)}"
            link = f' <a href="{root}job/{esc(later["id"])}">#{esc(later["id"])}</a>' if isinstance(later["item"], jobs_view.HistoryRow) else ""
            about, line = (*about, ("Run again", f"{esc(again)}{link}")), replace(line, again=again, again_html=f"{esc(again)}{link}")
        if not why:  # it stands under its reason: the code would say no more
            about, line = (*about, ("Ended with", esc(line.exit_words))), replace(line, exit_words="")
        lines.append(replace(line, level="", sent_html=sent, cause=str(r["why"]) if why else "", log_says=str(r["last_line"]), about=about))
    return lines


def _ends_in_words(rows: Iterable[Mapping[str, object]]) -> str:
    """How the jobs of a machine or of a day ended: "18 failed · 129 completed · 68 cancelled"."""
    rows = list(rows)
    ended = Counter(r["outcome"] for r in rows)
    return " · ".join(filter(None, (*(f"{ended[o]:,} {words.lower()}" for o, words in OUTCOMES.items() if ended[o]), _untold(rows))))


def _days(rows: Iterable[dict[str, object]]) -> dict[date, list[dict[str, object]]]:
    """These jobs by the day they ended, in the order they come."""
    days: dict[date, list[dict[str, object]]] = defaultdict(list)
    for r in rows:
        days[_day_of(r)].append(r)
    return days


@dataclass(frozen=True)
class Part:
    """Jobs of a list that stand together, the newest first: those of a machine, those of a day, or, without a title, all."""

    rows: Sequence[dict[str, object]]
    title: str = ""
    told: str = ""  # how they ended, beside the title
    anchor: str = ""  # of a machine's section on a phone
    all_at: str = ""  # a machine's: the address of its whole list, of which only the newest are drawn here


def _history_list(parts: Sequence[Part], backend: Backend, root: str, now: datetime, titles: Mapping[str, str],
                  query: Mapping[str, list[str]] | None = None, *, why: bool = True, key: str = "past") -> str:
    """The jobs as every list of them is drawn: a table, and cards on a phone. `query`: with it, the headings sort the page's own list."""
    labels, wide, cards = _finished_labels(), "", ""
    by_machine = any(part.all_at for part in parts)
    view = replace(HISTORY_VIEW, columns=tuple(c for c in HISTORY_COLUMNS if c.key != "where")) if by_machine else HISTORY_VIEW
    for part in parts:
        def rest(shown: int, part: Part = part) -> str:
            return f'<a class="go-to" href="{esc(part.all_at)}">All {len(part.rows):,} jobs →</a>' if len(part.rows) > shown else ""

        lines = _history_lines(part.rows[:OF_A_MACHINE] if by_machine else part.rows, backend, root, now, titles, why=why)
        rows = "".join(_job_row(line, now, labels, place=not by_machine) for line in lines)
        head = f'<tr class="part"><th colspan="{len(view.columns)}" scope="rowgroup">{esc(part.title)} <span class="meta">{part.told}</span></th></tr>' if part.title else ""
        more = f'<tr class="rest"><td colspan="{len(view.columns)}">{link}</td></tr>' if by_machine and (link := rest(OF_A_MACHINE)) else ""
        wide += f"<tbody>{head}{rows}{more}</tbody>"
        if by_machine:
            drawn = "".join(_job_card(line, now, labels, UNDER_ITS_MACHINE) for line in lines[:OF_A_MACHINE_ON_A_PHONE])
            more = f"<p>{link}</p>" if (link := rest(OF_A_MACHINE_ON_A_PHONE)) else ""
            cards += f'<section class="card msec" id="{part.anchor}"><h3>{esc(part.title)}</h3><p class="meta">{part.told}</p>{drawn}{more}</section>'
        else:
            cards += (f'<h3 class="day">{esc(part.title)} <span class="meta">{part.told}</span></h3>' if part.title else "") + "".join(_job_card(line, now, labels, key) for line in lines)
    table_head = view.head(query, f"{root}{Tab.HISTORY}")
    return (f'<div class="table-wrap wide-only"><table class="jobs history{" by-machine" if by_machine else ""}">{table_head}{wide}</table></div><div class="phone-only">{cards}</div>')


def _day_of(r: Mapping[str, object]) -> date:
    return datetime.fromtimestamp(float(r["ended"])).date()  # type: ignore[arg-type]  # noqa: DTZ006 - days as the user and slurm count them


def _is_finished(row: jobs_view.HistoryRow) -> bool:
    return row.end is not None and _result(row.state)[0] not in {Kind.RUNNING, Kind.WAITING}


def _github_offer(backend: Backend, environ: Mapping[str, object]) -> str:
    """One line for a person signed in by password whose GitHub account is registered too, until they have used it once
    (D63). The portal's Apache sets both headers after the sign-in and removes any a browser sends."""
    login = environ.get(_environ_key(site_config.GITHUB_OFFER_HEADER))
    if not login or backend.used_github():
        return ""
    return (f'<p class="notice" id="github-offer">Next time you can sign in with GitHub instead, as <strong>{esc(login)}</strong>. '
            f'<a href="{SIGN_OUT_PATH}">Sign out and try it now</a>. Your password still works.</p>')


def _environ_key(header: str) -> str:
    """WSGI's name for a request header (PEP 3333)."""
    return "HTTP_" + header.upper().replace("-", "_")


def _restart_near(backend: Backend) -> bool:
    """Whether the waiting restart is close, running or failed: told at the top, not below the jobs."""
    site = backend.site()
    if site is None or site.maintenance is None:
        return False
    now = backend.now().timestamp()
    status = MaintenanceStatus.parse(backend.maintenance_status(site.maintenance.status_file), now)
    if status is None:
        return False
    near = status.planned_at is not None and status.planned_at - now <= RESTART_NEAR.total_seconds()
    return near or status.state in (MaintenanceState.RUNNING, MaintenanceState.FAILED)


def index_page(backend: Backend, root: str = "", query: Mapping[str, list[str]] | None = None, offer: str = "") -> str:
    query = query or {}
    now = backend.now()
    here = _queue_rows(backend, backend.events(None))
    there = _our_jobs_elsewhere(backend)
    rows = [*here] + _elsewhere_rows(there, _titles(backend.pool_site() or backend.site()), now, backend.viewer())
    day_ago = now - timedelta(days=1)
    records = backend.history(day_ago.strftime(usage.SLURM_TIME), None, None, None, None)
    recent = sorted(
        (r for r in records or () if _is_finished(r) and r.end and r.end >= day_ago),
        key=lambda r: r.end or now,
        reverse=True,
    )
    # one the accounting there never told of has no end: sent within the day, it ended within it
    over = [(name, job) for name, job in there if job.over and (job.ended or job.submitted) >= day_ago.timestamp()]
    titles = _titles(backend.pool_site() or backend.site())
    queued = {str(r["id"]) for r in here}  # one that ended since the queue was read is told of once; the next refresh has it as finished
    recorded = _told(backend) if any(QUEUE_VIEW.setting(query, key) for key in ("q", "machine")) else None  # those look in it
    ended = [_ended_row(item, backend, titles, recorded) for item in _ended([r for r in recent if r.job_id not in queued], over)]
    per_node = backend.node_capacity() or []
    if backend.pool() is None:  # one machine, whatever slurm calls it
        rows = [r if r["outside"] or r["line"] == NO_MACHINE_YET else {**r, "line": THIS_MACHINE} for r in rows]
    lines = _machine_lines(backend, per_node, here, rows, root)
    called = {x.line: x.title for x in lines}
    rows = [{**r, "line_title": called.get(str(r["line"]), NO_MACHINE_YET)} for r in rows]
    shown, totals = QUEUE_VIEW.rows(rows, query), Totals.of(rows)
    parts_of = max((int(n.get("shards") or 0) // max(1, int(n["gpus"])) for n in per_node), default=0)
    cores_free = max((int(n["cpus"]) - int(n["cpus_used"]) for n in per_node), default=None)
    keeper = backend.keeper()
    blockers = [str(b) for b in keeper.get("blockers") or [] if b] if isinstance(keeper.get("blockers"), list) else []
    held = bool(blockers) and not any(r["kind"] == Kind.RUNNING and (r["gpus"] or r["shards"]) and not r["outside"] for r in rows)
    outside_slurm = [f"In use outside slurm by {', '.join(blockers)}; the next job starts when it is released."] if held else []
    maintenance, near = _maintenance_card(backend), _restart_near(backend)
    body = _template("index.html").substitute(
        updated=now.strftime("%H:%M:%S"),
        offer=offer,
        maintenance=maintenance if near else "",
        now=_alert_line("GPU in use outside the queue", outside_slurm) + _machine_alerts(lines) + _alert_line(OPEN_ELSEWHERE, _elsewhere_open(backend))
        + _alert_line("Idle while jobs wait", agent.idle_summary(backend.idle())),
        machines=_board(lines, totals, rows, root) + _machines(lines, totals, root),
        part_time='<div id="part-time-result" class="notice" role="status"></div>' if any(x.under_html and x.group == Group.OURS for x in lines) else "",
        queue_head=_card_head("h-queue", "Jobs", len(shown), len(rows)),
        queue_tools=_filters(QUEUE_VIEW.set_words(query), "queue-filters", QUEUE_VIEW.form(rows + ended, query, root, "Queue search and filters"),
                             QUEUE_VIEW.clear(query, root)),
        queue=_queue_table(shown, root, now, query, len(rows), cores_free, lines, parts_of),
        recent=_last_finished(ended, backend, root, now, query, "" if QUEUE_VIEW.set_words(query) else _day_words([r.state for r in recent] + [job.state for _name, job in over]) if records is not None else NO_RECORDS, silent=records is None),
        later="" if near else maintenance,
        levels=_levels_note(backend),
    )
    return _page(backend, "Queue", body, root=root, tab=Tab.QUEUE)


# --- job page --------------------------------------------------------------------------------------------------------


def _node_lines(node: jobs_view.ChainNode, up: bool, root: str, lookup: Callable[[str], jobs_view.HistoryRow | None]) -> str:
    links = node.before if up else node.after
    name, state = node.name, node.state
    if not name or not state:  # a job no longer queued: slurm's accounting still knows its name and result
        row = lookup(node.job_id)
        name, state = name or (row.name if row else ""), state or (row.state if row else "")
    kind, label = _result(state) if state else (Kind.OTHER, "unknown")
    inner = "".join(_node_lines(child, up, root, lookup) for child in links)
    return (
        f'<li><a href="{root}job/{esc(node.job_id)}">{esc(_short(name) or "job " + node.job_id)}</a> '
        f'<span class="jobid">#{esc(node.job_id)}</span> {_badge(kind, label)}{f"<ul>{inner}</ul>" if inner else ""}</li>'
    )


def _chain_html(node: jobs_view.ChainNode, root: str, lookup: Callable[[str], jobs_view.HistoryRow | None]) -> str:
    if not node.before and not node.after:
        return '<p class="muted">Runs on its own: it waits for no job, and no job waits for it.</p>'
    parts = []
    if node.before:
        parts.append("<h3>Starts after</h3><ul>" + "".join(_node_lines(c, True, root, lookup) for c in node.before) + "</ul>")
    if node.after:
        parts.append("<h3>Then starts</h3><ul>" + "".join(_node_lines(c, False, root, lookup) for c in node.after) + "</ul>")
    return "".join(parts)


def _bar(fraction: float | None, fill: str = "fill", *, warns: bool = True, other: float | None = None, mark: float | None = None) -> str:
    """A bar filled by `fraction`; `other` is a second part after it, `mark` a thin line at a figure that is no part."""
    if fraction is None:
        return ""
    width = max(0.0, min(1.0, fraction)) * 100
    warn = " warn" if warns and fraction > METER_WARN else ""
    more = ""
    if other:
        more += f'<rect class="other" x="{width:.1f}" width="{max(0.0, min(100 - width, other * 100)):.1f}" height="8"/>'
    if mark is not None:
        more += f'<rect class="mark" x="{max(0.0, min(99.0, mark * 100 - 0.5)):.1f}" width="1" height="8"/>'
    return (
        '<svg viewBox="0 0 100 8" preserveAspectRatio="none" aria-hidden="true">'
        f'<rect class="track" width="100" height="8"/><rect class="{fill}{warn}" width="{width:.1f}" height="8"/>{more}</svg>'
    )


def _note(note: str) -> str:
    return f'<div class="note">{esc(note)}</div>' if note else ""


def _meter(label: str, value: str, fraction: float | None, note: str = "") -> str:
    return (
        f'<div class="meter"><div class="meter-row"><span class="k">{esc(label)}</span><span class="num">{esc(value)}</span></div>'
        f"{_bar(fraction)}{_note(note)}</div>"
    )


def _resources_html(
    eff: jobs_view.Efficiency, live: Mapping[str, int], kind: str, asked_mb: int | None = None, node_mb: int | None = None
) -> str:
    """A running job's live memory, against what it reserved (`node_mb`: the node's whole memory, for a job that asked
    for all of it); a finished job's peaks against what it asked."""
    if kind in {Kind.WAITING, Kind.PAUSED} and eff.peak_gpu_mib is None and eff.peak_cpu_mem_bytes is None:
        return '<p class="muted">Not started yet: its memory and CPU use appear here once it runs.</p>'
    gpu_peak = None if eff.peak_gpu_mib is None else eff.peak_gpu_mib * 1024**2
    if kind == Kind.RUNNING:
        # slurm fills in peaks and CPU time when a job ends; while it runs, the agent's samples are what there is
        return "".join([
            _meter("GPU memory in use", _size(live.get("gpu")), None, "sampled every few seconds"),
            _cpu_in_use(live.get("cpu"), node_mb if asked_mb == 0 else asked_mb),
            _meter("Peak GPU memory, earlier runs", _size(gpu_peak), None) if gpu_peak is not None else "",
        ])
    parts = [_meter("Peak GPU memory", _size(gpu_peak), None, "" if gpu_peak is not None else "not recorded for this job")]
    if eff.peak_cpu_mem_bytes is not None and eff.req_mem_bytes:
        share = eff.peak_cpu_mem_bytes / eff.req_mem_bytes
        parts.append(_meter("Peak CPU memory of asked", f"{_size(eff.peak_cpu_mem_bytes)} of {_size(eff.req_mem_bytes)}", share, f"{share:.0%} of the memory it asked for"))
    else:
        parts.append(_meter("Peak CPU memory", _size(eff.peak_cpu_mem_bytes), None))
    if eff.cpu_use is not None:
        parts.append(_meter("CPU time used", f"{eff.cpu_use:.0%}", eff.cpu_use, "of the CPU time its cores could have given"))
    return "".join(parts)


def _cpu_in_use(used: int | None, reserved_mb: int | None) -> str:
    if used is None or not reserved_mb:
        return _meter("CPU memory in use", _size(used), None)
    share = used / (reserved_mb * 1024**2)
    return _meter("CPU memory in use", _of(used, reserved_mb * 1024**2), share, f"{share:.0%} of the memory it reserved")


EVENT_WORDS = {
    gpu_jobs.EventAction.PAUSE: "Paused",
    gpu_jobs.EventAction.RESUME: "Resumed",
    gpu_jobs.EventAction.KILL: "Cancelled",
    gpu_jobs.EventAction.URGENT_HOLD: "Held for urgent work",
    gpu_jobs.EventAction.RELEASE: "Released",
    gpu_jobs.EventAction.FAILED: "Failed",
    gpu_jobs.EventAction.PUSH_BACK: "Pushed back",
    gpu_jobs.EventAction.IDLE: "Idle finding",
    gpu_jobs.EventAction.GAVE_WAY: "Gave way",
    gpu_jobs.EventAction.OVER_ASK: "Over its ask",
    gpu_jobs.EventAction.MEMORY_STOP: "Stopped for memory",
}


#: Two jobs wrote to one file, and the later one began it anew.
OVERWRITTEN = "This log was overwritten by job"


def _log_text(backend: Backend, job_id: str, path: str, user: str | None, *, text: str | None = None,
              errors_only: bool = False) -> str:
    """A job's log as `log_tail` cuts it, from the copy brought back where it ran on a part-time machine."""
    log = backend.log_tail(path) if path else jobs_view.NO_LOG
    if log == jobs_view.NO_LOG and path:
        copied = gpu_jobs.remote_log(job_id, path, user)
        log = backend.log_tail(str(copied)) if copied else log
    return _own_part(log, job_id, text, errors_only=errors_only)


def _own_part(log: str, job_id: str, text: str | None = None, *, errors_only: bool = False) -> str:
    """What a job itself wrote of its log's file."""
    if log in {jobs_view.NO_LOG, jobs_view.NO_PERMISSION}:
        return log
    own, taken_by = jobs_view.own_log(log, job_id)
    return f"{OVERWRITTEN} {taken_by}" if taken_by else jobs_view.kept_lines(own, text, errors_only=errors_only)


def _why_failed(log: str) -> str:
    """The line of a log that says why its job failed: what ends the last traceback, else the last line naming an error."""
    lines = log.splitlines()
    heads = [i for i, line in enumerate(lines) if line.startswith(TRACEBACK_HEAD)]
    if heads:
        for line, after in zip(rest := lines[heads[-1] + 1:], [*rest[1:], ""], strict=False):
            if line and not line[0].isspace():
                return f"{line} {after.strip()}".rstrip() if line.endswith(":") else line  # the reason itself is on the next one
    return next((line.strip() for line in reversed(lines) if WHY_LINE.search(line)), "")


def _gave_way_item(events: Sequence[gpu_jobs.Event], now: datetime) -> tuple[datetime, str] | None:
    """Every time a job gave way, folded into one line of its history once it has done so `FOLD_FROM` times."""
    found = [e for e in events if gpu_jobs.is_agent_notice(e, frozenset({gpu_jobs.EventAction.GAVE_WAY}))]
    times = sum(e.fields.get("how") != gpu_jobs.GaveWay.RESUMED for e in found)
    if times < FOLD_FROM:
        return None
    moments = [datetime.fromtimestamp(e.at / 1e9) for e in found]  # noqa: DTZ006 - local, like slurm's times
    last = max(moments)
    said = _clock(last, now).replace("Today", "today").replace("Yesterday", "yesterday")
    every = "".join(f'<li><span class="when num">{esc(_clock(at, now))}</span><span>{esc(str(e.fields["message"]))}</span></li>'
                    for at, e in sorted(zip(moments, found, strict=True), key=lambda pair: pair[0]))
    return last, (f'<details data-key="gave-way"><summary>Gave way to higher jobs {times} times, last {esc(said)}</summary>'
                  f'<ul class="timeline">{every}</ul></details>')


def _timeline_html(row: jobs_view.HistoryRow | None, events: list[gpu_jobs.Event], now: datetime,
                   handed_in: object = None) -> str:
    """A job's history, oldest first. `handed_in`: when its record says it was first submitted, as an epoch; slurm's own
    submit time is that of the last time it was put back."""
    items: list[tuple[datetime, str]] = []  # (when, what, escaped)
    first = _at(_num(handed_in) or 0)
    put_back = bool(row and row.submit and first and row.submit - first > PUT_BACK_AFTER)
    if first and (put_back or not (row and row.submit)):
        items.append((first, "Submitted"))
    if row and row.submit:
        items.append((row.submit, "Put back in the queue" if put_back else "Submitted"))
    if row and row.start:
        items.append((row.start, "Started"))
    folded = _gave_way_item(events, now)
    if folded:
        items.append(folded)
    ended = row.end if row and row.end and _is_finished(row) else None
    for event in events:
        moment = datetime.fromtimestamp(event.at / 1e9)  # noqa: DTZ006 - local, like slurm's times above
        if event.action == gpu_jobs.EventAction.FAILED and ended and moment >= ended:  # the agent saw the end that is told below
            continue
        if event.action in gpu_jobs.AGENT_NOTICES:  # the agent's findings (D41, D44); anyone else's are ignored
            if gpu_jobs.is_agent_notice(event, gpu_jobs.AGENT_NOTICES) and not (folded and event.action == gpu_jobs.EventAction.GAVE_WAY):
                items.append((moment, esc(f"{EVENT_WORDS[event.action]}: {event.fields['message']}")))
            continue
        words = EVENT_WORDS.get(event.action, event.action.replace("_", " ").capitalize())  # type: ignore[call-overload]
        if event.action == gpu_jobs.EventAction.PUSH_BACK:  # the health check's own record: no person to name
            free_mb = event.fields.get("free_mb")
            free = f"{_size(free_mb * MB)} free" if isinstance(free_mb, int | float) else "memory short"
            items.append((moment, esc(f"{words}: {free} on {event.fields.get('node') or 'its node'}")))
            continue
        if event.action == gpu_jobs.EventAction.PAUSE and isinstance(event.fields.get(gpu_jobs.RUN), dict):  # the newest look stands for all (`slurm_job.park`)
            items.append((moment, "Last looked at its run on the other machine; it keeps no core here between two looks"))
            continue
        end = pauses.PauseEnd.parse(event.fields.get("until")) if event.action == gpu_jobs.EventAction.PAUSE else None
        if end and end.own:  # the job held itself: nobody paused it
            items.append((moment, esc(f"Waits for its next try, {end.text()}: {event.fields.get('reason') or 'no machine was free'}")))
            continue
        ends = f", to start again {end.text()}" if end else ""
        because = (f": {event.fields['message']}" if gpu_jobs.is_agent_notice(event, frozenset({gpu_jobs.EventAction.RELEASE}))
                   else "")
        items.append((moment, esc(f"{words} by {event.actor}{ends}{because}")))
    if row and ended:
        items.append((ended, esc(f"{_result(row.state)[1]} after {_duration(row.elapsed_s)}")))
    if not items:
        return '<p class="muted">Slurm has no times for this job yet.</p>'
    items.sort(key=lambda item: item[0])
    return '<ul class="timeline">' + "".join(
        f'<li><span class="when num">{esc(_clock(moment, now))}</span><span>{what}</span></li>' for moment, what in items
    ) + "</ul>"


def _script_text(path: str) -> str:
    """The job script, read without ever blocking: the record's path may be a FIFO, a link or a device."""
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW)
    except OSError:
        return NOT_SHOWN
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            return NOT_SHOWN
        return os.read(fd, MAX_SCRIPT_BYTES).decode("utf-8", errors="replace")
    except OSError:
        return NOT_SHOWN
    finally:
        os.close(fd)


def _command_text(record: Mapping[str, object]) -> str:
    command = record.get("command")
    text = shlex.join(str(c) for c in command) if isinstance(command, list) else ""
    script = record.get("script")
    if isinstance(script, str):
        text += ("\n\n" if text else "") + _script_text(script)
    return text or "no command recorded"


def _buttons_html(job: QueuedJob, steady: bool, *, runs: bool = False) -> str:
    """`runs`: its run goes on at another machine while the job holds itself."""
    ident = esc(job.job_id)
    paused = job.held and not runs
    pause = (  # a held job is paused already
        "" if paused else
        f'<button type="button" data-action="pause" data-job="{ident}" data-steady="{int(steady)}">Pause</button>'
    )
    resume = f'<button type="button" class="primary" data-action="resume" data-job="{ident}">Resume</button>' if paused else ""
    kill = f'<button type="button" class="danger" data-action="kill" data-job="{ident}">Cancel job</button>'
    return f'<div class="actions" aria-label="Actions on job {ident}"><a class="button" href="#h-log">Log ↓</a>{pause}{resume}{kill}</div>'


def _works_html(job_id: str, queue: list[QueuedJob]) -> str:
    """What a pause can wait for, offered in its dialog: each other queued job's work, and its whole project."""
    works = {pauses.work_of(j.name) for j in queue if j.job_id != job_id}
    return "".join(f'<option value="{esc(w)}">' for w in sorted(works | {w.split(":", 1)[0] for w in works}))


def _placement_line(backend: Backend, job: QueuedJob, record: Mapping[str, object]) -> str:
    """Where a placed job runs and why, as HTML; "" for any other job."""
    site = backend.pool_site() if gpu_jobs.PLACED in record else None
    found = pool_view.placement(machines.Mine(site), job, record) if site else None
    if found is None:
        return ""
    here = job.state in gpu_jobs.ACTIVE_STATES and not job.outside  # it runs: why it waited here is no news
    notes = ("" if here else found.why, f"uses no credit until the owner says so: {found.ask}" if found.ask else "",
             f"waits for its result: {found.paid_why}" if found.paid_why else "")
    return esc(found.where) + "".join(f' <span class="muted small">{_ticks(note)}</span>' for note in notes if note)


def job_page(backend: Backend, job_id: str, root: str = "") -> str | None:
    queue = backend.queue() or []
    by_id = {j.job_id: j for j in queue}
    job = by_id.get(job_id)
    record = backend.record(job_id, user=job.user if job else None) or {}
    row = backend.finished(job_id)
    if job is None and not record and row is None:
        return None
    records = _records(backend, queue)
    records.setdefault(job_id, record)
    viewer = backend.viewer()
    now = backend.now()
    name = job.name if job else str(record.get("name") or (row.name if row else ""))
    project = str(record.get("project") or jobs_view.project_of(name))
    if job is not None:
        events = backend.events(None)
        run = jobs_view.run_there(job, events)
        kind, label = _state_of(job, events, run)
        why = jobs_view.waiting_reason(job, by_id, records, events, _rooms(backend, by_id))
        if kind == Kind.WAITING:
            site, called = backend.site(), _titles(backend.pool_site() or backend.site())
            r = _with_cause({"id": job_id, "kind": kind, "reason": str(job.reason), "waiting": why, "waits_on": [],
                             **_placed_facts(job, record, _stand(job, record, _seen_as(backend)(job.user, job.outside), site, called, viewer), site, None)})
            if r["cause"] in {Cause.GPU, Cause.ROOM}:  # the reason its row gives, then slurm's; the jobs it waits for are named already
                why = "; ".join(filter(None, (_why_waits(r, root), why)))
    elif row is not None:
        (kind, label), why = _result(row.state), ""
    else:
        kind, label, why = Kind.OTHER, "Finished", "slurm no longer has a record of it"
    user = job.user if job else (row.user if row else "")
    asked_mb = jobs_view.requested_mem_mb(job, record)
    # elsewhere, the job's own size: slurm's figures are those of the job here that drove the machine, or waited for one
    asked = placed.asked_by(record)
    driven = _driving(job, record) if job is not None else bool(jobs_view.ran_outside(record))
    shape = asked if asked and (driven or (job is None and row is not None and not row.start)) else None
    if shape:
        asked_mb = shape.mem_mb
    if kind in BAD_RESULTS and (said := _why_failed(_log_text(backend, job_id, str(record.get("log") or ""), user or None))):
        why_failed = f'<span class="oneline small" title="{esc(said)}">{_wraps(said)}</span>'
    else:
        why_failed = ""
    drove = job.outside if job is not None else jobs_view.ran_outside(record)
    parts = _parts_there(shape.shards if shape else int(str(record.get("shards") or 0)), drove, backend.site())
    gpus = shape.gpus if shape else record.get("gpus") or (job.gpus if job else row.gpus if row else 0)
    facts = [
        ("State", _badge(kind, label) + (f' <span class="muted small">{esc(_why(why))}</span>' if why else "") + why_failed),
        ("Project", _project(project)),
        ("Description", _wraps(str(record.get("what") or "—"))),
        ("Class", _class_pill(record.get("job_class") or (job.partition if job else row.partition if row else ""))),
        ("User", esc(user or "—")),
        ("Priority", _level_pill(job.level if job else row.level if row else "")),
        # where the size is the job's own, the partition in slurm is that of its small driver here
        *([] if shape else [("Partition", esc((job.partition if job else row.partition if row else "") or "—"))]),
        ("GPUs", esc(_runs_on(0, parts) if parts else gpus or "—")),
        # a job slurm still holds: its live request; a finished one: what accounting says it was given (an
        # `scontrol update` after submission never reaches the record, D48)
        ("Memory asked", esc(_asked_memory(shape.mem_mb) if shape else _size(row.req_mem_bytes) if job is None and row and row.req_mem_bytes
                             else _asked_memory(asked_mb) if asked_mb is not None else _size(row.req_mem_bytes) if row else "—")),
    ]
    outside = _seen_as(backend)(user, drove)
    if job is not None and (line := _placement_line(backend, job, record)):
        facts.insert(1, ("Runs on", line))
    elif node := (job.node if job is not None else row.node if row else ""):
        kinds = f", {had}" if outside and (had := _had_there(record, drove, job_id)) else ""
        facts.insert(1, ("Runs on" if job is not None else "Ran on", esc(_place(node, outside, _titles(backend.pool_site() or backend.site())) + kinds)))
    if free := usage.kept_by_choice(record):
        facts.insert(2, ("Kept here by choice", esc(f"free then: {', '.join(free)}")))
    site = backend.site()
    if job is not None and site is not None and (pauses_note := jobs_view.pauses_for(job, site)):
        facts.insert(1, ("Gives way", esc(pauses_note)))
    if name and name != _short(name):
        facts.append(("Slurm name", f'<span class="mono">{_wraps(name)}</span>'))
    facts.append(("Checked before queuing", _wraps(_checked(record.get("check")))))
    if row and _exit_words(row.exit_code) and kind != Kind.CANCELLED:
        facts.insert(1, ("Ended with", f'<span class="exit-bad">{esc(_exit_words(row.exit_code))}</span>'))
    jobstats = (
        # From the Jobstats README's example of its OOD helper at /pun/sys/jobstats/<jobid>.
        f'<a class="meta" href="{root.rstrip("/").rpartition("/")[0]}/jobstats/{esc(job_id)}">Jobstats report →</a>' if backend.metrics_on() else ""
    )
    buttons = f'<p class="muted small">{esc(CANNOT_ACT)}</p>' if job is not None else ""
    if job is not None and jobs_view.can_act(job, viewer, backend.is_admin(viewer)):
        # only a started steady job loses its run to a pause (pause.py)
        buttons = _buttons_html(job, job.restarts and (not run.stays if run else job.state != gpu_jobs.State.PENDING), runs=run is not None)
    running = kind == Kind.RUNNING
    body = _template("job.html").substitute(
        job_id=esc(job_id),
        title=_wraps(_short(name) or f"Job {job_id}"),
        subtitle=f"Job #{esc(job_id)} · {esc(user or 'unknown user')}",
        facts="".join(f"<dt>{esc(k)}</dt><dd>{v}</dd>" for k, v in facts),
        jobstats=jobstats,
        # what a driver of another machine used says nothing of the work
        resources='<p class="muted">It works on another machine: what it uses there is not measured here.</p>' if shape and driven
        else _resources_html(
            backend.efficiency(job_id, record=record), backend.live_memory(job_id) if running else {}, kind, asked_mb,
            backend.capacity().get("mem_mb", 0) if running and asked_mb == 0 else None,
        ),
        timeline=_timeline_html(row, backend.events(job_id), now, record.get("submitted_at")),
        chain=_chain_html(jobs_view.chain(job_id, by_id, records), root, backend.finished),
        buttons=buttons,
        works=_works_html(job_id, queue),
        log_path=_wraps(str(record.get("log") or "")),
        command=esc(_command_text(record)),
    )
    return _page(backend, _short(name) or f"Job {job_id}", body, root=root, tab=None)


def _had_there(record: Mapping[str, object], outside: str, job_id: str) -> str:
    """The kind of machine a job had last where it could have several, from the account's book; the one it asked for when it was one."""
    kinds = jobs_view.accelerators(record)
    if len(kinds) <= 1:
        return "".join(kinds)
    ours = [entry for entry in book.read(book.path_of(outside)).values() if entry.job == job_id]
    return max(ours, key=lambda entry: entry.at).accelerator if ours else ""


def _no_job_page(backend: Backend, job_id: str, root: str) -> str:
    body = (f'<div class="empty"><strong>There is no job {esc(job_id)}</strong>'
            f'<a href="{root}{Tab.QUEUE}#{QUEUE_ANCHOR}">To the queue</a></div>')
    return _page(backend, f"No job {job_id}", body, root=root)


# --- history and projects --------------------------------------------------------------------------------------------


def _days_back(days: int) -> str:
    """The first of so many days, today the last."""
    return (_today() - timedelta(days=days - 1)).isoformat()


def _past(until: str | None) -> str | None:
    """Where a period ends that has `until` for its last day; a moment is one already."""
    return until if until is None or "T" in until else (date.fromisoformat(until) + timedelta(days=1)).isoformat()


#: No job is older than slurm (2002), and a day beyond these cannot be counted from.
YEARS = range(2000, 3000)


def _window(query: Mapping[str, list[str]], default_days: int = DEFAULT_WINDOW_DAYS) -> tuple[str, str | None]:
    """The first day and the last, None for a period that goes on."""
    def one(key: str) -> str:
        value = (query.get(key) or [""])[0]
        if value and not WHEN.fullmatch(value):
            raise Refused("400 Bad Request", f"{key} must look like YYYY-MM-DD")
        try:
            real = not value or datetime.fromisoformat(value).year in YEARS
        except ValueError:
            real = False
        if not real:
            raise Refused("400 Bad Request", f"{key}: there is no such day in the records")
        return value

    since, until = one("since") or _days_back(default_days), one("until") or None
    return (since, until) if until is None or since[:10] <= until[:10] else (until, since)  # named the wrong way round


def _presets(path: str, since: str, until: str | None, keep: Mapping[str, str]) -> str:
    links = []
    for days in PRESET_DAYS:
        start = _days_back(days)
        params = urlencode({"since": start, **{k: v for k, v in keep.items() if v}})
        current = "true" if since == start and not until else "false"
        links.append(f'<a href="{path}?{esc(params)}" aria-current="{current}">{days} days</a>')
    return "".join(links)


def _options(values: Iterable[str], chosen: str, every: str, label: Callable[[str], str] = str) -> str:
    out = [f'<option value="">{esc(every)}</option>']
    out += [f'<option value="{esc(v)}"{" selected" if v == chosen else ""}>{esc(label(v))}</option>' for v in sorted(set(values))]
    return "".join(out)


def _later_run(failed: Mapping[str, object], well: Mapping[tuple[object, str], Mapping[str, object]]) -> Mapping[str, object] | None:
    """The last good end of a failed job's name, when it came after the failure."""
    found = well.get((failed["project"], str(failed["name"])))
    return found if found and float(found["ended"]) > float(failed["ended"]) else None  # type: ignore[arg-type]


def _ended_well_since(failed: Sequence[Mapping[str, object]]) -> str:
    """Of these failed jobs, how many ended well when they ran again under their name."""
    again = sum(r["later"] is not None for r in failed)
    if not again:
        return "none completed since"
    return f"{again} of {len(failed)} later completed" if again < len(failed) else "later completed" if again == 1 else f"all {again} later completed"


def _by_cause(failed: Iterable[dict[str, object]]) -> list[tuple[str, list[dict[str, object]]]]:
    """The reasons of these failed jobs, the most frequent first; among equals one that names a cause, then the newest, as the rows come."""
    causes: dict[str, list[dict[str, object]]] = defaultdict(list)
    for r in failed:
        causes[str(r["why"])].append(r)
    return sorted(causes.items(), key=lambda c: (-len(c[1]), c[0].startswith(endings.NOT_KNOWN) or c[0] == endings.OWN_CHECK))


def _why_failed_card(failed: list[dict[str, object]], backend: Backend, root: str, now: datetime,
                     titles: Mapping[str, str], keep: Mapping[str, str]) -> str:
    """The causes of the failed jobs, the most frequent first; a press on one shows its jobs."""
    if not failed:
        return ""
    causes = _by_cause(failed)

    def link(words: str, **chosen: str) -> str:
        address = esc(urlencode({**keep, "result": Outcome.FAILED, **chosen}))
        return f'<a class="go-to" href="{root}{Tab.HISTORY}?{address}#{HISTORY_ANCHOR}">{esc(words)} →</a>'

    def drawn(cause: str, its: list[dict[str, object]], first: bool) -> str:
        projects = sorted({str(r["project"]) for r in its})
        number = f"{len(its)} <small>of {len(failed)}</small>" if first and 2 * len(its) > len(failed) and len(causes) > 1 else str(len(its))
        under = " · ".join(filter(None, (projects[0] if len(projects) == 1 else f"{len(projects)} projects", _ended_well_since(its))))
        more = f"<p>{link(f'All {len(its)} in the list', cause=cause)}</p>" if len(its) > JOBS_OF_A_CAUSE else ""
        return (f'<details class="cause{" unknown" if cause.startswith(endings.NOT_KNOWN) else ""}" data-key="cause-{esc(cause)}"><summary><span><strong>{esc(cause).replace("/", "/<wbr>")}</strong><small>{esc(under)}</small></span><b class="num">{number}</b></summary>'
                f"{_history_list([Part(its[:JOBS_OF_A_CAUSE])], backend, root, now, titles, why=False, key='of-cause')}{more}</details>")

    def not_since() -> str:
        """Those that may still need somebody, in one list."""
        its = [r for r in failed if r["later"] is None]
        if not its:
            return ""
        more = f"<p>{link(f'All {len(its)} in the list', after=NOT_SINCE)}</p>" if len(its) > JOBS_OF_A_CAUSE else ""
        return (f'<details class="cause" data-key="not-since"><summary><span><strong>{AFTER_IT_FAILED[NOT_SINCE]}</strong><small>may still need you</small></span><b class="num">{len(its)}</b></summary>'
                f"{_history_list([Part(its[:JOBS_OF_A_CAUSE])], backend, root, now, titles, key='not-since')}{more}</details>")

    rows = [drawn(cause, its, first=not i) for i, (cause, its) in enumerate(causes[:CAUSES_SHOWN])]
    rest = ""
    if hidden := causes[CAUSES_IN_SIGHT:]:
        left = causes[CAUSES_SHOWN:]
        beyond = f"<p>{link(f'{len(left)} more reasons, {jobs_view.counted(sum(len(its) for _c, its in left), "job")}')}</p>" if left else ""
        rest = (f'<details class="more-causes" data-key="more-causes"><summary>{jobs_view.counted(len(hidden), "more reason")}, '
                f'{jobs_view.counted(sum(len(its) for _c, its in hidden), "job")}</summary>{"".join(rows[CAUSES_IN_SIGHT:])}{beyond}</details>')
    project, most = Counter(str(r["project"]) for r in failed).most_common(1)[0]
    where = f'<p class="most">Most in <b>{esc(project)}</b>, {most} of {len(failed)}</p>' if len(failed) > most > len(failed) / 2 else ""
    return (f'<section class="card causes" aria-labelledby="h-why"><div class="card-head"><h2 id="h-why">{f"Why {len(failed):,} jobs failed" if len(failed) > 1 else "Why one job failed"}</h2><span class="meta">{_ended_well_since(failed)}</span></div>'
            f'{not_since()}{"".join(rows[:CAUSES_IN_SIGHT])}{rest}{where}</section>')


def _span(query: Mapping[str, list[str]], now: datetime) -> tuple[datetime, datetime]:
    """From when to when History tells: the last 24 hours unless a day is named."""
    since, until = _window(query)
    start = datetime.fromisoformat(since) if _kept(query, ()).keys() & {"since", "until"} else now - DAY
    end = min(now, datetime.fromisoformat(_past(until) or "")) if until else now
    return min(start, end), end


def _comparable(backend: Backend, before: datetime, outside: Iterable[str]) -> bool:
    """Whether the jobs of this slurm and of these machines were recorded from `before` on: a time of which half is unknown is no comparison."""
    return all((since := backend.recorded(name)) is not None and since <= before.timestamp() for name in ("", *outside))


@dataclass(frozen=True)
class Place:
    """A line of History's machines: the jobs that ended there."""

    group: Group | None  # None: no machine
    title: str
    rows: Sequence[dict[str, object]]
    name: str = ""  # what commands call it: its row on Machines

    @property
    def anchor(self) -> str:
        return "e-" + re.sub(r"[^\w-]", "-", self.title)

    @property
    def note(self) -> str:
        return ", ".join(filter(None, ("had no machine" if self.title == NEVER_STARTED else "", _untold(self.rows))))

    @property
    def failed(self) -> list[dict[str, object]]:
        return [r for r in self.rows if r["outcome"] == Outcome.FAILED]


def _places(rows: Iterable[dict[str, object]], pool: pool_view.Pool | None) -> list[Place]:
    """Every machine of the pool and every other where one of these jobs ended, in the order of the Queue page; last, the jobs without one."""
    at: dict[str, list[dict[str, object]]] = defaultdict(list)
    for r in rows:
        at[_ended_at(r)].append(r)
    known = [*((_group_of(m), m.terms.title, m.name) for m in pool.machines), *((Group.SERVICES, a.terms.title, a.name) for a in pool.accounts)] if pool else []
    found = [Place(group, title, at.pop(title, []), name) for group, title, name in known]
    nowhere = [Place(None, title, at.pop(title)) for title in (NEVER_STARTED, NO_MACHINE_TOLD) if title in at]
    found += [Place(its[0]["group"], title, its) for title, its in sorted(at.items())]  # type: ignore[arg-type]
    return sorted(found, key=lambda place: list(Group).index(place.group)) + nowhere  # type: ignore[arg-type]


def _untold(rows: Iterable[Mapping[str, object]]) -> str:
    """How many of these ended without their machine saying how: they are in no column."""
    number = sum(r["outcome"] is None for r in rows)
    return f"{number} more did not say how" if number else ""


def _past_machines(places: Sequence[Place], before: Sequence[Mapping[str, object]] | None, before_words: str, root: str, keep: Mapping[str, str], drawn: Collection[str]) -> str:
    """How many ended at each machine and how, in the shape of the Queue page's machines: a table, and a phone's own. `before`: the jobs of the
    same length of time before, None when they are not known; `drawn`: the machines that have a section below."""
    every = [r for place in places for r in place.rows]
    ended, earlier = (Counter(r["outcome"] for r in some or ()) for some in (every, before))

    def at(**chosen: str) -> str:
        return f"{root}{Tab.HISTORY}?{urlencode({**keep, **chosen})}#{HISTORY_ANCHOR}"

    def numbers(rows: Iterable[Mapping[str, object]], **chosen: str) -> str:
        ends = Counter(r["outcome"] for r in rows)
        return "".join(_count_cell(ends[outcome], at(result=outcome, **chosen), css=f" {outcome}") for outcome in OUTCOMES)

    def most_frequent(failed: list[dict[str, object]], **chosen: str) -> str:
        if not failed:
            return ""
        (cause, its), *others = _by_cause(failed)
        more = _under(jobs_view.counted(len(others), "other reason") if others else "")
        return f'<a class="{_bad(cause)}" href="{esc(at(result=Outcome.FAILED, cause=cause, **chosen))}">{_wraps(cause)}</a> <span class="num">{len(its):,} of {len(failed):,}</span>{more}'

    def line(place: Place) -> str:
        said = f"{_percent(len(place.failed), len(place.rows))} of {len(place.rows):,}"
        share = f'{_bar(len(place.failed) / len(place.rows), "fill bad", warns=False)}<span class="num">{said}</span>' if place.group else ""
        most = most_frequent(place.failed, machine=place.title)
        return _machine_line(place.title, f'{numbers(place.rows, machine=place.title)}<td class="res share">{share}</td><td class="why-most">{most}</td>', root, name=place.name, under=_under(place.note))

    share = f"<b>{_percent(ended[Outcome.FAILED], len(every))} of {len(every):,} failed</b>"
    were = "" if not before else f"{before_words}: {_percent(earlier[Outcome.FAILED], len(before))} failed ({earlier[Outcome.FAILED]:,}), {earlier[Outcome.WELL]:,} completed, {earlier[Outcome.CANCELLED]:,} cancelled"
    reason = most_frequent([r for r in every if r["outcome"] == Outcome.FAILED])
    columns = (("Machine", "name"), *((words, "count") for words in OUTCOMES.values()), ("Share failed", "share"), ("Most frequent reason", "why-most"))
    here, nowhere = ([p for p in places if p.rows and bool(p.group) is there] for there in (True, False))
    first = f'<tr class="sum"><td class="lead">All machines{_under(_untold(every))}</td>{numbers(every)}<td class="share">{share}</td><td class="why-most">{reason}</td></tr>' + "".join(map(line, nowhere))
    idle = [_name_and_note(p.title)[0] for p in places if not p.rows]
    none = f"No job ended: {' · '.join(idle)}" if idle else ""
    last = "".join(f'<tr class="aside"><td colspan="{len(columns)}">{esc(said)}</td></tr>' for said in (none, were) if said)
    table = _machine_table("h-ended", columns, first, [(p.group, line(p)) for p in here], css="ended", last=f"<tbody>{last}</tbody>")

    def row(title: str, rows: Sequence[Mapping[str, object]], note: str, href: str = "", css: str = "", **chosen: str) -> str:
        ends = Counter(r["outcome"] for r in rows)
        return _board_row("div", title, [(words.lower(), ends[outcome]) for outcome, words in OUTCOMES.items()], note=note, href=href, css=css,
                          to=[at(result=outcome, **chosen) for outcome in OUTCOMES])

    body = row("All machines", every, _untold(every), css="sum") + f'<div class="share">{share}{f"<div>{reason}</div>" if reason else ""}</div>'
    body += "".join(row(p.title, p.rows, p.note, f"#{p.anchor}" if p.title in drawn else at(machine=p.title), machine=p.title) for p in (*here, *nowhere))
    body += "".join(f"<p class=aside>{esc(said)}</p>" for said in (none, were) if said)
    board = _machine_board("How the jobs of each machine ended", OUTCOMES.values(), body, css="ended long" if len(every) >= LONG_NUMBER else "ended")
    return f'{table}<div class="phone-only">{board}</div>'


def _by_day(rows: Iterable[dict[str, object]], root: str, keep: Mapping[str, str]) -> str:
    """A line a day, behind a press: how many ended how; a day leads to itself alone."""
    lines = ""
    for day, its in _days(rows).items():
        ends = Counter(r["outcome"] for r in its)
        href = f"{root}{Tab.HISTORY}?{urlencode({**keep, 'since': day.isoformat(), 'until': day.isoformat()})}"
        lines += (f'<tr><td><a href="{esc(href)}">{_day_short(day)}</a></td>' + "".join(f'<td class="r num{f" {outcome}" if ends[outcome] else " none"}">{ends[outcome]:,}</td>' for outcome in OUTCOMES) + "</tr>")
    heads = "".join(f'<th scope="col" class="r">{words}</th>' for words in OUTCOMES.values())
    return (f'<section class="card more-use" aria-label="By day"><details class="tap" data-key="ended-days"><summary><span>By day</span></summary><table class="by-day"><thead><tr><th scope="col">Day</th>{heads}</tr></thead>'
            f"<tbody>{lines}</tbody></table></details></section>")


def history_page(backend: Backend, query: Mapping[str, list[str]], root: str = "") -> str:
    now = backend.now()
    start, end = _span(query, now)
    try:
        page = max(1, int((query.get("page") or ["1"])[0]))
    except ValueError:
        raise Refused("400 Bad Request", "page must be a number") from None
    before = start - (end - start)
    # up to now whatever the period: asked up to a day, slurm tells of one pushed out then and run again later as if it had ended that day
    records = backend.history(before.strftime(usage.SLURM_TIME), None, None, None, None)
    titles, queued = _titles(backend.pool_site() or backend.site()), {job.job_id for job in backend.queue() or ()}  # one put back in the line is not over
    here = [r for r in records or () if _is_finished(r) and r.job_id not in queued]
    there = [(site.name, job) for site in backend.other_sites() for job in site.ended or [j for j in site.jobs if j.over] if not _helped(job.name)]
    recorded = _told(backend)
    # of the time before, only how each ended is told
    both = [_history_row(item, backend, titles, query, recorded if isinstance(item, tuple) or item.end >= start else None) for item in _ended(here, there)]  # type: ignore[operator]
    every = _with_reasons([r for r in both if start.timestamp() <= float(r["ended"]) < end.timestamp()], backend)  # type: ignore[arg-type]
    earlier = [r for r in both if before.timestamp() <= float(r["ended"]) < start.timestamp()]  # type: ignore[arg-type]
    outside = {r["item"][0] for r in (*every, *earlier) if isinstance(r["item"], tuple)}
    well: dict[tuple[object, str], Mapping[str, object]] = {}
    for r in both:
        if r["outcome"] == Outcome.WELL:
            well.setdefault((r["project"], str(r["name"])), r)  # the newest comes first
    failed = [r for r in every if r["outcome"] == Outcome.FAILED]
    for r in failed:
        r["later"] = _later_run(r, well)
    rows = HISTORY_VIEW.rows(every, query)  # newest first unless a heading was clicked
    pool = backend.pool()
    # one machine, chosen or the only one there is: its whole list, page by page; else the newest of each
    whole = bool(HISTORY_VIEW.setting(query, "machine")) or len({_ended_at(r) for r in every}) <= 1
    pages = max(1, -(-len(rows) // HISTORY_PAGE)) if whole else 1
    page = min(page, pages)
    shown = rows[(page - 1) * HISTORY_PAGE : page * HISTORY_PAGE] if whole else rows
    keep = _kept(query, {"page"})
    period = {k: v for k, v in keep.items() if k in {"since", "until"}}
    path = f"{root}{Tab.HISTORY}"
    several_days = end - start > DAY
    if not whole:
        parts = [Part(p.rows, p.title, _ends_in_words(p.rows), p.anchor, f"{path}?{urlencode({**keep, 'machine': p.title})}#{HISTORY_ANCHOR}") for p in _places(rows, pool) if p.rows]
    elif several_days and not HISTORY_VIEW.setting(query, "sort"):
        told_of = {day: _ends_in_words(its) for day, its in _days(rows).items()}  # of the whole day, also where a page shows a part of it
        parts = [Part(its, f"{day:%a} {day.day} {day:%b}", told_of[day]) for day, its in _days(shown).items()]
    else:
        parts = [Part(shown)]

    def page_link(number: int, text: str) -> str:
        if number < 1 or number > pages or number == page:
            return f"<span>{esc(text)}</span>"
        return f'<a href="{path}?{esc(urlencode({**keep, "page": number}))}#{HISTORY_ANCHOR}">{esc(text)}</a>'

    first = (page - 1) * HISTORY_PAGE + 1
    pager = "" if pages == 1 else (
        f'<div class="pager"><span>{first}–{(page - 1) * HISTORY_PAGE + len(shown)} of {jobs_view.counted(len(rows), "job")}</span>'
        f'<span class="actions">{page_link(page - 1, "← Newer")}{page_link(page + 1, "Older →")}</span></div>'
    )
    named = bool(period) and not ("until" not in period and period["since"] in {_days_back(days) for days in PRESET_DAYS})
    first_day, last_day = f"{start:%Y-%m-%d}" if period else "", period.get("until", "")[:10]
    form = (f'<form method="get" action="{path}#{HISTORY_ANCHOR}" class="toolbar" aria-label="History filters">{HISTORY_VIEW.fields(every, query)}'
            f'<label class="field">From <input type="date" name="since" value="{esc(first_day)}"></label>'
            f'<label class="field">To <input type="date" name="until" value="{esc(last_day)}"></label>'
            f'{_hidden(_kept(query, HISTORY_VIEW.chosen() | {"page", "since", "until"}))}<button type="submit" class="primary">Apply</button></form>')
    chosen = [f.shown(value) for f in HISTORY_VIEW.filters if (value := HISTORY_VIEW.setting(query, f.name))]
    chosen += [f"“{text}”"] if (text := HISTORY_VIEW.setting(query, "q")) else []
    title = f"{', '.join(chosen)}: {len(rows):,} of {len(every):,}" if chosen else "Jobs"
    dates = _day_short(start) if last_day and end - start <= DAY else f"{_day_short(start)} to {_day_short(end - timedelta(seconds=1)) if last_day else 'now'}" if named else ""
    asked_from = period.get("since", "")
    if to_come := bool(asked_from) and datetime.fromisoformat(asked_from) > now:
        dates = f"{_day_short(date.fromisoformat(asked_from[:10]))} to {_day_short(date.fromisoformat(last_day)) if last_day else 'later'}"
        told, jobs = '<div class="card empty"><strong>These days have not come yet</strong></div>', ""
    elif records is None:
        told = f'<div class="card empty"><strong>{NO_RECORDS}</strong>Load the page again in a minute.</div>'
        jobs = ""
    else:
        nothing = f"No job ended {'from ' + dates if named else 'in these ' + (_period_words(period) if period else DAY_WORDS)}"
        told = "" if not every else (
            _past_machines(_places(every, pool), earlier if _comparable(backend, before, outside) else None, "The same time before" if period else f"The {DAY_WORDS} before",
                           root, period, () if whole else {part.title for part in parts})
            + _why_failed_card(failed, backend, root, now, titles, period) + (_by_day(every, root, period) if several_days else ""))
        longest = max(PRESET_DAYS)
        wider = esc(urlencode({**keep, "since": _days_back(longest)}))
        further = f' <a class="go-to" href="{path}?{wider}#{HISTORY_ANCHOR}">Look in {longest} days →</a>' if chosen and keep.get("since") != _days_back(longest) else ""
        listed = (_history_list(parts, backend, root, now, titles, query) if shown
                  else f'<div class="empty"><strong>No job of {"these days" if named else _period_words(period) if period else "the last " + DAY_WORDS} matches</strong>{further} {HISTORY_VIEW.clear(query, path)}</div>' if every else f'<div class="empty">{nothing}.</div>')
        jobs = (f'<section class="card jobs-card past" aria-labelledby="{HISTORY_ANCHOR}"><div class="jobs-head"><div class="card-head"><h2 id="{HISTORY_ANCHOR}">{esc(title)}</h2>{f'<span class="meta">{jobs_view.counted(len(every), "job")}{"" if HISTORY_VIEW.setting(query, "sort") else ", newest first"}</span>' if every and not chosen else ""}</div>'
                f'{_filters(HISTORY_VIEW.set_words(query), "history-filters", form, HISTORY_VIEW.clear(query, path))}</div>{listed}{pager}</section>')
    body = _template("history.html").substitute(
        title=f"{jobs_view.counted(len(every), 'job')} ended{'' if named else ' in ' + (_period_words(period) if period else DAY_WORDS)}" if records is not None and not to_come else "History",
        dates=f'<span class="sub">{esc(dates)}</span>' if named else "",
        presets=f'<a href="{path}{"?" + esc(urlencode(_kept(query, {"page", "since", "until"}))) if _kept(query, {"page", "since", "until"}) else ""}" aria-current="{"false" if period else "true"}">{DAY_WORDS}</a>'
        + _presets(path, period.get("since", ""), period.get("until"), _kept(query, {"page", "since", "until"})),
        told=told,
        jobs=jobs,
    )
    return _page(backend, "History", body, root=root, tab=Tab.HISTORY)


def _day_short(moment: date) -> str:
    return f"{moment:%a} {moment.day} {moment:%b}"


def _period_words(period: Mapping[str, str]) -> str:
    """The words of the switch for a preset's first day."""
    return next((f"{days} days" for days in PRESET_DAYS if period.get("since") == _days_back(days)), "days")


def _periods(since: str, until: str | None, bucket: usage.Bucket) -> list[date]:
    start = date.fromisoformat(since[:10])
    end = date.fromisoformat(until[:10]) if until else _today()
    if bucket == usage.Bucket.WEEK:
        start -= timedelta(days=start.weekday())
    step = timedelta(days=7 if bucket == usage.Bucket.WEEK else 1)
    out = []
    while start <= end:
        out.append(start)
        start += step
    return out


def _nice_max(value: float) -> float:
    power = 10.0 ** max(0, math.ceil(math.log10(value)) - 1) if value > 0 else 1.0
    return next(nice * power for nice in (1, 2, 2.5, 5, 10) if value <= nice * power)


#: Of a chart's column, in its own units: the gap between two segments, and the least height at which a colour is seen as itself.
GAP, THINNEST = 2.0, 1.0


@dataclass(frozen=True)
class ChartShape:
    """How large a chart is drawn, in units that are about pixels where it is shown, so its words keep their size."""

    css: str
    width: int
    height: int
    left: int  # room for the figures of the axis
    labels: int  # the most dates under it

    @property
    def plot_h(self) -> int:
        return self.height - 32  # a line of dates below, half a line above


WIDE, NARROW = ChartShape("wide", 1000, 260, 40, 12), ChartShape("narrow", 340, 200, 30, 5)


def _chart(rows: list[usage.Period], periods: list[date], projects: list[str], bucket: usage.Bucket,
           value: Callable[[usage.Period], float] = lambda r: r.gpu_hours, unit: str = "GPU-hours") -> str:
    """Stacked columns of `value` (`unit`), one per period, one segment per project (largest at the base), with a 2 px
    gap between where they are tall enough to lose it; one too thin for its colour to be seen is left to the table. Projects without a colour of their own share one grey segment, last: two grey blocks side by side
    could not be told apart."""
    by: dict[tuple[date, str], float] = {}
    for r in rows:
        key = (r.first, r.project if _colour(r.project) else OTHER_PROJECTS)
        by[key] = by.get(key, 0.0) + value(r)
    projects = [p for p in projects if _colour(p)] + ([OTHER_PROJECTS] if any(not _colour(p) for p in projects) else [])
    if not any(v > 0 for v in by.values()):
        return f'<div class="empty">No {esc(unit)} in this period.</div>'
    totals = [sum(by.get((p, proj), 0.0) for proj in projects) for p in periods]
    drawings = "".join(_columns(by, totals, periods, projects, bucket, unit, shape) for shape in (WIDE, NARROW))
    drawn = {proj for (period, proj), hours in by.items() if period in periods and WIDE.plot_h * hours / _nice_max(max(totals)) >= THINNEST}
    legend = "".join(f'<span><span class="dot {_colour(p)}"></span>{esc(p)}</span>' for p in projects if p in drawn)
    return f'<div class="chart">{drawings}</div><div class="legend">{legend}</div>'


def _columns(by: Mapping[tuple[date, str], float], totals: list[float], periods: list[date], projects: list[str], bucket: usage.Bucket, unit: str,
             shape: ChartShape) -> str:
    """The drawing of `_chart` in one of its two shapes; the stylesheet shows the one that fits the window."""
    width, height, left, plot_h, top = shape.width, shape.height, shape.left, shape.plot_h, _nice_max(max(totals))
    slot = (width - left) / max(1, len(periods))
    bar_w = min(36.0, slot * 0.62)
    parts = [f'<svg class="{shape.css}" viewBox="0 0 {width} {height}" role="img" aria-label="{esc(unit)} per {bucket.value} by project">']
    for tick in range(5):
        value = top * tick / 4
        y = 8 + plot_h - plot_h * tick / 4
        parts.append(f'<line class="grid-line" x1="{left}" x2="{width}" y1="{y:.1f}" y2="{y:.1f}"/>')
        parts.append(f'<text class="axis" x="{left - 8}" y="{y + 4:.1f}" text-anchor="end">{f"{value:,.2f}".rstrip("0").rstrip(".")}</text>')
    label_every = max(1, -(-len(periods) // shape.labels))
    for i, period in enumerate(periods):
        x = left + slot * i + (slot - bar_w) / 2
        y = 8 + plot_h
        for proj in projects:
            hours = by.get((period, proj), 0.0)
            if hours <= 0:
                continue
            h = plot_h * hours / top
            y -= h
            if h < THINNEST:
                continue
            gap = GAP if h >= 2 * GAP else 0.0
            tip = f"{proj}|{period:%a %-d %b}|{hours:.2f} {unit}"
            parts.append(
                f'<rect class="series bar {_colour(proj)}" x="{x:.1f}" y="{y + gap:.1f}" width="{bar_w:.1f}" height="{h - gap:.1f}" rx="{gap:g}" data-tip="{esc(tip)}">'
                f"<title>{esc(proj)}, {period:%-d %b}: {hours:.2f} {esc(unit)}</title></rect>"
            )
        if i % label_every == 0:
            fmt = "%-d %b" if bucket == usage.Bucket.DAY else "wk %-d %b"
            parts.append(f'<text class="axis" x="{x + bar_w / 2:.1f}" y="{height - 4}" text-anchor="middle">{period.strftime(fmt)}</text>')
    parts.append("</svg>")
    return "".join(parts)


def _percent(part: float, whole: float) -> str:
    """`part` of `whole` as a whole percent, "—" when there is no whole."""
    share = _share(part, whole)
    return "—" if share is None else f"{share:.0%}"


def _full_time_nodes(backend: Backend) -> dict[str, tuple[int, int]]:
    """The site's full-time machines (name -> (cores, GPUs)); a part-time machine lends only when idle, so its hours
    are no fixed capacity. {} when the site file cannot be read."""
    site = backend.site()
    return {n.name: (n.cpus, len(n.gpus)) for n in site.nodes if not n.part_time} if site else {}


ROWS_SHOWN = 10  # of the projects, machines or people on Use
DAYS_DRAWN = 10  # a longer period is drawn by the week
HOURS_HEADS = ("GPU-hours", "core-hours")


def _amount(hours: float) -> str:
    """Hours as Use writes them: one decimal while it says something, a mark at the thousands."""
    return "0" if hours <= 0 else "under 0.1" if hours < SMALLEST_HOURS else f"{hours:,.1f}" if hours < 1000 else f"{hours:,.0f}"  # noqa: PLR2004 - four digits need no decimal


#: A period that ends today is shorter than its name; what it is compared with is as long as it is.
SAME_TIME = "in the same time before"


@dataclass(frozen=True)
class Span:
    """The period Use tells of, and the same length of time before it."""

    start: datetime
    end: datetime
    before: datetime
    now: datetime
    words: str  # "7 days", or "" for days of the reader's own

    @property
    def before_words(self) -> str:
        return SAME_TIME


def _use_span(query: Mapping[str, list[str]], now: datetime) -> tuple[Span, str, str | None]:
    since, until = _window(query, PROJECTS_DEFAULT_DAYS)
    start = datetime.combine(date.fromisoformat(since[:10]), datetime.min.time())
    end = min(datetime.combine(date.fromisoformat(_past(until[:10]) or ""), datetime.min.time()), now) if until else now
    words = "" if until else next((f"{days} days" for days in PRESET_DAYS if since == _days_back(days)), "")
    return Span(start, end, start - (end - start), now, words), since, until


def _own_machine(name: str, title: str, gpus: int, uses: Sequence[usage.Use], earlier: Sequence[usage.Use], span: Span, known_from: datetime, root: str) -> str:
    """How much of the time the GPUs of a machine of our own had a job, and on which day least. Time before `known_from` was not recorded and is no idle time."""
    start = max(span.start, known_from)
    there = (span.end - start).total_seconds() / jobs_view.SECONDS_PER_HOUR
    if there <= 0:
        return ""
    held = [use for use in uses if use.machine == name and use.gpu_hours > 0]
    share = usage.covered_hours(held, start, span.end) / there
    by_week = (span.end - span.start).days >= DAYS_DRAWN
    step = timedelta(days=7 if by_week else 1)
    first = start.date() - timedelta(days=start.weekday() if by_week else 0)
    periods = [first + step * i for i in range(-(-(span.end - datetime.combine(first, datetime.min.time())) // step))]
    columns = []
    for period in periods:
        begins = datetime.combine(period, datetime.min.time())
        first_moment, last_moment = max(start, begins), min(span.end, begins + step)
        inside, hours = (last_moment - first_moment).total_seconds() / jobs_view.SECONDS_PER_HOUR, usage.covered_hours(held, first_moment, last_moment)
        columns.append((period, min(1.0, hours / inside), max(0.0, inside - hours), inside, begins >= start and begins + step <= span.end))
    whole = [c for c in columns if c[4]]
    idlest = min(whole, key=lambda c: c[1]) if len(whole) > 1 else None
    if idlest and round(idlest[1] * 100) == 100:  # noqa: PLR2004 - percent
        idlest = None

    def column(c: tuple[date, float, float, float, bool]) -> str:
        period, part, _idle, _there, full = c
        first_day, last_day = max(period, start.date()), min(period + step - timedelta(days=1), span.end.date())
        day = f"{first_day.day} {first_day:%b}" if by_week else f"{period:%a}<br>{period.day}"
        address = esc(urlencode({"since": first_day.isoformat(), "until": last_day.isoformat()}))
        far = "so far" if not full and c is columns[-1] and span.end == span.now else "idlest" if c is idlest else jobs_view.counted((last_day - first_day).days + 1, "day") if not full else ""
        return (f'<li{" class=\"idlest\"" if c is idlest else ""}><a href="{root}{Tab.HISTORY}?{address}" title="The jobs that ended then"><svg viewBox="0 0 10 100" preserveAspectRatio="none" aria-hidden="true"><rect class="track" width="10" height="100"/>'
                f'<rect class="fill" y="{100 - 100 * part:.1f}" width="10" height="{100 * part:.1f}"/></svg><b class="num">{part:.0%}</b><span>{day}</span>{f"<small>{far}</small>" if far else ""}</a></li>')

    least = ""
    if idlest:
        when = f"the week of {idlest[0].day} {idlest[0]:%b}" if by_week else f"{idlest[0]:%a} {idlest[0].day} {idlest[0]:%b}"
        least = f"<p>Most idle: <b>{when}</b>, no job for {_amount(idlest[2])} of {_amount(idlest[3]).removesuffix('.0')}&nbsp;h</p>"
    before = ""
    if known_from <= span.before:
        was = usage.covered_hours((use for use in earlier if use.machine == name and use.gpu_hours > 0), span.before, span.start) / ((span.start - span.before).total_seconds() / jobs_view.SECONDS_PER_HOUR)
        turn = "up from" if round(share - was, 2) > 0 else "down from" if round(was - share, 2) > 0 else "as before:"
        before = f'<span class="was">{turn} {min(1.0, was):.0%} {span.before_words}</span>'
    since = f" since {start.day} {start:%b}" if start > span.start else ""
    return (f'<section class="card own" aria-label="{esc(title)}"><h2>{esc(title)}</h2>'
            f'<p class="lead"><b class="num">{share:.0%}</b> of the time {"one of its GPUs" if gpus > 1 else "its GPU"} had a job{since}{before}</p><ol class="columns{" weeks" if by_week else ""}{" many" if len(columns) > DAYS_DRAWN - 3 else ""}">{"".join(map(column, columns))}</ol>{least}</section>')


def _use_line(label: Callable[[str], str]) -> Callable[[str, str, str], str]:
    """How a project or a person stands in a table of Use; a machine stands there as on every page (`_machine_line`)."""
    return lambda key, under, cells: f"<tr><td>{label(key)}{under}</td>{cells}</tr>"


def _use_rows(uses: Sequence[usage.Use], by: usage.By, line: Callable[[str, str, str], str], note: Callable[[str], str] = lambda _key: "") -> str:
    """GPU-hours and core-hours of each project, machine or person, the most first, each with a bar; what comes after the first few behind a press."""
    totals = [t for t in usage.totals(uses, [by]) if t.gpu_hours > 0 or t.core_hours > 0]
    most = max((t.gpu_hours for t in totals), default=0.0)

    def row(t: usage.Total) -> str:
        key = t.key[0]
        bar = (f'<svg viewBox="0 0 100 10" preserveAspectRatio="none" aria-hidden="true"><rect class="track" width="100" height="10"/>'
               f'<rect class="series {_colour(key) if by is usage.By.PROJECT else "c1"}" width="{100 * t.gpu_hours / most if most else 0:.1f}" height="10"/></svg>')
        under = f"<small>{esc(said)}</small>" if (said := note(key)) else ""
        return line(key, under + bar, f'<td class="num r">{_amount(t.gpu_hours)}</td><td class="num r">{t.core_hours:,.0f}</td>')

    def table(rows: Sequence[usage.Total]) -> str:
        head = "".join(f'<th scope="col" class="r">{words}</th>' for words in HOURS_HEADS)
        return f'<table class="uses"><thead><tr><th scope="col">{by.value.capitalize()}</th>{head}</tr></thead><tbody>{"".join(map(row, rows))}</tbody></table>'

    rest = totals[ROWS_SHOWN:]
    more = (f'<details class="tap" data-key="more-{by.value}"><summary><span>{len(rest)} more, {_amount(sum(t.gpu_hours for t in rest))} GPU-hours together</span></summary>{table(rest)}</details>'
            if rest else "")
    return table(totals[:ROWS_SHOWN]) + more


def _waited_rows(waited: Sequence[usage.Waited]) -> str:
    """Of each project, what its jobs waited here although another machine was free; "" without any."""
    if not waited:
        return ""
    rows = "".join(f'<tr><td>{_project(w.project)}</td><td class="num r">{_amount(w.hours)}</td><td class="num r">{w.jobs}</td></tr>' for w in waited)
    return (f'<table class="uses"><thead><tr><th scope="col">Waited here by choice</th><th scope="col" class="r">hours</th><th scope="col" class="r">jobs</th></tr></thead><tbody>{rows}</tbody></table>'
            '<details class="tap" data-key="use-waited"><summary><span>What this is</span></summary><div class="more">These jobs were kept on this machine while another one was free.</div></details>')


def _most(uses: Sequence[usage.Use], earlier: Sequence[usage.Use], span: Span, recorded: Mapping[str, float | None], known: Callable[[str], bool], titles: Mapping[str, str]) -> str:
    """The project and the machine with the most GPU-hours, and all machines together. A figure of the time before stands only where that time was recorded."""
    every_known = all(known(machine) for machine, first in recorded.items() if first is not None)

    def line(what: str, name: str, mine: Callable[[usage.Use], bool], compared: bool, note: str = "") -> str:
        was = f"<small>{_amount(sum(use.gpu_hours for use in earlier if mine(use)))} {span.before_words}</small>" if compared else ""
        return (f'<li><span><small>{what}</small><b>{esc(name)}</b>{f"<small>{esc(note)}</small>" if note else ""}</span><span class="r"><b class="num">{_amount(sum(use.gpu_hours for use in uses if mine(use)))}</b> GPU-hours{was}</span></li>')

    found = []
    for by, what in ((usage.By.PROJECT, "Top project"), (usage.By.MACHINE, "Top machine")):
        top = usage.totals(uses, [by])[0]
        if top.gpu_hours > 0:
            key, of = top.key[0], by.value
            found.append(line(what, titles.get(key, key) if by is usage.By.MACHINE else key, lambda use, key=key, of=of: getattr(use, of) == key,
                              known(key) if by is usage.By.MACHINE else every_known))
    used = {use.machine for use in uses if use.gpu_hours > 0 or use.core_hours > 0}
    late = {machine: first for machine, first in recorded.items() if first and first > span.start.timestamp()}
    since = f" since {min(map(_at, late.values())):%-d %b}" if late else ""  # type: ignore[type-var]
    partly = "" if not late else f"{len(late)} of them recorded only{since}" if used >= late.keys() else f"{len(late.keys() - used)} more recorded only{since}"
    return f'<ul class="card most">{"".join(found)}{line("All together", jobs_view.counted(len(used), "machine"), lambda _use: True, every_known, partly)}</ul>'


def _core_facts(uses: Sequence[usage.Use], nodes: Mapping[str, tuple[int, int]], span: Span, known_from: datetime, titles: Mapping[str, str]) -> str:
    """The processor cores: how much of the time those of our own machines had a job, and how much of what jobs held they really used."""
    hours = max(0.0, (span.end - max(span.start, known_from)).total_seconds() / jobs_view.SECONDS_PER_HOUR)
    facts, ours = [("All machines", f"{sum(use.core_hours for use in uses):,.0f} core-hours")], [use for use in uses if use.machine in nodes]
    for name, (cores, _gpus) in nodes.items():
        held = sum(use.core_hours for use in ours if use.machine == name)
        facts.append((f"{titles.get(name, name)}: core-hours given to jobs", f"{_percent(held, cores * hours)}, {held:,.0f} of {cores * hours:,.0f} core-hours"))
    ended, spent = Counter(), Counter()  # type: ignore[var-annotated]
    for use in ours:
        ended[use.project] += use.ended_core_hours
        spent[use.project] += use.spent_core_hours
    facts.append(("Of what ended jobs were given, they used", f"{_percent(sum(spent.values()), sum(ended.values()))}, {sum(spent.values()):,.0f} of {sum(ended.values()):,.0f} core-hours"))
    rows = "".join(f'<tr><td>{_project(project)}</td><td class="num r">{hours:,.0f}</td><td class="num r">{_percent(spent[project], hours)}</td></tr>' for project, hours in ended.most_common() if round(hours))
    table = f'<table class="uses"><thead><tr><th scope="col">Ended jobs of</th><th scope="col" class="r">core-hours</th><th scope="col" class="r">used</th></tr></thead><tbody>{rows}</tbody></table>' if rows else ""
    return f'<dl class="told">{"".join(f"<div><dt>{esc(k)}</dt><dd>{esc(v)}</dd></div>" for k, v in facts)}</dl>{table}'


def projects_page(backend: Backend, query: Mapping[str, list[str]], root: str = "") -> str:
    now = backend.now()
    span, since, until = _use_span(query, now)
    try:
        bucket = usage.Bucket((query.get("bucket") or ["day"])[0])
    except ValueError:
        raise Refused("400 Bad Request", "bucket must be day or week") from None
    site = backend.pool_site() or backend.site()
    both = backend.used(site, backend.viewer(), span.before, span.end, now.timestamp()) if site else []
    uses, earlier = usage.cut(both, span.start, span.end), usage.cut(both, span.before, span.start)
    titles, nodes, of_this_slurm = _titles(site), _full_time_nodes(backend), {node.name for node in site.nodes} if site else set()
    recorded = {machine: backend.recorded("" if machine in of_this_slurm else machine) for machine in {*nodes, *(use.machine for use in both), *((*site.remotes, *site.outside) if site else ())}}
    silent = {other.name: other.read_at for other in backend.other_sites() if other.silent}

    def known(machine: str) -> bool:
        return (first := recorded[machine]) is not None and first <= span.before.timestamp()

    def note(machine: str) -> str:
        first = recorded[machine]
        said = f"since {_at(first):%-d %b}" if first and first > span.start.timestamp() else ""  # type: ignore[arg-type]
        return ", ".join(filter(None, (said, f"no answer now, counted to {_short_clock(_at(silent[machine] or 0), now)}" if machine in silent else "")))

    rows = usage.by_period(uses, bucket)
    gpu, core = Counter(), Counter()  # type: ignore[var-annotated]
    for r in rows:
        gpu[r.project] += r.gpu_hours
        core[r.project] += r.core_hours
    periods = _periods(since, until, bucket)
    buckets = "".join(
        f'<a href="{root}projects?{esc(urlencode({"since": since, **({"until": until} if until else {}), "bucket": b.value}))}#h-chart" '
        f'aria-current="{"true" if b == bucket else "false"}">Per {b.value}</a>'
        for b in usage.Bucket
    )
    by_period: dict[date, list[usage.Period]] = defaultdict(list)
    for r in sorted(rows, key=lambda r: (-r.first.toordinal(), -r.gpu_hours, -r.core_hours)):
        by_period[r.first].append(r)
    table_rows = "".join(
        f'<tr class="part"><th colspan="4" scope="rowgroup">{first:%a %-d %b %Y}</th></tr>' + "".join(
            f'<tr><td>{_project(r.project)}</td><td class="num r">{r.gpu_hours:,.2f}</td><td class="num r">{r.core_hours:,.1f}</td><td class="num r">{_percent(r.spent_core_hours, r.ended_core_hours)}</td></tr>'
            for r in its) for first, its in by_period.items())
    own = "".join(
        _own_machine(name, titles.get(name, name), gpus, uses, earlier, span, _at(first), root) if (first := recorded[name])  # type: ignore[arg-type]
        else f'<div class="card empty"><strong>{esc(titles.get(name, name))}: {NO_RECORDS.lower()}</strong></div>' for name, (_cores, gpus) in nodes.items() if gpus)
    known_from = min((moment for name in nodes if (moment := _at(recorded[name] or 0))), default=span.start)
    named = "" if span.words else _day_short(span.start) if until and since[:10] == until[:10] else f"{_day_short(span.start)} to {_day_short(date.fromisoformat(until[:10])) if until else 'now'}"
    form = (f'<form method="get" action="{root}projects" class="toolbar" aria-label="Dates"><label class="field">From <input type="date" name="since" value="{esc(since[:10])}"></label>'
            f'<label class="field">To <input type="date" name="until" value="{esc((until or "")[:10])}"></label><button type="submit" class="primary">Show</button></form>')
    waited = _waited_rows(backend.waited(span.start, span.end, now.timestamp()))
    # a job can have waited in a time in which none ran
    used = (waited and f'<div class="lists"><section class="card" aria-label="Projects">{waited}</section></div>') if not uses else _template("used.html").substitute(
        projects=_use_rows(uses, usage.By.PROJECT, _use_line(lambda project: f'<a href="{root}{Tab.HISTORY}?{esc(urlencode({"since": since, **({"until": until} if until else {}), "project": project}))}#{HISTORY_ANCHOR}">{_project(project)}</a>')) + waited,
        machines=_use_rows(uses, usage.By.MACHINE, lambda name, under, cells: _machine_line(titles.get(name, name), cells, root, name=name, under=under), note),
        people=_use_rows(uses, usage.By.PERSON, _use_line(esc)), buckets=buckets,
        chart=_chart(rows, periods, [p for p, _hours in gpu.most_common()], bucket),
        core_chart=_chart(rows, periods, [p for p, _hours in core.most_common()], bucket, lambda r: r.core_hours, "core-hours"),
        cores=_core_facts(uses, nodes, span, known_from, titles), table=table_rows)
    body = _template("projects.html").substitute(
        presets=_presets(f"{root}projects", since, until, {"bucket": bucket.value if bucket is not usage.Bucket.DAY else ""}),
        dates=_filters([named] if named else [], "use-dates", form, "", "Other dates"),
        own=own,
        most=_most(uses, earlier, span, recorded, known, titles) if uses else '<div class="card empty">Load the page again in a minute.</div>' if nodes and not any(recorded[name] for name in nodes) else f'<div class="card empty"><strong>No job had a machine {"in these " + span.words if span.words else "from " + named}</strong>{f"Records begin {known_from:%-d %b %Y}" if span.end <= known_from else ""}</div>',
        used=used,
    )
    return _page(backend, "Use", body, root=root, tab=Tab.PROJECTS)


# --- machines page ---------------------------------------------------------------------------------------------------

#: a machine's state -> the badge it is drawn with
STATE_BADGES: Mapping[pool_view.State, Kind] = {
    pool_view.State.FREE: Kind.RUNNING, pool_view.State.BUSY: Kind.WAITING, pool_view.State.CLOSED: Kind.PAUSED,
    pool_view.State.SILENT: Kind.FAILED, pool_view.State.OLD: Kind.OTHER, pool_view.State.UNREAD: Kind.OTHER,
}
SOON = " data-soon"  # app.js looks again in a moment, not only after its usual pause
BEING_ASKED = {pool_view.State.OLD, pool_view.State.UNREAD}
HOLDERS_SHOWN = 3
#: A longer list of machines shows one with nothing on it in one line, as a phone does, so the busy ones stand out.
MANY_MACHINES = 8


def _head(*columns: tuple[str, str]) -> str:
    return "<thead><tr>" + "".join(f'<th scope="col"{f" class={css!r}" if css else ""}>{esc(label)}</th>' for label, css in columns) + "</tr></thead>"


def _under(*lines: str) -> str:
    """Smaller lines under a cell's first one; each is HTML already."""
    return "".join(f'<div class="why">{line}</div>' for line in lines if line)


def _held_by(holders: tuple[pool_view.Holder, ...], root: str) -> str:
    """Our jobs that hold it, each linked when it is in this slurm."""
    shown = [_job_link(root, helped, h.label.partition(":")[0], "") if (helped := _helped(h.label)) else _job_link(root, h.job, h.label, "") if h.here else f'{esc(h.label)} <span class="jobid">#{esc(h.job)}</span>' for h in holders[:HOLDERS_SHOWN]]
    more = len(holders) - len(shown)
    return (f"held by job{'s' if len(holders) > 1 else ''} " + ", ".join(shown) + (f" and {more} more" if more else "")) if shown else ""


def _ticks(text: str) -> str:
    """A message with what stands between backticks, a command to copy, shown as one."""
    return re.sub(r"`([^`]+)`", r"<code>\1</code>", esc(text))


def _who(terms: pool_view.Terms, viewer: str) -> str:
    """Who may use it, and from which projects, as HTML."""
    people = "Only you" if terms.people == viewer else terms.people[:1].upper() + terms.people[1:]
    return esc(people) + _under(f"only projects {esc(', '.join(terms.projects))}" if terms.projects else "", *map(esc, terms.loans))


def _going(terms: pool_view.Terms, warn_days: float, today: date) -> str:
    """When the machine goes away, marked once that is near."""
    left = (terms.ends - today).days if terms.ends else None
    when = "" if terms.ends is None or left is None else (
        f"was to go on {terms.ends:%-d %b %Y}" if left < 0 else f"goes away {terms.ends:%-d %b %Y}, {jobs_view.counted(left, 'day')} left")
    pill = f'<span class="pill{" soon" if left is not None and left <= warn_days else ""}">{when}</span>' if when else ""
    return _under(pill, "being removed: takes no new job" if terms.leaving else "")


def _asked(at: float | None, now: datetime, old: bool) -> str:
    """Of when a machine's or a service's figures are; `old`: it has not answered since."""
    if not at:
        return ""
    if old:
        return f"last known figures, {_duration(int(now.timestamp() - at))} old"
    return f"as of {_clock(datetime.fromtimestamp(at), now).lower()}"  # noqa: DTZ006 - local, as slurm prints


def _name_and_note(title: str) -> tuple[str, str]:
    """A machine's name, and what its owner added to it in brackets, which is told when its row is opened."""
    found = re.fullmatch(r"(.+?)\s*\((.+)\)", title)
    return (found[1], found[2]) if found else (title, "")


def _dl(*facts: tuple[str, str, bool]) -> str:
    """What a row tells when it is opened: (label, HTML, whether a wide window has it in the row already); one with nothing to tell is left out."""
    return '<dl class="told">' + "".join(
        f'<div{" class=\"dup\"" if twice else ""}><dt>{esc(label)}</dt><dd>{value}</dd></div>' for label, value, twice in facts if value) + "</dl>"


def _to_type(command: str) -> str:
    return f'<p class="type"><code>{esc(command)}</code><button type="button" data-copy="{esc(command)}">Copy</button></p>'


def _row(anchor: str, title: str, cells: Sequence[tuple[str, str, str]], more: str, *, css: str = "", flags: Sequence[str] = (), paid: bool = False) -> str:
    """One machine in one line that opens; `cells`: (label for a screen reader, class, HTML); `flags`: what must be seen without opening it."""
    dot = '<span class="sr-only"> (paid)</span>' if paid else ""
    told = "".join(f"<small>{flag}</small>" for flag in flags if flag)
    line = "".join(f'<span class="{style}"><span class="sr-only">{esc(label)}: </span>{value}</span>' for label, style, value in cells)
    return (f'<details class="row {css}" id="{esc(anchor)}" data-key="row-{esc(anchor)}"><summary class="cols"><span class="name"><b>{esc(title)}</b>{dot}{told}</span>'
            f'{line}<i class="go"></i></summary><div class="more">{more}</div></details>')


def _measured(share: float | None, words: str, *, paid: bool = False, pale: bool = False) -> str:
    """A figure at the end of its bar, or in words why there is none (`share` None)."""
    if share is None:
        return f'<span class="without">{esc(words)}</span>'
    return f'<span class="gauge{" pale" if pale else ""}">{_bar(share, "series c2" if paid else "series c1", warns=False)}</span><b class="num">{esc(words)}</b>'


class Standing(StrEnum):
    """Under which heading a machine stands: whether a job could start there now."""

    FREE = "Available now"
    BUSY = "Full"
    AWAY = "Not available"
    ASKS = "Opens when a job asks"


GROUP_OF: Mapping[pool_view.State, Standing] = {pool_view.State.FREE: Standing.FREE, pool_view.State.BUSY: Standing.BUSY}


def _step(speed: specs.OnGpu | None, own: specs.Record | None) -> str:
    """The time behind a machine's speed."""
    when = f", timed {datetime.fromtimestamp(own.at):%-d %b}" if own else ""
    return f"{speed.large_ms:.0f} ms for large networks, {speed.small_ms:.1f} ms for small ones{when}" if speed else ""


def _fastest(pool: pool_view.Pool) -> float:
    """The shortest step of any GPU here, which fills its bar."""
    return min((one.spec.gpu.large_ms for one in (*pool.machines, *(o for a in pool.accounts for o in a.offers)) if one.spec.gpu), default=1.0)


def _soon(terms: pool_view.Terms, today: date) -> str:
    """In a few words, that a machine is about to go; its opened row has the day."""
    left = (terms.ends - today).days if terms.ends else None
    return "being removed" if terms.leaving or left is None else f"ours until {terms.ends:%-d %b}" if left >= 0 else "was to go already"


def _speed_shown(speed: specs.OnGpu | None, unit: specs.OnGpu | None, fastest: float, without: str, *, paid: bool = False) -> str:
    return _measured(fastest / speed.large_ms, f"{unit.large_ms / speed.large_ms:.1f}×", paid=paid) if speed and unit else _measured(None, without)


def _machine_row(m: pool_view.Machine, queued: int, unit: specs.OnGpu | None, fastest: float, viewer: str, warn_days: float, root: str, now: datetime) -> str:
    known = bool(m.cores)
    others = "" if not m.others else "held by others" if m.gpus == 1 else f"{jobs_view.counted(m.others, 'GPU')} held by others"
    silent = m.state in {pool_view.State.SILENT, pool_view.State.OLD}
    todo = (f"<code>gpujobs-pool test {esc(m.name)}</code> says what is wrong. Jobs already there go on, but none can be sent until it answers." if m.state is pool_view.State.SILENT and m.host
            else "Look again in a minute." if m.state in BEING_ASKED else "")
    asked = _asked(m.read_at, now, silent) if known else ""
    in_line = queued + (max(0, m.waiting - m.ours_waiting) if m.host else 0)  # ours as the Queue page counts them, and those of others there
    waiting = f"{jobs_view.counted(in_line, 'job')} queued" if in_line else ""
    if queued:
        waiting = f'<a href="{esc(_jobs_at(root, state=QUEUED, machine=m.terms.title))}">{waiting}</a>'
    count = f"{m.gpus} × " if m.gpus > 1 else ""
    memory = f"{count}{m.gpu_gb or m.memory_gb:.0f} GB" if m.gpus and (m.gpu_gb or m.unified) else ""
    none = "" if not known else "none for jobs: only processor cores are lent" if m.lent else "none"
    gpu = f"{count}{esc(m.gpu or 'GPU')}{', works in the machine\'s memory' if m.unified and not m.gpu_gb else ''}" if m.gpus else none
    place = (f"{esc(m.name)}, " if m.terms.title != m.name else "") + (f"another cluster ({esc(m.host)})" if m.host else "fetches its jobs itself" if m.accel else "in this cluster")
    send = f"gpujobs-submit{f' --site {m.name}' if m.host or m.accel else ''}{f' --accel {m.accel}' if m.accel else ''}"
    going = _going(m.terms, warn_days, now.date())
    soon = m.terms.leaving or (m.terms.ends is not None and (m.terms.ends - now.date()).days <= warn_days)
    cores, free = f"{m.cores_free} of {m.cores}" if known else "", f"{m.memory_free_gb:.0f} of {m.memory_gb:.0f} GB" if known else ""
    blocked = m.state is pool_view.State.BUSY and m.gpus_free  # a GPU nobody can start on is not free
    gpus_free = esc(m.label) if blocked else f"{m.gpus_free} of {m.gpus}" if known and m.gpus else ""
    title, note = _name_and_note(m.terms.title)
    more = _dl(("Note", esc(note), False), ("Now", _badge(STATE_BADGES[m.state], m.label) + _under(_ticks(m.note), todo, asked if silent else "", _held_by(m.ours, root), others, waiting, "" if silent else asked), False),
               ("GPU", gpu, True), ("GPUs free", f"{m.gpus_free} of {m.gpus}" if blocked else "", False), ("GPU memory", memory, True), ("Cores free", cores, True), ("Memory free", free, True), ("Training step", _step(m.spec.gpu, m.spec.own), False),
               ("Who may use it", _who(m.terms, viewer), False), ("Where", place + going, False),
               ("What it is made of", f'<a href="{_spec_link(root, m.name)}">Specifications</a>', False)) + _to_type(send)
    without = "not timed" if m.gpus else "" if not known else "no GPU"
    return _row(m.name, title, (
        ("GPU", "wide", esc(m.gpu or "GPU") if m.gpus else ""), ("GPU memory", "wide r", memory),
        ("Speed", "speed", _speed_shown(m.spec.gpu if m.gpus else None, unit, fastest, without)),
        ("GPUs free", "gpus r", gpus_free), ("Cores free", "wide r", cores), ("Memory free", "wide r", free)),
        more, css="stale" if GROUP_OF.get(m.state, Standing.AWAY) is Standing.AWAY else "",
        flags=("" if m.state in GROUP_OF else esc(m.label),
               f"{in_line} queued" if in_line else "", _soon(m.terms, now.date()) if soon else ""))


def _step_heading(first: SpecRow | None) -> str:
    """`first`: the machine whose GPU counts as 1."""
    return f"Speed for large networks, {first.title} = 1" if first and first.spec.gpu else "Speed for large networks"


def _scrolling(label: str, table: str) -> str:
    """A table that a narrow window scrolls sideways, by keyboard too."""
    return f'<div class="table-wrap" tabindex="0" role="region" aria-label="{esc(label)}">{table}</div>'


def _columns_head(*labels: tuple[str, str]) -> str:
    return '<div class="cols head" aria-hidden="true">' + "".join(f'<span class="{css}">{esc(label)}</span>' for label, css in labels) + "<span></span></div>"


def _fleet(pool: pool_view.Pool, queued: Mapping[str, int], first: SpecRow | None, viewer: str, root: str, now: datetime) -> str:
    """Every machine under the heading that says whether a job could start there now."""
    if not pool.machines and not pool.accounts:
        return '<div class="empty"><strong>No machine is open to you</strong>Ask an admin, or add one of your own.</div>'
    unit, fastest = first.spec.gpu if first else None, _fastest(pool)
    rows: dict[Standing, list[str]] = {group: [] for group in Standing}
    for m in sorted(pool.machines, key=lambda m: (not m.gpus, m.spec.gpu.large_ms if m.gpus and m.spec.gpu else math.inf)):
        rows[GROUP_OF.get(m.state, Standing.AWAY)].append(_machine_row(m, queued.get(m.name, 0), unit, fastest, viewer, pool.ends_warn_days, root, now))
    for a in pool.accounts:  # one with as many machines open as it gives has no room either
        rows[Standing.BUSY if a.now[0] is pool_view.State.BUSY else Standing.ASKS].append(_account(a, unit, fastest, viewer, pool.ends_warn_days, root, now))
    head = _columns_head(("Machine", "name"), ("GPU", "wide"), ("GPU memory", "wide r"), (_step_heading(first), "speed wide"), ("Speed", "speed narrow"),
                         ("GPUs free", "gpus r"), ("Cores free", "wide r"), ("Memory free", "wide r"))
    soon = SOON if any(m.state in BEING_ASKED for m in pool.machines) or any(a.old or not (a.read_at or a.failure) for a in pool.accounts) else ""
    return f'<p class="scale narrow"><span>{esc(_step_heading(first))}</span></p><div class="fleet"{soon}>{head}' + "".join(
        f'<section class="group {group.name.lower()}"><h2>{group}</h2><div class="rows">{"".join(found)}</div></section>' for group, found in rows.items() if found) + "</div>"


def _spending(a: pool_view.Account, unit_name: str, root: str, today: date) -> str:
    """The jobs that use the account's credit, and how long it lasts at the present rate, when it would not last until it renews or expires."""
    if a.free:
        return ""
    days, until = a.lasts_days, min(((day - today).days for day in (a.renews, a.lapses) if day), default=None)
    lasts = "" if days is None or (until is not None and days > until) else (f'<p class="muted small">At the rate of the last {a.rate_days:g} days it lasts '
                                     f'{jobs_view.counted(round(days), "day") if days >= 1 else "under 1 day"}.</p>')
    jobs = "".join(
        f'<li>{_job_link(root, s.holder.job, s.holder.label, "")}: {s.used:.1f} {esc(unit_name)} used'
        f'{_under(_ticks(s.why), f"waits for its result: {esc(s.paid_why)}" if s.paid_why else "")}</li>' for s in a.spenders)
    return lasts + (f'<p class="meta">Jobs that use it</p><ul class="waits">{jobs}</ul>' if jobs else "")


def _account(a: pool_view.Account, unit: specs.OnGpu | None, fastest: float, viewer: str, warn_days: float, root: str, now: datetime) -> str:
    """One account at a service: a line that opens into its credit and each kind of machine with its price."""
    credit, unit_name = a.credit, a.credit.unit if a.credit else sites_view.UNIT
    stale = bool(a.failure) or a.old  # nothing can be opened while it does not answer
    free = a.left
    state, state_words = a.now

    used = "by project: " + ", ".join(f"{project} {amount:.1f}" for project, amount in a.used.items()) if a.used else ""
    promised = (f"how much of it is promised to queued jobs is not known: {a.promised_why}" if a.promised is None
                else f"{a.promised:.1f} of it promised to queued jobs, {max(credit.left - a.promised, 0.0):.1f} free" if a.promised and credit
                else "none of it promised to queued jobs") if credit else ""
    renews = f"{a.renews:%-d %b %Y}" if a.renews else "not known"
    left = (a.renews - now.date()).days if a.renews else None
    facts = [
        *([("Now", credit.note, "")] if credit and credit.note and not stale else []),
        ("Credit left", "no limit" if a.endless else f"{credit.left:.1f} {unit_name}" if credit else "not known", "" if a.endless else promised),
        *([] if a.endless or a.queues else [("Credit renews", renews, f"in {jobs_view.counted(left, 'day')}" if left else "today" if a.renews else "the service does not say, and nobody has told us" + (f"; the balance last went up {_clock(datetime.fromtimestamp(a.rose), now).lower()}" if a.rose else ""))]),
        *([("Credit expires", f"{a.lapses:%-d %b %Y}", f"in {jobs_view.counted(gone, 'day')}" if (gone := (a.lapses - now.date()).days) else "today")] if a.lapses else []),
        ("Jobs there now" if a.queues else "Machines open now", str(a.open_here - a.asked_here + a.open_lent), f"at most {a.places} at once" + (f"; {a.asked_here} asked for" if a.asked_here else "") + (f"; {a.open_lent} of them for people you lend the account to" if a.open_lent else "")),
        (f"Used in the last {a.days:g} days", f"{sum(a.used.values()):.1f} {unit_name}", used),
    ]
    title, note = _name_and_note(a.terms.title)
    told = (("Note", esc(note), False), *((label, f'<b class="num">{esc(value)}</b>{f"<span class=\"meta\">{esc(note)}</span>" if note else ""}', False) for label, value, note in facts),
            ("Who may use it", _who(a.terms, viewer) + _going(a.terms, warn_days, now.date()), False))
    asked = "; ".join(filter(None, (_asked(a.read_at, now, stale), "being asked now" if a.old or not (a.read_at or a.failure) else "")))
    how = f'<p class="muted small">{asked[:1].upper()}{asked[1:]}</p>' if asked else ""
    failure = f'<p class="notice err">{_ticks(a.failure)}</p>' if a.failure else ""
    normal = state in {pool_view.State.FREE, pool_view.State.BUSY}

    def offer(o: pool_view.Offer, anchor: str, name: str, first: Sequence[tuple[str, str, bool]] = (), rest: str = "", flag: str = "") -> str:
        paid = bool(o.rate) and not a.free
        cost = f"{o.rate:g} {esc(unit_name)} an hour <span class=\"small muted\">({'measured by a job' if o.measured else 'as its centre charges' if a.queues else 'from our price list, not measured yet'})</span>" if paid else "free of charge"
        lasts = "no limit" if a.endless or not o.rate else "not known" if free is None else _hours_left(free / o.rate)
        size = f"{f'{o.count} × ' if o.count > 1 else ''}{o.memory_gb:g} GB" if o.memory_gb else ""
        opened = f'{_badge(Kind.RUNNING, f"{len(o.ours) + len(o.lent)} open")} {"; ".join(filter(None, (_held_by(o.ours, root), f"for {esc(", ".join(o.lent))}" if o.lent else "")))}' if o.ours or o.lent else ""
        cores, memory, spec = str(o.cores), f"{o.ram_gb:g} GB", _spec_link(root, f"{a.name}-{o.name}")
        on_gpu = o.runs != site_config.Runs.CPU
        more = _dl(*first, ("Open now", opened, False), ("Cost", cost, False), ("Credit lasts", lasts, False), ("GPU memory", size, True), ("Cores", cores, False), ("Memory", memory, False), ("Training step", _step(o.spec.gpu, o.spec.own), False),
                   ("What it is made of", f'<a href="{spec}">Specifications</a>', False)) + _to_type(f"gpujobs-submit --site {a.name} --accel {o.name}{' --spend N' if a.capped else ''}") + rest
        return _row(anchor, name, (
            ("GPU", "wide", esc(pool_view.gpu_name(o.spec.gpu.name) if o.spec.gpu else o.name) if on_gpu else ""), ("GPU memory", "wide r", size),
            ("Speed", "speed", _speed_shown(o.spec.gpu, unit, fastest, "not timed" if on_gpu else "no GPU", paid=paid)),
            ("GPUs free", "gpus r", ""), ("Cores free", "wide r", ""), ("Memory free", "wide r", "")), more, css="stale" if stale else "", flags=(f"{len(o.ours) + len(o.lent)} open" if opened else "", flag), paid=paid)

    if len(a.offers) == 1:  # the service is that machine: one row tells of both
        return offer(a.offers[0], a.name, title, told, _spending(a, unit_name, root, now.date()) + how + failure,
                     (f"{credit.left:.1f} {esc(unit_name)} left" + (", at the limit" if state is pool_view.State.BUSY else "")) if credit and not a.endless and normal else "" if normal else esc(state_words))
    left = "no limit" if a.endless else f"{credit.left:.1f} {unit_name} left" if credit else "not known"
    kinds = f'{"no cost" if a.free else "<i class=\"dot paid\"></i>paid"}, {esc(left)}'
    said = f"{kinds}, {a.open_here + a.open_lent} open, the limit" if state is pool_view.State.BUSY else kinds if normal else state_words
    ranked = sorted(a.offers, key=lambda o: o.spec.gpu.large_ms if o.spec.gpu else math.inf)
    return (
        f'<details class="service{" stale" if stale else ""}" id="{esc(a.name)}" data-key="service-{esc(a.name)}" data-wide><summary><b>{esc(title)}</b><span class="{"" if normal else "warns"}">{said if normal else esc(said)}</span><i class="go"></i></summary>{failure}'
        f'<details class="row account" data-key="credit-{esc(a.name)}"><summary><b>Credit and use</b><i class="go"></i></summary><div class="more">{_dl(*told)}{_spending(a, unit_name, root, now.date())}{how}</div></details>'
        + "".join(offer(o, f"{a.name}-{o.name}", o.name) for o in ranked) + "</details>")


def _hours_left(hours: float) -> str:
    return f"{hours:.0f} h" if hours >= 1 else "under 1 h" if hours else "none free"


def _private_card(backend: Backend) -> str:
    """For an admin: which machines others have added for themselves; "" for anyone else, and when there are none."""
    found = backend.private() if backend.is_admin(backend.viewer()) else []
    if not found:
        return ""
    rows = "".join(f'<tr><td class="lead">{esc(one.name)}</td><td class="inline" data-k="kind">{esc(one.kind)}</td><td class="inline" data-k="whose">{esc(one.owner)}</td></tr>'
                   for one in found)
    table = f'<table class="stack">{_head(("Machine", ""), ("Kind", ""), ("Whose", ""))}<tbody>{rows}</tbody></table>'
    return ('<section class="card" aria-labelledby="h-private"><div class="card-head"><h2 id="h-private">Machines people have added for themselves</h2>'
            f'<span class="meta">admins only; each serves its owner, and those they lend it to</span></div>{_scrolling("Machines people have added for themselves", table)}</section>')


def machines_page(backend: Backend, root: str = "") -> str:
    """Every machine the viewer may use (D68)."""
    pool, now, viewer = backend.pool() or pool_view.Pool(problems=("the site file cannot be read, so no machine is known",)), backend.now(), backend.viewer()
    first = _unit(_spec_rows(pool))
    body = _template("machines.html").substitute(
        updated=now.strftime("%H:%M:%S"),
        problems=_alert_card("A machine of yours is not used: correct its file, or delete it", list(pool.problems)) + _alert_card(OPEN_ELSEWHERE, _elsewhere_open(backend)),
        machines=_fleet(pool, Counter(str(r["line"]) for r in _all_rows(backend, now) if r["kind"] == Kind.WAITING), first, viewer, root, now),
        storages="".join(f'<p class="muted small">{esc(line)}</p>' for line in pool.storages),
        private=_private_card(backend),
    )
    return _page(backend, "Machines", body, root=root, tab=Tab.MACHINES)


# --- specifications page ---------------------------------------------------------------------------------------------

class By(StrEnum):
    """What the machines are ranked by, as the page's address says it."""

    LARGE = "large"
    SMALL = "small"
    CORES = "cores"
    MEMORY = "memory"


#: what the switch calls each
BY_WORDS: Mapping[By, str] = {By.LARGE: "Large networks", By.SMALL: "Small networks", By.CORES: "On processors", By.MEMORY: "Most GPU memory"}
#: The same in a machine's opened lines, where "on processors on 2 threads" would not read.
LINE_WORDS: Mapping[By, str] = {**BY_WORDS, By.CORES: "Without a GPU"}


@dataclass(frozen=True)
class SpecRow:
    """A machine, or one kind of machine at a service, on the Specifications page."""

    anchor: str
    title: str
    cost: str  # in words; "": nothing
    spec: pool_view.Spec
    gpus: int  # that jobs may have
    gpu: str
    gpu_gb: float | None  # each GPU's own memory; None: not known, or it has none of its own
    unified: bool
    cores: int  # that jobs may have; 0: not known now
    memory_gb: float
    known: bool = True  # False: it has not answered yet, so what it has is not known
    room_gb: float | None = None  # what a job on one GPU has for its model and data

    @property
    def counted_in(self) -> str:
        """What a job's processors are: threads where it gets more of them than there are cores. Several machines behind one name have
        more cores than the one that was read, so its cores must have threads too."""
        kinds = self.spec.facts.cores if self.spec.facts else ()
        cores = sum(kind.number for kind in kinds)
        return "thread" if self.cores > cores and sum(kind.threads for kind in kinds) > cores else "core"


def _spec_link(root: str, anchor: str) -> str:
    return f"{root}{Tab.SPECIFICATIONS}#{esc(anchor)}"


def _unit(rows: list[SpecRow]) -> SpecRow | None:
    """The machine whose GPU counts as 1: the first that was timed itself; those of this slurm come first, paid ones last."""
    return next((row for row in rows if row.spec.gpu and not row.spec.gpu_on), None) or next((row for row in rows if row.spec.gpu), None)


def _spec_rows(pool: pool_view.Pool) -> list[SpecRow]:
    rows = [SpecRow(m.name, _name_and_note(m.terms.title)[0], "", m.spec, m.gpus, m.gpu, m.gpu_gb, m.unified, m.cores, m.memory_gb,
                    bool(m.gpus or m.cores or m.spec.facts), room_gb=m.gpu_gb or (m.memory_gb if m.unified else None)) for m in pool.machines]
    return rows + [
        SpecRow(f"{a.name}-{o.name}", _name_and_note(a.terms.title)[0] + (f" {o.name}" if len(a.offers) > 1 else ""), f"costs {o.rate:g} credit units an hour" if o.rate and not a.free else "", o.spec, o.count if o.runs != site_config.Runs.CPU else 0,
                pool_view.gpu_name(o.spec.gpu.name) if o.spec.gpu else o.name, o.memory_gb or None, False, o.cores, o.ram_gb, room_gb=o.memory_gb or None)
        for a in pool.accounts for o in sorted(a.offers, key=lambda o: o.rate)]


def _published(row: SpecRow) -> specs.Published:
    """What others say of its GPU, whether or not it was timed here."""
    cards = row.spec.facts.cards if row.spec.facts else ()
    name = cards[0].name if cards else row.spec.gpu.name if row.spec.gpu else ""
    return specs.published().get(name, specs.Published()) if row.gpus else specs.Published()


def _gpu_memory_speed(row: SpecRow) -> str:
    """What the GPU reached in its memory, of what its maker states."""
    reached, stated = row.spec.gpu.gb_s if row.gpus and row.spec.gpu else None, _published(row).memory_gb_s
    if reached:
        return f"memory speed {reached:,.0f}{f' of {stated:,.0f}' if stated else ''} GB/s"
    return f"memory speed up to {stated:,.0f} GB/s" if stated else ""


def _core_speed(row: SpecRow) -> str:
    """How fast the cores that jobs get can run: those that were timed, for a machine that lends only some of its kinds."""
    kinds = [kind for kind in (row.spec.facts.cores if row.spec.facts else ()) if kind.ghz]
    timed = row.spec.cores.one_core_ms if row.spec.cores else {}
    fastest = max([kind for kind in kinds if _mhz(kind) in timed] or kinds, key=lambda kind: kind.ghz or 0.0, default=None)
    return f"{'' if fastest.base else 'up to '}{fastest.ghz:.1f} GHz" if fastest else ""


def _mhz(kind: specs.CoreKind) -> str:
    """What the time of one core of this kind is kept under; the service that tells only the usual clock has one kind."""
    return "0" if kind.base or not kind.ghz else str(round(kind.ghz * specs.MHZ_PER_GHZ))


def _figure_by(row: SpecRow, by: By) -> float | None:
    """What a machine is ranked by, more being better: steps in a millisecond, or GB."""
    gpu = row.spec.gpu if row.gpus else None
    if by is By.MEMORY:
        return row.room_gb if row.gpus else None
    if by is By.CORES:
        return 1 / row.spec.cores.small_ms if row.spec.cores else None
    return (1 / (gpu.large_ms if by is By.LARGE else gpu.small_ms)) if gpu else None


def _spec_more(row: SpecRow, firsts: Mapping[By, SpecRow | None]) -> str:
    """Everything known of one machine, for the row that opens."""
    spec, own, timed = row.spec, row.spec.own, row.spec.cores
    kinds = spec.facts.cores if spec.facts else ()
    alone = timed.one_core_ms if timed else {}

    def against(by: By) -> str:
        first, one = firsts[by], _figure_by(row, by)
        other = _figure_by(first, by) if first else None
        few = f" on {jobs_view.counted(timed.cores, row.counted_in)}" if by is By.CORES and timed and timed.cores < measure.CORES else ""
        return f"{LINE_WORDS[by]}{few}: {one / other:.1f}× {esc(first.title)}, {1 / one:,.{0 if by is By.CORES else 1}f} ms" if first and one and other else ""

    size = f", {row.gpu_gb:.0f} GB{' each' if row.gpus > 1 else ''}" if row.gpu_gb else ", shared memory" if row.unified else ""
    gpu = f"{f'{row.gpus} × ' if row.gpus > 1 else ''}{esc(row.gpu or 'GPU')}{size}" if row.gpus else "none for jobs" if row.known else ""
    whose = " and ".join(dict.fromkeys(filter(None, (spec.gpu_on, spec.cores_on))))
    when = f"{datetime.fromtimestamp(own.at):%-d %b %Y}" if own else f"no: figures of {esc(whose)}, which has the same parts" if whose else "not yet" if row.known else "not read yet"
    driver = own.facts.cards[0].driver if own and own.facts.cards else ""
    with_what = ", ".join(filter(None, (f"PyTorch {esc(own.torch)}" if own and own.torch else "", f"driver {esc(driver)}" if driver else "")))
    unsteady = f"rounds differed by up to {100 * (own.spread - 1):.0f}%" if own and own.spread > specs.DISTURBED else ""
    others = _published(row)
    said = "".join(f'<div><a href="{esc(source)}">{figure:,.0f} {unit}</a></div>' for figure, unit, source in (
        (others.memory_gb_s, "GB/s", others.memory_source), (others.tokens_s, "tokens/s", others.tokens_source)) if figure)
    each = _under(*(f"{kind.number} × {esc(kind.name or 'core')}{f', {kind.ghz:.1f} GHz' if kind.ghz else ''}"
                    f"{f', {alone[_mhz(kind)]:.0f} ms a step alone' if _mhz(kind) in alone else ''}" for kind in kinds))
    whole = f"{spec.facts.memory_gb:.0f} GB in the whole machine" if spec.facts and spec.facts.memory_gb else ""
    cores = ", ".join(filter(None, (jobs_view.counted(row.cores, row.counted_in) if row.cores else "", _core_speed(row))))
    return _dl(("GPU", gpu + _under(_gpu_memory_speed(row)), False), ("Processor", cores + each, False),
               ("Memory", (f"{row.memory_gb:.0f} GB" if row.memory_gb else "") + _under(f"speed {spec.copy_gb_s:.0f} GB/s" if spec.copy_gb_s else "", whole), False),
               ("Training step", "".join(f"<div>{told}</div>" for one in (By.LARGE, By.SMALL, By.CORES) if (told := against(one))), False),
               ("Cost", esc(row.cost), False), ("Published", said, False), ("Timed", when + _under(with_what, unsteady, _ticks(spec.note)), False))


def _ranking(rows: list[SpecRow], by: By) -> str:
    """The machines by one measure, the best first; one without a figure says why, last."""
    firsts = {one: _first_by(rows, one) for one in By}
    first, figures = firsts[by], {row.anchor: _figure_by(row, by) for row in rows}
    top, one = max((f for f in figures.values() if f), default=1.0), (figures[first.anchor] if first else None) or 1.0

    def line(row: SpecRow) -> str:
        figure, lent = figures[row.anchor], row.spec.cores_on if by is By.CORES else "" if by is By.MEMORY else row.spec.gpu_on
        without = "not read yet" if not row.known else "no GPU" if not row.gpus and by is not By.CORES else "not known" if by is By.MEMORY else "not timed"
        size = (f"{f'{row.gpus} × ' if row.gpus > 1 else ''}{row.gpu_gb or row.memory_gb:.0f} GB" if row.gpu_gb or row.unified else "") if row.gpus else ""
        words = without if figure is None else size or f"{figure:.0f} GB" if by is By.MEMORY else f"{figure / one:.1f}×"
        return _row(row.anchor, row.title, (
            (BY_WORDS[by], "speed", _measured(figure / top if figure else None, words, paid=bool(row.cost), pale=bool(lent))),
            ("GPU", "wide", esc(row.gpu or "GPU") if row.gpus else ""), ("GPU memory", "wide r", "" if by is By.MEMORY else size),
            ("Cores", "wide r", str(row.cores or "")), ("Memory", "wide r", f"{row.memory_gb:.0f} GB" if row.memory_gb else "")), _spec_more(row, firsts), paid=bool(row.cost))

    said = "Memory one GPU has for a job" if by is By.MEMORY else f"Speed of a training step, {first.title} = 1" if first else "Speed of a training step: none timed yet"
    pale = "; pale: from a machine with the same parts" if any((r.spec.cores_on if by is By.CORES else r.spec.gpu_on) and figures[r.anchor] for r in rows) and by is not By.MEMORY else ""
    head = _columns_head(("Machine", "name"), ("", "speed"), ("GPU", "wide"), ("" if by is By.MEMORY else "GPU memory", "wide r"), ("Cores", "wide r"), ("Memory", "wide r"))
    key = '<span><i class="dot paid"></i>paid</span>' if any(row.cost for row in rows) else ""
    ranked = sorted(rows, key=lambda row: (-(figures[row.anchor] or 0.0), not row.gpus))
    unfigured = [row for row in ranked if figures[row.anchor] is None]
    below = "" if not unfigured else (f'<details class="unfigured" data-key="unfigured"><summary><span>No figure: {esc(" · ".join(row.title for row in unfigured))}</span>'
                                      f'<i class="go"></i></summary>{"".join(map(line, unfigured))}</details>')
    listed = "".join(line(row) for row in ranked if figures[row.anchor] is not None)
    return f'<p class="scale"><span>{esc(said + pale)}</span>{key}</p><div class="fleet specs">{head}<div class="rows">{listed}{below}</div></div>'


def _first_by(rows: list[SpecRow], by: By) -> SpecRow | None:
    """The machine that counts as 1: the same for every measure where it has the figure."""
    unit = _unit(rows)
    return unit if unit and _figure_by(unit, by) else next((row for row in rows if _figure_by(row, by)), None)


def _set_words(shape: tuple[int, ...]) -> str:
    """How large the networks of a timed set are."""
    count, width, _, inputs, layers = shape
    sizes = [inputs, *[width] * layers, 1]
    weights = sum((before + 1) * after for before, after in zip(sizes, sizes[1:], strict=False))
    return f"{count} at once, {float(f'{weights:.2g}'):,.0f} weights each"


def specifications_page(backend: Backend, query: Mapping[str, list[str]], root: str = "") -> str:
    """What every machine the viewer may use is made of, ranked by the measure chosen (D73)."""
    pool = backend.pool() or pool_view.Pool(problems=("the site file cannot be read, so no machine is known",))
    rows, asked = _spec_rows(pool), _first(query, "by")
    by = By(asked) if asked in set(By) else By.LARGE
    body = _template("specifications.html").substitute(
        problems=_alert_card("A machine of yours is not used: correct its file, or delete it", list(pool.problems)),
        switch="".join(f'<a href="{root}{Tab.SPECIFICATIONS}?by={one}" aria-current="{"true" if one is by else "false"}">{words}</a>' for one, words in BY_WORDS.items()),
        table=_ranking(rows, by) if rows else '<div class="empty"><strong>No machine is open to you</strong>Ask an admin, or add one of your own.</div>',
        small=_set_words(measure.SMALL), large=_set_words(measure.LARGE), cores=measure.CORES, rounds=measure.ROUNDS,
    )
    return _page(backend, "Specifications", body, root=root, tab=Tab.SPECIFICATIONS)


@dataclass(frozen=True)
class PartTimeState:
    """What slurm says about one part-time node, for its card."""

    closed: bool
    reason: str
    free_mb: int | None
    resume_jobs: int  # `resume` jobs running there: what "give me my machine back" requeues
    extra: Mapping[str, object]  # the limits the page set (the node's `Extra` JSON), {} for none
    copied_at: int | None = None  # when the agent last copied this machine's job state here (epoch s); None: never


def _available_mb(comment: object) -> int | None:
    """The memory the node's health check last read (MB available), which it leaves in the node's comment; None for
    none. Not slurm's `free_mem`, which leaves out the cache the limits count as free."""
    found = node_check.read_comment(comment).get("available_mb")
    return None if found is None else int(found)


def _reading(comment: object) -> dict[str, float]:
    """What `machine_use` gives (and the card reading's keys), from the reading a machine's own health check left in its
    comment."""
    found = node_check.read_comment(comment)
    if not {"available_mb", "total_mb", "cores", "cores_busy"} <= found.keys():
        return {}
    return {"mem_total": found["total_mb"] * 1_000_000, "mem_used": (found["total_mb"] - found["available_mb"]) * 1_000_000,
            "cores": found["cores"], "cores_busy": found["cores_busy"],
            **{key: found[key] for key in gpu_jobs.CardKey if key in found}}


def _part_time_state(names: list[str]) -> dict[str, PartTimeState]:
    """The nodes' state from `scontrol show node --json`, and each one's running `resume` jobs from the JSON queue."""
    queue = gpu_jobs.read_queue() or []
    try:
        nodes = json.loads(jobs_view.run_command(["scontrol", "show", "node", ",".join(names), "--json"]))["nodes"]
    except (ValueError, KeyError, TypeError):
        return {}
    out: dict[str, PartTimeState] = {}
    copied = agent.read_copied()
    for node in nodes:
        name = str(node.get("name"))
        try:
            extra = json.loads(str(node.get("extra") or ""))
        except ValueError:
            extra = None
        states = node.get("state") or []
        listed = [job.name for job in queue if job.state == gpu_jobs.State.RUNNING and job.node == name]
        out[name] = PartTimeState(
            closed=any(flag in states for flag in ("DRAIN", "DOWN")), reason=str(node.get("reason") or ""),
            free_mb=_available_mb(node.get("comment")),
            resume_jobs=sum(gpu_jobs.class_of(job) is gpu_jobs.JobClass.RESUME for job in listed),
            extra=extra if isinstance(extra, dict) else {},
            copied_at=copied.get(name),
        )
    return out


def _gb(megabytes: float) -> str:
    return f"{megabytes / (GB / MB):g}"


def _field(label: str, name: str, value: object, unit: str, kind: str = "number") -> str:
    step = ' step="any" min="0"' if kind == "number" else ""
    return (f'<label class="field">{esc(label)} <input name="{name}" type="{kind}"{step} value="{esc(value)}" '
            f'aria-describedby="unit-{name}"> <span id="unit-{name}" class="meta">{esc(unit)}</span></label>')


def _fact(label: str, value: str) -> str:
    return f'<div class="pt-fact"><span class="meta">{esc(label)}</span><b class="num">{esc(value)}</b></div>'


def _copied_fact(state: PartTimeState, shared: bool) -> str:
    if shared:
        return '<div class="pt-fact"><span class="meta">Job state</span><b>read from the shared state directory</b></div>'
    when = "never" if state.copied_at is None else datetime.fromtimestamp(state.copied_at).strftime("%a %-d %b %H:%M:%S")  # noqa: DTZ006 - local
    return _fact("Job state last copied from this machine:", when)


def _lent_control(node: site_config.Node, state: PartTimeState | None, shared: bool = False) -> str:
    """A lent machine's switch and its give-back button, and behind one line its node name, facts and limits."""
    name = esc(node.name)
    if state is None:
        return f'<p class="meta">Slurm does not answer for this machine ({name}).</p>'
    close_mb = state.extra.get("close_below_mb", node.close_below_mb)
    push_mb = state.extra.get("push_back_below_mb", node.push_back_below_mb)
    free = "unknown" if state.free_mb is None else _size(state.free_mb * MB)
    why = f'<div class="why">{esc(state.reason)}</div>' if state.reason else ""
    jobs_memory = "" if node.jobs_memory_gb is None else node.jobs_memory_gb
    return (
        f'{why}<div class="actions">'
        f'<label class="check"><input type="checkbox" data-part-time="switch" data-node="{name}"'
        f'{"" if state.closed else " checked"}> Accept jobs</label>'
        f'<button type="button" class="danger" data-part-time="give_back" data-node="{name}" data-title="{esc(node.access.title or node.name)}" '
        f'data-jobs="{state.resume_jobs}">Give it back</button></div>'
        f'<details class="limits" data-key="limits-{name}"><summary>limits</summary>'
        f'<div class="pt-facts">' + _fact("Node name", node.name) + _fact("Memory available", free)
        + _fact("Jobs running here", str(state.resume_jobs)) + _copied_fact(state, shared) + '</div>'
        '<div class="pt-settings">'
        f'<form class="pt-group" data-part-time="thresholds" data-node="{name}"><h4>When to step aside</h4>'
        "<p class=\"meta\">When the machine's available memory falls below the first limit it closes to new jobs; below the "
        "second, running jobs are sent back to the queue.</p><div class=\"pt-fields\">"
        + _field("Close below", "close_below_gb", _gb(close_mb), "GB available")  # type: ignore[arg-type]
        + _field("Push jobs back below", "push_back_below_gb", _gb(push_mb), "GB available")  # type: ignore[arg-type]
        + '</div><button type="submit">Save limits</button></form>'
        f'<form class="pt-group" data-part-time="resources" data-node="{name}"><h4>What jobs may use</h4>'
        '<p class="meta">The memory and cores slurm may give to jobs; the rest stays yours.</p><div class="pt-fields">'
        + _field("Memory for jobs", "jobs_memory_gb", jobs_memory, "GB (empty: all)")
        + _field("Cores kept for you", "keep_cpus", node.keep_cpus or "", "e.g. 0-11", "text")
        + '</div><button type="submit">Save resources</button></form></div></details>'
    )


class MaintenanceState(StrEnum):
    """The `state` a site's restart slot writes in its status file (`[maintenance] status_file`, D43)."""

    NONE = "none"
    PLANNED = "planned"
    SKIPPED = "skipped"
    RUNNING = "running"
    FAILED = "failed"
    DONE = "done"


class MaintenanceAction(StrEnum):
    """What the maintenance banner's buttons ask the restart slot for."""

    RESTART_NOW = "restart_now"
    SKIP_WEEK = "skip_week"


#: A status not rewritten for this long is unavailable, never "nothing waits" (a slot rewrites it every 15 minutes).
MAINTENANCE_STALE_S = 3600
#: A status written this far in the future is believed (clock steps); further is unavailable too.
CLOCK_SLACK_S = 60
MAINTENANCE_WORDS = {
    MaintenanceState.PLANNED: "A restart is planned",
    MaintenanceState.SKIPPED: "This week's restart is skipped",
    MaintenanceState.RUNNING: "The restart window is running",
    MaintenanceState.FAILED: "The last restart window failed",
}


@dataclass(frozen=True)
class MaintenanceStatus:
    """The restart slot's status file, checked field by field: another program wrote it."""

    state: MaintenanceState
    updated: int
    planned_at: int | None
    waiting: tuple[str, ...]  # one plain line per update that waits
    detail: str

    @classmethod
    def parse(cls, raw: Mapping[str, object] | None, now: float) -> MaintenanceStatus | None:
        """None when the file is missing, not the agreed shape, stale or from the future."""
        if not isinstance(raw, dict):
            return None
        updated, planned, waiting = raw.get("updated"), raw.get("planned_at"), raw.get("waiting")
        if type(updated) is not int or not now - MAINTENANCE_STALE_S <= updated <= now + CLOCK_SLACK_S:
            return None
        if planned is not None and type(planned) is not int:
            return None
        if not isinstance(waiting, list) or not all(isinstance(w, dict) and isinstance(w.get("summary"), str) for w in waiting):
            return None
        try:
            state = MaintenanceState(str(raw.get("state")))
        except ValueError:
            return None
        detail = raw.get("detail")
        return cls(state, updated, planned, tuple(w["summary"] for w in waiting), detail if isinstance(detail, str) else "")


def _levels_note(backend: Backend) -> str:
    """For everyone, on a site with `pause_lower_levels` (D59): one line under the queue on what a level does, which opens
    to the rule in plain words. Names no user: that some people's jobs have a floor is only said to exist."""
    site = backend.site()
    if site is None or not site.pause_lower_levels:
        return ""
    floors = [str(level) for level in sorted(set(site.priority_users.values()), key=levels.BAND.__getitem__)]
    rules = [
        "The levels of priority are low, normal and high. Within a level, the older job goes first.",
        ("When a CPU job is short of cores, running CPU jobs of a lower level are paused for it. They lose no work, and "
         "carry on once it has finished and their cores are free."),
        "When it is short of memory, lower-level CPU jobs that can continue from a checkpoint go back to the queue instead.",
        "Lower-level CPU jobs still waiting may be held until it has started. They are released by themselves.",
        ("On the GPU, a running low job that can continue from a checkpoint goes back in the line when that lets a normal or high job "
         f"start, then runs at least {site.tuning.moved_again_after_s / 60:.0f} minutes before it can be moved again. Normal and high GPU jobs are never moved "
         "for one another."),
        "Urgent and service jobs are never paused this way.",
    ]
    if floors:
        rules.append(f"Some people's jobs count as at least {' or '.join(floors)}, whatever level they asked for.")
    return ('<details class="levels"><summary>Higher priority goes first. A running CPU job of a lower one may be paused for '
            f"one, and carries on afterwards.</summary><ul>{''.join(f'<li>{esc(rule)}</li>' for rule in rules)}</ul></details>")


def _maintenance_card(backend: Backend) -> str:
    """The admins' banner for updates that wait for a restart (D43): what waits, when, and two buttons that leave a
    request for the site's restart slot. "" for anyone else, for a site without `[maintenance]`, and when nothing
    waits; an unreadable or stale status says so instead of looking like nothing waits."""
    site = backend.site()
    if site is None or site.maintenance is None or not backend.is_admin(backend.viewer()):
        return ""
    status = MaintenanceStatus.parse(backend.maintenance_status(site.maintenance.status_file), backend.now().timestamp())
    head = '<section class="card" aria-labelledby="h-maintenance"><div class="card-head"><h2 id="h-maintenance">Updates waiting for a restart</h2>'
    if status is None:
        return (head + '<span class="meta">admins only</span></div><div class="card-body"><p>Maintenance status unavailable: the '
                "restart slot's status file is missing, not readable or more than an hour old.</p></div></section>")
    if not status.waiting and status.state not in (MaintenanceState.RUNNING, MaintenanceState.FAILED):
        return ""
    when = MAINTENANCE_WORDS.get(status.state, "Updates wait for a restart")
    if status.state is MaintenanceState.PLANNED and status.planned_at is not None:
        when += f" for {datetime.fromtimestamp(status.planned_at):%a %d %b %H:%M}"  # noqa: DTZ006 - the box's local time
    # A plan's `detail` is a whole sentence with its own date, and may say that no restart is needed.
    detail_leads = status.state is MaintenanceState.PLANNED and bool(status.detail)
    lead, note = (status.detail, "") if detail_leads else (f"{when}.", status.detail)
    buttons = []
    if status.waiting and status.state is not MaintenanceState.RUNNING:
        buttons.append('<button type="button" class="danger" data-maintenance="restart_now" data-detail="The restart slot holds waiting '
                       'jobs, waits for running ones to end, installs what waits and restarts the machine. It uses up this '
                       "week's slot.\">Restart now</button>")
    if status.state is MaintenanceState.PLANNED:
        buttons.append('<button type="button" data-maintenance="skip_week">Skip this week</button>')
    if buttons and not backend.can_write(site.maintenance.request_dir):
        buttons = ['<p class="muted">You cannot leave requests: the restart slot\'s request folder is not writable for you.</p>']
    items = "".join(f"<li>{esc(line)}</li>" for line in status.waiting)
    return (head + f'<span class="meta">admins only</span></div><div class="card-body"><p>{esc(lead)}</p>'
            + (f"<ul>{items}</ul>" if items else "") + (f'<p class="muted">{esc(note)}</p>' if note else "")
            + (f'<div class="actions">{"".join(buttons)}</div>' if buttons else "")
            + '<div id="maintenance-result" class="notice" role="status"></div></div></section>')


def maintenance_request(backend: Backend, action: str) -> dict[str, object]:
    """Leave a request for the site's restart slot (`<request_dir>/<viewer>-<ns>-<action>.json`). The file is the
    viewer's own, which is how the slot knows who asked; it decides, and logs its verdict."""
    site = backend.site()
    if site is None or site.maintenance is None:
        raise Refused("404 Not Found", "this site has no restart slot")
    viewer = backend.viewer()
    if not backend.is_admin(viewer):
        raise Refused("403 Forbidden", "only an admin asks for a restart")
    try:
        kind = MaintenanceAction(action)
    except ValueError:
        raise Refused("404 Not Found", "no such action") from None
    try:
        gpu_jobs.write_json(Path(site.maintenance.request_dir) / f"{viewer}-{time.time_ns()}-{kind}.json",
                            {"action": kind.value, "at": int(time.time())})
    except OSError as exc:
        return {"ok": False, "output": f"could not leave the request: {exc}"}
    return {"ok": True, "output": "Request left; the restart slot decides (its decisions log says what it did)."}


#: The request fields each part-time action may carry; anything else the page was sent is dropped.
PART_TIME_FIELDS = {
    agent.PartTimeAction.THRESHOLDS: ("close_below_gb", "push_back_below_gb", "mains_only"),
    agent.PartTimeAction.RESOURCES: ("jobs_memory_gb", "keep_cpus"),
}


def part_time_request(backend: Backend, node: str, action: str, body: Mapping[str, object]) -> dict[str, object]:
    """Leave a request for the agent (`requests/part_time-<node>-<ns>.json`); it checks the writer is an admin too.
    The file is the viewer's own, which is how the agent knows who asked."""
    site = backend.site()
    if site is None or node not in {n.name for n in site.part_time_nodes}:
        raise Refused("404 Not Found", "no such part-time machine")
    if not backend.is_admin(backend.viewer()):
        raise Refused("403 Forbidden", "only an admin changes a part-time machine")
    try:
        kind = agent.PartTimeAction(action)
    except ValueError:
        raise Refused("404 Not Found", "no such action") from None
    payload = {"action": kind.value, **{k: body[k] for k in PART_TIME_FIELDS.get(kind, ()) if k in body}}
    if any(isinstance(v, float) and not math.isfinite(v) for v in payload.values()):  # JSON's NaN and Infinity
        raise Refused("400 Bad Request", "numbers must be finite")
    try:
        gpu_jobs.write_json(backend.requests_dir / f"part_time-{node}-{time.time_ns()}.json", payload)
    except OSError as exc:
        return {"ok": False, "output": f"could not leave the request: {exc}"}
    return {"ok": True, "output": "the agent applies it within a few seconds"}


def _check_post(environ: Mapping[str, object]) -> None:
    """The cross-site and content-type defences every action goes through."""
    if environ.get("REQUEST_METHOD") != "POST":
        raise Refused("403 Forbidden", "POST only")
    if str(environ.get("CONTENT_TYPE", "")).split(";")[0].strip().lower() != JSON_TYPE:
        raise Refused("403 Forbidden", "Content-Type must be application/json")
    origin = str(environ.get("HTTP_ORIGIN", ""))
    host = str(environ.get("HTTP_HOST", ""))
    if not origin or not host or urlsplit(origin).netloc != host:
        raise Refused("403 Forbidden", "Origin must be present and match Host")


def _read_json(environ: Mapping[str, object]) -> dict[str, object]:
    try:
        length = int(str(environ.get("CONTENT_LENGTH") or 0))
    except ValueError:
        length = -1
    if length < 0:
        raise Refused("400 Bad Request", "Content-Length must be a non-negative integer")
    if length > MAX_BODY:
        raise Refused("413 Payload Too Large", f"body is larger than {MAX_BODY} bytes")
    try:
        data = json.loads(environ["wsgi.input"].read(length) or b"{}")  # type: ignore[attr-defined]
    except (ValueError, KeyError, UnicodeDecodeError):
        raise Refused("400 Bad Request", "body must be JSON") from None
    if not isinstance(data, dict):
        raise Refused("400 Bad Request", "body must be a JSON object")
    return data


def _pause_options(body: Mapping[str, object]) -> list[str]:
    """The pause dialog's answer as `pause.py` options, which judges them (and refuses a pause with no end). A text goes in
    as `--option=text`, so it can never be read as an option of its own, and there is no shell."""
    options = ["--lose-progress"] if body.get("lose_progress") is True else []
    if body.get("open_ended") is True:
        options.append("--open-ended")
    minutes = body.get("until_minutes")
    if isinstance(minutes, int) and not isinstance(minutes, bool) and minutes > 0:
        options.append(f"--until-time=+{minutes}m")
    for key, option in (("until_done", "--until-done"), ("reason", "--reason")):
        text = body.get(key)
        if isinstance(text, str) and text.strip():
            options.append(f"{option}={text.strip()}")
    return options


def run_action(backend: Backend, action: str, job_id: str, body: Mapping[str, object] | None = None, *, dry_run: bool = False) -> dict[str, object]:
    """Run one tool for one validated job id. Only the id and the pause dialog's answer ever reach argv."""
    tool = "pause" if action == PREVIEW else action
    argv = [backend.python, str(backend.slurm_dir / f"{tool}.py"), job_id]
    if action == Action.PAUSE and body:
        argv += _pause_options(body)
    if dry_run:
        argv.append("--dry-run")
    code, output = backend.run(argv)
    return {"ok": code == 0, "output": output}


def _json(payload: object) -> tuple[str, str, bytes]:
    return "200 OK", JSON_TYPE, json.dumps(payload).encode()


def _api(backend: Backend, environ: Mapping[str, object], path: str, query: Mapping[str, list[str]]) -> tuple[str, str, bytes]:
    if path == "/api/jobs":
        return _json({"jobs": job_rows(backend)})
    if match := ROUTE_PART_TIME.fullmatch(path):
        _check_post(environ)
        return _json(part_time_request(backend, match[1], match[2], _read_json(environ)))
    if match := ROUTE_MAINTENANCE.fullmatch(path):
        _check_post(environ)
        _read_json(environ)  # the body is checked like every action's, and carries nothing
        return _json(maintenance_request(backend, match[1]))
    match = ROUTE_API.fullmatch(path)
    if not match:
        raise Refused("404 Not Found", "no such route")
    job_id, verb = match.groups()
    if verb in {a.value for a in Action}:
        _check_post(environ)
        if not JOB_ID.fullmatch(job_id):
            raise Refused("403 Forbidden", "job id must be digits")
        return _json(run_action(backend, verb, job_id, _read_json(environ)))
    if environ.get("REQUEST_METHOD") != "GET" or not JOB_ID.fullmatch(job_id):
        raise Refused("404 Not Found", "no such route")
    if verb == PREVIEW:
        return _json(run_action(backend, PREVIEW, job_id, dry_run=True))
    if verb == LOG:
        job = next((j for j in backend.queue() or [] if j.job_id == job_id), None)
        record = backend.record(job_id, user=job.user if job else None) or {}
        path_text = str(record.get("log") or "")
        text = (query.get("text") or [""])[0] or None

        log = _log_text(backend, job_id, path_text, job.user if job else None, text=text,
                        errors_only=query.get("errors") == ["1"])
        return _json({"log": "It left no log." if log == jobs_view.NO_LOG and job is None else log})  # "not yet" is said of one that may still write
    raise Refused("404 Not Found", "no such route")


def handle(backend: Backend, environ: Mapping[str, object]) -> tuple[str, str, bytes]:
    path = str(environ.get("PATH_INFO") or "/")
    # Absolute links from the app's own mount point (Passenger's SCRIPT_NAME, /pun/sys/<app>): relative ones broke when
    # the page was opened without its trailing slash, which made the browser look for the stylesheet one level up.
    root = str(environ.get("SCRIPT_NAME") or "").rstrip("/") + "/"
    _SLOTS.set(backend.project_slots())
    query = parse_qs(str(environ.get("QUERY_STRING", "")))
    method = environ.get("REQUEST_METHOD")
    if path.startswith("/api/"):
        return _api(backend, environ, path, query)
    if method != "GET":
        raise Refused("405 Method Not Allowed", "GET only")
    if environ.get(_environ_key(site_config.SIGN_IN_HEADER)) and not backend.used_github():
        backend.note_github()  # whichever page they landed on: it ends the offer below for good
    if path.startswith("/static/") and path[len("/static/"):] in STATIC:
        name = path[len("/static/"):]
        return "200 OK", STATIC[name], (APP_DIR / "static" / name).read_bytes()
    page: str | None
    if path == "/":
        page = index_page(backend, root, query, _github_offer(backend, environ))
    elif path == "/history":
        page = history_page(backend, query, root)
    elif path == "/projects":
        page = projects_page(backend, query, root)
    elif path == "/machines":
        page = machines_page(backend, root)
    elif path == "/specifications":
        page = specifications_page(backend, query, root)
    elif match := ROUTE_JOB.fullmatch(path):
        page = job_page(backend, match[1], root)
        if page is None:
            return "404 Not Found", HTML_TYPE, _no_job_page(backend, match[1], root).encode()
    else:
        page = None
    if page is None:
        raise Refused("404 Not Found", "no such page")
    return "200 OK", HTML_TYPE, page.encode()


def make_application(backend: Backend) -> Callable:
    def application(environ, start_response):
        try:
            status, content_type, payload = handle(backend, environ)
        except Refused as refusal:
            status, content_type = refusal.status, JSON_TYPE
            payload = json.dumps({"ok": False, "error": refusal.message}).encode()
        start_response(status, [("Content-Type", content_type), ("Content-Length", str(len(payload))), *SECURITY_HEADERS])
        return [payload]

    return application


application = make_application(Backend())
