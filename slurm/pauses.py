"""How a pause made by hand ends by itself (D62).

`pause.py` writes one record per pause, `requests/pause-<job>-<ns>.json`, BEFORE it pauses the job, and the agent releases
the job once the record's end has come, so nobody has to remember it. An end is work (`PROJECT` or `PROJECT:NAME`, with
`*` and `?`), a time, or both (the first to come counts); a record with neither is a pause its owner chose to end by hand.

Work is named by project and name, never by job number: a run that fails is sent again under a new number (2026-12-20:
five times, each 31 to 62 s after the one before ended). So work counts as done only once none of it has been in the
queue for `settle_s`. Who made the pause is the file's owner, never its content.
"""

from __future__ import annotations

import fnmatch
import math
import re
import time
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import gpu_jobs
import site_config

_FILE = re.compile(r"pause-(\d+(?:_\d+)?)-(\d+)\.json", re.ASCII)
NAME_FIELDS = 3  # `submit.py` names a job project:class:name


def work_of(job_name: str) -> str:
    """`PROJECT:NAME` of a job `submit.py` named (its class left out: it may be sent again as another); else the name."""
    fields = job_name.split(":", 2)
    return f"{fields[0]}:{fields[2]}" if len(fields) == NAME_FIELDS else job_name


@dataclass(frozen=True)
class PauseEnd:
    """When a pause ends by itself: once all of `work` is done, or at `at` (epoch seconds), whichever comes first."""

    work: tuple[str, ...] = ()
    at: int | None = None
    settle_s: float = gpu_jobs.TUNING.pause_settle_s

    @property
    def open_ended(self) -> bool:
        return not self.work and self.at is None

    def names(self, job: gpu_jobs.QueuedJob) -> bool:
        """Whether the job is part of `work`: a pattern without a colon names a whole project."""
        work = work_of(job.name)
        return any(fnmatch.fnmatchcase(work, w) or (":" not in w and fnmatch.fnmatchcase(work, f"{w}:*")) for w in self.work)

    def unfinished(self, job_id: str, queue: Sequence[gpu_jobs.QueuedJob], let_go: Collection[str] = ()) -> list[gpu_jobs.QueuedJob]:
        """The jobs of `work` still to finish, `job_id` itself aside. One that is held is not counted, nor one waiting
        only on such a job: it may never run, and two jobs paused for each other would wait for ever. `let_go` names
        the held jobs the agent releases by itself, which do count."""
        jobs = {job.job_id: job for job in queue}
        return [job for job in queue if job.job_id != job_id and self.names(job)
                and (job.job_id in let_go or not (job.held or gpu_jobs.held_back(job, jobs)))]

    def saved(self) -> dict[str, object]:
        return {"work": list(self.work), "at": self.at, "settle_s": self.settle_s}

    @classmethod
    def parse(cls, raw: object) -> PauseEnd | None:
        """A saved end, or None when it is not one (the record is whatever its writer left there)."""
        if not isinstance(raw, dict):
            return None
        work, at, settle = raw.get("work"), raw.get("at"), raw.get("settle_s")
        if not isinstance(work, list) or not all(isinstance(w, str) and w for w in work):
            return None
        if at is not None and (isinstance(at, bool) or not isinstance(at, int)):
            return None
        if isinstance(settle, bool) or not isinstance(settle, int | float) or not math.isfinite(settle) or settle < 0:
            return None
        return cls(tuple(work), at, float(settle))

    @property
    def work_text(self) -> str:
        return " and ".join(self.work)

    def text(self) -> str:
        """The end as a sentence's tail: "once automl:sweep-* is done, or at 2026-12-20 14:00 UTC if that comes first"."""
        done = f"once {self.work_text} {'is' if len(self.work) == 1 else 'are'} done" if self.work else ""
        if self.at is None:
            return done or "only by hand"
        try:
            at = f"at {datetime.fromtimestamp(self.at).astimezone():%Y-%m-%d %H:%M %Z}"
        except (OverflowError, OSError, ValueError):  # a record's number no calendar holds
            at = "at a time that never comes"
        return f"{done}, or {at} if that comes first" if done else at


@dataclass(frozen=True)
class Pause:
    """One record: `user` is the file's owner, `end` None when the content is not an end."""

    path: Path
    job: str
    user: str
    written_ns: int
    end: PauseEnd | None

    def counts_for(self, job: gpu_jobs.QueuedJob, site: site_config.Site) -> bool:
        """Who may pause a job (D3): its owner or an admin. Slurm decided that already; this keeps out a forged record."""
        return self.user == job.user or self.by_admin(site)

    def by_admin(self, site: site_config.Site) -> bool:
        return self.user == "root" or site_config.is_admin(site, self.user)


def folder() -> Path:
    return gpu_jobs.STATE_DIR / "requests"


def arm(job_id: str, end: PauseEnd) -> Path:
    """Write the record the agent ends the pause by; raises OSError when it cannot."""
    path = folder() / f"pause-{job_id}-{time.time_ns()}.json"
    gpu_jobs.write_json(path, end.saved())
    return path


def disarm(job_id: str) -> None:
    """Remove the job's records this user may remove (another's is dropped by the agent once the job is released)."""
    for path in folder().glob(f"pause-{job_id}-*.json"):
        gpu_jobs.remove_quietly(path)


def read(requests: Path) -> list[Pause]:
    """Every pause record, oldest first."""
    found = []
    for path in requests.glob("pause-*.json"):
        match = _FILE.fullmatch(path.name)
        if match is None:
            continue
        try:
            owner, written = gpu_jobs._owner(path), path.lstat().st_mtime_ns
        except OSError:
            continue
        found.append(Pause(path, match[1], owner, written, PauseEnd.parse(gpu_jobs.read_json(path))))
    return sorted(found, key=lambda pause: (pause.written_ns, pause.path.name))
