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
#: Bounds on one record, so that no file anyone leaves can stall or stop the agent, which reads it every 5 s. Far above any
#: real pause, so not settings.
MAX_WORK, MAX_WORK_CHARS, MAX_SETTLE_S = 20, 200, 365 * 86400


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
    own: bool = False  # the job made it itself: nobody paused it, and it goes on by itself
    look: bool = False  # ... between two looks at a run elsewhere: its end is no news

    @property
    def open_ended(self) -> bool:
        return not self.work and self.at is None

    def names(self, job: gpu_jobs.QueuedJob) -> bool:
        """Whether the job is part of `work`: a pattern without a colon names a whole project. Only `*` and `?` are special:
        a `[` stands for itself, as job names hold it."""
        work, patterns = work_of(job.name), [w.replace("[", "[[]") for w in self.work]
        return any(fnmatch.fnmatchcase(work, w) or (":" not in w and fnmatch.fnmatchcase(work, f"{w}:*")) for w in patterns)

    def unfinished(self, job_id: str, queue: Sequence[gpu_jobs.QueuedJob], let_go: Collection[str] = ()) -> list[gpu_jobs.QueuedJob]:
        """The jobs of `work` still to finish, `job_id` itself aside. One that is held is not counted, nor one waiting
        only on such a job: it may never run, and two jobs paused for each other would wait for ever. `let_go` names
        the held jobs the agent releases by itself, which do count. Priority 0 is slurm's hold whatever the reason says
        (`JobHoldMaxRequeue`, a failed launch)."""
        jobs = {job.job_id: job for job in queue}
        return [job for job in queue if job.job_id != job_id and self.names(job)
                and (job.job_id in let_go or not (job.held or (job.state == gpu_jobs.State.PENDING and not job.priority)
                                              or gpu_jobs.held_back(job, jobs)))]

    def saved(self) -> dict[str, object]:
        return {"work": list(self.work), "at": self.at, "settle_s": self.settle_s, **{name: True for name in ("own", "look") if getattr(self, name)}}

    @classmethod
    def parse(cls, raw: object) -> PauseEnd | None:
        """A saved end, or None when it is not one (the record is whatever its writer left there)."""
        if not isinstance(raw, dict):
            return None
        work, at, settle = raw.get("work"), raw.get("at"), raw.get("settle_s")
        if not isinstance(work, list) or len(work) > MAX_WORK or not all(isinstance(w, str) and 0 < len(w) <= MAX_WORK_CHARS for w in work):
            return None
        if at is not None and (isinstance(at, bool) or not isinstance(at, int)):
            return None
        if isinstance(settle, bool) or not isinstance(settle, int | float) or not 0 <= settle <= MAX_SETTLE_S:  # nor NaN
            return None
        return cls(tuple(work), at, float(settle), raw.get("own") is True, raw.get("look") is True)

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
    """One record: `user` is the file's owner."""

    path: Path
    job: str
    user: str
    written_ns: int

    def read_end(self) -> PauseEnd | None:
        """What the record says, None when it is not an end. Read only once its owner is known to count."""
        return PauseEnd.parse(gpu_jobs.read_json(self.path, self.user))


def is_admin(user: str, site: site_config.Site) -> bool:
    return user == "root" or site_config.is_admin(site, user)


def may_pause(user: str, job: gpu_jobs.QueuedJob, site: site_config.Site) -> bool:
    """Who may pause or resume a job (D3): its owner or an admin. Slurm decides it; this keeps out a forged file."""
    return user == job.user or is_admin(user, site)


def folder() -> Path:
    return gpu_jobs.STATE_DIR / "requests"


def newest(job_id: str, owner: str) -> Pause | None:
    """The record that counts of `owner`'s job: the newest by them or an admin, for the folder is open to everybody."""
    records = [pause for pause in read(folder()) if pause.job == job_id]
    if any(pause.user != owner for pause in records):
        site = gpu_jobs.load_site()
        records = [pause for pause in records if pause.user == owner or is_admin(pause.user, site)]
    return records[-1] if records else None


def by_hand(job_id: str, owner: str) -> bool:
    """Whether that record is one that a person made, not the job itself."""
    pause = newest(job_id, owner)
    end = pause.read_end() if pause else None
    return end is not None and not end.own


def own_ends(records: Sequence[Pause]) -> set[str]:
    """The jobs that hold themselves for a while: work still to be done, though held."""
    return {pause.job for pause in records if (end := pause.read_end()) and end.own}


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
    """Every pause record, oldest first, by name and owner alone: the content is anyone's."""
    found = []
    for path in requests.glob("pause-*.json"):
        match = _FILE.fullmatch(path.name)
        if match is None:
            continue
        try:
            owner, written = gpu_jobs._owner(path), path.lstat().st_mtime_ns
        except OSError:
            continue
        found.append(Pause(path, match[1], owner, written))
    return sorted(found, key=lambda pause: (pause.written_ns, pause.path.name))
