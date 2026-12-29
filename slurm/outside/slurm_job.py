"""The driver's own job, as slurm and this user's files know it (`driver.Job`)."""

from __future__ import annotations

import contextlib
import dataclasses
import json
import os
import subprocess
import time
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

import gpu_jobs
import levels
import pauses

from outside import files, lent_runs
from outside.arrivals import RECORD
from outside.driver import Rival, Spell, Why
from outside.provider import Unreadable, Work

SHOW_TIMEOUT_S = 20
#: The state of a job that was cancelled, as scontrol and sacct write it (sacct(1), JOB STATE CODES).
CANCELLED = "CANCELLED"
#: In a job's folder: the record of the pause it made because no place was free, and how many places there are for it.
PARKED = "parked.json"
#: There once a driver has ended or parked itself: slurm shows its job as running for a while yet.
OVER = "over.json"
#: There once a driver outside slurm (`without_core`) is done with the job, which then only slurm can end.
ENDS = "ends.json"
#: There once a machine cannot serve this job, with the reason: `placement` never sends it there again.
LEFT = "left.json"
#: There while the service does not answer, with the time of the first look in vain.
SILENT = "silent.json"
#: Where `placement` wants the job to go from here.
WISH = "wish.json"
#: In `PARKED`: a run of the job goes on without it, so it may be let go as soon as that has ended.
LEFT_ALONE = "left_alone"
#: Slurm's stop signal reaches every process of the job, a `squeue` just started too: then it is asked again, this often and this far apart.
ASKS, ASK_AGAIN_S = 4, 0.5


@dataclass(frozen=True)
class SlurmJob:
    id: str
    folder: Path  # `files.folder_of` its work
    site: str
    placed: bool = False  # it may also run elsewhere: a pause it makes for itself is for `placement` to end

    def spells(self) -> list[Spell]:
        return files.spells(self.folder)[1]

    def next_number(self) -> int:
        """A machine that could not be closed keeps its name at the service: the guard of its site would take a later one of that name for it."""
        had = [spell for site in files.sites() for folder, _ in files.works(site) for job, spells in [files.spells(folder)] if job == self.id for spell in spells]
        return max((int(spell.name.rpartition("-")[2]) + 1 for spell in had), default=0)

    def keep(self, spells: list[Spell]) -> None:
        files.save_spells(self.folder, self.id, spells)

    def rivals(self, queue: list[gpu_jobs.QueuedJob] | None = None) -> list[Rival]:
        """This user's other jobs of the site, and the machines still open for jobs that are gone: the account is this user's, so
        another user's jobs draw on another's. `queue`: slurm's, when it was read just now."""
        queue = _queue() if queue is None else queue
        mine = next((job for job in queue if job.job_id == self.id), None)
        found, seen = [], {self.folder}
        for job, folder in submissions(queue, self.site):
            if job.job_id == self.id or folder is None:
                continue
            try:
                work = files.load_work(folder / "work.json")
                machine = _has_machine(folder)
            except (OSError, ValueError, TypeError, KeyError) as error:
                raise Unreadable(f"what job {job.job_id} may still use cannot be read ({error})") from None
            seen.add(folder)
            first = not machine and mine is not None and _place(job) < _place(mine) and _starts(job, folder)
            found.append(Rival(work.id, int(job.job_id), work.spend, machine, first))
        found += [Rival(run.work, int(run.job), run.most[0] if run.cap is not None else None, True) for run in _lent_out(self.site)]
        return found + [Rival(work.id, int(files.spells(folder)[0]), None, True) for folder, work in _with_machine(self.site) if folder not in seen]

    def park(self, until: float, why: str, *, places: int | None = None, left: gpu_jobs.RunThere | None = None) -> bool:
        """The record of the pause's end goes first (`pause.py`): a job held without one would stay held. Not over a pause that a person makes at this
        moment: slurm is about to tell this job of it."""
        if left and pauses.by_hand(self.id, gpu_jobs.current_user()):
            return False
        try:
            record = pauses.arm(self.id, pauses.PauseEnd(at=int(until) + 1, own=True, look=left is not None))
            waits_for = {"placed": True} if self.placed else {"places": places} if places is not None else {"looks": True}
            gpu_jobs.write_json(self.folder / PARKED, {"pause": str(record), LEFT_ALONE: left is not None, **waits_for})
        except OSError as error:
            print(f"[outside] could not record when to try again: {error}", flush=True)
            return False
        told = {gpu_jobs.RUN: dataclasses.asdict(left)} if left else {}
        newest = gpu_jobs.write_event(self.id, gpu_jobs.EventAction.PAUSE, reason=why, until=pauses.PauseEnd(at=int(until) + 1, own=True).saved(), **told)
        if left:  # a long run is looked at hundreds of times, and each page reads every event: the newest look stands for all
            gpu_jobs.forget_looks(self.id, but=newest)
        return self._hold()

    def _hold(self) -> bool:
        return gpu_jobs.run_slurm(["scontrol", "requeuehold", self.id]) == 0

    def begin(self) -> None:
        """A driver starts: what the last start of this job left about the waiting line is over."""
        for name in (PARKED, OVER, ENDS):
            (self.folder / name).unlink(missing_ok=True)

    def let_next(self, places: int) -> None:
        gpu_jobs.write_json(self.folder / OVER, {})  # slurm shows this job as running a while longer
        let_next(self.site, places, _queue(ASKS))

    def leave(self, why: str) -> None:
        gpu_jobs.write_json(self.folder / LEFT, {"why": why})

    def silent_since(self, now: float) -> float:
        at = (gpu_jobs.read_json(self.folder / SILENT) or {}).get("at")
        if isinstance(at, int | float):
            return float(at)
        gpu_jobs.write_json(self.folder / SILENT, {"at": now})
        return now

    def answered(self) -> None:
        (self.folder / SILENT).unlink(missing_ok=True)

    def has_results(self) -> bool:
        return any(kept.get("ours") for kept in (gpu_jobs.read_json(self.folder / RECORD) or {}).values())

    def wish(self) -> str | None:
        to = (gpu_jobs.read_json(self.folder / WISH) or {}).get("to")
        return to if isinstance(to, str) else None

    def wish_tried(self) -> None:
        (self.folder / WISH).unlink(missing_ok=True)

    def refusals(self) -> dict[str, float]:
        return files.refusals(self.site)

    def note_refusal(self, kind: str, at: float) -> None:
        files.note_refusal(self.site, kind, at)

    def why_stopped(self) -> Why:
        """Measured on slurm 23.11.4 inside a job that had just been told to stop: cancelled gives CANCELLED; a requeue gives
        PENDING; a requeue with a hold gives PENDING and `hold` true. A hold of the job's
        own, whose answer was lost, is no pause: its run goes on."""
        try:
            done = subprocess.run(["scontrol", "show", "job", self.id, "--json"], capture_output=True, text=True, check=False,
                                  timeout=SHOW_TIMEOUT_S)
            job = json.loads(done.stdout)["jobs"][0]
        except (OSError, subprocess.TimeoutExpired, ValueError, KeyError, IndexError):
            return Why.AGAIN
        return Why.CANCELLED if CANCELLED in (job.get("job_state") or []) else Why.HELD if job.get("hold") is True and not left_alone(self.id, self.folder) else Why.AGAIN


def was_cancelled(job: str) -> bool:
    """Whether a job that left the queue was cancelled; False while slurm's accounting does not say."""
    return (gpu_jobs.completion_records([job]) or {}).get(job, {}).get("JobState") == CANCELLED


def _queue(asks: int = 1) -> list[gpu_jobs.QueuedJob]:
    queue = gpu_jobs.read_queue()
    while queue is None and (asks := asks - 1):
        time.sleep(ASK_AGAIN_S)
        queue = gpu_jobs.read_queue()
    if queue is None:
        raise Unreadable("slurm does not answer, so what other jobs have or may still use is unknown")
    return queue


def _has_machine(folder: Path) -> bool:
    return any(not machine.ended for machine in files.spells(folder)[1])


def _with_machine(site: str) -> list[tuple[Path, Work]]:
    """The submissions whose machine may be open, their job in the queue or not: a driver killed too suddenly leaves one."""
    try:
        return [(folder, work) for folder, work in files.works(site) if _has_machine(folder)]
    except (OSError, ValueError, TypeError, KeyError) as error:
        raise Unreadable(f"which machines are open for jobs of this user cannot be read ({error})") from None


def _lent_out(site: str) -> list[lent_runs.LentRun]:
    """The machines that may be open for people the account is lent to."""
    try:
        return lent_runs.still_open(site)
    except (OSError, ValueError, TypeError, KeyError) as error:
        raise Unreadable(f"which machines are open for those the account is lent to cannot be read ({error})") from None


def _place(job: gpu_jobs.QueuedJob) -> tuple[int, int]:
    """Its place among jobs that wait for the same thing, the first the smallest: a higher level, then the lower number."""
    return -levels.rank(job.level), int(job.job_id)


def own_pause(job_id: str, folder: Path) -> tuple[Path, dict[str, object]] | None:
    """The record of the pause a job is in, and what it noted of it, when it made that pause itself: a pause by hand writes a newer record."""
    raw = gpu_jobs.read_json(folder / PARKED) or {}
    newest = pauses.newest(job_id, gpu_jobs.current_user())
    return (newest.path, raw) if newest and str(newest.path) == raw.get("pause") else None


def end_pause(job_id: str, folder: Path) -> bool:
    """End the pause the job made itself, if it is in that one still; whether this call ended it: the agent releases it by the record, in its order, unless something else
    holds the job too. The record keeps its time: of several the agent takes the newest, and a pause by hand made this moment is that."""
    found, now = own_pause(job_id, folder), int(time.time())
    end = pauses.PauseEnd.parse(gpu_jobs.read_json(found[0])) if found else None
    if found is None or end is None or end.at is None or end.at <= now:
        return False
    with contextlib.suppress(FileNotFoundError):  # released meanwhile
        written = found[0].stat()
        gpu_jobs.write_json(found[0], pauses.PauseEnd(at=now, own=True).saved())
        os.utime(found[0], ns=(written.st_atime_ns, written.st_mtime_ns))
    return True


def left_alone(job_id: str, folder: Path) -> bool:
    """Whether the job is in the pause it made because its run goes on without it."""
    found = own_pause(job_id, folder)
    return bool(found and found[1].get(LEFT_ALONE))


def _waits(job: gpu_jobs.QueuedJob, folder: Path) -> tuple[Path, int | None] | None:
    """The record of the pause this job made because no place was free, and how many places the service allowed when it asked (None:
    not told). None when the job is not (or no longer) in that pause: one who pauses it by hand writes a newer record, one who
    resumes it removes this."""
    found = own_pause(job.job_id, folder)
    if found is None or found[1].get("placed") or found[1].get("looks"):  # it waits for `placement`, or only for its next look
        return None
    places = found[1].get("places")
    return found[0], places if isinstance(places, int) else None


def _starts(job: gpu_jobs.QueuedJob, folder: Path) -> bool:
    """Whether its driver runs, or starts by itself as soon as slurm has a core for it."""
    if job.state == gpu_jobs.State.COMPLETING:
        return False
    if job.active:
        return not (folder / OVER).exists()
    if job.waiting:  # priority 0: slurm holds it, whatever the reason it still shows
        return bool(job.priority) and not job.depends_on and job.reason != gpu_jobs.Reason.DEPENDENCY and not (folder / ENDS).exists()
    waits = _waits(job, folder)
    end = pauses.PauseEnd.parse(gpu_jobs.read_json(waits[0])) if waits else None
    return end is not None and end.at is not None and end.at <= time.time()


def let_next(site: str, places: int, queue: Iterable[gpu_jobs.QueuedJob]) -> None:
    """End the pause of the jobs that wait for a place at the site, the first ones, as many as there are places free. Only by
    the record they wrote themselves: one paused by hand since then stays paused. Called under the lock of the account's book."""
    open_now = {folder for folder, _ in _with_machine(site)}
    jobs = [(job, folder) for job, folder in submissions(queue, site) if folder is not None and folder not in open_now]
    coming = [job for job, folder in jobs if _starts(job, folder)]
    waiting = sorted((_place(job), job.job_id, folder, waits[1]) for job, folder in jobs if job not in coming and not job.active and (waits := _waits(job, folder)))
    taken = len(open_now) + len(coming) + len(_lent_out(site))
    for _, job_id, folder, allowed in waiting:
        if taken < min(places, places if allowed is None else allowed):
            end_pause(job_id, folder)
            taken += 1


def places_taken(site: str, queue: Iterable[gpu_jobs.QueuedJob], but: str = "") -> int:
    """How many places of the site have a machine that may be open or a job, `but` aside, that is to have the next one. Not a job that
    holds itself for `placement`: where that goes is not settled."""
    open_now = {folder for folder, _ in _with_machine(site)}
    return len(open_now) + len(_lent_out(site)) + sum(job.job_id != but and (folder is None or (folder not in open_now and (_starts(job, folder) or _waits(job, folder) is not None)))
                               for job, folder in submissions(queue, site))


def submissions(queue: Iterable[gpu_jobs.QueuedJob], site: str) -> Iterator[tuple[gpu_jobs.QueuedJob, Path | None]]:
    """This user's unfinished jobs for the site, each with its folder (None when its record does not name one)."""
    me = gpu_jobs.current_user()
    for job in queue:
        if job.user == me and job.outside == site:
            yield job, files.of_job(gpu_jobs.read_sidecar(job.job_id, me))


