#!/usr/bin/env python3
"""Queues the short job that times a machine (`measure.py`), brings its result into the store (`specs.py`), and knows which
machine has to be timed again.

    measuring.py settle        # what `start_settle` runs, detached: bring in what has come, queue what is due

The job goes the ordinary way of each kind of machine, through `submit.py`: a node of this slurm, another slurm, a service. What
comes back is found in the job's log for a node (the agent copies a part-time machine's log here), and in the folder that
`--fetch-back` brings home for the others.

By itself it times only machines that cost nothing, and only those its user may time: an admin the machines of the site file,
anybody their own. One with no figures is due, and one whose GPU, driver or PyTorch is not the one that was timed. A job that
ended without a result is not sent again by itself (`gpujobs-pool measure NAME` does it).
"""

from __future__ import annotations

import contextlib
import dataclasses
import fcntl
import os
import shutil
import subprocess
import sys
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import fetch_record
import gpu_jobs
import jobs_view
import machines
import measure
import site_config
import sites_view
import specs
from access import TOOLS_PROJECT
from outside import borrowed
from site_config import Node, Outside, Remote

#: Below the user's state folder: a file for each job on its way, and the folder its result comes home to.
UNDER_WAY = Path("gpujobs") / "measuring"
TOOLS = Path(__file__).resolve().parent.parent
MEMORY = "8G"  # the large networks and the GPU's three arrays; on a GPU that shares the machine's memory they count here
#: The most a timing may use at a service: a quarter of an hour at the kind's rate, for a job of about a minute.
SPEND_H = 0.25
#: A result travels after its job has ended (a log is copied each minute, a folder fetched every few): this long is no failure yet.
TRAVEL_S = 1800
#: A page looks every few seconds; it starts a settling at most this often, sooner while a timing is under way.
LOOK_EVERY_S, LOOK_SOON_S = 600, 60
WHAT = "times this machine for the Specifications page (about a minute)"
NO_CHECK = "it only reads what the machine is and times it"
Machine = Node | machines.Machine
Runner = Callable[..., subprocess.CompletedProcess]


class NotQueued(Exception):
    """The timing could not be queued; the message says why."""


@dataclass(frozen=True)
class UnderWay:
    """A timing that was queued, until its result is in."""

    key: str
    machine: str
    accelerator: str
    job: str
    at: float
    folder: str = ""  # where `--fetch-back` puts its result; "": it is in the job's log
    failed: str = ""  # why none will come
    over: float = 0.0  # when the job was first known to have left the queue; 0: it has not
    seen: Mapping[str, str] = field(default_factory=dict)  # `now_there` when it was queued
    run: str = ""  # the word its result repeats: an earlier one may lie in the folder there, and no two clocks agree


@dataclass(frozen=True)
class Target:
    """A machine, or one kind of machine at a service, that can be timed."""

    name: str
    machine: Machine
    accelerator: str = ""

    @property
    def key(self) -> str:
        return specs.key(self.name, self.machine, self.accelerator)

    @property
    def identity(self) -> str:
        return specs.identity(self.name, self.machine, self.accelerator)

    @property
    def store(self) -> Path:
        return specs.private() if self.machine.access.file else specs.shared()


# -- what is under way --------------------------------------------------------------------------------------------------


def _folder() -> Path:
    return fetch_record.user_state_home() / UNDER_WAY


def _keep(entry: UnderWay) -> None:
    _folder().mkdir(parents=True, exist_ok=True, mode=fetch_record.PRIVATE_DIR)
    gpu_jobs.write_json(_folder() / f"{entry.key}.json", dataclasses.asdict(entry))


def under_way() -> dict[str, UnderWay]:
    """This user's timings that have brought no result yet, by the machine's key."""
    found = {}
    for path in _folder().glob("*.json"):
        with contextlib.suppress(TypeError):  # of another version of these tools: the machine is timed again
            entry = gpu_jobs.typed(UnderWay(**(gpu_jobs.read_json(path) or {})))
            found[entry.key] = entry
    return found


def _state(entry: UnderWay, machine: Machine | None, queue: Sequence[gpu_jobs.QueuedJob] | None) -> tuple[str, bool]:
    """The job's state in capitals, "" when nobody knows it, and whether it has left the queue. `queue`: this slurm's."""
    if isinstance(machine, Remote):
        seen = sites_view.saved(entry.machine, machine.host).good
        if not seen or seen.at <= entry.at:  # not read since it was sent
            return "", False
        job = next((job for job in seen.jobs if job.job == entry.job), None)
        return (job.state, job.over) if job else ("", True)
    if queue is None:
        return "", False
    if job := next((job for job in queue if job.job_id == entry.job), None):
        return job.state, False
    row = jobs_view.finished_job(entry.job)
    return row.state if row else "", True


def said(entry: UnderWay, machine: Machine | None, queue: Sequence[gpu_jobs.QueuedJob] | None, *, again: bool = False) -> str:
    """How far a timing is, for a reader. `again`: the machine has figures already."""
    if entry.failed:
        return f"timing it failed: {entry.failed}. `gpujobs-pool measure {entry.machine}{f' --accel {entry.accelerator}' if entry.accelerator else ''}` tries again"
    state, over = _state(entry, machine, queue)
    where = f"job {entry.job}{' there' if isinstance(machine, Remote) else ''}"
    if over:
        return f"timed by {where}; its result is on the way"
    timed = "timed again" if again else "timed"
    return f"being {timed} now by {where}" if state == gpu_jobs.State.RUNNING else f"waits in the queue to be {timed} ({where})"


def _result(entry: UnderWay) -> dict[str, object] | None:
    if entry.folder:
        return gpu_jobs.read_json(Path(entry.folder) / measure.RESULT)
    log = str((gpu_jobs.read_sidecar(entry.job, gpu_jobs.current_user()) or {}).get("log") or "")
    for path in filter(None, (log, str(gpu_jobs.remote_log(entry.job, log, gpu_jobs.current_user()) or "") if log else "")):
        with contextlib.suppress(OSError):
            if found := specs.result_in(Path(path).read_text(encoding="utf-8", errors="replace")):
                return found
    return None


def _forget(entry: UnderWay) -> None:
    (_folder() / f"{entry.key}.json").unlink(missing_ok=True)
    if entry.folder:
        shutil.rmtree(entry.folder, ignore_errors=True)


def collect(mine: machines.Mine, now: float) -> Iterator[str]:
    """Bring in every result that has come; a line for each, and for each timing that will bring none."""
    known = {target.key: target for target in targets(mine, gpu_jobs.current_user())}
    queue = gpu_jobs.read_queue()
    for entry in under_way().values():
        target = known.get(entry.key)
        if target is None:  # the machine is gone, or no longer this user's to time
            _forget(entry)
            continue
        raw = _result(entry)
        try:
            if raw and raw.get("run", "") == entry.run:
                found = specs.save(target.store, target.key, target.identity, {**raw, "seen": dict(entry.seen)})
                _forget(entry)
                yield f"{entry.key}: timed" + (f", but {found.problem}" if found.problem else "")
                continue
        except specs.DAMAGED as error:
            _keep(dataclasses.replace(entry, failed=f"what job {entry.job} brought back cannot be read ({error})"))
            continue
        except OSError as error:
            yield f"{entry.key}: its result cannot be kept: {error}"
            continue
        if entry.failed:
            continue
        state, over = _state(entry, target.machine, queue)
        if over and not entry.over:
            _keep(dataclasses.replace(entry, over=now))
        elif over and now - entry.over > TRAVEL_S:
            _keep(dataclasses.replace(entry, failed=f"job {entry.job} ended {state.lower().replace('_', ' ') or 'in a way nobody knows'} without a result"))
            yield f"{entry.key}: job {entry.job} ended without a result"


# -- what is due --------------------------------------------------------------------------------------------------------


def may_time(site: site_config.Site, machine: Machine, user: str) -> bool:
    """Everybody reads what is kept about a machine of the site file, so only an admin writes it; a machine of one's own is one's own."""
    if borrowed.owner_of(machine.access.file):  # its owner times it, on their own account
        return False
    return bool(machine.access.file) or site_config.is_admin(site, user)


def targets(mine: machines.Mine, user: str) -> Iterator[Target]:
    """Every machine this user may time."""
    site = mine.site
    for name, machine in (*((node.name, node) for node in site.nodes), *site.remotes.items(), *site.outside.items()):
        if not (machine.access.admits(user) and may_time(site, machine, user)) or name in mine.leaving:
            continue
        if isinstance(machine, Outside):
            yield from (Target(name, machine, kind.name) for kind in machine.accelerators)
        elif not isinstance(machine, Remote) or machine.submit_command:
            yield Target(name, machine)


def _torch_here(python: str) -> str:
    return measure.told([python, "-c", measure.TORCH_PACKAGE]).strip() if python else ""


def now_there(target: Target) -> tuple[specs.Facts | None, dict[str, str]]:
    """What the machine is made of now, and the parts whose change makes its figures old, each in words: as far as they are known
    without a job, and empty where nothing is. A job may see another part of the machine (one GPU of four, another PyTorch), so a
    change is one from an earlier look like this one, never from what the job told."""
    if isinstance(target.machine, Remote):
        seen = sites_view.saved(target.name, target.machine.host).good
        known, torch_package = (seen.facts, seen.torch_package) if seen else (None, "")
        cards = seen.cards if seen else ()
    elif isinstance(target.machine, Node) and target.name == gpu_jobs.this_host():
        known, torch_package = specs.here(), _torch_here(os.path.expanduser(target.machine.access.torch_python))
        cards = known.cards
    else:
        return None, {}
    if not known and not cards:
        return known, {}
    return known, {"GPU": ", ".join(sorted({f"{card.name} {card.memory_gb or 0:.0f} GB" for card in cards})) if has_gpu(target) else "none for jobs",
                   "GPU driver": ", ".join(sorted({card.driver for card in cards})), "PyTorch": torch_package}


def why_due(found: specs.Figures, seen: Mapping[str, str], *, gpus: bool) -> str:
    """Why a machine has to be timed, "" when it has not. `seen`: what `now_there` says of it."""
    if found.own is None:
        return "" if found.cores and (found.gpu or not gpus) else "it has not been timed yet"
    changed = next((what for what, now in seen.items() if now and found.own.seen.get(what) != now), "")  # one that did not answer is no change
    return f"its {changed} is {seen[changed]} now" if changed else ""


def has_gpu(target: Target) -> bool:
    """Whether a job may have a GPU there."""
    if isinstance(target.machine, Node):
        return bool(target.machine.gpus)
    if isinstance(target.machine, Outside):
        kind = target.machine.accelerator(target.accelerator)
        return kind is not None and kind.runs in {site_config.Runs.CUDA, site_config.Runs.MPS}  # the kinds `measure.py` can time
    seen = sites_view.saved(target.name, target.machine.host).good
    return bool(seen and seen.gpus)


def due(mine: machines.Mine, user: str) -> Iterator[tuple[Target, str]]:
    """The machines to time now, each with the reason. Never one that costs credit (D69), one that a timing is on its way for or failed on,
    or another slurm that does not answer."""
    records, going, queued = specs.load(), under_way(), {job.name for job in gpu_jobs.read_queue() or []}
    for target in targets(mine, user):
        if (isinstance(target.machine, Outside) and target.machine.spend_required) or target.key in going or _job_name(target) in queued:  # another admin's, perhaps
            continue
        if isinstance(target.machine, Remote):
            view = sites_view.saved(target.name, target.machine.host)
            if view.failure or not view.good:
                continue
        known, seen = now_there(target)
        found = specs.figures(records, target.key, target.identity, known)
        if why := why_due(found, seen, gpus=has_gpu(target)):
            yield target, why


# -- queueing one -------------------------------------------------------------------------------------------------------


def _job_name(target: Target) -> str:
    """As slurm here knows the job: project:class:name."""
    return f"{TOOLS_PROJECT}:{gpu_jobs.JobClass.RESUME}:measure-{target.key}"


def _words(target: Target, site: site_config.Site, level: str, folder: Path) -> list[str]:
    """`submit.py`'s arguments for a timing of this machine."""
    there, gpu = target.machine, has_gpu(target)
    program = ["slurm/measure.py", "--out", specs.MEASURED]
    out = ["--project", TOOLS_PROJECT, "--class", gpu_jobs.JobClass.RESUME, "--resume-ok", "--level", level, "--name", f"measure-{target.key}",
           "--what", WHAT, "--no-check", NO_CHECK]
    if not isinstance(there, Outside):
        out += ["--mem", MEMORY, *(["--gpu"] if gpu else [])]
    if isinstance(there, Node):
        out += ["--node", there.name, *(["--anywhere"] if there.part_time else []), *(["--local-reason", "it times this very machine"] if gpu else [])]
        out += [] if gpu else ["--cpus", str(min(measure.CORES, there.cores_lent))]
        python, program = site.node_python, [str(TOOLS / "slurm" / "measure.py")]
    else:
        out += ["--site", target.name, "--repo", str(TOOLS), "--workdir", str(TOOLS), "--entry", "slurm/measure.py",
                "--fetch-back", specs.MEASURED, "--fetch-to", str(folder)]
        python = "python3"
    if isinstance(there, Remote) and not gpu:
        seen = sites_view.saved(target.name, there.host).good
        out += ["--cpus", str(min(measure.CORES, seen.cpus if seen else 1))]
    if isinstance(there, Outside):
        out += ["--accel", target.accelerator, *(["--spend", f"{spend(there, target.accelerator):.2f}"] if there.spend_required else [])]
    torch = ["--torch-python", there.access.torch_python] if there.access.torch_python else []
    return [*out, "--", python, *program, "--run", folder.name, *(["--gpu"] if gpu else []), *torch]


def spend(there: Outside, accelerator: str) -> float:
    """The most a timing may use of that kind, in the account's unit."""
    kind = there.accelerator(accelerator)
    return kind.rate * SPEND_H if kind else 0.0


def start(target: Target, site: site_config.Site, now: float, *, level: str = gpu_jobs.Level.NORMAL, run: Runner = subprocess.run) -> UnderWay:
    """Queue a timing and note it, under `alone`; raises `NotQueued` with what `submit.py` said."""
    folder = _folder() / f"{target.key}-{int(now)}"
    done = run([sys.executable, str(TOOLS / "slurm" / "submit.py"), *_words(target, site, level, folder)], capture_output=True, text=True, check=False,
               stdin=subprocess.DEVNULL)
    job = (done.stdout.strip().splitlines() or [""])[-1].strip()
    if done.returncode or not gpu_jobs.JOB_ID.fullmatch(job):
        lines = [line for line in (done.stderr.strip() or done.stdout.strip()).splitlines() if line.strip()]
        raise NotQueued(lines[-1] if lines else f"submit.py ended with {done.returncode}")
    entry = UnderWay(target.key, target.name, target.accelerator, job, now, "" if isinstance(target.machine, Node) else str(folder), seen=now_there(target)[1], run=folder.name)
    _keep(entry)
    return entry


def order(target: Target, site: site_config.Site, *, level: str) -> tuple[UnderWay, bool]:
    """Queue a timing that was asked for, unless one is under way; it, and whether it is a new one."""
    with alone(wait=True):  # a page may be settling, and queue the same one
        going = under_way().get(target.key)
        if going and not going.failed and not going.over:
            return going, False
        return start(target, site, time.time(), level=level), True


@contextlib.contextmanager
def alone(*, wait: bool) -> Iterator[bool]:
    """Whether no other process of this user queues timings now; with `wait`, once none does."""
    _folder().mkdir(parents=True, exist_ok=True, mode=fetch_record.PRIVATE_DIR)
    with (_folder() / ".lock").open("w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | (0 if wait else fcntl.LOCK_NB))
        except BlockingIOError:
            yield False
        else:
            yield True


def settle(mine: machines.Mine, now: float, run: Runner = subprocess.run) -> Iterator[str]:
    """Bring in what has come and queue what is due; a line for each thing done. One that cannot be queued is noted as failed, so that it
    is not tried again at every look."""
    with alone(wait=False) as free:
        if not free:
            return
        yield from collect(mine, now)
        for target, why in list(due(mine, gpu_jobs.current_user())):
            try:
                entry = start(target, mine.site, now, run=run)
                yield f"{target.key}: {why}; queued as job {entry.job}"
            except NotQueued as error:
                _keep(UnderWay(target.key, target.name, target.accelerator, "", now, failed=f"it could not be queued: {error}"))
                yield f"{target.key}: {why}, but it could not be queued: {error}"


def start_settle(now: float, python: str = sys.executable) -> bool:
    """Settle in a process nobody waits for, when the last time is a while ago; whether one was started."""
    looked = _folder() / ".looked"
    pause = LOOK_SOON_S if any(not entry.failed for entry in under_way().values()) else LOOK_EVERY_S
    if looked.exists() and now - looked.stat().st_mtime < pause:
        return False
    looked.parent.mkdir(parents=True, exist_ok=True, mode=fetch_record.PRIVATE_DIR)
    looked.touch()
    subprocess.Popen([python, str(Path(__file__).resolve()), "settle"], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                     start_new_session=True)
    return True


def main(argv: list[str]) -> int:
    if argv != ["settle"]:
        print(__doc__, file=sys.stderr)
        return 2
    for line in settle(machines.mine(gpu_jobs.load_site()), time.time()):
        print(gpu_jobs.printable(f"[measure] {line}"))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
