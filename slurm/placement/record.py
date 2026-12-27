"""What a job that may run on several machines keeps on this one: `<user state>/gpujobs/placed/<work id>/`, private to its user.

`job.json` is what was asked, frozen when the job was handed in, and `code/` its one copy of the code for every service. `state.json` is
the placer's own. Which machine the job is on stands in neither: slurm has the mark, and the job's own record names the folder of its
work there (`outside/files.py`), which is good only together with the mark.
"""

from __future__ import annotations

import contextlib
import dataclasses
import json
import shutil
from collections.abc import Mapping, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass, field
from pathlib import Path

import fetch_record
import gpu_jobs
import site_config
from outside import submission

from placement.rules import DAY_S, Network, Paid

STORE = Path("gpujobs") / "placed"
JOB, STATE, PROJECTS, CODE = "job.json", "state.json", "projects.json", "code"


@dataclass(frozen=True)
class Shape:
    """What a job asks slurm for."""

    partition: str
    cpus: int
    mem_mb: int  # slurm MB; 0: the whole node
    gpus: int = 0
    shards: int = 0  # it has this share of the one GPU
    fills: bool = False  # it asks for the resource that puts it on the fast cores first (`fill_fast_cores`)

    @property
    def cpu_only(self) -> bool:
        return not (self.gpus or self.shards)

    def words(self, site: str = "") -> list[str]:
        """What `scontrol update` is told to give a waiting job this shape; `site`: the machine it will drive, or `NOWHERE`."""
        tres = gpu_jobs.card_tres(self.gpus, self.shards) or (f"gres/{site_config.FILL_GRES_REQUEST}" if self.fills else "")
        return [f"Partition={self.partition}", *gpu_jobs.core_words(self.cpus), f"MinMemoryNode={self.mem_mb}",
                f"TresPerNode={tres}", f"Extra={site_config.outside_mark(site) if site else ''}"]


#: What a placed job asks for while it drives a machine, or waits to be given one.
DRIVER = Shape(gpu_jobs.Partition.CPU, submission.DRIVER_CPUS, gpu_jobs.mem_mb(submission.DRIVER_MEM))


@dataclass(frozen=True)
class Asked:
    """`job.json`."""

    id: str
    project: str
    name: str
    resumes: bool
    here: Shape
    bound: bool  # to the fast cores (D46)
    excluded: tuple[str, ...]  # nodes of this slurm it must not start on
    works: Mapping[str, str]  # machine -> the folder of the job's work there
    out: Mapping[str, str]  # machine -> why the job cannot go there, found when it was handed in
    runs: tuple[str, ...]  # `site_config.Runs`: what its code can use
    card_gb: float | None  # what it needs of a GPU's own memory; None: not known
    other_gb: float | None  # and beside it
    repo: str
    files: tuple[str, ...]  # its code, relative to `repo`
    results: tuple[str, ...]  # the folders its results are in here
    log: str
    network: Network = Network.LARGE
    named: tuple[str, ...] = ()  # the kinds `--accel` names
    only: tuple[str, ...] = ()  # the machines it may run on (`--only`): "here", NAME or NAME@KIND; (): any
    wait_first_s: float = 0.0
    split_known: bool = True  # False: nobody said or measured how `--mem` is shared out, so `card_gb` and `other_gb` are each all of it

    @property
    def total_gb(self) -> float | None:
        if self.card_gb is None or self.other_gb is None:
            return None
        return self.card_gb + self.other_gb if self.split_known else self.card_gb


@dataclass(frozen=True)
class State:
    """`state.json`."""

    paid: str = ""  # its own `--paid`; "": its project's, else the default
    paid_why: str = ""  # what waits for its result
    ask: str = ""  # why its owner is asked before it uses credit: until the answer it uses none
    waiting_since: float = 0.0  # since when it could start and has not; 0: it runs, or waits for something else
    behind: str = ""  # the job it was made to wait for (`placer`, a job with only one machine keeps its turn)
    why: str = ""  # why it is where it is, for a reader
    begun_on: str = ""  # the kind of hardware (`site_config.Runs`) its run has begun on


def base() -> Path:
    return fetch_record.user_state_home() / STORE


def folder_of(work_id: str) -> Path:
    return base() / work_id


def of_job(record: Mapping[str, object] | None) -> Path | None:
    """The folder a job's own record names, None for a job that runs where it was sent."""
    field_ = (record or {}).get(gpu_jobs.PLACED)
    folder = field_.get("folder") if isinstance(field_, dict) else None
    return Path(folder) if isinstance(folder, str) else None


def asked_by(record: Mapping[str, object]) -> Shape | None:
    """What a job that may run on several machines asked for itself; None for one sent to a machine by name, and for another user's, whose
    folder is private."""
    with contextlib.suppress(OSError, ValueError, TypeError, KeyError):
        if folder := of_job(record):
            return load_asked(folder).here
    return None


def save_asked(folder: Path, asked: Asked) -> None:
    gpu_jobs.write_json(folder / JOB, dataclasses.asdict(asked))


def load_asked(folder: Path) -> Asked:
    """Raises OSError, ValueError, TypeError or KeyError when it cannot be read."""
    raw = json.loads((folder / JOB).read_text(encoding="utf-8"))
    raw |= {key: tuple(raw[key]) for key in ("excluded", "runs", "files", "results", "named")} | {"only": tuple(raw.get("only", ()))}
    return Asked(**{**raw, "here": Shape(**raw["here"]), "network": Network(raw["network"])})


def save_state(folder: Path, state: State) -> None:
    gpu_jobs.write_json(folder / STATE, dataclasses.asdict(state))


def load_state(folder: Path) -> State:
    raw = gpu_jobs.read_json(folder / STATE) or {}
    try:
        return gpu_jobs.typed(State(**{name: value for name, value in raw.items() if name in State.__dataclass_fields__}))  # a newer version's fields are left
    except TypeError:  # damaged
        return State()


def projects() -> dict[str, str]:
    """What `gpujobs-pool paid PROJECT ...` set for all jobs of a project."""
    raw = gpu_jobs.read_json(base() / PROJECTS) or {}
    return {str(name): str(value) for name, value in raw.items() if value in set(Paid)}


def set_project(project: str, paid: Paid) -> None:
    rest = {name: value for name, value in projects().items() if name != project}
    base().mkdir(parents=True, exist_ok=True, mode=fetch_record.PRIVATE_DIR)
    gpu_jobs.write_json(base() / PROJECTS, rest if paid is Paid.DEFAULT else {**rest, project: str(paid)})


def paid_of(asked: Asked, state: State, of_projects: Mapping[str, str]) -> Paid:
    if state.ask:
        return Paid.NO
    return Paid(state.paid or of_projects.get(asked.project, Paid.DEFAULT))


def alone(*, wait: bool) -> AbstractContextManager[bool]:
    """Whether no other process of this user places jobs now; with `wait`, once none does."""
    return fetch_record.alone_in(base(), wait=wait)


@dataclass(frozen=True)
class Placed:
    """A placed job in the queue."""

    job: gpu_jobs.QueuedJob
    record: Mapping[str, object]
    folder: Path
    asked: Asked
    state: State = field(default_factory=State)

    def is_here(self, job: gpu_jobs.QueuedJob | None = None) -> bool:
        """Whether slurm has the job, or `job`, a later look at it, in the shape in which it runs on this slurm's own machines. Without a GPU to
        tell by, only the mark does; one with a GPU was perhaps handed in by older tools, which left no mark on a job that has no machine."""
        job = job or self.job
        return not (job.outside or job.nowhere) if self.asked.here.cpu_only else job.uses_card


def queued(queue: Sequence[gpu_jobs.QueuedJob]) -> list[Placed]:
    """This user's placed jobs; one whose folder cannot be read is left to itself."""
    me, found = gpu_jobs.current_user(), []
    for job in queue:
        record = (gpu_jobs.read_sidecar(job.job_id, me) or {}) if job.user == me else {}
        if folder := of_job(record):
            with contextlib.suppress(OSError, ValueError, TypeError, KeyError):
                found.append(Placed(job, record, folder, load_asked(folder), load_state(folder)))
    return found


def folders_kept(queue: Sequence[gpu_jobs.QueuedJob]) -> set[Path]:
    """Every folder a placed job in the queue may still need: its own, and that of its work at each machine."""
    return {folder for one in queued(queue) for folder in (one.folder, *map(Path, one.asked.works.values()))}


def prune(queue: Sequence[gpu_jobs.QueuedJob] | None, *, keep_days: float, now: float) -> int:
    """Delete the folders of jobs that left the queue over `keep_days` ago; how many."""
    if queue is None:
        return 0
    kept, gone = folders_kept(queue), 0
    for path in base().glob(f"*/{JOB}"):
        newest = max(file.stat().st_mtime for file in (path, path.with_name(STATE)) if file.exists())
        if path.parent not in kept and now - newest > keep_days * DAY_S:
            shutil.rmtree(path.parent)
            gone += 1
    return gone
