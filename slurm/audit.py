#!/usr/bin/env python3
"""List GPU work on this machine that belongs to no slurm job and no live GPU lease.

Design 3.10. A GPU compute process is ACCOUNTED FOR when its cgroup is a slurm job's (`job_<id>` in
its path), or it shares the systemd unit cgroup of a live lease's pid, or it descends from that pid
(a lease names the OWNER process, a service's or a queue's, not the GPU process itself), or it runs in
a docker container labelled `gpu-lease-project=<project>` while that project holds a live lease (a
container's processes descend from containerd, not from the lease owner), or in a container labelled
`slurm-job=<J>` while J runs on this node holding a GPU or shards and the container was made during J's current
run (`job_container_reason`). Anything else is printed as unregistered, a labelled container with the reason.
Where no cgroup fences the cards (a user-mode install, `Site.cooperative_gpus`) a job's process or container is also
checked against the cards slurm gave that job: work of J on another card is reported (`wrong_card_reason`).
Prints only; the in-job occupancy check is what blocks a launch.
"""

from __future__ import annotations

import argparse
import functools
import re
import sys
from collections.abc import Callable
from pathlib import Path
from typing import NamedTuple

sys.path.insert(0, str(Path(__file__).resolve().parent))

import gpu_jobs  # noqa: E402 - path set just above
from gpu_jobs import cgroup_of  # noqa: E402 - also used as audit.cgroup_of
from job_wrapper import gpu_mib_by_pid  # noqa: E402


def parent_of(pid: int, proc: Path = Path("/proc")) -> int:
    try:
        stat = (proc / str(pid) / "stat").read_text(encoding="utf-8")
    except OSError:
        return 0
    return int(stat.rsplit(")", 1)[1].split()[1])


def descends_from(pid: int, ancestor: int, proc: Path = Path("/proc")) -> bool:
    seen = set()
    while pid > 1 and pid not in seen:
        if pid == ancestor:
            return True
        seen.add(pid)
        pid = parent_of(pid, proc)
    return False


#: slurmstepd's process title for a job's step: `slurmstepd: [77.batch]`, `slurmstepd: [77.0]` (slurm sets it with setproctitle).
_STEPD_TITLE = re.compile(r"^slurmstepd: \[(\d+)(?:\.[\w]+)?\]")


def job_of_ancestry(pid: int, proc: Path = Path("/proc")) -> str | None:
    """The slurm job whose step daemon is an ancestor of `pid`, by its process title; None for a process no step started.
    Where a job has no cgroup (a user-mode install) this is how a job's process is told from one started outside slurm."""
    seen = set()
    while pid > 1 and pid not in seen:
        seen.add(pid)
        try:
            title = (proc / str(pid) / "cmdline").read_bytes().split(b"\0", 1)[0].decode(errors="replace")
        except OSError:
            title = ""
        if found := _STEPD_TITLE.match(title):
            return found[1]
        pid = parent_of(pid, proc)
    return None


def command_of(pid: int, proc: Path = Path("/proc")) -> str:
    try:
        text = (proc / str(pid) / "cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace").strip()
    except OSError:
        return "?"
    return gpu_jobs.printable(text)  # any user's process: shown in admins' terminals


class Stray(NamedTuple):
    """GPU work no job and no lease accounts for; `why` says why a labelled container is not excused."""

    pid: int
    mib: float
    command: str
    why: str = ""


def holder_reason(job_id: str, queue: list[gpu_jobs.QueuedJob] | None, here: str, what: str) -> str:
    """Why GPU work of job `job_id` (`what`: "container of", "process of") is not slurm's allocation of a card here;
    "" when the job runs on this node holding a GPU or shards."""
    if queue is None:
        return f"{what} job {job_id}; the queue could not be read"
    job = next((j for j in queue if j.job_id == job_id), None)
    if job is None or job.state != gpu_jobs.State.RUNNING:
        return f"{what} job {job_id}, which is not running"
    if job.node != here:
        return f"{what} job {job_id}, which runs on {job.node or 'no node'}, not here"
    if not job.uses_card:
        return f"{what} job {job_id}, which holds no GPU or shards"
    return ""


def wrong_card_reason(job: gpu_jobs.QueuedJob, process_cards: frozenset[str] | None, uuid_of: dict[int, str], what: str) -> str:
    """Why work of `job` on `process_cards` is not on the cards slurm gave the job; "" when it is, or when either side is not
    known (slurm lists no card for the job, the site file does not name its uuids, nvidia-smi names no card for the process):
    an unknown card is not reported."""
    held = {uuid_of[i] for i in job.gpu_indices if i in uuid_of}
    off = (process_cards or frozenset()) - held
    if not held or not off:
        return ""
    return f"{what} job {job.job_id} on card {', '.join(sorted(off))}, which job {job.job_id} does not hold"


def job_container_reason(container: gpu_jobs.JobContainer, queue: list[gpu_jobs.QueuedJob] | None, here: str,
                         gpus_here: int | None, cards_checked: bool = False) -> str:
    """Why GPU work in a container labelled `slurm-job=J` is not slurm's allocation of this card; "" when it is: J runs
    on this node, holds a GPU or shards, the node has one GPU (docker is not held to slurm's devices, so on several
    the GPU J holds would have to be matched; `cards_checked`: the caller matches it, `wrong_card_reason`), and the
    container was made during J's current run (not left by an earlier run of the same id). A multi-node job's node list
    never equals one host: never excused."""
    job_id = container.job_id
    if why := holder_reason(job_id, queue, here, "container of"):
        return why
    job = next(j for j in queue or [] if j.job_id == job_id)
    if gpus_here != 1 and not cards_checked:
        return f"container of job {job_id}, on a node with {gpus_here or 'an unknown number of'} GPUs: which one it holds is not checked"
    if not container.of_run(job):
        return f"container of job {job_id}, made before its current run started"
    return ""


def unregistered(
    usage: dict[int, float] | None = None,
    lease_dir: Path | None = None,
    proc: Path = Path("/proc"),
    label_of: Callable[[str, str], str] = gpu_jobs.container_label,
    *,
    containers: Callable[[], list[gpu_jobs.JobContainer] | None] | None = None,  # default gpu_jobs.known_containers
    queue: Callable[[], list[gpu_jobs.QueuedJob] | None] | None = None,  # default gpu_jobs.read_queue
    here: str | None = None,
    gpus_here: Callable[[str], int | None] | None = None,
    cards: Callable[[], dict[int, frozenset[str]] | None] | None = None,  # default gpu_jobs.gpu_cards_by_pid
) -> list[Stray]:
    """GPU work no job and no lease accounts for, a labelled container's with the reason. The job
    containers and the queue are asked for once, and only when some process is not accounted for by a lease; either not
    answering (None) excuses nothing. A process in a job's cgroup is that job's only if the job holds a GPU or shards, and,
    where no cgroup fences the cards, only if it computes on cards that job holds."""
    usage = gpu_mib_by_pid() if usage is None else usage
    containers, queue = containers or gpu_jobs.known_containers, queue or gpu_jobs.read_queue  # looked up when called
    lease_dir = lease_dir or gpu_jobs.LEASE_DIR
    if lease_dir and not gpu_jobs.lease_folder_readable(lease_dir):
        return []  # services' work cannot be told from unregistered work (`report` says so)
    leases = gpu_jobs.lease_pids(lease_dir) if lease_dir else {}
    lease_cgroups = {cgroup_of(pid, proc) for pid in leases} - {""}
    found = []
    host = here or gpu_jobs.this_host()
    # each asked once, and only when a process is not otherwise accounted for
    listed, read_queue = functools.cache(containers), functools.cache(queue)
    gpus = functools.cache(lambda: (gpus_here or _gpus_on)(host))
    cooperative = functools.cache(lambda: gpu_jobs.load_site().cooperative_gpus)  # no cgroup fences the cards: compare them
    process_cards = functools.cache(cards or gpu_jobs.gpu_cards_by_pid)
    uuid_of = functools.cache(lambda: {g.index: g.uuid for n in gpu_jobs.load_site().nodes if n.name == host for g in n.gpus})

    def off_card(job_id: str, pid: int, what: str) -> str:
        job = next((j for j in read_queue() or [] if j.job_id == job_id), None)
        return wrong_card_reason(job, (process_cards() or {}).get(pid), uuid_of(), what) if job and cooperative() else ""

    def cards_known(job_id: str, pid: int) -> bool:
        """Whether `off_card` can compare: no cgroup fences the cards, slurm lists a card of the job that the site file names,
        and nvidia-smi names this process's card. Otherwise a container's label says nothing about which card it holds."""
        job = next((j for j in read_queue() or [] if j.job_id == job_id), None)
        return bool(job and cooperative() and pid in (process_cards() or {}) and any(i in uuid_of() for i in job.gpu_indices))

    for pid, mib in sorted(usage.items()):
        cgroup = cgroup_of(pid, proc)
        if cgroup in lease_cgroups or any(descends_from(pid, owner, proc) for owner in leases):
            continue
        if job_id := gpu_jobs.job_of_cgroup(cgroup) or job_of_ancestry(pid, proc):
            # inside a job: slurm's only if that job holds a GPU or shards (2026-12-03: a CPU job's spawned workers were
            # reported holding contexts on the card, and this check excused every process in any job)
            if why := holder_reason(job_id, read_queue(), host, "process of") or off_card(job_id, pid, "process of"):
                found.append(Stray(pid, mib, command_of(pid, proc), why))
            continue
        if "slurmstepd.scope/" in cgroup:
            continue
        if label_of(cgroup, "gpu-lease-project") in leases.values():
            continue
        container = next((c for c in listed() or [] if gpu_jobs.within(cgroup, c.cgroup)), None)
        why = ""
        if container is not None:
            why = (job_container_reason(container, read_queue(), host, gpus(), cards_checked=cards_known(container.job_id, pid))
                   or off_card(container.job_id, pid, "container of"))
            if not why:
                continue
        found.append(Stray(pid, mib, command_of(pid, proc), why))
    return found


def _gpus_on(host: str) -> int | None:
    """How many GPUs the site file gives this host's node; None when it is not a node of the site."""
    return next((len(n.gpus) for n in gpu_jobs.load_site().nodes if n.name == host), None)


def leftover_containers(containers: list[gpu_jobs.JobContainer] | None, queue: list[gpu_jobs.QueuedJob] | None,
                        here: str, now: float) -> list[str]:
    """Report lines for labelled containers no current run on this node owns (its job ended, runs elsewhere, or the
    container is an earlier run's). Slurm's Epilog removes them when the job ends and the health check sweeps what it
    missed, so one listed for minutes is one neither could remove. Nothing when the containers or the queue cannot be
    read (no health-check map and no docker access)."""
    if containers is None or queue is None:
        return []
    by_id = {job.job_id: job for job in queue if job.active and job.node == here}  # an ending job's are still its own
    stale = [c for c in containers if not (job := by_id.get(c.job_id)) or not c.of_run(job)]
    return [f"[audit] container {c.short} of job {c.job_id}, made {int(now - c.created) // 60} min ago, "
            f"{'running' if c.cgroup else 'stopped'}: its job's current run is not on this node" for c in stale]


def report(found: list[Stray], lease_dir: Path | None = None) -> list[str]:
    lease_dir = lease_dir or gpu_jobs.LEASE_DIR
    if lease_dir and not gpu_jobs.lease_folder_readable(lease_dir):
        return [(f"[audit] the lease folder {lease_dir} is not readable by {gpu_jobs.current_user()}, so services' GPU work "
                 "cannot be told apart from unregistered work")]
    if not found:
        return ["[audit] no GPU work outside slurm and the lease protocol"]
    lines = ["[audit] GPU work outside slurm and outside the lease protocol (unregistered):"]
    lines += [f"[audit]   pid {s.pid}, {s.mib:.0f} MiB: {s.command[:160]}" + (f" ({s.why})" if s.why else "") for s in found]
    return lines


def main() -> int:
    argparse.ArgumentParser(description=__doc__.splitlines()[0]).parse_args()
    print("\n".join(report(unregistered())))
    return 0


if __name__ == "__main__":
    sys.exit(main())
