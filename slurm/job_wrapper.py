#!/usr/bin/env python3
"""Run one slurm job's command: wait for the card, re-check the code, run, measure, record.

Design 3.4-3.5 (`design notes`). `submit.py` writes an
sbatch script whose only line runs this wrapper. In order:

1. WAIT (GPU and urgent jobs) until the keeper holds slurm's GPU lease (`gpu_lease_keeper.py`; only when
   the site has a lease) and the job's own GPUs show no compute process outside
   its cgroup (`nvidia-smi` inside the job sees only the GPUs slurm gave it; run before this job's own
   command starts, so any other process belongs to something else). Polls
   every `--poll` s up to `--wait-limit` s, then exits non-zero saying what it waited for: the job ends
   FAILED and, under `kill_invalid_depend`, its dependents are cancelled. A SIGTERM here ends it at once.
2. RE-CHECK the submission's manifest (`dgx/assert_code_parity.py --check-manifest`) when there is one,
   so a file changed during the queue wait is caught before launch.
3. RUN the command as a CHILD in its own process group, never `exec`: the wrapper must stay alive to
   sample it. On SIGTERM it passes the signal to the whole group (slurm signals only the job script's own
   process: stage C test 3), records it with who sent it (process id, user, command: a signal from outside
   slurm leaves no other trace), and keeps waiting while the child saves its checkpoint, until `KillWait` ends.
4. MEASURE every `--sample` s: GPU memory, over all the job's GPUs, of the processes in this job's cgroup
   and of docker containers labelled `slurm-job=<id>` (`nvidia-smi`), and the cgroup's `memory.current`/`memory.peak` and what it holds that the host cannot take back
   (`gpu_jobs.held_bytes`: page cache it could drop left out, as the memory guard counts it; the leg's
   `peak_mem_bytes`, which `--mem auto` sizes from, is the highest of those samples) (the CPU side; GPU memory is not charged to the cgroup on the
   GB10, trial B2), appended to `footprints/<job id>.jsonl`. The per-job node-exporter textfile
   (`metrics/job_<id>.prom`) is not written here: the wrapper runs as the job's user, and only the agent may write
   that directory, so the agent measures the same numbers itself.
5. RECORD the leg's outcome in the job's sidecar (exit status, signal, restart count, peaks), and REPORT what the run
   used (D37): two lines after the exit line, `[job] used: memory peak ... of ... asked, waited on memory ...% of the run
   (all work ...%); cores ... on average of ... held` (the waits are the cgroup's `memory.pressure`, D51) and
   `[job] for the same work next time: --mem ... --cpus ...` (`usage_lines`), kept in the leg's `usage` so `wait.py`
   can repeat them. Never per user; the project decides its next request.
6. A KILL BY THE HOST'S OOM GUARD is not a finished run. The guard signals a process of the job directly, not through
   slurm, and a training loop that catches SIGTERM exits 0 (2026-10-22: job 428 was recorded COMPLETED at 14.6 of
   23.5 h and its afterok chain started). The agent records each such kill (`agent/oom_kills/`); when the command ended
   without slurm having signalled the wrapper and such a record names this leg, the job ends KILLED_FOR_MEMORY, and a
   `resume` job is first requeued (`scontrol requeue`, its owner's right), at most KILLED_LEGS_LIMIT legs in a row.
7. LAUNCH RE-CHECK on a part-time machine (`--require`, given only to a job `submit.py` found portable; run only when
   slurm put the job in `part_time`, so never on the main node): the paths and architecture `portability.decide` saw at
   submission must still hold here. If not, the wrapper says why, records a `launch_refused` event in this machine's
   state folder and requeues the job. A job cannot bar a node from itself while it runs (slurm: "Job is no longer
   pending execution", measured 2026-10-31), so `node_check.py` (root) reads the event and, once the job waits again,
   sets its `ExcNodeList` if the event's owner is the job's owner. LAUNCH_REFUSALS_LIMIT refusals in a row fail the job.
8. A PLACED job (`--placed DIR`, `placement/`) may run on another machine. What slurm gave it decides: with a GPU, or for a job that needs
   none without a mark of another machine, all of the above; else the wrapper runs the driver of the machine the job's record names, and none of the card, lease and code checks, for the
   work runs there from its frozen copy. Without a machine in the record the job holds itself until `placement` gives it one.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import pwd
import shutil
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Mapping, MutableMapping
from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path
from typing import IO, NamedTuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
#: The memory guard for torch (hostguard.py) and the sitecustomize.py that loads it in any Python with it on its path.
HOSTGUARD_DIR = Path(__file__).resolve().parents[1] / "hostguard"
sys.path.insert(0, str(HOSTGUARD_DIR))

import busy  # noqa: E402 - path set just above
import cores  # noqa: E402
import gpu_jobs  # noqa: E402
import memory_guard  # noqa: E402
import open_files  # noqa: E402
import portability  # noqa: E402
import site_config  # noqa: E402
from gpu_jobs import (  # audit.py imports gpu_mib_by_pid from here
    CGROUP_ROOT,
    DOCKER_SOCKETS,
    DOCKER_TIMEOUT_S,
    MemoryFile,
    cgroup_pids,
    container_bytes,
    gpu_mib_by_pid,
    job_containers,
    job_pids,
    read_int,
)

#: Slurm sets this in the environment of a job that asked for shards of a card.
SHARDS_ENV = "SLURM_SHARDS_ON_NODE"
#: Slurm sets this in the environment of a batch job it gave GPUs (sbatch(1), OUTPUT ENVIRONMENT VARIABLES).
JOB_GPUS_ENV = "SLURM_JOB_GPUS"
PREFLIGHT = Path(__file__).resolve().parents[1]
PARITY = PREFLIGHT / "dgx" / "assert_code_parity.py"
DRIVER = Path(__file__).resolve().parent / "outside_run.py"


class Exit(IntEnum):
    """The wrapper's own exit codes; any other code is the command's."""

    NO_COMMAND = 2
    CARD_NOT_READY = 3  # the wait limit passed
    CODE_CHANGED = 4  # the manifest re-check failed
    KILLED_FOR_MEMORY = 5  # the host's OOM guard killed the run, whatever the command's own exit status
    LAUNCH_CHECK_FAILED = 6  # a part-time machine was unfit for the job: requeued, or failed after LAUNCH_REFUSALS_LIMIT in a row
    NOT_HELD = 7  # a placed job had no machine yet, and slurm refused to hold it


#: After the command ends, how long to wait for the agent's record of an OOM-guard kill. The agent writes it as the
#: guard signals, before the process has exited, so it is normally there already.
KILL_RECORD_WAIT_S = 3.0
#: A kill of a process other than the command itself (a data-loader worker, say) counts only if the command ended this
#: soon after it: the guard's own wait for the process (10 s), slurm's KillWait to save a checkpoint (120 s), and room.
KILL_WINDOW_S = 180.0
#: A `resume` job killed this many legs in a row fails instead of being requeued again: slurm's MaxBatchRequeue covers
#: only failed launches, so a memory shortage that persists would otherwise requeue it for ever.
KILLED_LEGS_LIMIT = 3
#: A job whose launch check fails this many times in a row fails instead of being requeued again: the node's exclusion
#: is applied by `node_check.py` within about a minute, and if it never lands the job would otherwise loop for ever.
LAUNCH_REFUSALS_LIMIT = 3


#: `submit.py` writes a job's record once sbatch has given its number, and the job may start before that.
RECORD_WAIT_S = 10.0
#: How often, and how many seconds apart, slurm is asked for a placed job's mark before the job holds itself: a controller that restarts
#: is back within the minute.
MARK_ASKS, MARK_EVERY_S = 7, 10.0


def foreign_gpu_processes(own_pids: set[int], output: str | None = None,
                          held_uuids: set[str] | None = None) -> list[tuple[int, str]] | None:
    """(pid, gpu uuid) of every compute process on this job's GPUs that is not in `own_pids`; None when nvidia-smi
    does not answer (missing, hung or failing), so the caller cannot mistake an unknown card for a free one.

    Under cgroup device fencing nvidia-smi shows only this job's GPUs. Without it (a user-mode install) `held_uuids`, the
    GPUs of CUDA_VISIBLE_DEVICES, limits the look to them, so another job's card is not this job's."""
    if output is None:
        output = gpu_jobs.nvidia_smi("--query-compute-apps=pid,gpu_uuid", "--format=csv,noheader", timeout=30)
        if output is None:
            return None
    found: list[tuple[int, str]] = []
    for line in output.splitlines():
        pid, _, uuid = line.partition(",")
        try:
            if int(pid) not in own_pids and (held_uuids is None or uuid.strip() in held_uuids):
                found.append((int(pid), uuid.strip()))
        except ValueError:
            continue
    return found


def card_is_free(own_pids: set[int], max_jobs: int = 1, shard_job: bool = False,
                 held_uuids: set[str] | None = None) -> tuple[bool, str]:
    """Free when no compute process outside this job's cgroup is on its GPUs; declared sharing skips the check.

    A shard job (slurm sets SLURM_SHARDS_ON_NODE) shares the card with other slurm jobs by design, so it refuses only
    on a compute process that belongs to no slurm job and no lease (`audit.unregistered`)."""
    if shard_job:
        import audit  # lazy: audit imports this module

        usage = gpu_jobs.gpu_usage()
        if usage is None:
            return False, "nvidia-smi did not answer, so the card's occupancy is unknown"
        stray = audit.unregistered(usage)
        if not stray:
            return True, ""
        return False, "compute process(es) outside slurm and the lease protocol: " + ", ".join(
            f"pid {s.pid}" + (f" ({s.why})" if s.why else "") for s in stray)
    if max_jobs > 1:
        return True, ""
    foreign = foreign_gpu_processes(own_pids) if held_uuids is None else foreign_gpu_processes(own_pids, held_uuids=held_uuids)
    if foreign is None:  # as dgx/assert_gpu_free.py did: occupancy unknown is not free
        return False, "nvidia-smi did not answer, so the card's occupancy is unknown"
    if not foreign:
        return True, ""
    return False, "compute process(es) outside this job: " + ", ".join(f"pid {p} on {u}" for p, u in foreign)


def wait_for_card(
    *,
    needs_lease: bool,
    limit_s: float,
    poll_s: float,
    lease_admitted=gpu_jobs.slurm_lease_admitted,
    lease_source: str = "the lease file",
    card_free=card_is_free,
    clock=time.monotonic,
    sleep=time.sleep,
) -> tuple[bool, str]:
    """True once the lease is held for slurm (if needed) and the card is free; False with the reason at the limit."""
    start = clock()
    while True:
        if needs_lease and not lease_admitted():
            reason = ("the keeper does not hold slurm's GPU lease yet (a service or another project has the card; "
                      f"read from {lease_source})")
        else:
            free, detail = card_free()
            if free:
                return True, ""
            reason = f"the card is not free: {detail}"
        if clock() - start >= limit_s:
            return False, reason
        sleep(poll_s)


def job_cgroup(proc_cgroup: Path = Path("/proc/self/cgroup")) -> Path | None:
    """This job's cgroup directory: the component right after slurm's `*slurmstepd.scope`.

    That is `job_<id>` on 23.11 (`<node>_slurmstepd.scope`) and the job's SLUID on 26.05 (`slurmstepd.scope`).
    """
    try:
        line = proc_cgroup.read_text(encoding="utf-8").strip().splitlines()[0]
    except (OSError, IndexError):
        return None
    parts = line.split("::", 1)[-1].strip("/").split("/")
    scopes = [i for i, part in enumerate(parts) if part.endswith("slurmstepd.scope")]
    if not scopes or scopes[0] + 1 >= len(parts):
        return None
    return CGROUP_ROOT.joinpath(*parts[: scopes[0] + 2])


def sample(cgroup: Path | None, fallback_pids: set[int], job_id: str = "", since: float = 0.0) -> dict[str, object]:
    """One footprint row. `mem_*` are the job's cgroup; `ctr_*` the run's docker containers (labelled with the job and
    created since `since`), whose processes are outside that cgroup: their own cgroups' memory, and their card memory
    in `gpu_mib`. Without a job id, no docker call. `ctr_ids` is None when docker did not answer (not "none")."""
    usage = gpu_mib_by_pid()
    listed = job_containers(job_id, since=since) if job_id else []
    containers = listed or []
    pids = job_pids(cgroup, fallback_pids, set(usage), containers)
    gpu = {pid: mib for pid, mib in usage.items() if pid in pids}
    return {
        "t": int(time.time()),
        "gpu_mib": sum(gpu.values()),
        "gpu_by_pid": gpu,
        "gpu_others": len(usage) - len(gpu),  # compute processes on the card that are not this job's
        "mem_current": read_int(cgroup / "memory.current") if cgroup else None,
        "mem_peak": read_int(cgroup / "memory.peak") if cgroup else None,
        # what the memory guard counts (page cache it could drop left out): the figure a job is sized by
        "mem_held": gpu_jobs.held_bytes(cgroup) if cgroup else None,
        "ctr_ids": None if listed is None else [c.short for c in containers],
        "ctr_current": container_bytes(containers, MemoryFile.CURRENT),
        "ctr_peak": container_bytes(containers, MemoryFile.PEAK),
    }


def docker_answers(job_id: str, since: float) -> bool:
    """One docker call per leg, before the command starts: when docker is absent, refuses this user or does not answer,
    the leg makes no other (a hung daemon would stall every 1-s memory-stop poll, D44, and CPU jobs of users who cannot
    reach docker would pay for nothing). Said once in the job's log when this user may use docker and it did not
    answer; a user without access to docker's socket is simply not using it."""
    if job_containers(job_id, since=since) is not None:
        return True
    runtime = gpu_jobs.container_runtime()  # the account's own podman has no socket to ask about
    if shutil.which(runtime) and (runtime is not site_config.ContainerRuntime.DOCKER or any(os.access(sock, os.R_OK | os.W_OK) for sock in DOCKER_SOCKETS)):
        print(f"[job] {runtime} did not answer: this run's containers are not counted or signalled", file=sys.stderr, flush=True)
    return False


def pass_term(job_id: str, since: float, run: Callable[..., subprocess.CompletedProcess] | None = None,
              told: frozenset[str] = frozenset()) -> list[str]:
    """Send SIGTERM to the run's running containers not yet `told`, which slurm's signal never reaches (they are the
    docker daemon's): with `wait_for_containers` a detached one then has the job's KillWait to save its work before the
    Epilog removes it. The ids signalled."""
    run = run or subprocess.run
    containers = [c for c in job_containers(job_id, since=since, run=run) or [] if c.cgroup and c.id not in told]  # running
    if containers:
        with contextlib.suppress(OSError, subprocess.SubprocessError):
            run([gpu_jobs.container_runtime(), "kill", "--signal", "TERM", *(c.id for c in containers)], capture_output=True, text=True,
                timeout=DOCKER_TIMEOUT_S, check=False)
        for c in containers:
            print(f"[job] passed SIGTERM to container {c.short}", file=sys.stderr, flush=True)
    return [c.id for c in containers]


def wait_for_containers(job_id: str, since: float, *, poll_s: float = 1.0, sleep: Callable[[float], None] = time.sleep) -> None:
    """After slurm's SIGTERM, wait while the run's containers still run (`pass_term` told them), so a detached one gets
    the job's KillWait to save its work. Slurm's SIGKILL at KillWait's end bounds the wait (this process is in the job's
    cgroup; its containers are not), and the leg's records are written before, so that SIGKILL loses nothing."""
    waiting: set[str] = set()
    while running := {c.short for c in job_containers(job_id, since=since) or [] if c.cgroup}:
        for cid in sorted(running - waiting):
            print(f"[job] waiting for container {cid} to stop (slurm ends the wait at KillWait)", file=sys.stderr, flush=True)
        for cid in sorted(waiting - running):
            print(f"[job] container {cid} stopped", file=sys.stderr, flush=True)
        waiting = running
        sleep(poll_s)
    for cid in sorted(waiting):
        print(f"[job] container {cid} stopped", file=sys.stderr, flush=True)


_WARNED: set[str] = set()


def best_effort(what: str, action: Callable[..., object], *args: object) -> object | None:
    """Bookkeeping never fails a job. The shared state directories are open to every user, so a record file another
    user planted under this job's id (or a full disk) must cost only the record: one warning line per `what`, and
    the command's own exit status stays the job's."""
    try:
        return action(*args)
    except OSError as error:
        if what not in _WARNED:
            _WARNED.add(what)
            print(f"[job] warning: {what} not recorded: {error}", file=sys.stderr, flush=True)
        return None


def open_footprint(path: Path) -> IO[str]:
    path.parent.mkdir(parents=True, exist_ok=True)
    return path.open("a", encoding="utf-8")


def append_row(out: IO[str], row: dict[str, object]) -> None:
    out.write(json.dumps(row) + "\n")
    out.flush()


#: How often a running command's wrapper looks for a memory stop of its run (D44): the agent escalates after ACK_S.
STOP_POLL_S = 1.0


def carry_out_stop(job_id: str, pid: int, leg_started: float) -> dict[str, object] | None:
    """A memory stop the agent asked for this leg (D44): acknowledge it in the job's record, then SIGKILL the command's
    process group. The kill description, or None when there is no stop of this leg."""
    request = memory_guard.StopRequest.read(job_id, log=lambda line: print(f"[job] {line}", file=sys.stderr, flush=True))
    if request is None or not request.for_leg(leg_started):
        return None
    now = time.time()
    best_effort("sidecar", lambda: gpu_jobs.update_sidecar(job_id, **request.ack_fields(now)))
    with contextlib.suppress(ProcessLookupError):
        os.killpg(pid, signal.SIGKILL)
    print(f"[job] stopped by the memory guard: free memory was {gpu_jobs.size_text(request.free)}, and this run held "
          f"{gpu_jobs.size_text(request.held + request.card)} (memory + card) of its {gpu_jobs.size_text(request.ask)} ask",
          file=sys.stderr, flush=True)
    return request.kill_description(pid, now)


#: Signals taken by `waited_signal`: SIGTERM to pass on, SIGCHLD only to wake when the command ends.
WAITED = frozenset({signal.SIGTERM, signal.SIGCHLD})


def waited_signal(timeout: float, ended: Callable[[], int | None]) -> signal.struct_siginfo | None:
    """A SIGTERM or SIGCHLD that came while waiting up to `timeout` s; None after the timeout, or at once when
    `ended()` (asked after blocking, so an exit just before cannot be missed) already has an exit status. Taken with
    sigtimedwait, because a Python handler is never told who sent a signal; blocked only for the wait, so commands
    started elsewhere inherit the usual mask, and a SIGTERM outside the wait still reaches the handler."""
    old = signal.pthread_sigmask(signal.SIG_BLOCK, WAITED)
    try:
        return None if ended() is not None else signal.sigtimedwait(WAITED, timeout)
    finally:
        signal.pthread_sigmask(signal.SIG_SETMASK, old)


def sender_text(info: signal.struct_siginfo) -> str:
    """Who sent a signal: 'SIGTERM from pid 123 (user alice: kill 456)'. A signal from the kernel has no sender."""
    name = signal.Signals(info.si_signo).name
    if info.si_code > 0:  # SI_KERNEL and the fault codes: no process sent it
        return f"{name} from the kernel (code {info.si_code})"
    if info.si_pid == 0:  # sent from another pid namespace (a container): the kernel hides the sender's pid
        return f"{name} from a process outside this machine's process list (uid {info.si_uid})"
    try:
        user = pwd.getpwuid(info.si_uid).pw_name
    except KeyError:
        user = f"uid {info.si_uid}"
    try:  # read at once: the sender may be gone in a moment
        command = Path(f"/proc/{info.si_pid}/cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace").strip()
    except OSError:
        command = ""
    command = "".join(c if c.isprintable() else " " for c in command[:200])  # one log line, whatever the sender's argv
    return f"{name} from pid {info.si_pid} (user {user}: {command or 'already gone'})"


def note_sender(senders: list[str], info: signal.struct_siginfo) -> None:
    senders.append(sender_text(info))
    print(f"[job] {senders[-1]}", file=sys.stderr, flush=True)


def holds_gpu(environ: Mapping[str, str]) -> bool:
    """Whether slurm gave this job GPUs, or shards of one."""
    return JOB_GPUS_ENV in environ or SHARDS_ENV in environ


def hide_gpu_unless_held(environ: MutableMapping[str, str], *, gpu_asked: bool) -> str:
    """Hide every GPU from a job that holds none, in `environ` (the command inherits it), and say which was decided.

    A job holds a GPU when it was submitted as GPU work (`gpu_asked`: it waits for the card or the lease) or slurm gave
    it GPUs or shards. Any other job gets `CUDA_VISIBLE_DEVICES` and `HIP_VISIBLE_DEVICES` empty, so a library that
    looks for a GPU by itself (torch, in each worker process) opens no context on the card outside slurm and the lease
    (2026-12-03: CPU job workers were reported holding contexts on the card while a GPU job waited)."""
    if gpu_asked or holds_gpu(environ):
        return "[job] GPU: held by this job, left visible"
    environ.update(dict.fromkeys(gpu_jobs.GPU_VISIBILITY_VARS, ""))
    return f"[job] GPU: none held, hidden ({', '.join(f'{name}=' for name in gpu_jobs.GPU_VISIBILITY_VARS)})"


def cap_torch(environ: MutableMapping[str, str], *, gpu_asked: bool) -> str | None:
    """Load hostguard in every Python the command starts, whatever virtualenv it uses, and say so; None for a job without
    a GPU. Slurm's cgroup does not count GPU memory, so on a unified pool nothing else holds a job back before the host
    is empty (2026-12-23: a 4 GB ask took about 90 GB in under 30 s and the box went down)."""
    if not gpu_asked:
        return None
    before = environ.get("PYTHONPATH")
    environ["PYTHONPATH"] = f"{HOSTGUARD_DIR}{os.pathsep}{before}" if before else str(HOSTGUARD_DIR)
    return "[job] GPU memory: torch may take what the host can spare when it first uses the card, less a reserve (hostguard)"


def run_and_measure(
    command: list[str], footprint: Path, cgroup: Path | None, sample_s: float, job_id: str = "", leg_started: float = 0.0,
    meter: busy.Meter | None = None, on_settled: Callable[[], None] = lambda: None,
) -> dict[str, object]:
    """`meter` is fed how busy the card is; `on_settled` runs once, beside the loop, when that is known."""
    received: list[int] = []
    senders: list[str] = []  # who sent the signals taken while waiting (most of them; see waited_signal)

    # The command runs in its own process group, and SIGTERM is passed on to all of it. Measured 2026-10-16
    # (stage C test 3): on pre-emption slurm signals only the job script's own process when the job has no
    # `srun` steps (`man slurm.conf`, GraceTime: the signals go to "the tasks and the containing batch
    # script"), so a child that is not told never saves; it is SIGKILLed when KillWait ends.
    # The handler is set before the child starts, so a SIGTERM in between is not lost: it waits in `missed` and is
    # passed on once, as soon as the child exists.
    child: subprocess.Popen[bytes] | None = None
    missed: list[int] = []

    def forward(signum: int, _frame: object) -> None:
        pass_on(signum)

    def pass_on(signum: int) -> None:
        received.append(signum)
        if child is None:
            missed.append(signum)
            return
        with contextlib.suppress(ProcessLookupError):
            os.killpg(child.pid, signum)

    signal.signal(signal.SIGTERM, forward)
    docker = bool(job_id) and docker_answers(job_id, leg_started)
    child = subprocess.Popen(command, start_new_session=True)
    if missed:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(child.pid, missed[0])
    peak_gpu, peak_mem, peak_ctr, peak_total = 0.0, 0, 0, 0
    held_seen = False  # whether the held figure was read at least once this leg
    told: set[str] = set()  # containers already sent the job's SIGTERM
    stopped: dict[str, object] | None = None
    # waits in short slices so a memory stop is seen within STOP_POLL_S; samples every sample_s
    begun = time.monotonic()
    next_sample = begun + sample_s
    settled = False
    out = best_effort("footprint", open_footprint, footprint)
    with out or contextlib.nullcontext():
        while True:
            info = waited_signal(min(STOP_POLL_S, sample_s), child.poll)
            if info is not None and info.si_signo == signal.SIGTERM:
                pass_on(info.si_signo)  # first: naming the sender (a user lookup, a log write) must never delay or stop it
                best_effort("sender", note_sender, senders, info)
            status = child.poll()
            if status is not None:
                break
            if job_id and stopped is None:  # a run outside slurm never reads requests
                stopped = carry_out_stop(job_id, child.pid, leg_started)
            if docker and received and not told:  # here, not in the handler: docker may take seconds
                told.update(pass_term(job_id, leg_started) or ["none"])
            if time.monotonic() < next_sample:
                continue
            next_sample += sample_s
            row = sample(cgroup, {child.pid}, job_id if docker else "", leg_started)  # no job id: no docker calls
            if docker and row["ctr_ids"] is None:  # docker stopped answering: never asked again this leg (D44's poll)
                docker = False
                print("[job] docker stopped answering: this run's containers are no longer counted or signalled",
                      file=sys.stderr, flush=True)
            if job_id and stopped is None:  # a slow sample delays a stop by that one sample at most
                stopped = carry_out_stop(job_id, child.pid, leg_started)
            if out:
                best_effort("footprint", append_row, out, row)
            peak_gpu = max(peak_gpu, float(row["gpu_mib"]))
            if meter is not None:
                percent = gpu_jobs.gpu_numbers("utilization.gpu", GPU_ANSWER_S)
                meter.add(time.monotonic() - begun, max(percent) if percent else None, alone=not row["gpu_others"])
                if meter.settled and not settled:
                    settled = True  # slurm may take seconds to answer, and a stop signal must not wait for it
                    threading.Thread(target=best_effort, args=("busy share", on_settled), daemon=True).start()
            # each container's own peak, summed: an upper bound of what they held together, the safe side for sizing
            peak_ctr = max(peak_ctr, int(row["ctr_peak"]))
            total = int(row["mem_peak"] or row["mem_current"] or 0) + int(row["ctr_peak"])
            peak_total = max(peak_total, total)
            # sized by what the guard counts, sampled; the cgroup's own peak, page cache included, only without it
            held = row.get("mem_held")
            held_seen = held_seen or held is not None
            peak_mem = max(peak_mem, total if held is None else int(held) + int(row["ctr_peak"]))
    if docker and received:  # a command that ended at once on SIGTERM left the loop before the pass-on above
        pass_term(job_id, leg_started, told=frozenset(told))
    final = read_int(cgroup / "memory.peak") if cgroup else None
    # memory.peak counts RAM only: with no swap limit on the job (slurm's ConstrainSwapSpace unset) a job at its cap goes
    # on in swap, so its need is RAM plus swap. Both peaks, summed: an upper bound, the safe side for sizing (2026-11-29:
    # two jobs at their 10 and 8 GiB caps held 12.0 and 11.4 GiB more in swap, and the advice named the cap).
    swap = (read_int(cgroup / "memory.swap.peak") or 0) if cgroup else 0
    total_peak = max(peak_total, final or 0) + swap
    return {
        "exit": status,
        "pid": child.pid,
        "signals": [signal.Signals(s).name for s in received],
        **({"senders": senders} if senders else {}),
        "peak_gpu_mib": peak_gpu,
        # the most the job held that the host could not take back (D35's sizing figure); the kernel's peak, page
        # cache included, is kept beside it and stands in only when the held figure was never read
        "peak_mem_bytes": peak_mem + swap if held_seen else total_peak,
        "peak_mem_total_bytes": total_peak,
        "peak_swap_bytes": swap,
        "peak_container_bytes": peak_ctr,
        "docker": docker,
        **({"stopped": stopped} if stopped else {}),
    }


#: How long a sample waits for the driver to say how busy the card is.
GPU_ANSWER_S = 5.0


def tell_busy(job_id: str, figure: Mapping[str, object] | None, command: list[str], site: site_config.Site) -> None:
    """Keep how busy this program keeps the card, and give the waiting jobs of the same program their share of it (D82)."""
    if figure is None:
        return
    gpu_jobs.update_sidecar(job_id, **{busy.BUSY: {**figure, "at": int(time.time())}})
    record = gpu_jobs.read_json(gpu_jobs.sidecar_path(job_id), gpu_jobs.current_user()) or {}
    changed = busy.tell_waiting(str(record.get("project") or ""), command, site)
    print(f"[job] this program keeps the card busy {figure['percent']:.0f}% of the time"
          + (f"; the waiting jobs {', '.join(changed)} of the same program now ask for their share of it" if changed else ""), flush=True)


#: Bytes in one of slurm's MB.
SLURM_MB = gpu_jobs.SLURM_MB


class Counters(NamedTuple):
    """The job's cgroup counters, read right before and right after the command; None for one that cannot be read.
    `memory.events` and `memory.pressure` are hierarchical, so the batch step and every task below the job's cgroup count."""

    core_usec: int | None = None  # core time (`cpu.stat` usage_usec)
    cap_kills: int | None = None  # processes the memory cap killed (`memory.events` oom_kill)
    cap_hits: int | None = None  # times its memory reached the cap and the kernel reclaimed (`memory.events` max)
    wait_some_usec: int | None = None  # time some of its tasks waited on memory (`memory.pressure`, D51)
    wait_full_usec: int | None = None  # time all of its non-idle tasks waited on memory at once


def cgroup_counters(cgroup: Path | None) -> Counters:
    """The `Counters` of the job's cgroup now; all None without a cgroup."""
    if cgroup is None:
        return Counters()
    events, pressure = cgroup / "memory.events", cgroup / "memory.pressure"
    return Counters(gpu_jobs.flat_key(cgroup / "cpu.stat", "usage_usec"), gpu_jobs.flat_key(events, "oom_kill"),
                    gpu_jobs.flat_key(events, "max"), gpu_jobs.stall_usec(pressure, gpu_jobs.Stall.SOME),
                    gpu_jobs.stall_usec(pressure, gpu_jobs.Stall.FULL))


def grew(before: int | None, after: int | None) -> int | None:
    """How much a counter grew over the run; None when either reading is missing, or when it fell: these counters never
    fall, so a fall means the two readings are of different cgroups."""
    return None if before is None or after is None or after < before else after - before


@dataclass(frozen=True)
class Usage:
    """What one run asked for and used (D37); None for a figure that could not be read."""

    mem_asked_bytes: int | None
    mem_peak_bytes: int | None  # held host side (D50), plus the card's on a site whose card shares system memory
    cores_held: int | None
    cores_avg: float | None
    cap_killed: bool = False  # the job's memory cap killed one of its processes during the run
    guard_killed: bool = False  # the host's OOM guard killed it
    containers_bytes: int = 0  # the part of mem_peak_bytes held by the run's docker containers (outside its cgroup)
    swap_bytes: int = 0  # the part of mem_peak_bytes in swap (`memory.swap.peak`), beyond what its cap let it hold in RAM
    cpus: str | None = None  # the CPUs the run was allowed (its cgroup's cpuset), as `cores.cpu_list` prints them: "5-9,15"
    # D51: share of the run's wall time in which some, or all, of its work waited on memory, and how often it reached its
    # cap. A cap reached with little waiting is a file read once through the page cache; much waiting is a run its cap slows.
    mem_wait_some: float | None = None
    mem_wait_full: float | None = None
    cap_hits: int | None = None


def measure_usage(cgroup: Path | None, outcome: dict[str, object], before: Counters, after: Counters, wall_s: float, *,
                  guard_killed: bool, unified: bool) -> Usage:
    """The run's `Usage` from its cgroup and the peaks `run_and_measure` kept. Asked = the cgroup's memory cap (slurm's
    --mem); "max" (no cap) or no cgroup is unknown, and so is the host peak without a cgroup."""
    asked = gpu_jobs.read_int(cgroup / "memory.max") if cgroup else None
    host = int(outcome.get("peak_mem_bytes") or 0) if cgroup else None
    card = int(float(outcome.get("peak_gpu_mib") or 0) * SLURM_MB)
    try:
        allowed = os.sched_getaffinity(0)
    except OSError:
        allowed = None

    def share(usec: int | None) -> float | None:  # of the run's wall time
        return usec / 1e6 / wall_s if usec is not None and wall_s > 0 else None

    def waited(before_usec: int | None, after_usec: int | None) -> float | None:  # a share of time, at most all of it
        part = share(grew(before_usec, after_usec))
        return None if part is None else min(1.0, part)

    kills = grew(before.cap_kills, after.cap_kills)
    return Usage(
        mem_asked_bytes=asked,
        mem_peak_bytes=None if host is None else host + (card if unified else 0),
        cores_held=None if allowed is None else len(allowed),
        cores_avg=share(grew(before.core_usec, after.core_usec)),
        cap_killed=bool(kills and kills > 0),
        guard_killed=guard_killed,
        containers_bytes=int(outcome.get("peak_container_bytes") or 0),
        swap_bytes=int(outcome.get("peak_swap_bytes") or 0),
        mem_wait_some=waited(before.wait_some_usec, after.wait_some_usec),
        mem_wait_full=waited(before.wait_full_usec, after.wait_full_usec),
        cap_hits=grew(before.cap_hits, after.cap_hits),
        cpus=None if allowed is None else cores.cpu_list(allowed),
    )


def usage_lines(u: Usage, *, gpu_job: bool, cores_cap: int | None, most_mb: int | None,
                by_speed: Mapping[str, int] | None = None) -> list[str]:
    """The run's report (D37): what it used against what it asked for and, when anything is known, the request for the
    same work next time: memory at its peak plus `AUTO_MARGIN`, or after a memory kill at least `bumped_mem_mb` of what
    it was given and of its peak (the whole box, `0`, when no node gives that much, as for a run that had the whole box); cores, unless
    `gpu_job` (`cores_advice` decides), its average times `CORES_MARGIN` within `cores_cap`. The cores line names the CPUs
    it held and, on a host whose cores differ, how many of each top speed (`by_speed`, MHz -> cores: `cores.received`)."""
    if u.mem_peak_bytes is None:
        memory = "memory peak unknown"
    else:
        parts = [f"{what} {gpu_jobs.size_text(n)}" for what, n in (("containers", u.containers_bytes), ("swap", u.swap_bytes)) if n]
        peak = gpu_jobs.size_text(u.mem_peak_bytes) + (f" ({', '.join(parts)})" if parts else "")
        memory = (f"memory peak {peak} of {gpu_jobs.size_text(u.mem_asked_bytes)} asked ({round(100 * u.mem_peak_bytes / u.mem_asked_bytes)}%)"
                  if u.mem_asked_bytes else f"memory peak {peak} (asked unknown)")
    if u.mem_wait_some is not None:  # D51; nothing on a kernel without PSI
        memory += f", waited on memory {u.mem_wait_some:.1%} of the run" + (
            f" (all work {u.mem_wait_full:.1%})" if u.mem_wait_full is not None else "")
    if u.cap_hits:
        memory += ", reaching its cap"
    if u.cores_avg is None:
        cores = "cores in use unknown" + (f" of {u.cores_held} held" if u.cores_held else "")
    elif u.cores_held:
        cores = f"cores {u.cores_avg:.1f} on average of {u.cores_held} held ({round(100 * u.cores_avg / u.cores_held)}%)"
    else:
        cores = f"cores {u.cores_avg:.1f} on average"
    if by_speed:  # on a host of fast and slow cores the same work runs several times slower on the slow ones
        cores += ", " + ", ".join(f"{n} at {mhz} MHz" for mhz, n in by_speed.items())
    note = ("; the memory cap killed a process" if u.cap_killed else "") + ("; killed to free the host's memory" if u.guard_killed else "")
    held = f"; on CPUs {u.cpus}" if u.cpus else ""  # last: a reader that cuts long lines cuts only the list
    lines = [f"[job] used: {memory}; {cores}{note}{held}"]
    flags = []
    asked_mb = u.mem_asked_bytes / SLURM_MB if u.mem_asked_bytes else None
    if u.cap_killed or u.guard_killed:
        if asked_mb is not None:  # a run that had the whole box already gets `0` again: 1.2 times it fits no node
            used_mb = None if u.mem_peak_bytes is None else u.mem_peak_bytes / SLURM_MB
            option = gpu_jobs.mem_option(gpu_jobs.bumped_mem_mb(asked_mb, used_mb), most_mb)
            flags.append(f"--mem {option}" + (" or more" if option != "0" else ""))
    elif u.mem_peak_bytes is not None:
        flags.append(f"--mem {gpu_jobs.mem_option(u.mem_peak_bytes * (1 + gpu_jobs.AUTO_MARGIN) / SLURM_MB, most_mb)}")
    if not gpu_job and u.cores_avg is not None:
        cpus = max(1, math.ceil(u.cores_avg * gpu_jobs.CORES_MARGIN))
        flags.append(f"--cpus {min(cpus, cores_cap) if cores_cap else cpus}")
    if flags:
        lines.append(f"[job] for the same work next time: {' '.join(flags)}")
    return lines


def cores_advice(site: site_config.Site, *, card: bool, shard: bool, service: bool) -> tuple[bool, int | None]:
    """(no cores advice, the cores the advice may name) for the run's report. A GPU or shard job gets none: its cores
    are held for the card (D17/D33), except a whole-card job on a GPU node with `fast_cpus`, whose cores are fast
    whatever their number (D46), within the node's cores. Others: within the service or CPU-job cap."""
    node = site_config.gpu_node(site)
    if card and not shard and node is not None and node.fast_cpus:
        return False, node.cpus
    cap = site.service.cores if service else site.cpu_job_cap or max((n.cpus for n in site.nodes), default=None)
    return card or shard, cap


def usage_record(u: Usage, lines: list[str]) -> dict[str, object]:
    """The leg's `usage`: the known figures, whether the cap killed a process, and the printed lines (`wait.py` repeats them)."""
    def rounded(x: float | None, places: int) -> float | None:
        return None if x is None else round(x, places)

    figures = {"mem_asked_bytes": u.mem_asked_bytes, "mem_peak_bytes": u.mem_peak_bytes, "cores_held": u.cores_held,
               "cores_avg": rounded(u.cores_avg, 3), "mem_wait_some": rounded(u.mem_wait_some, 5),
               "mem_wait_full": rounded(u.mem_wait_full, 5), "mem_cap_hits": u.cap_hits, "cpus": u.cpus}
    return {**{k: v for k, v in figures.items() if v is not None}, "memory_cap_killed": u.cap_killed, "lines": lines,
            **({"containers_bytes": u.containers_bytes} if u.containers_bytes else {})}


def guard_kill(
    job_id: str,
    started: float,
    ended: float,
    child_pid: int,
    *,
    read: Callable[[Path], dict[str, object] | None] = gpu_jobs.read_json,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> dict[str, object] | None:
    """The agent's record of the OOM guard killing this leg's command, waiting up to KILL_RECORD_WAIT_S for it; None
    when there is none. A record from an earlier leg, or of a worker killed long before the command ended, is not one."""

    def counts(record: dict[str, object] | None) -> bool:
        if not isinstance(record, dict) or record.get("job") != job_id or not isinstance(record.get("at"), int | float):
            return False
        at = float(record["at"])  # type: ignore[arg-type]
        return started - 1 <= at <= ended + 1 and (record.get("pid") == child_pid or ended - at <= KILL_WINDOW_S)

    deadline = clock() + KILL_RECORD_WAIT_S
    while True:
        record = read(gpu_jobs.oom_kill_path(job_id))
        if counts(record):
            return record
        if clock() >= deadline:
            return None
        sleep(0.25)


def after_kill(job_id: str, kill: dict[str, object], legs: list[object], job_name: str, run=gpu_jobs.run_slurm) -> int:
    """Say the run was killed; requeue a `resume` job unless its last KILLED_LEGS_LIMIT legs were all killed."""
    in_a_row = 0
    for leg in reversed(legs):
        if not (isinstance(leg, dict) and leg.get("killed_by")):
            break
        in_a_row += 1
    print(f"[job] KILLED: {kill.get('guard')} sent {kill.get('signal')} to pid {kill.get('pid')} to free memory; the run "
          "did not finish, whatever the command's exit status", file=sys.stderr, flush=True)
    if gpu_jobs.class_of(job_name) is not gpu_jobs.JobClass.RESUME:
        print("[job] not a resume job: it fails, and the jobs that wait on it are cancelled", file=sys.stderr, flush=True)
    elif in_a_row >= KILLED_LEGS_LIMIT:
        print(f"[job] killed {in_a_row} runs in a row: it fails instead of being requeued again", file=sys.stderr, flush=True)
    elif _requeued(run, job_id):
        print("[job] requeued: it starts again from its checkpoint, and the jobs that wait on it keep waiting", flush=True)
    else:
        print("[job] slurm refused the requeue: the job fails", file=sys.stderr, flush=True)
    return Exit.KILLED_FOR_MEMORY


def _requeued(run: Callable[[list[str]], int], job_id: str) -> bool:
    try:
        return run(["scontrol", "requeue", job_id]) == 0
    except OSError:  # no scontrol here
        return False


def refuse_launch(job_id: str, problems: list[str], run: Callable[[list[str]], int] = gpu_jobs.run_slurm) -> int:
    """Say why this machine cannot run the job, leave the marker `node_check.py` bars the node by, and requeue; fail the
    job on the LAUNCH_REFUSALS_LIMIT-th refusal in a row, or when the refusal cannot be counted or the requeue is refused."""
    print(f"[job] REFUSED at launch on {gpu_jobs.this_host()}: " + "; ".join(problems), file=sys.stderr, flush=True)
    try:
        record = gpu_jobs.read_json(gpu_jobs.sidecar_path(job_id), gpu_jobs.current_user()) or {}
        so_far = record.get("launch_refusals")
        refusals = (so_far if isinstance(so_far, int) else 0) + 1
        gpu_jobs.update_sidecar(job_id, launch_refusals=refusals)
        if refusals >= LAUNCH_REFUSALS_LIMIT:
            print(f"[job] refused {refusals} times in a row: the job fails instead of being requeued again", file=sys.stderr, flush=True)
            return Exit.LAUNCH_CHECK_FAILED
        gpu_jobs.write_event(job_id, gpu_jobs.EventAction.LAUNCH_REFUSED, node=gpu_jobs.this_host(), problems=problems)
    except OSError as error:
        print(f"[job] the refusal could not be recorded ({error}): the job fails", file=sys.stderr, flush=True)
        return Exit.LAUNCH_CHECK_FAILED
    if not _requeued(run, job_id):
        print("[job] slurm refused the requeue: the job fails", file=sys.stderr, flush=True)
    else:
        print("[job] requeued: the node is barred from the job once it waits again", flush=True)
    return Exit.LAUNCH_CHECK_FAILED


def machine_elsewhere(job_id: str, *, wait_s: float = RECORD_WAIT_S, sleep: Callable[[float], None] = time.sleep) -> tuple[str, list[str]] | None:
    """The machine a placed job without a GPU here works on, and the command that drives it; None when its record names none."""
    tries = max(int(wait_s), 1)
    for left in reversed(range(tries)):
        record = gpu_jobs.read_json(gpu_jobs.sidecar_path(job_id), gpu_jobs.current_user()) or {}
        field = record.get(gpu_jobs.OUTSIDE)
        if isinstance(field, dict) and isinstance(field.get("folder"), str):
            return str(field.get("site")), [sys.executable, str(DRIVER), str(Path(field["folder"]) / "work.json")]
        if gpu_jobs.PLACED in record:  # it is written, and names no machine
            return None
        if left:
            sleep(1.0)
    return None


def marked_for(job_id: str) -> str | None:
    """The machine slurm's mark on a placed job names: "" for none, `NOWHERE` while it has none yet; None when slurm does not say."""
    for left in reversed(range(MARK_ASKS)):
        shown = next((job for job in gpu_jobs.read_queue() or [] if job.job_id == job_id), None)
        if shown is not None:
            return site_config.NOWHERE if shown.nowhere else shown.outside
        if left:
            time.sleep(MARK_EVERY_S)
    return None


def driven(job_id: str, *, needs_card: bool, partition: str) -> tuple[str, list[str]] | None:
    """The machine a placed job without a GPU is to drive now, and the command for that; None when it is to hold itself, ("", []) when it runs
    here. Slurm's mark and the job's record must agree: `placement` writes the record first, and by the mark the machine's guard knows that
    somebody watches it. A job that needs no GPU runs here only when slurm says that it has no mark: it is not guessed, or it might run twice.
    Its `partition` says it alone where a driver never starts: on a lent machine a hold would be written where nobody here reads it."""
    if not needs_card and partition not in ("", gpu_jobs.Partition.CPU):  # `placement.record.DRIVER`'s partition
        return "", []
    mark = marked_for(job_id)
    if not needs_card and mark == "":
        return "", []
    found = machine_elsewhere(job_id) if mark != site_config.NOWHERE and (needs_card or mark is not None) else None
    return found if found and mark in (None, found[0]) else None


def legs_with(earlier: list[dict[str, object]], newest: dict[str, object]) -> list[dict[str, object]]:
    """The runs a job's record keeps. A job looks at a long run on another machine hundreds of times: of looks in a row the first and the newest."""
    there = newest.get(gpu_jobs.OUTSIDE)
    looks = earlier[-2:]
    in_a_row = bool(there) and len(looks) > 1 and all(isinstance(leg, dict) and leg.get(gpu_jobs.OUTSIDE) == there for leg in looks)
    return [*(earlier[:-1] if in_a_row else earlier), newest]


def hold_for_a_machine(job_id: str, folder: Path) -> int:
    from outside.slurm_job import SlurmJob  # noqa: PLC0415  only a placed job needs the outside package

    if gpu_jobs.PLACED not in (gpu_jobs.read_json(gpu_jobs.sidecar_path(job_id), gpu_jobs.current_user()) or {}):  # its submission was cut short
        best_effort("sidecar", lambda: gpu_jobs.update_sidecar(job_id, **{gpu_jobs.PLACED: {"folder": str(folder)}}))
    why = "it waits to be given a machine"
    print(f"[job] {why}: held until then", flush=True)
    until = time.time() + site_config.Outside.retry_no_machine_s
    return 0 if SlurmJob(job_id, folder, "", placed=True).park(until, why) else Exit.NOT_HELD


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--needs-lease", action="store_true", help="a GPU or urgent job: wait for slurm's lease")
    parser.add_argument("--needs-card", action="store_true", help="a GPU job: wait for a free card")
    parser.add_argument("--wait-limit", type=float, default=3600.0, help="seconds to wait for the card")
    parser.add_argument(
        "--max-jobs", type=int, default=1, help="GPU jobs allowed on the card, this one included (declared sharing)"
    )
    parser.add_argument("--poll", type=float, default=30.0)
    parser.add_argument("--sample", type=float, default=5.0)
    parser.add_argument("--manifest", default=None, help="the submission's code manifest, re-checked at launch")
    parser.add_argument("--repo", default=None, help="the project checkout the manifest describes")
    parser.add_argument("--require", default=None, metavar="JSON",
                        help="[[role, path, where], ...] that must still hold on a part-time machine (portability.decide)")
    parser.add_argument("--placed", type=Path, default=None, metavar="DIR",
                        help="this job may run on another machine: its folder (`placement/record.py`)")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    arguments = parser.parse_args()
    command = arguments.command[1:] if arguments.command[:1] == ["--"] else arguments.command
    if not command:
        print("[job] no command", file=sys.stderr)
        return Exit.NO_COMMAND
    job_id = os.environ.get("SLURM_JOB_ID", "nojob")
    restart = int(os.environ.get("SLURM_RESTART_COUNT", "0") or 0)
    elsewhere = ""  # the machine this start drives
    if arguments.placed and not holds_gpu(os.environ):
        if (found := driven(job_id, needs_card=arguments.needs_card, partition=os.environ.get("SLURM_JOB_PARTITION", ""))) is None:
            return hold_for_a_machine(job_id, arguments.placed)
        if found[0]:
            elsewhere, command = found
            arguments.needs_lease = arguments.needs_card = False
            arguments.manifest = arguments.require = None
    print(f"[job] {job_id} leg {restart}: {' '.join(command)}", flush=True)
    if arguments.max_jobs > 1:
        print(f"[job] DECLARED SHARING: up to {arguments.max_jobs} GPU jobs on the card", flush=True)

    site = gpu_jobs.load_site()
    cgroup = job_cgroup()
    held = None
    if cgroup is None:  # no slurm cgroup: a user-mode install, or cgroups off (README, "Installing without admin rights")
        held = gpu_jobs.held_gpu_uuids(os.environ)
        print("[job] no slurm cgroup for this job: its memory is not measured and nothing fences its GPUs; the card check "
              + ("looks at the GPUs in CUDA_VISIBLE_DEVICES only" if held else "looks at every GPU (CUDA_VISIBLE_DEVICES names none)"),
              flush=True)
    if arguments.needs_lease or arguments.needs_card:
        source = gpu_jobs.lease_source()
        if arguments.needs_lease and site.lease is not None:
            print(f"[job] waiting for slurm's GPU lease, read from {source}", flush=True)
        ok, reason = wait_for_card(
            needs_lease=arguments.needs_lease and site.lease is not None,
            lease_source=source,
            limit_s=arguments.wait_limit,
            poll_s=arguments.poll,
            card_free=(
                (lambda: card_is_free(cgroup_pids(cgroup) if cgroup else {os.getpid()}, arguments.max_jobs,
                                      shard_job=SHARDS_ENV in os.environ, held_uuids=held))
                if arguments.needs_card
                else lambda: (True, "")
            ),
        )
        if not ok:
            print(f"[job] REFUSED after {arguments.wait_limit:.0f} s: {reason}", file=sys.stderr, flush=True)
            best_effort("sidecar", lambda: gpu_jobs.update_sidecar(
                job_id, last_leg={"leg": restart, "refused": reason, "ended_at": int(time.time())}))
            return Exit.CARD_NOT_READY
        print("[job] card ready", flush=True)

    if arguments.manifest:
        done = subprocess.run(
            [sys.executable, str(PARITY), "--check-manifest", arguments.manifest, "--local-root", arguments.repo or "."],
            check=False,
        )
        if done.returncode != 0:
            print("[job] REFUSED: the code changed since submission (manifest re-check)", file=sys.stderr, flush=True)
            best_effort("sidecar", lambda: gpu_jobs.update_sidecar(
                job_id, last_leg={"leg": restart, "refused": "manifest", "ended_at": int(time.time())}))
            return Exit.CODE_CHANGED

    if arguments.require and os.environ.get("SLURM_JOB_PARTITION") == gpu_jobs.Partition.PART_TIME:
        if problems := portability.launch_problems(json.loads(arguments.require)):
            return refuse_launch(job_id, problems)
        if (gpu_jobs.read_json(gpu_jobs.sidecar_path(job_id), gpu_jobs.current_user()) or {}).get("launch_refusals"):
            best_effort("sidecar", lambda: gpu_jobs.update_sidecar(job_id, launch_refusals=0))  # in a row: this one passed
        print("[job] part-time launch check passed", flush=True)

    footprint = gpu_jobs.STATE_DIR / "footprints" / f"{job_id}.jsonl"
    leg_started = time.time()  # a stop request older than this is an earlier run's
    started = int(leg_started)
    if site.hostguard:
        # The job is what a memory shortage should end, not a session: 2026-10-18 13:57 earlyoom ended three
        # Claude sessions while a training job holding 68.5 GB of the unified pool sat at oom_score_adj 0 (GPU
        # memory is not in RSS, so its score saw 2.8 GB). Raised here, inherited by the command, so every slurm
        # job is marked whatever environment it loads; hostguard marks only processes in a guarded venv.
        # Imported only here: an install carries hostguard only for a site that turns it on (tools component).
        # Importing it only arms a hook on torch's import; the wrapper never imports torch.
        from hostguard import mark_preferred_victim  # noqa: PLC0415

        mark_preferred_victim()
        if line := cap_torch(os.environ, gpu_asked=arguments.needs_card or arguments.needs_lease):
            print(line, flush=True)
    # The cores this leg was allowed (the cgroup's cpuset reaches this process), by top speed: a run's speed depends on them on a
    # host whose cores differ, and slurm does not choose among them. Read before the command starts; None on a host of alike cores.
    received = best_effort("cores", lambda: cores.CoreSpeeds.read().received(os.sched_getaffinity(0)))
    print(hide_gpu_unless_held(os.environ, gpu_asked=arguments.needs_card or arguments.needs_lease), flush=True)
    if line := open_files.raise_limit():
        print(line, flush=True)
    # core time and memory-cap kills are read right around the command, on a monotonic clock (D37's report)
    before, clock_start = cgroup_counters(cgroup), time.monotonic()
    one_card = arguments.needs_card and holds_gpu(os.environ) and "," not in os.environ.get(JOB_GPUS_ENV, "")
    meter = busy.Meter(site.tuning) if one_card and job_id.isdigit() else None
    outcome = run_and_measure(command, footprint, cgroup, arguments.sample, job_id, leg_started=leg_started, meter=meter,
                              on_settled=lambda: tell_busy(job_id, meter.figure() if meter else None, command, site))
    after, wall_s = cgroup_counters(cgroup), time.monotonic() - clock_start
    ended = int(time.time())
    # slurm's own SIGTERM (pre-emption, cancel, time limit) ends the job its own way; only an unforwarded one is a kill.
    # A memory stop is a kill even when such a SIGTERM came in the same second (D44).
    stopped = outcome.pop("stopped", None)
    killed = stopped or (None if outcome["signals"] else guard_kill(job_id, started, ended, int(outcome["pid"])))  # type: ignore[call-overload]
    usage = measure_usage(cgroup, outcome, before, after, wall_s, guard_killed=killed is not None, unified=site.unified_memory)
    in_service = os.environ.get("SLURM_JOB_PARTITION") == gpu_jobs.Partition.SERVICE and site.service is not None
    gpu_job, cores_cap = cores_advice(site, card=arguments.needs_card, shard=SHARDS_ENV in os.environ, service=in_service)
    speeds = received.get("cores_by_max_mhz") if received else None
    # the local record only: legs copied back from a part-time machine must never be written into a user's own sidecar
    record = gpu_jobs.read_json(gpu_jobs.sidecar_path(job_id), gpu_jobs.current_user()) or {}
    if not arguments.placed and isinstance(record.get(gpu_jobs.OUTSIDE), dict):
        elsewhere = str(record[gpu_jobs.OUTSIDE].get("site"))
    # none for a run that drove an outside machine: what it used here says nothing about the work, which ran there
    report = [] if elsewhere else usage_lines(
        usage, gpu_job=gpu_job, cores_cap=cores_cap, most_mb=max((n.jobs_mb for n in site.nodes), default=None),
        by_speed=speeds if isinstance(speeds, dict) else None)
    figure = meter.figure(finished=not outcome["exit"] and not outcome["signals"] and killed is None) if meter else None
    outcome.update(leg=restart, started_at=started, ended_at=ended, **({"killed_by": killed} if killed else {}),
                   **({"cores": received} if received else {}), **({gpu_jobs.OUTSIDE: elsewhere} if elsewhere else {}),
                   **({busy.BUSY: figure} if figure else {}), usage=usage_record(usage, report))
    earlier = record.get("legs")
    legs = legs_with(earlier if isinstance(earlier, list) else [], outcome)
    best_effort("sidecar", lambda: gpu_jobs.update_sidecar(job_id, legs=legs, last_leg=outcome))
    sent_by = f" sent by {outcome['senders']}" if outcome.get("senders") else ""
    print(f"[job] exit {outcome['exit']}; signals {outcome['signals']}{sent_by}; peak GPU {outcome['peak_gpu_mib']:.0f} MiB",
          flush=True)
    if report:
        print("\n".join(report), flush=True)  # what the run used, and what to ask for next time (D37)
    if figure and meter and not meter.settled:  # else they were told while it ran
        best_effort("busy share", tell_busy, job_id, figure, command, site)
    if outcome["signals"] and outcome["docker"]:  # slurm is ending the job: its containers get the rest of KillWait to stop
        wait_for_containers(job_id, leg_started, poll_s=STOP_POLL_S)
    if killed:
        return after_kill(job_id, killed, legs, os.environ.get("SLURM_JOB_NAME", ""))
    status = int(outcome["exit"])
    return status if status >= 0 else 128 - status


if __name__ == "__main__":
    sys.exit(main())
