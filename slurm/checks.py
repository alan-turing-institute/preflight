"""The check a submission states before it is queued (D47): `--check CMD` runs here first and a failure refuses the job;
`--no-check REASON` says why none is possible; the site's `require_check` (off / recommend / enforce) says what happens
when neither is given.

A fault found only when a job starts costs its whole queue wait, and in a chain of jobs every upstream run as well
(2026-11-10: an evaluate step refused after a 7-hour chain). The check runs on the submitting machine, before the wait,
so the fault surfaces in seconds. It is the project's own command (its pipeline's dry run or stub run on the real
inputs); this module only runs it, safely:

- with the GPU hidden (`CUDA_VISIBLE_DEVICES`, `HIP_VISIBLE_DEVICES` empty): GPU work goes through slurm. A convention,
  not a wall (`docker run --gpus` ignores it); the audit's report of GPU work outside slurm is what finds a breach;
- with `GPUJOBS_CHECK=1` set, so a project's command can tell, and so `submit.py` / `urgent.py` refuse to queue from
  inside a check;
- as the first victim under memory pressure (`oom_score_adj` 1000, which needs no privilege to raise), never a job;
- in its own process group, killed on any exit of the submitting tool (a signal, a time limit, an error), and its
  direct child also by `PR_SET_PDEATHSIG` if the tool is killed outright;
- for at most `CHECK_TIMEOUT_S`.

A dry run only prints the check; with `--run-check` it runs it as a real submission does, and leaves its pass in the
cache, so a chain of jobs can be dry-run whole (every job's check run) before any job is queued.

A sweep submitting many jobs with one check runs it once: the same command, from the same folder, by the same user
that passed within `CHECK_REUSE_S` counts as passed (the user's own cache, so no other user can plant a pass), and
identical checks submitted at once wait on one lock and reuse the first one's pass.

Stdlib only.
"""

from __future__ import annotations

import argparse
import contextlib
import ctypes
import fcntl
import hashlib
import json
import os
import shlex
import signal
import subprocess
import sys
import time
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from types import FrameType

import gpu_jobs
from site_config import CheckHint, Policy, RefusedJobs

#: The owner's limit on any check (2026-11-07: "tests that take ... 10 minutes, it's just ridiculous"): seconds, never
#: over about four minutes.
CHECK_TIMEOUT_S = gpu_jobs.TUNING.check_timeout_s  # site file [tuning]
#: After SIGTERM at the time limit, how long the check's group has to stop before SIGKILL.
CHECK_KILL_GRACE_S = 5.0
#: A sweep submitted in one go shares its inputs: one pass of the same check from the same folder covers it this long.
CHECK_REUSE_S = gpu_jobs.TUNING.check_reuse_s  # site file [tuning]
#: Work holding more than this belongs in slurm (a site's rule; the first site's owner set 8 GB): a check this heavy is a job.
CHECK_HEAVY_BYTES = gpu_jobs.TUNING.check_heavy_gb * gpu_jobs.GB  # site file [tuning]
#: Set in the check's environment; a submission from inside a check is refused.
IN_CHECK = "GPUJOBS_CHECK"
#: Where the flags and what makes a good check are explained.
HOW_TO = "README, 'Checks before queuing'"
#: The highest `oom_score_adj`: the kernel's OOM killer, and earlyoom, take this process first.
OOM_SCORE_ADJ_FIRST = 1000
#: prctl(2) option: the signal the child gets when its parent dies.
PR_SET_PDEATHSIG = 1
#: How often the wait looks at the check.
POLL_S = 0.05
#: Linux reports ru_maxrss in KiB.
KIB = 1024


class CheckRefused(Exception):
    """A submission refused by its check or by the site's policy; the message names the remedy."""


@dataclass(frozen=True)
class Outcome:
    """What is kept in the job's record (`check`) and the lines to print."""

    record: dict[str, object]
    lines: tuple[str, ...] = ()


def add_arguments(parser: argparse.ArgumentParser) -> None:
    """`--check CMD` / `--no-check REASON`, one or the other."""
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--check", default=None, metavar="CMD",
                       help="a fast command (seconds, at most 4 minutes, no GPU) that tries the job's steps on its real "
                            f"inputs, run here before the job is queued; a failure refuses the job ({HOW_TO})")
    group.add_argument("--no-check", default=None, metavar="REASON",
                       help="why no check is possible for this job; kept in its record and shown on its page")
    parser.add_argument("--run-check", action="store_true",
                        help="with --dry-run: also run the job's --check now, as a real submission would (same limits, "
                             "same pass cache), so a job whose check fails is refused in the dry run, not at the real queue")


def refuse_nested() -> None:
    """A check tries a job's steps; it must not queue jobs itself."""
    if os.environ.get(IN_CHECK):
        msg = (f"{IN_CHECK} is set: this is running inside a pre-queue check, and a check must not queue jobs; make the "
               "check try the steps without submitting them")
        raise CheckRefused(msg)


def refuse_run_check_without_dry_run(run_check: bool, dry_run: bool) -> None:
    """`--run-check` only means something in a dry run, which otherwise prints the check and runs nothing."""
    if run_check and not dry_run:
        msg = ("--run-check goes with --dry-run: a real submission already runs the job's --check before it queues; add "
               "--dry-run to run the check without queuing, or leave --run-check out")
        raise CheckRefused(msg)


def refuse_by_site_rule(rules: Iterable[RefusedJobs], project: str, name: str | None, what: str) -> str | None:
    """Apply the site's `[[refuse_jobs]]` rules to a job's own words; `CheckRefused` with the rule's message on a match.

    Returns the line to print for a job let through, or None when no rule names its project. A job that describes itself
    in other words is not seen.
    """
    mine = [rule for rule in rules if project in rule.projects]
    excuses = []
    for rule in mine:
        found = rule.pattern.search(name or "") or rule.pattern.search(what)
        if not found:
            continue
        if not (rule.allow and (excused := rule.allow.search(what))):
            msg = f"this site does not queue such a job of {project} ({found.group()!r} in its name or purpose): {rule.message}"
            raise CheckRefused(msg)
        excuses.append(f"{found.group()!r} let through for {excused.group()!r}")
    if not mine:
        return None
    return f"refuse_jobs: {'; '.join(excuses) or f'no rule of {project} matches'}"


def hint(hint: CheckHint | None, check: str | None, *, gpu: bool) -> str | None:
    """The site's `[gpu_check_hint]` line for a GPU job whose check does not run the test it names; None when it does, for
    a CPU-only job, or at a site without one. It informs: the job is queued either way."""
    return hint.message if hint and gpu and not hint.pattern.search(check or "") else None


def cache_dir() -> Path:
    """The user's own cache folder for passes (`$XDG_CACHE_HOME/gpujobs`, else `~/.cache/gpujobs`)."""
    return Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "gpujobs"


def settle(check: str | None, no_check: str | None, policy: Policy, workdir: Path, *, dry_run: bool,
           cache: Path | None = None, now: Callable[[], float] = time.time,
           timeout_s: float = CHECK_TIMEOUT_S) -> Outcome:
    """Settle a submission's check under the site's `policy`: run `check` (or reuse a recent pass), take `no_check`'s
    reason, or apply the policy to a submission that states neither. Raises `CheckRefused` (nothing is queued)."""
    if no_check is not None:
        reason = no_check.strip()
        if not reason:
            msg = "--no-check needs a reason: why no check is possible for this job"
            raise CheckRefused(msg)
        return Outcome({"policy": str(policy), "none": reason}, (f"none: {reason}",))
    if check is None:
        if policy is Policy.ENFORCE:
            msg = (f"this site requires a check: pass --check '<a fast command that tries the job's steps on its real "
                   f"inputs>', or --no-check '<why none is possible>' ({HOW_TO})")
            raise CheckRefused(msg)
        if policy is Policy.RECOMMEND:
            said = (f"warning: no --check or --no-check; a fault the job meets at its start will surface only after its "
                    f"queue wait ({HOW_TO})")
            return Outcome({"policy": str(policy)}, (said,))
        return Outcome({"policy": str(policy)})
    try:
        argv = shlex.split(check)
    except ValueError as error:  # an unclosed quote
        msg = f"--check {check!r} cannot be split into a command: {error} ({HOW_TO})"
        raise CheckRefused(msg) from None
    if not argv:
        msg = f"--check is empty: give the command to run ({HOW_TO})"
        raise CheckRefused(msg)
    if dry_run:
        return Outcome({"policy": str(policy), "command": check}, (f"would run `{check}` before queuing",))
    folder = cache or cache_dir()
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    key = hashlib.sha256(json.dumps([argv, str(workdir.resolve())]).encode()).hexdigest()
    with _locked(folder / f"{key}.lock"):  # identical checks at once: the first runs, the rest reuse its pass
        passed = _passed_at(folder, key, now())
        if passed is not None:
            return Outcome({"policy": str(policy), "command": check, "reused_from": passed},
                           (f"`{check}` passed {int(now() - passed)} s ago from this folder; not run again",))
        exit_code, seconds, peak = run(argv, workdir, timeout_s)
        record = {"policy": str(policy), "command": check, "exit": exit_code, "seconds": round(seconds, 1),
                  "peak_bytes": peak}
        if exit_code is None:
            msg = (f"the check `{check}` did not finish within {timeout_s:g} s; nothing was queued. A check runs in "
                   f"seconds: make it try the steps on a small slice of the inputs ({HOW_TO})")
            raise CheckRefused(msg)
        if exit_code != 0:
            msg = (f"the check `{check}` failed (exit {exit_code}) after {seconds:.0f} s; nothing was queued. Fix what it "
                   f"reported and submit again ({HOW_TO})")
            raise CheckRefused(msg)
        _remember(folder, key, now())
        lines = [f"`{check}` passed in {seconds:.1f} s (peak {peak / gpu_jobs.GB:.1f} GB)"]
        if peak > CHECK_HEAVY_BYTES:
            lines.append(f"warning: the check peaked at {peak / gpu_jobs.GB:.1f} GB: work this size is a job, not a "
                         f"check; make the check smaller ({HOW_TO})")
        return Outcome(record, tuple(lines))


@contextlib.contextmanager
def _locked(path: Path) -> Iterator[None]:
    with path.open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def _passes(folder: Path) -> dict[str, float]:
    found = gpu_jobs.read_json(folder / "checks.json", gpu_jobs.current_user()) or {}
    return {key: float(at) for key, at in found.items() if isinstance(at, int | float)}


def _passed_at(folder: Path, key: str, now: float) -> float | None:
    at = _passes(folder).get(key)
    return at if at is not None and 0 <= now - at <= CHECK_REUSE_S else None


def _remember(folder: Path, key: str, now: float) -> None:
    kept = {k: at for k, at in _passes(folder).items() if 0 <= now - at <= CHECK_REUSE_S}
    gpu_jobs.write_json(folder / "checks.json", {**kept, key: now})


def _child_setup(parent: int) -> None:
    """In the check's process before it runs: the first victim under memory pressure, and killed with its parent. A
    parent that died before the death signal was set leaves the check orphaned, so the check stops at once."""
    with contextlib.suppress(OSError):
        Path("/proc/self/oom_score_adj").write_text(str(OOM_SCORE_ADJ_FIRST), encoding="ascii")
    with contextlib.suppress(OSError, AttributeError):
        ctypes.CDLL(None, use_errno=True).prctl(PR_SET_PDEATHSIG, signal.SIGKILL)
    if os.getppid() != parent:
        os._exit(1)


def _kill_group(pid: int, sig: signal.Signals) -> None:
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(pid, sig)


def run(argv: list[str], workdir: Path, timeout_s: float = CHECK_TIMEOUT_S,
        grace_s: float = CHECK_KILL_GRACE_S) -> tuple[int | None, float, int]:
    """Run the check: (exit code, None when the time limit stopped it; seconds; its peak resident bytes, the largest
    single process of it as the kernel reports for a reaped child). Its process group is killed whatever happens."""
    env = {**os.environ, **dict.fromkeys(gpu_jobs.GPU_VISIBILITY_VARS, ""), IN_CHECK: "1"}
    started = time.monotonic()
    try:
        child = subprocess.Popen(argv, cwd=workdir, stdin=subprocess.DEVNULL, env=env, start_new_session=True,
                                 preexec_fn=partial(_child_setup, os.getpid()))  # noqa: PLW1509 - the submitting tool is single-threaded
    except OSError as error:  # no such command, or no such folder
        msg = f"the check `{shlex.join(argv)}` could not start in {workdir}: {error.strerror}; nothing was queued ({HOW_TO})"
        raise CheckRefused(msg) from None
    # a signal the caller ignores (nohup's SIGHUP, a background shell's SIGINT) stays ignored, and the check runs on
    previous = {sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)}
    stopping = [sig for sig, handler in previous.items() if handler is not signal.SIG_IGN]

    def stop(signum: int, _frame: FrameType | None) -> None:
        _kill_group(child.pid, signal.SIGKILL)
        print(f"check: stopped by {signal.Signals(signum).name}; the check was killed and nothing was queued",
              file=sys.stderr)
        raise SystemExit(128 + signum)

    code: int | None = None
    peak = 0
    try:
        for sig in stopping:
            signal.signal(sig, stop)
        deadline, killed_at = started + timeout_s, None
        while True:
            pid, status, usage = os.wait4(child.pid, os.WNOHANG)
            if pid:
                child.returncode = os.waitstatus_to_exitcode(status)
                code = None if killed_at is not None else child.returncode
                peak = usage.ru_maxrss * KIB
                break
            if killed_at is None and time.monotonic() >= deadline:
                _kill_group(child.pid, signal.SIGTERM)
                killed_at = time.monotonic()
            elif killed_at is not None and time.monotonic() >= killed_at + grace_s:
                _kill_group(child.pid, signal.SIGKILL)
            time.sleep(POLL_S)
    finally:
        _kill_group(child.pid, signal.SIGKILL)  # whatever the check left running in its group
        if child.returncode is None:
            with contextlib.suppress(ChildProcessError):
                os.waitpid(child.pid, 0)
                child.returncode = -signal.SIGKILL
        for sig, handler in previous.items():
            signal.signal(sig, handler)
    return code, time.monotonic() - started, peak
