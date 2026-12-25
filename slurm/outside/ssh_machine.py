"""A machine reached over ssh, whatever lends it: files go up and come down with rsync, and the command runs detached
there, so a dropped connection costs nothing.

What the machine keeps about the run is in `RUN_DIR` beside the project: `sent` (touched when all was sent), `pid` (of the `timeout` that limits the command and
leads its process group), `log`, and `exit`, written when the command has ended. `warden.py` runs beside it: it touches nothing of the project, stops a command that
leaves the accelerator unused (`idle`), and gives a paid machine back when nobody here does; `seen` is its sign of life from here. Each look starts
it again if something there ended it.
"""

from __future__ import annotations

import json
import os
import shlex
import subprocess
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import gpu_jobs
import remote

from outside import carried
from outside.provider import NotCopied, Phase, Refused, Status, Unreachable, Work

RUN_DIR = ".gpujobs-run"
#: ssh's own exit code when it could not reach the machine or lost it (ssh(1)); any other is the command's there.
SSH_FAILED = 255
#: While the command runs, a file unchanged for this many minutes comes home as it is (find's -mmin counts whole minutes); of a newer one
#: comes a copy that `aside.py` proved whole.
SETTLED_MIN = 1
#: The most of the log one call brings: the machine is not ours, and this side holds it in memory.
LOG_BYTES = 4_000_000
WARDEN, ASIDE = (Path(__file__).resolve().parent / name for name in ("warden.py", "aside.py"))
#: The machine gives itself back this long after the command's time there is over: later than the driver would (its
#: `SESSION_MARGIN_S`), which brings the last results home first.
SELF_END_AFTER_S = 900
#: Seconds a command has to save and end once its time there is up.
TIME_UP_GRACE_S = 60
#: The longest the job's own check may take there: the site's limit here (`check_timeout_s`) unless its file changes it.
CHECK_S = round(gpu_jobs.TUNING.check_timeout_s)
#: How busy each NVIDIA GPU is, in percent, a line each (`warden.py`).
GPU_USE = "nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits"
#: No links, devices or other special files are taken from a machine that is not ours: only plain files and folders.
FROM_THERE = ("rsync", "-rt", "--partial-dir=.gpujobs-partial")


@dataclass(frozen=True)
class SelfEnd:
    """How a machine is given back from inside, with this side gone. Shell lines."""

    ready: str  # fails when it cannot be done there: then no work is started on a paid machine
    go: str
    unseen_s: float  # the command has ended, and nobody has looked in for this long
    use: str = ""  # prints how busy each accelerator is, in percent; "": not known, so nothing is stopped for it
    idle_s: float = 0.0  # an accelerator left unused this long stops the command; 0: never


@dataclass(frozen=True)
class SshMachine:
    name: str
    accelerator: str
    there: remote.There
    root: str  # absolute folder there for the project
    call_timeout_s: float
    copy_timeout_s: float
    self_end: SelfEnd | None = None  # None: a machine that costs nothing
    run: Callable[..., subprocess.CompletedProcess] = subprocess.run

    def _call(self, line: str, *, timeout: float | None = None, stdin: bytes | None = None) -> bytes:
        """The output of one shell line there; `Unreachable` when ssh failed or hung, `Refused` when the line did."""
        try:
            done = self.run([*self.there.ssh, self.there.host, line], input=stdin, capture_output=True, check=False,
                            timeout=timeout or self.call_timeout_s)
        except subprocess.TimeoutExpired:
            raise Unreachable(f"{self.name} did not answer in {timeout or self.call_timeout_s:g} s") from None
        if done.returncode == SSH_FAILED:
            raise Unreachable(f"ssh to {self.name} failed: {done.stderr.decode(errors='replace').strip()[-300:]}")
        if done.returncode:
            raise Refused(f"on {self.name}, `{line[:120]}` failed (exit {done.returncode}): "
                          f"{(done.stderr or done.stdout).decode(errors='replace').strip()[-800:]}")
        return done.stdout

    def _rsync(self, argv: list[str], *, stdin: bytes | None = None, limit_s: float | None = None) -> None:
        try:
            done = self.run([*argv[:1], "-e", shlex.join(self.there.ssh), *argv[1:]], input=stdin, capture_output=True,
                            check=False, timeout=limit_s or self.copy_timeout_s)
        except subprocess.TimeoutExpired:
            raise Unreachable(f"rsync with {self.name} took over {limit_s or self.copy_timeout_s:g} s") from None
        if done.returncode:
            kind = Unreachable if done.returncode in remote.CONNECTION_FAILED else NotCopied
            raise kind(f"rsync with {self.name} failed (exit {done.returncode}): {done.stderr.decode(errors='replace').strip()[-300:]}")

    @property
    def _state(self) -> str:
        return f"{self.root}/{RUN_DIR}"

    def start(self, work: Work, *, check: str, until: float) -> None:
        work = work.at(self.root, self.there.data_root)
        if self.self_end:  # first of all: from here on the machine ends by itself, whatever becomes of this side
            self._start_warden(self.self_end, until)
        self._prepare(work, check)
        limit_s = until - time.time()  # by the clock here, after the copy and the set-up, which use the machine too
        if limit_s < 1:
            raise Refused(f"the copy and set-up on {self.name} took all the time this job had there")
        state = shlex.quote(self._state)
        body = self._body(work, ("timeout", f"--kill-after={TIME_UP_GRACE_S}", f"{limit_s:.0f}"))
        self._call(f"rm -f {state}/exit {state}/pid; touch {state}/sent; setsid nohup sh -c {shlex.quote(body)} > {state}/log 2>&1 < /dev/null & "
                   f"for i in 1 2 3 4 5 6 7 8 9 10; do [ -s {state}/pid ] && exit 0; sleep 0.2; done; exit 1")

    def _inside(self, work: Work) -> str:
        """The folder there the command runs in."""
        return f"{self.root}/{work.workdir}"

    def _body(self, work: Work, under: tuple[str, ...] = ()) -> str:
        """The shell line that runs the command, `under` another when given, and keeps its process and its code."""
        env = ["env", f"{work.data_env}={self.there.data_root}"] if work.data_env else []
        state = shlex.quote(self._state)
        # `exit` appears whole (written beside, then renamed), by a shell that no stop reaches: `timeout` makes a group of its own
        return (f"cd {shlex.quote(self._inside(work))} && {{ {shlex.join([*under, *env, *work.command])} & echo $! > {state}/pid; wait $!; }}; "
                f"echo $? > {state}/exit.new; mv {state}/exit.new {state}/exit")

    def _prepare(self, work: Work, check: str) -> None:
        """Everything before the command: the code, the data, what earlier machines produced, the set-up, and the checks."""
        inside = self._inside(work)
        try:
            remote.sync(self.there, self.root, work.code, list(work.files), [])
            remote.verify(self.there, self.root, work.code, list(work.files))
            self._send_data(work)
            self._call(f"mkdir -p {shlex.join([inside, self._state, *(f'{self.root}/{folder}' for folder in work.made_first())])}")
            if work.resumes:
                self._send_results(work)
            if work.setup:
                limited = shlex.join(["timeout", f"{self.copy_timeout_s:.0f}", "sh", "-c", work.setup])  # ended there, not only given up here
                self._call(f"cd {shlex.quote(self.root)} && {limited}", timeout=self.copy_timeout_s + self.call_timeout_s)
            if check:
                self._call(check)
            plan = remote.Plan(work.code, list(work.files), [], [], list(work.roots), list(work.names))
            remote.check_imports(self.there, inside, plan, list(work.python), os.path.relpath(self.root, inside))
            if work.check:
                limited = shlex.join(["timeout", f"{CHECK_S}", "sh", "-c", work.check])
                self._call(f"cd {shlex.quote(inside)} && {limited}", timeout=CHECK_S + self.call_timeout_s)
        except remote.RemoteUnreachable as error:
            raise Unreachable(str(error)) from None
        except (remote.RemoteRefused, NotCopied) as error:
            raise Refused(str(error)) from None

    def _send_data(self, work: Work) -> None:
        if work.data or work.data_outside:
            remote.sync(self.there, self.root, work.repo, [], list(work.data), [(Path(parent), name) for parent, name in work.data_outside])
        self._send_carried(work, self.root)

    def _send_carried(self, work: Work, project: str) -> None:
        if work.carried:
            remote.sync(self.there, f"{project}/{carried.FROM_HERE}", Path("/"), [], [folder.lstrip("/") for folder in work.carried])

    def _start_warden(self, end: SelfEnd, until: float) -> None:
        state = shlex.quote(self._state)
        self._call(end.ready)
        given = json.dumps({"ends_in_s": max(until - time.time(), 0) + SELF_END_AFTER_S, "copy_s": self.copy_timeout_s, "unseen_s": end.unseen_s,
                            "start_s": max(end.unseen_s, self.copy_timeout_s + 3 * self.call_timeout_s),  # the set-up, then two checks
                            "idle_s": end.idle_s if end.use else 0, "use": end.use, "give_back": end.go})
        self._call(f"mkdir -p {state} && cat > {state}/warden.py", stdin=WARDEN.read_bytes())
        # one at a time: a start that is tried again brings its own
        self._call(f"[ ! -s {state}/warden.pid ] || kill $(cat {state}/warden.pid) 2>/dev/null; rm -f {state}/idle {state}/exit {state}/pid; "
                   f"printf %s {shlex.quote(given)} > {state}/warden.json; touch {state}/started; {self._warden_line}; "
                   f"sleep 1; kill -0 $(cat {state}/warden.pid)")

    @property
    def _warden_line(self) -> str:
        state = shlex.quote(self._state)
        return f"setsid nohup python3 {state}/warden.py {state}/warden.json >> {state}/warden.log 2>&1 < /dev/null & echo $! > {state}/warden.pid"

    def _send_results(self, work: Work) -> None:
        for inside, here in work.fetch:
            if Path(here).is_dir():
                target = f"{self.root}/{inside}"
                self._call(f"mkdir -p {shlex.quote(target)}")
                self._rsync(["rsync", "-a", f"{here}/", f"{self.there.host}:{target}/"])

    def poll(self) -> Status:
        state = shlex.quote(self._state)
        said = self._call(f"[ ! -d {state} ] || touch {state}/seen; "
                          f"[ ! -s {state}/warden.pid ] || kill -0 $(cat {state}/warden.pid) 2>/dev/null || {{ {self._warden_line}; }}; "
                          f"[ ! -f {state}/idle ] || echo idle; "
                          f"if [ -f {state}/exit ]; then cat {state}/exit; elif [ ! -s {state}/pid ]; then echo {Phase.UNSTARTED}; "
                          f"elif kill -0 $(cat {state}/pid) 2>/dev/null; then echo {Phase.RUNNING}; "
                          f"else sleep 1; cat {state}/exit 2>/dev/null || echo {Phase.ENDED}; fi").decode().strip()
        idle, now = said.startswith("idle"), said.removeprefix("idle").strip()  # `now` is empty when a full disk there kept the code out of `exit`
        if now in (Phase.UNSTARTED, Phase.RUNNING):
            return Status(Phase(now))
        return Status(Phase.ENDED, int(now) if now.isdigit() else None, idle=idle)  # None: killed with the shell that writes the code

    def log(self, offset: int) -> bytes:
        return self._call(f"tail -c +{offset + 1} {shlex.quote(self._state)}/log 2>/dev/null | head -c {LOG_BYTES}")

    def fetch(self, work: Work, *, ended: bool, limit_s: float | None = None) -> None:
        state = shlex.quote(self._state)
        for inside, here in work.fetch:
            folder = f"{self.root}/{inside}"
            # by the change time, which no program can set: a file sent there may have changed here since
            written = f"cd {shlex.quote(folder)} 2>/dev/null && find . -type f -cnewer {state}/sent"
            settled = "" if ended else f" -mmin +{SETTLED_MIN}"
            self._bring(folder, here, self._call(f"{written}{settled} -print0 || true"), limit_s)
            if not ended:
                newer = self._call(f"{written} ! -mmin +{SETTLED_MIN} -print0 > {state}/newer || exit 0; python3 - {state}/newer {state}/aside",
                                   stdin=ASIDE.read_bytes(), timeout=limit_s or self.copy_timeout_s)
                self._bring(f"{self._state}/aside", here, newer, limit_s, "--remove-source-files")

    def _bring(self, folder: str, here: str, names: bytes, limit_s: float | None, *how: str) -> None:
        """The files `names` (each ended by a zero byte) of a folder there, into `here`."""
        if not names:
            return
        try:
            Path(here).mkdir(parents=True, exist_ok=True)
        except OSError as error:
            raise NotCopied(f"{here} cannot be made: {error.strerror}") from None
        self._rsync([*FROM_THERE, *how, "--from0", "--files-from=-", f"{self.there.host}:{folder}/", f"{here}/"], stdin=names, limit_s=limit_s)

    def stop(self, grace_s: float) -> None:
        # `timeout` hands SIGTERM on to its whole group (timeout(1)); a child may still be saving when the command has ended
        state = shlex.quote(self._state)
        self._call(f"p=$(cat {state}/pid 2>/dev/null) || exit 0; kill -TERM $p 2>/dev/null; "
                   f"for i in $(seq {int(grace_s * 2)}); do kill -0 -- -$p 2>/dev/null || exit 0; sleep 0.5; done; "
                   f"kill -KILL -- -$p 2>/dev/null; true", timeout=grace_s + self.call_timeout_s)
