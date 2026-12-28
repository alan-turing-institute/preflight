"""A machine reached over ssh, whatever lends it: files go up and come down with rsync, and the command runs detached
there, so a dropped connection costs nothing.

What the machine keeps about the run is in `RUN_DIR` beside the project: `sent` (touched when all was sent), `pid` (of the `timeout` that limits the command and
leads its process group), `log`, and `exit`, written when the command has ended. `warden.py` runs beside it: it touches nothing of the project, stops a command that
leaves the accelerator unused (`idle`), and gives a paid machine back when nobody here does; `seen` is its sign of life from here. Each look starts
it again if something there ended it.
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import shlex
import subprocess
import time
from collections.abc import Callable, Collection
from dataclasses import dataclass
from pathlib import Path

import gpu_jobs
import open_files
import remote

from outside import environment
from outside.arrivals import ASIDE as ASIDE_HERE
from outside.arrivals import PARTS, SHOWN, Arrivals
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
#: `--modify-window=-1`: times are compared by the nanosecond, or a file written again within a second at the same length would stay old here.
FROM_THERE = ("rsync", "-rt", f"--partial-dir={PARTS}", "--modify-window=-1")


#: What `find -path` reads as a pattern (find(1)).
#: Prints which of the names it is given, each ended by a zero byte, are not in the folder it runs in.
MISSING = "import os, sys; sys.stdout.buffer.write(b''.join(n + b'\\0' for n in sys.stdin.buffer.read().split(b'\\0') if n and not os.path.lexists(n)))"
_PATTERN = re.compile(r"[\[\]*?\\]")


def _literal(path: str) -> str:
    return _PATTERN.sub(lambda found: f"\\{found[0]}", path)


def _size(folder: Path) -> int:
    return sum(path.lstat().st_size for path in ([folder] if folder.is_file() else folder.rglob("*")) if path.is_file())


class TookTooLong(Unreachable):
    """A copy used all the time it had."""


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
    out: Callable[[str], None] = print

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
            raise Refused(f"on {self.name}, `{line.replace(open_files.LINE, '')[:120]}` failed (exit {done.returncode}): "
                          f"{(done.stderr or done.stdout).decode(errors='replace').strip()[-800:]}")
        return done.stdout

    def _rsync(self, argv: list[str], *, stdin: bytes | None = None, limit_s: float | None = None, fine: Collection[int] = (0,)) -> None:
        try:
            done = self.run([*argv[:1], "-e", shlex.join(self.there.ssh), *argv[1:]], input=stdin, capture_output=True,
                            check=False, timeout=limit_s or self.copy_timeout_s)
        except subprocess.TimeoutExpired:
            raise TookTooLong(f"rsync with {self.name} took over {limit_s or self.copy_timeout_s:g} s") from None
        if done.returncode not in fine:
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
        self._call(f"rm -f {state}/exit {state}/pid; {self._note_there(work)}; setsid nohup sh -c {shlex.quote(body)} > {state}/log 2>&1 < /dev/null & "
                   f"for i in 1 2 3 4 5 6 7 8 9 10; do [ -s {state}/pid ] && exit 0; sleep 0.2; done; exit 1")

    def _note_there(self, work: Work) -> str:
        """The shell line that writes down, just before the command starts, what is in each result folder: a file may come under a new name with its
        old time, when the command renames the folder it is in."""
        state = shlex.quote(self._state)
        return "; ".join([*(f"( cd {shlex.quote(f'{self.root}/{inside}')} 2>/dev/null && find . -type f -print0 | LC_ALL=C sort -z ) > {state}/sent-{number}"
                            for number, (inside, _) in enumerate(work.fetch)), f"touch {state}/sent", "sleep 0.1"])  # what is written in the same tick of the clock has the same time

    def _inside(self, work: Work) -> str:
        """The folder there the command runs in."""
        return f"{self.root}/{work.workdir}"

    def _body(self, work: Work, under: tuple[str, ...] = ()) -> str:
        """The shell line that runs the command, `under` another when given, and keeps its process and its code."""
        env = ["env", f"{work.data_env}={self.there.data_root}"] if work.data_env else []
        state = shlex.quote(self._state)
        # `exit` appears whole (written beside, then renamed), by a shell that no stop reaches: `timeout` makes a group of its own. A shell that
        # traps a stop leaves `wait` at once with a code that is not the command's, and waits on
        return (f"cd {shlex.quote(self._inside(work))} && {{ {shlex.join([*under, *env, *work.command])} & p=$!; echo $p > {state}/pid; wait $p; c=$?; "
                f"while kill -0 $p 2>/dev/null; do wait $p; c=$?; done; (exit $c); }}; "
                f"echo $? > {state}/exit.new; mv {state}/exit.new {state}/exit")

    def _prepare(self, work: Work, check: str) -> None:
        """Everything before the command: the code, the data, what earlier machines produced, the set-up, and the checks."""
        inside = self._inside(work)
        try:
            if work.environment or (not work.setup and Path(work.python[-1]).is_absolute()):  # else the set-up or the data may bring the Python
                self._send_code(work)
                self._call(f"mkdir -p {shlex.quote(inside)}")
                self._build_environment(work)
                self._check_imports(work)  # seconds; the data below may take many minutes
            self._send_data(work)  # before the code: a data folder may hold code too, and the job runs the copy that was frozen
            self._send_code(work)
            self._call(f"mkdir -p {shlex.join([inside, self._state, *(f'{self.root}/{folder}' for folder in work.made_first())])}")
            Arrivals.of(work).note_sent(Path(here) for _, here in work.fetch)
            self._send_results(work)  # the job finds what it would find here
            if work.setup:
                limited = shlex.join(["timeout", f"{self.copy_timeout_s:.0f}", "sh", "-c", work.setup])  # ended there, not only given up here
                self._call(f"cd {shlex.quote(self.root)} && {limited}", timeout=self.copy_timeout_s + self.call_timeout_s)
            if check:
                self._call(check)
            self._check_imports(work)
            if work.check:
                limited = shlex.join(["timeout", f"{CHECK_S}", "sh", "-c", work.check])
                self._call(f"cd {shlex.quote(inside)} && {limited}", timeout=CHECK_S + self.call_timeout_s)
        except remote.RemoteUnreachable as error:
            raise Unreachable(str(error)) from None
        except (remote.RemoteRefused, NotCopied) as error:
            raise Refused(str(error)) from None

    def _build_environment(self, work: Work) -> None:
        if work.environment:
            line = remote.there_line(self.there.setup, environment.line("python3", work.environment, self.root))
            said = self._call(line, timeout=environment.BUILD_S + self.call_timeout_s, stdin=environment.THERE.read_bytes())
            self.out(f"[outside] {said.decode(errors='replace').strip()}")

    def _send_code(self, work: Work) -> None:
        remote.sync(self.there, self.root, work.code, list(work.files), [])
        remote.verify(self.there, self.root, work.code, list(work.files))

    def _check_imports(self, work: Work) -> None:
        inside = self._inside(work)
        plan = remote.Plan(work.code, list(work.files), [], [], list(work.roots), list(work.names))
        remote.check_imports(self.there, inside, plan, list(work.python), os.path.relpath(self.root, inside))

    def _send_data(self, work: Work) -> None:
        self._copy_data(work, self.root)

    def _copy_data(self, work: Work, project: str) -> None:
        """Everything the job reads, in one copy: a link with a limit counts it together."""
        if work.data or work.data_outside or work.carried:
            remote.sync(self.there, project, work.repo, [], list(work.data), [(Path(parent), name) for parent, name in work.data_outside],
                        [(os.path.normpath(f"{project}/{base}"), Path(parent), name) for base, parent, name in work.carried])

    def _start_warden(self, end: SelfEnd, until: float) -> None:
        state = shlex.quote(self._state)
        self._call(end.ready)
        given = json.dumps({"ends_in_s": max(until - time.time(), 0) + SELF_END_AFTER_S, "copy_s": self.copy_timeout_s, "unseen_s": end.unseen_s,
                            "start_s": max(end.unseen_s, self.copy_timeout_s + environment.BUILD_S + 4 * self.call_timeout_s),  # the set-up, the environment, then two checks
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
        standing = [(inside, here) for inside, here in work.fetch if Path(here).exists()]
        left_out = {here: Arrivals.of(work).left_out(Path(here)) for _, here in standing}
        old = sum(_size(Path(here, name)) for here, names in left_out.items() for name in names)
        aside = sum(_size(kept) for _, here in standing for kept in (Path(here, ASIDE_HERE), Path(here, PARTS)) if kept.exists())  # these never go
        size, named = sum(_size(Path(here)) for _, here in standing) - old - aside, ", ".join(here for _, here in standing)
        if self.there.link_max_mb and (over := remote.over_link(size, self.there.link_max_mb)):
            raise Refused(f"the earlier results in {named}: {over}")
        if old or size >= gpu_jobs.GB:
            self.out(f"[outside] sending {size / gpu_jobs.GB:.1f} GB of earlier results: {size / 1e6 / self.copy_timeout_s:.1f} MB a second are needed, for the copy may take "
                     f"{self.copy_timeout_s / 60:.0f} minutes" + (f". {old / gpu_jobs.GB:.1f} GB that this job has deleted at its last machine stay here" if old else ""))
        if size < gpu_jobs.GB:  # it crosses in minutes: a try that failed was cut
            self._copy_results(standing, left_out)
            return
        before = self._stands_there(standing)
        try:
            self._copy_results(standing, left_out)
        except TookTooLong:
            there = self._stands_there(standing)
            if size - there > there - before:  # another try as good as this one would not end it
                raise Refused(f"the earlier results in {named} are too large for the way to {self.name}: {there / gpu_jobs.GB:.1f} of {size / gpu_jobs.GB:.1f} GB are there after "
                              f"{self.copy_timeout_s / 60:.0f} more minutes. Move aside what the job does not need to go on") from None
            raise

    def _stands_there(self, standing: list[tuple[str, str]]) -> int:
        """How many bytes of these results the machine has."""
        targets = shlex.join(f"{self.root}/{inside}" for inside, _ in standing)
        return int(self._call(f"find {targets} -type f -printf '%s\\n' 2>/dev/null | awk '{{s += $1}} END {{printf \"%.0f\", s}}'"))

    def _copy_results(self, standing: list[tuple[str, str]], left_out: dict[str, list[str]]) -> None:
        for inside, here in standing:
            target = f"{self.root}/{inside}"
            if Path(here).is_file():  # the result is one file, by whatever link it is named here
                self._call(f"mkdir -p {shlex.quote(os.path.dirname(target))}")
                self._rsync(["rsync", "-aL", here, f"{self.there.host}:{target}"], fine=remote.SENT)
                continue
            self._call(f"mkdir -p {shlex.quote(target)}")
            self._rsync(["rsync", "-a", f"--exclude=/{ASIDE_HERE}", f"--exclude=/{PARTS}", "--from0", "--exclude-from=-", f"{here}/", f"{self.there.host}:{target}/"],
                        stdin=b"".join(os.fsencode(f"/{_literal(name)}") + b"\0" for name in left_out[here]), fine=remote.SENT)

    def poll(self) -> Status:
        state = shlex.quote(self._state)
        said = self._call(f"[ ! -d {state} ] || touch {state}/seen; "
                          f"[ ! -s {state}/warden.pid ] || kill -0 $(cat {state}/warden.pid) 2>/dev/null || {{ {self._warden_line}; }}; "
                          f"if [ -f {state}/exit ]; then cat {state}/exit; elif [ ! -s {state}/pid ]; then echo {Phase.UNSTARTED}; "
                          f"elif kill -0 $(cat {state}/pid) 2>/dev/null; then echo {Phase.RUNNING}; "
                          f"else sleep 1; cat {state}/exit 2>/dev/null || echo {Phase.ENDED}; fi; "
                          # last: the warden says why before it stops the command, so a code already read was explained by now
                          f"[ ! -f {state}/idle ] || echo idle").decode().strip()
        idle, now = said.endswith("idle"), said.removesuffix("idle").strip()  # `now` is empty when a full disk there kept the code out of `exit`
        if now in (Phase.UNSTARTED, Phase.RUNNING):
            return Status(Phase(now))
        return Status(Phase.ENDED, int(now) if now.isdigit() else None, idle=idle)  # None: killed with the shell that writes the code

    def log(self, offset: int) -> bytes:
        return self._call(f"tail -c +{offset + 1} {shlex.quote(self._state)}/log 2>/dev/null | head -c {LOG_BYTES}")

    def fetch(self, work: Work, *, ended: bool, limit_s: float | None = None) -> None:
        state, arrivals, failed = shlex.quote(self._state), Arrivals.of(work), []
        limit_s = min(limit_s or self.copy_timeout_s, self.copy_timeout_s)

        def bring(folder: str, here: str, names: bytes, *how: str) -> None:
            try:
                self._bring(arrivals, folder, here, names, limit_s, *how)
            except NotCopied as error:  # it keeps no other folder away
                failed.append(str(error))

        for number, (inside, here) in enumerate(work.fetch):
            folder = f"{self.root}/{inside}"
            written, missing, so_far = self._written(folder), self._missing(arrivals, folder, Path(here)), len(failed)  # asked first: what replaced those is then among what comes
            bring(folder, here, self._new_in(number, folder, ended=ended))
            if ended and self._wrote_file(folder):
                bring(os.path.dirname(folder), str(Path(here).parent), os.fsencode(Path(inside).name) + b"\0")
            if not ended:
                newer = self._call(f"{written} ! -mmin +{SETTLED_MIN} -print0 > {state}/newer || exit 0; python3 - {state}/newer {state}/aside",
                                   stdin=ASIDE.read_bytes(), timeout=limit_s or self.copy_timeout_s)
                bring(f"{self._state}/aside", here, newer, "--remove-source-files")
            if missing is not None and len(failed) == so_far:
                arrivals.note_deleted(Path(here), missing)
        if failed:
            raise NotCopied("; ".join(failed))
        if ended:
            self._say_left(work)

    def _missing(self, arrivals: Arrivals, folder: str, here: Path) -> list[str] | None:
        """The files the job ever brought into `here` that `folder` there has no more; None when that says nothing: a folder that is not there as the
        run left it, or a result that is one file."""
        if not here.is_dir():
            return None
        line = f"[ -f {shlex.quote(self._state)}/sent ] && cd {shlex.quote(folder)} && python3 -c {shlex.quote(MISSING)}"
        with contextlib.suppress(Refused):
            return [os.fsdecode(name) for name in self._call(line, stdin=b"".join(os.fsencode(name) + b"\0" for name in arrivals.known(here))).split(b"\0") if name]
        return None

    def _written(self, folder: str) -> str:
        """The shell line that finds what changed in a folder there since all was sent. By the change time, which no program can set: a file sent
        there may have changed here since."""
        return f"cd {shlex.quote(folder)} 2>/dev/null && find . -type f -cnewer {shlex.quote(self._state)}/sent"

    def _new_in(self, number: int, folder: str, *, ended: bool) -> bytes:
        """The names of the job's new and changed files in its result folder `number`, each ended by a zero byte."""
        state, settled = shlex.quote(self._state), "" if ended else f" -mmin +{SETTLED_MIN}"
        new = f"[ ! -f {state}/sent-{number} ] || find . -type f{settled} -print0 | LC_ALL=C sort -z | LC_ALL=C comm -z -13 {state}/sent-{number} -"
        names = self._call(f"{self._written(folder)}{settled} -print0 && {{ {new}; }} || true")
        return b"".join(name + b"\0" for name in dict.fromkeys(names.split(b"\0")) if name)

    def _wrote_file(self, folder: str) -> bool:
        """Whether the result folder is one file, and the job wrote a file of that name."""
        line = f"[ ! -f {shlex.quote(folder)} ] || find {shlex.quote(folder)} -cnewer {shlex.quote(self._state)}/sent"
        return bool(self._call(line).strip())

    def _say_left(self, work: Work) -> None:
        """Lines in the job's log on what the command wrote there that does not come home: links, and files outside the result folders."""
        state = shlex.quote(self._state)
        known = [RUN_DIR, *(inside for inside, _ in work.fetch), *work.data, *(f"{base}/{name}" for base, _, name in work.carried)]
        skipped = " -o ".join(["-name __pycache__", *(f"-path {shlex.quote('./' + _literal(os.path.normpath(name)))}" for name in known)])
        results = " ".join(shlex.quote(f"./{os.path.normpath(inside)}") for inside, _ in work.fetch)

        def found(what: str) -> list[str]:
            said = self._call(f"cd {shlex.quote(self.root)} && find {what} -cnewer {state}/sent -print 2>/dev/null | sort | head -n {SHOWN + 1}")
            return [name.removeprefix("./") for name in said.decode(errors="replace").splitlines()]

        with contextlib.suppress(Unreachable, Refused):  # what was to come home has come
            if links := found(f"{results} -type l") if results else []:
                self.out(f"[outside] links the job made there do not come home, only files do: {', '.join(links[:SHOWN])}{' and more' if len(links) > SHOWN else ''}")
            if left := found(f". \\( {skipped} \\) -prune -o -type f"):
                self.out(f"[outside] files the job wrote outside its result folders stay on {self.name} and are lost with it: {', '.join(left[:SHOWN])}"
                         f"{' and more' if len(left) > SHOWN else ''}. Name their folder with --fetch-back next time")

    def _bring(self, arrivals: Arrivals, folder: str, here: str, names: bytes, limit_s: float | None, *how: str) -> None:
        """The files `names` (each ended by a zero byte) of a folder there, into `here`."""
        if not names:
            return
        said = [os.fsdecode(name) for name in names.split(b"\0") if name]
        if odd := next((name for name in said if name.startswith("/") or ".." in Path(name).parts), None):
            raise NotCopied(f"{self.name} names a file outside {here}: {odd!r}; none of it was taken")
        home, parts = Path(here), arrivals.parts(Path(here))
        try:
            parts.mkdir(parents=True, exist_ok=True)
            try:
                self._rsync([*FROM_THERE, *(f"--compare-dest={known}" for known in (home, home / arrivals.beside)), *how, "--from0", "--files-from=-", "--ignore-missing-args",
                             f"{self.there.host}:{folder}/", f"{parts}/"], stdin=names, limit_s=limit_s, fine=remote.SENT)  # a running job deletes files too
            finally:  # one file that cannot be copied, or a copy that is cut, keeps no other away: rsync gives a file its name when it is whole
                arrivals.put(home, parts, said)
        except OSError as error:
            raise NotCopied(f"{here} cannot be made: {error.strerror}" if not home.is_dir() else f"the results could not be put into {here}: {error}") from None
        arrivals.clear(home)

    def stop(self, grace_s: float) -> None:
        # `timeout` hands SIGTERM on to its whole group (timeout(1)); a child may still be saving when the command has ended
        state = shlex.quote(self._state)
        self._call(f"p=$(cat {state}/pid 2>/dev/null) || exit 0; kill -TERM $p 2>/dev/null; "
                   f"for i in $(seq {int(grace_s * 2)}); do kill -0 -- -$p 2>/dev/null || exit 0; sleep 0.5; done; "
                   f"kill -KILL -- -$p 2>/dev/null; true", timeout=grace_s + self.call_timeout_s)
