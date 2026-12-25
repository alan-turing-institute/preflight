"""A slurm cluster that somebody else runs (`[outside.NAME]`, `kind = "cluster"`), such as a university's or a national one: nothing of
ours is installed there. A run is one batch job of its own queue, handed in with its `sbatch`, with the time limit, the account and
the hours that such a cluster asks for.

Unlike a run at another slurm of ours (`other_slurm.py`) it may wait there for days, and many may be there at once, so the job here holds itself
between two looks (`Cluster.parks`). All jobs of a login share one look at the queue a minute (`LOOK_EVERY_S`), kept in a file there: centres
forbid asking more often. All else about a run is read from its own folder.
"""

from __future__ import annotations

import math
import re
import shlex
import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path

import gpu_jobs
import remote
import site_config

from outside import book
from outside.other_slurm import (
    CALL_TIMEOUT_S,
    COPY_TIMEOUT_S,
    OURS,
    STOP_TRAVEL_S,
    OtherSlurm,
    SlurmRun,
)
from outside.provider import (
    Credit,
    NoPlace,
    Phase,
    Refused,
    SignedOut,
    Status,
    Unreachable,
    Unreadable,
    Work,
)
from outside.ssh_machine import CHECK_S, SSH_FAILED, TIME_UP_GRACE_S

#: The queue there, and what was used, are asked at most this often for all jobs together (Isambard's guide: "at least 60 seconds").
LOOK_EVERY_S = 60
#: A login that was refused is not tried again before this, for all jobs together: many centres shut out a login that goes on failing.
LOGIN_AGAIN_S = 600
#: How long the last files of a run that left the queue may take to show: a cluster's machines see each other's files late.
SHOW_S = 180
#: Minutes of the job's own limit beyond the command's: for its last seconds, and for slurm, which counts whole minutes.
SPARE_MIN = 2
#: The word with which `timeout` ends: its own code, or that of a command it had to kill (timeout(1)).
KILLED = 137
TIMED_OUT = frozenset({124, KILLED})
#: How a run's folder there keeps when it began, how long its command may take, the script that was handed in, what slurm there said of it,
#: that its own check failed, when it was first missed in the queue, and that slurm there told it to stop.
BEGAN, LIMIT, SCRIPT, SAID, FAILED, MISSED, TOLD = "began", "limit", "job.sh", "slurm", "refused", "missed", "told"
#: What `sbatch` says when it may work a moment later, the job perhaps handed in all the same; and when no further job is taken now (slurm_errno.c, slurmdb).
MOMENT = "Unable to contact slurm controller|Socket timed out|Zero Bytes were transmitted|try again later"
_FULL = re.compile(r"(?:Assoc|QOS)\w*SubmitJob\w*Limit")
#: The GPUs of a job as `sacct` lists them: all, and by type where that slurm counts types.
_GPUS, _TYPED = re.compile(r"\bgres/gpu=(\d+)"), re.compile(r"\bgres/gpu:([^=,]+)=(\d+)")
#: How `sacct` names the ends that are not a lost machine.
_TIMEOUT, _NO_MEMORY, _COMPLETED = "TIMEOUT", "OUT_OF_MEMORY", "COMPLETED"
#: How much of what slurm there said comes home with a run it ended.
_TAIL = 300


class LoginExpired(Unreachable):
    """The login there needs its user: nothing here can renew it."""


@dataclass(frozen=True)
class Login:
    """What is known here of the login: that it was refused, and when (`note`, empty between refusals)."""

    site: site_config.Remote
    note: Path
    clock: Callable[[], float] = time.time

    @property
    def why(self) -> str:
        return f"the login to {self.site.host} has expired: {self.site.renew_hint or 'renew it'}"

    def out(self) -> bool:
        try:
            return self.clock() - self.note.stat().st_mtime < LOGIN_AGAIN_S
        except OSError:
            return False

    def refused(self, said: str) -> bool:
        """Whether that is what ssh says of an expired login; noted then."""
        if not self.site.auth_expired_text or self.site.auth_expired_text not in said:
            return False
        self.note.parent.mkdir(parents=True, exist_ok=True)
        self.note.touch()
        return True

    def works(self) -> None:
        self.note.unlink(missing_ok=True)


def asks(terms: site_config.Outside, kind: site_config.Accelerator) -> list[str]:
    """The words for `sbatch` that say what a job of this kind needs and who pays. The table's own words come after ours: of two, sbatch takes the last."""
    cluster = terms.cluster
    words = ["--nodes=1", "--ntasks=1", f"--cpus-per-task={kind.cores}", f"--mem={kind.ram_gb * gpu_jobs.GB / gpu_jobs.SLURM_MB:.0f}M"]
    words += [] if kind.runs is site_config.Runs.CPU else [f"--gres=gpu:{kind.count}"]
    return [*words, *([f"--account={cluster.account}"] if cluster.account else []), *cluster.options, *kind.options]


def _kept(file: str, line: str) -> str:
    """The shell line that prints what `line` does, from `file` there while that is fresh."""
    at = shlex.quote(file)
    return (f"{{ [ -n \"$(find {at} -newermt '-{LOOK_EVERY_S} seconds' 2>/dev/null)\" ] || "
            f"{{ {line} > {at}.$$ && mv {at}.$$ {at}; }} || {{ rm -f {at}.$$; false; }}; }} && cat {at}")


@dataclass(frozen=True)
class ClusterRun(SlurmRun):
    terms: site_config.Outside = None  # type: ignore[assignment]  # always given, as `site` and `login`
    login: Login = None  # type: ignore[assignment]

    @property
    def _kind(self) -> site_config.Accelerator:
        kind = self.terms.accelerator(self.accelerator)
        if kind is None:
            raise Refused(f"{self.accelerator}: no kind of machine of that name is listed for this cluster any more")
        return kind

    @property
    def _queue(self) -> str:
        return f"{Path(self.root).parent}/.queue"

    def _states(self) -> str:
        """The states of all this login's jobs."""
        return _kept(self._queue, "squeue --me -h -o '%i %T'")

    def _named(self) -> str:
        return "squeue --me -h -o '%i %j'"

    def _call(self, line: str, *, timeout: float | None = None, stdin: bytes | None = None) -> bytes:
        if self.login.out():
            raise LoginExpired(self.login.why)
        try:
            answer = super()._call(line, timeout=timeout, stdin=stdin)
        except Unreachable as error:
            if self.login.refused(str(error)):
                raise LoginExpired(self.login.why) from None
            raise
        self.login.works()
        return answer

    def _prepare(self, work: Work, check: str) -> None:
        super()._prepare(replace(work, check=""), check)  # the job's own check runs in the job (`_script`): the login machine may have no GPU

    def _script(self, work: Work, limit_s: float) -> str:
        state = shlex.quote(self._state)
        body = self._body(work, ("timeout", f"--kill-after={TIME_UP_GRACE_S}", f"{limit_s:.0f}"))
        if work.check:
            check = shlex.join(["timeout", f"{CHECK_S}", "sh", "-c", work.check])
            body = f"if ( cd {shlex.quote(self._inside(work))} && {check} ); then {body}; else touch {state}/{FAILED}; echo 1 > {state}/exit; fi"
        return "\n".join(["#!/bin/sh", f"date +%s > {state}/{BEGAN}",
                          # slurm there tells a job to stop by this shell alone: it hands that on (`p`: `_body`), and waits until the command has saved
                          f"run_folder={state}", f'trap \': > "$run_folder"/{TOLD}; if [ -n "$p" ]; then kill -TERM "$p" 2>/dev/null; else exit 143; fi\' TERM',
                          remote.there_line(self.site.setup, f"{{ {body}; }} >> {state}/log 2>&1"),
                          f'exit "$(cat {state}/exit || echo 1)"', ""])

    def _submit_line(self, work: Work, until: float) -> str:
        """`until` is by the clock here: what is left of it is the command's time there, however long the job waits first."""
        limit_s = until - self.clock()
        if limit_s < 1:
            raise Refused(f"the copy and set-up on {self.there.host} took all the time this job had there")
        state = shlex.quote(self._state)
        minutes = min(math.ceil((limit_s + TIME_UP_GRACE_S + (CHECK_S if work.check else 0)) / 60) + SPARE_MIN, int(self.terms.session_max_h * 60))
        words = [*asks(self.terms, self._kind), "--parsable", "--no-requeue", f"--time={minutes}", f"--job-name={self._job_name}", f"--output={self._state}/{SAID}"]
        return (f"printf %s {shlex.quote(self._script(work, limit_s))} > {state}/{SCRIPT} && echo {limit_s:.0f} > {state}/{LIMIT} && "
                f"rm -f {state}/{BEGAN} {state}/{FAILED} {state}/{MISSED} {state}/{TOLD} && "
                f"{{ number=$(sbatch {shlex.join(words)} {state}/{SCRIPT} 2> {state}/sbatch) || {{ cat {state}/sbatch >&2; "
                f"if grep -qE {shlex.quote(MOMENT)} {state}/sbatch; then exit {SSH_FAILED}; fi; exit 1; }}; }} && echo \"${{number%%;*}}\"")

    def _hand_in(self, work: Work, until: float) -> None:
        try:
            super()._hand_in(work, until)
        except Refused as error:
            if _FULL.search(str(error)):
                raise NoPlace("its queue takes no further job of this login now") from None
            raise

    def _await_start(self) -> None:
        """It waits in that queue as long as it takes. What was known of the queue is from before it."""
        self._call(f"rm -f {shlex.quote(self._queue)}")

    def poll(self) -> Status:
        try:
            status = super().poll()
            if status.phase is Phase.QUEUED:
                self._call(f"rm -f {shlex.quote(self._state)}/{MISSED}")
            return self._told(status) if status.phase in (Phase.RUNNING, Phase.ENDED) else status
        except LoginExpired as error:  # whether it waits or works is not known; nobody has to watch it meanwhile
            return Status(Phase.QUEUED, away=str(error))

    def _told(self, status: Status) -> Status:
        """The status with what the run's folder says of it."""
        there = " ".join([f"cat {BEGAN} || echo;", f"cat {LIMIT} || echo;", "stat -c %Y exit || echo;", f"[ ! -e {FAILED} ] || echo {FAILED};", f"[ ! -e {TOLD} ] || echo {TOLD};",
                          f"rm -f {MISSED};" if status.phase is Phase.RUNNING else ""])
        said = self._call(f"cd {shlex.quote(self._state)} && {{ {there} }} 2>/dev/null; true").decode().split("\n")
        began, limit, over = (float(word) if word.isdigit() else None for word in said[:3])
        if status.phase is Phase.RUNNING:
            return Status(Phase.RUNNING, began=began) if began else Status(Phase.QUEUED)  # given a machine, and the script has not begun
        if TOLD in said:  # whatever its command then ended with is not its own result; that of a stop from here is not asked for
            word, ended, words = self._accounted()
            if word != _COMPLETED:
                return replace(self._end(word, ended or over, words), began=began)
        if FAILED in said:
            return replace(status, began=began, over=over, refused="the job's own --check failed there: its log says why", unbegun=True)
        if status.exit is None:
            return replace(self._gone(), began=began)
        time_up = status.exit in TIMED_OUT and None not in (began, limit, over) and over - began >= limit
        return replace(status, began=began, over=over, time_up=time_up)

    def _gone(self) -> Status:
        """What became of a run that is in the queue no more and left no code."""
        missed_s = self._call(f"cd {shlex.quote(self._state)} && {{ [ -s {MISSED} ] || date +%s > {MISSED}; }} && echo $(( $(date +%s) - $(cat {MISSED}) ))")
        if float(missed_s) < SHOW_S:
            raise Unreachable("it has left the queue there, and its last files do not show yet")
        return self._end(*self._accounted())

    def _accounted(self) -> tuple[str, float | None, str]:
        """How its job ended by the accounting there ("" when that does not say), when, and slurm's last words in it."""
        said = self._slurm(f"cd {shlex.quote(self._state)} && echo $(SLURM_TIME_FORMAT=%s sacct -X -n -P -j {self._number() or 0} -o State,End 2>/dev/null | tail -n 1) && "
                           f"{{ tail -c {_TAIL} {SAID} 2>/dev/null || true; }}")
        end, _, words = said.partition("\n")
        word, _, at = end.partition("|")
        return word, float(at) if at.isdigit() else None, words

    def _end(self, word: str, over: float | None, words: str) -> Status:
        """An end that slurm there made."""
        if word == _TIMEOUT:
            return Status(Phase.ENDED, over=over, time_up=True)
        if word == _NO_MEMORY:
            self.out(f"[outside] {self.name} was ended by slurm there: it used more memory than a {self.accelerator} machine there has")
            return Status(Phase.ENDED, KILLED, over=over)
        return Status(Phase.ENDED, over=over, why=f"slurm there ended its job ({word or 'it does not say why'})" + (f": {' '.join(words.split())}" if words.strip() else ""))

    def stop(self, grace_s: float) -> None:
        self._cancel()
        state = shlex.quote(self._state)
        wait_s = int(grace_s + STOP_TRAVEL_S)
        self._call(f"rm -f {shlex.quote(self._queue)}; [ -e {state}/{BEGAN} ] || exit 0; for i in $(seq {wait_s}); do [ ! -e {state}/exit ] || exit 0; sleep 1; done",
                   timeout=wait_s + self.call_timeout_s)


@dataclass(frozen=True)
class Cluster(OtherSlurm):
    parks: bool = True
    terms: site_config.Outside = None  # type: ignore[assignment]  # always given: the table this is made of
    login: Login = None  # type: ignore[assignment]  # always given

    def _run(self, name: str, folder: str, accelerator: str = "") -> ClusterRun:
        there = remote.there_of(self.site)
        there = replace(there, data_root=there.data_root or f"{folder}/data")
        return ClusterRun(name, accelerator, there, f"{folder}/{self._runs}/{name}", CALL_TIMEOUT_S, COPY_TIMEOUT_S, site=self.site, shared=folder,
                          terms=self.terms, login=self.login)

    def _ask(self, line: str) -> str:
        try:
            return super()._ask(line)
        except Unreadable as error:
            if self.login.out():
                raise SignedOut(str(error)) from None
            raise

    def _folder(self) -> str:
        return self.site.root  # absolute (`site_config`)

    def credit(self) -> Credit:
        """The hours that are left: as the cluster's own command says, else the budget less what slurm there counted since it began."""
        cluster, ours = self.terms.cluster, len(self.names())
        if not (cluster.left_command or cluster.budget):
            return Credit(math.inf, cluster.unit, ours, free=True)
        whose = f"-a -A {shlex.quote(cluster.account)}" if cluster.account else ""
        line = cluster.left_command or f"sacct {whose} -X -n -P -T -S {cluster.since} -o ElapsedRaw,AllocCPUS,AllocTRES"
        folder = f"{self.site.root}/{self._runs}"
        said = self._ask(remote.there_line(self.site.setup, f"mkdir -p {shlex.quote(folder)} && {_kept(f'{folder}/.used', f'{{ {line}; }}')}"))
        if cluster.left_command:
            try:
                return Credit(float(said), cluster.unit, ours)
            except ValueError:
                raise Unreadable(f"left_command of {self.site.host} printed {said[-200:]!r}, not one number") from None
        return Credit(max(cluster.budget - self._used(said), 0.0), cluster.unit, ours)

    def _used(self, text: str) -> float:
        """Each job by its GPUs, one without by its cores, at the rates of the kinds listed; where it is not told which kind, at the dearest."""
        kinds = self.terms.accelerators
        cards, plain = [kind for kind in kinds if kind.runs is not site_config.Runs.CPU], [kind for kind in kinds if kind.runs is site_config.Runs.CPU]
        dearest = max((kind.rate / kind.count for kind in cards), default=0.0)
        core = max((kind.rate / kind.cores for kind in plain or cards), default=0.0)

        def rate(sort: str) -> float:
            return next((kind.rate / kind.count for kind in cards if any(f"gpu:{sort}:" in word for word in kind.options)), dearest)

        used = 0.0
        for line in text.splitlines():
            seconds, cores, tres = (line.split("|", 2) + ["", ""])[:3]
            if seconds.isdigit():
                every, sorts = _GPUS.search(tres), _TYPED.findall(tres)
                an_hour = sum(int(count) * rate(sort) for sort, count in sorts) if sorts else int(every[1]) * dearest if every else int(cores or 0) * core
                used += int(seconds) / book.HOUR_S * an_hour
        return used

    def open(self, name: str, accelerator: str) -> ClusterRun:
        run = self._run(name, self._folder(), accelerator)
        self._ask(f"mkdir -p {shlex.quote(run.root)}")
        return run

    def attach(self, name: str, accelerator: str) -> ClusterRun | None:
        try:
            known = OURS.fullmatch(name) and name in self.names()
        except SignedOut:
            known = True  # not known to be gone: its `poll` says that it is out of reach
        return self._run(name, self._folder(), accelerator) if known else None
