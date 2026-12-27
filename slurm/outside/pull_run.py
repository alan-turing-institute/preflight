"""Runs ON a machine that fetches its own work, as the parent of the command (`pull.py` puts it into the pack, `pull_worker.py` starts it).
Standard library only, Python 3.9 or newer, macOS or Linux.

    python3 RUN/tools/pull_run.py RUN

It sets the work up, runs the command within its time, and packs what that writes: into `RUN/out/`, every `sync_every_s` and at the end,
from where the worker sends it. Its own end is `RUN/outcome.json`, written last. The worker tells it by files in RUN: `stop` holds the
seconds the command gets to end, and while `freeze` is there the command stands still.

A command that was given a GPU and leaves it unused for the plan's `idle_stop_s` is ended (`gpu_time.py`), as on Colab and Kaggle.

Time is counted by a clock that stands still while the machine sleeps, so a closed lid costs the work none of its time.
"""

from __future__ import annotations

import fcntl
import json
import os
import shutil
import signal
import subprocess
import sys
import tarfile
import time
from pathlib import Path

if __package__:  # here, beside the others of the package; there they lie in one folder
    from outside import aside, gpu_time
    from outside.kaggle_run import (
        PROJECT,
        TAIL,
        TICK_S,
        CannotRun,
        changed,
        files,
        save,
        say,
    )
else:
    import aside
    import gpu_time
    from kaggle_run import (
        PROJECT,
        TAIL,
        TICK_S,
        CannotRun,
        changed,
        files,
        save,
        say,
    )

PLAN, OUTCOME, OUT, LOG, ALIVE, STOP, FREEZE, COMMAND = "plan.json", "outcome.json", "out", "log", "alive", "stop", "freeze", "command.json"
LOOK_S = 0.5
#: How often the GPU is looked at, at most: a look costs a fraction of a second, and a job of half a minute shall have a figure too.
GPU_LOOK_S = 5.0
#: A file unchanged for this long is packed as it is; of a newer one a copy that `aside.py` proved whole.
SETTLED_S = 60
#: What the command left behind may still be saving: it gets this long.
LINGER_S = 30
#: A command ended by signal N counts as 128 + N, as in a shell.
BY_SIGNAL = 128


def group(pid: int, what: int) -> bool:
    """Send a signal to the command and all it started; False when nothing of it is left."""
    try:
        os.killpg(pid, what)
    except (ProcessLookupError, PermissionError):  # macOS says the second of processes that have ended
        return False
    return True


def began(pid: int) -> str:
    """When a process started, as `ps` says it: with its number that names one process, also after a restart of the machine."""
    done = subprocess.run(["ps", "-o", "lstart=", "-p", str(pid)], stdout=subprocess.PIPE, stdin=subprocess.DEVNULL, check=False, env={**os.environ, "LC_ALL": "C"})
    return done.stdout.decode(errors="replace").strip()


class Unused:
    """For how long the GPU time of a command's processes has stood still. Any change of the sum counts as use: a process that ends takes
    its time out of it. A figure the machine does not tell counts for nothing against the job."""

    def __init__(self, group_id: int, limit_s: float) -> None:
        self.group, self.limit_s, self.every = group_id, limit_s, min(GPU_LOOK_S, limit_s / 4)
        self.still, self.figure, self.looked, self.said = 0.0, None, time.monotonic(), False

    def held(self) -> None:
        """The command stands still: that time is not its own."""
        self.looked = time.monotonic()

    def too_long(self) -> bool:
        now = time.monotonic()
        if now - self.looked < self.every:
            return False
        figure = gpu_time.used(self.group)
        if figure is None and not self.said:
            self.said = True
            say("[there] this machine does not tell how long the GPU was used: the job is not stopped for leaving it unused")
        self.still = self.still + (now - self.looked) if figure is not None and figure == self.figure else 0.0
        self.figure, self.looked = figure, now
        return self.still >= self.limit_s


def put_json(path: Path, value: object) -> None:
    beside = path.with_name(path.name + ".part")
    beside.write_text(json.dumps(value))
    beside.rename(path)


class Run:
    def __init__(self, folder: Path) -> None:
        self.folder, self.project = folder, folder / PROJECT
        self.plan = json.loads((folder / PLAN).read_text())
        self.ends = time.monotonic() + self.plan["limit_s"]
        self.results = [self.project / inside for inside in self.plan["results"]]
        self.home: list[dict[Path, int]] = []  # of each result folder: what was sent there or has been packed, with its change time
        self.round = 0

    def _tail(self) -> str:
        with (self.folder / LOG).open("rb") as log:
            log.seek(max(log.seek(0, os.SEEK_END) - TAIL, 0))
            return log.read().decode(errors="replace").strip()

    def _asked_to_stop(self) -> float | None:
        try:
            return float((self.folder / STOP).read_text())
        except (OSError, ValueError):
            return None

    def _follow(self, argv: list[str], cwd: Path, sync_every_s: float = 0.0, idle_stop_s: float = 0.0) -> tuple[int, str]:
        """Run it until it ends, is told to stop, its time is up, or it has left the GPU unused for `idle_stop_s` (0: no such rule): its code,
        and which of the last three it was."""
        process = subprocess.Popen(argv, cwd=cwd, stdin=subprocess.DEVNULL, start_new_session=True)
        unused = Unused(process.pid, idle_stop_s) if idle_stop_s else None
        try:
            put_json(self.folder / COMMAND, {"pid": process.pid, "began": began(process.pid)})
            return self._until_it_ends(process, sync_every_s, unused)
        finally:
            if unused and unused.figure is not None:
                say(f"[there] this job's use of the GPU, by the machine's own count (seconds on most): {unused.figure:.1f}")
            group(process.pid, signal.SIGKILL)  # whatever goes wrong here, nothing of it is left behind

    def _until_it_ends(self, process: subprocess.Popen, sync_every_s: float, unused: Unused | None) -> tuple[int, str]:
        why, kill_at, frozen, synced = "", 0.0, False, time.monotonic()
        while process.poll() is None:
            time.sleep(LOOK_S)
            now, grace = time.monotonic(), self._asked_to_stop()
            if not why and (grace is not None or now >= self.ends):
                why, kill_at = ("time_up", now + self.plan["grace_s"]) if grace is None else ("stopped", now + grace)
                group(process.pid, signal.SIGTERM)
                group(process.pid, signal.SIGCONT)  # one that stands still hears nothing
            elif why and now >= kill_at:
                group(process.pid, signal.SIGKILL)
            elif not why and frozen != (self.folder / FREEZE).exists():
                frozen = not frozen
                group(process.pid, signal.SIGSTOP if frozen else signal.SIGCONT)
            if unused and not why:
                if frozen:
                    unused.held()
                elif unused.too_long():
                    why, kill_at = "idle", now + self.plan["grace_s"]
                    say(f"[there] the GPU was left unused for {unused.limit_s / 60:g} minutes: the command is ended")
                    group(process.pid, signal.SIGTERM)
            if sync_every_s and now - synced >= sync_every_s and not self._unsent():  # else an unreachable pool would fill this disk
                synced = now
                self._pack(ended=False)
        until = time.monotonic() + LINGER_S
        while group(process.pid, 0) and time.monotonic() < until:
            time.sleep(LOOK_S)
        return (BY_SIGNAL - process.returncode if process.returncode < 0 else process.returncode), why

    def _unsent(self) -> bool:
        return any((self.folder / OUT).glob("results-*.tar"))

    def _last(self) -> str:
        """All that is not sent yet, at the end. When the disk has no room for that: file by file, each once the one before has gone."""
        trouble = self._pack(ended=True)
        for number, folder in enumerate(self.results if trouble else ()):
            trouble, at = "", files(folder)
            for name in changed(folder, self.home[number]):
                while self._unsent() and self._asked_to_stop() != 0:  # 0: the pool wants nothing of it any more
                    time.sleep(LOOK_S)
                self.round += 1
                try:
                    save(folder, [name], self.folder / OUT / f"results-{self.round}-{number}.tar")
                    self.home[number][name] = at.get(name, 0)
                except OSError as error:
                    trouble = f"{name.relative_to(folder)} in {self.plan['results'][number]} could not be saved there: {error}"
        return trouble

    def _pack(self, *, ended: bool) -> str:
        """What the command has written since the last time, a pack for each result folder; why one could not be made."""
        self.round, trouble = self.round + 1, ""
        for number, folder in enumerate(self.results):
            target = self.folder / OUT / f"results-{self.round}-{number}.tar"
            try:
                at = files(folder)
                names = [name for name, changed_at in at.items() if self.home[number].get(name) != changed_at]
                if ended:
                    save(folder, names, target)
                else:
                    old = [name for name in names if time.time() - at[name] / 1e9 >= SETTLED_S]
                    save(folder, old, target)
                    names = old + self._newest(number, folder, [name for name in names if name not in old])
            except OSError as error:  # a full disk there, a file that went meanwhile: tried again with the next round
                trouble = trouble or f"its results in {self.plan['results'][number]} could not be saved there: {error}"
                say(f"[there] {error}")
                continue
            self.home[number].update({name: at[name] for name in names})
        return trouble

    def _newest(self, number: int, folder: Path, names: list[Path]) -> list[Path]:
        """Pack those of the newest files that are whole; which."""
        if not names:  # the command may not have made the folder yet
            return []
        beside = self.folder / "aside"
        self.round += 1
        there = os.getcwd()
        os.chdir(folder)  # `aside.py` takes names as they are in the folder
        try:
            whole = aside.whole([str(name.relative_to(folder)) for name in names], beside)
        finally:
            os.chdir(there)
        save(beside, [beside / name for name in whole], self.folder / OUT / f"results-{self.round}-{number}.tar")
        shutil.rmtree(beside, ignore_errors=True)
        return [folder / name for name in whole]

    def whole(self) -> dict[str, object]:
        inside = self.project / self.plan["workdir"]
        for folder in (inside, self.folder / OUT):
            folder.mkdir(parents=True, exist_ok=True)
        for what, line, where in self.plan["steps"]:  # shell lines that must succeed first
            code, why = self._follow(["sh", "-c", line], self.project / where)
            if why:
                return {"exit": code, why: True}
            if code:
                raise CannotRun(f"{what} failed (exit {code}): {self._tail()}")
        self.home = [files(folder) for folder in self.results]
        time.sleep(TICK_S)
        code, why = self._follow(self.plan["command"], inside, self.plan["sync_every_s"], self.plan.get("idle_stop_s", 0.0))
        trouble = self._last()
        return {"exit": code, **({why: True} if why else {}), **({"refused": f"the command ended with {code}, but {trouble}"} if trouble else {})}


def main(folder: Path) -> int:
    alive = (folder / ALIVE).open("w")
    fcntl.flock(alive, fcntl.LOCK_EX)  # held until this process is gone, however it goes: that is how the worker knows
    since = time.time()
    try:
        outcome = Run(folder).whole()
    except (CannotRun, OSError, ValueError, KeyError, tarfile.TarError) as error:
        outcome = {"refused": str(error) or type(error).__name__}
        say(f"[there] {outcome['refused']}")
    put_json(folder / OUTCOME, dict(outcome, began=since, over=time.time()))
    return 0


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1])))
