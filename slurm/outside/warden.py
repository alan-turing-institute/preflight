"""Runs ON a lent machine, beside the command, so that a paid machine never outlives its work, with nobody watching either
(`ssh_machine.py` sends it there and starts it before anything else). Standard library only, one file.

    python3 warden.py RUN_DIR/warden.json     {"ends_in_s": S, "copy_s": S, "start_s": S, "unseen_s": S, "idle_s": S, "use": CMD, "give_back": CMD}

- It gives the machine back (`give_back`, a shell line) `ends_in_s` after `started` was touched. A copy that still moves then has up to
  `copy_s` more.
- It gives it back earlier once no command runs and nobody has been here for `unseen_s`: neither the driver, which touches `seen` each
  time it looks, nor a copy that moves. Before the command is launched that is `start_s`, for a set-up says nothing while it works.
- It stops a command that has left the accelerator unused for `idle_s`: `use` is a shell line that prints how busy each one is,
  in percent, a line each. The file `idle` then says so. No answer from `use` counts as used: a broken reading stops nobody.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

LOOK_EVERY_S = 20
CALL_TIMEOUT_S = 30
#: Folders come home one after the other: with none moving for this long, the last copy is over.
COPY_GAP_S = 120


def shell(line: str) -> str | None:
    """What a shell line prints, None when it failed or hung."""
    try:
        done = subprocess.run(line, shell=True, capture_output=True, text=True, check=False, timeout=CALL_TIMEOUT_S)  # noqa: S602  our own line
    except subprocess.TimeoutExpired:
        return None
    return done.stdout if done.returncode == 0 else None


def copies() -> dict[str, str]:
    """Each rsync that runs here, with all it has read and written so far (proc(5), `io`)."""
    found = {}
    for name in Path("/proc").glob("[0-9]*/comm"):
        try:
            if name.read_text().strip() == "rsync":
                found[name.parent.name] = (name.parent / "io").read_text()
        except OSError:
            continue  # it ended meanwhile, or is not ours
    return found


@dataclass
class Warden:
    run_dir: Path
    ends_at: float
    copy_s: float
    start_s: float
    unseen_s: float
    idle_s: float  # 0: never stops a command
    use: str
    give_back: str
    clock: Callable[[], float] = time.time
    shell: Callable[[str], str | None] = shell
    stop: Callable[[int], None] = lambda pid: os.kill(pid, signal.SIGTERM)
    copies: Callable[[], dict[str, str]] = copies
    _used_at: float = field(default=0.0, init=False)
    _ran_at: float = field(default=0.0, init=False)
    _copied_at: float = field(default=0.0, init=False)
    _copies: dict[str, str] = field(default_factory=dict, init=False)

    @classmethod
    def of(cls, settings: Path) -> Warden:
        """From the file `ssh_machine.py` leaves in the run's folder. One that is started again ends the machine at the same time."""
        given, run_dir = json.loads(settings.read_text(encoding="utf-8")), settings.parent
        ends_at = (run_dir / "started").stat().st_mtime + float(given["ends_in_s"])
        return cls(run_dir, ends_at, *(float(given[key]) for key in ("copy_s", "start_s", "unseen_s", "idle_s")), given["use"], given["give_back"])

    def _touched(self, name: str) -> float | None:
        try:
            return (self.run_dir / name).stat().st_mtime
        except OSError:
            return None

    def _used(self) -> bool:
        said = self.shell(self.use)
        try:
            return said is None or not said.split() or any(float(word) > 0 for word in said.split())
        except ValueError:
            return True

    def _over(self, now: float, *, runs: bool) -> bool:
        if now >= self.ends_at:
            return now >= self.ends_at + self.copy_s or now - self._copied_at >= COPY_GAP_S
        last = max(self._ran_at, self._copied_at, *(self._touched(name) or 0.0 for name in ("started", "seen", "exit")))
        return not runs and now - last >= (self.start_s if self._touched("pid") is None else self.unseen_s)

    def look(self) -> bool:
        """One look; True once the machine was asked to go."""
        now, pid = self.clock(), None if self._touched("exit") else self._pid()  # None: no command runs
        self._ran_at = now if pid else self._ran_at
        if (moving := self.copies()) != self._copies:  # one that stands still is nobody: its other end may be gone
            self._copies, self._copied_at = moving, now
        if self._over(now, runs=pid is not None):
            if self.shell(self.give_back) is not None:
                return True
            print(f"[warden] {time.strftime('%F %T')} the machine was not taken back: asked again", flush=True)
            return False
        if self.idle_s and pid:
            if not self._used_at or self._used():
                self._used_at = now
            elif now - self._used_at >= self.idle_s and self._touched("idle") is None:
                (self.run_dir / "idle").touch()  # before the stop: the command's code is then not its own
                self.stop(pid)
        return False

    def _pid(self) -> int | None:
        """The command's process, None when there is none, or none any more."""
        try:
            pid = int((self.run_dir / "pid").read_text())
            os.kill(pid, 0)
        except (OSError, ValueError):
            return None
        return pid


def main(argv: list[str]) -> int:
    warden = Warden.of(Path(argv[1]))
    while True:
        try:
            warden.look()  # asked again until the machine is gone, and this process with it
        except OSError as error:
            print(f"[warden] {error}", flush=True)
        time.sleep(LOOK_EVERY_S)


if __name__ == "__main__":
    sys.exit(main(sys.argv))
