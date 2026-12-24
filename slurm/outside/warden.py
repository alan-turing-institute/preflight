"""Runs ON a lent machine, beside the command, so that a paid machine never outlives its work, with nobody watching either
(`ssh_machine.py` sends it there and starts it before anything else). Standard library only, one file.

    python3 warden.py '{"dir": RUN_DIR, "ends_in_s": S, "unseen_s": S, "idle_s": S, "use": CMD, "give_back": CMD}'

- It gives the machine back (`give_back`, a shell line) `ends_in_s` from now, or once no command runs (it has ended, or its files are
  still on their way) and nobody has looked in for `unseen_s` (the driver touches `seen` each time it looks).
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


def shell(line: str) -> str | None:
    """What a shell line prints, None when it failed or hung."""
    try:
        done = subprocess.run(line, shell=True, capture_output=True, text=True, check=False, timeout=CALL_TIMEOUT_S)  # noqa: S602  our own line
    except subprocess.TimeoutExpired:
        return None
    return done.stdout if done.returncode == 0 else None


@dataclass
class Warden:
    run_dir: Path
    ends_at: float
    unseen_s: float
    idle_s: float  # 0: never stops a command
    use: str
    give_back: str
    clock: Callable[[], float] = time.time
    shell: Callable[[str], str | None] = shell
    stop: Callable[[int], None] = lambda pid: os.kill(pid, signal.SIGTERM)
    _used_at: float = field(default=0.0, init=False)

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

    def look(self) -> bool:
        """One look; True once the machine was asked to go."""
        now, pid = self.clock(), None if self._touched("exit") else self._pid()  # None: no command runs
        last = max(self._touched(name) or 0.0 for name in ("started", "seen", "exit"))
        if now >= self.ends_at or (pid is None and now - last >= self.unseen_s):
            return self.shell(self.give_back) is not None
        if self.idle_s and pid:
            if not self._used_at or self._used():
                self._used_at = now
            elif now - self._used_at >= self.idle_s and self._touched("idle") is None:
                (self.run_dir / "idle").touch()  # before the stop: the command's code is then not its own
                self.stop(pid)
        return False

    def _pid(self) -> int | None:
        try:
            return int((self.run_dir / "pid").read_text())
        except (OSError, ValueError):
            return None


def main(argv: list[str]) -> int:
    given = json.loads(argv[1])
    warden = Warden(Path(given["dir"]), time.time() + float(given["ends_in_s"]), float(given["unseen_s"]), float(given["idle_s"]),
                    given["use"], given["give_back"])
    while True:
        try:
            warden.look()  # asked again until the machine is gone, and this process with it
        except OSError as error:
            print(f"[warden] {error}", flush=True)
        time.sleep(LOOK_EVERY_S)


if __name__ == "__main__":
    sys.exit(main(sys.argv))
