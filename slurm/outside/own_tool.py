"""A service's own command line, which each user has with their own sign-in: its settings, the Python it runs with, and our helper
run with that Python (`colab.py` and `kaggle.py` go through one).

    own_tool.py ENV_FILE COMMAND [WORD...]        # becomes the command, with the settings of that file in its environment
"""

from __future__ import annotations

import json
import os
import shlex
import subprocess
import sys
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import ClassVar, Self

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from outside.colab_tool import Exit
from outside.provider import NoMachine, NoPlace, Refused, SignedOut, Unreadable

FAILURES = {Exit.NO_PLACE: NoPlace, Exit.NO_MACHINE: NoMachine, Exit.REFUSED: Refused}


def read_env(path: str) -> dict[str, str]:
    """`NAME=value` lines (an `export ` before them allowed) of the user's own settings file for the tool."""
    if not path:
        return {}
    try:
        lines = Path(path).expanduser().read_text(encoding="utf-8").splitlines()
    except OSError as error:
        raise Refused(f"{path} cannot be read ({error.strerror}): this site is set up for each user, with their own sign-in") from None
    except UnicodeDecodeError:
        raise Refused(f"{path} is no text file: write it again, one NAME=value a line") from None
    words = []
    for number, line in enumerate(lines, 1):
        try:
            words += [word for word in shlex.split(line, comments=True) if "=" in word]
        except ValueError:  # never the line itself: it may hold a key
            raise Refused(f"{path}, line {number}: a quotation mark or a backslash has no partner") from None
    return dict(word.split("=", 1) for word in words)


@dataclass(frozen=True)
class OwnTool:
    SERVICE: ClassVar[str]  # as a reader calls it
    HELPER: ClassVar[Path]  # the file run with the tool's Python; it prints one JSON object, and ends with an `Exit` of `colab_tool.py`
    INSTALL: ClassVar[str]  # what to install when the tool is not there
    SIGN_IN: ClassVar[tuple[str, ...]]  # the tool's words that lead through its sign-in

    tool: Path  # the service's own command
    python: Path  # the interpreter it runs with, which has its library
    env: Mapping[str, str] = field(default_factory=dict)
    env_file: str = ""  # where `env` stands, for a reader: a message never shows what is in it
    call_timeout_s: float = 60.0
    run: Callable[..., subprocess.CompletedProcess] = subprocess.run

    @classmethod
    def of(cls, tool: str, env_file: str, **limits: object) -> Self:
        """From the site file's `tool` and `env_file`. The tool's first line names its interpreter."""
        path = Path(tool).expanduser()
        try:
            with path.open(encoding="utf-8", errors="replace") as handle:
                first = handle.readline().strip()
        except OSError as error:
            raise Refused(f"{tool} cannot be read ({error.strerror}): install {cls.INSTALL} for this user") from None
        python = Path(first.removeprefix("#!").strip())
        if not first.startswith("#!") or not python.is_absolute():
            raise Refused(f"{tool} does not start with the path of its Python, so its library cannot be found")
        return cls(path, python, read_env(env_file), env_file, **limits)

    def _ask(self, *words: str, timeout: float | None = None) -> dict[str, object]:
        """The helper's answer. In a session of its own: a signal to the job must not cut an opening short."""
        try:
            done = self.run([str(self.python), str(self.HELPER), *words], capture_output=True, text=True, check=False, stdin=subprocess.DEVNULL,
                            timeout=timeout or self.call_timeout_s, env={**os.environ, **self.env}, start_new_session=True)
        except subprocess.TimeoutExpired:
            raise Unreadable(f"{self.SERVICE} did not answer `{words[0]}` in time") from None
        if done.returncode == Exit.SIGN_IN:  # not `Refused`: a job already there waits for the sign-in instead of failing
            settings = f"env $(cat {self.env_file}) " if self.env_file else ""
            raise SignedOut(f"this user is not signed in to {self.SERVICE}, or the sign-in ran out: run `{settings}{shlex.join([str(self.tool), *self.SIGN_IN])}` "
                            "once in a terminal and follow it")
        if done.returncode:
            why = done.stderr.strip()[-400:]
            raise FAILURES.get(done.returncode, Unreadable)(f"{self.SERVICE}, `{' '.join(words)}`: {why}")
        try:
            answer = json.loads(done.stdout.strip().splitlines()[-1])
        except (ValueError, IndexError):
            raise Unreadable(f"{self.SERVICE}'s answer to `{words[0]}` is not readable: {done.stdout[-200:]!r}") from None
        return answer

    def _tool(self, *words: str) -> list[str]:
        """The service's own command with this user's settings. It reads them from their file: every user can list what stands in a command line."""
        settings = [sys.executable, str(Path(__file__).resolve()), self.env_file] if self.env_file else []
        return [*settings, str(self.tool), *words]


def main(argv: list[str]) -> None:
    env_file, *command = argv
    try:
        os.environ.update(read_env(env_file))
    except Refused as error:
        sys.exit(str(error))
    os.execvp(command[0], command)


if __name__ == "__main__":
    main(sys.argv[1:])
