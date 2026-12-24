"""Google Colab as a lender of machines: `colab_tool.py`, run with the Python of Google's own tool, asks and answers; the
work itself goes over ssh (`ssh_machine.py`) through that tool's tunnel."""

from __future__ import annotations

import json
import os
import shlex
import subprocess
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path

import remote

from outside.colab_tool import Exit
from outside.provider import Credit, NoMachine, NoPlace, Refused, Unreadable
from outside.ssh_machine import SelfEnd, SshMachine

HELPER = Path(__file__).resolve().parent / "colab_tool.py"
#: Facts of a Colab machine: its login, and the folder with the room.
LOGIN, ROOT = "root", "/content"
UNIT = "units"
#: What `google.colab.runtime.unassign()` does (google/colab/runtime.py): a POST to an address that Colab's own processes have
#: in their environment, and an ssh session does not.
ADDRESS = "a=$(cat /proc/[0-9]*/environ 2>/dev/null | tr '\\0' '\\n' | sed -n 's/^TBE_RUNTIME_ADDR=//p' | head -n 1); [ -n \"$a\" ]"
UNASSIGN = f'{ADDRESS} && curl -fsS -m 20 -X POST "http://$a/unassign"'
GPU_USE = "nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits"
#: Google's name for a machine with a processor only.
NO_ACCELERATOR = "NONE"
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


def _shared(name: str) -> list[str]:
    """One connection for all calls to a machine, on a socket of its own: ssh tells sockets apart by host name, never by
    the route, so two machines under one name would share a connection."""
    runtime = os.environ.get("XDG_RUNTIME_DIR")
    return remote.sharing(Path(runtime) / f"gpujobs-{name}") if runtime and Path(runtime).is_dir() else []


@dataclass(frozen=True)
class Colab:
    tool: Path  # the `colab` command
    python: Path  # the interpreter it runs with, which has its library
    env: Mapping[str, str] = field(default_factory=dict)
    call_timeout_s: float = 60.0
    open_timeout_s: float = 120.0
    copy_timeout_s: float = 3600.0
    run: Callable[..., subprocess.CompletedProcess] = subprocess.run
    results_while_running: bool = True
    uncollected_s: float = 3600.0
    idle_stop_s: float = 900.0

    @classmethod
    def of(cls, tool: str, env_file: str, **limits: float) -> Colab:
        """From the site file's `tool` and `env_file`. The tool's first line names its interpreter."""
        path = Path(tool).expanduser()
        try:
            with path.open(encoding="utf-8", errors="replace") as handle:
                first = handle.readline().strip()
        except OSError as error:
            raise Refused(f"{tool} cannot be read ({error.strerror}): install Google's google-colab-cli for this user") from None
        python = Path(first.removeprefix("#!").strip())
        if not first.startswith("#!") or not python.is_absolute():
            raise Refused(f"{tool} does not start with the path of its Python, so its library cannot be found")
        return cls(path, python, read_env(env_file), **limits)

    def _ask(self, *words: str, timeout: float | None = None) -> dict[str, object]:
        """The helper's answer. In a session of its own: a signal to the job must not cut an opening short."""
        try:
            done = self.run([str(self.python), str(HELPER), *words], capture_output=True, text=True, check=False, stdin=subprocess.DEVNULL,
                            timeout=timeout or self.call_timeout_s, env={**os.environ, **self.env}, start_new_session=True)
        except subprocess.TimeoutExpired:
            raise Unreadable(f"Colab did not answer `{words[0]}` in time") from None
        if done.returncode == Exit.SIGN_IN:  # not `Refused`: a job already there waits for the sign-in instead of failing
            raise Unreadable(f"this user is not signed in to Colab, or the sign-in ran out: run `{shlex.join(self._tool('usage'))}` "
                             "once in a terminal and follow it")
        if done.returncode:
            why = done.stderr.strip()[-400:]
            raise FAILURES.get(done.returncode, Unreadable)(f"Colab, `{' '.join(words)}`: {why}")
        try:
            answer = json.loads(done.stdout.strip().splitlines()[-1])
        except (ValueError, IndexError):
            raise Unreadable(f"Colab's answer to `{words[0]}` is not readable: {done.stdout[-200:]!r}") from None
        return answer

    def _tool(self, *words: str) -> list[str]:
        """Google's own command with this user's settings."""
        return ["env", *(f"{key}={value}" for key, value in self.env.items()), str(self.tool), *words]

    def credit(self) -> Credit:
        answer = self._ask("credit")
        try:
            return Credit(float(answer["left"]), UNIT, int(answer["open"]), float(answer["rate"]))
        except (KeyError, TypeError, ValueError):
            raise Unreadable(f"Colab's balance is not readable: {answer}") from None

    def offered(self) -> frozenset[str] | None:
        kinds = self._ask("offered").get("offered")
        return None if kinds is None else frozenset(map(str, kinds))

    def names(self, ours: Iterable[str] = ()) -> list[str]:
        return [str(name) for name in self._ask("names", *ours).values()]

    def _machine(self, name: str, accelerator: str) -> SshMachine:
        # `cmd` is the tool's mode that fails for a name it does not know; its default mode would open a new machine
        proxy = shlex.join(self._tool("ssh", "--proxy-mode", "--colab-internal-mode", "cmd", "-s", name))
        ssh = ("ssh", "-F", "none", "-o", "BatchMode=yes", "-o", "LogLevel=ERROR", "-o", "ServerAliveInterval=15",
               "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null",  # a new key each time; Google's TLS names the machine
               "-o", f"ProxyCommand={proxy}")
        there = remote.There(f"{LOGIN}@{name}", (*ssh, *_shared(name)), f"{ROOT}/data")
        return SshMachine(name, accelerator, there, f"{ROOT}/work", self.call_timeout_s, self.copy_timeout_s,
                          SelfEnd(ADDRESS, UNASSIGN, self.uncollected_s, "" if accelerator == NO_ACCELERATOR else GPU_USE, self.idle_stop_s))

    def attach(self, name: str, accelerator: str) -> SshMachine | None:
        return self._machine(name, accelerator) if self._ask("find", name, accelerator) else None

    def open(self, name: str, accelerator: str) -> SshMachine:
        self._ask("open", name, accelerator, timeout=self.open_timeout_s)
        return self._machine(name, accelerator)

    def close(self, name: str, accelerator: str) -> None:
        self._ask("close", name, accelerator)
