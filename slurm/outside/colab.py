"""Google Colab as a lender of machines: `colab_tool.py`, run with the Python of Google's own tool, asks and answers; the
work itself goes over ssh (`ssh_machine.py`) through that tool's tunnel."""

from __future__ import annotations

import os
import shlex
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import remote

from outside.own_tool import OwnTool
from outside.provider import Credit, Unreadable
from outside.ssh_machine import GPU_USE, SelfEnd, SshMachine

HELPER = Path(__file__).resolve().parent / "colab_tool.py"
#: Facts of a Colab machine: its login, and the folder with the room.
LOGIN, ROOT = "root", "/content"
UNIT = "units"
#: What `google.colab.runtime.unassign()` does (google/colab/runtime.py): a POST to an address that Colab's own processes have
#: in their environment, and an ssh session does not.
ADDRESS = "a=$(cat /proc/[0-9]*/environ 2>/dev/null | tr '\\0' '\\n' | sed -n 's/^TBE_RUNTIME_ADDR=//p' | head -n 1); [ -n \"$a\" ]"
UNASSIGN = f'{ADDRESS} && curl -fsS -m 20 -X POST "http://$a/unassign"'
#: Google's name for a machine with a processor only.
NO_ACCELERATOR = "NONE"


def _shared(name: str) -> list[str]:
    """One connection for all calls to a machine, on a socket of its own: ssh tells sockets apart by host name, never by
    the route, so two machines under one name would share a connection."""
    runtime = os.environ.get("XDG_RUNTIME_DIR")
    return remote.sharing(Path(runtime) / f"gpujobs-{name}") if runtime and Path(runtime).is_dir() else []


@dataclass(frozen=True)
class Colab(OwnTool):
    SERVICE, HELPER, INSTALL, SIGN_IN = "Colab", HELPER, "Google's google-colab-cli", ("usage",)

    site: str = ""  # what this user calls the account: two of theirs may have machines of one name
    open_timeout_s: float = 120.0
    copy_timeout_s: float = 3600.0
    results_while_running: bool = True
    goes_on_alone: bool = False
    parks: bool = False
    uncollected_s: float = 3600.0
    idle_stop_s: float = 900.0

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

    def bridge(self, name: str, *more: str) -> list[str]:
        """The command that carries ssh to the machine and back."""
        # `cmd` is the tool's mode that fails for a name it does not know; its default mode would open a new machine
        return self._tool("ssh", "--proxy-mode", "--colab-internal-mode", "cmd", "-s", name, *more)

    def _way(self, name: str) -> tuple[str, ...]:
        """ssh's options that lead there."""
        return "-o", f"ProxyCommand={shlex.join(self.bridge(name))}"

    def _machine(self, name: str, accelerator: str) -> SshMachine:
        ssh = ("ssh", "-F", "none", "-o", "BatchMode=yes", "-o", "LogLevel=ERROR", "-o", "ServerAliveInterval=15",
               "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null",  # a new key each time; Google's TLS names the machine
               *self._way(name))
        there = remote.There(f"{LOGIN}@{name}", (*ssh, *_shared(f"{name}-{self.site}")), f"{ROOT}/data")
        return SshMachine(name, accelerator, there, f"{ROOT}/work", self.call_timeout_s, self.copy_timeout_s,
                          SelfEnd(ADDRESS, UNASSIGN, self.uncollected_s, "" if accelerator == NO_ACCELERATOR else GPU_USE, self.idle_stop_s))

    def attach(self, name: str, accelerator: str) -> SshMachine | None:
        return self._machine(name, accelerator) if self._ask("find", name, accelerator) else None

    def open(self, name: str, accelerator: str) -> SshMachine:
        self._ask("open", name, accelerator, timeout=self.open_timeout_s)
        return self._machine(name, accelerator)

    def close(self, name: str, accelerator: str) -> None:
        self._ask("close", name, accelerator)
