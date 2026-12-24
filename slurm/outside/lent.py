"""An account lent by somebody else as a lender of machines: the service's own class (`colab.py`), whose every question goes to the owner's
lending service instead of a tool with a sign-in. Nothing of the account is on this side."""

from __future__ import annotations

import shlex
import subprocess
import sys
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

import fetch_record
import gpu_jobs

from outside import borrowed, files
from outside.colab import Colab
from outside.provider import Credit, Refused, Work

#: What comes on top of the time a question may take at the service itself.
TRAVEL_S = 30.0
#: The words that wait for an opening of the same machine, and how many questions of the owner's side to the service may come before the answer:
#: another of their account's users may hold the book meanwhile, the credit is asked before and after, and a machine nobody waits for is closed.
WAITS, ASKS = frozenset({"open", "close"}), 5
#: This user's own key for the machines of one lent account, beside the submissions to it.
KEY = "way"


@dataclass(frozen=True)
class Loan:
    """Whose account it is, and the work it is asked for (None: only looking)."""

    owner: str
    machine: str
    work: Work | None = None

    @property
    def name(self) -> str:
        return f"{self.machine}{borrowed.AT}{self.owner}"

    def key(self) -> Path:
        """Made at its first use. The owner's side lets it into the machines opened for this user, and nowhere else."""
        path = files.site_dir(self.name) / KEY
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True, mode=fetch_record.PRIVATE_DIR)
            done = subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-C", KEY, "-f", str(path)], stdin=subprocess.DEVNULL, capture_output=True,
                                  text=True, check=False)
            if done.returncode and not path.exists():
                raise Refused(f"no ssh key could be made at {path}: {done.stderr.strip()}")
        return path


@dataclass(frozen=True)
class LentColab(Colab):
    loan: Loan = field(kw_only=True)

    def _ask(self, *words: str, timeout: float | None = None) -> dict[str, object]:
        """The helper's words, answered by the owner's side."""
        limit = self.open_timeout_s + ASKS * self.call_timeout_s if words[0] in WAITS else timeout or self.call_timeout_s
        cap = {"cap": self.loan.work.spend} if self.loan.work else {}
        return borrowed.ask(self.loan.owner, self.loan.machine, *words, timeout=limit + TRAVEL_S, **cap)

    def credit(self) -> Credit:
        """What this user may still use, by the loan and by the account."""
        return gpu_jobs.typed(Credit(**self._ask("credit")))

    def names(self, ours: Iterable[str] = ()) -> list[str]:
        return [str(name) for name in self._ask("names")["names"]]

    def _way(self, name: str) -> tuple[str, ...]:
        key = self.loan.key()
        proxy = shlex.join([sys.executable, borrowed.__file__, "way", self.loan.owner, self.loan.machine, name, f"{key}.pub"])
        return ("-o", "IdentitiesOnly=yes", "-i", str(key), "-o", "ProxyUseFdpass=yes", "-o", f"ProxyCommand={proxy}")
