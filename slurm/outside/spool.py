"""The folder through which a machine that accepts no logins gets its work and brings its results (`kind = "pull"`).

`<user state>/gpujobs/outside/<site>/spool/` belongs to the user whose machine it is. `worker.json` is what the machine's worker said when it
last called; each run has a folder:

    work.bin        the pack (`packed.pack`), until the machine has it
    taken           the machine has it
    stop            the seconds the command gets to end; the machine is to stop it
    log             what it printed, as far as it has come
    results-*.tar   packs of results not yet unpacked: named after the round and the result folder
    outcome.json    how it ended, written last

The driver writes the first and `stop`, `outside_door.py` the others, on the machine's word.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from pathlib import Path

from outside import files

WORK, TAKEN, STOP, LOG, OUTCOME, WORKER = "work.bin", "taken", "stop", "log", "outcome.json", "worker.json"
#: The names the driver gives its machines, and the files a machine may send beside its log.
RUN = re.compile(r"gj-\d+-\d+", re.ASCII)
RESULTS = re.compile(r"results-(\d+)-(\d+)\.tar", re.ASCII)
#: The worker calls every half minute at least: one silent for this long is asleep, off, or off the network.
SILENT_S = 180


@dataclass(frozen=True)
class Worker:
    """What the machine's worker said of itself, and when."""

    at: float
    root: str  # its folder for runs there, absolute
    holds: str = ""  # why it does no work now ("it runs on its battery"), "" when it does


def of(site: str) -> Path:
    return files.site_dir(site) / "spool"


def worker(spool: Path) -> Worker | None:
    """None when it has never called."""
    path = spool / WORKER
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return Worker(path.stat().st_mtime, str(raw["root"]), str(raw.get("holds", "")))
    except (OSError, ValueError, KeyError, TypeError):
        return None


def away(spool: Path, now: float) -> str:
    """Why the machine does no work now, "" when it does."""
    seen = worker(spool)
    if seen is None:
        return "its worker has never called"
    if now - seen.at > SILENT_S:
        return f"asleep, off or off the network since {time.strftime('%d %b %H:%M', time.localtime(seen.at))}"
    return seen.holds


def runs(spool: Path) -> list[Path]:
    """The folder of each run, the oldest first."""
    return sorted((path for path in spool.iterdir() if RUN.fullmatch(path.name)), key=lambda path: path.stat().st_ctime) if spool.is_dir() else []
