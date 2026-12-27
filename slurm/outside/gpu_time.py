"""Runs ON a machine that fetches its own work, beside `pull_run.py`: how long the processes of a command have kept the GPU busy.
Standard library only, Python 3.9 or newer, macOS or Linux.

    python3 gpu_time.py PID        the figure for the process group of PID

Nothing here needs root. A machine that does not tell gives None, which is never the same as 0: a job is stopped on a figure that stands
still, not on one that is missing.

Linux, Intel (i915 and xe): the lines of the kernel's "DRM client usage stats" (Documentation/gpu/drm-usage-stats.rst) in
`/proc/PID/fdinfo`, counted once for each client. xe counts cycles, not ns: its sum rises with use all the same, but is not seconds.
macOS on Apple silicon: the `accumulatedGPUTime` (ns) of the `AGXDeviceUserClient` entries `ioreg` lists. Apple documents neither, so
a form this does not know is one that does not tell.
"""

from __future__ import annotations

import os
import plistlib
import re
import subprocess
import sys
from pathlib import Path

PROC, DRM = Path("/proc"), Path("/sys/class/drm")
#: The kernel drivers whose clients say what they used.
TELLING = ("i915", "xe")
#: By its own path: a service's PATH may not have it.
IOREG = ("/usr/sbin/ioreg", "-r", "-c", "AGXDeviceUserClient", "-a")
LIST_S = 10
CREATOR = re.compile(r"pid (\d+),")
USED, USAGE = "accumulatedGPUTime", "AppUsage"
NS = 1e-9


def members(group: int) -> set[int]:
    """The processes of a command: its group, and what they started in groups of their own, as some launchers of workers do."""
    listed = subprocess.run(["ps", "-A", "-o", "pid=,ppid=,pgid="], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL, timeout=LIST_S, check=False)
    if listed.returncode:
        raise OSError("the processes of this machine cannot be listed")
    rows = [tuple(map(int, line.split())) for line in listed.stdout.decode().splitlines()]
    found, more = set(), {pid for pid, _, leads in rows if leads == group}
    while more:
        found |= more
        more = {pid for pid, parent, _ in rows if parent in found} - found
    return found


def _ended(process: Path) -> bool:
    try:
        return (process / "stat").read_text(errors="replace").rpartition(")")[2].split()[0] == "Z"
    except (OSError, IndexError):
        return True


def _clients(process: Path) -> list[dict[str, str]]:
    """What the kernel says of each file this process holds on a graphics device."""
    found = []
    for held in os.listdir(process / "fd"):
        try:
            if not os.readlink(process / "fd" / held).startswith("/dev/dri/"):
                continue
            lines = (process / "fdinfo" / held).read_text(errors="replace").splitlines()
        except FileNotFoundError:  # closed meanwhile
            continue
        found.append({key: value.strip() for key, _, value in (line.partition(":") for line in lines)})
    return found


def linux(group: int, proc: Path = PROC, drm: Path = DRM) -> float | None:
    used: dict[tuple[str, str], int] = {}
    held = False
    for process in (proc / str(pid) for pid in members(group)):
        try:
            clients = _clients(process)
        except (FileNotFoundError, ProcessLookupError):
            continue
        except OSError:
            if _ended(process):
                continue
            return None  # what it holds cannot be seen
        for client in clients:
            held = True
            counts = [value.split()[0] for key, value in client.items()
                      if value and (key.startswith("drm-cycles-") or (key.startswith("drm-engine-") and not key.startswith("drm-engine-capacity-")))]
            if counts and all(count.isdigit() for count in counts):
                used[client.get("drm-pdev", ""), client.get("drm-client-id", "")] = sum(map(int, counts))
    if used:
        return sum(used.values()) * NS
    # no graphics device open: nothing used, on a machine whose GPU would have said so
    told = not held and any(Path(os.path.realpath(driver)).name in TELLING for driver in drm.glob("card*/device/driver"))
    return 0.0 if told else None


def _entries(node: object) -> list[dict]:
    """Every entry at any depth that says which process made it."""
    if isinstance(node, dict):
        inner = [found for value in node.values() for found in _entries(value)]
        return [node, *inner] if isinstance(node.get("IOUserClientCreator"), str) else inner
    return [found for value in node for found in _entries(value)] if isinstance(node, list) else []


def apple(group: int, listed: bytes) -> float | None:
    """`listed`: what `ioreg -a` printed. The times stand on an entry itself, or on each part of its `AppUsage`."""
    try:
        entries = _entries(plistlib.loads(listed))
    except Exception:  # noqa: BLE001  plistlib raises whatever its parser does, and none of it may end the job's watcher
        return None
    total, known, ours = 0, False, members(group)
    for entry in entries:
        usage = entry.get(USAGE)
        parts = [part for part in usage if isinstance(part, dict)] if isinstance(usage, list) else []
        times = [part[USED] for part in parts if isinstance(part.get(USED), int)] or [t for t in (entry.get(USED),) if isinstance(t, int)]
        known = known or bool(times)
        made_by = CREATOR.match(entry["IOUserClientCreator"])
        if made_by and int(made_by[1]) in ours:
            if usage and not times:
                return None
            total += sum(times)
    return total * NS if known else None


def used(group: int) -> float | None:
    """Seconds of GPU time, summed over the processes of this command that still run (`members`); None: this machine does not tell."""
    try:
        if sys.platform != "darwin":
            return linux(group)
        done = subprocess.run(IOREG, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL, timeout=LIST_S, check=False)
        return None if done.returncode else apple(group, done.stdout)
    except (OSError, ValueError, subprocess.TimeoutExpired):  # nothing here may end the job's watcher
        return None


if __name__ == "__main__":
    figure = used(os.getpgid(int(sys.argv[1])))
    print("this machine does not tell" if figure is None else f"{figure:.3f} s of GPU time")
