"""Runs ON Kaggle, as the run itself (`kaggle.py` sends this text with a last line that calls `main`). Standard library only, one file.

It unpacks the work, sets it up, and runs the command under its time limit, with `warden.py` beside it for a GPU left unused. All that is
printed goes to the run's own log, which can be read while it runs. Files come back only at the end, and only from `OUT`:

    results-N.tar    what the command wrote into the N-th result folder: plain files, never what was sent there
    outcome.json     how it went (`Outcome`), written last: without it the run was cut off
"""

from __future__ import annotations

import contextlib
import json
import os
import signal
import stat
import subprocess
import sys
import tarfile
import threading
import time
from pathlib import Path

#: Where Kaggle puts the files of a dataset (somewhere below), and the only folder whose files it keeps.
INPUT, OUT = Path("/kaggle/input"), Path("/kaggle/working")
#: Here is the room: OUT holds 20 GB, the disk of /tmp much more (measured 24 December 2026).
ROOT = Path("/tmp/gpujobs")
PACK, OUTCOME = "work.bin", "outcome.json"
#: Below ROOT: the project, data from outside it, our own tools, and what `warden.py` reads and writes.
PROJECT, DATA, TOOLS, STATE = "project", "data", "tools", "run"
#: The first line of the log; the time follows.
BEGAN = "[there] began "
#: The end of what a failed step printed, for the refusal.
TAIL = 800
#: File times are a clock tick apart at least (4 ms): what is written after this pause has another one than what was sent.
TICK_S = 0.05
CHUNK, GB = 65536, 10**9
#: A process the command left behind may still be saving, or keep the log open for ever: it gets this long.
LINGER_S = 30
#: What `timeout` ends with when the time was up: the command stopped at SIGTERM, or needed SIGKILL (timeout(1)).
STOPPED_BY_TIME = (124, 137)


#: The note in a pack whose one entry is the result itself: the command made a file of the name that was given for a folder.
ITSELF = "gpujobs.itself"


class CannotRun(Exception):
    """The work cannot be run here; the message names why."""


def say(line: str) -> None:
    print(line, flush=True)


def shown(argv: list[str], cwd: Path, started=lambda pid: None) -> tuple[int, bytes]:
    """Run it, under `timeout`, with its output in the log; its code, and the end of what it printed."""
    tail = [b""]
    process = subprocess.Popen(argv, cwd=cwd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    started(process.pid)

    def copy() -> None:
        while piece := os.read(process.stdout.fileno(), CHUNK):
            sys.stdout.buffer.write(piece)
            sys.stdout.buffer.flush()
            tail[0] = (tail[0] + piece)[-TAIL:]

    copier = threading.Thread(target=copy, daemon=True)
    copier.start()
    code = process.wait()
    copier.join(LINGER_S)
    with contextlib.suppress(ProcessLookupError):
        os.killpg(process.pid, signal.SIGKILL)  # `timeout` leads a group of its own (timeout(1))
    return code, tail[0]


def unpack() -> None:
    found = next(INPUT.rglob(PACK), None)
    if found is None:
        raise CannotRun(f"the dataset with the work is not there: no {PACK} below {INPUT}")
    ROOT.mkdir(parents=True, exist_ok=True)
    with tarfile.open(found) as pack:
        pack.extractall(ROOT, filter="tar")


def limited(limit_s: float, grace_s: int, argv: list[str]) -> list[str]:
    return ["timeout", f"--kill-after={grace_s}", f"{max(int(limit_s), 1)}", *argv]


def files(folder: Path) -> dict[Path, int]:
    """The plain files of a result folder, each with its change time, which no program can set. The result may be one file of that name."""
    found = {}
    for path in (folder, *sorted(folder.rglob("*"))) if folder.exists() else ():
        with contextlib.suppress(FileNotFoundError):  # the command renamed or deleted it meanwhile
            at = path.lstat()
            if stat.S_ISREG(at.st_mode):
                found[path] = at.st_ctime_ns
    return found


def changed(folder: Path, before: dict[Path, int]) -> list[Path]:
    """What the command wrote into a result folder: files that were not there before under that name, or have changed since."""
    return [path for path, at in files(folder).items() if before.get(path) != at]


def save(folder: Path, names: list[Path], target: Path) -> int:
    """Pack these files of a folder. How many bytes the pack has, 0 when there is nothing."""
    if not names:
        return 0
    beside, itself = target.with_suffix(".part"), names == [folder]
    try:
        # `dereference`: a second name of a file is packed as a file, not as a link
        with tarfile.open(beside, "w", dereference=True, format=tarfile.PAX_FORMAT, pax_headers={ITSELF: "yes"} if itself else None) as pack:
            for path in names:
                pack.add(path, folder.name if itself else path.relative_to(folder), recursive=False)
    except OSError:
        beside.unlink(missing_ok=True)
        raise
    beside.rename(target)
    return target.stat().st_size


def run(plan: dict, began: float) -> dict[str, object]:
    unpack()
    project, state = ROOT / PROJECT, ROOT / STATE
    inside = project / plan["workdir"]
    for folder in (inside, state):
        folder.mkdir(parents=True, exist_ok=True)

    def left() -> float:
        return plan["limit_s"] - (time.time() - began)

    for what, line, where in plan["steps"]:  # shell lines that must succeed first
        code, tail = shown(limited(left(), plan["grace_s"], ["sh", "-c", line]), project / where)
        if code:
            raise CannotRun(f"{what} failed (exit {code}): {tail.decode(errors='replace').strip()}")
    if left() < 1:
        raise CannotRun("the set-up took all the time this job had there")
    before = [files(project / folder) for folder in plan["results"]]
    (state / "started").touch()
    time.sleep(TICK_S)
    warden = None
    if plan["warden"]["idle_s"]:
        (state / "warden.json").write_text(json.dumps(plan["warden"]))
        warden = subprocess.Popen([sys.executable, str(ROOT / TOOLS / "warden.py"), str(state / "warden.json")], stdin=subprocess.DEVNULL)
    code, _ = shown(limited(left(), plan["grace_s"], plan["command"]), inside, lambda pid: (state / "pid").write_text(str(pid)))
    left_then = left()
    if warden:
        warden.kill()
    idle = (state / "idle").exists()
    outcome = {"exit": code, "idle": idle, "time_up": code in STOPPED_BY_TIME and left_then <= 1, "sizes": []}
    for number, folder in enumerate(plan["results"]):
        try:
            outcome["sizes"].append(save(project / folder, changed(project / folder, before[number]), OUT / f"results-{number}.tar"))
        except OSError as error:  # the others are saved all the same
            outcome["sizes"].append(0)
            size = sum(path.stat().st_size for path in files(project / folder)) / GB
            outcome["refused"] = f"the command ended with {code}, but its results in {folder} ({size:.1f} GB) could not be saved there: {error}"
            say(f"[there] {outcome['refused']}")
    return outcome


def main(plan: dict) -> None:
    began = time.time()
    say(f"{BEGAN}{began:.3f}")
    try:
        outcome = run(plan, began)
    except (CannotRun, OSError, tarfile.TarError) as error:  # a full OUT, for example
        outcome = {"refused": str(error) or type(error).__name__}
        say(f"[there] {outcome['refused']}")
    beside = OUT / f"{OUTCOME}.part"
    beside.write_text(json.dumps({**outcome, "began": began, "over": time.time()}))
    beside.rename(OUT / OUTCOME)
