"""Runs ON a lent machine: copies aside those of the command's newest files that are whole, so that one it rewrites all the
time comes home as well (`ssh_machine.py` hands it to `python3 -`, in the folder of the results). Standard library only, one file.

    python3 - NAMES ASIDE     # NAMES: a file with the names, each ended by a zero byte; prints those copied into ASIDE likewise

A copy is whole when no process had the file open for writing, and the file had not changed once it was copied: what a program
closed, or put in place by a rename, is as it meant it to be. The others are left for the next time.
"""

from __future__ import annotations

import contextlib
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import BinaryIO

#: Files held open at once: well under the 1024 a process may usually have.
BATCH = 200
PROCESSES = "[0-9]*"  # their folders in /proc
WRITES = ("w", "u")  # lsof's words for open for writing, and for both


def stamp(at: os.stat_result) -> tuple[int, ...]:
    return at.st_dev, at.st_ino, at.st_size, at.st_mtime_ns


def told_by_lsof(names: list[str]) -> set[tuple[int, ...]]:
    """The same for these files, as `lsof` says, where there is no /proc (macOS). Its lines are one field each: `a` how a file is open,
    then `n` which (lsof(8), OUTPUT FOR OTHER PROGRAMS)."""
    done = subprocess.run(["lsof", "-F", "an", "--", *names], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL, check=False)
    found, how = set(), ""
    for line in os.fsdecode(done.stdout).splitlines():
        how = line[1:] if line[:1] == "a" else how
        if line[:1] == "n" and how in WRITES:
            with contextlib.suppress(OSError):
                found.add(stamp(os.stat(line[1:]))[:2])
    return found


def being_written(names: list[str]) -> set[tuple[int, ...]]:
    """The files (device, inode) that a process has open for writing (proc(5), `fdinfo`): all there are, or those of `names`."""
    if not Path("/proc/self/fdinfo").is_dir():
        return told_by_lsof([os.path.abspath(name) for name in names])
    found = set()
    for info in Path("/proc").glob(f"{PROCESSES}/fdinfo/*"):
        try:
            flags = next(line.split()[1] for line in info.read_text().splitlines() if line.startswith("flags:"))
            if int(flags, 8) & os.O_ACCMODE:
                found.add(stamp(os.stat(info.parent.parent / "fd" / info.name))[:2])
        except (OSError, StopIteration):
            continue  # it ended meanwhile, or is not ours
    return found


def copy(source: BinaryIO, before: tuple[int, ...], target: Path) -> bool:
    """Whether a copy was made of the file as `before` describes it. It takes at most half of the room that is left."""
    target.parent.mkdir(parents=True, exist_ok=True)
    with contextlib.suppress(OSError):  # no room, after all
        if 2 * before[2] <= shutil.disk_usage(target.parent).free:
            with target.open("wb") as made:
                shutil.copyfileobj(source, made)
            if stamp(at := os.fstat(source.fileno())) == before:
                os.utime(target, ns=(at.st_atime_ns, at.st_mtime_ns))
                return True
    target.unlink(missing_ok=True)
    return False


def whole(names: list[str], aside: Path) -> list[str]:
    """The names of those copied into `aside`. A file is held open from the look at it to its copy, so one replaced meanwhile
    is copied as it was; who writes is asked in between, so a file nobody had open then is one that was closed."""
    done: list[str] = []
    for start in range(0, len(names), BATCH):
        with contextlib.ExitStack() as files:
            opened = {}
            for name in names[start:start + BATCH]:
                with contextlib.suppress(OSError):  # gone meanwhile
                    opened[name] = files.enter_context(open(name, "rb"))
            before = {name: stamp(os.fstat(file.fileno())) for name, file in opened.items()}
            busy = being_written(list(opened))
            done += [name for name, file in opened.items() if before[name][:2] not in busy and copy(file, before[name], aside / name)]
    return done


if __name__ == "__main__":
    listed, folder = os.fsdecode(Path(sys.argv[1]).read_bytes()).split("\0"), Path(sys.argv[2])
    shutil.rmtree(folder, ignore_errors=True)  # what the last time left
    sys.stdout.buffer.write(b"".join(os.fsencode(name) + b"\0" for name in whole([name for name in listed if name], folder)))
