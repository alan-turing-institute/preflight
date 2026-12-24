#!/usr/bin/env python3
"""What the worker of a machine that accepts no logins may do here, and nothing else (`outside/pull_worker.py`; `[outside.NAME]` of kind pull).

Its ssh key is tied to this program in `~/.ssh/authorized_keys` (`restrict,command="python3 .../outside_door.py NAME"`), so whatever the
key asks for comes here as `SSH_ORIGINAL_COMMAND`. The words, each on the folder of `outside/spool.py` only:

    look                    in: what the worker says of itself; out: the runs it is to have, and the checksum of the worker's text here
    worker                  out: that text
    get RUN                 out: the pack
    log RUN OFFSET SIZE     in: what was printed from there on; out: how much of it is here now
    put RUN FILE SIZE       in: a pack of results, or how the run ended
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shlex
import shutil
import sys
import time
from pathlib import Path
from typing import BinaryIO

sys.path.insert(0, str(Path(__file__).resolve().parent))

import fetch_record
import gpu_jobs
import machines
from outside import spool
from outside.ssh_machine import LOG_BYTES
from site_config import OutsideKind, SiteError

WORKER_TEXT = Path(__file__).resolve().parent / "outside" / "pull_worker.py"
CHUNK = 1 << 20
#: What stays free on this disk, whatever a machine sends.
KEEP_FREE = 5 * 10**9
#: A call may hang this long on the way. One that seems older comes from a clock that was put back.
LATE_S = 3600

KEY_FILE = Path("~/.ssh/authorized_keys")
#: The one line of an ssh public key file: its kind, the key, a remark.
WORKER_KEY = re.compile(r"ssh-ed25519 [A-Za-z0-9+/=]+( [\w.@-]+)?", re.ASCII)


class No(Exception):
    """Not one of the words, or not now."""


def _folder(base: Path, run: str) -> Path:
    if not spool.RUN.fullmatch(run) or not (base / run).is_dir():
        raise No(f"no run {run!r} here")
    return base / run


def _alive(base: Path) -> None:
    """A long copy is a sign of life as well."""
    (base / spool.WORKER).touch()


def _copy(source: BinaryIO, target: BinaryIO, base: Path, limit: float = math.inf) -> int:
    """How many bytes came; what is over `limit` is not written."""
    size, last = 0, time.monotonic()
    while piece := source.read(CHUNK):
        size += len(piece)
        if size > limit:
            break
        target.write(piece)
        if time.monotonic() - last > spool.SILENT_S / 4:
            _alive(base)
            last = time.monotonic()
    target.flush()
    return size


def _room(base: Path, size: int) -> None:
    if shutil.disk_usage(base).free < size + KEEP_FREE:
        raise No("the disk here is full")


def _in_pool(name: str) -> bool:
    """Whether the pool still has the machine: a connection may outlive its key's line."""
    there = machines.mine(gpu_jobs.load_site()).site.outside.get(name)
    return there is not None and there.kind is OutsideKind.PULL


def look(base: Path, said: bytes) -> dict[str, object]:
    base.mkdir(parents=True, exist_ok=True, mode=fetch_record.PRIVATE_DIR)
    told = json.loads(said)
    held, at = {str(name) for name in told["runs"]}, float(told["at"])
    if 0 < float((gpu_jobs.read_json(base / spool.WORKER) or {}).get("said_at", 0.0)) - at < LATE_S:
        raise No("a later call came before this one")  # it hung on the way, and what it says of the runs is old
    gpu_jobs.write_json(base / spool.WORKER, {"said_at": at, "root": str(told["root"]), "holds": str(told.get("holds", ""))})
    wanted = {}
    for folder in spool.runs(base):
        taken = folder / spool.TAKEN
        if folder.name in held:
            taken.exists() or taken.touch()
            (folder / spool.WORK).unlink(missing_ok=True)
        elif taken.exists() and not (folder / spool.OUTCOME).exists():
            gpu_jobs.write_json(folder / spool.OUTCOME, {"why": "the machine no longer has the run", "over": time.time()})
        pack, stop = folder / spool.WORK, folder / spool.STOP
        wanted[folder.name] = {"size": pack.stat().st_size if pack.exists() else 0, "stop": float(stop.read_text()) if stop.exists() else None,
                               "full": any(folder.glob("results-*.tar"))}  # nobody here has unpacked the last ones: no more until then
    return {"runs": wanted, "worker": hashlib.sha256(WORKER_TEXT.read_bytes()).hexdigest()}


def log(folder: Path, offset: int, size: int, source: BinaryIO, base: Path) -> int:
    if size > LOG_BYTES:
        raise No(f"a piece of a log has {LOG_BYTES} bytes at most")
    path, new = folder / spool.LOG, source.read(size + 1)
    if len(new) != size:
        raise No(f"{len(new)} bytes of {size} came")
    here = path.stat().st_size if path.exists() else 0
    if offset == here:
        _room(base, size)
        with path.open("ab") as target:
            target.write(new)
    return path.stat().st_size if path.exists() else 0


def put(folder: Path, name: str, size: int, source: BinaryIO, base: Path) -> None:
    if name != spool.OUTCOME and not spool.RESULTS.fullmatch(name):
        raise No(f"{name!r} is no file of a run")
    _room(base, size)
    beside = folder / f"{name}.part"
    with beside.open("wb") as target:
        came = _copy(source, target, base, size)
    if came != size:
        beside.unlink()
        raise No(f"{came} bytes of {size} came")
    beside.rename(folder / name)


def answer(base: Path, words: list[str], source: BinaryIO, target: BinaryIO) -> None:
    match words:
        case ["look"]:
            target.write(json.dumps(look(base, source.read(LOG_BYTES))).encode())
        case ["worker"]:
            target.write(WORKER_TEXT.read_bytes())
        case ["get", run]:
            with (_folder(base, run) / spool.WORK).open("rb") as pack:
                _copy(pack, target, base)
        case ["log", run, offset, size] if offset.isdecimal() and size.isdecimal():
            target.write(str(log(_folder(base, run), int(offset), int(size), source, base)).encode())
        case ["put", run, name, size] if size.isdecimal():
            put(_folder(base, run), name, int(size), source, base)
        case _:
            raise No("this key only serves the worker of a machine in the pool")


def let_in(name: str, key: str) -> None:
    """The line of `~/.ssh/authorized_keys` that ties the worker's key to the door, in place of an older one; `key` "": none any more."""
    path, door = KEY_FILE.expanduser(), f"{Path(__file__).resolve()} {name}"
    lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
    kept = [line for line in lines if f'{door}"' not in line and not (key and key.split()[1] in line.split())]  # sshd takes a key's first line
    if key:
        kept.append(f'restrict,command="{sys.executable} {door}" {key}')
    if kept == lines:
        return
    path.parent.mkdir(mode=fetch_record.PRIVATE_DIR, exist_ok=True)
    beside = path.with_name(f"{path.name}.gpujobs-new")
    with open(os.open(beside, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, fetch_record.PRIVATE_FILE), "w", encoding="utf-8") as handle:
        handle.write("".join(f"{line}\n" for line in kept))
    beside.replace(path.resolve())


def main(argv: list[str]) -> int:
    try:
        if not _in_pool(argv[1]):
            raise No(f"{argv[1]} is no longer in the pool")
        answer(spool.of(argv[1]), shlex.split(os.environ.get("SSH_ORIGINAL_COMMAND", "")), sys.stdin.buffer, sys.stdout.buffer)
    except (No, SiteError, OSError, ValueError, KeyError, TypeError) as error:
        print(f"[door] {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
