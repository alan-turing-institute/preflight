"""One file to another machine and back through a bucket (`bucket.py`), in pieces, one at a time. The commands go over the
caller's own way to the machine (`call`, as `SshMachine._call`); the machine gets a signed link for one piece, on its standard
input, and no key. Standard library only.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import shlex
import sys
import uuid
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path

from outside.bucket import BLOCK, GB, PUT_HEADERS, TRIES, Bucket, NoRoom
from outside.provider import NotCopied, Refused, Unreachable

#: `call(line, stdin=..., timeout=...)`: the output of one shell line there; `Refused` when the line failed, so it has ended.
Call = Callable[..., bytes]
THERE = Path(__file__).resolve().parent / "crossing_there.py"
#: How long `NoRoom` is waited for unless the caller says, and how often it is tried meanwhile.
WAIT_S = 900.0
RETRY_S = 30.0
#: The call outlives the script's own time limit by this much, so that the script ends first.
CALL_SPARE_S = 60


@dataclass
class _Piece:
    key: str
    offset: int
    size: int
    #: False while a call that holds its upload link has not said that it ended.
    settled: bool = True


def _there(bucket: Bucket, call: Call, python: str, **orders: object) -> dict[str, object]:
    """Run `crossing_there.py` there. The orders go on standard input: the login may be shared, and a link must not stand in
    a list of processes."""
    within = bucket.storage.link_s
    line = f"{shlex.quote(python)} -c {shlex.quote(THERE.read_text(encoding='utf-8'))}"
    out = call(line, stdin=json.dumps({**orders, "tries": TRIES, "within_s": within}).encode(), timeout=within + CALL_SPARE_S)
    try:
        answer = json.loads(out.decode().strip().splitlines()[-1])
        failed = answer.get("error")
    except (ValueError, IndexError, AttributeError):
        raise NotCopied(f"`{python}` there did not answer as expected: name a Python 3.9 or newer with `python=`") from None
    if failed:
        raise NotCopied(f"{orders.get('path')} there: {failed}")
    return answer


def _sizes(bucket: Bucket, total: int) -> Iterator[tuple[int, int]]:
    most = int(bucket.storage.piece_max_gb * GB)
    return ((offset, min(most, total - offset)) for offset in range(0, total, most))


@contextlib.contextmanager
def _room(bucket: Bucket, offset: int, size: int, wait_s: float, label: str = "") -> Iterator[_Piece]:
    """A reserved piece, dropped on every way out. Another job's piece leaves soon, so `NoRoom` is waited for."""
    piece = _Piece(f"{label}{uuid.uuid4().hex}", offset, size)
    until = bucket.clock() + wait_s
    while True:
        try:
            bucket.reserve(piece.key, size)
            break
        except NoRoom:
            if bucket.clock() + RETRY_S > until:
                raise
            bucket.sleep(RETRY_S)
    failed = True
    try:
        yield piece
        failed = False
    finally:
        try:
            bucket.drop(piece.key, free=piece.settled)
        except (Refused, Unreachable) as error:
            if not failed:
                raise
            print(f"[storage] a piece was left in the bucket, which deletes it itself: {error}", file=sys.stderr)


def _file_digest(path: Path) -> str:
    found = hashlib.sha256()
    with path.open("rb") as handle:
        while data := handle.read(BLOCK):
            found.update(data)
    return found.hexdigest()


def send(bucket: Bucket, call: Call, here: Path, there: str, *, python: str = "python3", wait_s: float = WAIT_S, label: str = "") -> None:
    """Copy the file `here` to `there`; it stands under its name there only once its content is proven. The pieces' keys start with `label`,
    so that what one user of the bucket left can be found."""
    total, whole = here.stat().st_size, _file_digest(here)
    for offset, size in _sizes(bucket, total):
        with _room(bucket, offset, size, wait_s, label) as piece:
            digest = bucket.put(piece.key, here, offset, size)
            url = bucket.link(piece.key, "GET", size, uses=TRIES)
            _there(bucket, call, python, do="fetch", path=there, url=url, offset=offset, size=size, sha256=digest)
    _there(bucket, call, python, do="finish", path=there, size=total, sha256=whole)


def bring(bucket: Bucket, call: Call, there: str, here: Path, *, python: str = "python3", wait_s: float = WAIT_S, label: str = "") -> None:
    """Copy the file `there` to `here`; `NotCopied` when it changed meanwhile."""
    told = _there(bucket, call, python, do="describe", path=there, piece=int(bucket.storage.piece_max_gb * GB))
    total, whole, digests = told["size"], told["sha256"], told["pieces"]
    part = here.with_name(here.name + ".part")
    part.unlink(missing_ok=True)
    try:
        os.close(os.open(part, os.O_WRONLY | os.O_CREAT, 0o666))
        for (offset, size), digest in zip(_sizes(bucket, total), digests, strict=True):
            with _room(bucket, offset, size, wait_s, label) as piece:
                url = bucket.link(piece.key, "PUT", size, uses=TRIES)
                piece.settled = False
                try:
                    _there(bucket, call, python, do="put", path=there, url=url, offset=offset, size=size, headers=dict(PUT_HEADERS))
                except (Refused, NotCopied):  # the line, or the script, ended and said so
                    piece.settled = True
                    raise
                piece.settled = True
                bucket.take(piece.key, part, offset, size, digest)
        if part.stat().st_size != total or _file_digest(part) != whole:
            raise NotCopied(f"{there} changed there while it was copied: copy it again once nothing writes it")
        part.replace(here)
    finally:
        part.unlink(missing_ok=True)
