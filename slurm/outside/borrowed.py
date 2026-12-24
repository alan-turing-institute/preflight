#!/usr/bin/env python3
"""Asking the side of somebody who lends this user a machine: one request a connection, over the Unix socket of their lending service
(`lending.py`), whose other end the kernel names.

    borrowed.py way OWNER MACHINE RUN KEY        # an ssh ProxyCommand with ProxyUseFdpass: the way into a machine opened there for this user

A request is one line of JSON, `{"machine", "words", ...}`; so is the answer. `loans` lists what is lent to this
user; its last answer is kept for a while, so a page or a command need not wait for the other side each time.
"""

from __future__ import annotations

import dataclasses
import json
import os
import pwd
import socket
import struct
import sys
import time
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import fetch_record
import gpu_jobs
import site_config

from outside.provider import UNIT, NoMachine, NoPlace, Refused, Unreadable

#: One socket a lender, named after them. Made by the installer, for everyone to put theirs in; who listens there is checked at each call.
SOCKETS = site_config.LEND_SOCKETS
#: The accounts that can be lent. Kaggle's cannot: each run there holds a token with which it can do all its account can (tried 24 December 2026).
KINDS = frozenset({site_config.OutsideKind.COLAB})
#: Keys of a table that name something of this user's to run or to read.
COMMANDS = frozenset({"tool", "env_file", "torch_python"})
#: Between a machine's name and its owner's, in what the borrower calls it.
AT = "@"
LINE_BYTES = 256 * 1024
#: How long a list may be used again, how long its asking may take, and how old the last one may be when nobody answers.
FRESH_S, LIST_S, KEPT_S = 60.0, 3.0, 86400.0
#: How long the way into a machine may take to be opened.
WAY_S = 60.0
#: Below the user's state folder: the last list of each lender.
KEPT = Path("gpujobs") / "borrowed"


#: Below the user's state folder: the account books and the submissions, by site.
STORE = Path("gpujobs") / "outside"


def owner_of(file: str) -> str:
    """Whose lending service a machine stands behind, by the file its table came from; "" for a file of one's own."""
    path = Path(file)
    return path.name if file and path.parent == SOCKETS else ""


class Failed(StrEnum):
    """How an answer says that it cannot be done, and what the caller hears."""

    NO_PLACE = "no place"
    NO_MACHINE = "no machine"
    REFUSED = "refused"
    UNREADABLE = "unreadable"


RAISES = {Failed.NO_PLACE: NoPlace, Failed.NO_MACHINE: NoMachine, Failed.REFUSED: Refused, Failed.UNREADABLE: Unreadable}


def peer(connection: socket.socket) -> int:
    """The uid at the other end, as the kernel gives it: of whoever connected, or of whoever made the socket listen."""
    return struct.unpack("3i", connection.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, struct.calcsize("3i")))[1]


def connect(owner: str, timeout: float) -> socket.socket:
    """A connection to the lending service of `owner`, and of nobody else."""
    try:
        uid = pwd.getpwnam(owner).pw_uid
        connection = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        connection.settimeout(timeout)
        connection.connect(str(SOCKETS / owner))
    except (KeyError, OSError) as error:
        raise Unreadable(f"the lending service of {owner} does not answer ({error})") from None
    if peer(connection) != uid:
        connection.close()
        raise Unreadable(f"{SOCKETS / owner} is not {owner}'s: somebody else listens there. Tell an admin")
    return connection


def line_of(connection: socket.socket, limit: int = LINE_BYTES, within_s: float | None = None) -> bytes:
    """One line, byte by byte: what follows it belongs to ssh. All of it within that time, when one is given."""
    found, until = bytearray(), None if within_s is None else time.monotonic() + within_s
    while not found.endswith(b"\n"):
        if until is not None:
            if (left := until - time.monotonic()) <= 0:
                raise Unreadable("the line did not come in time")
            connection.settimeout(left)
        piece = connection.recv(1)
        if not piece or len(found) >= limit:
            raise Unreadable("the other side broke off" if not piece else "too long a line")
        found += piece
    return bytes(found)


def send(connection: socket.socket, line: Mapping[str, object]) -> None:
    connection.sendall(json.dumps(line).encode() + b"\n")


def _clean(said: object) -> object:
    """With every text safe for a terminal: whoever lends writes what they like."""
    if isinstance(said, str):
        return gpu_jobs.printable(said)
    if isinstance(said, dict):
        # but the line that tests a machine there, which nobody is shown
        return {gpu_jobs.printable(key): value if key == "check" else _clean(value) for key, value in said.items()}
    return [_clean(value) for value in said] if isinstance(said, list) else said


def answer(connection: socket.socket, within_s: float) -> dict[str, object]:
    """The answer's line, all of it within that time; raises what the other side says went wrong."""
    try:
        said = _clean(json.loads(line_of(connection, within_s=within_s)))
        if "failed" in said:
            raise RAISES[Failed(said["failed"])](str(said.get("why", "")))
        return dict(said["answer"])
    except (OSError, ValueError, KeyError, TypeError, RecursionError) as error:
        raise Unreadable(f"the lending service gave no answer ({type(error).__name__}: {error})") from None


def ask(owner: str, machine: str, *words: str, timeout: float, **more: object) -> dict[str, object]:
    """What `owner`'s side answers about its `machine`."""
    with connect(owner, timeout) as connection:
        try:
            send(connection, {"machine": machine, "words": words, **more})
            return answer(connection, timeout)
        except OSError as error:
            raise Unreadable(f"the lending service of {owner} did not answer `{words[0]}` in time ({error})") from None


# -- what is lent to this user ------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Terms:
    """What the borrower may know of a loan."""

    machine: str  # as its owner calls it
    owner: str
    limits: tuple[str, ...] = ()  # in words
    credit: float | None = None  # what is left of it; None: no such limit
    hours: float | None = None
    at_once: int = 0
    projects: tuple[str, ...] = ()
    closed: str = ""  # why nothing new may start under it
    places: int = 0  # of an account: machines this user could have open now, those they have included
    unit: str = UNIT  # what its credit is counted in

    @property
    def name(self) -> str:
        return f"{self.machine}{AT}{self.owner}"


@dataclass(frozen=True)
class Lent:
    """What one person lends this user."""

    machines: tuple[tuple[Terms, site_config.Outside], ...] = ()
    nodes: tuple[Terms, ...] = ()  # of this slurm
    problem: str = ""


def _terms(raw: Mapping[str, object], owner: str, unit: object = UNIT) -> Terms:
    """A key this version does not know is left out: the lender's tools may be newer, for as long as a program of the borrower's runs."""
    known = {field.name: raw[field.name] for field in dataclasses.fields(Terms) if field.name in raw}
    return gpu_jobs.typed(Terms(**{**known, "owner": owner, "unit": unit, "limits": tuple(map(str, raw["limits"])), "projects": tuple(map(str, raw["projects"]))}))


def _machine(terms: Terms, table: Mapping[str, object]) -> site_config.Outside:
    """Read by the site file's own parser, name and all: what comes from the other side is trusted no more than a typed file. Nothing of it
    names a command to run here."""
    if commands := COMMANDS & table.keys():
        raise ValueError(f"{terms.machine}: a lent account names no {', '.join(sorted(commands))}")
    found = site_config.machine_tables({"outside": {terms.machine: dict(table)}})[1][terms.machine]
    if found.kind not in KINDS:
        raise ValueError(f"{terms.machine}: nothing of kind {found.kind} can be lent")
    access = dataclasses.replace(found.access, owner=terms.owner, users=(gpu_jobs.current_user(),), projects=terms.projects or found.access.projects,
                                 file=str(SOCKETS / terms.owner))
    return dataclasses.replace(found, access=access, max_open=terms.places)


def _parsed(owner: str, said: Mapping[str, object]) -> Lent:
    machines = []
    for entry in said["machines"]:
        terms = _terms(entry["terms"], owner, entry.get("unit", UNIT))
        machines.append((terms, _machine(terms, entry["table"])))
    if len({terms.name for terms, _ in machines}) < len(machines):
        raise ValueError("two accounts have one name")
    return Lent(tuple(machines), tuple(_terms(entry, owner) for entry in said["nodes"]))


def lent_by(owner: str, *, now: float | None = None, afresh: bool = False) -> Lent:
    """What `owner` lends this user: asked now, or, unless `afresh`, a minute ago; an older answer when nobody answers."""
    now = time.time() if now is None else now
    path = fetch_record.user_state_home() / KEPT / f"{owner}.json"
    kept = gpu_jobs.read_json(path) or {}
    age, problem = now - float(kept.get("at", 0.0)), ""
    if afresh or not 0 <= age < FRESH_S:
        try:
            said = ask(owner, "", "loans", timeout=LIST_S)
            _parsed(owner, said)  # an answer that cannot be read is not kept
            kept, age = {"at": now, "said": said}, 0.0
            path.parent.mkdir(parents=True, exist_ok=True, mode=fetch_record.PRIVATE_DIR)
            gpu_jobs.write_json(path, kept)
        except (Unreadable, Refused) as error:
            problem = str(error)
        except Exception as error:  # noqa: BLE001  whatever they send, it stops nothing of this user's
            problem = f"what {owner} lends you cannot be read ({type(error).__name__}: {error})"
    if not kept or age > KEPT_S:
        return Lent(problem=problem)
    try:
        return dataclasses.replace(_parsed(owner, kept["said"]), problem=problem)
    except Exception as error:  # noqa: BLE001  whatever they send, it stops nothing of this user's
        return Lent(problem=f"what {owner} lends you cannot be read ({type(error).__name__}: {error})")


def lenders() -> list[str]:
    """Everybody else whose lending service stands ready here."""
    me = gpu_jobs.current_user()
    try:
        return sorted(path.name for path in SOCKETS.iterdir() if path.name != me and path.is_socket())
    except OSError:
        return []


# -- the way into a machine ---------------------------------------------------------------------------------------------


def way(owner: str, machine: str, run: str, key: str) -> None:
    """Hand ssh the connection itself (ssh_config(5), ProxyUseFdpass): from then on this side is out of the way."""
    connection = connect(owner, LIST_S)
    send(connection, {"machine": machine, "words": ["way", run], "key": Path(key).read_text(encoding="utf-8").strip()})
    answer(connection, WAY_S)
    connection.setblocking(True)  # the setting belongs to the connection, not to this process
    with socket.socket(fileno=os.dup(sys.stdout.fileno())) as ssh:
        socket.send_fds(ssh, [b"\0"], [connection.fileno()])


if __name__ == "__main__":
    try:
        way(*sys.argv[2:])
    except (Unreadable, Refused, NoPlace, NoMachine, OSError) as error:
        raise SystemExit(f"[lent] {error}") from None
