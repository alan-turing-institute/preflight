"""What each account had left, hour by hour (`credit.py guard` writes it down).

A service may not say when its credit renews or lapses; this record shows it afterwards. A rise is credit that came in: a
renewal, or some that was bought, which the balance alone cannot tell apart, so a rise is shown with its day and is never
called the renewal. A fall beyond what machines used is credit that lapsed: `open` and the account book tell the two apart.
"""

from __future__ import annotations

import dataclasses
import json
import os
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path

import fetch_record
import gpu_jobs

from outside import files
from outside.provider import Credit

NAME = "balances.jsonl"
#: A smaller rise is a service settling what a machine cost, not credit that came in (units, or hours).
RISE = 1.0


@dataclass(frozen=True)
class Left:
    """One balance as the service gave it."""

    at: float
    left: float
    open: int  # machines open on the account then
    account: str = ""  # the user's own file the account stands in, "" for the site file's: two may share a name


def path_of(site: str) -> Path:
    return files.site_dir(site) / NAME


def read(site: str, account: str) -> list[Left]:
    """The account's record, oldest first. A line cut by a crash is left out."""
    try:
        lines = path_of(site).read_text(encoding="utf-8", errors="replace").splitlines()
    except FileNotFoundError:
        return []
    found = []
    for line in lines:
        try:
            found.append(gpu_jobs.typed(Left(**json.loads(line))))
        except (ValueError, TypeError):
            continue
    return [entry for entry in found if entry.account == account]


def note(site: str, account: str, ask: Callable[[], Credit], now: float, every_s: float) -> None:
    """Ask for the balance and write it down, unless that was done less than `every_s` ago."""
    before = read(site, account)
    if before and 0 <= now - before[-1].at < every_s:
        return
    credit, path = ask(), path_of(site)
    path.parent.mkdir(parents=True, exist_ok=True, mode=fetch_record.PRIVATE_DIR)
    line = json.dumps(dataclasses.asdict(Left(now, credit.left, credit.open_machines, account))) + "\n"
    handle = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, fetch_record.PRIVATE_FILE)
    try:
        os.write(handle, line.encode())
    finally:
        os.close(handle)


def last_rise(record: Iterable[Left]) -> float | None:
    """When the balance was last seen to have gone up, None when it never was."""
    return max((after.at for before, after in pairwise(record) if after.left - before.left > RISE), default=None)
