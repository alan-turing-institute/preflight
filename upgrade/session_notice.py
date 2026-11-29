#!/usr/bin/env python3
"""Print ONE line when the project under the working directory has an upgrade waiting, stuck or just applied.

    session_notice.py [CWD] [--stuck-days N]   (default: the current directory; for a SessionStart hook)

`held`: an upgrade whose check moved numbers or failed, waiting for the project's study boundary. `applied` in the last
7 days: what changed and the commit. Any other result that left the project un-upgraded (skipped because one of its
jobs was queued or running, deferred, error) is printed only once the project has gone --stuck-days without an upgrade:
a single skip clears itself the next week, but a project with a job always queued was skipped every week from
2026-11-01 and its sessions were told nothing while the owner got a daily alert (owner, 2026-11-29: projects must learn
this themselves). Nothing is printed when the directory is in no registered project. Reads
~/.local/state/upgrades/<name>.json and weekly.log, both written by weekly.py.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
from collections.abc import Iterable
from pathlib import Path

import weekly

RECENT = dt.timedelta(days=7)
# The statuses after which a project is current. Every other real (not dry-run) result continues a streak.
CURRENT = {weekly.Status.APPLIED, weekly.Status.UP_TO_DATE}
# A weekly.log line's leading fields: "<iso time> <name> <status> (...)", or "<iso time> dry-run <name> ..." (a file
# format fact, set by weekly.py's report line).
LOG_FIELDS = 3


def behind_since(name: str, log_lines: Iterable[str]) -> dt.datetime | None:
    """Start of `name`'s current streak of weekly results that left it un-upgraded, from weekly.log lines.

    None when its latest result kept it current, or it has none. Dry runs do not count. The same streak that
    a monitoring alert on these results would measure.
    """
    start: dt.datetime | None = None
    for line in log_lines:
        parts = line.split(" ", LOG_FIELDS)
        if len(parts) < LOG_FIELDS or parts[1] != name:
            continue
        if parts[2] in CURRENT:
            start = None
        elif start is None:
            start = dt.datetime.fromisoformat(parts[0])
    return start


def project_for(cwd: Path, projects: list[weekly.Project]) -> weekly.Project | None:
    """The registered project whose directory contains `cwd` (the deepest, should one contain another)."""
    cwd = cwd.resolve()
    inside = [p for p in projects if cwd == p.path or p.path in cwd.parents]
    return max(inside, key=lambda p: len(p.path.parts), default=None)


def notice(
    record: dict,
    now: dt.datetime,
    behind: dt.datetime | None = None,
    stuck_after: dt.timedelta | None = None,
) -> str | None:
    """The one line for this project's latest weekly result, or None.

    `behind` is the start of its un-upgraded streak (behind_since); a result with no line of its own is reported once
    the streak is longer than `stuck_after` (None: never).
    """
    status = record.get("status")
    changed = ", ".join(
        f"{c['name']} {c['old']} -> {c['new']}" for c in record.get("changed", [])[:6]
    )
    more = len(record.get("changed", [])) - 6
    changed += f" and {more} more" if more > 0 else ""
    if status == weekly.Status.HELD:
        return (
            f"Dependency upgrade HELD for {record['name']} ({record['date'][:10]}): {record['reason']}. "
            f"Waiting: {changed}. The upgraded lock is {weekly.CACHE / record['name'] / 'uv.lock.new'}; apply it at the study "
            f"boundary with `weekly.py apply-held {record['name']}` (a failing-tests hold is fixed in the code instead)."
        )
    if status == weekly.Status.SKIPPED and "does not describe the venv" in record.get(
        "reason", ""
    ):
        # Drift is the owning project's to fix (only it knows whether a hand-installed package matters),
        # and until it does the weekly upgrade never reaches it (owner 2026-10-29).
        return (
            f"Weekly dependency upgrades SKIP {record['name']} ({record['date'][:10]}): {record['reason']}. "
            "Make uv.lock describe .venv again: declare in pyproject.toml anything installed by hand that the "
            "project uses, then `uv lock` and `uv sync --frozen` with the project's extras, and run its tests."
        )
    if status == weekly.Status.APPLIED:
        when = dt.datetime.fromisoformat(record["date"])
        if now - when <= RECENT:
            return (
                f"Dependencies of {record['name']} upgraded on {record['date'][:10]} "
                f"(commit {record['commit']}): {changed}."
            )
    if (
        status not in CURRENT
        and behind is not None
        and stuck_after is not None
        and now - behind > stuck_after
    ):
        return (
            f"Weekly dependency upgrades have not reached {record['name']} since {behind:%Y-%m-%d}; the latest run "
            f"({record['date'][:10]}) {status}: {record['reason']}. Run `python3 {Path(weekly.__file__).resolve()} run "
            f"--project {record['name']}` when none of its jobs is queued or running. Until it upgrades, the owner is "
            "alerted daily."
        )
    return None


def main(argv: list[str] | None = None) -> None:
    """Command line: print the notice for the project under CWD, if any; never fail a session start."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cwd", nargs="?", default=".", type=Path)
    # 14 days = two weekly runs: one missed week clears itself, a second means the project is stuck.
    ap.add_argument(
        "--stuck-days",
        type=float,
        default=14.0,
        help="report an un-upgraded streak longer than this",
    )
    a = ap.parse_args(argv)
    try:
        project = project_for(a.cwd, weekly.load_registry())
        if project is None:
            return
        record = json.loads((weekly.STATE / f"{project.name}.json").read_text())
        try:
            log = (weekly.STATE / "weekly.log").read_text().splitlines()
        except OSError:
            log = []  # no history: the held/applied/drift lines still print
        line = notice(
            record,
            dt.datetime.now(dt.UTC),
            behind_since(project.name, log),
            dt.timedelta(days=a.stuck_days),
        )
    except (OSError, ValueError, KeyError):
        return  # a session start must never fail on this
    if line:
        print(line)


if __name__ == "__main__":
    main()
