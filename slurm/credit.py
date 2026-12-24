#!/usr/bin/env python3
"""What is left at the outside machines (`[outside.NAME]` in the site file, and your own), and who used it.

    slurm/credit.py [NAME] [--days 30]   # left, promised, open machines, rates, use by project
    slurm/credit.py guard                # give back machines no job looks after (the user timer runs this)
    slurm/credit.py enable               # start that timer for this user (each submission does)

What is left is asked from the service each time; nothing here is typed in. Use counts from this user's own account book.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import gpu_jobs
import leaving
import machines
import site_config
from outside import book, guard, lenders, submission
from outside.provider import Refused, Unreadable


def report(name: str, site: site_config.Outside, days: float) -> list[str]:
    provider = lenders.lender(name, site)
    credit = provider.credit()
    entries = list(book.read(book.path_of(name)).values())
    refresh = f", filled up again {time.strftime('%d %b %H:%M %Z', time.localtime(credit.refreshes_at))}" if credit.refreshes_at else ""
    try:
        promised = f"{submission.promised(name):.2f} promised to jobs already queued"
    except Unreadable as error:
        promised = f"promised unknown ({error})"
    lines = [f"{name}: {credit.left:.2f} {credit.unit} left{refresh}; {promised}; {credit.open_machines} machine(s) open on the account"]
    if strangers := guard.strangers(name, provider):
        lines.append(f"  {len(strangers)} of them opened outside this pool: {', '.join(n or 'no name (a browser)' for n in strangers)}; "
                     "they use credit until they are closed there")
    for a in site.accelerators:
        rate = book.rate(entries, a.name)
        cost = f"{rate:g} {credit.unit} an hour, measured" if rate is not None else f"{a.rate:g} {credit.unit} an hour, listed" if a.rate else "no cost listed"
        lines.append(f"  {a.name}: {a.runs}, {a.memory_gb:g} GB, {a.cores} cores, {a.ram_gb:g} GB beside it; {cost}")
    used = book.by_project(entries, time.time() - days * guard.DAY_S)
    lines += [f"  used in {days:g} days by {project}: {amount:.2f} {credit.unit}" for project, amount in used.items()]
    return lines


def run_guard(site: site_config.Site) -> int:
    """`site`: with this user's own machines. A machine whose settings cannot be read is named: nobody can judge it then."""
    queue, failed = gpu_jobs.read_queue(), 0
    for name, file in guard.accounts(site.outside):
        try:
            there = machines.table_for(site, site_config.Outside, name, file)
            provider = lenders.lender(name, there)
            guard.step(name, there, provider, queue)
            guard.prune(name, queue, keep_days=there.keep_work_days, now=time.time())
            guard.sweep(name, provider, time.time())
        except (site_config.SiteError, Refused, Unreadable) as error:
            blind = guard.left_open(name, file)
            print(f"[guard] {name}: {error}" + (f"; nobody looks after {', '.join(blind)}, which may be open there" if blind else ""), file=sys.stderr)
            failed = 1
    return failed


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", nargs="?", default=None, metavar="NAME|guard|enable")
    parser.add_argument("--days", type=float, default=30.0, help="count use since then (default 30)")
    arguments = parser.parse_args(argv)
    if arguments.what == "enable":
        why = guard.switch_on()
        print(f"[guard] {guard.TIMER} not started: {why}" if why else f"[guard] {guard.TIMER} runs", file=sys.stderr if why else sys.stdout)
        return int(bool(why))
    mine = machines.mine(gpu_jobs.load_site())
    if arguments.what == "guard":
        failed = run_guard(mine.site)
        leaving.settle(mine)
        return failed
    for problem in mine.problems:
        print(f"[credit] {problem}", file=sys.stderr)
    sites = mine.site.outside
    if arguments.what is not None and arguments.what not in sites:
        print(f"[credit] no outside machine {arguments.what} in the site file or among your own (known: {', '.join(sorted(sites)) or 'none'})",
              file=sys.stderr)
        return 1
    failed = 0
    for name in [arguments.what] if arguments.what else sites:
        try:
            print("\n".join(report(name, sites[name], arguments.days)))
        except (Refused, Unreadable) as error:
            print(f"{name}: {error}", file=sys.stderr)
            failed = 1
    return failed


if __name__ == "__main__":
    sys.exit(main())
