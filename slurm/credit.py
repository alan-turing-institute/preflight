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
from collections.abc import Iterable
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import gpu_jobs
import leaving
import lend
import machines
import pool_view
import private_machines
import site_config
import sites_view
from outside import balances, borrowed, guard, lenders, lent_runs
from outside.bucket import Bucket
from outside.provider import Refused, Unreachable, Unreadable
from placement import record as placed


def report(mine: machines.Mine, name: str, days: float) -> list[str]:
    site, now = mine.site.outside[name], time.time()
    provider = lenders.lender(name, site)
    credit = provider.credit()
    seen = pool_view.account(mine, name, site, sites_view.View(sites_view.Balance(now, credit)), days=days, now=now)
    refresh = "".join(f", {word} {day:%d %b %Y}" for word, day in (("renews", seen.renews), ("expires", seen.lapses)) if day)
    promised = f"promised unknown ({seen.promised_why})" if seen.promised is None else f"{seen.promised:.2f} promised to jobs already queued"
    lines = [f"{name}: {credit.said}{refresh}; {promised}; {credit.open_machines} machine(s) open on the account"]
    if strangers := guard.strangers(name, lenders.beside(name, site, {**mine.site.remotes, **mine.site.outside}), provider):
        lines.append(f"  {len(strangers)} of them opened outside this pool: {', '.join(n or 'no name (a browser)' for n in strangers)}; "
                     "they use credit until they are closed there")
    for a in seen.offers:
        cost = f"{a.rate:g} {credit.unit} an hour, {'measured' if a.measured else 'listed'}" if a.rate or a.measured else "no cost listed"
        lines.append(f"  {a.name}: {a.runs}, {a.memory_gb:g} GB, {a.cores} cores, {a.ram_gb:g} GB beside it; {cost}")
    lines += [f"  used in {days:g} days by {project}: {amount:.2f} {credit.unit}" for project, amount in seen.used.items()]
    return lines


#: Above the life of a signed link: a piece older than both has no transfer that could still use it.
SWEEP_AFTER_S = 600


def sweep_storages(storages: Iterable[site_config.Storage]) -> int:
    """Delete what a broken run left in each storage this user has sent anything through; 1 when one could not be looked at."""
    failed = 0
    for storage in storages:
        bucket = Bucket(storage)
        if not bucket.record.exists():
            continue
        try:
            for key in bucket.sweep(storage.link_s + SWEEP_AFTER_S):
                print(f"[guard] storage {storage.name}: deleted the old piece {key}")
        except (Refused, Unreachable, Unreadable, OSError) as error:
            print(f"[guard] storage {storage.name}: not swept: {error}", file=sys.stderr)
            failed = 1
    return failed


def run_guard(site: site_config.Site) -> int:
    """`site`: with this user's own machines. A machine whose settings cannot be read is named: nobody can judge it then."""
    queue, failed = gpu_jobs.read_queue(), 0
    kept = placed.folders_kept(queue or [])
    for name, file in guard.accounts(site.outside):
        still: list[str] = []
        try:
            gone = machines.gone(name, file)
            if gone and borrowed.owner_of(file):
                guard.forget_lost(name, file, queue)
            still, damaged = guard.left_open(name, file), ""
            try:
                still += [f"{run.spell.name}, lent to {run.user}" for run in lent_runs.still_open(name)]
            except lent_runs.DAMAGED as error:  # this user's own machines are looked after all the same
                damaged = str(error)
            if gone and not still and not damaged:  # only its old folders are left
                guard.prune(name, queue, keep_days=site_config.Outside.keep_work_days, now=time.time(), kept=kept)
                continue
            there = lenders.terms(machines.table_for(site, machines.Machine, name, file))
            provider = lenders.lender(name, there)
            guard.step(name, there, provider, queue)
            if damaged:
                raise Unreadable(damaged)
            guard.lent(name, there, provider, queue)
            guard.prune(name, queue, keep_days=there.keep_work_days, now=time.time(), kept=kept)
            guard.sweep(name, lenders.beside(name, there, {**site.remotes, **site.outside}), provider, time.time())
            if there.kind is not site_config.OutsideKind.SLURM:
                balances.note(name, file, provider.credit, time.time(), site.tuning.balance_record_s)
        except (site_config.SiteError, Refused, Unreadable, *lent_runs.DAMAGED, KeyError, TypeError) as error:  # one account's trouble leaves the others looked after
            why = f"a record of it cannot be read ({type(error).__name__}: {error})" if isinstance(error, KeyError | TypeError) else str(error)
            print(f"[guard] {name}: {why}" + (f"; nobody looks after {', '.join(still)}, which may be open there" if still else ""), file=sys.stderr)
            failed = 1
    placed.prune(queue, keep_days=site_config.Outside.keep_work_days, now=time.time())
    return sweep_storages(site.storages.values()) or failed


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", nargs="?", default=None, metavar="NAME|guard|enable")
    parser.add_argument("--days", type=float, default=None, help="count use over this many days (default: the site's credit_use_days)")
    arguments = parser.parse_args(argv)
    if arguments.what == "enable":
        why = guard.switch_on()
        print(f"[guard] {guard.TIMER} not started: {why}" if why else f"[guard] {guard.TIMER} runs", file=sys.stderr if why else sys.stdout)
        return int(bool(why))
    mine = machines.mine(gpu_jobs.load_site())
    if arguments.what == "guard":
        failed = run_guard(mine.site)
        leaving.settle(mine)
        lend.settle(mine)
        private_machines.tell(machines.own(gpu_jobs.load_site()))
        return failed
    for problem in mine.problems:
        print(f"[credit] {problem}", file=sys.stderr)
    sites = {name: there for name, there in mine.site.outside.items() if pool_view.may_use(mine.site, there, gpu_jobs.current_user())}
    if arguments.what is not None and arguments.what not in sites:
        print(f"[credit] no outside machine {arguments.what} that is open to you (known: {', '.join(sorted(sites)) or 'none'})",
              file=sys.stderr)
        return 1
    failed, days = 0, mine.site.tuning.credit_use_days if arguments.days is None else arguments.days
    for name in [arguments.what] if arguments.what else sites:
        try:
            print("\n".join(report(mine, name, days)))
        except (Refused, Unreadable) as error:
            print(f"{name}: {error}", file=sys.stderr)
            failed = 1
    if arguments.what is None:
        for line in pool_view.storage_lines(mine.site.storages.values()):
            print(line)
    return failed


if __name__ == "__main__":
    sys.exit(main())
