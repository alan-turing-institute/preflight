"""Lending a machine or an account and taking it back: `gpujobs-pool lend`, `take-back` and `who`.

A loan is a file of the lender's (`loans.py`), kept by their lending service (`lending.py`) for an account, and by slurm's own groups for a
machine of this slurm. What cannot be lent safely is refused: a job on somebody's own computer, or at another slurm under their login, would
run as them, with all their files.
"""

from __future__ import annotations

import argparse
import dataclasses
import pwd
import subprocess
import time
from collections.abc import Callable, Iterator
from datetime import date

import gpu_jobs
import loans
import machines
import site_config
from outside import book, borrowed, guard, lenders, lent_runs
from outside.driver import End
from outside.provider import Refused
from site_config import Node, Outside, OutsideKind, Remote

SOCKET_UNIT = "gpujobs-lend.socket"
Run = Callable[..., subprocess.CompletedProcess]
#: The accounts that can be lent: those whose words the lending service knows.
LENDABLE = frozenset({OutsideKind.COLAB, OutsideKind.KAGGLE})


def add_parsers(sub: argparse._SubParsersAction) -> None:
    out = sub.add_parser("lend", help="let somebody use a machine or an account of yours, or change the limits")
    out.add_argument("name", metavar="NAME")
    out.add_argument("--to", required=True, metavar="USER")
    out.add_argument("--credit", type=loans.limit, default=None, metavar="N[/week|/month]", help="the most credit they may use, in the account's own unit")
    out.add_argument("--hours", type=loans.limit, default=None, metavar="N[/week|/month]", help="the most hours of machine time")
    out.add_argument("--at-once", type=int, default=0, metavar="N", help="machines or jobs at the same time")
    out.add_argument("--until", type=date.fromisoformat, default=None, metavar="YYYY-MM-DD", help="the last day")
    out.add_argument("--project", action="append", default=[], metavar="P", help="only for jobs of this project (repeatable)")
    back = sub.add_parser("take-back", help="end a loan: no new job; what runs may finish")
    back.add_argument("name", metavar="NAME")
    back.add_argument("--from", required=True, dest="to", metavar="USER")
    back.add_argument("--stop", action="store_true", help="also give back at once the machines open for them; what is on those is lost")
    sub.add_parser("who", help="who may use your machines, within which limits, and what is left")


def _machine(mine: machines.Mine, name: str, user: str) -> Node | machines.Machine:
    """One of the user's own to lend."""
    site = mine.site
    if name in mine.lent or borrowed.AT in name:
        raise Refused(f"{name} is lent to you; only its owner lends it")
    found = {**{node.name: node for node in site.nodes}, **site.remotes, **site.outside}.get(name)
    if found is None:
        raise Refused(mine.problem(name) or f"no machine called {name} (`gpujobs-pool list`)")
    if not isinstance(found, Outside) and not found.access.file and user != found.access.owner and not (isinstance(found, Node) and site_config.is_admin(site, user)):
        raise Refused(f"{name} is not yours to lend: " + (f"ask {found.access.owner}" if found.access.owner else "ask an admin"))
    return found


def _refuse_kind(site: site_config.Site, name: str, there: Node | machines.Machine, loan: loans.Loan) -> None:
    if isinstance(there, Outside) and there.kind not in LENDABLE:
        raise Refused(f"{name} cannot be lent: a job there runs as you, on your own computer, and could read everything you can")
    if isinstance(there, Outside):
        return
    if loan.credit:
        raise Refused(f"--credit: {name} costs none; --hours limits its use")
    if isinstance(there, Remote):
        if loan.hours or loan.at_once:
            raise Refused(f"--hours and --at-once: {loan.to} goes to {name} with a login of their own, and nobody here counts what they do there")
    elif not there.part_time:
        raise Refused(f"{name} is open to everybody with an account at this slurm, so there is nothing to lend. An admin gives an account with "
                      "`install.py user add USER`, and closes the machine to all but some with `users` in its table of the site file")
    elif not site.part_time_group:
        raise Refused(f"{name} is open to everybody here: the site file names no part_time_group")


def _group(site: site_config.Site, user: str, *, into: bool, run: Run) -> None:
    """Put the person into the group slurm lets run there, or take them out: as its administrator, else as root."""
    if site_config.in_group(site.part_time_group, user) == into:
        return
    change = ["gpasswd", "-a" if into else "-d", user, site.part_time_group]
    for argv in (change, ["sudo", "-n", *change]):
        if run(argv, capture_output=True, text=True, check=False, stdin=subprocess.DEVNULL).returncode == 0:
            run(["sudo", "-n", "scontrol", "reconfigure"], capture_output=True, text=True, check=False, stdin=subprocess.DEVNULL)
            return
    raise Refused(f"you may not change the group {site.part_time_group}; an admin does it with: sudo {' '.join(change)}")


def _switch_on(run: Run) -> None:
    """The lending service and the guard, also while the lender is logged out."""
    for argv in (["loginctl", "enable-linger"], ["systemctl", "--user", "enable", "--now", SOCKET_UNIT]):
        done = run(argv, capture_output=True, text=True, check=False)
        if done.returncode:
            raise Refused(f"`{' '.join(argv)}` failed ({done.stderr.strip()[-200:]}), so nobody could use the loan: put that right and lend it again")
    if why := guard.switch_on(run):
        raise Refused(f"the leak guard did not start ({why}), and without it a borrower's machine could stay open: put that right and lend it again")


def lend(arguments: argparse.Namespace, mine: machines.Mine, user: str, run: Run = subprocess.run) -> int:
    name, to = arguments.name, arguments.to
    there = _machine(mine, name, user)
    try:
        pwd.getpwnam(to)
    except KeyError:
        raise Refused(f"--to {to}: no user of this machine") from None
    if to == user:
        raise Refused(f"--to {to}: that is you")
    if arguments.at_once < 0:
        raise Refused("--at-once: a number above 0")
    before = loans.load(name, to)
    since = before.since if before and not before.ended else time.time()
    loan = loans.Loan(name, to, since, arguments.credit, arguments.hours, arguments.at_once, arguments.until.isoformat() if arguments.until else "",
                      tuple(arguments.project))
    _refuse_kind(mine.site, name, there, loan)
    _switch_on(run)
    loans.save(loan)
    if isinstance(there, Node):
        try:
            _group(mine.site, to, into=True, run=run)
        except Refused:
            loans.forget(loan)
            raise
    how = f"`gpujobs-submit --site {name}{borrowed.AT}{user} ...`" if not isinstance(there, Node) else "an ordinary submission: slurm sees it within 10 minutes"
    print(gpu_jobs.printable(f"[pool] {name} is lent to {to}: {', '.join(loan.limits) or 'without limits'}. They use it with {how}"))
    if isinstance(there, Remote):
        print(f"[pool] {to} goes there with their own login: `ssh {there.host}` must work for them")
    return 0


def take_back(arguments: argparse.Namespace, mine: machines.Mine, user: str, run: Run = subprocess.run) -> int:
    name, to = arguments.name, arguments.to
    there, loan = _machine(mine, name, user), loans.load(name, to)
    if isinstance(there, Node) and there.part_time and mine.site.part_time_group:
        _group(mine.site, to, into=False, run=run)
    elif loan is None:
        raise Refused(f"{name} is not lent to {to} (`gpujobs-pool who`)")
    if loan:
        loans.save(dataclasses.replace(loan, ended=time.time()))
    still = [run_ for run_ in lent_runs.still_open(name) if run_.user == to] if isinstance(there, Outside) else []
    if arguments.stop:
        provider = lenders.lender(name, there) if still else None
        for one in still:
            guard.end_lent(name, there, provider, one, End.GUARD, time.time())
            print(f"[pool] {one.spell.name} of {to}'s job {one.job} is given back")
        still = []
    settle(mine, run)
    print(f"[pool] {name} is no longer lent to {to}" + (f"; {len(still)} machine(s) open for them stay until their jobs end (--stop gives them back now)" if still else ""))
    return 0


def end_all(name: str) -> list[str]:
    """End every loan of a machine its owner takes out; the people it was lent to."""
    given = [loan for loan in loans.every(name) if not loan.ended]
    for loan in given:
        loans.save(dataclasses.replace(loan, ended=time.time()))
    return [loan.to for loan in given]


def settle(mine: machines.Mine, run: Run = subprocess.run, out: Callable[[str], None] = print) -> None:
    """Delete the loans that are taken back and that nothing needs, and end those of a node whose day has passed."""
    nodes, now = {node.name for node in mine.site.nodes}, time.time()
    for loan in loans.every():
        if not loan.over(now):
            continue
        try:
            if loan.machine in nodes and not loan.ended:
                _group(mine.site, loan.to, into=False, run=run)
                out(f"[pool] {loan.machine} is no longer lent to {loan.to}: {loan.over(now)}")
                loans.forget(loan)
            elif loan.ended and not any(one.user == loan.to for one in lent_runs.still_open(loan.machine)):
                loans.forget(loan)
        except Refused as error:
            out(f"[pool] {loan.machine}, lent to {loan.to}: {error}")


def _left(loan: loans.Loan, site: site_config.Site, now: float) -> str:
    entries = book.read(book.path_of(loan.machine)).values() if loan.machine in site.outside else loans.on_node(loan, site, now)
    left = loans.left(loan, entries, now)
    parts = [f"{amount:.2f} {unit} left" for amount, unit in ((left.credit, "credit"), (left.hours, "hours")) if amount is not None]
    return "; ".join([loan.over(now) or ", ".join(loan.limits) or "no limits", *parts])


def who(mine: machines.Mine) -> Iterator[str]:
    """A line for each loan, given and received."""
    now, any_loan = time.time(), False
    for loan in loans.every():
        any_loan = True
        still = len([run for run in lent_runs.still_open(loan.machine) if run.user == loan.to])
        yield f"{loan.machine}: lent to {loan.to}; {_left(loan, mine.site, now)}" + (f"; {still} open now" if still else "")
    for name, terms in mine.lent.items():
        yield f"{name}: lent to you; {said(terms)}"
    for name, theirs in mine.nodes.items():
        yield from (f"{name}: lent to you by {terms.owner}; {said(terms)}" for terms in theirs)
    if not (any_loan or mine.lent or mine.nodes):
        yield "nothing is lent, by you or to you (`gpujobs-pool lend NAME --to USER`)"


def said(terms: borrowed.Terms) -> str:
    """What a borrower is told of a loan's limits."""
    left = [f"{amount:.2f} {unit} left" for amount, unit in ((terms.credit, "credit"), (terms.hours, "hours")) if amount is not None]
    return "; ".join([terms.closed or ", ".join(terms.limits) or "no limits", *left])


def node_refusal(terms: borrowed.Terms, user: str, project: str, queue: list[gpu_jobs.QueuedJob] | None) -> str:
    """Why this user's job may not go to a node lent with limits, "" when it may."""
    if terms.closed:
        return terms.closed
    if terms.projects and project not in terms.projects:
        return f"{terms.owner} lends it for {', '.join(terms.projects)} only"
    if terms.hours is not None and terms.hours <= 0:
        return f"the hours {terms.owner} lent are used up"
    there = sum(job.user == user and job.active and terms.machine in (gpu_jobs.hostnames(job.node) or [job.node]) for job in queue or [])
    return f"{terms.at_once} at once is what {terms.owner} lends" if terms.at_once and there >= terms.at_once else ""

