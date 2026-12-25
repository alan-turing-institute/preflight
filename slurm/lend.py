"""Lending a machine or an account and taking it back: `gpujobs-pool lend`, `take-back` and `who`.

A loan is a file of the lender's (`loans.py`), kept by their lending service (`lending.py`) for an account, and by slurm's own groups for a
machine of this slurm. What cannot be lent safely is refused: a job on somebody's own computer would run as them, with all their files, and one
at Kaggle holds a token of their account. Another slurm is not lent: the other person goes there with their own login, by an entry of their own.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import pwd
import shlex
import subprocess
import time
from collections.abc import Callable, Iterator
from datetime import date

import gpu_jobs
import loans
import machines
import site_config
import sites_view
from outside import book, borrowed, guard, lenders, lent_runs
from outside.driver import End
from outside.provider import Refused, Unreadable
from site_config import Node, Outside, OutsideKind, Remote

SOCKET_UNIT = "gpujobs-lend.socket"
Run = Callable[..., subprocess.CompletedProcess]
#: Why an account or a machine of these kinds stays with its owner; those that can be lent are `borrowed.KINDS`.
STAYS = {OutsideKind.PULL: "a job there runs as you, on your own computer, and could read everything you can",
         OutsideKind.CLUSTER: "a login and its hours belong to the person its centre gave them to; ask the centre to add the other one",
         OutsideKind.KAGGLE: "each run there holds a token of your account, with which it can read your private data and start runs in your name"}
#: What the entry of another slurm needs beside its host, as the options of `gpujobs-pool add`.
ENTRY = {"--root": "root", "--setup": "setup", "--submit-command": "submit_command", "--status-command": "status_command", "--data-root": "data_root"}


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
    if isinstance(found, Node) and user != found.access.owner and (found.access.owner or not site_config.is_admin(site, user)):
        raise Refused(f"{name} is not yours to lend: " + (f"ask {found.access.owner}" if found.access.owner else "ask an admin"))
    return found


def _refuse_kind(site: site_config.Site, name: str, there: Node | Outside, loan: loans.Loan) -> None:
    if isinstance(there, Outside):
        if there.kind not in borrowed.KINDS:
            raise Refused(f"{name} cannot be lent: {STAYS.get(there.kind, 'these tools cannot yet')}")
        return
    if loan.credit:
        raise Refused(f"--credit: {name} costs none; --hours limits its use")
    if not there.part_time:
        raise Refused(f"{name} is open to everybody with an account at this slurm, so there is nothing to lend. An admin gives an account with "
                      "`install.py user add USER`, and closes the machine to all but some with `users` in its table of the site file")
    elif not site.part_time_group:
        raise Refused(f"{name} is open to everybody here: the site file names no part_time_group")
    elif len(owners := {node.access.owner for node in site.part_time_nodes}) > 1:
        raise Refused(f"the machines of {', '.join(sorted(who or 'the site' for who in owners))} share the group {site.part_time_group}, so lending one would "
                      "lend them all: each needs a partition and a group of its own first")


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


def _in_the_way(user: str) -> None:
    """Refuse when somebody else's file has the name of this user's socket: systemd could not make it, and says only that it failed."""
    with contextlib.suppress(FileNotFoundError):
        if (borrowed.SOCKETS / user).lstat().st_uid != pwd.getpwnam(user).pw_uid:
            raise _unreachable(user, "somebody else's file is in its place")


def _unreachable(user: str, why: str) -> Refused:
    return Refused(f"your lending service cannot be reached ({why}). If {borrowed.SOCKETS / user} is not yours, an admin deletes it; then "
                   f"`systemctl --user restart {SOCKET_UNIT}`, and lend it again")


def _reached(user: str) -> None:
    """Whether the borrowers' tools will find this user's service: they refuse a socket where somebody else listens."""
    try:
        borrowed.ask(user, "", "loans", timeout=borrowed.LIST_S)
    except (Unreadable, Refused) as error:
        raise _unreachable(user, str(error)) from None


def entry_line(name: str, there: Remote) -> str:
    """The command with which somebody else adds the same slurm for themselves."""
    words = ["gpujobs-pool", "add", name, "--kind", "slurm", "--host", there.host, "--shared-account", "yes" if there.shared_account else "no"]
    return shlex.join(words + [word for option, key in ENTRY.items() if (value := getattr(there, key)) for word in (option, str(value))])


def lend(arguments: argparse.Namespace, mine: machines.Mine, user: str, run: Run = subprocess.run) -> int:
    name, to = arguments.name, arguments.to
    there = _machine(mine, name, user)
    try:
        pwd.getpwnam(to)
    except KeyError:
        raise Refused(f"--to {to}: no user of this machine") from None
    if to == user:
        raise Refused(f"--to {to}: that is you")
    if isinstance(there, Remote):
        print(gpu_jobs.printable(f"[pool] {name} is not lent: {to} goes there with a login of their own, by an entry of their own. Give them this line to read "
                                 f"and run (`{there.host}` must lead there for their ssh):"))
        print(gpu_jobs.printable(f"    {entry_line(name, there)}"))
        return 0
    if arguments.at_once < 0:
        raise Refused("--at-once: a number above 0")
    before = loans.load(name, to)
    since = before.since if before and not before.ended else time.time()
    loan = loans.Loan(name, to, since, arguments.credit, arguments.hours, arguments.at_once, arguments.until.isoformat() if arguments.until else "",
                      tuple(arguments.project))
    _refuse_kind(mine.site, name, there, loan)
    _in_the_way(user)
    _switch_on(run)
    if isinstance(there, Outside):
        _reached(user)
    _save(loan)
    if isinstance(there, Node):
        try:
            _group(mine.site, to, into=True, run=run)
        except Refused:
            loans.forget(loan)
            raise
    how = (f"`gpujobs-submit --site {name}{borrowed.AT}{user} ...`" if isinstance(there, Outside) else
           f"an ordinary submission, within 10 minutes, when slurm looks at the group again; they need an account on {name} too, with the same user id as here")
    print(gpu_jobs.printable(f"[pool] {name} is lent to {to}: {', '.join(loan.limits(_unit(mine.site, name))) or 'without limits'}. They use it with {how}"))
    return 0


def _save(loan: loans.Loan) -> None:
    """Between two openings, never during the judgement of one."""
    with book.locked(book.path_of(loan.machine)):
        loans.save(loan)


def take_back(arguments: argparse.Namespace, mine: machines.Mine, user: str, run: Run = subprocess.run) -> int:
    name, to = arguments.name, arguments.to
    there, loan = _machine(mine, name, user), loans.load(name, to)
    if isinstance(there, Node) and there.part_time and mine.site.part_time_group:
        _group(mine.site, to, into=False, run=run)
    elif loan is None:
        raise Refused(f"{name} is not lent to {to} (`gpujobs-pool who`)")
    if loan:
        _save(dataclasses.replace(loan, ended=time.time()))
    still = [run_ for run_ in lent_runs.still_open(name) if run_.user == to] if isinstance(there, Outside) else []
    if arguments.stop:
        provider = lenders.lender(name, there) if still else None
        for one in still:
            guard.end_lent(name, there, provider, one, End.GUARD)
            print(f"[pool] {one.spell.name} of {to}'s job {one.job} is given back")
        still = []
    settle(mine, run)
    print(f"[pool] {name} is no longer lent to {to}" + ("; slurm sees it within 10 minutes" if isinstance(there, Node) else "") + (f"; {len(still)} machine(s) open for them stay until their jobs end (--stop gives them back now)" if still else ""))
    return 0


def end_all(name: str) -> list[str]:
    """End every loan of a machine its owner takes out; the people it was lent to."""
    given = [loan for loan in loans.every(name) if not loan.ended]
    for loan in given:
        _save(dataclasses.replace(loan, ended=time.time()))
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


def _unit(site: site_config.Site, name: str) -> str:
    """What a loan's credit is counted in; one of a node, or of an account that is gone, has none."""
    return sites_view.unit(name, site.outside[name]) if name in site.outside else sites_view.UNIT


def _left(loan: loans.Loan, site: site_config.Site, now: float) -> str:
    entries = book.read(book.path_of(loan.machine)).values() if loan.machine in site.outside else loans.on_node(loan, site, now)
    unit = _unit(site, loan.machine)
    return "; ".join([loan.over(now) or ", ".join(loan.limits(unit)) or "no limits", *loans.left(loan, entries, now).said(unit)])


def of(mine: machines.Mine, name: str, now: float) -> Iterator[str]:
    """What is lent of one machine, a line each: by this user, or to them."""
    for loan in loans.every(name):
        still = len([run for run in lent_runs.still_open(name) if run.user == loan.to])
        yield f"lent to {loan.to}; {_left(loan, mine.site, now)}" + (f"; {still} open now" if still else "")
    if name in mine.lent:
        yield f"lent to you by {mine.lent[name].owner}; {said(mine.lent[name])}"
    yield from (f"lent to you by {terms.owner}; {said(terms)}" for terms in mine.nodes.get(name, ()))


def who(mine: machines.Mine) -> Iterator[str]:
    """A line for each loan, given and received, and each that is offered."""
    now, any_line = time.time(), False
    for name in dict.fromkeys([*(loan.machine for loan in loans.every()), *mine.lent, *mine.nodes]):
        for line in of(mine, name, now):
            any_line = True
            yield f"{name}: {line}"
    offered = machines.offers(mine)
    yield from map(offer, offered)
    if not (any_line or offered):
        yield "nothing is lent, by you or to you (`gpujobs-pool lend NAME --to USER`)"


def offer(terms: borrowed.Terms) -> str:
    """The line for an account somebody lends that this user has not used yet."""
    return f"{terms.name}: offered to you by {terms.owner}, who can read what you send there; {said(terms)}. The first `--site {terms.name}` makes it one of yours"


def said(terms: borrowed.Terms) -> str:
    """What a borrower is told of a loan's limits."""
    return "; ".join([terms.closed or ", ".join(terms.limits) or "no limits", *loans.Left(terms.credit, terms.hours).said(terms.unit)])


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

