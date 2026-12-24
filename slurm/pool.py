#!/usr/bin/env python3
"""The machines your jobs may use, and adding or removing one of your own, without root and without a restart.

    gpujobs-pool list [--now]
    gpujobs-pool add NAME --kind slurm --host H --shared-account yes|no [--root DIR] [--setup LINE] ...
    gpujobs-pool add NAME --kind colab --refuse-repo TEXT ... | --refuse-none [--tool PATH] [--env-file PATH] ...
    gpujobs-pool test NAME
    gpujobs-pool remove NAME [--stop] [--forget]

One you add serves only you. It is kept in a file of yours (`machines.py`); one of the site file is an admin's to change.
"""

from __future__ import annotations

import argparse
import dataclasses
import re
import shlex
import subprocess
import sys
import tomllib
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from datetime import date
from enum import StrEnum
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import fetch_record
import gpu_jobs
import leaving
import machines
import pool_view
import remote
import site_config
import sites_view
from access import Access
from jobs_view import counted
from outside import guard, lenders
from outside.provider import Refused as ServiceRefused
from outside.provider import Unreadable
from site_config import Node, OutsideKind, Remote, SiteError

#: A machine's name is a file name, a word of `--site` and part of the notes about it.
NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]*", re.ASCII)
#: `--kind` of another slurm; every other kind is a service's (`OutsideKind`).
SLURM = "slurm"


class Refused(Exception):
    """What was asked cannot be done; the message names the remedy."""


class Owns(StrEnum):
    SITE = "the site file"
    USER = "your own file"


@dataclass(frozen=True)
class Finding:
    """One line of a test."""

    good: bool
    line: str


# -- list ---------------------------------------------------------------------------------------------------------------


def _who(site: site_config.Site, machine: Node | machines.Machine) -> str:
    access = machine.access
    parts = [f"open to {pool_view.people(site, machine)}", *([f"only projects {', '.join(access.projects)}"] if access.projects else [])]
    return "; ".join([*parts, *filter(None, [access.end])])


def _busy(row: Mapping[str, int | str] | None) -> str:
    if row is None:
        return "slurm does not answer"
    free = (("GPU", int(row["gpus"]), gpu_jobs.whole_cards_free(row)), ("core", int(row["cpus"]), int(row["cpus"]) - int(row["cpus_used"])))
    return "; ".join([f"{left} of {counted(every, noun)} free" for noun, every, left in free if every] + [str(row["state"]).lower()])


def listing(mine: machines.Mine, user: str, *, now: bool) -> Iterator[str]:
    """Every machine this user may use, two lines each."""
    site, rooms = mine.site, {str(row["name"]): row for row in gpu_jobs.node_capacity() or []}
    if now:
        sites_view.refresh(site, sites_view.viewed(site, accounts=True))
    for name, machine in pool_view.visible(mine, user):
        if isinstance(machine, Node):
            what, use = "a node of this slurm", _busy(rooms.get(name))
        else:
            use = sites_view.describe(sites_view.saved(name, sites_view.identity(machine)))
            if isinstance(machine, Remote):
                what = f"another slurm, over ssh to {machine.host}"
                use = use if machine.submit_command else "takes no jobs from here: results are fetched"
            else:
                what = f"a service, {machine.kind}"
                use = (f"{len(guard.left_open(name, machine.access.file))} of {counted(machine.max_open, 'machine')} open for your jobs; "
                       f"kinds: {', '.join(a.name for a in machine.accelerators)}; {use}")
        yield f"{name}{f' ({machine.access.title})' if machine.access.title else ''}: {what} ({_owns(machine.access)}); {_who(site, machine)}{_leaves(mine, name)}\n    {use}"
    yield from mine.problems


def _owns(access: Access) -> Owns:
    return Owns.USER if access.file else Owns.SITE


def _leaves(mine: machines.Mine, name: str) -> str:
    return "; being removed, takes no new job" if name in mine.leaving else ""


# -- test ---------------------------------------------------------------------------------------------------------------


def _test_slurm(name: str, there: Remote, site: site_config.Site, run: sites_view.Runner) -> Iterator[Finding]:
    folder = f'f={shlex.quote(there.root)}; while [ ! -e "$f" ]; do f=$(dirname "$f"); done; [ -d "$f" ] && [ -w "$f" ] && echo folder'
    asked = remote.there_line(there.setup, f'echo "setup $?"; echo "version $(sinfo -V)"; {there.submit_command or "false"} --help 2>/dev/null | '
                                           f"grep -q -- --check && echo check; {folder}; true")
    try:
        done = run([*remote.shared_ssh(), there.host, asked], capture_output=True, text=True, check=False, stdin=subprocess.DEVNULL,
                   timeout=there.status_timeout_s)
    except subprocess.TimeoutExpired:
        yield Finding(False, f"ssh {there.host} did not answer within {there.status_timeout_s:g} s")
        return
    said = " ".join(done.stderr.split())[-sites_view.ERROR_TAIL_CHARS:]
    if done.returncode:
        yield Finding(False, f"ssh {there.host} failed: {said or done.returncode}. Try `ssh -o BatchMode=yes {there.host} true` until it works without a question")
        return
    lines = done.stdout.splitlines()
    told = dict(line.partition(" ")[::2] for line in lines)
    yield Finding(True, f"ssh {there.host} answers")
    if there.setup:
        yield Finding(told.get("setup") == "0", f"setup ended with {told.get('setup')}" + ("" if told.get("setup") == "0" else
                      f" (this may be harmless: look whether the lines below are good): {said}"))
    yield Finding(bool(told.get("version")), told.get("version") or "no slurm on the path there: give a --setup line that puts it there")
    try:
        seen = sites_view.read(name, there, None, site.tuning.sent_days, now=0.0, run=run)
        yield Finding(True, f"{counted(seen.gpus, 'GPU')}, {counted(seen.cpus, 'core')}; you are {seen.login} there")
    except sites_view.NoAnswer as error:
        yield Finding(False, f"its queue cannot be read: {error}")
    if there.submit_command:
        yield Finding("check" in told, f"`{there.submit_command}` " + ("takes jobs" if "check" in told else
                      "does not run there, or is too old to know --check: install these tools there, or name them with --submit-command"))
    yield Finding("folder" in told, f"code goes to {there.root}" + ("" if "folder" in told else ", which this login may not write: choose another --root"))


def _test_service(name: str, there: site_config.Outside) -> Iterator[Finding]:
    try:
        provider = lenders.lender(name, there)
        credit = provider.credit()
        yield Finding(True, f"signed in; {credit.left:.2f} {credit.unit} left, {counted(credit.open_machines, 'machine')} open on the account")
        offered = provider.offered()
    except (ServiceRefused, Unreadable) as error:
        yield Finding(False, str(error))
        return
    for kind in there.accelerators:
        if offered is not None:
            yield Finding(kind.name in offered, f"{kind.name} {'is' if kind.name in offered else 'is not'} offered to this account")
    if offered is None:
        yield Finding(True, "the service does not say which kinds it gives this account")


def test(name: str, found: machines.Machine, site: site_config.Site, run: sites_view.Runner = subprocess.run) -> bool:
    """Try the machine and print each finding; whether all are good."""
    findings = _test_slurm(name, found, site, run) if isinstance(found, Remote) else _test_service(name, found)
    good = True
    for finding in findings:
        good &= finding.good
        print(gpu_jobs.printable(f"[pool] {name}: {'ok ' if finding.good else 'NOT ok '}{finding.line}"))
    return good


# -- add ----------------------------------------------------------------------------------------------------------------


def _asked(value: str | None, option: str, question: str, default: str = "") -> str:
    """The option's value, asked for on a terminal, a refusal that names it elsewhere."""
    if value is not None:
        return value
    if not sys.stdin.isatty():
        if default:
            return default
        raise Refused(f"{option} is missing: {question}")
    return input(f"{question}{f' [{default}]' if default else ''}: ").strip() or default


def _yes(question: str) -> bool:
    return sys.stdin.isatty() and input(f"{question} [y/N] ").strip().lower() in {"y", "yes"}


def _set(words: list[str]) -> dict[str, object]:
    found: dict[str, object] = {}
    for word in words:
        key, equals, value = word.partition("=")
        try:
            found |= {key: tomllib.loads(f"v = {value}")["v"]} if equals else {}
        except tomllib.TOMLDecodeError:
            equals = ""
        if not equals:
            raise Refused(f"--set {word}: give KEY=VALUE, the value as TOML writes it (a text in quotes)")
    return found


def values_of(arguments: argparse.Namespace) -> dict[str, object]:
    """The table of the new machine, from the options and, on a terminal, the answers."""
    a = arguments
    if a.kind == SLURM:
        table: dict[str, object] = {
            "host": _asked(a.host, "--host", "how ssh reaches it (an alias of ~/.ssh/config, or user@machine)"),
            "root": _asked(a.root, "--root", "the folder there for code and results", "gpujobs-sync"),
        }
        shared = _asked(a.shared_account, "--shared-account", "do several people log in there as one user? yes or no").lower()
        if shared not in {"yes", "no"}:
            raise Refused(f"--shared-account {shared}: yes or no")
        table |= {"shared_account": True} if shared == "yes" else {}
        given = {"setup": a.setup, "submit_command": a.submit_command, "status_command": a.status_command, "data_root": a.data_root,
                 "link_max_mb": a.link_max_mb, "my_projects": a.my_project}
    else:
        if not a.refuse_repo and not a.refuse_none:
            said = _asked(None, "--refuse-repo TEXT, or --refuse-none", "code or data that must never go there: texts of git remotes or paths, "
                          "separated by commas, or `none`")
            a.refuse_repo = [] if said == "none" else [text.strip() for text in said.split(",") if text.strip()]
        table = {"kind": a.kind, "repos_refused": a.refuse_repo, "tool": _asked(a.tool, "--tool", "the service's own command", "~/.local/bin/colab")}
        renews = _asked(a.renews_day, "--renews-day", "on which day of the month does its credit renew? 1 to 31; just Enter when you do not know, or it does not", "0")
        if not renews.isdecimal():
            raise Refused(f"--renews-day {renews}: the day of the month, 1 to 31, or 0 for not known")
        given = {"env_file": a.env_file, "max_open": a.max_open, "renews_day": int(renews)}
    given |= {"title": a.title, "projects": a.project, "ends": a.ends}
    return table | {key: value for key, value in given.items() if value} | _set(a.set)


def add(arguments: argparse.Namespace, mine: machines.Mine, user: str, run: sites_view.Runner = subprocess.run) -> int:
    name, path = arguments.name, machines.path_of(arguments.name)
    if path.exists():
        raise Refused(f"you have a machine called {name} already: change {path}, or `gpujobs-pool remove {name}` first")
    if still := guard.left_open(name, str(path)):  # the guard would ask the new account about it, hear of none, and look no more
        raise Refused(f"{', '.join(still)} may still be open under an account of yours that was called {name}: choose another name")
    content = machines.text("remote" if arguments.kind == SLURM else "outside", name, values_of(arguments))
    try:
        found = machines.machine(tomllib.loads(content), path, user)
        site = machines.add(mine.site, name, found)
    except (SiteError, TypeError, ValueError) as error:
        raise Refused(str(error).removeprefix("site file: ")) from None
    good = test(name, found, site, run)
    print(f"\n{content}")
    if not good:
        print("[pool] not everything is good yet: see the lines above")
    if not arguments.yes and not _yes(f"Save this as {path}?"):
        raise Refused("nothing was saved" + ("" if sys.stdin.isatty() else ": --yes saves it without a question"))
    machines.save(name, content)
    print(f"[pool] saved; send a job there with `gpujobs-submit --site {name} ...`, take it out with `gpujobs-pool remove {name}`")
    return 0


# -- remove -------------------------------------------------------------------------------------------------------------


def _cancel(name: str, there: Remote, jobs: list[sites_view.Job], run: sites_view.Runner) -> None:
    """By number and name together: a number alone may be somebody else's job by now."""
    line = "; ".join(["r=0", *(f"scancel --name={shlex.quote(job.name)} {shlex.quote(job.job)} || r=1" for job in jobs), "exit $r"])
    try:
        done = run([*remote.shared_ssh(), there.host, remote.there_line(there.setup, line)], capture_output=True, text=True, check=False,
                   stdin=subprocess.DEVNULL, timeout=there.status_timeout_s)
    except subprocess.TimeoutExpired:
        raise Refused(f"{name} did not answer in time, and some of its jobs may be cancelled: look with `gpujobs-status --site {name}`") from None
    if done.returncode:
        raise Refused(f"not every job at {name} could be cancelled: {done.stderr.strip()[-sites_view.ERROR_TAIL_CHARS:]}")


def _stop(name: str, mine: machines.Mine, arguments: argparse.Namespace, run: sites_view.Runner) -> None:
    site = mine.site
    if name in site.outside:
        jobs = leaving.driving(name)
        lines = [f"job {job} here, which then gives its machine back" for job in jobs]
    else:
        view = sites_view.refresh(site, [name], run=run).get(name)
        if view is None:  # results are fetched from there, and no job is sent
            return
        if view.failure:
            raise Refused(f"{name} does not answer ({view.failure.why}), so nothing there can be cancelled now")
        jobs = leaving.sent_and_open(site, name)
        lines = [f"job {job.job} there: {job.name}, {job.state.lower()}" for job in jobs]
    if not jobs:
        return
    print("\n".join(gpu_jobs.printable(f"[pool] to be cancelled: {line}") for line in lines))
    if not arguments.yes and not _yes(f"Cancel {counted(len(jobs), 'job')}?"):
        raise Refused("nothing was cancelled" + ("" if sys.stdin.isatty() else ": --yes cancels without a question"))
    if name in site.outside:
        if gpu_jobs.run_slurm(["scancel", *jobs]):
            raise Refused("slurm did not cancel them: see above")
    else:
        _cancel(name, site.remotes[name], jobs, run)
        sites_view.refresh(site, [name], run=run)


def _forget(name: str, mine: machines.Mine) -> None:
    needs = leaving.needed_by(mine.site, name)
    if needs and name in mine.site.outside:
        raise Refused(f"a machine that costs credit may be open: {'; '.join(needs)}. Use --stop first")
    for line in needs:
        print(gpu_jobs.printable(f"[pool] given up: {line}"))
    for record in leaving.fetches(name):
        fetch_record.save(dataclasses.replace(record, state=fetch_record.RecordState.FAILED, note=f"{name} was taken out of this user's machines"),
                          fetch_record.store_dir(name))
    machines.path_of(name).unlink(missing_ok=True)
    print(f"[pool] {name} is gone from your machines")


def remove(arguments: argparse.Namespace, mine: machines.Mine, run: sites_view.Runner = subprocess.run) -> int:
    name = arguments.name
    if name not in mine.own:
        if why := mine.problem(name):
            raise Refused(f"{why}. Put that right first, so that its jobs can be found")
        if name in mine.site.remotes or name in mine.site.outside:
            raise Refused(f"{name} stands in the site file ({site_config.SITE_FILE}, table [{'remote' if name in mine.site.remotes else 'outside'}.{name}]): "
                          "an admin takes it out there")
        raise Refused(f"you have no machine called {name} (`gpujobs-pool list`)")
    machines.mark_leaving(name)
    if arguments.stop:
        _stop(name, mine, arguments, run)
    if arguments.forget:
        _forget(name, mine)
        return 0
    leaving.settle(machines.mine(gpu_jobs.load_site()))
    if machines.path_of(name).exists():
        print(f"[pool] {name} takes no new job, and goes by itself once nothing needs it:")
        print("\n".join(gpu_jobs.printable(f"    {line}") for line in leaving.needed_by(mine.site, name)))
        print("    (--stop cancels its jobs, --forget gives them up)")
    return 0


# -- the command --------------------------------------------------------------------------------------------------------


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="action", required=True)
    show = sub.add_parser("list", help="every machine you may use")
    show.add_argument("--now", action="store_true", help="read the other sites and services afresh instead of showing the last reading")
    new = sub.add_parser("add", help="add a machine or an account of your own")
    new.add_argument("name", metavar="NAME")
    new.add_argument("--kind", required=True, choices=[SLURM, *OutsideKind], help="slurm: another slurm over ssh; else the service")
    new.add_argument("--title", default="", metavar="TEXT", help="what the pages call it (default: NAME)")
    new.add_argument("--host", default=None, help="slurm: how ssh reaches it")
    new.add_argument("--root", default=None, metavar="DIR", help="slurm: the folder there for code and results (default gpujobs-sync)")
    new.add_argument("--shared-account", default=None, metavar="yes|no", help="slurm: whether several people log in there as one user")
    new.add_argument("--my-project", action="append", default=[], metavar="P", help="slurm, shared account: a project whose jobs there count as yours")
    new.add_argument("--setup", default="", metavar="LINE", help="slurm: a shell line to run there before its own commands")
    new.add_argument("--submit-command", default="", metavar="TEXT", help="slurm: these tools' submit command there")
    new.add_argument("--status-command", default="", metavar="TEXT", help="slurm: these tools' status command there")
    new.add_argument("--data-root", default="", metavar="DIR", help="slurm: absolute folder there for data from outside the repository")
    new.add_argument("--link-max-mb", type=float, default=0.0, metavar="N", help="slurm: the most one submission may send over a link that costs")
    new.add_argument("--tool", default=None, metavar="PATH", help="a service: its own command")
    new.add_argument("--env-file", default="", metavar="PATH", help="a service: your settings for that command")
    new.add_argument("--max-open", type=int, default=0, metavar="N", help="a service: machines your jobs may have open at once (default 1)")
    new.add_argument("--renews-day", default=None, metavar="N", help="a service: the day of the month its credit renews; shown with it (0: not known)")
    new.add_argument("--refuse-repo", action="append", default=[], metavar="TEXT", help="a service: code or data whose git remote or path holds this never goes there")
    new.add_argument("--refuse-none", action="store_true", help="a service: any code may go there")
    new.add_argument("--project", action="append", default=[], metavar="P", help="only jobs of this project, a name or a folder, may use it (repeatable)")
    new.add_argument("--ends", type=date.fromisoformat, default=None, metavar="YYYY-MM-DD", help="the day it goes; shown with it")
    new.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="any other key of its table (site.example.toml), the value as TOML writes it")
    tried = sub.add_parser("test", help="try a machine: is everything there that a job needs?")
    tried.add_argument("name", metavar="NAME")
    gone = sub.add_parser("remove", help="take a machine of yours out")
    gone.add_argument("name", metavar="NAME")
    gone.add_argument("--stop", action="store_true", help="cancel the jobs you sent there")
    gone.add_argument("--forget", action="store_true", help="drop it now, and give up what is still there")
    for command in (new, gone):
        command.add_argument("--yes", action="store_true", help="do not ask")
    return p


def main(argv: list[str] | None = None) -> int:
    arguments = parser().parse_args(argv)
    user, mine = gpu_jobs.current_user(), machines.mine(gpu_jobs.load_site())
    actions: Mapping[str, Callable[[], int]] = {
        "list": lambda: print("\n".join(map(str, listing(mine, user, now=arguments.now)))) or 0,
        "add": lambda: add(arguments, mine, user),
        "test": lambda: int(not test(arguments.name, _known(mine, arguments.name), mine.site)),
        "remove": lambda: remove(arguments, mine),
    }
    try:
        if not NAME.fullmatch(getattr(arguments, "name", "x")):
            raise Refused(f"{arguments.name!r}: a name of letters, digits, _ and -")
        done = actions[arguments.action]()
        if arguments.action != "remove":  # which looks itself
            leaving.settle(mine)
        return done
    except (Refused, SiteError) as error:
        print(f"[pool] REFUSED: {error}", file=sys.stderr)
        return 1


def _known(mine: machines.Mine, name: str) -> machines.Machine:
    found = {**mine.site.remotes, **mine.site.outside}.get(name)
    if found is None:
        raise Refused(mine.problem(name) or f"no machine called {name} (`gpujobs-pool list`)")
    return found


if __name__ == "__main__":
    sys.exit(main())
