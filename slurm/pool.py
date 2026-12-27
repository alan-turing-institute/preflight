#!/usr/bin/env python3
"""The machines your jobs may use, and adding or removing one of your own, without root and without a restart.

    gpujobs-pool list [--now]
    gpujobs-pool add NAME --kind slurm --host H --shared-account yes|no [--root DIR] [--setup LINE] ...
    gpujobs-pool add NAME --kind colab --refuse-repo TEXT ... | --refuse-none [--tool PATH] [--env-file PATH] ...
    gpujobs-pool add NAME --kind cluster --host H --root /DIR [--account A] [--budget N --since DATE] ...   # a slurm that somebody else runs
    ssh HOST gpujobs-pool worker | python3 - install --host HOST --name NAME      # on a machine that accepts no logins: it adds itself
    gpujobs-pool test NAME
    gpujobs-pool measure NAME [--accel KIND] [--level L]
    gpujobs-pool measure --due
    gpujobs-pool remove NAME [--stop] [--forget]
    gpujobs-pool lend NAME --to USER [--credit N[/week|/month]] [--hours N[/week|/month]] [--at-once N] [--until DATE] [--project P]
    gpujobs-pool take-back NAME --from USER [--stop]
    gpujobs-pool who                                                           # what is lent to whom, and what is left
    gpujobs-pool paid JOB|PROJECT now|no|default [--why TEXT]                  # may placed jobs use machines that cost credit

One you add serves only you, until you lend it (`lend.py`). It is kept in a file of yours (`machines.py`); one of the site file is an admin's to change. `measure`
queues a short job that times the machine for the Specifications page; `add` does so by itself where it costs nothing.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import re
import shlex
import subprocess
import sys
import time
import tomllib
from collections.abc import Callable, Generator, Iterator, Mapping
from dataclasses import dataclass
from datetime import date
from enum import StrEnum
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import fetch_record
import gpu_jobs
import leaving
import lend
import machines
import measure
import measuring
import outside_door
import pool_view
import private_machines
import remote
import site_config
import sites_view
import specs
from access import Access
from jobs_view import counted
from outside import book, borrowed, cluster, guard, lenders
from outside.provider import Refused as ServiceRefused
from outside.provider import Unreadable
from placement import record as placed_record
from placement.rules import Paid
from site_config import Node, OutsideKind, Remote, Runs, SiteError

#: A machine's name is a file name, a word of `--site` and part of the notes about it.
NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]*", re.ASCII)
#: Where a Python with PyTorch usually is, beside `python3`: a folder's own environment, in the home or among the projects sent there.
ENVIRONMENTS = ("~/.venv", "~/*/.venv", "{root}/*/.venv")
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
            seen = sites_view.saved(name, sites_view.identity(machine))
            use = sites_view.describe(seen)
            if isinstance(machine, Remote):
                what = f"another slurm, over ssh to {machine.host}"
                use = use if machine.submit_command else "takes no jobs from here: results are fetched"
                use = "\n    ".join([use, *(gpu_jobs.printable(f"through it, --site {name}/{line}") for line in getattr(seen.good, "accounts", ()))])
            else:
                what = f"a slurm cluster somebody else runs, over ssh to {machine.cluster.login.host}" if machine.cluster else f"a service, {machine.kind}"
                use = (f"{len(guard.left_open(name, machine.access.file))} of {counted(machine.max_open, 'machine')} open for your jobs; "
                       f"kinds: {', '.join(a.name for a in machine.accelerators)}; {use}")
        yield f"{name}{f' ({machine.access.title})' if machine.access.title else ''}: {what} ({_owns(machine.access)}); {lend.said(mine.lent[name]) if name in mine.lent else _who(site, machine)}{_leaves(mine, name)}\n    {use}"
    yield from map(lend.offer, machines.offers(mine))
    yield from mine.problems


def accounts(mine: machines.Mine, user: str) -> Iterator[str]:
    """The accounts this user may send jobs to, for another pool of theirs that sends them through this one."""
    for name, there in mine.site.outside.items():
        if there.access.admits(user) and name not in mine.leaving and there.kind is not OutsideKind.PULL:
            limits = f"; {lend.said(mine.lent[name])}" if name in mine.lent else ""
            yield f"{name}: {there.kind}, {', '.join(kind.name for kind in there.accelerators)}{limits}"
    yield from map(lend.offer, machines.offers(mine))


def _owns(access: Access) -> str:
    if owner := borrowed.owner_of(access.file):
        return f"lent by {owner}"
    return Owns.USER if access.file else Owns.SITE


def _leaves(mine: machines.Mine, name: str) -> str:
    return "; being removed, takes no new job" if name in mine.leaving and name not in mine.lent else ""


# -- test ---------------------------------------------------------------------------------------------------------------


def _test_login(there: Remote, run: sites_view.Runner, asks: str = "true") -> Generator[Finding, None, dict[str, str] | None]:
    """Whether the login, its setup and slurm answer; returns what was told by word, `folder` when it may write there, and what the line `asks` adds. None: no answer."""
    folder = f'f={shlex.quote(there.root)}; while [ ! -e "$f" ]; do f=$(dirname "$f"); done; [ -d "$f" ] && [ -w "$f" ] && echo folder'
    asked = remote.there_line(there.setup, f'echo "setup $?"; echo "version $(sinfo -V)"; {folder}; {asks}; true')
    try:
        done = run([*remote.shared_ssh(), there.host, asked], capture_output=True, text=True, check=False, stdin=subprocess.DEVNULL,
                   timeout=there.status_timeout_s)
    except subprocess.TimeoutExpired:
        yield Finding(False, f"ssh {there.host} did not answer within {there.status_timeout_s:g} s")
        return None
    said = " ".join(done.stderr.split())[-sites_view.ERROR_TAIL_CHARS:]
    if done.returncode:
        yield Finding(False, f"ssh {there.host} failed: {said or done.returncode}. Try `ssh -o BatchMode=yes {there.host} true` until it works without a question")
        return None
    told = dict(line.partition(" ")[::2] for line in done.stdout.splitlines())
    yield Finding(True, f"ssh {there.host} answers")
    if there.setup:
        yield Finding(told.get("setup") == "0", f"setup ended with {told.get('setup')}" + ("" if told.get("setup") == "0" else
                      f" (this may be harmless: look whether the lines below are good): {said}"))
    yield Finding(bool(told.get("version")), told.get("version") or "no slurm on the path there: give a --setup line that puts it there")
    return told


def _test_folder(there: Remote, told: Mapping[str, str]) -> Finding:
    return Finding("folder" in told, f"code goes to {there.root}" + ("" if "folder" in told else ", which this login may not write: choose another --root"))


def _test_slurm(name: str, there: Remote, site: site_config.Site, run: sites_view.Runner) -> Iterator[Finding]:
    told = yield from _test_login(there, run, f"{there.submit_command or 'false'} --help 2>/dev/null | grep -q -- --check && echo check")
    if told is None:
        return
    try:
        seen = sites_view.read(name, there, None, site.tuning, now=0.0, run=run)
        yield Finding(True, f"{counted(seen.gpus, 'GPU')}, {counted(seen.cpus, 'core')}; you are {seen.login} there")
    except sites_view.NoAnswer as error:
        yield Finding(False, f"its queue cannot be read: {error}")
    if there.submit_command:
        yield Finding("check" in told, f"`{there.submit_command}` " + ("takes jobs" if "check" in told else
                      "does not run there, or is too old to know --check: install these tools there, or name them with --submit-command"))
    yield _test_folder(there, told)


def _test_cluster(name: str, there: site_config.Outside, run: sites_view.Runner) -> Iterator[Finding]:
    """`sbatch --test-only` queues nothing: it says when such a job would start, or why it is refused."""
    login = there.cluster.login
    provider = lenders.lender(name, there)
    provider.login.works()  # one that was just renewed is tried at once
    told = yield from _test_login(login, run)
    if told is None:
        return
    yield _test_folder(login, told)
    for kind in there.accelerators:
        line = shlex.join(["sbatch", "--test-only", "--time=1", *cluster.asks(there, kind), "--wrap=true"])
        try:
            done = run([*remote.shared_ssh(), login.host, remote.there_line(login.setup, line)], capture_output=True, text=True, check=False, stdin=subprocess.DEVNULL,
                       timeout=login.status_timeout_s)
        except subprocess.TimeoutExpired:
            yield Finding(False, f"{kind.name}: slurm there did not say within {login.status_timeout_s:g} s whether it takes such a job")
            continue
        starts = re.search(r"to start at (\S+)", done.stderr)
        yield Finding(not done.returncode, f"{kind.name}: slurm there takes such a job" + (f", and expects to start it at {starts[1]}" if starts else "") if not done.returncode
                      else f"{kind.name}: slurm there refuses such a job: {' '.join(done.stderr.split())[-sites_view.ERROR_TAIL_CHARS:]}")
    try:
        yield Finding(True, provider.credit().said)
    except Unreadable as error:
        yield Finding(False, f"what is left cannot be read: {error}")


def _test_service(name: str, there: site_config.Outside) -> Iterator[Finding]:
    try:
        provider = lenders.lender(name, there)
        credit = provider.credit()
        yield Finding(True, f"signed in; {credit.said}, {counted(credit.open_machines, 'machine')} open on the account")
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
    findings = _test_slurm(name, found, site, run) if isinstance(found, Remote) else _test_cluster(name, found, run) if found.cluster else _test_service(name, found)
    good = True
    for finding in findings:
        good &= finding.good
        print(gpu_jobs.printable(f"[pool] {name}: {'ok ' if finding.good else 'NOT ok '}{finding.line}"))
    return good


# -- measure ------------------------------------------------------------------------------------------------------------


def find_torch(there: Remote, run: sites_view.Runner = subprocess.run) -> str:
    """The Python there with the newest PyTorch, of the usual places; "" for `python3` itself, or when none has one."""
    code = shlex.quote(measure.TORCH_PACKAGE)
    places = " ".join(f"{place.format(root=there.root)}/bin/python" for place in ENVIRONMENTS)  # not quoted: the shell there fills in ~ and *
    line = f'for p in python3 {places}; do v=$("$p" -c {code} 2>/dev/null) && echo "$v $p"; done; true'
    try:
        done = run([*remote.shared_ssh(), there.host, remote.there_line(there.setup, line)], capture_output=True, text=True, check=False,
                   stdin=subprocess.DEVNULL, timeout=there.status_timeout_s)
    except subprocess.TimeoutExpired:
        return ""
    found = {python: tuple(map(int, re.findall(r"\d+", version.partition("+")[0])))
             for version, _, python in (line.partition(" ") for line in done.stdout.splitlines()) if version[:1].isdigit()}
    newest = [python for python, version in found.items() if version == max(found.values())]
    return "" if "python3" in newest else next(iter(newest), "")


def time_now(target: measuring.Target, site: site_config.Site, level: str) -> None:
    """Queue the timing of one machine, and say what comes next."""
    if isinstance(target.machine, site_config.Outside) and target.machine.spend_required:
        print(f"[pool] it may use at most {measuring.spend(target.machine, target.accelerator):.2f} of the account's credit")
    try:
        entry, new = measuring.order(target, site, level=level)
    except measuring.NotQueued as error:
        raise Refused(f"{target.key} could not be timed: {error}") from None
    if not new:
        print(f"[pool] {target.name}: {measuring.said(entry, target.machine, gpu_jobs.read_queue())}")
        return
    print(f"[pool] {target.key}: job {entry.job}{' there' if isinstance(target.machine, Remote) else ''} times it, about a minute once it starts; "
          "the Specifications page shows what it finds")


def measure_one(name: str, arguments: argparse.Namespace, mine: machines.Mine, user: str) -> int:
    known = _known(mine, name, nodes=True)
    if not measuring.may_time(mine.site, known, user):
        raise Refused(f"{name} stands in the site file, so everybody reads what is measured there: an admin measures it")
    wanted = [target for target in measuring.targets(mine, user) if target.name == name and arguments.accel in {None, target.accelerator}]
    if isinstance(known, site_config.Outside) and not arguments.accel:
        raise Refused(f"--accel is missing: which kind of machine there? {', '.join(kind.name for kind in known.accelerators)}")
    if not wanted:
        raise Refused(f"{name} is not open to you, or has no {arguments.accel} (`gpujobs-pool list`)")
    if isinstance(known, Remote) and not sites_view.saved(name, known.host).good:
        sites_view.refresh(mine.site, [name])  # whether jobs may have a GPU there
    time_now(wanted[0], mine.site, arguments.level)
    return 0


def measure_due(mine: machines.Mine) -> int:
    for line in measuring.settle(mine, time.time()):
        print(gpu_jobs.printable(f"[pool] {line}"))
    return 0


def _time_new(name: str, mine: machines.Mine, user: str) -> None:
    """What `add` does about the speed of the new machine: time it where that costs nothing and nothing alike was timed; else say so."""
    kinds = [target for target in measuring.targets(mine, user) if target.name == name]
    if not kinds:  # results are fetched from there, and no job is sent
        return
    records = specs.load()
    if isinstance(kinds[0].machine, Remote):
        sites_view.refresh(mine.site, [name])
        found = specs.figures(records, kinds[0].key, kinds[0].identity, measuring.now_there(kinds[0])[0], gpus=measuring.has_gpu(kinds[0]))
        if found.own and not found.own.problem:
            print(f"[pool] {name} was timed before; `gpujobs-pool measure {name}` does it again")
        elif found.own or measuring.why_due(found, {}, gpus=measuring.has_gpu(kinds[0])):
            try:
                time_now(kinds[0], mine.site, gpu_jobs.Level.NORMAL)
            except Refused as error:  # the machine is saved all the same
                print(f"[pool] {error}\n[pool] once that is put right: `gpujobs-pool measure {name}`")
        else:
            alike = pool_view.Measured.of(mine, user, ()).titles.get(found.cores.machine, "another machine")
            print(f"[pool] {alike} has the same processor{' and GPU' if found.gpu else ''} and was timed, so its figures are shown for "
                  f"{name}; `gpujobs-pool measure {name}` times it itself")
        return
    known = {record.machine for record in records}
    if missing := [target.accelerator for target in kinds if target.key not in known]:
        print(f"[pool] not timed yet: {', '.join(missing)}. Timing one costs a little credit, so it waits for you: "
              f"`gpujobs-pool measure {name} --accel {missing[0]}`")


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


#: What a cluster's budget is counted in, and what an hour on one of a node's `n` GPUs takes of it.
UNITS: Mapping[str, Callable[[int], float]] = {"node hours": lambda n: 1 / n, "GPU hours": lambda _: 1.0}
#: The columns of a partition that `kinds_there` reads, one line each: its name, its GPUs, a node's cores and memory, its longest time, and its name marked when it is the default.
SINFO = "sinfo -h -e -o '%R|%G|%c|%m|%l|%P'"
_GRES, _LONGEST = re.compile(r"\bgpu:(?:([^:,(]+):)?(\d+)"), re.compile(r"(?:(\d+)-)?(?:(\d+):)?(\d+):(\d+)")
#: The longest job where the cluster sets no limit: a week.
NO_LIMIT_H = 168.0


def _hours(limit: str) -> float:
    """A time limit as sinfo prints it: [days-][hours:]minutes:seconds, or a word for none."""
    found = _LONGEST.fullmatch(limit)
    if not found:
        return NO_LIMIT_H
    days, hours, minutes, seconds = (int(part or 0) for part in found.groups())
    return days * 24 + hours + minutes / 60 + seconds / book.HOUR_S


def kinds_there(host: str, setup: str, rate: Callable[[int], float] | None, run: sites_view.Runner) -> tuple[list[dict[str, object]], float]:
    """The kinds of machine a cluster offers, one GPU with its share of a node each, and the longest a job may take on all of them."""
    remedy = "give the kinds yourself: --set 'accelerators=[{name = \"a100\", runs = \"cuda\", cores = 16, ram_gb = 120, options = [\"--partition=gpu\"]}]'"
    try:
        done = run([*remote.shared_ssh(), host, remote.there_line(setup, SINFO)], capture_output=True, text=True, check=False, stdin=subprocess.DEVNULL,
                   timeout=Remote.status_timeout_s)
    except subprocess.TimeoutExpired:
        raise Refused(f"ssh {host} did not answer within {Remote.status_timeout_s:g} s") from None
    if done.returncode:
        raise Refused(f"ssh {host} could not list what the cluster offers: {' '.join(done.stderr.split())[-sites_view.ERROR_TAIL_CHARS:]}. Try `ssh {host} sinfo`, or {remedy}")
    rows = [(line.split("|") + [""] * 6)[:6] for line in done.stdout.splitlines()]
    # the same nodes in several partitions are one kind: in the default one, else where a job may take longest, and not where jobs are only tried out
    rows.sort(key=lambda row: (not row[5].endswith("*"), -_hours(row[4])))
    kinds: dict[str, dict[str, object]] = {}
    longest, known = NO_LIMIT_H, set()
    for partition, gres, cores, memory, limit, marked in rows:
        if not (cards := _GRES.search(gres)) or (nodes := (cards[0], cores, memory)) in known:
            continue
        known.add(nodes)
        each, name = int(cards[2]), (cards[1] or "gpu").lower()
        name = name if name not in kinds else f"{name}-{partition}"
        if name in kinds:  # a partition of several sorts of nodes: the first stands for it
            continue
        share_gb = int(memory.rstrip("+")) * gpu_jobs.SLURM_MB / gpu_jobs.GB / each
        kinds[name] = {"name": name, "runs": str(Runs.CUDA), "cores": max(int(cores.rstrip("+")) // each, 1), "ram_gb": math.floor(share_gb * 10) / 10,
                       **({"rate": rate(each)} if rate else {}), **({"options": words} if (words := [*([] if marked.endswith("*") else [f"--partition={partition}"]), *([f"--gres=gpu:{cards[1]}:1"] if cards[1] else [])]) else {})}
        longest = min(longest, _hours(limit))
    if not kinds:
        raise Refused(f"slurm at {host} lists no GPU: {remedy}")
    return list(kinds.values()), longest


def _refusals(a: argparse.Namespace) -> list[str]:
    if not a.refuse_repo and not a.refuse_none:
        said = _asked(None, "--refuse-repo TEXT, or --refuse-none", "code or data that must never go there: texts of git remotes or paths, "
                      "separated by commas, or `none`")
        return [] if said == "none" else [text.strip() for text in said.split(",") if text.strip()]
    return a.refuse_repo


def _cluster_of(a: argparse.Namespace, run: sites_view.Runner) -> dict[str, object]:
    """The table of a cluster that somebody else runs. What it offers is read there, unless --set says it."""
    login = {"host": _asked(a.host, "--host", "how ssh reaches it (an alias of ~/.ssh/config, or user@machine)"),
             "root": _asked(a.root, "--root", "an absolute folder there for code and results, on its large disk")}
    own = {"setup": a.setup, "account": a.account, "options": a.sbatch_option, "data_root": a.data_root, "link_max_mb": a.link_max_mb,
           "budget": a.budget, "since": a.since, "unit": a.unit if a.budget else "", "renew_hint": a.renew_hint}
    table: dict[str, object] = {"kind": a.kind, "repos_refused": _refusals(a), "cluster": login | {key: value for key, value in own.items() if value}}
    if "accelerators" not in _set(a.set):
        table["accelerators"], table["session_max_h"] = kinds_there(login["host"], a.setup, UNITS[a.unit] if a.budget else None, run)
    return table


def values_of(arguments: argparse.Namespace, run: sites_view.Runner = subprocess.run) -> dict[str, object]:
    """The table of the new machine, from the options and, on a terminal, the answers."""
    a = arguments
    if a.kind == OutsideKind.PULL:
        try:
            kind = json.loads(a.facts or "")
            kinds = [{key: kind[key] for key in ("name", "runs", "cores", "ram_gb")} | {"rate": 1}]  # so that the account book counts its hours
            if kind["runs"] != Runs.CPU:
                kinds.append({"name": lenders.CORES, "runs": str(Runs.CPU), "cores": max(int(kind["cores"] * CORES_LENT), 1), "ram_gb": round(kind["ram_gb"] * MEMORY_LENT, 1), "rate": 1})
            table: dict[str, object] = PULL_TABLE | {"kind": a.kind, "accelerators": kinds}
        except (ValueError, KeyError, TypeError):
            raise Refused(ADDS_ITSELF) from None
        given: dict[str, object] = {"torch_python": kind.get("torch_python")}
    elif a.kind == SLURM:
        table = {
            "host": _asked(a.host, "--host", "how ssh reaches it (an alias of ~/.ssh/config, or user@machine)"),
            "root": _asked(a.root, "--root", "the folder there for code and results", "gpujobs-sync"),
        }
        shared = _asked(a.shared_account, "--shared-account", "do several people log in there as one user? yes or no").lower()
        if shared not in {"yes", "no"}:
            raise Refused(f"--shared-account {shared}: yes or no")
        table |= {"shared_account": True} if shared == "yes" else {}
        given = {"setup": a.setup, "submit_command": a.submit_command, "status_command": a.status_command, "data_root": a.data_root,
                 "link_max_mb": a.link_max_mb, "my_projects": a.my_project, "my_folders": a.my_folder}
    elif a.kind == OutsideKind.CLUSTER:
        table, given = _cluster_of(a, run), {"max_open": a.max_open}
    else:
        table = {"kind": a.kind, "repos_refused": _refusals(a), "tool": _asked(a.tool, "--tool", "the service's own command", f"~/.local/bin/{a.kind}")}
        renews = _asked(a.renews_day, "--renews-day", "on which day of the month does its credit renew? 1 to 31; just Enter when you do not know, or it does not", "0")
        if not renews.isdecimal():
            raise Refused(f"--renews-day {renews}: the day of the month, 1 to 31, or 0 for not known")
        given = {"env_file": a.env_file, "max_open": a.max_open, "renews_day": int(renews), "use_up_days": a.use_up_days}
    given |= {"title": a.title, "projects": a.project, "ends": a.ends, "torch_python": a.torch_python or given.get("torch_python")}
    return table | {key: value for key, value in given.items() if value} | _set(a.set)


ADDS_ITSELF = ("a machine that accepts no logins adds itself: run on it `ssh HOST gpujobs-pool worker | python3 - install --host HOST --name NAME`, "
               "HOST being how ssh reaches this machine from there")
#: A machine of one's own that fetches its work: nothing to pay, no time limit (D4), and it is soon back after a nap.
#: What such a machine lends to a job without a GPU, beside its owner's own work: the shares the first laptop was given (D22). Its table says it, to be edited.
CORES_LENT, MEMORY_LENT = 0.4, 0.4
PULL_TABLE = {"repos_refused": [], "spend_required": False, "session_max_h": 720, "retry_no_machine_s": 600}


def add(arguments: argparse.Namespace, mine: machines.Mine, user: str, run: sites_view.Runner = subprocess.run) -> int:
    name, path = arguments.name, machines.path_of(arguments.name)
    pull = arguments.kind == OutsideKind.PULL
    if pull and not arguments.worker_key:
        raise Refused(ADDS_ITSELF)
    if path.exists() and pull and name in mine.own and mine.site.outside.get(name, None) and mine.site.outside[name].kind is OutsideKind.PULL:
        outside_door.let_in(name, arguments.worker_key)  # installed again there
        print(f"[pool] {name} was here already; its worker is let in")
        return 0
    if path.exists():
        raise Refused(f"you have a machine called {name} already: change {path}, or `gpujobs-pool remove {name}` first")
    if still := guard.left_open(name, str(path)):  # the guard would ask the new account about it, hear of none, and look no more
        raise Refused(f"{', '.join(still)} may still be open under an account of yours that was called {name}: choose another name")
    table, section = values_of(arguments, run), "remote" if arguments.kind == SLURM else "outside"
    try:
        content = machines.text(section, name, table)
        found = machines.machine(tomllib.loads(content), path, user)
        if isinstance(found, Remote) and not arguments.torch_python and (python := find_torch(found, run)):
            content = machines.text(section, name, table | {"torch_python": python})
            found = machines.machine(tomllib.loads(content), path, user)
        site = machines.add(mine.site, name, found)
    except (SiteError, TypeError, ValueError) as error:
        raise Refused(str(error).removeprefix("site file: ")) from None
    good = pull or test(name, found, site, run)  # its worker has not called yet
    print(f"\n{content}")
    if not good:
        print("[pool] not everything is good yet: see the lines above")
    if not arguments.yes and not _yes(f"Save this as {path}?"):
        raise Refused("nothing was saved" + ("" if sys.stdin.isatty() else ": --yes saves it without a question"))
    if pull:
        outside_door.let_in(name, arguments.worker_key)
    machines.save(name, content)
    print(f"[pool] saved; send a job there with `gpujobs-submit --site {name} ...`, take it out with `gpujobs-pool remove {name}`")
    if good and not pull:
        _time_new(name, machines.mine(gpu_jobs.load_site()), user)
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
    leaving.gone(name)
    print(f"[pool] {name} is gone from your machines")


def remove(arguments: argparse.Namespace, mine: machines.Mine, run: sites_view.Runner = subprocess.run) -> int:
    name = arguments.name
    if name in mine.lent:
        raise Refused(f"{name} is {mine.lent[name].owner}'s; use it or not, as you like")
    if name not in mine.own:
        if why := mine.problem(name):
            raise Refused(f"{why}. Put that right first, so that its jobs can be found")
        if name in mine.site.remotes or name in mine.site.outside:
            raise Refused(f"{name} stands in the site file ({site_config.SITE_FILE}, table [{'remote' if name in mine.site.remotes else 'outside'}.{name}]): "
                          "an admin takes it out there")
        raise Refused(f"you have no machine called {name} (`gpujobs-pool list`)")
    machines.mark_leaving(name)
    if to := lend.end_all(name):
        print(f"[pool] it is no longer lent to {', '.join(to)}")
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


# -- paid ---------------------------------------------------------------------------------------------------------------


def set_paid(what: str, choice: Paid, why: str) -> int:
    """Whether a placed job of this user, or all of a project's, may use machines that cost credit from now on."""
    why = why.strip()
    if choice is Paid.NOW and not why:
        raise Refused("--why is missing: `now` spends credit at once, so say what waits for the result")
    why = why if choice is Paid.NOW else ""
    queue = gpu_jobs.read_queue()
    if queue is None:
        raise Refused("slurm does not answer: try again in a moment")
    with placed_record.alone(wait=True):  # a pass of the placer writes these states too
        placed = placed_record.queued(queue)
        if what.isdecimal():
            chosen, own = [one for one in placed if one.job.job_id == what], str(choice)
            if not chosen:
                raise Refused(f"{what} is no placed job of yours in the queue (`squeue --me`): only a job handed in with --fetch-back and "
                              "without --site is placed")
            done = f"job {what}: paid is {choice}"
        else:
            placed_record.set_project(what, choice)
            chosen, own = [one for one in placed if one.asked.project == what], ""
            done = f"project {what}: paid is {choice}, for {counted(len(chosen), 'job')} in the queue and those handed in later"
        for one in chosen:
            placed_record.save_state(one.folder, dataclasses.replace(one.state, paid=own, paid_why=why, ask=""))
    print(gpu_jobs.printable(f"[pool] {done}; the next pass, within a minute, acts on it"))
    return 0


# -- the command --------------------------------------------------------------------------------------------------------


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="action", required=True)
    show = sub.add_parser("list", help="every machine you may use")
    show.add_argument("--now", action="store_true", help="read the other sites and services afresh instead of showing the last reading")
    show.add_argument("--accounts", action="store_true", help="only the accounts, a line each, for a pool elsewhere that sends jobs through this one")
    new = sub.add_parser("add", help="add a machine or an account of your own")
    new.add_argument("name", metavar="NAME")
    new.add_argument("--kind", required=True, choices=list(OutsideKind), help="slurm: another slurm over ssh that has these tools; cluster: a slurm somebody else runs; else the service")
    new.add_argument("--title", default="", metavar="TEXT", help="what the pages call it (default: NAME)")
    new.add_argument("--host", default=None, help="slurm, cluster: how ssh reaches it")
    new.add_argument("--root", default=None, metavar="DIR", help="slurm, cluster: the folder there for code and results (slurm: default gpujobs-sync; cluster: absolute)")
    new.add_argument("--shared-account", default=None, metavar="yes|no", help="slurm: whether several people log in there as one user")
    new.add_argument("--my-project", action="append", default=[], metavar="P", help="slurm, shared account: a project whose jobs there count as yours")
    new.add_argument("--my-folder", action="append", default=[], metavar="PATH", help="slurm, shared account: a folder there; the jobs that run in it count as yours")
    new.add_argument("--setup", default="", metavar="LINE", help="slurm, cluster: a shell line to run there before its own commands")
    new.add_argument("--submit-command", default="", metavar="TEXT", help="slurm: these tools' submit command there")
    new.add_argument("--status-command", default="", metavar="TEXT", help="slurm: these tools' status command there")
    new.add_argument("--data-root", default="", metavar="DIR", help="slurm, cluster: absolute folder there for data from outside the repository")
    new.add_argument("--link-max-mb", type=float, default=0.0, metavar="N", help="slurm, cluster: the most one submission may send over a link that costs")
    new.add_argument("--account", default="", metavar="A", help="cluster: the account its jobs are charged to (sbatch --account)")
    new.add_argument("--sbatch-option", action="append", default=[], metavar="WORD", help="cluster: a further word for every sbatch, such as --sbatch-option=--qos=long (repeatable)")
    new.add_argument("--budget", type=float, default=0.0, metavar="N", help="cluster: how much your allocation holds, in --unit; its use is counted from --since (default: none)")
    new.add_argument("--since", type=date.fromisoformat, default=None, metavar="YYYY-MM-DD", help="cluster: the day the allocation began")
    new.add_argument("--unit", choices=list(UNITS), default=next(iter(UNITS)), help="cluster: what --budget counts (default: node hours)")
    new.add_argument("--renew-hint", default="", metavar="TEXT", help="cluster: the command that renews a login that expires; a job that waits for it shows it")
    new.add_argument("--tool", default=None, metavar="PATH", help="a service: its own command")
    new.add_argument("--env-file", default="", metavar="PATH", help="a service: your settings for that command")
    new.add_argument("--max-open", type=int, default=0, metavar="N", help="a service, cluster: machines your jobs may have open at once (default: a service 1, a cluster 10, those in its queue counted)")
    new.add_argument("--renews-day", default=None, metavar="N", help="a service: the day of the month its credit renews; shown with it (0: not known)")
    new.add_argument("--use-up-days", type=int, default=0, metavar="N", help="a service whose unused credit is lost when it renews: so many days before, jobs use it as if it cost nothing")
    new.add_argument("--refuse-repo", action="append", default=[], metavar="TEXT", help="a service, cluster: code or data whose git remote or path holds this never goes there")
    new.add_argument("--refuse-none", action="store_true", help="a service, cluster: any code may go there")
    new.add_argument("--project", action="append", default=[], metavar="P", help="only jobs of this project, a name or a folder, may use it (repeatable)")
    new.add_argument("--ends", type=date.fromisoformat, default=None, metavar="YYYY-MM-DD", help="the day it goes; shown with it")
    new.add_argument("--torch-python", default="", metavar="PATH", help="the Python there that has PyTorch, to time the machine with (default: found by "
                     "itself in the usual places)")
    new.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="any other key of its table (site.example.toml), the value as TOML writes it")
    new.add_argument("--worker-key", default="", help=argparse.SUPPRESS)  # these two come from the worker's own installer
    new.add_argument("--facts", default="", help=argparse.SUPPRESS)
    sub.add_parser("worker", help="print the program that lets a machine without logins fetch its jobs (`python3 - install` there)")
    tried = sub.add_parser("test", help="try a machine: is everything there that a job needs?")
    tried.add_argument("name", metavar="NAME")
    timed = sub.add_parser("measure", help="time a machine for the Specifications page")
    which = timed.add_mutually_exclusive_group(required=True)
    which.add_argument("name", nargs="?", metavar="NAME")
    which.add_argument("--due", action="store_true", help="every machine without cost that has no figures, or whose GPU, driver or PyTorch has changed")
    timed.add_argument("--accel", default=None, metavar="KIND", help="a service: which kind of machine; it costs a little credit")
    timed.add_argument("--level", choices=list(gpu_jobs.Level), default=gpu_jobs.Level.NORMAL, help="where the job waits among the others there")
    gone = sub.add_parser("remove", help="take a machine of yours out")
    gone.add_argument("name", metavar="NAME")
    gone.add_argument("--stop", action="store_true", help="cancel the jobs you sent there")
    gone.add_argument("--forget", action="store_true", help="drop it now, and give up what is still there")
    paid = sub.add_parser("paid", help="may a waiting or running job use machines that cost credit")
    paid.add_argument("target", metavar="JOB|PROJECT", help="a number: that job; else all jobs of this project")
    paid.add_argument("choice", type=Paid, choices=list(Paid), help="now: at once when nothing free is left; no: never; default: a cheap kind, after waiting")
    paid.add_argument("--why", default="", metavar="TEXT", help="now: what waits for the result")
    lend.add_parsers(sub)
    for command in (new, gone):
        command.add_argument("--yes", action="store_true", help="do not ask")
    return p


def main(argv: list[str] | None = None) -> int:
    arguments = parser().parse_args(argv)
    user, mine = gpu_jobs.current_user(), machines.mine(gpu_jobs.load_site())
    actions: Mapping[str, Callable[[], int]] = {
        "list": lambda: print("\n".join(map(str, accounts(mine, user) if arguments.accounts else listing(mine, user, now=arguments.now)))) or 0,
        "add": lambda: add(arguments, mine, user),
        "worker": lambda: print(outside_door.WORKER_TEXT.read_text(encoding="utf-8"), end="") or 0,
        "test": lambda: int(not test(arguments.name, _known(mine, arguments.name), mine.site)),
        "measure": lambda: measure_due(mine) if arguments.due else measure_one(arguments.name, arguments, mine, user),
        "remove": lambda: remove(arguments, mine),
        "lend": lambda: lend.lend(arguments, mine, user),
        "take-back": lambda: lend.take_back(arguments, mine, user),
        "who": lambda: print("\n".join(map(gpu_jobs.printable, lend.who(mine)))) or 0,
        "paid": lambda: set_paid(arguments.target, arguments.choice, arguments.why),
    }
    try:
        if arguments.action == "add" and arguments.worker_key and not outside_door.WORKER_KEY.fullmatch(arguments.worker_key):
            raise Refused(f"--worker-key {arguments.worker_key!r}: the line of an ssh public key file")
        plain, _, owner = (getattr(arguments, "name", None) or "x").partition(borrowed.AT)
        if not NAME.fullmatch(plain) or (owner and arguments.name not in mine.lent):
            raise Refused(f"{arguments.name!r}: a name of letters, digits, _ and -")
        done = actions[arguments.action]()
        if arguments.action not in {"remove", "worker"}:  # the first looks itself
            leaving.settle(mine)
        private_machines.tell(machines.own(gpu_jobs.load_site()))
        return done
    except (Refused, ServiceRefused, Unreadable, SiteError, ValueError) as error:
        print(f"[pool] REFUSED: {error}", file=sys.stderr)
        return 1


def _known(mine: machines.Mine, name: str, *, nodes: bool = False) -> Node | machines.Machine:
    found = {**({node.name: node for node in mine.site.nodes} if nodes else {}), **mine.site.remotes, **mine.site.outside}.get(name)
    if found is None:
        raise Refused(mine.problem(name) or f"no machine called {name} (`gpujobs-pool list`)")
    return found


if __name__ == "__main__":
    sys.exit(main())
