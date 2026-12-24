"""`submit.py --site NAME` for an outside machine: freeze the work, refuse what cannot run there, and turn the submission
into the small local job that drives it.

Refusals come before anything is written: options that only a slurm site has, a missing cap or result folder, a project or
repository that may not leave, a result folder that holds source files, and too little credit.
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import sys
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import fetch_record
import gpu_jobs
import remote
import site_config
from access import git

from outside import book, files, lenders
from outside.provider import Credit, Provider, Refused, Unreadable, Work

RUNNER = Path(__file__).resolve().parent.parent / "outside_run.py"
#: What the driver job asks of this node: it copies files and looks at the machine now and then.
DRIVER_CPUS, DRIVER_MEM = 1, "1G"
#: Options that shape a job on slurm's own nodes; the machine there fixes these.
SLURM_ONLY = {"gpu": "--gpu", "gpus": "--gpus", "mem": "--mem", "cpus": "--cpus", "max_jobs": "--max-jobs", "size": "--size"}
#: Fetch-back options of a slurm site: here results come home all the time and as they are.
FETCH_ONLY = {"fetch_filters": "--fetch-include/--fetch-exclude", "fetch_then": "--fetch-then", "fetch_max_size": "--fetch-max-size",
              "fetch_on": "--fetch-on", "fetch_existing": "--fetch-existing", "fetch_keep_free": "--fetch-keep-free",
              "fetch_wait": "--fetch-wait"}


@dataclass(frozen=True)
class Prepared:
    work: Work
    folder: Path
    command: list[str]  # what the local job runs
    lines: tuple[str, ...]  # what to tell the submitter


def add_arguments(p: argparse.ArgumentParser) -> None:
    p.add_argument("--accel", default=None, metavar="A[,B]",
                   help="with --site and an outside machine ([outside.NAME] in the site file): the kinds of machine the job may "
                        "use, the preferred first")
    p.add_argument("--spend", type=float, default=None, metavar="N",
                   help="with an outside machine: the most the job may use, in that service's own unit; it is stopped there when "
                        "it is used up (a limit, not an estimate)")
    p.add_argument("--setup", default="", metavar="CMD",
                   help="with an outside machine: a shell line run once on each fresh machine, in the project folder, before the command")


def refuse_private(site: site_config.Outside, name: str, project: str, repo: Path, data: Iterable[Path], results: Iterable[Path]) -> None:
    """Code and data that may not go there: by the project's name, by the repository's git remotes, and by real paths, so
    that the same repository under another project name is refused too."""
    if project in site.projects_refused:
        raise Refused(f"project {project} may not go to {name} (projects_refused in the site file)")
    places = {"the repository's git remotes": git(repo, "remote", "-v"), "--repo": str(repo.resolve()),
              **{f"--data {path}": str(path.resolve()) for path in data},
              **{f"the result folder {path}": str(path.resolve()) for path in results}}  # sent there too, for a job that resumes
    for what, text in places.items():
        for refused in site.repos_refused:
            if refused.lower() in text.lower():
                raise Refused(f"{what} holds {refused!r}, which may not go to {name} (repos_refused in the site file)")


def refuse_source_folders(repo: Path, folders: Iterable[str], code: Iterable[str]) -> None:
    """A machine there writes into the --fetch-back folders here, so none may hold code: neither files git tracks nor files
    the job itself imports."""
    for folder in folders:
        tracked = git(repo, "ls-files", "--", folder).splitlines()
        mine = [name for name in code if Path(name).is_relative_to(folder)]
        if tracked or mine:
            raise Refused(f"--fetch-back {folder}: it holds source files ({(tracked or mine)[0]}), which that machine could then "
                          "overwrite here. Write the results to a folder of their own")


def enough(credit: Credit, spend: float | None, promised: float) -> str:
    """The line that says what is left; raises `Refused` when the job cannot be paid for."""
    free = credit.left - promised
    said = f"{credit.left:.2f} {credit.unit} left, {promised:.2f} of them promised to jobs already queued"
    if free <= 0 or (spend is not None and free < spend):
        raise Refused(f"too little credit: {said}" + (f", and this job may use {spend:g}" if spend is not None else "")
                      + ". Lower --spend, wait for the service to fill it up, or run it elsewhere")
    return said


def refuse_not_offered(provider: Provider, name: str, wanted: Iterable[str]) -> None:
    """Refuse a kind the service does not give this account, now rather than when the job's turn comes."""
    offered = provider.offered()
    if offered is not None and (missing := [kind for kind in wanted if kind not in offered]):
        raise Refused(f"{name} does not offer {', '.join(missing)} to this account now (it offers {', '.join(sorted(offered)) or 'nothing'}): "
                      "leave it out of --accel")


def prepare(arguments: argparse.Namespace, site: site_config.Site, *, dry_run: bool,
            lender: Callable[[str, site_config.Outside], Provider] = lenders.lender,
            rivals: Callable[[], float] | None = None) -> Prepared:
    name = arguments.site
    there = site.outside[name]
    for options in (SLURM_ONLY, FETCH_ONLY):
        for dest, flag in options.items():
            if getattr(arguments, dest, None):
                raise Refused(f"{flag} does not go with {name}: " + ("the machine there fixes it; choose one with --accel"
                              if options is SLURM_ONLY else "every --fetch-back folder comes home while the job runs"))
    known = ", ".join(a.name for a in there.accelerators)
    wanted = tuple(dict.fromkeys(a.strip() for a in (arguments.accel or "").split(",") if a.strip()))
    if not wanted or any(there.accelerator(a) is None for a in wanted):
        raise Refused(f"--accel {arguments.accel or ''}: name one or more of {known}, the preferred first")
    if arguments.spend is not None and not 0 < arguments.spend < float("inf"):
        raise Refused(f"--spend {arguments.spend:g}: a number above 0")
    if there.spend_required and arguments.spend is None:
        raise Refused(f"--spend is required for {name}: the most this job may use; it is stopped there when that is used up")
    if not arguments.fetch_back:
        raise Refused(f"--fetch-back is required for {name}: the folder of --repo the job writes its results to. The machine is "
                      "given back when the job ends, with everything on it")
    try:
        shipped = remote.plan(arguments, SimpleNamespace(data_root="there"))  # where it lands is the machine's own business
        folders = remote.fetch_folders(arguments)
        python = remote.interpreter(arguments)
    except remote.RemoteRefused as error:
        raise Refused(str(error)) from None
    workdir = arguments.workdir.resolve()
    if not workdir.is_relative_to(shipped.repo):
        raise Refused(f"--workdir {workdir} is outside --repo {shipped.repo}: the command runs from the same place there")
    refuse_private(there, name, arguments.project, shipped.repo,
                   [*(shipped.repo / d for d in shipped.data), *(parent / d for parent, d in shipped.outside)],
                   [Path(here) for _, here in folders])
    refuse_source_folders(shipped.repo, [inside for inside, _ in folders], shipped.files)
    provider = lender(name, there)
    work_id = f"{re.sub(r'[^A-Za-z0-9_.-]', '_', arguments.name)}-{time.strftime('%Y%m%d-%H%M%S')}-{os.getpid()}"
    folder = files.site_dir(name) / work_id
    work = Work(
        id=work_id, project=arguments.project, site=name, command=tuple(arguments.command), accelerators=wanted, code=folder / "code",
        files=tuple(shipped.files), roots=tuple(shipped.roots), names=tuple(shipped.names), python=tuple(python), repo=shipped.repo,
        workdir=str(workdir.relative_to(shipped.repo)), data=tuple(shipped.data),
        data_outside=tuple((str(parent), d) for parent, d in shipped.outside), data_env=arguments.data_env or "",
        fetch=tuple(folders), setup=arguments.setup, spend=arguments.spend, resumes=arguments.job_class == gpu_jobs.JobClass.RESUME,
        machine_file=there.access.file)
    try:
        refuse_not_offered(provider, name, wanted)
        said = enough(provider.credit(), work.spend, rivals() if rivals else promised(name))
    except Unreadable as error:
        raise Refused(f"what {name} has for this account could not be read, so nothing is queued: {error}") from None
    if not dry_run:
        freeze(work)
    lines = ((f"{len(work.files)} code file(s) frozen now; they and {len(work.data) + len(work.data_outside)} data folder(s) are sent "
             f"when a machine opens: {', '.join(wanted)}"), said)
    return Prepared(work, folder, [sys.executable, str(RUNNER), str(folder / "work.json")], lines)


def freeze(work: Work) -> None:
    """Copy the import closure and save the record: what was checked now is what runs there, whatever is edited meanwhile."""
    work.code.mkdir(parents=True, mode=fetch_record.PRIVATE_DIR)
    work.code.parent.chmod(fetch_record.PRIVATE_DIR)
    for name in work.files:
        target = work.code / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(work.repo / name, target)
    files.save_work(work)


def promised(name: str) -> float:
    """What this user's jobs already queued for the site may still use."""
    from outside.slurm_job import SlurmJob

    rivals = SlurmJob("0", Path(), name).rivals()
    return book.promised(book.read(book.path_of(name)).values(), {r.work: r.spend for r in rivals if r.spend is not None})
