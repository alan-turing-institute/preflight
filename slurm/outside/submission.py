"""`submit.py --site NAME` for an outside machine: freeze the work, refuse what cannot run there, and turn the submission
into the small local job that drives it.

Refusals come before anything is written: options that only a slurm site has, a missing cap or result folder, a project or
repository that may not leave, a result folder that holds source files, and too little credit.
"""

from __future__ import annotations

import argparse
import os
import re
import shlex
import shutil
import sys
import time
from collections.abc import Callable, Collection, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import command_words
import fetch_record
import gpu_jobs
import remote
import site_config
import sites_view
import specs
from access import git, tracked
from site_config import Runs

from outside import book, environment, files, lenders
from outside.arrivals import refuse_programs, unfit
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


@dataclass(frozen=True)
class Parcel:
    """What a submission ships, wherever it goes."""

    plan: remote.Plan
    folders: tuple[tuple[str, str], ...]  # `Work.fetch`
    workdir: str
    carried: tuple[tuple[str, str, str], ...] = ()  # `Work.carried`


@dataclass(frozen=True)
class Words:
    """The command as it is run on one machine."""

    command: tuple[str, ...]
    python: tuple[str, ...]  # `Work.python`
    check: str


def add_arguments(p: argparse.ArgumentParser) -> None:
    p.add_argument("--accel", default=None, metavar="A[,B]",
                   help="with --site and an outside machine ([outside.NAME] in the site file): the kinds of machine the job may "
                        "use, the preferred first")
    p.add_argument("--spend", action="append", default=[], metavar="N|NAME=N",
                   help="with an outside machine: the most the job may use, in that service's own unit; it is stopped there when "
                        "it is used up (a limit, not an estimate). NAME=N: at that service only, for a job that may run on several")
    p.add_argument("--setup", default="", metavar="CMD",
                   help="with an outside machine: a shell line run once on each fresh machine, in the project folder, before the command")


def refuse_private(site: site_config.Outside, name: str, project: str, repo: Path, data: Iterable[Path], results: Iterable[Path]) -> None:
    """Code and data that may not go there: by the project's name, by the repository's git remotes, and by real paths, so
    that the same repository under another project name is refused too."""
    if project in site.projects_refused:
        raise Refused(f"project {project} may not go to {name} (projects_refused in the site file)")
    if not site.repos_refused:
        return

    def where(path: Path) -> str:
        """Its real path, and the remotes of the repository it lies in and of those that lie in it."""
        checkouts = (path, *(found.parent for found in path.rglob(".git")))
        return "\n".join((str(path.resolve()), *(git(at, "remote", "-v") for at in checkouts)))

    places = {"the repository's git remotes": git(repo, "remote", "-v"), "--repo": str(repo.resolve()), **{f"--data {path}": where(path) for path in data},
              **{f"the result folder {path}": where(path) for path in results}}  # sent there too, for a job that resumes
    for what, text in places.items():
        for refused in site.repos_refused:
            if refused.lower() in text.lower():
                raise Refused(f"{what} holds {refused!r}, which may not go to {name} (repos_refused in the site file)")


def refuse_source_folders(repo: Path, folders: Iterable[str], code: Iterable[str]) -> None:
    """A machine there writes into the --fetch-back folders here, so none may hold code: neither files git tracks nor files
    the job itself imports."""
    for folder in folders:
        code_there = tracked(repo, folder) or [name for name in code if Path(name).is_relative_to(folder)]
        if code_there:
            raise Refused(f"--fetch-back {folder}: it holds source files ({code_there[0]}), which that machine could then "
                          "overwrite here. Write the results to a folder of their own")


def enough(credit: Credit, spend: float | None, promised: float) -> str:
    """The line that says what is left; raises `Refused` when the job cannot be paid for."""
    free = credit.left - promised
    said = f"{credit.said}, {promised:.2f} promised to jobs already queued"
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


def spends(given: Iterable[str]) -> dict[str, float]:
    """`--spend`, by the service it holds for; "" holds for every other one."""
    found = {}
    for text in given:
        name, _, number = text.rpartition("=")
        try:
            most = float(number)
        except ValueError:
            most = float("nan")
        if not 0 < most < float("inf"):
            raise Refused(f"--spend {text}: a number above 0")
        found[name] = most
    return found


def new_id(name: str) -> str:
    return f"{re.sub(r'[^A-Za-z0-9_.-]', '_', name)}-{time.strftime('%Y%m%d-%H%M%S')}-{os.getpid()}"


#: A `--setup` line in which `uv` makes the project's own environment, and what makes it another one than `.venv` at the top of the project.
_UV_SYNC, _ELSEWHERE = re.compile(r"\buv\s+sync\b"), re.compile(r"UV_PROJECT_ENVIRONMENT|--active\b|--project\b|--directory\b")
#: Where that environment's Python is (docs.astral.sh/uv, "Project environment").
UV_PYTHON = ".venv/bin/python"


def makes_environment(setup: str) -> bool:
    return bool(_UV_SYNC.search(setup)) and not _ELSEWHERE.search(setup)


def made_python(setup: str, repo: Path, workdir: Path) -> str:
    """The Python of the environment `--setup` makes there, from the job's folder; "" when it makes none."""
    return os.path.relpath(repo / UV_PYTHON, workdir) if makes_environment(setup) else ""


def uv_files(setup: str, repo: Path) -> list[str]:
    """The files of the project that uv reads there, which no program imports: where it has a lock file, or `--setup` makes its environment."""
    return environment.project_files(repo) if makes_environment(setup) or (repo / environment.LOCK).is_file() else []


def parcel(arguments: argparse.Namespace) -> Parcel:
    """The files, data and result folders; refuses what cannot be shipped, and a result folder that holds code."""
    try:
        more = uv_files(arguments.setup or "", remote.checkout(arguments))
        arguments = argparse.Namespace(**{**vars(arguments), "also": list(dict.fromkeys([*(getattr(arguments, "also", None) or ()), *more]))})
        shipped = remote.plan(arguments, SimpleNamespace(data_root="there"))  # where it lands is the machine's own business
        folders = remote.fetch_folders(arguments)
    except remote.RemoteRefused as error:
        raise Refused(str(error)) from None
    workdir = arguments.workdir.resolve()
    if not workdir.is_relative_to(shipped.repo):
        raise Refused(f"--workdir {workdir} is outside --repo {shipped.repo}: the command runs from the same place there")
    refuse_source_folders(shipped.repo, [inside for inside, _ in folders], shipped.files)
    for _, here in folders:
        refuse_programs(Path(here))
    return Parcel(shipped, tuple(folders), str(workdir.relative_to(shipped.repo)))


def brings_its_own(arguments: argparse.Namespace) -> bool:
    """Whether the submitter of a job for one named machine sees to its Python there: with `--setup` or `--remote-python`, or a command that starts
    with the whole path of a Python this machine does not have."""
    word = Path(arguments.command[command_words.program_index(arguments.command)])
    return bool(arguments.setup or arguments.remote_python or (word.is_absolute() and not word.exists()) or not word.name.startswith(remote.INTERPRETER_PREFIX))


@dataclass(frozen=True)
class Build:
    """The environment of a job that another site's `submit.py` queues, built in the project's folder there before."""

    line: str  # the shell line that builds it, from the login's home
    program: str  # its standard input
    words: Words
    files: tuple[str, ...]  # sent with the code
    lines: tuple[str, ...]  # what to tell the submitter


def build_for(arguments: argparse.Namespace, site: site_config.Site) -> Build | None:
    """None when the job needs none, or its submitter sees to it."""
    try:
        there = site.remotes.get(arguments.site)
        if there is None or arguments.onward or not arguments.repo or brings_its_own(arguments):  # an account of that site's gets it from the tools there
            return None
        shipped, workdir, runs = remote.plan(arguments, there), arguments.workdir.resolve(), Runs.CUDA if arguments.gpus else Runs.CPU
        if not workdir.is_relative_to(shipped.repo):
            return None  # `remote.submit` refuses it
        recipe = recipe_of(arguments.command, shipped, str(workdir.relative_to(shipped.repo)), runs, system_of(arguments.site, there, ""))
    except (remote.RemoteRefused, ValueError) as error:
        raise Refused(str(error)) from None
    if recipe is None:
        return None
    words = words_there(arguments.command, arguments.check or "", recipe.python(shipped.repo, workdir, runs))
    line = environment.line("python3", recipe.text(runs), remote.project_root(there, arguments.project))
    return Build(line, environment.THERE.read_text(encoding="utf-8"), words, recipe.files, tuple(not_locked([recipe])))


def recipe_of(command: Sequence[str], plan: remote.Plan, workdir: str, runs: Runs, system: str) -> environment.Recipe | None:
    """The environment to build for the job on a machine whose accelerator runs that, on that system (`specs.Facts.system`, "" when not known);
    None for a job that needs none. Raises `Refused` when that machine cannot have it."""
    try:
        if not Path(command[command_words.program_index(command)]).name.startswith(remote.INTERPRETER_PREFIX):
            return None  # another program would run with the machine's own packages: `words_there` asks for --remote-python
    except ValueError as error:
        raise Refused(str(error)) from None
    recipe = environment.of(plan.repo, tuple(plan.files), tuple(plan.roots), tuple(command), plan.repo / workdir)
    if recipe and (missing := environment.without_build(recipe, plan.repo, system, runs)):
        raise Refused(f"{missing} has no build for its system ({system}) in {environment.LOCK}")
    return recipe


def not_locked(recipes: Collection[environment.Recipe | None]) -> list[str]:
    """What to tell the submitter of packages that only this machine has."""
    away = sorted({name for recipe in recipes if recipe for name in recipe.away})
    names = sorted({name for recipe in recipes if recipe for name in recipe.not_locked})
    return [f"{', '.join(names)}: the code imports it and {environment.LOCK} does not hold it, so no other machine has it. If the job uses it: uv add {' '.join(names)}"] * bool(names) + [
        f"{', '.join(away)}: {environment.LOCK} takes it from a folder outside the repository, which no other machine has. If the job uses it, name its git address in {environment.PROJECT_FILE}"] * bool(away)


def system_of(name: str, there: site_config.Remote | site_config.Outside, kind: str) -> str:
    """The system and processor of a machine, "" when they are not known."""
    good = sites_view.saved(name, sites_view.identity(there)).good
    known = good.facts if isinstance(good, sites_view.Reading) else None
    kind = kind if isinstance(there, site_config.Outside) else ""
    found = specs.figures(specs.load(), specs.key(name, there, kind), specs.identity(name, there, kind), known).facts
    return found.system if found else ""


def refuse_private_parcel(there: site_config.Outside, name: str, project: str, sent: Parcel) -> None:
    plan = sent.plan
    refuse_private(there, name, project, plan.repo, [*(plan.repo / d for d in plan.data), *(parent / d for parent, d in plan.outside), *(Path(parent, name) for _, parent, name in sent.carried)],
                   [Path(here) for _, here in sent.folders])


def words_there(command: list[str], check: str, python: str, *, named: str = "", translate: Callable[[str], str] = str, translate_word: Callable[[str], str] | None = None, home_there: str = "") -> Words:
    """The command, and its check, for a machine with another Python than this one: the word that starts Python is replaced, in both, by
    `named` (`--remote-python`) or else by the machine's own `python`. Raises `Refused` when no word is a Python and none is named.
    `translate`: what the check calls the folders of this machine there, `translate_word` what each other word of the command does. `home_there`: the folder that `~` is to mean for the program."""
    try:
        at = command_words.program_index(command)
    except ValueError as error:
        raise Refused(str(error)) from None
    word, use, each = command[at], named or python, translate_word or translate
    home = use.startswith("~/")  # the login's home there: a shell has to say where that is
    first = ("env", f"HOME={home_there}") if home_there else ()  # after the shell has found Python in the login's own home
    there = ("sh", "-c", f'exec {shlex.join(first)} "$HOME"/{shlex.quote(use[2:])} "$@"', remote.INTERPRETER_PREFIX) if home else (*first, use)
    if not Path(word).name.startswith(remote.INTERPRETER_PREFIX):
        if not named:
            raise Refused(f"the command starts with {word!r}, not a Python: --remote-python NAME=PATH names the Python its imports are checked with there")
        return Words((*first, *map(each, command)), there, f"{shlex.join(first)} {translate(check)}" if first and check else translate(check))
    shown = f'{shlex.join(first)} "$HOME"/{shlex.quote(use[2:])}'.strip() if home else shlex.join([*first, use])
    pieces = re.split(rf"(?<![\w./-]){re.escape(word)}(?![\w./-])", check)
    before = tuple(map(each, command[:at]))
    return Words((*before, *there, *map(each, command[at + 1:])), (*before, *there), shown.join(map(translate, pieces)))


def work_of(arguments: argparse.Namespace, name: str, there: site_config.Outside, sent: Parcel, words: Words, *, work_id: str, code: Path,
            kinds: tuple[str, ...], spend: float | None, built: str = "", **more: object) -> Work:
    """`built`: `Work.environment`."""
    plan = sent.plan
    return Work(
        id=work_id, project=arguments.project, site=name, command=words.command, accelerators=kinds, code=code, files=tuple(plan.files),
        roots=tuple(plan.roots), names=tuple(plan.names), python=words.python, repo=plan.repo, workdir=sent.workdir, data=tuple(plan.data),
        data_outside=tuple((str(parent), d) for parent, d in plan.outside), data_env=arguments.data_env or "", fetch=sent.folders,
        setup=arguments.setup, spend=spend, resumes=arguments.job_class == gpu_jobs.JobClass.RESUME, machine_file=there.access.file, carried=sent.carried,
        environment=built, **more)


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
    given = spends(arguments.spend)
    if other := set(given) - {"", name}:
        raise Refused(f"--spend {', '.join(sorted(other))}=...: this job goes to {name}")
    spend = given.get(name, given.get(""))
    if there.spend_required and spend is None:
        raise Refused(f"--spend is required for {name}: the most this job may use; it is stopped there when that is used up")
    if not arguments.fetch_back:
        raise Refused(f"--fetch-back is required for {name}: the folder of --repo the job writes its results to. The machine is "
                      "given back when the job ends, with everything on it")
    try:
        python = remote.interpreter(arguments)
    except remote.RemoteRefused as error:
        raise Refused(str(error)) from None
    sent = parcel(arguments)
    if why := unfit(Path(here) for _, here in sent.folders):
        raise Refused(why)
    refuse_private_parcel(there, name, arguments.project, sent)
    runs, recipe = there.accelerator(wanted[0]).runs, None
    words = Words(tuple(arguments.command), tuple(python), "")
    if not brings_its_own(arguments) and (recipe := recipe_of(arguments.command, sent.plan, sent.workdir, runs, system_of(name, there, wanted[0]))):
        words = words_there(arguments.command, "", recipe.python(sent.plan.repo, sent.plan.repo / sent.workdir, runs))
    provider = lender(name, there)
    work_id = new_id(arguments.name)
    folder = files.site_dir(name) / work_id
    work = work_of(arguments, name, there, sent, words, work_id=work_id, code=folder / "code",
                   kinds=wanted, spend=spend, built=recipe.text(runs) if recipe else "")
    try:
        refuse_not_offered(provider, name, wanted)
        said = enough(provider.credit(), work.spend, rivals() if rivals else promised(name))
    except Unreadable as error:
        raise Refused(f"what {name} has for this account could not be read, so nothing is queued: {error}") from None
    if not dry_run:
        freeze(work)
    lines = ((f"{len(work.files)} code file(s) frozen now; they and {len(work.data) + len(work.data_outside)} data folder(s) are sent "
             f"when a machine opens: {', '.join(wanted)}"), said, *not_locked([recipe]))
    return Prepared(work, folder, [sys.executable, str(RUNNER), str(folder / "work.json")], lines)


def freeze(work: Work) -> None:
    """Copy the import closure and save the record: what was checked now is what runs there, whatever is edited meanwhile."""
    freeze_code(work.code, work.repo, work.files)
    files.save_work(work)


def freeze_code(code: Path, repo: Path, names: Iterable[str]) -> None:
    code.mkdir(parents=True, mode=fetch_record.PRIVATE_DIR)
    code.parent.chmod(fetch_record.PRIVATE_DIR)
    for name in names:
        target = code / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(repo / name, target)


def promised(name: str) -> float:
    """What this user's jobs already queued for the site may still use."""
    from outside.slurm_job import SlurmJob

    rivals = SlurmJob("0", Path(), name).rivals()
    return book.promised(book.read(book.path_of(name)).values(), {r.work: r.spend for r in rivals if r.spend is not None})
