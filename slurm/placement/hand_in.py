"""`submit.py --fetch-back OUT` without `--site`: a job for the best machine that can take it. What is asked is frozen, each machine
this user may use is judged, and the job is queued in the shape its first place needs; from then on `placer.py` looks after it.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import itertools
import os
import re
import shlex
import subprocess
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import command_words
import gpu_jobs
import machines
import remote
import site_config
import sites_view
import slurm_release
from access import git
from outside import book, carried, environment, files, lenders, submission
from outside.arrivals import unfit
from outside.provider import DATA, PROJECT, Refused, Work
from outside.slurm_job import submissions
from site_config import Remote, Runs

from placement import places, record, rules
from placement.placer import Choice, points_at, ready, settle
from placement.places import Now, Option
from placement.record import DRIVER, Asked, Shape, State
from placement.rules import DAY_S, HOUR_S, Network, Paid

#: How the line for a machine that is free, costs nothing and is left out only for how the job is written begins; tools that try a job first look for it.
ONLY_THE_WORDING = "free now, and this job waits only for how it is written"

#: The owner's own words in `--paid-why`: their answer to the question whether credit may be used.
OWNERS_WORDS = re.compile(r"""\bowner:\s*(['"]).+\1""")
#: Options of a job sent to one named site that a placed job cannot have.
NOT_WITH = submission.FETCH_ONLY | {"fetch_to": "--fetch-to", "service": "--service", "anywhere": "--anywhere", "node": "--node", "size": "--size"}
#: The GPUs that code written for NVIDIA's does not run on by itself.
OTHER_GPUS = frozenset({Runs.MPS, Runs.XPU})


def add_arguments(p: argparse.ArgumentParser) -> None:
    p.add_argument("--paid", type=Paid, choices=list(Paid), default=None,
                   help="for a job with --fetch-back and no --site: may it use a machine that costs credit. default: a cheap kind, once it has "
                        "waited (an hour, unless the account's owner says otherwise); now: at once when no machine without a price is free, and it stays there; no: never")
    p.add_argument("--paid-why", default="", metavar="TEXT",
                   help="with --paid now, or a dear kind named with --accel: what waits for the result. The owner's answer goes here too: \"owner: '...'\"")
    p.add_argument("--network", type=Network, choices=list(Network), default=Network.LARGE,
                   help="which timed network the job is most like: small for one that does not keep the GPU busy; it ranks the machines")
    p.add_argument("--card-gb", type=float, default=None, metavar="GB", help="how much of the GPU's own memory the job needs (default: as measured under --name, else all of --mem)")
    p.add_argument("--runs", default=Runs.CUDA.value, metavar="KIND[,KIND]", help=f"the hardware the job's code runs on: {', '.join(Runs)} (default cuda, an NVIDIA GPU)")
    p.add_argument("--same-home", action=argparse.BooleanOptionalAction, default=None,
                   help="on another machine ~ is the home the --data and --fetch-back folders came from (HOME is changed for the job there: what it keeps in its "
                        "own home there, such as a sign-in, is not found). default: when a file of the job names one of those folders as ~/...")
    p.add_argument("--only", default="", metavar="MACHINE[,MACHINE]",
                   help="run only on these: `here`, a machine's name, or NAME@KIND (colab@A100). `here` alone also for a job without --fetch-back: it stays on this machine, "
                        "and no reason is asked")
    p.add_argument("--same-as", default=None, metavar="JOB",
                   help="run only on machines whose GPU (without --gpu: whose processor) is of the type that this earlier job ran on. For a run that is compared with it")
    p.add_argument("--wait-first", default="0", metavar="TIME", help="wait up to this long for the fastest machine that can take the job, before it goes to another (2h)")


#: Those of the options above that a job without a GPU has too.
FOR_ANY = frozenset({"--wait-first", "--same-home", "--only", "--same-as"})


def given_only_here(arguments: argparse.Namespace) -> dict[str, object]:
    """The options above that were given."""
    said = {"--paid": arguments.paid, "--paid-why": arguments.paid_why, "--network": arguments.network is not Network.LARGE, "--card-gb": arguments.card_gb,
            "--runs": arguments.runs != Runs.CUDA, "--wait-first": arguments.wait_first != "0", "--same-home": arguments.same_home is not None, "--only": arguments.only, "--same-as": arguments.same_as}
    return {flag: value for flag, value in said.items() if value}


@dataclass(frozen=True)
class Handed:
    """A placed job, ready to be queued."""

    folder: Path
    asked: Asked
    state: State
    works: Mapping[str, Work]
    choice: Choice
    lines: tuple[str, ...]

    @property
    def site(self) -> str:
        """The machine the job drives first, "" when it starts here or holds itself."""
        return self.choice.to.site if self.choice.to else ""

    @property
    def shape(self) -> Shape:
        return self.asked.here if self.choice.to and not self.site else DRIVER

    @property
    def mark(self) -> str:
        """The name in slurm's mark on the job (`site_config.outside_mark`), "" for a job that starts here."""
        return self.site if self.choice.to else site_config.NOWHERE

    def fields(self) -> dict[str, object]:
        """What the job's own record says of it."""
        found: dict[str, object] = {gpu_jobs.PLACED: {"folder": str(self.folder)}}
        return found | ({gpu_jobs.OUTSIDE: points_at(files.folder_of(self.works[self.site]), self.works[self.site])} if self.site else {})

    def freeze(self) -> None:
        """Keep the one copy of the code, and what was asked. Last the job's own file: without it the folder is nobody's."""
        first = next(iter(self.works.values()), None)
        self.folder.mkdir(parents=True, mode=0o700)
        if first:
            submission.freeze_code(first.code, first.repo, first.files)
        for work in self.works.values():
            files.save_work(work)
        record.save_state(self.folder, self.state)
        record.save_asked(self.folder, self.asked)


def refuse(arguments: argparse.Namespace) -> None:
    """What a placed job cannot ask for, before anything is looked at."""
    for dest, flag in NOT_WITH.items():
        if getattr(arguments, dest, None):
            raise Refused(f"{flag} does not go with --fetch-back without --site: the job runs on the best machine that can take it, and its "
                          "results come home to their own folder all the time. Name one with --site, or leave the option out")
    if arguments.gpus > 1:
        raise Refused("--fetch-back without --site is for a job with one GPU or none: one with several runs here or at the --site it names")
    given = {**given_only_here(arguments), "--accel": arguments.accel, "--spend": arguments.spend}
    if not arguments.gpus and (odd := [flag for flag, value in given.items() if value and flag not in FOR_ANY]):
        raise Refused(f"{', '.join(odd)}: for a job with a GPU. One without (no --gpu) goes to another machine of yours that costs nothing, when it would wait here")
    if arguments.max_jobs and arguments.max_jobs > 1:
        raise Refused("--max-jobs: a job that may run on several machines has a whole GPU on each")
    if arguments.card_gb is not None and not 0 < arguments.card_gb < float("inf"):
        raise Refused(f"--card-gb {arguments.card_gb:g}: a number above 0")


def _guest(arguments: argparse.Namespace, there: machines.Machine, user: str, repo: Path) -> bool:
    """Whether the job goes to this machine as a guest: it is another slurm that takes guests, the job has no GPU and may be taken back, and the
    machine does not take its project as its own. Who may not use the machine at all is never a guest."""
    return (isinstance(there, Remote) and there.guests and not arguments.gpus and arguments.job_class == gpu_jobs.JobClass.RESUME
            and there.access.admits(user) and not there.access.takes(arguments.project, repo))


def top_of(folder: Path) -> Path | None:
    """The git checkout a folder is in, for a job that names no `--repo`."""
    found = git(folder, "rev-parse", "--show-toplevel").strip()
    return Path(found) if found else None


def _words_of(check: str) -> list[str]:
    try:
        return shlex.split(check)
    except ValueError:
        return []


def words_to_find(command: Sequence[str], check: str = "") -> list[str]:
    """The words of a command and of its check without the Python that runs them: each machine has its own."""
    try:
        at = command_words.program_index(command)
    except ValueError:
        at = None
    python = command[at] if at is not None and Path(command[at]).name.startswith(remote.INTERPRETER_PREFIX) else None
    return [*(word for index, word in enumerate(command) if python is None or index != at), *(word for word in _words_of(check) if word != python)]


#: So many of the paths a job's files name are shown.
SHOWN = 5


def _not_found_there(known: carried.Places, in_files: Mapping[str, str], words: Sequence[str]) -> list[str]:
    """Lines for the submitter: folders that the command may name, and the paths in the job's own files, that another machine does not have."""
    named = known.folders_named(words)
    found = [f"{path} ({name})" for path, name in in_files.items()]
    said = [f"note: {', '.join(named)}: in the command, and also {'folders' if len(named) > 1 else 'a folder'} here that do{'' if len(named) > 1 else 'es'} not go. If it is meant: --data, or --fetch-back when the job writes it"] if named else []
    if part := known.folders_in_part(words):
        said.append(f"note: of {', '.join(f'{name} only what git tracks goes ({left} does not)' for name, left in part.items())}. If the job needs the rest: --data")
    if not found:
        return said
    return [*said, (f"note: its files name paths that another machine does not have: {', '.join(found[:SHOWN])}{f' and {len(found) - SHOWN} more' if len(found) > SHOWN else ''}. If this job "
            "uses one: --data DIR sends it, and one named as ~/... is then found; an absolute path goes on the command line instead")]


def _home_there(arguments: argparse.Namespace, known: carried.Places, sent: Sequence[str]) -> tuple[bool, dict[str, str], list[str]]:
    """Whether `~` means this home on another machine; the paths in the job's files that are still not found there; the line that says so when
    nobody asked for it. Without it a job that names a folder it sends as `~/x` looks for it in the home of that machine's own user."""
    in_files = carried.named_in_files(known, sent)
    found = {path: name for path, name in in_files.items() if known.found_from_home(path)}
    same_home = bool(found) if arguments.same_home is None else arguments.same_home
    if not same_home:
        return False, in_files, []
    told = ", ".join(f"{path} ({name})" for path, name in list(found.items())[:SHOWN])
    said = [f"note: on another machine ~ is your home here for this job, because its files name what is sent as {told}. --no-same-home leaves ~ as it is there"]
    return True, {path: name for path, name in in_files.items() if path not in found}, said if arguments.same_home is None else []


def _program(arguments: argparse.Namespace) -> int:
    try:
        return command_words.program_index(arguments.command)
    except ValueError as error:
        raise Refused(str(error)) from None


def _parcel(arguments: argparse.Namespace) -> tuple[submission.Parcel, carried.Places]:
    """What the job takes along, folders outside its repository included, and what its command may call them there."""
    repo, workdir = arguments.repo.resolve(), arguments.workdir.resolve()
    entry, search, packages = arguments.entry, list(arguments.search), []
    if not entry:
        found = carried.entry_of(arguments.command, _program(arguments), workdir, [*(repo / root for root in search), repo / "src"])
        if found is None or not found[0].resolve().is_relative_to(repo):
            raise Refused(f"which script of {repo} the command runs is not clear: name it with --entry (its imports decide which files are sent)")
        entry = str(found[0].resolve().relative_to(repo))
        if found[1] and workdir.is_relative_to(repo):  # `python -m` searches the working folder
            search.append(str(workdir.relative_to(repo)))
        if found[1]:  # Python runs the packages above a module first, which nothing in it need import
            packages = [str(init.relative_to(repo)) for folder in Path(repo / entry).parents if folder.is_relative_to(repo) and (init := folder / "__init__.py").is_file()]
    named = carried.named_files([*arguments.command, *_words_of(arguments.check or "")], repo, workdir)
    alias = Path(os.path.normpath(arguments.repo.absolute()))
    at = {given: _as_named(repo, alias, given) for given in (*arguments.data, *arguments.fetch_back)}
    _refuse_two_readings(arguments, repo, workdir, at)
    plainly = {given for given, path in at.items() if path.is_relative_to(repo) and path.resolve() == path}  # in the repository, through no link
    reads = [] if arguments.data_base or arguments.data_env else [given for given in arguments.data if given not in plainly]
    writes = [given for given in arguments.fetch_back if given not in plainly]
    plain = argparse.Namespace(**{**vars(arguments), "log": None, "repo": repo, "entry": entry, "search": search, "also": [*arguments.also, *named, *packages],  # the log is written here
                                  "data": [given for given in arguments.data if given not in reads], "fetch_back": [given for given in arguments.fetch_back if given not in writes]})
    for read in arguments.data:
        for write in arguments.fetch_back:
            if at[read].resolve().is_relative_to(at[write].resolve()) or at[write].resolve().is_relative_to(at[read].resolve()):
                raise Refused(f"--data {read} and --fetch-back {write} lie in each other: the job would write into what it only reads. Name each folder once "
                              "(a --fetch-back folder is sent too, with what is in it)")
    for one, other in itertools.permutations(dict.fromkeys(arguments.fetch_back), 2):
        if at[one].resolve().is_relative_to(at[other].resolve()):
            raise Refused(f"--fetch-back {one} lies in --fetch-back {other}: name the outer one alone")
    base = Path(os.path.normpath(arguments.data_base.absolute())) if arguments.data_base else None
    if base and (odd := next((given for given, path in at.items() if given in arguments.fetch_back and (path.is_relative_to(base) or base.is_relative_to(path))), None)):
        raise Refused(f"--fetch-back {odd} and --data-base {base} lie in each other, and the data has a folder of its own there: name the data folders with --data alone")
    sent = submission.parcel(plain)
    for given in reads:
        if not at[given].is_dir():
            raise Refused(f"--data {given}: not a folder")
        try:
            remote.refuse_stray_links(at[given], given)
        except remote.RemoteRefused as error:
            raise Refused(str(error)) from None
    for given in writes:
        carried.refuse_written(at[given])

    def inside(path: Path) -> str:
        return str(path.relative_to(repo)) if path.is_relative_to(repo) else carried.landing(path)

    folders = (*sent.folders, *((inside(at[given]), str(at[given].resolve())) for given in writes))
    more = tuple(carried.sent_through_a_link(repo, inside(at[given])) if at[given].is_relative_to(repo) else carried.sent_whole(at[given]) for given in reads)
    both = (*reads, *writes)
    known = carried.Places(
        repo, alias, base=base, workdir=workdir,
        folders=tuple(at[given] for given in both if not at[given].is_relative_to(repo)),
        based=tuple(name for _, name in sent.plan.outside if base),
        sent=(*sent.plan.files, *sent.plan.data, *(inside(at[given]) for given in both), *(name for name, _ in sent.folders)),
        real=tuple(sorted(((at[given].resolve(), f"{PROJECT}/{inside(at[given])}") for given in both), key=lambda one: len(str(one[0])), reverse=True)))
    return dataclasses.replace(sent, folders=folders, carried=more), known


def _as_named(repo: Path, alias: Path, given: str) -> Path:
    """A folder as the job names it; one that is really in the repository by its real path, by whatever link it was named."""
    path = Path(os.path.normpath(alias / Path(given).expanduser()))
    if (real := path.resolve()).is_relative_to(repo):
        return real
    return repo / path.relative_to(alias) if path.is_relative_to(alias) else path


def _refuse_two_readings(arguments: argparse.Namespace, repo: Path, workdir: Path, at: Mapping[str, Path]) -> None:
    """A name after `--data` or `--fetch-back` is read from the repository's top, the same name in the command from the working folder."""
    words = {carried.path_in(word, workdir) for text in words_to_find(arguments.command, arguments.check or "") for word in (text, *carried.words_within(text))}
    for given, path in at.items():
        ours = Path(os.path.normpath(workdir / given))
        if not Path(given).is_absolute() and not given.startswith("~") and ours != path and any(Path(word).is_relative_to(given) for word in words if word):
            raise Refused(f"{given}: after --data and --fetch-back it is {path}, from the top of --repo {repo}, and in the command {ours}, from --workdir. Give the whole path of the one you mean")


def _runs(text: str) -> tuple[Runs, ...]:
    try:
        return tuple(dict.fromkeys(Runs(word.strip()) for word in text.split(",")))
    except ValueError:
        raise Refused(f"--runs {text}: one or more of {', '.join(Runs)}") from None


def runs_of(arguments: argparse.Namespace) -> tuple[Runs, ...]:
    """The hardware that the job's code runs on."""
    return _runs(arguments.runs) if arguments.gpus else (Runs.CPU,)


def _pythons(given: Sequence[str], known: Sequence[str]) -> dict[str, str]:
    found = {}
    for text in given:
        name, _, path = text.partition("=")
        if not path or name not in known:
            raise Refused(f"--remote-python {text}: NAME=PATH, with NAME one of {', '.join(known) or 'your machines (there are none)'}")
        if "$" in path:  # quoted on its way there
            raise Refused(f"--remote-python {text}: no variable is filled in there; write the whole path, or ~/... for a file in the home folder there")
        found[name] = path
    return found


def _named(arguments: argparse.Namespace, there: Mapping[str, machines.Machine], paid: Paid, now: float) -> tuple[str, ...]:
    """The kinds of `--accel`; a dear one, as `--paid now`, says what waits for it."""
    kinds = {kind.name: kind.name in found.cheap or not found.spend_required or found.use_up_until(now) is not None for found in map(lenders.terms, there.values()) for kind in found.accelerators}
    named = tuple(word.strip() for word in (arguments.accel or "").split(",") if word.strip())
    if odd := [name for name in named if name not in kinds]:
        raise Refused(f"--accel {', '.join(odd)}: your machines have {', '.join(kinds)}")
    if (paid is Paid.NOW or not all(kinds[name] for name in named)) and not arguments.paid_why.strip():
        raise Refused("--paid now, and a dear kind named with --accel, need --paid-why 'TEXT': what waits for the result")
    return named


def ran_on(job_id: str, mine: machines.Mine) -> tuple[str, str]:
    """The machine ("": this one) and the kind of it on which an earlier job last began to work."""
    if there := next((found.access.title or name for name, found in mine.site.remotes.items() if any(one.job == job_id for one in sites_view.sent(name, found.host))), ""):
        raise Refused(f"--same-as {job_id}: a job of yours at {there} has that number too, so which one is meant is not clear; name the machines with --only")
    record_ = gpu_jobs.read_sidecar(job_id, gpu_jobs.current_user())
    if record_ is None:
        raise Refused(f"--same-as {job_id}: no job of yours with that number is on record here; name the machines with --only")
    if gpu_jobs.remote_files("jobs", f"{job_id}.json"):
        raise Refused(f"--same-as {job_id}: it ran on a machine that is lent; name it with --node")
    begun, placed = [(float(leg["started_at"]), "", "") for leg in gpu_jobs.legs_here(record_) if leg.get("started_at")], record.of_job(record_)
    try:
        folders = [Path(folder) for folder in record.load_asked(placed).works.values()] if placed else [folder] if (folder := files.of_job(record_)) else []
        begun += [(spell.begun, files.load_work(folder / "work.json").site, spell.accelerator) for folder in folders for spell in files.spells(folder)[1] if spell.begun]
    except (OSError, ValueError, TypeError, KeyError):  # deleted a month after its end (`keep_work_days`)
        if not begun:
            raise Refused(f"--same-as {job_id}: where it ran is not on record any more; name the machines with --only") from None
    if not begun:
        raise Refused(f"--same-as {job_id}: it has not begun to work yet")
    return max(begun)[1:]


def _only(text: str, there: Mapping[str, machines.Machine]) -> tuple[str, ...]:
    """The machines of `--only`, each one that this user has."""
    given = tuple(word.strip() for word in text.split(",") if word.strip())
    known = [places.HERE, *there, *(f"{name}@{kind.name}" for name, found in there.items() if isinstance(found, site_config.Outside) for kind in found.accelerators)]
    if odd := [name for name in given if name not in known]:
        raise Refused(f"--only {', '.join(odd)}: this job's machines are {', '.join(known)}")
    return given


def _asks(arguments: argparse.Namespace, there: Remote, check: str, mem: str | None) -> tuple[str, ...]:
    """The options for the other slurm's own `submit.py`: this job's, less what holds only here."""
    data = DATA if there.storage else there.data_root  # with a storage, the data lands in the run's own folder
    env = ["env", f"{arguments.data_env}={data}"] if arguments.data_env else []
    level = arguments.level if arguments.gpus else gpu_jobs.Level.LOW  # there it takes only what nobody else waits for
    its_own = argparse.Namespace(**{**vars(arguments), "after": [], "max_jobs": None, "check": check, "mem": mem, "size": None, "level": level})
    return tuple(remote.forwarded(its_own, env, there.takes_reading))


class Wording(Refused):
    """The machine takes such jobs, but not with the command line of this one. The message names what to add."""


@contextlib.contextmanager
def _as_written() -> Iterator[None]:
    try:
        yield
    except Refused as why:
        raise Wording(str(why)) from None


def _work(arguments: argparse.Namespace, name: str, there: machines.Machine, sent: submission.Parcel, places_: carried.Places, work_id: str, *, same_home: bool, python: str, spend: float | None, mem: str | None, runs: Sequence[Runs], held: str) -> tuple[Work, environment.Recipe | None]:
    """The job's work at one machine and the environment built for it there (`held`: why its results folder cannot go to any); raises `Refused` with why it cannot go
    there, `Wording` when another command line would do."""
    terms, user = lenders.terms(there), gpu_jobs.current_user()
    guest = _guest(arguments, there, user, sent.plan.repo)
    if not guest and (why := there.access.refusal(name, user, arguments.project, sent.plan.repo)):
        raise Refused(why)
    submission.refuse_private_parcel(terms, name, arguments.project, sent)
    if isinstance(there, Remote) and not (there.data_root or there.storage) and (sent.plan.outside or arguments.data_env):
        raise Refused(f"it has no folder for data from outside the project (data_root in [remote.{name}])")
    if held:
        raise Refused(held)
    with _as_written():
        places_.refuse_left(words_to_find(arguments.command, arguments.check or ""))
    kinds, recipe, workdir = [kind for kind in terms.accelerators if kind.runs in runs], None, sent.plan.repo / sent.workdir
    if not python and arguments.setup:
        python = submission.made_python(arguments.setup, sent.plan.repo, workdir) if isinstance(there, site_config.Outside) else ""
    elif not python and (recipe := submission.recipe_of(arguments.command, sent.plan, sent.workdir, kinds[0].runs, submission.system_of(name, there, kinds[0].name))):
        python = recipe.python(sent.plan.repo, workdir, kinds[0].runs)
    with _as_written():
        words = submission.words_there(arguments.command, arguments.check or "", there.access.torch_python or "python3", named=python, translate=places_.translate,
                                      translate_word=places_.word,
                                      home_there=f"{PROJECT}/{carried.landing(Path.home())}" if same_home else "")
    asks = _asks(arguments, there, words.check, mem) if isinstance(there, Remote) else ()
    work = submission.work_of(arguments, name, terms, sent, words, work_id=work_id, code=record.folder_of(work_id) / record.CODE,
                              kinds=tuple(kind.name for kind in kinds), spend=spend, check="" if asks else words.check, asks=asks, placed=True, guest=guest,
                              built=recipe.text(kinds[0].runs) if recipe else "")
    return work, recipe


def _must_ask(mine: machines.Mine, options: Sequence[Option], works: Mapping[str, Work], project: str, queue: Sequence[gpu_jobs.QueuedJob], now: float) -> str:
    """Why the owner is asked before this job may use credit (`rules.must_ask`), at any service it could pay."""
    tuning = mine.site.tuning
    for name in dict.fromkeys(option.site for option in options if option.place.paid and not option.place.out):
        good = sites_view.saved(name, sites_view.identity(mine.site.outside[name])).good
        if not isinstance(good, sites_view.Balance):
            continue
        entries = list(book.read(book.path_of(name)).values())
        folders = {folder for _, folder in submissions(queue, name) if folder} | {
            Path(one.asked.works[name]) for one in record.queued(queue) if name in one.asked.works and one.state.paid != Paid.NO}
        spends = {work.id: work.spend for folder in folders if (work := files.load_work(folder / "work.json")).project == project and work.spend is not None}
        may_use = book.promised(entries, spends) + (works[name].spend or 0.0)
        used = sum(book.by_project(entries, now - tuning.credit_rate_days * DAY_S).values())
        if why := rules.must_ask(project_may_use=may_use, left=good.credit.left, used=used, over_days=tuning.credit_rate_days,
                                 share=tuning.credit_ask_share, days=tuning.credit_ask_days):
            return f"{name}: {why}"
    return ""


def prepare(arguments: argparse.Namespace, mine: machines.Mine, here: Shape, *, name: str | None, bound: bool, excluded: Sequence[str], log: Path, mem: str | None,
            named_cpus: int | None, queue: Sequence[gpu_jobs.QueuedJob] | None, now: float, seconds: Callable[[str], float]) -> Handed:
    """Judge every machine and choose the first; writes nothing. `name`: the one its earlier runs are known by, None without `--name`.
    `named_cpus`: the cores its user asked for: another machine has its own default, but a job without a GPU is judged by its cores and
    memory here, so it asks for those there too."""
    if queue is None:
        raise Refused("slurm does not answer, so nothing is known of what is free")
    if why := too_old():
        raise Refused(f"--fetch-back without --site: {why}. Name the machine with --site")
    user, site = gpu_jobs.current_user(), mine.site
    there = {each: found for each, found in {**site.remotes, **site.outside}.items()
             if found.access.admits(user) and each not in mine.leaving and (not isinstance(found, Remote) or found.submit_command)}
    runs, paid = runs_of(arguments), arguments.paid or Paid.DEFAULT
    if not arguments.gpus:  # what costs credit is for jobs with a GPU
        there = {each: found for each, found in there.items() if isinstance(found, Remote) or not found.spend_required}
    there = {each: found for each, found in there.items() if any(kind.runs in runs for kind in lenders.terms(found).accelerators)}
    if arguments.setup and not arguments.gpus and not any(isinstance(found, site_config.Outside) or found.guests for found in there.values()):
        raise Refused("--setup: for a job with a GPU. One without (no --gpu) takes it only where a machine starts it from nothing: one that fetches its work, "
                      "or a slurm of yours that takes guests (guests = true)")
    named, spends, pythons = _named(arguments, there, paid, now), submission.spends(arguments.spend), _pythons(arguments.remote_python, list(there))
    if odd := set(spends) - {"", *there}:
        raise Refused(f"--spend {', '.join(sorted(odd))}=...: your machines are {', '.join(there) or 'none'}")
    if arguments.only and arguments.same_as:
        raise Refused("--only and --same-as both say where it may run: give one")
    only = places.of_the_same_kind(mine, there, *ran_on(arguments.same_as, mine), gpu=bool(arguments.gpus)) if arguments.same_as else _only(arguments.only, there)
    if arguments.same_as and not only:
        raise Refused(f"--same-as {arguments.same_as}: what that machine is made of is not known (gpujobs-pool specs tells); name the machines with --only")
    there_asked = argparse.Namespace(**{**vars(arguments), "cpus": named_cpus if arguments.gpus else here.cpus})
    mem = mem if arguments.gpus or mem else f"{here.mem_mb}M"
    (sent, known), work_id = _parcel(arguments), submission.new_id(arguments.name)
    same_home, in_files, home_said = _home_there(arguments, known, sent.plan.files) if there else (False, {}, [])
    works, recipes, out, wording = {}, {}, {}, {}
    held = unfit(Path(here) for _, here in sent.folders)
    for each, found in there.items():
        try:
            works[each], recipes[each] = _work(there_asked, each, found, sent, known, work_id, same_home=same_home, python=pythons.get(each, ""), spend=spends.get(each, spends.get("")), mem=mem, runs=runs, held=held)
        except Refused as error:
            out[each] = str(error)
            if isinstance(error, Wording):
                wording[each] = found
    card_gb, other_gb, split_known = places.needs(name, here.mem_mb or None, arguments.card_gb)
    asked = Asked(work_id, arguments.project, arguments.name, arguments.job_class == gpu_jobs.JobClass.RESUME, here, bound, tuple(sorted(excluded)),
                  {each: str(files.folder_of(work)) for each, work in works.items()}, out, tuple(map(str, runs)), card_gb, other_gb, str(sent.plan.repo),
                  tuple(sent.plan.files), tuple(target for _, target in sent.folders), str(log), arguments.network, named, only, seconds(arguments.wait_first), split_known)
    places.look(mine, {**works, **wording}, now)
    options = Now(mine, queue, now).options(asked, works)
    lines, ask = [*home_said, *_not_found_there(known, in_files, words_to_find(arguments.command, arguments.check or ""))] if works else [], ""
    set_for_all = record.projects()
    state = State(str(arguments.paid or ""), arguments.paid_why.strip(), waiting_since=0.0 if arguments.after else now)
    if record.paid_of(asked, state, set_for_all) is not Paid.NO and not OWNERS_WORDS.search(arguments.paid_why):
        ask = _must_ask(mine, options, works, arguments.project, queue, now)
    if ask:
        lines.append(f"it uses no credit until the owner says so ({ask}). Ask, then: gpujobs-pool paid JOB now|default, or --paid-why \"owner: '...'\"")
    state = dataclasses.replace(state, ask=ask)
    paid = record.paid_of(asked, state, set_for_all)
    choice = settle(options, paid, 0.0, asked.wait_first_s)
    if arguments.after:  # it is given a machine when it could start
        here_too = next(option for option in options if option.place.here)
        choice = Choice(None if here_too.place.out else here_too, (), "it waits for another job")
    if choice.to and choice.to.site:
        works[choice.to.site] = ready(works[choice.to.site], choice.kinds, options, paid)
    waits = not arguments.after and (choice.to is None or bool(choice.to.busy))
    if waits and arguments.gpus and runs == (Runs.CUDA,) and not only:
        lines += another_gpu(mine, arguments.project, sent.plan.repo, asked.total_gb, queue, now)
    if waits and not only and (shut := [name for name, found in wording.items() if Now(mine, queue, now).could_take(name, found, asked)]):
        lines.append(f"{ONLY_THE_WORDING}: " + "; ".join(f"{there[name].access.title or name}: {out[name]}" for name in shut))
    guests = [f"{there[each].access.title or each}: as a guest: nothing of it stays there" for each, work in works.items() if work.guest]
    lines += submission.not_locked(recipes.values())
    if choice.to and choice.to.site and lenders.sends_whole((terms := lenders.terms(there[choice.to.site])).kind):
        lines.append(f"note: {choice.to.place.title} has a queue of its own that it does not show; a job that has not begun there after {terms.sync_every_s // 60} minutes comes back to the line here")
    lines = [*places.table(options, paid, choice.to), *guests, *lines, choice.why]
    return Handed(record.folder_of(work_id), asked, dataclasses.replace(state, why=choice.why), works, choice, tuple(lines))


def too_old() -> str:
    """Why this slurm cannot let a job change machines, "" when it can."""
    try:
        version = slurm_release.installed(subprocess.run)
    except (OSError, SystemExit) as error:
        return str(error)
    return "" if version[:2] >= site_config.RESHAPES else f"slurm {slurm_release.text_of(version)} here cannot take a waiting job's GPU request away, {slurm_release.text_of((*site_config.RESHAPES, 0))} can"


def others(mine: machines.Mine, project: str, place: Path, *, gpu: bool = True) -> list[str]:
    """The user's other machines with an NVIDIA GPU, or without `gpu` those that take a job without one, that take jobs of this project; none
    where a job cannot change machines."""
    user, site = gpu_jobs.current_user(), mine.site
    lent = {name: there for name, there in site.outside.items() if project not in there.projects_refused and (gpu or not there.spend_required)
            and any(kind.runs is (Runs.CUDA if gpu else Runs.CPU) for kind in there.accelerators)}
    slurms = {name: there for name, there in site.remotes.items() if there.submit_command}
    found = [name for name, there in {**slurms, **lent}.items() if name not in mine.leaving and not there.access.refusal(name, user, project, place)]
    return found if found and not too_old() else []


def another_gpu(mine: machines.Mine, project: str, place: Path, total_gb: float | None, queue: Sequence[gpu_jobs.QueuedJob] | None, now: float, *,
                more: str = "") -> list[str]:
    """The line for a waiting job that did not say what its code runs on (`--runs`), while a GPU of another make stands free that costs
    nothing, takes its project and has the memory. `more`: what else such a job must add."""
    user = gpu_jobs.current_user()
    there = {name: found for name, found in mine.site.outside.items() if name not in mine.leaving and project not in found.projects_refused
             and any(kind.runs in OTHER_GPUS for kind in found.accelerators) and not found.access.refusal(name, user, project, place)}
    if not there or total_gb is None or queue is None or too_old():
        return []
    places.look(mine, there, now)
    free = Now(mine, queue, now)
    fit = [(found.access.title or name, kind) for name, found in there.items() if free.stands_free(name, found)
           for kind in found.accelerators if kind.runs in OTHER_GPUS and total_gb <= (kind.memory_gb or kind.ram_gb)]
    if not fit:
        return []
    named = " and ".join(f"{title} ({kind.name}, {places.RUNS_ON[kind.runs]})" for title, kind in fit)
    return [f"free now, and this job waits: {named}. If its code runs there too, and it is not compared with runs on another kind of GPU: --runs {','.join(dict.fromkeys([Runs.CUDA, *(kind.runs for _, kind in fit)]))}{more}"]


def hours_unsaid(project: str, now: float) -> float:
    """How long the project's jobs of the last week ran on this machine because they did not say where else they may run."""
    def silent(record: Mapping[str, object]) -> bool:
        return (record.get("project") == project and float(record.get("submitted_at") or 0) >= now - 7 * DAY_S
                and not any(record.get(said) for said in ("only_here", "local_reason", "fetch_back", "asked_node", "anywhere", gpu_jobs.PLACED, gpu_jobs.OUTSIDE))
                and "may_suspend" not in record and int(record.get("gpus") or 0) <= 1)  # a stand-in of a service, or a job with several GPUs, is not asked

    legs = (leg for record in gpu_jobs.own_records_where(silent) for leg in gpu_jobs.legs_here(record) if leg.get("ended_at") and leg.get("started_at"))
    return sum(float(leg["ended_at"]) - float(leg["started_at"]) for leg in legs) / HOUR_S


def that_cost(site: site_config.Site, names: Sequence[str], now: float) -> list[str]:
    """Those of these machines that cost credit now."""
    return [name for name in names if name in site.outside and site.outside[name].cheap and site.outside[name].use_up_until(now) is None]

