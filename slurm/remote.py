"""Send a job to another site's slurm (`submit.py --site NAME`): sync its code and data, then submit there.

Nothing is queued unless every step before it passed: (1) the import closure of `--entry` is built by
`dgx/assert_code_parity.py` (an import that lives in the repo but sits on no search root is a refusal); (2) the closure's
files and the named `--data` folders are copied with rsync by checksum, so what the other site already holds is skipped;
(3) the closure's checksums are read back from there and must equal this clone's; (4) Python there, from the job's own
folder, must load every first-party name of the closure from the synced folder (`remote_import_check.py`); (5) that
site's own `submit.py` is run over ssh, so its job wrapper, log and jobs page handle the job, and with `--check` it runs
the check there (D47), on the files and data the job will see. A symlink in a `--data` folder that would dangle there
is refused in (1). The queue there is that site's: `status.py --site NAME` runs its status command, and `sites_view.py` keeps
a list of what was sent.

A command there runs after the site's `setup` line (`there_line`), for tools that are not on every shell's path.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shlex
import subprocess
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import command_words
import open_files
import site_config
import transfer

PARITY = Path(__file__).resolve().parent.parent / "dgx" / "assert_code_parity.py"
IMPORT_CHECK = Path(__file__).resolve().parent / "remote_import_check.py"
#: Python names the interpreter by its file name: `python`, `python3`, `python3.12`.
INTERPRETER_PREFIX = "python"
#: How many symlinks one refusal lists.
LISTED_LINKS = 3
SSH = ["ssh", "-o", "BatchMode=yes"]
MB = 10**6  # decimal, as every size shown to people
#: A shared connection stays this long after its last call, so submissions sent one after another use one too.
CONTROL_PERSIST_S = 60
#: `submit.py` options that mean something only on the site that owns the queue, so they are refused with --site.
LOCAL_ONLY = {"node": "--node", "service": "--service", "anywhere": "--anywhere", "suspend": "--suspend", "no_suspend": "--no-suspend", "log": "--log"}


class RemoteRefused(Exception):
    """A step before the job was queued failed; nothing was queued."""


class RemoteUnreachable(RemoteRefused):
    """The other machine could not be reached, or the connection to it broke: nothing is wrong with what was asked."""


class AnswerLost(RemoteUnreachable):
    """The connection broke while the job was being queued: it may be in the queue there, under a number nobody here knows."""


#: Exit codes that speak of the connection, not of the work: ssh's own (ssh(1)), and rsync's for a broken stream, a socket
#: error and the two timeouts (rsync(1)). rsync hands on ssh's.
CONNECTION_FAILED = frozenset({255, 10, 12, 30, 35})
#: ... and when it sent what was still there: a file may vanish while its folder is read (24), as one that is renamed when it is complete.
SENT = frozenset({0, 24})


def sharing(control: Path) -> list[str]:
    """The ssh options with which every call that names the same socket goes through one connection."""
    return ["-o", "ControlMaster=auto", "-o", f"ControlPath={control}", "-o", f"ControlPersist={CONTROL_PERSIST_S}"]


def shared_ssh() -> list[str]:
    """The ssh of a submission and a status read. One submission makes about 14 calls in 10 seconds, and a relay on the
    way to a site may cut new connections after such a burst (measured 2026-12-22), so they share one. The socket is not
    `fetch_back.py`'s, which closes its connection when it ends. Without a private runtime folder each call connects by
    itself: a socket under a guessable name in a folder open to all could be another user's."""
    runtime = os.environ.get("XDG_RUNTIME_DIR")
    if not runtime or not Path(runtime).is_dir():
        return list(SSH)
    return [*SSH, *sharing(Path(runtime) / "gpujobs-submit-%C")]


@dataclass(frozen=True)
class There:
    """Where files go and how to reach it: what `sync`, `verify` and `check_imports` need to know of a machine."""

    host: str  # ssh destination
    ssh: tuple[str, ...]  # the ssh command and its options, the host left out
    data_root: str = ""  # absolute folder there for data from outside the repo
    setup: str = ""  # a shell line run there first (`there_line`)
    link_max_mb: float = 0.0  # the most one `sync` may send; 0 = no limit


def there_of(remote: site_config.Remote) -> There:
    return There(remote.host, tuple(shared_ssh()), remote.data_root, remote.setup, remote.link_max_mb)


def there_line(setup: str, command: str, folder: str = "") -> str:
    """The shell line that runs `command` there: in `folder`, which must exist, after the site's `setup`. What `setup` prints is
    kept out of the command's own output, and how it ends counts for nothing: a file that is sourced may well end on a
    test that is false (`gpujobs-pool test` shows it)."""
    into = f"cd {shlex.quote(folder)} || exit\n" if folder else ""
    # its input is empty: what is piped to the command (the import check) must not be read by `setup`
    return f"{into}{{ {setup}\n}} >&2 </dev/null\n{command}" if setup else f"{into}{command}"


def over_link(need: int, link_max_mb: float) -> str:
    """Why `need` bytes may not go over a link with that limit (`link_max_mb`), "" when they may; the caller adds what to do."""
    if not link_max_mb or need <= link_max_mb * MB:
        return ""
    return f"{need / MB:.1f} MB to copy, and at most {link_max_mb:g} MB at once may go over that link (link_max_mb)"


def _parity():
    spec = importlib.util.spec_from_file_location("assert_code_parity", PARITY)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _run(argv: list[str], what: str, stdin: str | None = None, timeout: float | None = None, env: Mapping[str, str] | None = None, fine: Collection[int] = (0,)) -> str:
    try:
        done = subprocess.run(argv, capture_output=True, text=True, check=False, input=stdin, timeout=timeout, env=env)
    except subprocess.TimeoutExpired:
        raise RemoteUnreachable(f"{what} did not answer within {timeout:g} s") from None
    if done.returncode not in fine:
        kind = RemoteUnreachable if done.returncode in CONNECTION_FAILED else RemoteRefused
        raise kind(f"{what} failed (exit {done.returncode}): {(done.stderr or done.stdout).strip()[:800]}")
    return done.stdout


def pick(site: site_config.Site, name: str) -> site_config.Remote:
    try:
        return site.remotes[name]
    except KeyError:
        known = ", ".join(sorted(site.remotes)) or "none"
        raise RemoteRefused(f"--site {name}: this site's file names no such remote (known: {known}; add [remote.{name}])") from None


@dataclass(frozen=True)
class Plan:
    """What `plan` decided to ship; paths are relative to `repo` unless said otherwise."""

    repo: Path
    files: list[str]  # the code closure
    data: list[str]  # --data folders inside the repo
    outside: list[tuple[Path, str]]  # --data folders outside it, as (parent, name)
    roots: list[str]  # import roots inside the repo, in the order Python meets them
    names: list[str]  # top-level names the closure's files import as


def stray_links(folder: Path) -> list[str]:
    """Symlinks under `folder` that would not resolve inside it once it is copied, as `path -> text`: an absolute one
    (its text is copied, and it names a path of this machine) or a relative one that leaves the folder. rsync copies a
    link, never its target."""
    base = folder.resolve()
    found = []
    for here, dirs, names in os.walk(folder):
        for name in (*dirs, *names):
            path = Path(here, name)
            if path.is_symlink() and (os.path.isabs(os.readlink(path)) or not path.resolve().is_relative_to(base)):
                found.append(f"{path.relative_to(folder)} -> {os.readlink(path)}")
    return found


def refuse_stray_links(folder: Path, given: str) -> None:
    """Refuse a `--data` folder holding a link that would dangle there (2026-11-15: a job died in seconds on a link
    copied without its 487 MB target). Copying each target in would copy it once per link and put it where the project
    never looks for it, so the target is to be named instead, where it belongs."""
    stray = stray_links(folder)
    if stray:
        more = f"; and {len(stray) - LISTED_LINKS} more" if len(stray) > LISTED_LINKS else ""
        raise RemoteRefused(
            f"--data {given}: a symlink would dangle on the other site, because only the link is copied, never what it "
            f"points at ({'; '.join(stray[:LISTED_LINKS])}{more}). Name the folder it points at with --data (with "
            "--data-base and --data-env when that is outside the repo), or put a real copy of the file in the folder"
        )


def checkout(arguments: argparse.Namespace) -> Path:
    """The project's folder, whole; refuses a submission that does not say what is sent."""
    if not arguments.entry or arguments.repo is None:
        raise RemoteRefused("--site needs --repo and --entry: the entry script's imports decide which files are sent")
    return arguments.repo.resolve()


def plan(arguments: argparse.Namespace, remote: site_config.Remote) -> Plan:
    """What to ship, from the arguments. Refuses what cannot be shipped."""
    for dest, flag in LOCAL_ONLY.items():
        if getattr(arguments, dest, None):
            raise RemoteRefused(f"{flag} belongs to the site that owns the queue; it cannot go with --site")
    repo = checkout(arguments)
    parity = _parity()
    entry = repo / arguments.entry
    found = parity.plan_comparison(argparse.Namespace(entry=entry, search=arguments.search, allow_diff=[], also=getattr(arguments, "also", None) or []), repo)
    if found is None:
        raise RemoteRefused("the code closure could not be built (see [parity] above)")
    roots = list(dict.fromkeys(root for root in parity.search_roots(entry.resolve(), repo, arguments.search) if root.is_relative_to(repo)))
    data, outside, folders = [], [], []
    base = arguments.data_base.resolve() if arguments.data_base else None
    for given in arguments.data:
        path = (repo / given).resolve()
        if not path.is_dir() or path == repo:
            raise RemoteRefused(f"--data {given}: not a folder")
        if path.is_relative_to(repo):
            data.append(str(path.relative_to(repo)))
        elif base is not None and path.is_relative_to(base) and path != base:
            outside.append((base, str(path.relative_to(base))))
        elif base is None:
            outside.append((path.parent, path.name))
        else:
            raise RemoteRefused(f"--data {given}: outside --data-base {base}")
        folders.append((path, given))
    if outside and not remote.data_root:
        raise RemoteRefused(f"--data outside {repo} needs data_root in [remote.{arguments.site}] of the site file")
    if arguments.data_env and not remote.data_root:
        raise RemoteRefused(f"--data-env needs data_root in [remote.{arguments.site}] of the site file")
    for path, given in folders:  # the walk reads every folder, so after the refusals that cost nothing
        refuse_stray_links(path, given)
    return Plan(repo, found[1], data, outside, [str(root.relative_to(repo)) for root in roots],
                parity.top_level_names(found[1], repo, roots))


def project_root(remote: site_config.Remote, project: str) -> str:
    return f"{remote.root.rstrip('/')}/{project}"


# rsync --itemize-changes line prefixes (rsync(1), a file format fact): a file sent to the remote ("<f"), received
# here (">f", a pull), or a directory created ("cd"). A push itemizes its files as "<f" only, so counting ">f" alone
# printed "copied 0 changed item(s)" while files were sent (found 2026-11-28).
CHANGED_PREFIXES = ("<f", ">f", "cd")


def _changed_items(itemized: str) -> int:
    """How many files or folders an rsync --itemize-changes listing says were sent, received or created."""
    return sum(1 for line in itemized.splitlines() if line.startswith(CHANGED_PREFIXES))


def sync(
    there: There, root: str, repo: Path, files: list[str], data: list[str], outside: Sequence[tuple[Path, str]] = (), further: Sequence[tuple[str, Path, str]] = ()
) -> int:
    """Copy the files and data folders under `root` there by checksum; returns how many items rsync changed. `further`: folders for another place
    there, as (that place, parent here, name below both). Over a link with a limit the whole is measured first, and too much is refused before
    anything is copied."""
    elsewhere = [*((there.data_root, parent, name) for parent, name in outside), *further]
    folders = [root, *(str(Path(place) / Path(name).parent) for place, _, name in elsewhere)]
    _run([*there.ssh, there.host, f"mkdir -p {shlex.join(folders)}"], f"creating {', '.join(folders)} on {there.host}")
    sources = [f"{repo}/./{name}" for name in files] + [f"{repo}/./{name}/" for name in data]
    rsync = ["rsync", "-a", "--checksum", "--relative", "--itemize-changes", "-e", shlex.join(there.ssh)]
    # rsync given only a destination would list it
    copies = [("rsync", [*rsync, *sources, f"{there.host}:{root}/"])] if sources else []
    # A folder already there, byte for byte, costs a read on each side and no transfer. --no-implied-dirs: the shared
    # folders above the dataset keep their owner, group and mode there.
    copies += [("rsync of data", [*rsync, "--no-implied-dirs", f"{parent}/./{name}/", f"{there.host}:{place}/"]) for place, parent, name in elsewhere]
    if there.link_max_mb:
        plain = {**os.environ, "LC_ALL": "C"}  # for the figures it prints; never for a call whose job would inherit it
        planned = [transfer.planned_bytes(_run([argv[0], "-n", "--stats", *argv[1:]], f"{what}, dry run", env=plain)) for what, argv in copies]
        if None in planned:
            raise RemoteRefused("rsync's dry run reported no size, so whether the copy fits the link (link_max_mb) is not known")
        if over := over_link(sum(planned), there.link_max_mb):
            raise RemoteRefused(f"{over}. Leave the large folders out of --data and bring them there another way: what is there already, "
                                "byte for byte, is not sent again")
    return sum(_changed_items(_run(argv, what, fine=SENT)) for what, argv in copies)


def verify(there: There, root: str, repo: Path, files: list[str]) -> None:
    parity = _parity()
    try:
        found = parity.remote_digests(there.host, root, files, ssh=there.ssh)
    except (RuntimeError, subprocess.TimeoutExpired) as error:  # how the parity tool says that ssh itself failed
        raise RemoteUnreachable(str(error)) from None
    bad = [name for name in files if found.get(name) != parity.digest(repo / name)]
    if bad:
        raise RemoteRefused(f"after the copy, {there.host} still differs on: {', '.join(bad)}")


def interpreter(arguments: argparse.Namespace) -> list[str]:
    """The words that start the job's Python there, for the import check: `--remote-python`, else the command's own
    leading words up to its Python (`python ...`, or `env NAME=value ... python ...`, so the check sees the job's own
    variables such as PYTHONPATH), relative to the job's folder as the command is. Anything else (`uv run`, a shell
    script) is refused, because guessing another interpreter would check the wrong Python."""
    named = getattr(arguments, "remote_python", None)
    if named:
        return [named]
    command = list(arguments.command)
    try:
        lead = command_words.program_index(command)
    except ValueError as exc:
        raise RemoteRefused(f"{exc}; or --remote-python PATH names the Python the job runs there") from None
    if Path(command[lead]).name.startswith(INTERPRETER_PREFIX):
        return command[: lead + 1]
    raise RemoteRefused(
        f"the command starts with {shlex.join(command[:3])!r}, not a Python: --remote-python PATH names the Python the job "
        "runs there (relative to --workdir, e.g. .venv/bin/python), so the import check uses the same one"
    )


def import_check_line(plan_: Plan, python: list[str], to_root: str) -> str:
    """The shell line that reads `remote_import_check.py` on its standard input and runs it, from the job's folder."""
    return shlex.join([*python, "-", json.dumps({"project": to_root, "roots": plan_.roots, "names": plan_.names})])


def check_imports(there: There, inside: str, plan_: Plan, python: list[str], to_root: str) -> None:
    """Refuse when Python there, from the job's folder, would load a first-party name from outside the synced folder
    (`remote_import_check.py`, piped so that site cannot hold a stale copy). `to_root` is the project folder as seen
    from `inside`."""
    _run([*there.ssh, there.host, there_line(there.setup, import_check_line(plan_, python, to_root), inside)],
         f"the import check on {there.host}", IMPORT_CHECK.read_text(encoding="utf-8"))


def require_remote_checks(remote: site_config.Remote) -> None:
    """Refuse when the other site's `submit.py` has no `--check`: it would reject the flag, or (an older script) never
    run the check, and a check that does not run must not look as if it passed."""
    out = _run([*shared_ssh(), remote.host, there_line(remote.setup, f"{remote.submit_command} --help")],
               f"{remote.submit_command} --help on {remote.host}")
    if "--check" not in out:
        raise RemoteRefused(
            f"--check / --no-check: {remote.submit_command} on {remote.host} predates submit-time checks (D47) and would "
            "not run it. Update the preflight checkout on that site to a commit that has `--check` (6950607 added it; "
            "7d2c902 fixed its signal and start-up handling), then submit again"
        )


#: What tools from before `--sent-here` write as the reason for it.
CHOSEN = "chosen-by-its-user"


def chosen_by_its_user(submit_command: str) -> str:
    """Words for a shell line there: that its user chose that site, as its `submit.py` calls it. A job would else be
    refused by that site's own rule (`say_where`, `idle_alternative`), though its user or the placer has chosen the site."""
    return (f"$(case $({submit_command} --help 2>/dev/null) in *--sent-here*) echo --sent-here;; *--local-reason*) echo --local-reason={CHOSEN};; esac)")


def forwarded(arguments: argparse.Namespace, env: list[str] = (), takes_reading: bool = False) -> list[str]:
    """The options the other site's `submit.py` takes, from the parsed ones (the sync options stay here).
    `env` (the job's `env NAME=path` words) prefixes a check so it sees the same data path as the job."""
    out = ["--project", arguments.project, "--what", arguments.what, "--class", arguments.job_class,
           "--name", arguments.name, "--wait-limit", arguments.wait_limit, "--level", str(arguments.level)]
    if arguments.max_jobs:  # unset: that site picks the level itself (its measured one, else the whole card)
        out += ["--max-jobs", str(arguments.max_jobs)]
    if arguments.mem:
        out += ["--mem", arguments.mem]
    if arguments.gpus:
        out += ["--gpus", str(arguments.gpus)]
    if arguments.cpus:
        out += ["--cpus", str(arguments.cpus)]
    for job in arguments.after:  # ids on the other site, where the job queues
        out += ["--after", job]
    if arguments.resume_ok:
        out.append("--resume-ok")
    if getattr(arguments, "size", None):  # sized there, from that site's own runs (D48)
        out += ["--size", *arguments.size]
    if getattr(arguments, "check", None):  # run there (D47), after the copy, on the files and data the job will see
        out += ["--check", f"{shlex.join(env)} {arguments.check}" if env else arguments.check]
    if getattr(arguments, "no_check", None):
        out += ["--no-check", arguments.no_check]
    for option in ("expect", "reading") if takes_reading else ():
        if value := getattr(arguments, option, None):
            out += [f"--{option}", value]
    return out


def onward(arguments: argparse.Namespace, remote: site_config.Remote) -> list[str]:
    """The options with which that site's own `submit.py` sends the job on to an account this user may use there (`--site NAME/ACCOUNT`), from the
    project folder there. Its results come back to that folder, and from there home by the fetch-back."""
    out = ["--site", arguments.onward, "--repo", os.path.relpath(arguments.repo.resolve(), arguments.workdir.resolve()), "--entry", str(arguments.entry)]
    for flag, values in (("--search", arguments.search), ("--spend", arguments.spend), ("--fetch-back", arguments.fetch_back)):
        out += [word for value in values or () for word in (flag, str(value))]
    for flag, value in (("--accel", arguments.accel), ("--setup", arguments.setup), ("--remote-python", arguments.remote_python)):
        out += [flag, value] if value else []
    shipped = plan(arguments, remote)
    out += [word for name in shipped.data for word in ("--data", name)]
    out += [word for _, name in shipped.outside for word in ("--data", f"{remote.data_root}/{name}")]
    out += [word for name in getattr(arguments, "also", None) or () for word in ("--also", name)]
    out += ["--data-base", remote.data_root] if shipped.outside else []
    return out + (["--data-env", arguments.data_env] if arguments.data_env else [])


def fetch_pairs(arguments: argparse.Namespace, remote: site_config.Remote) -> list[tuple[str, str]]:
    """`fetch_folders` as (folder there, folder here) pairs."""
    root = project_root(remote, arguments.project)
    return [(f"{root}/{inside}", here) for inside, here in fetch_folders(arguments)]


def fetch_folders(arguments: argparse.Namespace) -> list[tuple[str, str]]:
    """`--fetch-back PATH` (and `--fetch-to DIR`) as (folder relative to the repo, folder here), refused before anything is
    sent: each PATH is inside --repo and not the repo itself; it lands at the same place in the repo or at its --fetch-to."""
    targets = getattr(arguments, "fetch_to", None) or []
    if targets and len(targets) != len(arguments.fetch_back):
        raise RemoteRefused("give one --fetch-to for each --fetch-back, in the same order, or none")
    repo = checkout(arguments)
    pairs = []
    for index, given in enumerate(arguments.fetch_back):
        path = (repo / given).resolve()
        if ".." in Path(given).parts or path == repo or not path.is_relative_to(repo):
            raise RemoteRefused(f"--fetch-back {given}: give a folder inside --repo {repo}")
        if path.exists() and not path.is_dir():
            raise RemoteRefused(f"--fetch-back {given}: not a folder")
        here = targets[index] if targets else str(path)
        if not Path(here).is_absolute():
            raise RemoteRefused(f"--fetch-to {here}: give an absolute path")
        pairs.append((str(path.relative_to(repo)), here))
    return pairs


def submit(arguments: argparse.Namespace, site: site_config.Site, build: tuple[str, str] | None = None) -> str:
    """`build`: the shell line that makes the job's environment there once the code has gone, and what it reads."""
    remote = pick(site, arguments.site)
    if not remote.submit_command:
        raise RemoteRefused(f"[remote.{arguments.site}] has no submit_command: jobs are not sent there; for a job queued "
                            f"there another way, `fetch_back.py add --site {arguments.site} ...` brings its folders home")
    shipped = plan(arguments, remote)
    repo, files, data, outside = shipped.repo, shipped.files, shipped.data, shipped.outside
    root = project_root(remote, arguments.project)
    workdir = arguments.workdir.resolve()
    if not workdir.is_relative_to(repo):
        raise RemoteRefused(f"--workdir {workdir} is outside --repo {repo}: the command runs from the same place there")
    inside = f"{root}/{workdir.relative_to(repo)}"
    python = interpreter(arguments)
    further = onward(arguments, remote) if getattr(arguments, "onward", "") else []
    env = ["env", f"{arguments.data_env}={remote.data_root}"] if arguments.data_env and not further else []  # else the last machine's own folder counts
    chosen = f"{chosen_by_its_user(remote.submit_command)} " if not further else ""
    line = f"{remote.submit_command} {chosen}{shlex.join([*forwarded(arguments, env, remote.takes_reading), *further, '--', *env, *arguments.command])}"
    command = there_line(remote.setup, open_files.LINE + line, inside)  # slurm hands the limits of this shell on to the job (slurm.conf(5), PropagateResourceLimits)
    print(f"[remote] {len(files)} code file(s) and {len(data)} data folder(s) -> {remote.host}:{root}"
          + (f"; {len(outside)} outside it -> {remote.data_root}" if outside else ""))
    if arguments.dry_run:
        return f"[remote] dry run: nothing copied or queued; would run on {remote.host}: {command.replace(open_files.LINE, '')}"
    if getattr(arguments, "check", None) or getattr(arguments, "no_check", None):
        require_remote_checks(remote)  # before anything is copied
    there = there_of(remote)
    changed = sync(there, root, repo, files, data, outside)
    verify(there, root, repo, files)
    print(f"[remote] copied {changed} changed item(s); code on {remote.host} matches this clone")
    if further:  # it runs elsewhere, and the imports are checked on that machine
        return _queued(arguments, remote, command)
    if build:
        print(f"[remote] {_run([*there.ssh, there.host, there_line(there.setup, build[0])], f'building the environment on {there.host}', build[1]).strip()}")
    check_imports(there, inside, shipped, python, os.path.relpath(repo, workdir))
    print(f"[remote] Python on {remote.host} loads the code's {len(shipped.names)} top-level name(s) from {root}")
    return _queued(arguments, remote, command)


def _queued(arguments: argparse.Namespace, remote: site_config.Remote, command: str) -> str:
    try:
        return _run([*shared_ssh(), remote.host, command], f"{remote.submit_command} on {remote.host}").strip()
    except RemoteUnreachable as error:
        raise AnswerLost(f"{error}. Whether the job was queued there is not known: look with `gpujobs-status --site {arguments.site}` "
                         "before you send it again") from None


def status(site: site_config.Site, name: str, timeout: float | None = None) -> str:
    """That site's own status output; `timeout` (seconds) turns a read that hangs into a `RemoteRefused`."""
    remote = pick(site, name)
    return _run([*shared_ssh(), remote.host, there_line(remote.setup, remote.status_command)], f"{remote.status_command} on {remote.host}",
                timeout=timeout).rstrip()
