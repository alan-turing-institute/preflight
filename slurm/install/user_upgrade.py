"""`install.py upgrade-slurm` for a user-mode install: step the account's own slurm up to the site file's `[slurm]` release.

The order is the admin `cmd_upgrade`'s (install.py), which is the node upgrade script's `upgrade.sh run`, and SchedMD's
(https://slurm.schedmd.com/upgrades.html, read 21 Dec 2026): refuse while jobs run; build the new release; close the
partitions and drain the nodes; stop the controller and node daemon; back up the accounting database, the state folder and
the settings; stop slurmdbd; switch; convert the database with a foreground slurmdbd (the first start of a release converts it, which can
outlast a service's start time-out); start slurmdbd, slurmctld, slurmd; check the history and the waiting jobs.
What differs from the admin flow is only what user mode is: no packages (the new release is built under its own prefix
beside the old one, and the units point at it), the database is the rootless container's (dumped and loaded through
`<runtime> exec`), and no sudo. A failure after the switch restores the backup and starts the old release again: SchedMD
does not support a downgrade, so the way back is the backup, never the new daemons' files.
"""

from __future__ import annotations

import dataclasses
import os
import re
import shutil
import subprocess
import tarfile
import time
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

import components
import components.slurm as slurm_component
import layouts
import render
import user_build
import user_mode
from site_config import UpgradeExit

if TYPE_CHECKING:
    from layouts import Layout
    from site_config import Site

Run = Callable[[list[str]], "subprocess.CompletedProcess[str]"]
#: runs a command with text on its standard input (a database load): argv, text
RunInput = Callable[[list[str], str], "subprocess.CompletedProcess[str]"]

#: SchedMD: "Starting with version 24.11, Slurm is compatible with the three previous major releases" and majors come
#: every 6 months ("Since version 24.05, Slurm has followed a 6-month release cycle"): 3 x 6 months (a fact of slurm)
COMPATIBLE_MONTHS = 18
MONTHS_PER_YEAR = 12
#: the folder of backups, under the install's root, when `--backup-dir` is not given
BACKUP_FOLDER = "backup"
#: the folder is private: it holds the accounting database
BACKUP_MODE = 0o700
#: what `mariadb-dump` writes last (a fact of the tool): its presence shows the dump was not cut short
DUMP_TRAILER = "-- Dump completed"
#: how many bytes at the end of the dump are searched for the trailer
TRAILER_BYTES = 512
UNITS_TAR = "units.tar.gz"
#: squeue's columns for the jobs that block an upgrade: id, user, state, name
ACTIVE_FORMAT = "%i %u %T %j"
#: squeue's columns for a waiting job: id, priority, dependency, reason (the fields the upgrade must keep)
WAITING_FORMAT = "%i|%Q|%E|%r"
#: squeue prints no dependency as this (a fact of squeue)
NO_DEPENDENCY = "(null)"
#: a job that sits in the queue by a hold has this reason prefix (JobHeldUser, JobHeldAdmin; a fact of slurm)
HELD_REASON = "JobHeld"
#: the dump is made and loaded inside the database container, which has the password in its own environment
MARIADB_LOGIN = 'MYSQL_PWD="$MARIADB_PASSWORD" exec {tool} -uslurm {args}'
DATABASE = "slurm_acct_db"  # the name the quadlet creates and slurmdbd.conf names (StorageLoc)
EXEC_START = re.compile(r"^ExecStart=(\S+)/sbin/slurmctld\b", re.MULTILINE)


class Waiting(NamedTuple):
    """What the upgrade must not change about a job in the queue."""

    priority: str
    dependency: str
    held: bool


def _run_input(argv: list[str], text: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(argv, input=text, capture_output=True, text=True, check=False)


def installed_prefix(layout: Layout) -> Path | None:
    """The release the units run now, read from the installed controller unit (`layout.prefix` is the SITE FILE's release)."""
    try:
        found = EXEC_START.search((layout.unit_dir / "slurmctld.service").read_text())
    except OSError:
        return None
    return Path(found[1]) if found else None


def months(version: tuple[int, ...]) -> int:
    """A release's age in months since year 0: `YY.MM.patch`, whose major is released in month MM of year YY."""
    return version[0] * MONTHS_PER_YEAR + version[1]


def _name(version: tuple[int, ...]) -> str:
    return ".".join(map(str, version))


def version_refusals(running: tuple[int, ...], target: tuple[int, ...]) -> list[str]:
    """Why `target` cannot be installed over `running` in one step (empty: it can)."""
    if target <= running:
        return [f"slurm {_name(running)} is already at or after the site file's {_name(target)}"]
    if months(target) - months(running) > COMPATIBLE_MONTHS:
        year, month = divmod(months(running) + COMPATIBLE_MONTHS, MONTHS_PER_YEAR)
        if month == 0:
            year, month = year - 1, MONTHS_PER_YEAR
        return [f"slurm {_name(target)} is more than {COMPATIBLE_MONTHS} months after the running {_name(running)}: a slurmdbd "
                "accepts only the three major releases before it (https://slurm.schedmd.com/upgrades.html, 'Compatibility "
                f"Window'), and a start outside it fails; upgrade in steps: set [slurm] to the latest patch release of "
                f"{year:02d}.{month:02d} first, then to {_name(target)}"]
    return []


def active_jobs(run: Run) -> list[str]:
    """One line per job that holds a card or is starting or ending (the states the node upgrade script `upgrade.sh run` refuses on)."""
    done = run(["squeue", "-h", "-t", "RUNNING,SUSPENDED,COMPLETING,CONFIGURING", "-o", ACTIVE_FORMAT])
    if done.returncode != 0:
        raise SystemExit(f"`squeue` failed ({done.returncode}): {(done.stderr or '').strip()}")
    return [line for line in (done.stdout or "").splitlines() if line.strip()]


def waiting(run: Run) -> dict[str, Waiting]:
    """The waiting jobs by id: priority, dependency and whether a hold keeps them (a held job has priority 0 as well)."""
    done = run(["squeue", "-h", "-t", "PENDING", "-o", WAITING_FORMAT])
    if done.returncode != 0:
        raise SystemExit(f"`squeue` failed ({done.returncode}): {(done.stderr or '').strip()}")
    out = {}
    for line in (done.stdout or "").splitlines():
        if line.strip():
            job, priority, dependency, reason = (field.strip() for field in line.split("|", 3))
            out[job] = Waiting(priority, "" if dependency == NO_DEPENDENCY else dependency, reason.startswith(HELD_REASON))
    return out


def compare_waiting(before: dict[str, Waiting], after: dict[str, Waiting]) -> list[str]:
    """Every difference between the waiting jobs before and after, one line each (empty: all kept)."""
    problems = [f"job {job} was waiting and is not in the queue" for job in before if job not in after]
    problems += [f"job {job} was not waiting before" for job in after if job not in before]
    for job in before.keys() & after.keys():
        if before[job] != after[job]:
            problems.append(f"job {job}: waiting as {before[job]}, now {after[job]}")
    return sorted(problems)


def _database_command(site: Site, tool: str, args: str, interactive: bool = False) -> list[str]:
    return [site.user.container_runtime.value, "exec", *(["-i"] if interactive else []), layouts.DB_UNIT, "sh", "-c",
            MARIADB_LOGIN.format(tool=tool, args=args)]


def _tar(path: Path, *items: Path) -> None:
    with tarfile.open(path, "w:gz") as archive:
        for item in items:
            archive.add(item, arcname=str(item).lstrip("/"))


def readable(folder: Path) -> list[str]:
    """What is wrong with a backup folder (empty: the dump ends as a finished dump does, every tar lists its members)."""
    problems = []
    dump = folder / slurm_component.DB_DUMP
    if not dump.exists() or DUMP_TRAILER not in dump.read_bytes()[-TRAILER_BYTES:].decode(errors="replace"):
        problems.append(f"{dump} does not end with '{DUMP_TRAILER}': the dump is incomplete")
    for name in (slurm_component.STATE_TAR, slurm_component.CONF_TAR, UNITS_TAR):
        try:
            with tarfile.open(folder / name) as archive:
                if not archive.getnames():
                    problems.append(f"{folder / name} holds no file")
        except (OSError, tarfile.TarError) as error:
            problems.append(f"{folder / name} cannot be read: {error}")
    return problems


def backup(site: Site, layout: Layout, run: Run, root: Path, stamp: datetime) -> Path:
    """Dump the accounting database and tar the state folder, the settings and the units into a new private folder, then
    read each back; raise `SystemExit` naming what is wrong. A dump of a running database uses one transaction, so
    it is consistent without stopping slurmdbd (SchedMD's own advice); the dump is held in memory while it is written."""
    folder = root / f"slurm-{stamp:%Y%m%d-%H%M%S}"
    folder.mkdir(parents=True, mode=BACKUP_MODE)
    folder.chmod(BACKUP_MODE)
    dump = run(_database_command(site, "mariadb-dump", f"--single-transaction {DATABASE}"))
    if dump.returncode != 0:
        raise SystemExit(f"the database dump failed ({dump.returncode}): {(dump.stderr or '').strip()}")
    (folder / slurm_component.DB_DUMP).write_text(dump.stdout)
    _tar(folder / slurm_component.STATE_TAR, layout.state_save)
    _tar(folder / slurm_component.CONF_TAR, layout.etc)
    env_file = [layout.shell_env_file] if layout.shell_env_file else []
    _tar(folder / UNITS_TAR, *env_file, *(layout.unit_dir / f"{u}.service" for u in layouts.UNITS))
    if problems := readable(folder):
        raise SystemExit("the backup cannot be read back, so nothing was changed:\n  " + "\n  ".join(problems))
    for name in (slurm_component.DB_DUMP, slurm_component.STATE_TAR, slurm_component.CONF_TAR, UNITS_TAR):
        print(f"backup {folder / name}: {(folder / name).stat().st_size / slurm_component.BYTES_PER_MB:.1f} MB")
    return folder


def _extract(archive: Path, destination: Path) -> None:
    with tarfile.open(archive) as tar:
        tar.extractall(destination, filter="data")


def _systemctl(layout: Layout, run: Run, *args: str) -> None:
    done = run([*layout.systemctl, *args])
    if done.returncode != 0:
        raise SystemExit(f"FAILED ({done.returncode}): {' '.join(layout.systemctl)} {' '.join(args)}\n{(done.stderr or '').strip()}")


def start_release(layout: Layout, run: Run, *, skip: tuple[str, ...] = ()) -> None:
    """Start the units in the order apply starts them (credential socket, accounting, controller, node daemon), the
    database container having kept running; `skip` names units already running."""
    _systemctl(layout, run, "daemon-reload")
    for unit in layouts.UNITS:
        if unit not in skip:
            _systemctl(layout, run, "start", unit)


def restore(site: Site, old: Layout, run: Run, run_input: RunInput, folder: Path) -> None:
    """Put the backup back: the database (dropped and loaded again), the state folder, the settings and the units; then
    start the old release. Raises `SystemExit` at the first step that fails (the backup stays where it is)."""
    for unit in reversed(layouts.UNITS):
        run([*old.systemctl, "stop", unit])
    reset = run(_database_command(site, "mariadb", f"-e 'DROP DATABASE IF EXISTS {DATABASE}; CREATE DATABASE {DATABASE}'"))
    if reset.returncode != 0:
        raise SystemExit(f"could not empty the database: {(reset.stderr or '').strip()}")
    loaded = run_input(_database_command(site, "mariadb", DATABASE, interactive=True),
                       (folder / slurm_component.DB_DUMP).read_text())
    if loaded.returncode != 0:
        raise SystemExit(f"could not load the dump: {(loaded.stderr or '').strip()}")
    for target, name in ((old.state_save, slurm_component.STATE_TAR), (old.etc, slurm_component.CONF_TAR)):
        for entry in target.iterdir():  # the archive is the whole folder
            shutil.rmtree(entry) if entry.is_dir() and not entry.is_symlink() else entry.unlink()
        _extract(folder / name, Path("/"))
    _extract(folder / UNITS_TAR, Path("/"))
    start_release(old, run)


def upgrade(site: Site, write_files: Callable[[dict[str, render.FileSpec]], None], *, backup_dir: Path | None = None,
            run: Run | None = None, run_input: RunInput = _run_input, sleep: Callable[[float], None] = time.sleep,
            now: Callable[[], datetime] = datetime.now, extra: dict[str, str] | None = None) -> int:
    """The upgrade, ending in an `UpgradeExit` code: DONE; REFUSED (nothing changed); FAILED_AFTER_CHANGE (the backup was
    put back and the old release started, or the restore failed too and the commands for it are printed);
    CONVERSION_RUNNING (the new slurmdbd is still converting: leave it)."""
    run = run or components.run
    new = layouts.layout_for(site)
    prefix = installed_prefix(new)
    if site.slurm_build is None or new.root is None or prefix is None:
        print(f"REFUSED: no installed controller unit at {new.unit_dir / 'slurmctld.service'}, or no slurm version in the site file; "
              "run `install.py apply` first", flush=True)
        return UpgradeExit.REFUSED
    old = dataclasses.replace(new, prefix=prefix)
    user_mode.client_environment(old)
    previous, running = slurm_component.running_version()
    target = slurm_component.version_tuple(site.slurm_build[0])
    if problems := version_refusals(running, target):
        user_mode._report(problems)
        return UpgradeExit.REFUSED
    if jobs := active_jobs(run):
        print("REFUSED: jobs are running; wait for them or drain first (their ids, users, states, names):\n  " + "\n  ".join(jobs),
              flush=True)
        return UpgradeExit.REFUSED
    try:
        components.wait_for_accounting(sleep)  # the old slurmdbd may still be starting (just after apply, or a reboot)
    except SystemExit as down:
        print(f"REFUSED: the accounting database does not answer, so the waiting jobs cannot be checked afterwards: {down}\n"
              f"start it first ({' '.join(new.systemctl)} start slurmdbd). Nothing was changed.", flush=True)
        return UpgradeExit.REFUSED
    texts = user_mode.conf_texts(site, extra)
    try:
        user_build.build(site, new, texts[:2], run, jobs=site.user.build_jobs or (os.cpu_count() or 1))
    except user_build.UserBuildRefused as refused:
        user_mode._report(refused.problems)
        print("slurm was not touched.")
        return UpgradeExit.REFUSED
    window = slurm_component.history_window(now())
    before_history, before = slurm_component.history(window), waiting(run)
    states = slurm_component.partition_states()
    root = backup_dir or new.root / BACKUP_FOLDER
    release = site.slurm_build[0]
    stopped = changed = False
    folder: Path | None = None
    drained: list[str] = []
    try:
        if failed := slurm_component.set_partitions(dict.fromkeys(states, slurm_component.INACTIVE)):
            raise SystemExit("could not close every partition; run by hand:\n" + "\n".join(f"  {c}" for c in failed))
        if active := active_jobs(run):
            raise SystemExit("jobs were running after the first check; nothing was changed:\n  " + "\n  ".join(active))
        if came_or_went := before.keys() ^ waiting(run).keys():  # closed partitions take no new job from here on
            raise SystemExit(f"the queue changed while the partitions closed (job {', '.join(sorted(came_or_went))}); run it again")
        drained = slurm_component.drain_open_nodes()
        for unit in ("slurmd", "slurmctld"):
            _systemctl(new, run, "stop", unit)
        stopped = True
        folder = backup(site, new, run, root, now())
        for unit in ("slurmdbd", "sackd"):
            _systemctl(new, run, "stop", unit)
        changed = True
        write_files(user_mode.files(site, extra, db_password=user_mode.make_secrets(new)))
        user_mode.client_environment(new)
        _systemctl(new, run, "daemon-reload")
        _systemctl(new, run, "start", "sackd")
        print(f"upgrading {previous} to slurm {release}")
        slurm_component.convert_accounting(
            new.slurm_user, folder / "slurmdbd-conversion.log", command=[str(new.sbin / "slurmdbd"), "-D", "-vvv"],
            status=[*new.systemctl, "is-active", "slurmdbd"])
        for unit in ("slurmdbd", "slurmctld", "slurmd"):
            _systemctl(new, run, "start", unit)
        slurm_component.await_answers(["sinfo", "-h"])
        components.wait_for_accounting(sleep)  # a slurmdbd just started takes seconds to bind its port; sacct is refused until then
        if lost := before_history - slurm_component.history(window):
            raise SystemExit(f"sacct no longer lists {len(lost)} job(s) it listed before: {', '.join(sorted(lost)[:5])}")
        if failed := slurm_component.set_partitions(states):
            raise SystemExit("could not reopen the partitions; run by hand:\n" + "\n".join(f"  {c}" for c in failed))
        if differences := compare_waiting(before, waiting(run)):
            raise SystemExit("the waiting jobs are not as they were:\n  " + "\n  ".join(differences))
        slurm_component.reopen_nodes(drained)
    except slurm_component.ConversionUnfinished as error:
        print(f"UPGRADE STOPPED: {error}\nThe backup is {folder}. Do not stop that slurmdbd or restore while it runs. Once it "
              f"answers, stop it (kill {error.pid}), then run:\n  {' '.join(new.systemctl)} start slurmdbd slurmctld slurmd\n"
              "and reopen the partitions and nodes, which the upgrade closed:\n"
              + "\n".join([*(f"  scontrol update PartitionName={n} State={s}" for n, s in states.items()),
                           *(f"  {' '.join(c)}" for c in slurm_component.resume_commands(drained))]), flush=True)
        return UpgradeExit.CONVERSION_RUNNING
    except (SystemExit, OSError, tarfile.TarError) as error:
        if not changed or folder is None:
            print(f"UPGRADE REFUSED: {error}", flush=True)
            try:
                slurm_component.resume_unchanged(states, stopped, new.systemctl)
                slurm_component.reopen_nodes(drained)
            except SystemExit as again:
                print(again, flush=True)
            else:
                print("Nothing was changed; slurm is running as before, with its partitions as they were.", flush=True)
            return UpgradeExit.REFUSED
        print(f"UPGRADE FAILED: {error}\nGoing back to slurm {previous} and the backup {folder}.", flush=True)
        return _go_back(site, old, run, run_input, folder, states, drained, before, sleep)
    print(f"upgraded slurm to {release}; the backup is {folder}; {len(before)} waiting job(s) kept as they were")
    return UpgradeExit.DONE


def _go_back(site: Site, old: Layout, run: Run, run_input: RunInput, folder: Path, states: dict[str, str],
             drained: list[str], before: dict[str, Waiting], sleep: Callable[[float], None]) -> int:
    """Restore the backup and start the old release; report whether the waiting jobs came back as they were."""
    prefix_name = old.prefix.name if old.prefix else "as before"
    try:
        user_mode.client_environment(old)
        restore(site, old, run, run_input, folder)
        slurm_component.await_answers(["sinfo", "-h"])
        if failed := slurm_component.set_partitions(states):
            raise SystemExit("could not reopen the partitions; run by hand:\n" + "\n".join(f"  {c}" for c in failed))
        differences = compare_waiting(before, waiting(run))
        slurm_component.reopen_nodes(drained)
    except (SystemExit, OSError, tarfile.TarError) as error:
        print(f"THE RESTORE FAILED TOO: {error}\nThe backup is intact at {folder}: the dump {slurm_component.DB_DUMP}, "
              f"{slurm_component.STATE_TAR}, {slurm_component.CONF_TAR} and {UNITS_TAR} hold what the old release had.", flush=True)
        return UpgradeExit.FAILED_AFTER_CHANGE
    if differences:
        print("RESTORED the old release, but the waiting jobs differ:\n  " + "\n  ".join(differences), flush=True)
    else:
        print(f"RESTORED: slurm {prefix_name} runs again from the backup; the {len(before)} waiting job(s) are as they were.",
              flush=True)
    return UpgradeExit.FAILED_AFTER_CHANGE
