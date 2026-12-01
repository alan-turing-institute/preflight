#!/usr/bin/env python3
"""Weekly dependency upgrade of every uv project on this machine (owner's ruling 2026-10-29, automatic).

Policy: ~/.claude/software-upgrade-policy.md ("RULING 2026-10-29", "A project upgrade").

    weekly.py run [--project NAME] [--dry-run] [--deadline-hours H] [--check-level L] [--poll-seconds S]
    weekly.py apply-held NAME          # apply a held upgrade's kept lock, its check skipped (owner 2026-10-29)

Per project in `projects.toml` (see README.md): skip when a job of the project is queued or running, or when its
uv.lock does not describe its venv; otherwise `uv lock --upgrade` in a scratch copy; build a side venv from the new lock;
check it (numbers: the project's probe under the old and the new venv in ONE slurm job, applied only when every value is
identical; tests: the project's fast test command in the side venv); then APPLY (commit uv.lock alone, `uv sync --frozen`,
hostguard, restart the project's services), HOLD (announced by `session_notice.py`; applied at the study boundary
with `apply-held`, or cleared by the next run once a failing-tests hold is fixed in the project's code) or DEFER
(the check job had not finished by the run's deadline: cancelled, tried again next week).

Every due project's check job is submitted first, then each project is applied or held as its own job leaves the queue,
so one queued check delays only its own project. Records:
~/.local/state/upgrades/<name>.json and weekly.log (a dry run writes dry-run/<name>.json instead).

A project that checks by `tests` keeps its PyTorch stack at the locked version: tests do not measure numbers or speed, so
PyTorch moves only through a `numbers` check or `torch_upgrade.py`.
"""

from __future__ import annotations

import argparse
import datetime as dt
import fcntl
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
import tomllib
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from enum import StrEnum
from functools import partial
from pathlib import Path

import upgrade_common as common

REGISTRY = Path(__file__).resolve().parent / "projects.toml"
STATE = Path.home() / ".local/state/upgrades"
CACHE = Path.home() / "cache/upgrades"
COMMIT_SUBJECT = "chore(deps): Weekly dependency upgrade"
SECONDS_PER_HOUR = 3600  # a unit conversion
# The PyTorch stack: torch pins its own CUDA libraries and Triton.
STACK = re.compile(r"^(torch|torchvision|torchaudio|triton|nvidia-|cuda-)")


class Check(StrEnum):
    NUMBERS = "numbers"
    TESTS = "tests"


class Status(StrEnum):
    SKIPPED = "skipped"
    UP_TO_DATE = "up_to_date"
    APPLIED = "applied"
    HELD = "held"
    DEFERRED = "deferred"  # the check job had not finished by the run's deadline: cancelled, next week
    WOULD_APPLY = "would_apply"  # a dry run whose check passed
    ERROR = "error"


class LockState(StrEnum):
    CLEAN = "clean"  # tracked, no uncommitted change: the upgrade is committed
    DIRTY = "dirty"  # tracked with uncommitted changes, or not tracked and not ignored: never touched
    IGNORED = "ignored"  # git-ignored (a library's lock): applied without a commit, the old one kept in the scratch


@dataclass(frozen=True)
class Project:
    name: str
    path: Path
    check: Check
    command: str
    gpu: bool = False
    services: tuple[str, ...] = ()
    sync: tuple[
        str, ...
    ] = ()  # the uv flags that rebuild this project's venv: --extra X, --all-extras, ...
    mem: str = "8G"
    cpus: int | None = (
        None  # slurm cores for the check; unset = the cluster default (4 without a GPU)
    )
    # A numbers project's test command, run in the side venv after the probe in the same job, on the CPU;
    # the upgrade applies only when it passes too. A one-step probe cannot see a path it never runs (a
    # resume): Lightning 2.6.6 passed a model project's probe on 1 Dec 2026 and broke every resume.
    tests: str = ""
    # Run `tests` under the project's own (old) venv as well and refuse only tests that fail under the new
    # lock alone, so the command can be the whole suite despite a standing red baseline. A hand-picked list
    # misses what nobody listed: wandb 0.31.2 removed a reader one analysis module used (1 Dec 2026).
    tests_compare: bool = False


@dataclass(frozen=True)
class Change:
    name: str
    old: str | None
    new: str | None

    def __str__(self) -> str:
        return f"{self.name} {self.old or '-'} -> {self.new or '-'}"


@dataclass
class CheckResult:
    kind: Check
    passed: bool
    seconds: float
    detail: str
    numbers: dict = field(default_factory=dict)


@dataclass(frozen=True)
class Outcome:
    status: Status
    reason: str


def load_registry(path: Path = REGISTRY) -> list[Project]:
    if not path.exists():
        raise FileNotFoundError(f"no project registry at {path}: copy projects.example.toml to projects.toml and list your projects")
    entries = tomllib.loads(path.read_text()).get("project", [])
    known = {
        "name",
        "path",
        "check",
        "command",
        "gpu",
        "services",
        "sync",
        "mem",
        "cpus",
        "tests",
        "tests_compare",
    }
    projects: list[Project] = []
    for entry in entries:
        extra = set(entry) - known
        if extra:
            msg = f"{path}: project {entry.get('name')!r} has unknown keys {sorted(extra)}"
            raise ValueError(msg)
        project = Project(
            name=entry["name"],
            path=Path(entry["path"]),
            check=Check(entry["check"]),
            command=entry["command"],
            gpu=bool(entry.get("gpu", False)),
            services=tuple(entry.get("services", ())),
            sync=tuple(entry.get("sync", ())),
            mem=entry.get("mem", "8G"),
            cpus=entry.get("cpus"),
            tests=entry.get("tests", ""),
            tests_compare=bool(entry.get("tests_compare", False)),
        )
        if project.tests_compare and not project.tests:
            msg = f"{path}: project {project.name!r} sets tests_compare without a tests command to compare"
            raise ValueError(msg)
        if any(p.name == project.name for p in projects):
            msg = f"{path}: duplicate project {project.name!r}"
            raise ValueError(msg)
        projects.append(project)
    return projects


# ---- projects found without a registry entry (owner 2026-10-29: "I don't have to tell the projects") ----
# A uv project under these roots that projects.toml does not name joins by itself, with the cheapest honest check:
# its own tests (first failure stops them, five-minute cap) or, with no tests folder, an import of its package.
# projects.toml stays the place to give one a faster test selection, a probe, services or a GPU.
@dataclass(frozen=True)
class Discovery:
    """Where unregistered projects are looked for and how long their own tests may run: the optional `[discover]`
    table of projects.toml (`roots`, `test_cap_s`); these defaults stand when it is absent."""

    roots: tuple[Path, ...] = (Path.home() / "dev", Path.home() / "dev/turing")
    test_cap_s: int = 300


def load_discovery(path: Path = REGISTRY) -> Discovery:
    raw = tomllib.loads(path.read_text()).get("discover", {}) if path.exists() else {}
    if not isinstance(raw, dict):
        msg = f"{path}: [discover] must be a table (roots = [...], test_cap_s = N)"
        raise ValueError(msg)  # noqa: TRY004 - a registry error, reported like every other one here
    unknown = sorted(set(raw) - {"roots", "test_cap_s"})
    if unknown:
        msg = f"{path}: unknown key(s) in [discover]: {', '.join(unknown)} (known: roots, test_cap_s)"
        raise ValueError(msg)
    roots, cap = raw.get("roots", Discovery.roots), raw.get("test_cap_s", Discovery.test_cap_s)
    if "roots" in raw and not (isinstance(roots, list) and roots and all(isinstance(r, str) and r for r in roots)):
        msg = f"{path}: [discover] roots = {roots!r}; expected a list of folder paths, e.g. [\"~/dev\"]"
        raise ValueError(msg)
    if isinstance(cap, bool) or not isinstance(cap, int) or cap <= 0:
        msg = f"{path}: [discover] test_cap_s = {cap!r}; expected a whole number of seconds above 0"
        raise ValueError(msg)
    return Discovery(tuple(Path(root).expanduser() for root in roots), cap)


# Tried in order; the first whose `uv export` matches the venv is how that venv was built.
SYNC_CANDIDATES: tuple[tuple[str, ...], ...] = (
    (),
    ("--all-extras",),
    ("--extra", "dev"),
)


def is_candidate(path: Path) -> bool:
    """Its own git repository (a worktree's `.git` is a file), a pyproject, a uv.lock and a venv."""
    return (
        not path.name.startswith(("_", "."))
        and (path / ".git").is_dir()
        and (path / "pyproject.toml").is_file()
        and (path / "uv.lock").is_file()
        and (path / ".venv/bin/python").exists()
    )


def pick_sync(path: Path) -> tuple[str, ...]:
    for flags in SYNC_CANDIDATES:
        try:
            if not describes_venv(
                Project(path.name, path, Check.TESTS, "", sync=flags)
            ):
                return flags
        except subprocess.CalledProcessError:
            continue
    return ()  # none matches: the weekly run then skips it, saying the lock does not describe the venv


def default_project(path: Path, test_cap_s: int) -> Project:
    if (path / "tests").is_dir():
        command = f"timeout -k 5 {test_cap_s} python -m pytest -q -x -p no:cacheprovider tests"
    else:
        name = (
            tomllib.loads((path / "pyproject.toml").read_text())
            .get("project", {})
            .get("name", path.name)
        )
        command = f'python -c "import {normalise(name).replace("-", "_")}"'
    return Project(path.name, path, Check.TESTS, command, sync=pick_sync(path))


def discover(registered: list[Project], discovery: Discovery) -> list[Project]:
    known_paths = {p.path.resolve() for p in registered}
    known_names = {p.name for p in registered}
    found: list[Project] = []
    for root in discovery.roots:
        for path in sorted(root.iterdir()) if root.is_dir() else []:
            if (
                path.resolve() in known_paths
                or path.name in known_names
                or not is_candidate(path)
            ):
                continue
            found.append(default_project(path, discovery.test_cap_s))
            known_paths.add(path.resolve())
            known_names.add(path.name)
    return found


# ---- does the lock describe the venv? ------------------------------------------------------------


def normalise(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def parse_export(text: str) -> dict[str, set[str]]:
    """`uv export --no-hashes` -> name -> {versions or '@ url'}; a name may be locked at several versions."""
    locked: dict[str, set[str]] = {}
    for raw in text.splitlines():
        line = raw.split(" ;")[0].split(" #")[0].strip()
        if not line or line.startswith(("#", "-")):
            continue
        match = re.match(r"([A-Za-z0-9._-]+)(?:\[[^\]]*\])?\s*(==|@)\s*(\S+)", line)
        if match:
            name, op, value = match.groups()
            locked.setdefault(normalise(name), set()).add(
                value if op == "==" else f"@ {value.replace('.git@', '@')}"
            )
    return locked


def parse_freeze(text: str) -> dict[str, str | None]:
    """`uv pip freeze` -> name -> version, '@ url' for a direct URL, None for an editable install."""
    installed: dict[str, str | None] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("-e"):
            match = re.search(r"#egg=([A-Za-z0-9._-]+)", line)
            if match:
                installed[normalise(match.group(1))] = None
            continue
        match = re.match(r"([A-Za-z0-9._-]+)(?:\[[^\]]*\])?\s*(==|@)\s*(\S+)", line)
        if match:
            name, op, value = match.groups()
            installed[normalise(name)] = (
                value if op == "==" else f"@ {value.replace('.git@', '@')}"
            )
    return installed


def lock_mismatches(
    locked: dict[str, set[str]], installed: dict[str, str | None], own: str
) -> list[str]:
    """Where the venv differs from the lock. Lock-only packages (extras and platforms not installed) are not a
    difference; editable installs and the project itself are not compared; local versions (+cu130) compare whole."""
    problems: list[str] = []
    for name, version in sorted(installed.items()):
        if version is None or name == normalise(own):
            continue
        wanted = locked.get(name)
        if wanted is None:
            problems.append(f"{name} {version} is installed but not in the lock")
        elif version not in wanted:
            problems.append(f"{name}: venv {version}, lock {', '.join(sorted(wanted))}")
    return problems


def describes_venv(project: Project) -> list[str]:
    export = common.run(
        ["uv", "export", "--frozen", "--no-hashes", "--no-emit-project", *project.sync],
        cwd=project.path,
    )
    freeze = common.run(
        ["uv", "pip", "freeze", "--python", str(project.path / ".venv/bin/python")]
    )
    return lock_mismatches(parse_export(export), parse_freeze(freeze), project.name)


# ---- the lock files ------------------------------------------------------------------------------


def lock_versions(lock: Path) -> dict[str, str]:
    """name -> version for every registry package of a uv.lock (several versions joined by ' / ')."""
    seen: dict[str, set[str]] = {}
    for package in tomllib.loads(lock.read_text()).get("package", []):
        source = package.get("source", {})
        if "version" in package and ("registry" in source or "git" in source):
            seen.setdefault(package["name"], set()).add(package["version"])
    return {name: " / ".join(sorted(v)) for name, v in seen.items()}


def changed_packages(old: Path, new: Path) -> list[Change]:
    before, after = lock_versions(old), lock_versions(new)
    return [
        Change(name, before.get(name), after.get(name))
        for name in sorted(before.keys() | after.keys())
        if before.get(name) != after.get(name)
    ]


def upgrade_arguments(lock: Path, kind: Check) -> list[str]:
    """`--upgrade` for a numbers project; for a tests project every registry package but the PyTorch stack."""
    if kind is Check.NUMBERS:
        return ["--upgrade"]
    names = sorted(name for name in lock_versions(lock) if not STACK.match(name))
    return [arg for name in names for arg in ("--upgrade-package", name)]


# ---- the decision --------------------------------------------------------------------------------


def verdict(result: CheckResult) -> str | None:
    """None when the check passes; otherwise why not. Numbers pass only when every value is identical."""
    if result.kind is Check.NUMBERS:
        if not result.numbers.get("values_compared"):
            return "the probe returned no values to compare"
        if result.numbers["largest_relative_difference"] != 0:
            return (
                "the numbers moved: largest relative difference "
                f"{result.numbers['largest_relative_difference']:.2e}"
            )
        if not result.passed:  # identical numbers, but the project's tests failed
            return f"the tests failed ({result.detail})"
        return None
    return None if result.passed else f"the tests failed ({result.detail})"


def decide(
    *,
    running_jobs: list[str],
    lock_problems: list[str],
    changes: list[Change] | None,
    lock: LockState,
    stack_moved: Change | None = None,
    result: CheckResult | None,
    dry_run: bool,
) -> Outcome:
    """The whole policy, in the order it is applied; every input is a fact already measured."""
    if running_jobs:
        return Outcome(
            Status.SKIPPED,
            f"a job of this project is queued or running: {running_jobs[0]}",
        )
    if lock_problems:
        return Outcome(
            Status.SKIPPED,
            f"uv.lock does not describe the venv ({len(lock_problems)} differences, e.g. {lock_problems[0]})",
        )
    if not changes:
        return Outcome(Status.UP_TO_DATE, "uv lock --upgrade changed nothing")
    if lock is LockState.DIRTY:
        return Outcome(
            Status.HELD, "uv.lock has uncommitted changes or is untracked; not touched"
        )
    if stack_moved is not None:
        return Outcome(
            Status.HELD,
            f"the PyTorch stack moved ({stack_moved}) and this project's tests do not measure it",
        )
    if result is None:
        return Outcome(Status.ERROR, "no check result")
    reason = verdict(result)
    if reason:
        return Outcome(Status.HELD, reason)
    how = "identical numbers" if result.kind is Check.NUMBERS else "tests pass"
    return Outcome(Status.WOULD_APPLY if dry_run else Status.APPLIED, how)


# ---- doing it ------------------------------------------------------------------------------------


def running_jobs(name: str) -> list[str]:
    names = subprocess.run(
        ["squeue", "-h", "-o", "%j"], check=True, text=True, capture_output=True
    ).stdout.split()
    return [job for job in names if job.startswith(f"{name}:")]


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def lock_state(project: Project) -> LockState:
    git = ["git", "-C", str(project.path)]
    if (
        subprocess.run([*git, "check-ignore", "-q", "uv.lock"], check=False).returncode
        == 0
    ):
        return LockState.IGNORED
    tracked = subprocess.run(
        [*git, "ls-files", "--error-unmatch", "uv.lock"],
        capture_output=True,
        check=False,
    )
    changed = common.run([*git, "status", "--porcelain", "--", "uv.lock"]).strip()
    return LockState.DIRTY if tracked.returncode != 0 or changed else LockState.CLEAN


def scratch_copy(project: Project, scratch: Path) -> Path:
    """pyproject.toml, uv.lock and the pyproject of every workspace member, in a directory of their own."""
    work = scratch / "project"
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    pyproject = tomllib.loads((project.path / "pyproject.toml").read_text())
    uv = pyproject.get("tool", {}).get("uv", {})
    for source in uv.get("sources", {}).values():
        if isinstance(source, dict) and "path" in source:
            msg = "a path source needs its directory beside the copy; not supported"
            raise ValueError(msg)
    for member in uv.get("workspace", {}).get("members", []):
        for found in project.path.glob(member):
            if (found / "pyproject.toml").exists():
                target = work / found.relative_to(project.path)
                target.mkdir(parents=True, exist_ok=True)
                shutil.copy2(found / "pyproject.toml", target)
    for name in ("pyproject.toml", "uv.lock"):
        shutil.copy2(project.path / name, work / name)
    return work


def build_side_venv(project: Project, work: Path, venv: Path) -> None:
    """The new lock, installed exactly (uv sync --frozen: one resolve done by the lock), then the project itself."""
    old_python = project.path / ".venv/bin/python"
    common.run(
        [
            "uv",
            "sync",
            "--frozen",
            "--no-install-project",
            "--python",
            str(old_python),
            *project.sync,
        ],
        cwd=work,
        env={
            **os.environ,
            "UV_PROJECT_ENVIRONMENT": str(venv),
            "UV_COMPILE_BYTECODE": "1",
        },
    )
    common.run(
        [
            "uv",
            "pip",
            "install",
            "--python",
            str(venv / "bin/python"),
            "--no-deps",
            "-e",
            str(project.path),
        ]
    )
    if common.has_hostguard(project.path / ".venv"):
        common.install_hostguard(venv)


def check_dir(scratch: Path) -> Path:
    return scratch / "check"


def submit_numbers(project: Project, venv: Path, scratch: Path, level: str) -> str:
    """Submit the probe under the old and the new venv as one slurm job, then the project's tests if it
    names any; returns the job id."""
    out = check_dir(scratch)
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    command = common.probe_legs(project.path / ".venv", venv, project.command, out)
    if project.tests:
        # After the probes whatever they did, so a failed probe still leaves the tests' own record.
        command += "; " + tests_leg(project, venv, out, project.tests, hide_gpu=True)
        if project.tests_compare:
            command += "; " + tests_leg(
                project, project.path / ".venv", old_tests_dir(out), project.tests, hide_gpu=True
            )
    return common.submit(
        project.name,
        f"weekly upgrade check (numbers): {project.name}",
        "weekly-upgrade-check",
        command,
        project.path,
        out / "job.log",
        gpu=project.gpu,
        mem=project.mem,
        cpus=project.cpus,
        level=level,
    )


def read_numbers(project: Project, scratch: Path) -> CheckResult:
    out = check_dir(scratch)
    probes = common.read_probes(out)
    if probes is None:
        return CheckResult(
            Check.NUMBERS,
            False,
            0.0,
            f"a probe leg wrote nothing; see {out / 'job.log'}",
        )
    old, new = probes
    try:
        diff = common.largest_relative_difference(old["values"], new["values"])
    except (KeyError, ValueError) as error:
        return CheckResult(
            Check.NUMBERS, False, 0.0, f"probe output not comparable: {error!r}"
        )
    numbers = {
        "values_compared": len(old["values"]),
        "largest_relative_difference": diff,
        "seconds_per_step_old": old.get("seconds_per_step"),
        "seconds_per_step_new": new.get("seconds_per_step"),
    }
    passed = diff == 0
    detail = "identical values" if diff == 0 else f"values differ by {diff:.2e}"
    if project.tests:
        tests = read_tests(project, scratch)
        numbers["tests_passed"] = tests.passed
        passed = passed and tests.passed
        detail += f"; tests: {tests.detail}"
    return CheckResult(
        Check.NUMBERS,
        passed,
        float(new.get("seconds_per_step") or 0.0),
        detail,
        numbers,
    )


def submit_tests(project: Project, venv: Path, scratch: Path, level: str) -> str:
    """Submit the project's test command in the side venv as one slurm job; returns the job id."""
    out = check_dir(scratch)
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    return common.submit(
        project.name,
        f"weekly upgrade check (tests): {project.name}",
        "weekly-upgrade-check",
        tests_leg(project, venv, out, project.command, hide_gpu=not project.gpu),
        project.path,
        out / "job.log",
        gpu=project.gpu,
        mem=project.mem,
        cpus=project.cpus,
        level=level,
    )


def tests_leg(
    project: Project, venv: Path, out: Path, command: str, *, hide_gpu: bool
) -> str:
    """The shell command that runs a test command in the side venv, recorded by the timed runner in OUT."""
    env = f"VIRTUAL_ENV={venv} PATH={venv}/bin:$PATH" + (
        " CUDA_VISIBLE_DEVICES=" if hide_gpu else ""
    )
    runner = f"{sys.executable} {Path(common.__file__)} timed {out} {project.path}"
    return f"export {env}; {runner} -- {command}"


def old_tests_dir(out: Path) -> Path:
    """Where a compared test run under the project's own (old) venv records itself."""
    return out / "old_tests"


# pytest's exit codes when every collected test ran: 0 all passed, 1 some failed (a fact of pytest).
PYTEST_RAN = (0, 1)


def _test_run(out: Path) -> tuple[dict, list[str], list[str]] | None:
    """A timed test run's record, its output lines and its FAILED / ERROR ids; None if it wrote nothing."""
    result = out / "result.json"
    if not result.exists():
        return None
    log = out / "output.log"
    lines = log.read_text().strip().splitlines() if log.exists() else []
    failed = [line.split(" - ")[0] for line in lines if line.startswith(("FAILED ", "ERROR "))]
    return json.loads(result.read_text()), lines, failed


def read_tests(project: Project, scratch: Path) -> CheckResult:
    out = check_dir(scratch)
    run = _test_run(out)
    if run is None:
        return CheckResult(
            Check.TESTS, False, 0.0, f"the job wrote no result; see {out / 'job.log'}"
        )
    data, lines, failed = run
    summary = f"exit {data['returncode']} in {data['seconds']:.1f} s: {lines[-1] if lines else ''}"
    if not project.tests_compare:
        return CheckResult(
            Check.TESTS,
            data["returncode"] == 0,
            data["seconds"],
            summary + (f"; {', '.join(failed[:3])}" if failed else ""),
        )
    old = _test_run(old_tests_dir(out))
    if old is None or old[0]["returncode"] not in PYTEST_RAN:
        return CheckResult(
            Check.TESTS,
            False,
            data["seconds"],
            f"the run under the old venv did not finish, so nothing to compare; see {old_tests_dir(out)}",
        )
    if data["returncode"] not in PYTEST_RAN:
        return CheckResult(Check.TESTS, False, data["seconds"], f"the run did not finish ({summary})")
    newly_red = sorted(set(failed) - set(old[2]))
    return CheckResult(
        Check.TESTS,
        not newly_red,
        data["seconds"],
        f"{summary}; red under the new lock only: {len(newly_red)}"
        + (f" ({', '.join(newly_red[:3])})" if newly_red else f"; red under both: {len(set(failed))}"),
    )


# What each kind of check does: submit its one slurm job, then read what the job wrote.
SUBMIT = {Check.NUMBERS: submit_numbers, Check.TESTS: submit_tests}
READ = {Check.NUMBERS: read_numbers, Check.TESTS: read_tests}


def apply(
    project: Project,
    new_lock: Path,
    changes: list[Change],
    before: str,
    state: LockState,
    note: str = "",
) -> str:
    """Put the new lock in, sync, commit uv.lock alone (unless git-ignored), restart services; returns the commit sha."""
    lock = project.path / "uv.lock"
    if sha(lock) != before:
        raise RuntimeError("uv.lock changed while the check ran; not applied")
    if running_jobs(project.name):
        raise RuntimeError(
            "a job of this project started while the check ran; not applied"
        )
    original = lock.read_bytes()
    shutil.copy2(new_lock, lock)
    try:
        common.run(["uv", "sync", "--frozen", *project.sync], cwd=project.path)
    except subprocess.CalledProcessError:
        lock.write_bytes(original)
        raise
    if common.has_hostguard(project.path / ".venv"):
        common.install_hostguard(project.path / ".venv")
    commit = ""
    if state is LockState.CLEAN:
        body = "\n".join(str(change) for change in changes) + (
            f"\n\n{note}" if note else ""
        )
        common.run(
            [
                "git",
                "-C",
                str(project.path),
                "commit",
                "-m",
                COMMIT_SUBJECT,
                "-m",
                body,
                "--",
                "uv.lock",
            ]
        )
        commit = common.run(
            ["git", "-C", str(project.path), "rev-parse", "--short", "HEAD"]
        ).strip()
    for unit in project.services:
        active = (
            subprocess.run(
                ["systemctl", "--user", "is-active", "--quiet", unit]
            ).returncode
            == 0
        )
        if active:
            common.run(["systemctl", "--user", "restart", unit])
    return commit


Finished = tuple[Outcome, list[Change], CheckResult | None, str]  # what `record` takes


@dataclass(frozen=True)
class Submitted:
    """A project whose check job is in the queue: all `finish` needs once the job has left it."""

    project: Project
    job: str
    scratch: Path
    venv: Path
    changes: list[Change]
    lock: LockState
    before: str  # sha of uv.lock when the check was prepared


def prepare(project: Project, *, dry_run: bool, level: str) -> Finished | Submitted:
    """One project up to the moment its check job is submitted: a final outcome when no check is needed."""
    facts = {
        "running_jobs": [],
        "lock_problems": [],
        "changes": None,
        "lock": LockState.CLEAN,
        "result": None,
        "dry_run": dry_run,
    }
    jobs = running_jobs(project.name)
    problems = [] if jobs else describes_venv(project)
    if jobs or problems:
        return (
            decide(**{**facts, "running_jobs": jobs, "lock_problems": problems}),
            [],
            None,
            "",
        )
    scratch = CACHE / project.name
    scratch.mkdir(parents=True, exist_ok=True)
    work = scratch_copy(project, scratch)
    before = sha(project.path / "uv.lock")
    old_lock = scratch / "uv.lock.old"
    shutil.copy2(work / "uv.lock", old_lock)
    common.run(
        [
            "uv",
            "lock",
            *upgrade_arguments(old_lock, project.check),
            "--python",
            str(project.path / ".venv/bin/python"),
        ],
        cwd=work,
    )
    changes = changed_packages(old_lock, work / "uv.lock")
    shutil.copy2(work / "uv.lock", scratch / "uv.lock.new")
    facts |= {"changes": changes, "lock": lock_state(project)}
    stack = next((change for change in changes if STACK.match(change.name)), None)
    if (
        not changes
        or facts["lock"] is LockState.DIRTY
        or (stack and project.check is Check.TESTS)
    ):
        return (
            decide(
                **facts, stack_moved=stack if project.check is Check.TESTS else None
            ),
            changes,
            None,
            "",
        )
    venv = scratch / "venv"
    shutil.rmtree(venv, ignore_errors=True)
    try:
        build_side_venv(project, work, venv)
        job = SUBMIT[project.check](project, venv, scratch, level)
    except BaseException:
        shutil.rmtree(venv, ignore_errors=True)
        raise
    return Submitted(project, job, scratch, venv, changes, facts["lock"], before)


def finish(submitted: Submitted, *, dry_run: bool) -> Finished:
    """Read what a finished check job wrote and decide; applies the upgrade when the check passed."""
    project = submitted.project
    try:
        result = READ[project.check](project, submitted.scratch)
    finally:
        shutil.rmtree(submitted.venv, ignore_errors=True)
    outcome = decide(
        running_jobs=[],
        lock_problems=[],
        changes=submitted.changes,
        lock=submitted.lock,
        result=result,
        dry_run=dry_run,
    )
    commit = ""
    if outcome.status is Status.APPLIED:
        commit = apply(
            project,
            submitted.scratch / "uv.lock.new",
            submitted.changes,
            submitted.before,
            submitted.lock,
        )
    return outcome, submitted.changes, result, commit


def defer(submitted: Submitted, why: str) -> Finished:
    """Cancel a check job that must not keep waiting; the project is recorded as deferred to the next run."""
    cancelled = common.cancel(submitted.job, f"weekly upgrade: {why}")
    shutil.rmtree(submitted.venv, ignore_errors=True)
    note = (
        f"job {submitted.job} cancelled"
        if cancelled
        else f"cancelling job {submitted.job} failed, it may still run"
    )
    return (
        Outcome(Status.DEFERRED, f"{why}; {note}; the next weekly run tries again"),
        submitted.changes,
        None,
        "",
    )


def errored(error: Exception) -> Finished:
    if isinstance(error, subprocess.CalledProcessError):
        tail = (error.stderr or "").strip().splitlines()[-3:]
        reason = f"{' '.join(map(str, error.cmd))[:120]} failed: {' | '.join(tail)}"
    else:
        reason = repr(error)
    return Outcome(Status.ERROR, reason), [], None, ""


def attempt(step: Callable[[], Finished | Submitted]) -> Finished | Submitted:
    """`step()`, with one project's failure turned into an ERROR outcome so it cannot stop the others."""
    try:
        return step()
    except Exception as error:  # noqa: BLE001 - one project's failure must not stop the others
        return errored(error)


def keeps_record(existing: dict | None, new: Status, now: dt.datetime) -> bool:
    """A quiet outcome (nothing to upgrade, or skipped or deferred for now) must not erase what `session_notice.py` still announces:
    a hold, or an upgrade applied within the last week."""
    if existing is None or new not in (
        Status.UP_TO_DATE,
        Status.SKIPPED,
        Status.DEFERRED,
    ):
        return False
    if existing.get("status") == Status.HELD:
        return (
            new is not Status.UP_TO_DATE
        )  # up to date means someone applied it by hand: the hold is over
    if existing.get("status") == Status.APPLIED:
        return now - dt.datetime.fromisoformat(existing["date"]) <= dt.timedelta(days=7)
    return False


def record(
    project: Project,
    outcome: Outcome,
    changes: list[Change],
    result: CheckResult | None,
    commit: str,
    *,
    dry_run: bool,
) -> None:
    now = dt.datetime.now(dt.UTC).replace(microsecond=0)
    folder = STATE / "dry-run" if dry_run else STATE
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / f"{project.name}.json"
    existing = json.loads(target.read_text()) if target.exists() else None
    data = {
        "name": project.name,
        "date": now.isoformat(),
        "status": str(outcome.status),
        "reason": outcome.reason,
        "changed": [asdict(change) for change in changes],
        "check": None
        if result is None
        else {**asdict(result), "kind": str(result.kind)},
        "commit": commit,
        "dry_run": dry_run,
    }
    if not keeps_record(existing, outcome.status, now):
        target.write_text(json.dumps(data, indent=2) + "\n")
    line = (
        f"{now.isoformat()} {'dry-run ' if dry_run else ''}{project.name} {outcome.status} "
        f"({len(changes)} packages) {outcome.reason}"
        + (f" commit {commit}" if commit else "")
    )
    with (STATE / "weekly.log").open("a") as log:
        log.write(line + "\n")
    print(line, flush=True)


def held_refusal(
    name: str,
    record: dict | None,
    *,
    old_lock: Path,
    new_lock: Path,
    current_lock_sha: str,
    lock: LockState,
    lock_problems: list[str],
) -> str | None:
    """None when a held upgrade may be applied without its check; otherwise why not, naming what to do instead."""
    rerun = f"run `weekly.py run --project {name}`"
    if record is None or record.get("status") != Status.HELD:
        status = record.get("status") if record else "no record"
        return f"nothing is held (last weekly outcome: {status}); {rerun} to check for an upgrade"
    check = record.get("check") or {}
    if check.get("kind") == Check.TESTS and not check.get("passed"):
        return (
            f"held because its tests failed ({record['reason']}); fix the project's code against the new versions, "
            f"then {rerun}: it applies once the tests pass"
        )
    if lock is LockState.DIRTY:
        return "uv.lock has uncommitted changes or is untracked; commit or discard them first"
    if not (old_lock.exists() and new_lock.exists()):
        return (
            f"the kept locks are gone ({old_lock.parent}); {rerun} to make them again"
        )
    if sha(old_lock) != current_lock_sha:
        return f"uv.lock changed since the hold, so the kept upgrade is stale; {rerun}"
    if lock_problems:
        return (
            f"uv.lock does not describe the venv ({len(lock_problems)} differences, e.g. {lock_problems[0]}); "
            "bring them back in line first"
        )
    return None


def apply_held(name: str) -> int:
    """Apply the lock a hold kept, without its check: the owner's call at a study boundary (owner 2026-10-29)."""
    projects = {p.name: p for p in all_projects()}
    if name not in projects:
        sys.exit(f"unknown project: {name}")
    project = projects[name]
    scratch = CACHE / name
    target = STATE / f"{name}.json"
    held = json.loads(target.read_text()) if target.exists() else None
    STATE.mkdir(parents=True, exist_ok=True)
    with (STATE / "weekly.lock").open("w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            sys.exit("another weekly upgrade is running")
        state = lock_state(project)
        current = sha(project.path / "uv.lock")
        refusal = held_refusal(
            name,
            held,
            old_lock=scratch / "uv.lock.old",
            new_lock=scratch / "uv.lock.new",
            current_lock_sha=current,
            lock=state,
            lock_problems=describes_venv(project),
        )
        if refusal:
            print(f"[apply-held] {name}: not applied: {refusal}", flush=True)
            return 1
        changes = changed_packages(scratch / "uv.lock.old", scratch / "uv.lock.new")
        note = f"Applied by hand from a hold; the check was skipped. Held because: {held['reason']}"
        print(f"[apply-held] {name}: {note}", flush=True)
        commit = apply(project, scratch / "uv.lock.new", changes, current, state, note)
        record(
            project,
            Outcome(
                Status.APPLIED,
                f"by hand from the hold, check skipped (held: {held['reason']})",
            ),
            changes,
            None,
            commit,
            dry_run=False,
        )
    return 0


def all_projects() -> list[Project]:
    projects = load_registry()
    found = discover(projects, load_discovery())
    for project in found:
        print(
            f"[weekly] found {project.name} ({project.path}), not in projects.toml: check `{project.command}`"
        )
    return projects + found


def abandon(waiting: list[Submitted], *, dry_run: bool) -> None:
    """Cancel every check job still waiting and record its project as deferred: no check outlives the run."""
    for submitted in waiting:
        outcome = defer(submitted, "the run was stopped before the check finished")
        record(submitted.project, *outcome, dry_run=dry_run)


def conclude(submitted: Submitted, *, done: bool, dry_run: bool) -> Finished:
    """A check job that has left the queue is read; one that has not, at the deadline, is deferred."""
    if done:
        return finish(submitted, dry_run=dry_run)
    return defer(submitted, "the check job had not finished by the run's deadline")


def settle(
    waiting: list[Submitted],
    *,
    dry_run: bool,
    deadline_at: float,
    poll_seconds: float,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> None:
    """Apply or hold each project as its own check job leaves the queue; a job still queued at `deadline_at` is
    cancelled and its project recorded as deferred. An error or stop signal abandons the jobs still waiting."""
    waiting = list(waiting)
    try:
        while waiting:
            queued = common.queued_job_ids()
            past = clock() >= deadline_at
            for submitted in list(waiting):
                done = queued is not None and submitted.job not in queued
                if not (done or past):
                    continue
                waiting.remove(submitted)
                outcome = attempt(
                    partial(conclude, submitted, done=done, dry_run=dry_run)
                )
                record(submitted.project, *outcome, dry_run=dry_run)
            if waiting:
                sleep(poll_seconds)
    except BaseException:
        abandon(waiting, dry_run=dry_run)
        raise


def run_all(
    names: list[str],
    *,
    dry_run: bool,
    deadline_hours: float,
    poll_seconds: float,
    level: str,
) -> int:
    projects = all_projects()
    if names:
        unknown = set(names) - {p.name for p in projects}
        if unknown:
            sys.exit(f"unknown project(s): {sorted(unknown)}")
        projects = [p for p in projects if p.name in names]
    STATE.mkdir(parents=True, exist_ok=True)
    with (STATE / "weekly.lock").open("w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            sys.exit("another weekly upgrade is running")
        deadline_at = time.monotonic() + deadline_hours * SECONDS_PER_HOUR
        waiting: list[Submitted] = []
        try:
            for project in projects:
                prepared = attempt(lambda p=project: prepare(p, dry_run=dry_run, level=level))
                if isinstance(prepared, Submitted):
                    waiting.append(prepared)
                else:
                    record(project, *prepared, dry_run=dry_run)
        except BaseException:
            abandon(waiting, dry_run=dry_run)
            raise
        settle(
            waiting,
            dry_run=dry_run,
            deadline_at=deadline_at,
            poll_seconds=poll_seconds,
        )
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument(
        "--project",
        action="append",
        default=[],
        help="repeatable; default every project",
    )
    r.add_argument(
        "--dry-run",
        action="store_true",
        help="check, record under dry-run/, apply nothing",
    )
    r.add_argument(
        "--deadline-hours",
        type=float,
        default=24.0,
        help="the run stops waiting this long after it starts (preparing every project counts); a check job still "
        "queued then is cancelled and its project deferred to the next run. The systemd unit's TimeoutStartSec must "
        "exceed it",
    )
    r.add_argument(
        "--check-level",
        default="high",
        help="the slurm waiting level of the check jobs (submit.py --level): small jobs that gate every project's "
        "upgrade, so they go to the front of the waiting line by default; a level never stops a running job",
    )
    r.add_argument(
        "--poll-seconds",
        type=float,
        default=30.0,
        help="how often the queue is read while checks run",
    )
    h = sub.add_parser(
        "apply-held", help="apply a held upgrade's kept lock without its check"
    )
    h.add_argument("name")
    return ap


def terminated(signum: int, _frame: object) -> None:
    """Unwind like an error, ignoring any further SIGTERM: a second one (timeout(1) passing its own on, a repeated stop)
    would otherwise cut short the cleanup that cancels the waiting check jobs (2026-11-16: it left job 2759 orphaned)."""
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    sys.exit(128 + signum)


def stop_on_terminate() -> None:
    """A SIGTERM (systemd's start timeout, `systemctl stop`) unwinds like an error, so waiting check jobs are cancelled."""
    signal.signal(signal.SIGTERM, terminated)


def main() -> None:
    args = build_parser().parse_args()
    if args.cmd == "apply-held":
        sys.exit(apply_held(args.name))
    stop_on_terminate()
    sys.exit(
        run_all(
            args.project,
            dry_run=args.dry_run,
            deadline_hours=args.deadline_hours,
            level=args.check_level,
            poll_seconds=args.poll_seconds,
        )
    )


if __name__ == "__main__":
    main()
