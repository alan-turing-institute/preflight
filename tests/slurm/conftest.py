"""Make `slurm/*.py` importable as plain modules from here (standalone drivers, not a package)."""

from __future__ import annotations

import dataclasses
import os
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path

import pytest

SLURM: Path = Path(__file__).resolve().parents[2] / "slurm"
if str(SLURM) not in sys.path:
    sys.path.insert(0, str(SLURM))
# Every tool reads a site file on import: the tests read the fixture below, never the machine's.
os.environ["GPUJOBS_SITE"] = str(SLURM.parent / "tests" / "slurm" / "fixtures" / "site.toml")
# Nor the machines of the person who runs them (`machines.py`).
os.environ["XDG_CONFIG_HOME"] = str(SLURM.parent / "tests" / "slurm" / "fixtures" / "no-config")
# Nor may one write into that person's own records (`submit.py --site` notes what it sent).
_STATE = tempfile.TemporaryDirectory(prefix="gpujobs-tests-")
os.environ["XDG_STATE_HOME"] = _STATE.name
os.environ["XDG_CACHE_HOME"] = f"{_STATE.name}/cache"  # nor into their cache
# Nor may one queue or cancel a job here, or reach another machine. These stand-ins go when the tests end, so nothing a test starts may
# outlive it (`tests/conftest.py`). A test that needs these commands puts its own before them.
_GUARD = Path(_STATE.name) / "no-real-commands"
_GUARD.mkdir()
for _command in ("sbatch", "scancel", "ssh", "systemctl", "gpujobs-pool"):  # rsync stays: between two folders here it is real, and elsewhere it needs ssh
    (_GUARD / _command).write_text(f"#!/bin/sh\necho 'a test tried to run the real {_command}' >&2\nexit 1\n")
    (_GUARD / _command).chmod(0o755)
os.environ["PATH"] = f"{_GUARD}:{os.environ['PATH']}"


@pytest.fixture(autouse=True)
def nobody_lends(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Nor may one ask the people who really lend something on this machine (`borrowed.py`)."""
    from outside import borrowed

    monkeypatch.setattr(borrowed, "SOCKETS", tmp_path / "no-lenders")


def a_reading(**fields: object) -> object:
    """A `sites_view.Reading` of a small free site, with `fields` in place of its own."""
    import sites_view

    base = {"at": 0.0, "host": "box", "login": "me", "gpus": 1, "gpus_free": 1, "gpus_ours": 0, "gpus_others": 0, "cpus": 8, "cpus_free": 8,
            "waiting_others": 0, "mem_mb": 1000, "mem_free_mb": 1000, "cards": (), "facts": None, "torch_package": "", "facts_at": 0.0, "closed": (), "all_closed": False, "jobs": ()}
    return sites_view.Reading(**{**base, **fields})


def a_record(machine: str, *, card: object = None, identity: str = "", **fields: object) -> object:
    """A `specs.Record` of a machine with two kinds of core and, with `card`, a GPU; `fields` in place of its own."""
    import gpu_jobs
    import specs

    card = card or gpu_jobs.Card("NVIDIA X1", 16.0, "1")
    facts = specs.Facts((specs.CoreKind(4, 8, "Fast", 3.0), specs.CoreKind(4, 4, "Slow", 2.0)), 100.0, (card,))
    base = {"machine": machine, "identity": identity or machine, "at": 1e9, "facts": facts, "copy_cores": 8, "copy_gb_s": 90.0, "torch": "2.15.0+cu132",
            "torch_package": "2.15.0", "gpu": specs.OnGpu(card.name, 2.0, 50.0, 200.0), "cores": specs.OnCores(8, 20.0, {"3000": 40.0, "2000": 70.0})}
    return specs.Record(**{**base, **fields})


@pytest.fixture
def make_cgroup(tmp_path: Path) -> Callable[..., Path]:
    """A fake job cgroup under tmp_path: 4.35 GB current, 0.6 GB page cache of which 0.05 GB shmem (3.80 GB held),
    no memory limit, pids 100 and 101."""

    def make(name: str = "job", *, current: int = 4_350_000_000, cache: int = 600_000_000, shmem: int = 50_000_000,
             limit: str = "max", pids: str = "100\n101\n") -> Path:
        cgroup = tmp_path / name
        cgroup.mkdir(parents=True)
        (cgroup / "memory.current").write_text(f"{current}\n")
        (cgroup / "memory.stat").write_text(f"anon 1\nfile {cache}\nshmem {shmem}\n")
        (cgroup / "memory.max").write_text(f"{limit}\n")
        (cgroup / "cgroup.procs").write_text(pids)
        return cgroup

    return make


@pytest.fixture
def built_by(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Callable[..., str]:
    """`make(BODY)`: a uv that notes each call in `uv-calls` and runs that shell line for it, first on the PATH; the text for `Work.environment`."""
    from outside import environment
    from site_config import Runs

    def make(body: str, **fields: object) -> str:
        uv = tmp_path / "uv-bin" / "uv"
        uv.parent.mkdir(exist_ok=True)
        uv.write_text(f'#!/bin/sh\n[ "$1" = --version ] && {{ echo uv 9.9.9; exit; }}\necho "$@" >> {tmp_path}/uv-calls\nenv > {tmp_path}/uv-env\n'
                      f'mkdir -p "$UV_PROJECT_ENVIRONMENT"\n{body}\n')
        uv.chmod(0o755)
        monkeypatch.setenv("PATH", f"{uv.parent}{os.pathsep}{os.environ['PATH']}")
        recipe = environment.Recipe(**{"folder": environment.FOLDER + "new", "files": (), "words": ("--extra", "plots"), "uv": "1.0.0", **fields})
        return recipe.text(Runs.CUDA)

    return make


def with_folders_from_here(work: object, base: Path) -> object:
    """`work` (an outside `Work`) with a folder it reads and one it writes, neither in its repository, and a command that names their parent."""
    from outside.carried import FROM_HERE, landing, sent_whole
    from outside.provider import PROJECT

    (base / "far" / "reads").mkdir(parents=True)
    (base / "far" / "reads" / "a").write_text("read")
    (base / "far" / "writes").mkdir()
    (base / "far" / "writes" / "earlier").write_text("earlier")
    line = 'cat "$1/reads/a" "$1/writes/earlier" > "$1/writes/new"'
    return dataclasses.replace(work, command=("sh", "-c", line, "sh", f"{PROJECT}/{FROM_HERE}{base / 'far'}"), carried=(sent_whole(base / "far" / "reads"),),
                               fetch=((landing(base / "far" / "writes"), str(base / "far" / "writes")),), check=f"test -d {PROJECT}/{FROM_HERE}{base}/far/writes", resumes=True)
