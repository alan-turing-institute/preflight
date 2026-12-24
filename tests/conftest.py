"""No test may queue, cancel or change a real slurm job.

5 Dec 2026: while the ``--run-check`` refusal was being written,
``tests/slurm/test_submit.py::test_a_dry_run_runs_the_check_only_with_run_check_and_a_failing_one_is_refused``
reached ``submit.submit``'s real ``sbatch`` and queued job 3490 (``p:restart:true``, comment ``w``) on the machine's live
queue, where it waited behind real work for an hour. Nothing in the suite stood between a test and the machine's slurm.

Every test now runs with ``sbatch``, ``scancel``, ``srun`` and ``salloc`` first on the ``PATH`` as stubs that refuse
(exit 97, naming this file), and ``scontrol`` passing ``show`` and ``ping`` to the real one while refusing every
subcommand that changes a job or a node. A test that needs one of them to succeed fakes the call itself, as
``submit_for_real`` fakes ``submit.subprocess.run``; a fake installed by the test comes before this one.
"""

from __future__ import annotations

import contextlib
import os
import shutil
import signal
import subprocess
from collections.abc import Iterator
from pathlib import Path

import pytest

#: Exit status of a refused slurm command in tests (chosen to be unlike slurm's own).
REFUSED_EXIT = 97
#: The commands that create, cancel or run a job: refused whole.
REFUSED_COMMANDS = ("sbatch", "scancel", "srun", "salloc")
#: The ``scontrol`` subcommands that only read: passed to the real ``scontrol``.
SCONTROL_READS = ("show", "ping")


def _refusal(name: str) -> str:
    return (
        "#!/bin/sh\n"
        f'echo "{name} $*: refused in tests (tests/conftest.py): fake the call in the test" >&2\n'
        f"exit {REFUSED_EXIT}\n"
    )


def _scontrol(real: str | None) -> str:
    reads = "|".join(SCONTROL_READS)
    passthrough = f'exec "{real}" "$@"' if real else "exit 127"
    return (
        "#!/bin/sh\n"
        f'case "$1" in {reads}) {passthrough};; esac\n'
        'echo "scontrol $*: refused in tests (tests/conftest.py): fake the call in the test" >&2\n'
        f"exit {REFUSED_EXIT}\n"
    )


@pytest.fixture(scope="session")
def slurm_stub_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """One directory of refusing stubs for the whole session."""
    stubs = tmp_path_factory.mktemp("slurm_stubs")
    scripts = {name: _refusal(name) for name in REFUSED_COMMANDS}
    scripts["scontrol"] = _scontrol(shutil.which("scontrol"))
    for name, text in scripts.items():
        path = stubs / name
        path.write_text(text)
        path.chmod(0o755)
    return stubs


@pytest.fixture(autouse=True)
def no_real_slurm_changes(slurm_stub_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Put the refusing stubs first on the ``PATH`` of every test."""
    monkeypatch.setenv("PATH", f"{slurm_stub_dir}{os.pathsep}{os.environ.get('PATH', '')}")


@pytest.fixture(autouse=True)
def nothing_outlives_its_test(no_real_slurm_changes: None, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """End what a test started in a session of its own. 24 Dec 2026: a page under test started the real timing helper detached;
    the stubs were deleted while it ran, and it queued jobs 4920 and 4947 on the live queue."""
    started: list[subprocess.Popen] = []

    class Noted(subprocess.Popen):
        def __init__(self, *args: object, **more: object) -> None:
            super().__init__(*args, **more)
            if more.get("start_new_session"):
                started.append(self)

    monkeypatch.setattr(subprocess, "Popen", Noted)
    yield
    for child in started:
        if child.returncode is None:  # not waited for, so its number is still its own
            with contextlib.suppress(ProcessLookupError):
                os.killpg(child.pid, signal.SIGKILL)
            child.wait()
