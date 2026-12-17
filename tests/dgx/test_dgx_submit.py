"""Tests for the DGX gate script's own legs, run for real on this machine.

Each test names the mutation it would catch.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

import assert_code_parity as mod

GATE = Path(mod.__file__).with_name("dgx_submit.sh")
LEG_2_REFUSED = 3  # the gate's exit code for an entrypoint that does not import on the box


def _gate(repo: Path, *, python: Path | None, body: str) -> subprocess.CompletedProcess[str]:
    """Run the gate, checks only, on a one-file project whose venv python is ``python``."""
    (repo / "src").mkdir(parents=True)
    (repo / "run.py").write_text(body)
    venv_bin = repo / ".venv" / "bin"
    venv_bin.mkdir(parents=True)
    if python is not None:
        (venv_bin / "python").symlink_to(python)
    env = {
        **os.environ,
        "AUTOCAST_DGX_HOST": "localhost",
        "AUTOCAST_DGX_ROOT": str(repo),
        "AUTOCAST_DGX_GATE_CHECK_ONLY": "1",
    }
    return subprocess.run(
        [
            "bash", str(GATE), "--repo", str(repo), "--entry", "run.py",
            "--gpu-leg-at-launch", "the test launches nothing",
        ],
        capture_output=True, text=True, env=env, cwd=repo, timeout=60, check=False,
    )  # fmt: skip


@pytest.mark.parametrize(
    ("python", "body", "shown"),
    [
        (None, "", "No such file"),
        (Path(sys.executable), "import no_such_module_here\n", "no_such_module_here"),
    ],
)
def test_leg_2_refuses_an_entrypoint_that_does_not_import(
    tmp_path: Path, python: Path | None, body: str, shown: str
) -> None:
    """Caught by: a leg that lets the output filter's exit code hide the import's.

    2 Dec 2026: the box had no .venv and leg 2 printed OK, because it piped the import
    into tail. The second case is an import that fails in a venv that exists.
    """
    ran = _gate(tmp_path / "repo", python=python, body=body)
    assert ran.returncode == LEG_2_REFUSED, ran.stdout + ran.stderr
    assert "REFUSED by leg 2" in ran.stderr
    assert "leg 2/4: OK" not in ran.stdout
    assert shown in ran.stdout + ran.stderr


def test_leg_2_passes_an_entrypoint_that_imports(tmp_path: Path) -> None:
    """Caught by: a leg 2 that refuses a working import (the gate that gets switched off)."""
    ran = _gate(tmp_path / "repo", python=Path(sys.executable), body="VALUE = 1\n")
    assert "leg 2/4: OK" in ran.stdout, ran.stdout + ran.stderr
    assert ran.returncode != LEG_2_REFUSED


LEG_4_REFUSED = 5  # the gate's exit code when the launch would run without the memory guard
INSTALL_PTH = GATE.parent.parent / "hostguard" / "install_pth.py"


@pytest.mark.parametrize(
    ("command", "shown", "code"),
    [
        (["env", "CUDA_VISIBLE_DEVICES=", ".venv/bin/python", "-I", "run.py"], "leg 4/4: OK (the command runs the venv python", 0),
        (["env", "CUDA_VISIBLE_DEVICES=", "python3", "run.py"], "REFUSED by leg 4: the command carries no hostguard", LEG_4_REFUSED),
        (["env", "-S", ".venv/bin/python run.py"], "REFUSED by leg 4: the command's program cannot be told", LEG_4_REFUSED),
        (["env", ".venv/bin/python3=1", "/bin/bash", "-c", "true"], "REFUSED by leg 4: the command carries no hostguard", LEG_4_REFUSED),
        (["env", "-C", "/tmp", ".venv/bin/python", "run.py"], "REFUSED by leg 4: the command's program cannot be told", LEG_4_REFUSED),
        (["env", "PYTHONHOME=/usr", ".venv/bin/python", "run.py"], "REFUSED by leg 4: the command carries no hostguard", LEG_4_REFUSED),
        ([".venv/bin/python", "-W", "ignore", "-S", "run.py"], "REFUSED by leg 4: the command carries no hostguard", LEG_4_REFUSED),
    ],
    ids=["env-led venv python", "env-led bare python", "env -S", "an assignment named like the venv python", "env -C",
         "PYTHONHOME away from the venv", "-S after an option's argument"],
)
def test_leg_4_reads_the_program_after_a_leading_env(tmp_path: Path, command: list[str], shown: str, code: int) -> None:
    """Caught by: a leg 4 that takes the command's first word (`env`) as its interpreter (a project's report, 29 Oct 2026)."""
    repo = tmp_path / "repo"
    (repo / "src").mkdir(parents=True)
    (repo / "run.py").write_text("VALUE = 1\n")
    subprocess.run([sys.executable, "-m", "venv", "--without-pip", str(repo / ".venv")], check=True, timeout=60)
    subprocess.run([sys.executable, str(INSTALL_PTH), str(repo / ".venv")], check=True, timeout=60, capture_output=True)
    env = {**os.environ, "AUTOCAST_DGX_HOST": "localhost", "AUTOCAST_DGX_ROOT": str(repo), "AUTOCAST_DGX_GATE_CHECK_ONLY": "1"}
    ran = subprocess.run(
        ["bash", str(GATE), "--repo", str(repo), "--entry", "run.py", "--gpu-leg-at-launch", "the test launches nothing",
         "--", *command],
        capture_output=True, text=True, env=env, cwd=repo, timeout=60, check=False,
    )  # fmt: skip
    assert ran.returncode == code, ran.stdout + ran.stderr
    assert shown in ran.stdout + ran.stderr
