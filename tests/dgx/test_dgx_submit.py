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
