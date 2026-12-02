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
