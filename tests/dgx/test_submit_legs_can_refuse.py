"""Tests that each leg of ``dgx_submit.sh`` can actually refuse.

Each test names the mutation it would catch. A leg that cannot report failure
is worse than no leg: it prints OK, the launch proceeds, and nothing in the
output distinguishes a gate that checked from a gate that could not.
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import pytest

SUBMIT: Path = Path(__file__).resolve().parents[2] / "dgx" / "dgx_submit.sh"

#: ``on_box`` runs its argument through a FRESH shell, ``bash -c`` locally and
#: the login shell over ssh. Neither inherits ``set -o pipefail`` from this
#: script, so a pipe inside the command string hands the leg the LAST stage's
#: exit status rather than the check's.
_ON_BOX_CALL = re.compile(r"on_box\s+(\"(?:[^\"\\]|\\.)*\")", re.DOTALL)


def _logical_lines(text: str) -> str:
    """Join backslash continuations so a call split across lines reads as one."""
    return text.replace("\\\n", " ")


def _on_box_command_strings() -> list[str]:
    return _ON_BOX_CALL.findall(_logical_lines(SUBMIT.read_text()))


def test_the_script_is_where_the_tests_think_it_is() -> None:
    """MUTATION: moving or renaming the script, leaving these tests vacuous.

    Every other test here reads this file. If it is absent they would all pass
    by finding nothing, which is the exact failure mode they exist to catch.
    """
    assert SUBMIT.is_file()
    assert _on_box_command_strings(), "no on_box call sites found, so nothing below checked anything"


@pytest.mark.parametrize("cmd", _on_box_command_strings())
def test_no_on_box_command_ends_in_a_pipe(cmd: str) -> None:
    """MUTATION: piping an on_box command through tail, head, grep or tee.

    The caller's ``set -o pipefail`` does not cross into the shell on_box
    spawns, so the leg would read the pager's exit status, which is 0 whenever
    it can write. Truncate on THIS side of on_box, where pipefail is in force.
    """
    outside_single_quotes = re.sub(r"'[^']*'", "", cmd)
    assert "|" not in outside_single_quotes, (
        f"on_box command contains a pipe, so this leg cannot refuse: {cmd.strip()}"
    )


def test_a_piped_remote_command_really_does_lose_the_failure() -> None:
    """MUTATION: deciding the rule above is theoretical and deleting it.

    Runs the real on_box shape both ways against a command that genuinely
    fails, and proves the pipe is what swallows it.
    """
    on_box = 'on_box() { bash -c "$1"; }\n'
    failing = f"{sys.executable} -c 'import nonexistent_module_xyz' 2>&1"

    piped = subprocess.run(
        ["bash", "-c", f'set -euo pipefail\n{on_box}on_box "{failing} | tail -20"'],
        capture_output=True,
    )
    plain = subprocess.run(
        ["bash", "-c", f'set -euo pipefail\n{on_box}on_box "{failing}"'],
        capture_output=True,
    )

    assert plain.returncode != 0, "control: the command must really fail"
    assert piped.returncode == 0, "the pipe is what hides the failure"
