"""Why a job failed, in words by which jobs with one cause come together. The lines are real ones, of 21 to 27 December 2026, shortened."""

from __future__ import annotations

import endings
import pytest
from endings import Outcome


@pytest.mark.parametrize(("state", "exit_code", "line", "said"), [
    ("OUT_OF_MEMORY", "0:125", "error: Detected 1 oom_kill event in StepId=5079.batch", "Ran out of memory"),
    ("TIMEOUT", "0:0", "", "Ran out of time"),
    ("FAILED", "127:0", "", "Command not found"),
    ("FAILED", "139:0", "", "Segmentation fault"),
    ("FAILED", "0:9", None, "Killed"),
    ("FAILED", "255:0", "", endings.NO_ERROR),  # an ssh that broke: 127 is no signal
    ("FAILED", "1:0", "", endings.NO_ERROR),
    ("FAILED", "1:0", None, endings.NO_LOG),
    ("FAILED", "5:0", "[job] KILLED: memory stop-gap sent SIGKILL to pid 3894005 to free memory", "Stopped to free memory"),
    ("FAILED", "1:0", "FileNotFoundError: [Errno 2] No such file or directory: '.venv/bin/autocast'", "File not found: bin/autocast"),
    ("FAILED", "127:0", "[2026-12-24T14:40:26.107] error: couldn't chdir to `/home/me/cache/pack': No such file or directory: going to /tmp instead", "Folder not found: cache/pack"),
    ("FAILED", "1:0", "ModuleNotFoundError: No module named 'study_figures'", "Package missing: study_figures"),
    ("FAILED", "1:0", "numpy.linalg.LinAlgError: SVD did not converge", "SVD did not converge"),
    ("FAILED", "1:0", "KeyError: 'today'", "KeyError: 'today'"),
    ("FAILED", "1:0", "AssertionError", "AssertionError"),
    ("FAILED", "1:0", "campaign.readout.CheckpointUnresolvable: /a/seed0/x.json picks /b/y", "Checkpoint unresolvable"),
    ("FAILED", "1:0", "ValueError: a rather long message that goes on and on, well past what any list could ever show in one line of it, and then further, to no end", endings.OWN_CHECK),
    ("FAILED", "1:0", "ValueError: ours_folds: the largest fits of these variants are faster on the GPU, this machine has one, and this job was not given it. Submit the job with a GPU",
     "The largest fits of these variants are faster on the GPU, this machine has one, and this job was not given it"),
    ("FAILED", "1:0", "ValueError: our_folds: the largest fits need the GPU; run it with --gpu", "The largest fits need the GPU"),
    ("FAILED", "1:0", "SystemExit: abalone: abalone/data.csv is missing: run `python -m fetch abalone`", "abalone/data.csv is missing"),
])
def test_a_cause_is_short_and_plain(state: str, exit_code: str, line: str | None, said: str) -> None:
    found = endings.cause(state, exit_code, line)
    assert found == said and len(found) <= endings.LONGEST


def test_what_differs_only_by_the_run_is_one_cause() -> None:
    lines = [f"FileNotFoundError: [Errno 2] No such file or directory: '/home/me/sync/.placed/gj-52{n}-0/conf/columns.yaml'" for n in (33, 38)]
    lines += [f"DataSetError: day 2026-12-2{n} of job 54{n}21 has no rows" for n in (1, 2)]
    assert [endings.cause("FAILED", "1:0", line) for line in lines] == ["File not found: conf/columns.yaml"] * 2 + ["Day N of job N has no rows"] * 2


def test_every_end_is_one_of_three() -> None:
    assert [endings.outcome(state) for state in ("COMPLETED", "CANCELLED", "PREEMPTED", "FAILED", "TIMEOUT", "NODE_FAIL", "a new word")] == [
        Outcome.WELL, Outcome.CANCELLED, Outcome.CANCELLED, *[Outcome.FAILED] * 4]
