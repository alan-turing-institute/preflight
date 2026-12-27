"""How a job ended, in one of three words, and why a failed one did, in words short enough to stand in a list: jobs with the same words have one cause."""

from __future__ import annotations

import re
import signal
from enum import StrEnum

#: The most letters of a cause, told whole or not at all: a sentence that gives its reason at the end fits.
LONGEST = 120
#: A failure in the code's own words that do not fit: the opened job tells them.
OWN_CHECK = "A long error message: open a job to read it"
#: The name of a function or a set before the reason ("ours_folds: ..."), or the same word twice ("abalone: abalone/x.csv is missing").
_CODE_NAME = re.compile(r"^(?:\w+_\w+:\s+|(\w+):\s+(?=\1\b))")
#: Where a reason ends and advice or detail begins.
_REASON_ENDS = re.compile(r"[.:;]\s+(?=[Rr]un\b)|\.\s+(?=[A-Z])|;\s+")
#: A shell's code for a command it cannot find (POSIX, sh: Exit Status for Commands).
NOT_FOUND = "127:0"
NOT_KNOWN = "Reason not known"
NO_ERROR, NO_LOG = f"{NOT_KNOWN}: no error in its log", f"{NOT_KNOWN}: no log"

#: slurm's words for an end that says by itself why (sacct(1), JOB STATE CODES).
BY_STATE = {"OUT_OF_MEMORY": "Ran out of memory", "TIMEOUT": "Ran out of time", "NODE_FAIL": "The machine went down", "BOOT_FAIL": "The machine did not start"}
#: An exception's name with its module, before its message; and a slurm line's time.
_RAISED = re.compile(r"^(?:[A-Za-z_]\w*\.)*([A-Za-z_]\w*)(?::\s+|$)")
_STAMP = re.compile(r"^\[[^\]]*\]\s*(?:error:\s*)?")
_NO_FILE = re.compile(r"No such file or directory: ['\"]([^'\"]+)")
_NO_FOLDER = re.compile(r"couldn't chdir to [`']([^`']+)'")
_NO_PACKAGE = re.compile(r"No module named ['\"]([\w.]+)")
#: What is another one in each run of the same job: its folder on another machine, a day, a long number.
_OF_ONE_RUN = re.compile(r"\bgj-\d+-\d+\b|\b\d{4}-\d\d-\d\d\b|\b\d{8}(?:-\d+)*\b|\b\d{5,}\b")


#: An exception's name that is itself the reason ("CheckpointUnresolvable"); one that ends like this only says that there is one.
_NO_REASON = ("Error", "Exception", "Interrupt", "Warning", "Exit")
_WORD_IN_NAME = re.compile(r"[A-Z][a-z]+|[A-Z]+(?![a-z])")
#: A shell adds this to the number of the signal that ended a command; slurm gives the signal by itself after the colon (sacct(1), ExitCode).
BY_SIGNAL = 128


class Outcome(StrEnum):
    WELL = "well"
    FAILED = "failed"
    CANCELLED = "cancelled"


def outcome(state: str) -> Outcome:
    """Of slurm's word for a job that is over. One pushed out by another was stopped, and did not fail."""
    return {"COMPLETED": Outcome.WELL, "CANCELLED": Outcome.CANCELLED, "PREEMPTED": Outcome.CANCELLED}.get(state, Outcome.FAILED)


def _tail(path: str) -> str:
    """The last two parts of a path; none of them the folder of a single run."""
    return "/".join([part for part in path.rstrip("/").split("/") if part and not _OF_ONE_RUN.search(part)][-2:]) or path


def _cut(text: str) -> str:
    """The reason alone; one that is still too long is told in the opened job, never in half."""
    words = _REASON_ENDS.split(_CODE_NAME.sub("", " ".join(text.split())), maxsplit=1)[0].rstrip(".")
    if not 0 < len(words) <= LONGEST:
        return OWN_CHECK
    return words[0].upper() + words[1:] if words.split()[0].isalpha() else words  # a name of the code keeps its letters


def _signal(exit_code: str) -> str:
    """The signal that ended it, in the system's words; "" when none did."""
    code, _, by = exit_code.partition(":")
    number = int(by or 0) or (int(code) - BY_SIGNAL if code.isdigit() else 0)
    return (signal.strsignal(number) or "") if 0 < number < signal.NSIG else ""


def cause(state: str, exit_code: str, line: str | None) -> str:
    """Why a job failed: `line` is what its log says of it, "" when that names no error, None when there is no log to read."""
    if state in BY_STATE:
        return BY_STATE[state]
    if exit_code == NOT_FOUND and not line:
        return "Command not found"
    if not line:
        return _signal(exit_code) or (NO_LOG if line is None else NO_ERROR)
    if "memory stop-gap" in line:  # the words of our own guard (`memory_guard.py`)
        return "Stopped to free memory"
    if found := _NO_FILE.search(line):
        return f"File not found: {_tail(found[1])}"
    if found := _NO_FOLDER.search(line):
        return f"Folder not found: {_tail(found[1])}"
    if found := _NO_PACKAGE.search(line):
        return f"Package missing: {found[1]}"
    said = _STAMP.sub("", line)
    raised = _RAISED.match(said)
    name, message = (raised[1], said[raised.end():]) if raised else ("", said)
    if name and not name.endswith(_NO_REASON) and len(words := _WORD_IN_NAME.findall(name)) > 1:
        return " ".join(words).capitalize()
    if name and not message.strip(" '\"").count(" "):  # one word alone, as a KeyError's: it says nothing without the name
        return _cut(f"{name}: {message}" if message else name)
    message = re.sub(r"(?<![\w.])/\S*/\S+", lambda path: _tail(path[0]), message)
    return _cut(_OF_ONE_RUN.sub("N", message))
