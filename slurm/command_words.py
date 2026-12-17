#!/usr/bin/env python3
"""Which word of a job's command is the program it runs: the first, unless the command starts with `env`.

    slurm/command_words.py -- WORD...     # prints the program's index, or exits 2 with the reason

A job written `env NAME=value ... .venv/bin/python -m pkg` runs the venv's python, not `/usr/bin/env`; a check that reads
the first word judges the wrong file (13 Dec 2026: a part-time machine passed the check on `/usr/bin/env` and the job
died there with exit 127, its real interpreter built for another architecture). Every check that needs the program
asks here: the part-time path checks (`portability.named_paths`), the remote import check (`remote.interpreter`) and
the DGX gate's hostguard leg (`dgx/dgx_submit.sh`, through the command line above).

Stdlib only and nothing done on import, so the shell script and the tools on any machine can use it. GNU env's options
(coreutils `env --help`): `-i`/`--ignore-environment`, `-0`/`--null`, `-u`/`--unset NAME`, `-C`/`--chdir DIR`,
`-v`/`--debug`, `--block-signal[=SIG]`, `--default-signal[=SIG]`, `--ignore-signal[=SIG]`, `--list-signal-handling`,
a lone `-` (same as `-i`) and `--` (end of options); then `NAME=VALUE` words. `-S`/`--split-string` makes more words
out of one, so the program cannot be told from the words: refused, as is anything else.
"""

from __future__ import annotations

import os
import re
import sys
from collections.abc import Sequence

ENV = "env"
#: env's short options that take no argument, and those whose argument is the rest of the word or the next word.
_SHORT_FLAGS = frozenset("i0v")
_SHORT_WITH_ARGUMENT = frozenset("uC")
#: env's long options that take no argument, one that must be given (`--unset NAME` or `--unset=NAME`), and one that
#: may only be attached (`--block-signal=SIG`).
_LONG_FLAGS = frozenset({"--ignore-environment", "--null", "--debug", "--list-signal-handling"})
_LONG_WITH_ARGUMENT = frozenset({"--unset", "--chdir"})
_LONG_OPTIONAL_ATTACHED = frozenset({"--block-signal", "--default-signal", "--ignore-signal"})
_ASSIGNMENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*=.*", re.DOTALL)
_REMEDY = "write the command without env's {word}, or give the program as its first word"


def _after_option(command: Sequence[str], at: int) -> int | None:
    """The index after the env option at `at`; None when `command[at]` is not an env option (options have ended)."""
    word = command[at]
    if word == "-":  # a lone dash is -i
        return at + 1
    if word.startswith("--"):
        name, attached, _ = word.partition("=")
        if name in _LONG_FLAGS and not attached:
            return at + 1
        if name in _LONG_WITH_ARGUMENT:
            return at + 1 if attached else at + 2
        if name in _LONG_OPTIONAL_ATTACHED:
            return at + 1
        raise ValueError(f"env option {word!r} is not one a check can read past; " + _REMEDY.format(word=name))
    if word.startswith("-"):
        for position, letter in enumerate(word[1:], start=1):
            if letter in _SHORT_WITH_ARGUMENT:
                return at + 1 if position < len(word) - 1 else at + 2  # -uNAME, or -u NAME
            if letter not in _SHORT_FLAGS:
                raise ValueError(f"env option -{letter} (in {word!r}) is not one a check can read past; "
                                 + _REMEDY.format(word=f"-{letter}"))
        return at + 1
    return None


def program_index(command: Sequence[str]) -> int:
    """The index of the word `command` runs as its program: 0, or the first word after a leading `env`, its options and
    its NAME=VALUE words. Raises ValueError naming the word and the remedy when that word cannot be told."""
    if not command:
        raise ValueError("the command is empty; give the program as its first word")
    if os.path.basename(command[0]) != ENV:
        return 0
    at = 1
    while at < len(command):
        if command[at] == "--":
            at += 1
            break
        after = _after_option(command, at)
        if after is None:
            break
        at = after
    while at < len(command) and _ASSIGNMENT.fullmatch(command[at]):
        at += 1
    if at >= len(command):
        raise ValueError(f"{' '.join(command)!r} names no program after env; give the program as its first word")
    return at


def main(argv: Sequence[str]) -> int:
    words = list(argv[1:] if argv[:1] == ["--"] else argv)
    try:
        print(program_index(words))
    except ValueError as exc:
        print(exc, file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
