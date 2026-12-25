#!/usr/bin/env python3
"""Which word of a job's command is the program it runs: the first, unless the command starts with `env` or `timeout`.

    slurm/command_words.py -- WORD...     # prints the program's index, or exits 2 with the reason

A job written `env NAME=value ... .venv/bin/python -m pkg` runs the venv's python, not `/usr/bin/env`; a check that reads
the first word judges the wrong file (13 Dec 2026: a part-time machine passed the check on `/usr/bin/env` and the job
died there with exit 127, its real interpreter built for another architecture). Every check that needs the program
asks here: the part-time path checks (`portability.named_paths`), the remote import check (`remote.interpreter`) and
the DGX gate's hostguard leg (`dgx/dgx_submit.sh`, through the command line above).

Stdlib only and nothing done on import, so the shell script and the tools on any machine can use it. GNU env's options
(coreutils `env --help`, `env.c`): `-i`/`--ignore-environment`, `-u`/`--unset NAME`, `-v`/`--debug`,
`--block-signal[=SIG]`, `--default-signal[=SIG]`, `--ignore-signal[=SIG]`, `--list-signal-handling` and `--` (end of
options); a lone `-` is `-i` and also ends the options; then every word holding `=` sets a variable (env tests for an `=`
anywhere, not for a shell name), and the next word is the program, itself perhaps an env again. Refused, naming the
remedy: `-S`/`--split-string` (it makes more words out of one), `-C`/`--chdir` (the program and its files are then found
from another folder than the one a check looks in), `-0`/`--null` (env refuses it with a command), and any option not
listed. `timeout [OPTION]... DURATION COMMAND` (coreutils timeout(1)) is read past in the same way. Only `env` on PATH, `/usr/bin/env` and `/bin/env` count as env: a file of the job's own named env is its program.
"""

from __future__ import annotations

import sys
from collections.abc import Sequence
from dataclasses import dataclass

#: The words that run the system's env; any other path ending in `env` is a file of the job's own.
SYSTEM_ENV = frozenset({"env", "/usr/bin/env", "/bin/env"})
SYSTEM_TIMEOUT = frozenset({"timeout", "/usr/bin/timeout", "/bin/timeout"})
_TIMEOUT_FLAGS = frozenset({"--foreground", "--preserve-status", "--verbose", "-f", "-p", "-v"})
_TIMEOUT_VALUES = {"-k": "--kill-after", "-s": "--signal"}
#: env's short options that take no argument, the one whose argument is the rest of the word or the next word, and the
#: one that empties the environment.
_SHORT_FLAGS = frozenset("iv")
_SHORT_UNSET, _SHORT_CLEAR = "u", "i"
#: env's long options that take no argument, the one that must be given one (`--unset NAME` or `--unset=NAME`), and
#: those that may only be attached (`--block-signal=SIG`).
_LONG_FLAGS = frozenset({"--ignore-environment", "--debug", "--list-signal-handling"})
_LONG_UNSET, _LONG_CLEAR = "--unset", "--ignore-environment"
_LONG_OPTIONAL_ATTACHED = frozenset({"--block-signal", "--default-signal", "--ignore-signal"})
_REMEDY = "write the command without env's {word}, or give the program as its first word"
_WHY = {"-S": "", "--split-string": "", "-C": " (the program and its files would be found from another folder)",
        "--chdir": " (the program and its files would be found from another folder)", "-0": " (env refuses it with a command)",
        "--null": " (env refuses it with a command)"}
_PATH = "PATH"


@dataclass(frozen=True)
class EnvWords:
    """What a command's leading env does before its program runs: which word the program is, the variables it sets
    (`NAME=VALUE` words, in order) and whether the program is looked up on another PATH than the caller's."""

    program: int
    assignments: tuple[str, ...] = ()
    path_changed: bool = False


@dataclass(frozen=True)
class _Option:
    after: int  # the index after the option and its argument
    clears: bool = False  # empties the environment (PATH included)
    unsets: str = ""  # the variable it removes


def _refused(word: str, name: str) -> ValueError:
    return ValueError(f"env option {word!r} is not one a check can read past{_WHY.get(name, '')}; "
                      + _REMEDY.format(word=name))


def _option(command: Sequence[str], at: int) -> _Option | None:
    """The env option at `at`; None when `command[at]` is not one (options have ended)."""
    word = command[at]
    if word.startswith("--"):
        name, equals, value = word.partition("=")
        if name in _LONG_FLAGS and not equals:
            return _Option(at + 1, clears=name == _LONG_CLEAR)
        if name == _LONG_UNSET:
            return _Option(at + 1, unsets=value) if equals else _Option(at + 2, unsets=_word(command, at + 1))
        if name in _LONG_OPTIONAL_ATTACHED:
            return _Option(at + 1)
        raise _refused(word, name)
    if word.startswith("-") and word != "-":
        clears = False
        for position, letter in enumerate(word[1:], start=1):
            if letter == _SHORT_UNSET:
                rest = word[position + 1:]
                return (_Option(at + 1, clears, rest) if rest else _Option(at + 2, clears, _word(command, at + 1)))
            if letter not in _SHORT_FLAGS:
                raise _refused(word, f"-{letter}")
            clears = clears or letter == _SHORT_CLEAR
        return _Option(at + 1, clears)
    return None


def _word(command: Sequence[str], at: int) -> str:
    return command[at] if at < len(command) else ""


def _after_timeout(command: Sequence[str]) -> int:
    """The index of the word after `timeout`, its options and its duration."""
    at = 1
    while at < len(command) and command[at].startswith("-"):
        word = command[at]
        at += 1
        if word == "--":
            break
        if word in _TIMEOUT_VALUES or word in _TIMEOUT_VALUES.values():
            at += 1
        elif word not in _TIMEOUT_FLAGS and word[:2] not in _TIMEOUT_VALUES and word.partition("=")[0] not in _TIMEOUT_VALUES.values():
            raise ValueError(f"timeout option {word!r} is not one a check can read past; leave it out, or give the program as the first word")
    if at + 1 >= len(command):
        raise ValueError(f"{' '.join(command)!r} names no program after timeout; give the program as its first word")
    return at + 1


def read(command: Sequence[str]) -> EnvWords:
    """What `command`'s leading env, if any, does (several envs in a row are read through). Raises ValueError naming the
    word and the remedy when the program cannot be told."""
    if not command:
        raise ValueError("the command is empty; give the program as its first word")
    if command[0] in SYSTEM_TIMEOUT:
        at = _after_timeout(command)
        inner = read(command[at:])
        return EnvWords(at + inner.program, inner.assignments, inner.path_changed)
    if command[0] not in SYSTEM_ENV:
        return EnvWords(0)
    at, changed = 1, False
    while at < len(command):
        if command[at] == "--":
            at += 1
            break
        if command[at] == "-":  # a lone dash is -i, and env reads no option after it
            at, changed = at + 1, True
            break
        option = _option(command, at)
        if option is None:
            break
        at, changed = option.after, changed or option.clears or option.unsets == _PATH
    first = at
    while at < len(command) and "=" in command[at]:
        at += 1
    if at >= len(command):
        raise ValueError(f"{' '.join(command)!r} names no program after env; give the program as its first word")
    assignments = tuple(command[first:at])
    changed = changed or any(word.partition("=")[0] == _PATH for word in assignments)
    inner = read(command[at:])
    return EnvWords(at + inner.program, assignments + inner.assignments, changed or inner.path_changed)


def program_index(command: Sequence[str]) -> int:
    """The index of the word `command` runs as its program: 0, or the first word after a leading env, its options and
    its NAME=VALUE words (`read`). Raises ValueError naming the word and the remedy when that word cannot be told."""
    return read(command).program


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
