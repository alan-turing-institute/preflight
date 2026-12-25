"""Runs ON a rented machine, by the job's own Python, before the job's checks: adds the packages the job's code imports and that machine lacks.

It only adds. Whatever is installed there is held at its version, so the machine's own build of PyTorch, for its GPU, is never replaced; a package
that does not fit beside it is left out and named. It ends well whatever happens: many an import is of no use to the job at hand, and
the job's own check decides whether it can run. Argument: a JSON list of [name imported, what pip is asked for]. Standard library only.
"""

import importlib.metadata
import importlib.util
import json
import os
import re
import subprocess
import sys
import tempfile
from collections.abc import Callable, Iterable

#: A version pip can read (PEP 440): one line it cannot read would spoil the whole file.
VERSION = re.compile(r"v?(\d+!)?\d+(\.\d+)*([-_.]?(a|b|c|rc|alpha|beta|pre|preview)[-_.]?\d*)?(-\d+|[-_.]?(post|rev|r)[-_.]?\d*)?([-_.]?dev[-_.]?\d*)?"
                     r"(\+[a-z0-9]+([-_.][a-z0-9]+)*)?", re.IGNORECASE)
NAME = re.compile(r"[A-Za-z0-9]([A-Za-z0-9._-]*[A-Za-z0-9])?")
#: The end of what pip says, for one package that cannot be had.
TAIL = 200


def lacking(needs: Iterable[tuple[str, str]]) -> list[str]:
    """What pip is asked for, each once, for the names Python here cannot find."""
    return list(dict.fromkeys(asked for name, asked in needs if importlib.util.find_spec(name) is None))


def installed() -> list[str]:
    """A line for each package this machine has, which holds it at its version."""
    found = {}
    for one in importlib.metadata.distributions():  # in the order Python looks: of a package installed twice, the first is the one in use
        name = str(one.metadata["Name"])
        found.setdefault(re.sub(r"[-_.]+", "-", name).lower(), (name, str(one.version)))
    return sorted(f"{name}=={version}\n" for name, version in found.values() if NAME.fullmatch(name) and VERSION.fullmatch(version))


def pip(held: str, asked: list[str]) -> str:
    """Why pip could not install all of `asked`, "" when it did."""
    # no question is ever asked there: neither by pip nor by git for a repository that is not public
    done = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-input", "--disable-pip-version-check", "-c", held, *asked], capture_output=True, text=True,
                          errors="replace", stdin=subprocess.DEVNULL, env={**os.environ, "GIT_TERMINAL_PROMPT": "0"}, check=False)
    if not done.returncode:
        return ""
    lines = [line for line in done.stderr.splitlines() if line.strip()]
    return next((line for line in lines if line.startswith("ERROR:")), lines[-1] if lines else f"pip ended with {done.returncode}")[:TAIL]


def add(needs: Iterable[tuple[str, str]], install: Callable[[str, list[str]], str] = pip) -> str:
    """What to say of the packages added, "" when none was missing."""
    asked = lacking(needs)
    if not asked:
        return ""
    with tempfile.NamedTemporaryFile("w", suffix=".txt") as held:
        held.writelines(installed())
        held.flush()
        # all in one go; when that fails, one after the other, so that one which cannot be had keeps none of the others away
        failed = {} if not install(held.name, asked) else {one: why for one in asked if (why := install(held.name, [one]))}
    added = [one for one in asked if one not in failed]
    return "; ".join([*(["packages added there: " + ", ".join(added)] if added else []), *(f"not added: {one} ({why})" for one, why in failed.items())])


if __name__ == "__main__":
    # not the folder it stands in: a folder of logs there may have the name of a package
    sys.path[:] = [path for path in sys.path if path and os.path.realpath(path) != os.getcwd()]
    try:
        said = add(json.loads(sys.argv[1]))
    except Exception as error:  # noqa: BLE001 - the job's own check decides, not this step
        said = f"packages could not be added there: {type(error).__name__}: {error}"
    if said:
        print(said, flush=True)
