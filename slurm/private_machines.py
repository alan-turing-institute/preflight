"""Which machines people have added for themselves, for the site's admins: name, kind and owner, nothing more (D67).

One file a user in `STATE_DIR/private`, which everybody may put theirs into and only the admin group may list. A file counts only when it belongs
to the user it is named after.
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import gpu_jobs
import machines

FOLDER = "private"
#: The admin group reads it: the folder hands its group on (setgid).
MODE = 0o640
SLURM = "slurm"


@dataclass(frozen=True)
class Private:
    owner: str
    name: str
    kind: str


def _folder() -> Path:
    return gpu_jobs.STATE_DIR / FOLDER


def tell(mine: machines.Mine) -> None:
    """Write down this user's own machines, when they have changed. A site whose folder is not there, or takes no file, goes without."""
    kinds = {name: str(there.kind) if (there := mine.site.outside.get(name)) else SLURM for name in sorted(mine.own)}
    me = gpu_jobs.current_user()
    path = _folder() / f"{me}.json"
    if (gpu_jobs.read_json(path, me) or {}) == kinds:
        return
    try:  # anybody may have put something else under this name: it must not make the guard wait (O_NONBLOCK), nor be written to (fchmod fails)
        with open(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK, MODE), "w", encoding="utf-8") as handle:
            os.fchmod(handle.fileno(), MODE)
            handle.truncate(0)
            json.dump(kinds, handle)
    except OSError:
        return


def everybodys() -> Iterator[Private]:
    """What the others have told; nothing for a user who may not list the folder."""
    me = gpu_jobs.current_user()
    try:
        paths = sorted(path for path in _folder().iterdir() if path.suffix == ".json" and path.stem != me)
    except OSError:
        return
    for path in paths:
        yield from (Private(path.stem, str(name), str(kind)) for name, kind in (gpu_jobs.read_json(path, path.stem) or {}).items())
