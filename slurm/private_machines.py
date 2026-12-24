"""Which machines people have added for themselves, for the site's admins: name, kind and owner, nothing more (D67).

One file a user in `STATE_DIR/private`, which everybody may put theirs into and only the admin group may list. A file counts only when it belongs
to the user it is named after.
"""

from __future__ import annotations

import json
import os
import pwd
import stat
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import gpu_jobs
import machines

FOLDER = "private"
#: The admin group reads it: the folder hands its group on (setgid).
MODE = 0o640
#: More than this is no list of machines.
MOST_BYTES = 64 * 1024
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
    text, path = json.dumps(kinds), _folder() / f"{gpu_jobs.current_user()}.json"
    try:
        if (path.read_text(encoding="utf-8") if path.exists() else "{}") == text:
            return
        with open(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, MODE), "w", encoding="utf-8") as handle:
            os.fchmod(handle.fileno(), MODE)
            handle.write(text)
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
        try:
            with open(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), encoding="utf-8") as handle:
                seen = os.fstat(handle.fileno())
                if not stat.S_ISREG(seen.st_mode) or seen.st_uid != pwd.getpwnam(path.stem).pw_uid:
                    continue
                kinds = json.loads(handle.read(MOST_BYTES))
            yield from (Private(path.stem, str(name), str(kind)) for name, kind in kinds.items())
        except (OSError, ValueError, KeyError, AttributeError):
            continue
