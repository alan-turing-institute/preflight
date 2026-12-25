"""What a machine is called, who may send jobs to it through the pool, and from which projects: one rule for every kind of machine.

The same keys stand in every machine's table of the site file (`[[nodes]]`, `[remote.NAME]`, `[outside.NAME]`): `title`, `owner`,
`users`, `projects`, `ends`, and `torch_python`, with which the machine is timed (`measuring.py`). It is a rule for jobs sent through these tools, not a lock on the machine: what
slurm or an account there allows is theirs to say.
"""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from datetime import date
from pathlib import Path

#: The keys an `Access` is read from, with what each means when it is left out.
KEYS = {"title": "", "owner": "", "users": (), "projects": (), "ends": None, "torch_python": ""}

#: The project of what these tools send for themselves (timing a machine): nobody's, so a machine's list of projects says nothing of it.
TOOLS_PROJECT = "gpujobs"


def git(repo: Path, *words: str) -> str:
    """What git prints there, "" when it is no repository or git fails."""
    done = subprocess.run(["git", "-C", str(repo), *words], capture_output=True, text=True, check=False)
    return done.stdout if done.returncode == 0 else ""


def tracked(repo: Path, *names: str) -> list[str]:
    """The files git tracks among these files and folders, by their names in `repo`. Without `-z` git quotes a name that is not plain ASCII."""
    return [name for name in git(repo, "ls-files", "-z", "--", *(f":(literal){name}" for name in names)).split("\0") if name] if names else []


def _is_folder(entry: str) -> bool:
    return "/" in entry or entry.startswith("~")


def _checkouts(place: Path) -> list[Path]:
    """The real path of `place` and, for a git worktree kept elsewhere, of the main checkout it belongs to."""
    found = [place.resolve()]
    if place.is_dir() and (common := git(place, "rev-parse", "--path-format=absolute", "--git-common-dir").strip()):
        found.append(Path(common).resolve().parent)
    return found


@dataclass(frozen=True)
class Access:
    owner: str = ""  # the Unix user whose machine or account it is; "": the site's own
    users: tuple[str, ...] = ()  # who may use it beside its owner; empty: everyone
    projects: tuple[str, ...] = ()  # project names, or folders ("~/dev/x"): what lies inside counts; empty: every project
    ends: date | None = None  # the day it goes; shown with it, and blocks nothing
    title: str = ""  # what the pages call it; "": its name, which the commands always use
    torch_python: str = ""  # the Python there that has PyTorch, to time the machine with (`~` allowed); "": its `python3`
    file: str = ""  # the file of its user's own it stands in (`machines.py`), "" for the site file; no key of the table

    @property
    def end(self) -> str:
        """The day it goes, for a reader; "" without one."""
        return f"ends {self.ends:%d %b %Y}" if self.ends else ""

    def admits(self, user: str) -> bool:
        return not self.users or user == self.owner or user in self.users

    def refusal(self, machine: str, user: str, project: str, place: Path) -> str:
        """Why this user's job may not go there, "" when it may. `place` is where the project's code is."""
        if not self.admits(user):
            return f"{machine} is not open to {user}" + (f": ask {self.owner}, whose machine it is" if self.owner else ": ask an admin")
        if self.takes(project, place):
            return ""
        return f"{machine} takes only jobs of {', '.join(self.projects)}; project {project} in {place} is none of them"

    def takes(self, project: str, place: Path) -> bool:
        """Whether the machine takes jobs of this project as its own, whoever sends them."""
        if not self.projects or project in self.projects:
            return True
        folders = [Path(entry).expanduser().resolve() for entry in self.projects if _is_folder(entry)]
        return bool(folders) and any(checkout.is_relative_to(folder) for checkout in _checkouts(place) for folder in folders)
