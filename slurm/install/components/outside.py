"""Outside machines (`[outside.NAME]`): a user timer that runs `credit.py guard`, which gives back machines no job looks after,
one that runs `placement/placer.py`, which gives each placed job its machine, and the socket of the lending service (`lending.py`).
On every site, since a user may add an outside machine of their own where the site file has none (`machines.py`).

The units run as each user, since the sign-in at the service is theirs; a user starts the guard's once with `gpujobs-credit enable`.
"""

from __future__ import annotations

from pathlib import Path
from string import Template

import render
import site_config
from outside import borrowed

from . import run

NAME = "outside"
UNITS = ("gpujobs-outside.service", "gpujobs-outside.timer",  # the guard
         "gpujobs-place.service", "gpujobs-place.timer",  # `placement/placer.py`
         "gpujobs-lend@.service", "gpujobs-lend.socket")  # `lending.py`
TMPFILES = Path("/etc/tmpfiles.d/gpujobs-lend.conf")
UNIT_DIR = Path("/etc/systemd/user")


def enabled(site) -> bool:
    return True


def files(site) -> dict[str, render.FileSpec]:
    # looked at three times within the shortest time a machine may stay unwatched
    values = {"install_dir": site.install_dir, "lend_dir": borrowed.SOCKETS, "every_s": max(60, min((o.unwatched_s for o in site.outside.values()), default=site_config.Outside.unwatched_s) // 3)}
    return {
        str(TMPFILES if unit == TMPFILES.name else UNIT_DIR / unit): render.FileSpec(
            Template((render.TEMPLATES / NAME / unit).read_text()).substitute(values), render.FILE_MODE, "root"
        )
        for unit in (*UNITS, TMPFILES.name)
    }


def packages(site) -> list[str]:
    return ["rsync"]


def refusals(site) -> list[str]:
    """Slurm acts on the mark of the jobs that drive a machine (`site_config.outside_mark`) only where this option is set."""
    if not site.outside:
        return []
    try:
        shown = run(["scontrol", "show", "config"]).stdout or ""
    except FileNotFoundError:  # no slurm yet
        return []
    if not any(line.startswith("SchedulerParameters") and "extra_constraints" in line for line in shown.splitlines()):
        return []
    return [("slurm runs with SchedulerParameters=extra_constraints: it would take the mark on a job that drives an [outside.*] machine "
             "for a condition no node meets, and never start it. Take the option out, or the [outside.*] tables")]


def post_install(site) -> list[list[str]]:
    print("[install] outside machines: each user who sends jobs to one runs `gpujobs-credit enable` once (the leak guard)")
    return [["systemd-tmpfiles", "--create", str(TMPFILES)]]
