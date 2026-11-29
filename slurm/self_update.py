#!/usr/bin/env python3
"""Install the job tools on this machine from the site's `[self_update]` branch whenever that branch has moved.

    self_update.py [--site /etc/gpujobs/site.toml]

Run as root by `gpujobs-self-update.timer` on a part-time machine (README, "Part-time machines update themselves"),
every `[self_update] every_s`. One small request per check (`git ls-remote`); only a new commit on the branch is
fetched into a root-only folder (systemd's StateDirectory) and installed with that commit's own
`install.py apply --component tools`. Nothing a local user writes reaches root this way: the commit comes from the
public repository's branch, so the trust is that branch's push rights. Every decision is one `[self-update]` line in
the journal; a failed fetch or install leaves the last good install in place and is tried again at the next check.
"""

from __future__ import annotations

import argparse
import os
import stat
import subprocess
import sys
from pathlib import Path

import site_config

#: In the state folder: the commit last installed (a file format fact of this tool).
INSTALLED = "installed"
#: In the state folder: the root-only clone the install runs from.
SOURCE = "src"
#: systemd's StateDirectory= hands the folder to the service in this variable (systemd.exec(5)).
STATE_ENV = "STATE_DIRECTORY"


class UpdateError(Exception):
    """A step failed; the message names what to look at."""


def git(*args: str) -> str:
    done = subprocess.run(["git", *args], capture_output=True, text=True, check=False)
    if done.returncode != 0:
        raise UpdateError(f"git {' '.join(args)} failed ({done.returncode}): {done.stderr.strip()}")
    return done.stdout


def remote_head(cfg: site_config.SelfUpdate) -> str:
    """The branch's commit on the repository, read without fetching anything."""
    fields = git("ls-remote", cfg.repo, f"refs/heads/{cfg.branch}").split()
    if not fields:
        raise UpdateError(f"{cfg.repo} has no branch {cfg.branch}: fix [self_update] branch in the site file")
    return fields[0]


def checkout(cfg: site_config.SelfUpdate, src: Path) -> str:
    """Put the branch's newest commit in `src`, exactly as committed (nothing left over from an earlier one)."""
    if not (src / ".git").is_dir():
        git("init", "-q", str(src))
    git("-C", str(src), "fetch", "-q", "--depth", "1", cfg.repo, f"refs/heads/{cfg.branch}")
    git("-C", str(src), "checkout", "-q", "--force", "--detach", "FETCH_HEAD")
    git("-C", str(src), "clean", "-q", "-fdx")
    return git("-C", str(src), "rev-parse", "HEAD").strip()


def private_folder(state: Path) -> None:
    """Refuse a state folder another user could write: root runs the code in it."""
    info = state.stat()
    if info.st_uid != 0 or info.st_mode & (stat.S_IWGRP | stat.S_IWOTH):
        raise UpdateError(f"{state} must be owned by root and writable by root only; it is uid {info.st_uid}, mode "
                          f"{stat.filemode(info.st_mode)}: reinstall the unit (install.py apply --part-time) to recreate it")


def update(cfg: site_config.SelfUpdate, state: Path, site_path: Path) -> str:
    """Install the branch's commit when it differs from the last installed one; the line that says what happened."""
    private_folder(state)
    head = remote_head(cfg)
    record = state / INSTALLED
    installed = record.read_text().strip() if record.exists() else ""
    if head == installed:
        return f"[self-update] up to date at {head[:12]} ({cfg.branch})"
    commit = checkout(cfg, state / SOURCE)
    done = subprocess.run([sys.executable, str(state / SOURCE / "slurm" / "install" / "install.py"), "--site", str(site_path),
                           "apply", "--component", "tools"], check=False)
    if done.returncode != 0:
        raise UpdateError(f"installing {commit[:12]} failed ({done.returncode}); the tools of {installed[:12] or 'before'} "
                          "stay in place. Its output is above; run the same install by hand to see it again")
    record.write_text(commit + "\n")
    return f"[self-update] installed {commit[:12]} ({cfg.branch}; was {installed[:12] or 'none'})"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--site", type=Path, default=Path(os.environ.get("GPUJOBS_SITE", "/etc/gpujobs/site.toml")))
    a = ap.parse_args(argv)
    site = site_config.load(a.site)
    if site.self_update is None:
        print(f"[self-update] {a.site} has no [self_update] table: nothing to do", flush=True)
        return 0
    if STATE_ENV not in os.environ:
        print(f"[self-update] {STATE_ENV} is not set: run it through gpujobs-self-update.service", file=sys.stderr)
        return 1
    try:
        print(update(site.self_update, Path(os.environ[STATE_ENV]), a.site), flush=True)
    except UpdateError as error:
        print(f"[self-update] FAILED: {error}", file=sys.stderr, flush=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
