"""A job that is kept on this machine (`--only here`) gives no reason; it is asked back once when that costs time (D119).

Whoever hands a job in decides where it runs, and the launcher sees to it that they decide with the facts: when the job would wait here and
another machine of theirs that costs nothing could start it now, the first try ends with a refusal that tells both. The same job handed in again
within `[tuning] stay_answer_s` goes through, and its record keeps which machines were free (`gpu_jobs.STAYED`), for the Use page. Not asked: a short
job (`[short_jobs] under_minutes`: `short_jobs.py` judges it), one after another job, with `--service`, `--node` or several GPUs, or that a program hands in (`leave_out` there).
"""

from __future__ import annotations

import argparse
import fnmatch
import hashlib
import json
import time
from collections.abc import Callable, Sequence
from pathlib import Path

import gpu_jobs
import jobs_view
import machines
import remote
import site_config
from checks import cache_dir
from placement import hand_in, places
from placement.places import HERE, Now
from placement.record import Asked, Shape

#: What the refusal begins with: a job sheet's check knows it by this.
WOULD_WAIT = "it would wait here, and "


def add_arguments(parser: argparse.ArgumentParser) -> None:
    """The old spelling of `--only here`; its text is not read."""
    parser.add_argument("--local-reason", default=None, help=argparse.SUPPRESS)


def settle_spelling(arguments: argparse.Namespace) -> None:
    if arguments.local_reason == remote.CHOSEN:
        arguments.sent_here = True
    elif arguments.local_reason is not None:
        arguments.only = arguments.only or HERE
    arguments.local_reason = None


def is_kept(arguments: argparse.Namespace) -> bool:
    """Whether the job is to run on this machine and on no other."""
    return [word.strip() for word in (arguments.only or "").split(",") if word.strip()] == [HERE]


def free_elsewhere(mine: machines.Mine, arguments: argparse.Namespace, here: Shape, place: Path, queue: Sequence[gpu_jobs.QueuedJob], now: float, *,
                   named: str | None) -> list[str]:
    """The user's other machines that cost nothing and could start such a job now, as a reader knows them."""
    card_gb, other_gb, split_known = places.needs(named, here.mem_mb or None, arguments.card_gb)
    runs = tuple(map(str, hand_in.runs_of(arguments)))
    asked = Asked("", arguments.project, arguments.name, arguments.job_class == gpu_jobs.JobClass.RESUME, here, False, (), {}, {}, runs, card_gb, other_gb, str(place), (), (), "",
                  split_known=split_known)
    names = hand_in.others(mine, arguments.project, place, gpu=bool(arguments.gpus))
    places.look(mine, names, now)
    free, known = Now(mine, queue, now), {**mine.site.remotes, **mine.site.outside}
    return [known[name].access.title or name for name in names if free.could_take(name, known[name], asked)]


def _told(arguments: argparse.Namespace, now: float, keep_s: float) -> bool:
    """Whether this job was asked back a while ago; notes that it is now, and forgets what is older."""
    folder = cache_dir() / "stays"
    job = json.dumps([arguments.project, arguments.name, arguments.command, str(Path(arguments.workdir).resolve())])
    note = folder / hashlib.sha256(job.encode()).hexdigest()
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    for old in folder.iterdir():
        if now - old.stat().st_mtime > keep_s:
            old.unlink(missing_ok=True)
    before = note.exists()
    note.touch()
    return before


def settle(arguments: argparse.Namespace, site: site_config.Site, *, rooms: list[jobs_view.NodeRoom] | None, free: Callable[[], list[str]],
           expected_s: Callable[[], float], now: float | None = None) -> tuple[dict[str, object], str]:
    """What the record keeps of a job that stays though another machine is free, and the refusal, "" when it goes through. `free` and `expected_s`
    are asked only when the answer hangs on them."""
    now = time.time() if now is None else now
    short, who = site.short_jobs, f"{arguments.project}:{arguments.name}"
    if (not is_kept(arguments) or arguments.sent_here or arguments.after or arguments.service or arguments.node or arguments.gpus > 1 or not rooms or any(not room.lacks for room in rooms)
            or (short and any(fnmatch.fnmatchcase(who, pattern) for pattern in short.leave_out))):
        return {}, ""
    if short and 0 < expected_s() <= short.under_minutes * 60:
        return {}, ""
    if not (names := free()):
        return {}, ""
    if _told(arguments, now, site.tuning.stay_answer_s):
        return {gpu_jobs.STAYED: {"free": names, "at": int(now)}}, ""
    return {}, (f"{WOULD_WAIT}{' and '.join(names)} could start it now. Leave out --only here and name the folders it writes (--fetch-back DIR) and those it only "
                "reads (--data DIR): then it starts there. If it has to stay, hand it in once more as it is, and it is queued here.")
