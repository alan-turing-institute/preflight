"""What is a job for? A long job is read by somebody else before it is queued (site file `[reading]`).

The launcher starts the site's reader itself and keeps what it says: a submission has no option to skip the reading. The reader gets
the job's purpose, command and folder on stdin (JSON) and answers for each part what it could change and whether it can still get
there: KEEP, CUT or ASK, and its share of the time. Parts not kept that take `stop_share` of the time together refuse the job, with the
reader's reasons; less than that is said and the job goes. The same job (purpose, command, scripts, sheet) is
not read twice within `keep_days`, refused or not: another answer needs another job or a clearer purpose.

Which jobs: longer than `over_minutes`, by the longest finished run of that project and name and by `--expect` (for `urgent.py` else its
`--time`), whichever is longer; not known = read. A
figure that was too short lets one run through: from then on that run's own time counts. No time limit is set for it: with one, slurm
keeps the whole node for the first GPU job in line (D4, D38, D83). A site without a reader of its own takes only jobs sent to it with `--site` from one that has, which sends the reading along. Every decision goes to `readings.log` in the
user's cache. Stdlib only.
"""

from __future__ import annotations

import argparse
import fnmatch
import hashlib
import json
import math
import re
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path

import gpu_jobs
from checks import cache_dir
from site_config import Policy, Reading

HOW_TO = "README, 'What is a job for'"
#: A sheet names itself in the purpose of each of its jobs; it is read whole, once.
SHEET = re.compile(r"\bsheet: (\S+)")
#: A script or settings file larger than this is data: only its size counts as part of the job.
MAX_FILE_BYTES = 2_000_000
DAY_S = 86400
LOG = "readings.log"


class ReadingRefused(Exception):
    """A job refused by its reading, or for want of one; the message names the way on."""


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--expect", default=None, metavar="TIME", help=f"how long the whole job (or its sheet) takes, e.g. 40m or 5h; a long one is read before it is queued ({HOW_TO})")
    parser.add_argument("--reading", default=None, help=argparse.SUPPRESS)  # written by `submit.py --site` for a site without a reader


def slurm_time_s(text: str) -> float:
    """Seconds of slurm's `--time`: minutes, minutes:seconds, hours:minutes:seconds or days-hours[:minutes[:seconds]]; 0 when it names no length."""
    days, dash, rest = text.strip().rpartition("-")
    try:
        parts, day = [int(word) for word in rest.split(":")], int(days or 0)
    except ValueError:
        return 0.0
    if dash:
        hours, minutes, secs = (*parts, 0, 0)[:3]
    else:
        hours, minutes, secs = {1: (0, *parts, 0), 2: (0, *parts), 3: tuple(parts)}.get(len(parts), (0, 0, 0))
    return float(((day * 24 + hours) * 60 + minutes) * 60 + secs)


def longest_run_s(project: str, name: str | None) -> float:
    """The longest finished run of this project and name on record, in seconds; 0 when there is none."""
    longest = 0.0
    for path in (gpu_jobs.STATE_DIR / "jobs").glob("*.json") if name else ():
        record = gpu_jobs.read_json(path)
        if not record or record.get("name") != name or record.get("project") != project:
            continue
        last = record.get("last_leg")
        legs = [leg for leg in record.get("legs") or [last] if isinstance(leg, dict)]  # the last is among them
        if last and last.get("exit") == 0:
            longest = max(longest, sum(float(leg.get("ended_at") or 0) - float(leg.get("started_at") or 0) for leg in legs if leg.get("ended_at") and leg.get("started_at")))
    return longest


def expected_s(arguments: argparse.Namespace, name: str | None, seconds: Callable[[str], float]) -> float:
    """How long the job takes, in seconds: its longest run on record or what it says, whichever is longer; 0 when neither is known."""
    limit = getattr(arguments, "time", None)  # an urgent job's own, in slurm's form
    stated = seconds(arguments.expect) if arguments.expect else slurm_time_s(limit or "")
    return max(longest_run_s(arguments.project, name), stated)


def job_files(what: str, command: list[str], workdir: Path) -> list[Path]:
    """The files that make the job: its sheet and every file its command names."""
    words = [*SHEET.findall(what), *(part for word in command for part in (word, word.partition("=")[2]) if part)]
    found = set()
    for word in words:
        try:
            if (path := workdir / Path(word).expanduser()).is_file():
                found.add(path.resolve())
        except (OSError, ValueError, RuntimeError):  # a whole script as one word is no path
            continue
    return sorted(found)


def fingerprint(project: str, what: str, command: list[str], files: list[Path]) -> str:
    """A sheet's jobs share one: the sheet holds every command, so theirs is left out."""
    named = {Path(s).expanduser() for s in SHEET.findall(what)}
    sheets = [path for path in files if any(path == s.resolve() or (not s.is_absolute() and path.match(str(s))) for s in named)]
    seen = hashlib.sha256(json.dumps([project] if sheets else [project, what, command]).encode())
    files = sheets or files
    for path in files:
        size = path.stat().st_size
        seen.update(path.read_bytes() if size <= MAX_FILE_BYTES else f"{path} {size}".encode())
    return seen.hexdigest()


def _not_kept(answer: dict[str, object]) -> tuple[list[dict[str, object]], float]:
    """The parts that are not kept, and their share of the time of all parts; a part without a share counts whole."""
    shares = [float(part.get("share_of_time", 1.0)) for part in answer["parts"]]
    if not all(math.isfinite(share) and share >= 0 for share in shares) or not sum(shares):
        raise ValueError(f"shares of the time that are none: {shares}")
    dropped = [(part, share) for part, share in zip(answer["parts"], shares, strict=True) if part["verdict"] != "KEEP"]
    return [part for part, _ in dropped], sum(share for _, share in dropped) / sum(shares)


def _said(parts: list[dict[str, object]]) -> str:
    return "\n".join(f"  {part['verdict']} {part['part']}: {part['reason']}" + (f" MISSING: {part['missing']}" if part.get("missing") else "") for part in parts)


def ask(settings: Reading, question: dict[str, object], run: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run) -> dict[str, object]:
    """The reader's answer; `ReadingRefused` when it gives none."""
    try:
        done = run([str(Path(word).expanduser()) if word.startswith("~") else word for word in settings.command], input=json.dumps(question), capture_output=True, text=True,
                   timeout=settings.wait_minutes * 60, check=False)
        answer = json.loads(done.stdout)
        if not answer["parts"] or any(part["verdict"] not in ("KEEP", "CUT", "ASK") or not part["reason"] for part in answer["parts"]):
            raise ValueError("a part without a verdict or a reason")
        _not_kept(answer)  # its shares are numbers
    except (OSError, subprocess.TimeoutExpired, ValueError, KeyError, TypeError) as error:
        told = locals().get("done")
        raise ReadingRefused(f"the reader gave no answer ({type(error).__name__}: {error}{'; ' + told.stderr.strip()[-300:] if told else ''}); nothing was queued. "
                             "Try again; if it stays away, tell whoever keeps this site") from None
    return answer


def log(name: str, line: str, now: float) -> None:
    """One line in the log `name` of the user's cache. A log that cannot be written stops no job."""
    folder = cache_dir()
    try:
        folder.mkdir(mode=0o700, parents=True, exist_ok=True)
        with (folder / name).open("a", encoding="utf-8") as handle:
            handle.write(f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(now))} {gpu_jobs.printable(line)}\n")
    except OSError as error:
        print(f"warning: {name} was not written: {error}", file=sys.stderr)


def settle(arguments: argparse.Namespace, settings: Reading | None, seconds: Callable[[str], float], *, now: float | None = None,
           before: Callable[[], None] = lambda: None, run: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run) -> tuple[str, ...]:
    """Let the job through (the lines to print) or raise `ReadingRefused`. Sets `arguments.reading` for the site it is sent to.
    `before` is called when the reader is about to start, which takes minutes: it may refuse the job for a cheaper reason."""
    now = time.time() if now is None else now
    sent_along, arguments.reading = arguments.reading, None
    who = f"{arguments.project}:{arguments.name or Path(arguments.command[0]).name}"
    if settings is None or settings.policy is Policy.OFF or (settings.projects and arguments.project not in settings.projects) \
            or (settings.users and gpu_jobs.current_user() not in settings.users):
        return ()
    if getattr(arguments, "service", False) or any(fnmatch.fnmatchcase(who, pattern) for pattern in settings.leave_out):
        log(LOG, f"LEFT OUT {who}: a server or backup", now)
        return ("left out: a server or backup answers no question",)
    expected, bar = expected_s(arguments, arguments.name, seconds), settings.over_minutes * 60
    if 0 < expected <= bar:
        log(LOG, f"SHORT {who}: {expected / 60:.0f} min", now)
        return (f"not read: about {expected / 60:.0f} minutes",)
    try:
        lines = _read(arguments, settings, sent_along, who, expected, now, before, run)
    except ReadingRefused as refusal:
        log(LOG, f"REFUSED {who}: {refusal}", now)
        if settings.policy is Policy.RECOMMEND:
            return (f"warning: {refusal}",)
        raise
    log(LOG, f"READ {who}: {lines[0]}", now)
    return lines


def _read(arguments: argparse.Namespace, settings: Reading, sent_along: str | None, who: str, expected: float, now: float,
          before: Callable[[], None], run: Callable[..., subprocess.CompletedProcess[str]]) -> tuple[str, ...]:
    if not settings.command:
        note = json.loads(sent_along) if sent_along else {}
        if note.get("project") == arguments.project and note.get("what") == arguments.what and 0 <= now - float(note.get("at", 0)) <= settings.keep_days * DAY_S:
            return (f"read before it was sent: {note.get('said')}",)
        raise ReadingRefused(f"a job over {settings.over_minutes:g} minutes is read by somebody else before it is queued, and this machine has no reader; nothing was queued. "
                             f"Send it from a machine that has one: `submit.py --site` there reads it and sends it here. A shorter job says so with --expect ({HOW_TO})")
    workdir = Path(arguments.workdir).resolve()
    files = job_files(arguments.what, arguments.command, workdir)
    place = cache_dir() / "readings" / f"{fingerprint(arguments.project, arguments.what, arguments.command, files)}.json"
    kept = gpu_jobs.read_json(place, gpu_jobs.current_user())
    if not kept or now - float(kept["at"]) > settings.keep_days * DAY_S:
        before()
        answer = ask(settings, {"project": arguments.project, "name": arguments.name, "what": arguments.what, "command": arguments.command, "workdir": str(workdir),
                                "files": [str(path) for path in files], "expected_hours": round(expected / 3600, 1) or None}, run)
        kept = {"at": now, "job": who, "what": arguments.what, "answer": answer}
        gpu_jobs.write_json(place, kept)
    answer = kept["answer"]
    parts, share = _not_kept(answer)
    if share >= settings.stop_share or answer.get("job") == "BACK":
        raise ReadingRefused(f"the reader does not let this job through; nothing was queued.\n{_said(parts)}\nLeave out what it cut, or put what is missing into the purpose or "
                             f"the sheet, and send it again. The whole reading: {place}. If the reader is wrong, ask the owner of the project ({HOW_TO})")
    arguments.reading = json.dumps({"project": arguments.project, "what": arguments.what, "at": kept["at"], "said": str(answer.get("in_one_sentence", ""))[:300]})
    small = (f"goes, but {share:.0%} of its time changes nothing; leave it out if you can:\n{_said(parts)}",) if parts else ()
    return (f"read, it can change something ({len(answer['parts'])} parts): {place}", *small)
