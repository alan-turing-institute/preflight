"""What one submission keeps on this machine: `<user state>/gpujobs/outside/<site>/<work id>/`, private to its user.

`work.json` is the frozen submission, `code/` its snapshot of the import closure, `machines.json` the machines its job
opened. The job's own record (the sidecar) only names the folder: the machines are kept here because the driver writes them
while `submit.py` and the job wrapper write that record.
"""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Iterator, Mapping
from pathlib import Path

import fetch_record
import gpu_jobs

from outside import book
from outside.driver import End, Spell
from outside.provider import Work


def save_spell(folder: Path, job: str, spell: Spell) -> None:
    """The newest state of one machine of the job, in its place among them."""
    save_spells(folder, job, [spell if known.name == spell.name else known for known in spells(folder)[1]])


REFUSED = "refused.json"


def site_dir(site: str) -> Path:
    return fetch_record.user_state_home() / book.STORE / site


def folder_of(work: Work) -> Path:
    return site_dir(work.site) / work.id


def save_work(work: Work) -> Path:
    folder = folder_of(work)
    folder.mkdir(parents=True, exist_ok=True, mode=fetch_record.PRIVATE_DIR)
    plain = {field.name for field in dataclasses.fields(Work) if getattr(work, field.name) == field.default}  # left out, so that tools older than a field read the rest
    raw = dataclasses.asdict(work)
    gpu_jobs.write_json(folder / "work.json", {key: str(value) if isinstance(value, Path) else value for key, value in raw.items() if key not in plain})
    (folder / "work.json").chmod(fetch_record.PRIVATE_FILE)
    return folder / "work.json"


def _tuples(value: object) -> object:
    return tuple(_tuples(item) for item in value) if isinstance(value, list) else value


def load_work(path: Path) -> Work:
    known = {field.name for field in dataclasses.fields(Work)}  # an older submission may have a field that is no more
    raw = {key: _tuples(value) for key, value in json.loads(path.read_text(encoding="utf-8")).items() if key in known}
    return Work(**{**raw, "code": Path(raw["code"]), "repo": Path(raw["repo"])})


def spell_of(raw: Mapping[str, object]) -> Spell:
    return Spell(**{**raw, "ended": End(raw["ended"]), "stopping": End(raw["stopping"])})


def spells(folder: Path) -> tuple[str, list[Spell]]:
    """The job that opened machines for this work ("" before the first) and those machines, oldest first."""
    try:
        raw = json.loads((folder / "machines.json").read_text(encoding="utf-8"))
    except FileNotFoundError:
        return "", []
    return str(raw["job"]), list(map(spell_of, raw["machines"]))


def save_spells(folder: Path, job: str, machines: list[Spell]) -> None:
    gpu_jobs.write_json(folder / "machines.json", {"job": job, "machines": [dataclasses.asdict(m) for m in machines]})


def refusals(site: str) -> dict[str, float]:
    """When the service last had no machine of a kind free, for any job of this user."""
    raw = gpu_jobs.read_json(site_dir(site) / REFUSED) or {}
    return {kind: float(at) for kind, at in raw.items() if isinstance(at, int | float)}


def note_refusal(site: str, kind: str, at: float) -> None:
    gpu_jobs.write_json(site_dir(site) / REFUSED, {**refusals(site), kind: at})


def sites() -> list[str]:
    """The sites with submissions still on this machine."""
    base = fetch_record.user_state_home() / book.STORE
    return sorted(path.name for path in base.iterdir() if path.is_dir()) if base.is_dir() else []


def works(site: str) -> Iterator[tuple[Path, Work]]:
    """Every submission to this site still on this machine; one that cannot be read is skipped."""
    base = site_dir(site)
    for path in sorted(base.glob("*/work.json")) if base.is_dir() else []:
        try:
            yield path.parent, load_work(path)
        except (OSError, ValueError, TypeError, KeyError):
            continue


def of_job(record: Mapping[str, object] | None) -> Path | None:
    """The folder a job's record names, None for a job that drives no outside machine."""
    field = (record or {}).get(gpu_jobs.OUTSIDE)
    folder = field.get("folder") if isinstance(field, dict) else None
    return Path(folder) if isinstance(folder, str) else None
