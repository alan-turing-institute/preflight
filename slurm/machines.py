"""The machines a user added for themselves, beside those of the site file: one file each, no root and no restart.

`${XDG_CONFIG_HOME:-~/.config}/gpujobs/machines/NAME.toml` holds one `[remote.NAME]` or `[outside.NAME]` table, exactly as the
site file would, and serves only the user whose file it is. `leaving = true` above the table: no new jobs go there, and
the file goes once the jobs there have ended (`pool.py`).

Only the tools a user runs for themselves read these: never the agent, the node check or the installer, which run as
another user. A file that cannot be used is a line in `Mine.problems`; it stops nothing but the machine it names.
"""

from __future__ import annotations

import dataclasses
import os
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import fetch_record
import gpu_jobs
import site_config

#: Below the user's settings folder.
FOLDER = Path("gpujobs") / "machines"
#: Write permission for the group or for others.
OTHERS_WRITE = 0o022
KINDS = ("remote", "outside")
LEAVING = "leaving"


@dataclass(frozen=True)
class Mine:
    """The site as one user sees it."""

    site: site_config.Site  # with the user's own machines among its `remotes` and `outside`
    own: frozenset[str] = frozenset()  # the names that came from the user's files
    leaving: frozenset[str] = frozenset()  # of those, the ones that take no new job
    problems: tuple[str, ...] = ()  # files that could not be used, and why


def folder(env: Mapping[str, str] = os.environ) -> Path:
    """`${XDG_CONFIG_HOME:-~/.config}/gpujobs/machines` (XDG base directories)."""
    base = env.get("XDG_CONFIG_HOME")
    return (Path(base) if base else Path(env.get("HOME") or Path.home()) / ".config") / FOLDER


def path_of(name: str) -> Path:
    return folder() / f"{name}.toml"


def table(raw: Mapping[str, object], name: str) -> dict[str, object]:
    """`raw` (a file's content) reduced to its one machine, refused unless it is exactly the one the file is named after."""
    found = [(kind, inner) for kind in KINDS for inner in (raw.get(kind) if isinstance(raw.get(kind), dict) else {})]
    if len(found) != 1 or set(raw) - {LEAVING, *KINDS} or found[0][1] != name or not isinstance(raw.get(LEAVING, False), bool):
        raise site_config.SiteError(f"expected one [remote.{name}] or [outside.{name}] table, the name of the file, and nothing else but {LEAVING}")
    return {kind: raw[kind] for kind in KINDS if kind in raw}


def add(site: site_config.Site, raw: Mapping[str, object], name: str, user: str) -> site_config.Site:
    """`site` with the machine of one file; raises `SiteError` when it cannot be used."""
    if name in site.remotes or name in site.outside:
        raise site_config.SiteError(f"the site file already has a machine called {name}: rename yours")
    remotes, outside = site_config.machine_tables(table(raw, name), site.remotes)
    owned = {n: dataclasses.replace(m, access=dataclasses.replace(m.access, owner=user, users=m.access.users or (user,)))
             for n, m in (*remotes.items(), *outside.items())}
    return dataclasses.replace(site, remotes={**site.remotes, **{n: owned[n] for n in remotes}},
                               outside={**site.outside, **{n: owned[n] for n in outside}})


def _read(path: Path) -> dict[str, object]:
    """One file's content. Its commands run as this user, so nobody else may own or write it."""
    try:
        with path.open("rb") as handle:
            seen = os.fstat(handle.fileno())
            if seen.st_uid != os.getuid() or seen.st_mode & OTHERS_WRITE:
                raise site_config.SiteError("it must belong to you and be writable by nobody else (chmod 600)")
            return tomllib.load(handle)
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as error:
        raise site_config.SiteError(str(error)) from None


def mine(site: site_config.Site) -> Mine:
    """The site with this user's own machines."""
    own, leaving, problems = set(), set(), []
    for path in sorted(folder().glob("*.toml")):
        try:
            raw = _read(path)
            site = add(site, raw, path.stem, gpu_jobs.current_user())
        except (site_config.SiteError, TypeError, ValueError) as error:
            problems.append(f"{path} is not used: {str(error).removeprefix('site file: ')}")
            continue
        own.add(path.stem)
        if raw.get(LEAVING):
            leaving.add(path.stem)
    return Mine(site, frozenset(own), frozenset(leaving), tuple(problems))


def _toml(value: object) -> str:
    """One value as TOML writes it: the kinds a machine's table holds."""
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, str):
        return '"' + "".join(f"\\u{ord(c):04x}" if ord(c) < ord(" ") or c in '"\\\x7f' else c for c in value) + '"'
    if isinstance(value, list | tuple):
        return f"[{', '.join(map(_toml, value))}]"
    return str(value)  # numbers and dates


def text(kind: str, name: str, values: Mapping[str, object], *, leaving: bool = False) -> str:
    """The file for one machine."""
    lines = [f"{LEAVING} = true", ""] if leaving else []
    return "\n".join([*lines, f"[{kind}.{name}]", *(f"{key} = {_toml(value)}" for key, value in values.items())]) + "\n"


def save(name: str, content: str) -> Path:
    path = path_of(name)
    path.parent.mkdir(parents=True, exist_ok=True, mode=fetch_record.PRIVATE_DIR)
    fresh = path.with_suffix(".new")
    with open(os.open(fresh, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, fetch_record.PRIVATE_FILE), "w", encoding="utf-8") as handle:
        handle.write(content)
    fresh.replace(path)
    return path


def mark_leaving(name: str) -> None:
    """Take no new job for it from now on. The file is kept as its owner wrote it."""
    content = path_of(name).read_text(encoding="utf-8")
    if not tomllib.loads(content).get(LEAVING):
        save(name, f"{LEAVING} = true\n{content}")
