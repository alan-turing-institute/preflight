"""The machines a user added for themselves, beside those of the site file: one file each, no root and no restart.

`${XDG_CONFIG_HOME:-~/.config}/gpujobs/machines/NAME.toml` holds one `[remote.NAME]` or `[outside.NAME]` table, exactly as the
site file would, and serves only the user whose file it is. `leaving = true` above the table: no new jobs go there, and
the file goes once the jobs there have ended (`pool.py`).

Only the tools a user runs for themselves read these: never the agent, the node check or the installer, which run as
another user. A file that cannot be used is a line in `Mine.problems`; it stops nothing but the machine it names.

A job sent to such a machine, and a record of results to bring home, keep the path of the file: a timer or a web server may not
have the `XDG_CONFIG_HOME` of the user's shell, and the site file may get a machine of the same name later (`table_for`).
"""

from __future__ import annotations

import dataclasses
import os
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

import fetch_record
import gpu_jobs
import site_config
from outside import borrowed

#: Below the user's settings folder.
FOLDER = Path("gpujobs") / "machines"
#: Write permission for the group or for others.
OTHERS_WRITE = 0o022
KINDS = ("remote", "outside")
LEAVING = "leaving"
Machine = site_config.Remote | site_config.Outside
#: What reading and using such a file may raise.
UNUSABLE = (site_config.SiteError, TypeError, ValueError)


@dataclass(frozen=True)
class Mine:
    """The site as one user sees it."""

    site: site_config.Site  # with the user's own machines among its `remotes` and `outside`
    own: frozenset[str] = frozenset()  # the names that came from the user's files
    leaving: frozenset[str] = frozenset()  # of those, the ones that take no new job
    problems: tuple[str, ...] = ()  # files that could not be used, and why
    lent: Mapping[str, borrowed.Terms] = field(default_factory=dict)  # what others lend this user, by the name it has here
    nodes: Mapping[str, tuple[borrowed.Terms, ...]] = field(default_factory=dict)  # of this slurm, those lent with limits
    unasked: frozenset[str] = frozenset()  # lent by somebody whose machines this user never named: no job goes there by itself

    def problem(self, name: str) -> str:
        """Why the user's file for the machine `name` is not used, "" when it is or there is none."""
        return next((line for line in self.problems if line.startswith(f"{path_of(name)} ")), "")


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


def machine(raw: Mapping[str, object], path: Path, user: str) -> Machine:
    """The one machine of a file's content; raises `SiteError` when it cannot be used."""
    remotes, outside = site_config.machine_tables(table(raw, path.stem))
    found = {**remotes, **outside}[path.stem]
    return dataclasses.replace(found, access=dataclasses.replace(found.access, owner=user, users=found.access.users or (user,), file=str(path)))


def add(site: site_config.Site, name: str, found: Machine) -> site_config.Site:
    """`site` with one more machine; raises `SiteError` when it has one of that name."""
    if name in site.remotes or name in site.outside:
        raise site_config.SiteError(f"the site file already has a machine called {name}: rename yours")
    if isinstance(found, site_config.Remote):
        return dataclasses.replace(site, remotes={**site.remotes, name: found})
    return dataclasses.replace(site, outside={**site.outside, name: found})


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
    """The site with this user's own machines and those others lend them."""
    return _with_lent(own(site))


def _with_lent(found: Mine) -> Mine:
    site, lent, nodes, leaving, problems = found.site, {}, {}, set(found.leaving), list(found.problems)
    for owner in borrowed.lenders():
        theirs = borrowed.lent_by(owner)
        problems += [theirs.problem] if theirs.problem else []
        for terms, there in theirs.machines:
            site, lent[terms.name] = add(site, terms.name, there), terms
            leaving |= {terms.name} if terms.closed else set()
        for terms in theirs.nodes:
            nodes[terms.machine] = (*nodes.get(terms.machine, ()), terms)
    unasked = {name for name, terms in lent.items() if not (site_config.is_admin(site, terms.owner) or named_before(name))}
    return dataclasses.replace(found, site=site, leaving=frozenset(leaving), problems=tuple(problems), lent=lent, nodes=nodes, unasked=frozenset(unasked))


def named_before(name: str) -> bool:
    """Whether a job of this user has gone to that lent machine: the first goes there only by its name (`--site`)."""
    return (fetch_record.user_state_home() / borrowed.STORE / name).is_dir()


def own(site: site_config.Site) -> Mine:
    """The site with the machines this user added."""
    own, leaving, problems = set(), set(), []
    for path in sorted(folder().glob("*.toml")):
        try:
            raw = _read(path)
            site = add(site, path.stem, machine(raw, path, gpu_jobs.current_user()))
        except UNUSABLE as error:
            problems.append(f"{path} is not used: {str(error).removeprefix('site file: ')}")
            continue
        own.add(path.stem)
        if raw.get(LEAVING):
            leaving.add(path.stem)
    return Mine(site, frozenset(own), frozenset(leaving), tuple(problems))


def table_for[M: (site_config.Remote, site_config.Outside, site_config.Remote | site_config.Outside)](site: site_config.Site, kind: type[M], name: str, file: str) -> M:
    """The machine a job or a record was made for: of its user's own `file` when it names one, else of the site file, whatever
    has that name now. Raises `SiteError`, which names the file, when it cannot be read any more."""
    if owner := borrowed.owner_of(file):
        found = next((there for terms, there in borrowed.lent_by(owner).machines if terms.name == name), None)
        if found is None:
            raise site_config.SiteError(f"{name}: {borrowed.lent_by(owner).problem or f'{owner} lends it to you no more'}")
    elif not file:
        found = {**site.remotes, **site.outside}.get(name)
        found = None if found and found.access.file else found  # the user has one of that name now: another account
    else:
        try:
            found = machine(_read(Path(file)), Path(file), gpu_jobs.current_user())
        except UNUSABLE as error:
            raise site_config.SiteError(f"{file} cannot be used: {str(error).removeprefix('site file: ')}") from None
    if not isinstance(found, kind):
        raise site_config.SiteError(f"{file or 'the site file'} no longer has the machine {name}")
    return found


def _toml(value: object) -> str:
    """One value as TOML writes it: the kinds a machine's table holds."""
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, str):
        return '"' + "".join(f"\\u{ord(c):04x}" if ord(c) < ord(" ") or c in '"\\\x7f' else c for c in value) + '"'
    if isinstance(value, list | tuple):
        return f"[{', '.join(map(_toml, value))}]"
    if isinstance(value, Mapping):
        return f"{{{', '.join(f'{key} = {_toml(inner)}' for key, inner in value.items())}}}"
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
        rest = "".join(line for line in content.splitlines(keepends=True) if line.partition("=")[0].strip() != LEAVING)  # a `leaving = false`
        save(name, f"{LEAVING} = true\n{rest}")
