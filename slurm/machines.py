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
#: Below the user's state folder: an empty file for each lent account this user has named in a `--site`.
CHOSEN = borrowed.KEPT / "chosen"
#: What reading and using such a file may raise.
UNUSABLE = (site_config.SiteError, TypeError, ValueError)


class NotLent(site_config.SiteError):
    """Its owner has said that they do not lend it to this user, or no more."""


@dataclass(frozen=True)
class Mine:
    """The site as one user sees it."""

    site: site_config.Site  # with the user's own machines among its `remotes` and `outside`
    own: frozenset[str] = frozenset()  # the names that came from the user's files
    leaving: frozenset[str] = frozenset()  # of those, the ones that take no new job
    problems: tuple[str, ...] = ()  # files that could not be used, and why
    lent: Mapping[str, borrowed.Terms] = field(default_factory=dict)  # the accounts of others this user uses, by the name each has here
    nodes: Mapping[str, tuple[borrowed.Terms, ...]] = field(default_factory=dict)  # of this slurm, those lent with limits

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
        site_config.check_storage(name, found, site.storages)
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
    """The site with this user's own machines and the accounts others lend them, as far as they use those: what an admin lends, and what the user
    has named once (`choose`). Nothing goes to, and nothing is asked of, somebody only because they offer something (`offers`)."""
    found = own(site)
    owners = borrowed.lenders()
    if not owners:
        return found
    picked, keepers = chosen(), {node.name: _keepers(site, node, owners) for node in site.part_time_nodes}
    lent, nodes, leaving, problems = {}, {}, set(found.leaving), list(found.problems)
    whole = found.site
    for owner in owners:
        admin = site_config.is_admin(site, owner)
        if not (admin or any(name.endswith(f"{borrowed.AT}{owner}") for name in picked) or any(owner in theirs for theirs in keepers.values())):
            continue
        said = borrowed.lent_by(owner)
        problems += [said.problem] if said.problem else []
        for terms, there in said.machines:
            if admin or terms.name in picked:
                whole, lent[terms.name] = add(whole, terms.name, _with_refusals(site, there)), terms
                leaving |= {terms.name} if terms.closed else set()
        for terms in said.nodes:
            if owner in keepers.get(terms.machine, ()):
                nodes[terms.machine] = (*nodes.get(terms.machine, ()), terms)
    return dataclasses.replace(found, site=whole, leaving=frozenset(leaving), problems=tuple(problems), lent=lent, nodes=nodes)


def _keepers(site: site_config.Site, node: site_config.Node, lenders: list[str]) -> frozenset[str]:
    """Who lends a node of this slurm: its owner; where it has none, the admins."""
    return frozenset({node.access.owner}) if node.access.owner else frozenset(who for who in lenders if site_config.is_admin(site, who))


def _with_refusals(site: site_config.Site, there: site_config.Outside) -> site_config.Outside:
    """What the site file keeps away from a service stays away from somebody else's account there too."""
    same = [one for one in site.outside.values() if one.kind is there.kind]
    more = {key: tuple(dict.fromkeys((*getattr(there, key), *(text for one in same for text in getattr(one, key))))) for key in ("projects_refused", "repos_refused")}
    return dataclasses.replace(there, **more)


def offers(seen: Mine) -> list[borrowed.Terms]:
    """The accounts others lend this user that they have not used yet."""
    return [terms for owner in borrowed.lenders() for terms, _ in borrowed.lent_by(owner).machines if terms.name not in seen.lent and not terms.closed]


def chosen() -> frozenset[str]:
    return frozenset(path.name for path in (fetch_record.user_state_home() / CHOSEN).glob(f"*{borrowed.AT}*"))


def choose(name: str) -> bool:
    """This user names a lent account in a `--site`: from now on it is one of theirs. False when nobody offers it."""
    owner = name.rpartition(borrowed.AT)[2]
    if owner not in borrowed.lenders() or not any(terms.name == name for terms, _ in borrowed.lent_by(owner, afresh=True).machines):
        return False
    folder_ = fetch_record.user_state_home() / CHOSEN
    folder_.mkdir(parents=True, exist_ok=True, mode=fetch_record.PRIVATE_DIR)
    (folder_ / name).touch(mode=fetch_record.PRIVATE_FILE)
    return True


def gone(name: str, file: str) -> bool:
    """Whether a machine that did not come from the site file is out of the pool: its file is deleted, or its owner says they lend it no more."""
    if not (owner := borrowed.owner_of(file)):
        return bool(file) and not Path(file).exists()
    said = borrowed.lent_by(owner)
    return not said.problem and all(terms.name != name for terms, _ in said.machines)


def _with_own_days(site: site_config.Site) -> site_config.Site:
    """The site file's accounts as this user has them: each signs in with their own, and the days its credit renews and lapses are those of the `owner` of the
    table, so nobody else's credit counts as about to be lost on it."""
    me = gpu_jobs.current_user()
    same = {name: there for name, there in site.outside.items() if not there.access.owner or there.access.owner == me or not (there.renews_day or there.lapses_on)}
    if len(same) == len(site.outside):
        return site
    return dataclasses.replace(site, outside={name: same.get(name) or dataclasses.replace(there, renews_day=0, lapses_on=None, use_up_days=0) for name, there in site.outside.items()})


def own(site: site_config.Site) -> Mine:
    """The site with the machines this user added."""
    site = _with_own_days(site)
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
        said = borrowed.lent_by(owner)
        found = next((there for terms, there in said.machines if terms.name == name), None)
        if found is None:
            raise site_config.SiteError(f"{name}: {said.problem}") if said.problem else NotLent(f"{owner} lends {name} to you no more")
    elif not file:
        found = {**site.remotes, **_with_own_days(site).outside}.get(name)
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
