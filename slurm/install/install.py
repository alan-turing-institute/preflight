"""Install, check and administer the GPU job layer from the site file.

    install.py detect                           # print a draft site file for this machine
    install.py render --out DIR                 # write every enabled component's files under DIR
    install.py check                            # exit 1 if the installed files differ from the rendered ones
    sudo install.py apply [--component NAME ...]
    sudo install.py part-time add NODE          # on the controller: check user ids, copy the munge key to a part-time machine
    sudo install.py apply --part-time NODE --controller ADDR --slurm-uid U --slurm-gid G --i-accept-cluster-trust
    sudo install.py upgrade-slurm               # step the running slurm up to the site file's [slurm] release
    install.py upgrade-slurm [--backup-dir D]   # user mode: the same, as the account (backup, switch, restore on failure)
    sudo install.py user add|remove USER          # let USER submit (slurm accounting: the site's account)
    sudo install.py admin add|remove USER
    sudo install.py user check USER               # changes nothing: PASS/FAIL lines on whether USER can submit
    sudo install.py part-time-user add|remove USER  # let USER use the part-time machines (site file part_time_group)
    sudo install.py portal-user add|remove USER [--github NAME | --stdin | --password-file PATH] | list  # a jobs-page sign-in (dex-local)
    sudo install.py migrate-state --from DIR    # copy job records from an older state directory

`--site PATH` names the site file (default /etc/gpujobs/site.toml or $GPUJOBS_SITE); `--root PATH` is the filesystem
root the files are written to (default /, for tests).
"""

from __future__ import annotations

import argparse
import fcntl
import grp
import json
import os
import platform
import pwd
import re
import secrets
import shutil
import socket
import stat
import subprocess
import sys
import tempfile
from collections.abc import Callable
from contextlib import nullcontext
from datetime import datetime
from enum import StrEnum
from pathlib import Path

HERE = Path(__file__).resolve().parent
for path in (HERE, HERE.parent, HERE.parents[1] / "machine" / "earlyoom"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import components  # noqa: E402 - paths set just above
import cores  # noqa: E402
import components.agent as agent_component  # noqa: E402
import components.part_time as part_time  # noqa: E402
import components.portal as portal_component  # noqa: E402
import components.slurm as slurm_component  # noqa: E402
import components.tools as tools_component  # noqa: E402
import detect  # noqa: E402
import render  # noqa: E402
import site_config  # noqa: E402
from site_config import UpgradeExit  # noqa: E402
import slurm_build  # noqa: E402
import layouts  # noqa: E402
import user_mode  # noqa: E402
import user_upgrade  # noqa: E402
from install_earlyoom import differing, install  # noqa: E402

#: slurmdbd's output while it converts the accounting database, kept beside the backup
CONVERSION_LOG = "slurmdbd-conversion.log"
#: Random bytes in a generated page password (secrets.token_urlsafe: 18 bytes are 24 characters, 144 bits)
PASSWORD_BYTES = 18
#: bcrypt uses at most the first 72 bytes of a password (a fact of the algorithm; newer bcrypt refuses longer ones)
BCRYPT_MAX_BYTES = 72
LOGIN_DEFS = Path("/etc/login.defs")  # where the system says which uids are people's (shadow-utils)
DEFAULT_UID_MIN = 1000  # shadow-utils' UID_MIN when login.defs does not set it (a fact of the tool, not a choice)
DEFAULT_UID_MAX = 60000  # shadow-utils' UID_MAX when login.defs does not set it (likewise)
MIGRATED = ("jobs", "footprints", "events")
OPERATOR = "Operator"
#: slurmctld caches who is in a partition's AllowGroups for GroupUpdateTime (600 s by default); a reconfigure reloads it
#: (measured 2026-10-23, harness: a user just added stayed refused until it).
RELOAD_GROUPS = slurm_component.RECONFIGURE
NO_LEVEL = "None"
Chown = Callable[[Path, str], None]
#: The kernel settings the shared, world-writable state directories rely on (`man 5 proc_sys_fs`): with any of
#: them 0, a file or link another user leaves under a predictable name (a job's log, a record) is written through.
KERNEL_PROTECTIONS = Path("/proc/sys/fs")
PROTECTIONS = ("protected_regular", "protected_symlinks", "protected_hardlinks")
#: The oldest slurm this build is written for (README, Requirements); Ubuntu 22.04's apt offers 21.08.
MIN_SLURM = (23, 11)
#: Where the build has been tested (README, Requirements): elsewhere an apply warns, and goes ahead.
TESTED_OS = ("ubuntu", "24.04")
TESTED_ARCH = "aarch64"
OS_RELEASE = Path("/etc/os-release")


class Action(StrEnum):
    ADD = "add"
    REMOVE = "remove"
    CHECK = "check"  # `user check` only: changes nothing
    LIST = "list"  # `portal-user list` only: changes nothing


def _chown(path: Path, owner: str) -> None:
    group = "root" if owner == "root" else grp.getgrgid(pwd.getpwnam(owner).pw_gid).gr_name
    shutil.chown(path, owner, group)


def _under(root: Path, target: str | Path) -> Path:
    return root / str(target).lstrip("/")


def _all(modules: list, site: site_config.Site, what: str) -> dict:
    out: dict = {}
    for module in modules:
        part = getattr(module, what, None)
        if part:
            out.update(part(site))
    return out


def _stage(files: dict[str, render.FileSpec], stage: Path) -> dict[str, str]:
    """Write contents under `stage` as 0, 1, ...; return the name -> relative target map the earlyoom helpers take."""
    targets = {}
    for i, (target, spec) in enumerate(files.items()):
        (stage / str(i)).write_text(spec.content)
        targets[str(i)] = target.lstrip("/")
    return targets


def write_files(root: Path, files: dict[str, render.FileSpec], chown: Chown | None) -> None:
    """Install `files` under `root` with their modes; owners too when `chown` is given."""
    for target, spec in files.items():
        dest = _under(root, target)
        created = [p for p in (dest.parent, *dest.parent.parents) if not p.exists()]
        dest.parent.mkdir(parents=True, exist_ok=True)
        if chown and spec.owner != "root":
            for directory in created:  # a user's ~/.config/... must not end up root-owned
                chown(directory, spec.owner)
        if not dest.exists():  # a secret is never briefly world-readable
            os.close(os.open(dest, os.O_WRONLY | os.O_CREAT, spec.mode))
    with tempfile.TemporaryDirectory() as tmp:
        install(root, Path(tmp), _stage(files, Path(tmp)))
    for target, spec in files.items():
        dest = _under(root, target)
        dest.chmod(spec.mode)
        if chown:
            chown(dest, spec.owner)


def _run_all(commands: list) -> None:
    """Run each argv in turn, stopping at the first failure; a function in the list gives its argvs when reached."""
    for argv in commands:
        if callable(argv):
            _run_all(argv())
            continue
        done = components.run(argv)
        if done.returncode != 0:
            raise SystemExit(f"FAILED ({done.returncode}): {' '.join(argv)}\n{done.stderr or ''}".rstrip())


def _warn_portal_secrets(site: site_config.Site, modules: list) -> None:
    """Without root the portal's root-only secrets cannot be read, and the files built from them are left out."""
    if os.geteuid() != 0 and site.portal.mode is site_config.PortalMode.INSTALL and any(m.NAME == "portal" for m in modules):
        print("warning: not root, so files that need the portal's root-only secrets are left out "
              "(/etc/ood/config/ood_portal.yml); run with sudo for the full set", file=sys.stderr)


def cmd_render(site, args, modules) -> int:
    _warn_portal_secrets(site, modules)
    files = _all(modules, site, "files")
    write_files(args.out, files, None)
    print(f"rendered {len(files)} file(s) under {args.out}")
    return 0


def _wrong_mode_or_owner(root: Path, files: dict[str, render.FileSpec], *, check_owner: bool) -> list[str]:
    """Installed files whose mode, or owner (only checkable as root, where apply sets it), is not the rendered one.

    Content alone is not enough: slurmdbd refuses a config readable by others, and a shim must stay executable.
    """
    out = []
    for target, spec in files.items():
        dest = _under(root, target)
        if not dest.exists():
            continue  # already reported by the content check
        info = dest.stat()
        if stat.S_IMODE(info.st_mode) != spec.mode:
            out.append(f"{dest} (mode {stat.S_IMODE(info.st_mode):04o}, want {spec.mode:04o})")
        elif check_owner and pwd.getpwuid(info.st_uid).pw_name != spec.owner:
            out.append(f"{dest} (owner {pwd.getpwuid(info.st_uid).pw_name}, want {spec.owner})")
    return out


def kernel_refusals() -> list[str]:
    problems = []
    for name in PROTECTIONS:
        try:
            value = int((KERNEL_PROTECTIONS / name).read_text())
        except (OSError, ValueError):
            value = 0  # absent: a kernel without the protection
        if value < 1:
            problems.append(f"fs.{name} is {value}; the shared state directories need it at least 1 "
                            f"(sysctl -w fs.{name}=1, and a file in /etc/sysctl.d to keep it)")
    return problems


def package_manager(site) -> str:
    """`apt-get`, or `dnf` on a machine that has no apt-get when the site builds its own slurm (`[slurm]`)."""
    if getattr(site, "slurm_build", None) and shutil.which("apt-get") is None and shutil.which("dnf"):
        return "dnf"
    return "apt-get"


def _this_host() -> str:
    return socket.gethostname().split(".")[0]


def _slurmd_reads_layouts() -> bool | None:
    """Whether this machine's slurmd is built with hwloc, the only way it reads a layout file (`HWLOC_XMLFILE`); without
    hwloc it takes its cores from /proc/cpuinfo and the GPU would be bound to the wrong ones. None: no slurmd yet."""
    slurmd = shutil.which("slurmd")
    return None if slurmd is None else "libhwloc" in (components.run(["ldd", slurmd]).stdout or "")


def core_kind_refusals(site, speeds: cores.CoreSpeeds | None = None, here: str | None = None) -> list[str]:
    """`fast_cpus` (D46) must describe this machine (the layout file is read by the slurmd it is installed beside),
    name cores every one of which is faster than every core outside it, and meet a slurmd built with hwloc. Prints
    each check that holds."""
    here = here or _this_host()
    out = []
    for node in (n for n in site.full_nodes if n.fast_cpus):
        if node.name != here:
            out.append(f"site file: fast_cpus is set on node {node.name}, but this is {here}: the layout file is installed for "
                       "this machine's slurmd, so set fast_cpus only on this machine's own node entry")
            continue
        khz = (speeds or cores.CoreSpeeds.read()).khz
        fast, others = node.fast_cpu_ids, [cpu for cpu in range(node.cpus) if cpu not in node.fast_cpu_ids]
        known = all(cpu in khz for cpu in range(node.cpus))
        if not known or min(khz[cpu] for cpu in fast) <= max(khz[cpu] for cpu in others):
            groups = cores.CoreSpeeds(khz).groups()
            seen = "; ".join(f"{mhz} MHz: {cores.cpu_list(g)}" for mhz, g in groups.items()) or "no core reports a top speed"
            out.append(f"site file: {node.name}'s fast_cpus = {node.fast_cpus!r} are not all faster than its other cores "
                       f"({seen}; `slurm/cores.py`): correct fast_cpus, or leave it out")
            continue
        print(f"ok       fast_cpus {node.fast_cpus} are this host's fastest cores")
        reads = _slurmd_reads_layouts()
        if reads is False:
            out.append("site file: fast_cpus needs a slurmd built with hwloc to read its layout file, and this machine's slurmd "
                       "is not (`ldd $(command -v slurmd)` names no libhwloc): leave fast_cpus out")
        else:
            print("ok       slurmd is built with hwloc" if reads else
                  "note     no slurmd yet: run `install.py check` after apply to confirm it is built with hwloc")
    return out


def core_kind_warnings(site, speeds: cores.CoreSpeeds | None = None, here: str | None = None) -> list[str]:
    """A GPU node whose cores come in two equal kinds and has no `fast_cpus`: its GPU jobs are raised to the fewest
    cores that always include a fast one (D33) instead of holding only what they ask for (D46)."""
    node = next((n for n in site.full_nodes if n.gpus and not n.fast_cpus and n.name == (here or _this_host())), None)
    if node is None:
        return []
    kinds = list((speeds or cores.CoreSpeeds.read()).groups().values())
    if len(kinds) != site_config.CORE_KINDS or len(kinds[0]) != len(kinds[1]) or len(kinds[0]) * site_config.CORE_KINDS != node.cpus:
        return []
    return [f"{node.name}'s cores come in two kinds; with fast_cpus = \"{cores.cpu_list(kinds[-1])}\" in its site file entry, "
            "a GPU job holds only the cores it asks for, all fast ones (D46, README \"Fast and slow cores\")"]


def platform_refusals(site, modules) -> list[str]:
    """What would make an apply fail on this machine, found before anything is touched: a `fast_cpus` that is not
    this host's fastest cores (asked only when the slurm component, which installs the layout file, is applied: a
    part-time machine takes only the tools), no package manager to install the packages with, or an apt whose slurm is
    older than this build supports (not asked when the site builds its own slurm: `[slurm]`)."""
    lays_out = any(m.NAME == slurm_component.NAME for m in modules)
    return [*(core_kind_refusals(site) if lays_out else []), *_package_refusals(site, modules)]


def _package_refusals(site, modules) -> list[str]:
    if not apt_install_commands(modules, site):
        return []
    built = getattr(site, "slurm_build", None)
    if shutil.which(package_manager(site)) is None:
        return ["this installer needs apt-get or dnf to install its packages; this machine has neither"] if built else [
            "this installer installs its packages with apt (Debian or Ubuntu); this machine has no apt-get"]
    if built or not any(m.NAME == "slurm" for m in modules):
        return []
    policy = components.run(["apt-cache", "policy", "slurm-wlm"]).stdout or ""
    version = re.search(r"Candidate:\s*(?:\d+:)?(\d+)\.(\d+)", policy)
    if not version:
        return ["apt offers no slurm-wlm package here (`apt-cache policy slurm-wlm` names no candidate)"]
    if (int(version[1]), int(version[2])) < MIN_SLURM:
        return [f"apt's slurm-wlm is {version[1]}.{version[2]}; this build needs slurm "
                f"{MIN_SLURM[0]}.{MIN_SLURM[1]} or newer (README, Requirements)"]
    return []


def platform_warnings(site, os_release: Path = OS_RELEASE) -> list[str]:
    """Where this machine differs from what the build was tested on: worth knowing, not a reason to stop."""
    text = os_release.read_text(encoding="utf-8", errors="replace") if os_release.exists() else ""
    fields = dict(re.findall(r'^(\w+)="?([^"\n]*)"?$', text, re.MULTILINE))
    out = []
    if (fields.get("ID"), fields.get("VERSION_ID")) != TESTED_OS:
        out.append(f"untested operating system {fields.get('PRETTY_NAME') or 'unknown'}: the build is tested on "
                   "Ubuntu 24.04 only")
    if platform.machine() != TESTED_ARCH:
        out.append(f"untested architecture {platform.machine()}: the build is tested on {TESTED_ARCH} only")
    if len(site.nodes) > 1:
        out.append(f"the site file lists {len(site.nodes)} nodes: only one-machine sites have been tested")
    return out + core_kind_warnings(site)


def _secret_problems(root: Path, layout: layouts.Layout) -> list[str]:
    """The credential key and the database password, which no render can compare (they are made by `apply`): present and
    readable by the account only."""
    out = []
    for path in (layout.secrets[layouts.SLURM_KEY], layout.secrets[layouts.DB_PASS]):
        dest = _under(root, str(path))
        if not dest.exists():
            out.append(f"{dest} (missing: `apply` makes it)")
        elif stat.S_IMODE(dest.stat().st_mode) != user_mode.SECRET_MODE:
            out.append(f"{dest} (mode {stat.S_IMODE(dest.stat().st_mode):04o}, want {user_mode.SECRET_MODE:04o})")
    return out


def cmd_check_user(site, args, modules) -> int:
    """`check` for a user-mode site: the installed files against the rendered ones (the database password as `apply` made it)."""
    layout = layouts.layout_for(site)
    extra = {"slurm_conf": components.slurm_conf_extra(site)}
    password_file = layout.secrets[layouts.DB_PASS]
    password = password_file.read_text() if password_file.exists() else None
    files = {**_all(modules, site, "files"), **user_mode.files(site, extra, db_password=password)}
    files[str(layout.etc / layouts.SITE_COPY)] = render.FileSpec(components.SITE_PATH.read_text(), render.FILE_MODE, layout.slurm_user)
    with tempfile.TemporaryDirectory() as tmp:
        diff = differing(args.root, Path(tmp), _stage(files, Path(tmp)))
    diff += _wrong_mode_or_owner(args.root, files, check_owner=True)
    diff += _secret_problems(args.root, layout)
    for d in diff:
        print(f"DIFFERS  {d}")
    if not diff:
        print("ok       installed files match the rendered ones")
    built = layout.prefix.exists()
    missing = user_mode.host_inventory(site, layout, extra=extra) if built else [f"{layout.prefix} (slurm is not built: run `apply`)"]
    for m in missing:
        print(f"MISSING  {m}")
    if not missing:
        print("ok       every daemon, client and plugin is built and loads on this host")
    return 1 if diff or missing else 0


def cmd_check_image(site, args, modules) -> int:
    """`check-image IMAGE`: every library the installed slurm lacks inside a job image that calls slurm, all together."""
    if not components.in_user_mode(site):
        print("REFUSED: check-image is for a user-mode install (mode = \"user\")", file=sys.stderr)
        return 1
    layout = layouts.layout_for(site)
    try:
        problems = user_mode.image_inventory(site, layout, args.image, extra={"slurm_conf": components.slurm_conf_extra(site)})
    except ValueError as error:
        print(f"REFUSED: {error}", file=sys.stderr)
        return 1
    for problem in problems:
        print(f"MISSING  {problem}")
    if not problems:
        print(f"ok       every slurm file loads inside {args.image}")
    return 1 if problems else 0


def cmd_check(site, args, modules) -> int:
    if components.in_user_mode(site):
        return cmd_check_user(site, args, modules)
    _warn_portal_secrets(site, modules)
    for warning in platform_warnings(site):
        print(f"WARNING  {warning}")
    refused = [*kernel_refusals(), *platform_refusals(site, modules)]
    for problem in refused:
        print(f"REFUSED  {problem}")
    files = _all(modules, site, "files")
    with tempfile.TemporaryDirectory() as tmp:
        try:
            diff = differing(args.root, Path(tmp), _stage(files, Path(tmp)))
        except PermissionError as error:  # slurmdbd.conf is 0600 slurm, as slurmdbd requires
            print(f"cannot read {error.filename}: run the check with sudo", file=sys.stderr)
            return 2
    diff += _wrong_mode_or_owner(args.root, files, check_owner=os.geteuid() == 0)
    for d in diff:
        print(f"DIFFERS  {d}")
    if not diff:
        print("ok       installed files match the rendered ones")
    return 1 if diff or refused else 0


def apt_install_commands(modules, site) -> list[list[str]]:
    """One `apt-get install` per distinct set of flags, in component order.

    A component may ask for flags with an optional `apt_flags(site)` (the metrics component wants
    `--no-install-recommends`, so `prometheus` does not pull in a second node exporter); the others keep apt's defaults.
    """
    groups: dict[tuple[str, ...], list[str]] = {}
    for m in modules:
        if packages := m.packages(site):
            groups.setdefault(tuple(getattr(m, "apt_flags", lambda _site: [])(site)), []).extend(packages)
    if package_manager(site) == "dnf":  # apt's flags mean nothing to it
        return [["dnf", "install", "-y", *dict.fromkeys(p for pkgs in groups.values() for p in pkgs)]] if groups else []
    return [["apt-get", "install", "-y", *flags, *dict.fromkeys(packages)] for flags, packages in groups.items()]


def site_copy(layout) -> dict:
    """The site file's copy kept beside the settings, which later commands read."""
    return {str(layout.etc / layouts.SITE_COPY): render.FileSpec(components.SITE_PATH.read_text(), render.FILE_MODE, layout.slurm_user)}


def cmd_apply_user(site, args, modules) -> int:
    """`apply` for a user-mode site: as the account, no sudo, apt or dnf; everything is checked before anything is touched."""
    asked = [m for m in (getattr(args, "components", None) or []) if m not in {mod.NAME for mod in modules}]
    if asked:
        print(f"REFUSED: component(s) {', '.join(asked)} install under /opt, /etc or /usr/local as root; user mode installs "
              "slurm only (the tools run from a checkout with GPUJOBS_SITE set)", file=sys.stderr)
        return 1
    if left := components.skipped_in_user_mode(site):
        print(f"note: user mode installs the slurm component only; not installed: {', '.join(left)}", file=sys.stderr)
    layout = layouts.layout_for(site)
    copy = site_copy(layout)
    return user_mode.apply(site, lambda rendered: write_files(args.root, {**rendered, **copy}, None),
                           extra={"slurm_conf": components.slurm_conf_extra(site)}, smoke_after=args.smoke)


def cmd_apply(site, args, modules, chown: Chown | None = _chown) -> int:
    if components.in_user_mode(site):
        return cmd_apply_user(site, args, modules)
    for warning in platform_warnings(site):
        print(f"WARNING: {warning}", file=sys.stderr)
    refusals = [*kernel_refusals(), *platform_refusals(site, modules), *(r for m in modules for r in m.refusals(site))]
    if refusals:
        for r in refusals:
            print(f"REFUSED: {r}", file=sys.stderr)
        return 1
    sources = _all(modules, site, "apt_sources")
    if sources:
        write_files(args.root, sources, chown)
        _run_all([["apt-get", "update"]])
    # a slurm package starts its daemons when installed, on settings that are not written yet: not while we install
    with slurm_component.daemons_held(package_manager(site)) if any(m.NAME == "slurm" for m in modules) else nullcontext():
        _run_all(apt_install_commands(modules, site))
        _run_all([step for m in modules for step in getattr(m, "install_steps", lambda _site: [])(site)])
    files = _all(modules, site, "files")
    write_files(args.root, files, chown)
    _run_all([argv for m in modules for argv in m.post_install(site)])
    print(f"installed {len(files)} file(s) for: {', '.join(m.NAME for m in modules)}")
    return 0


def time_machines(site) -> None:
    """Queue the timing of every machine that has no figures yet, or whose GPU, driver or PyTorch is another one (`gpujobs-pool measure
    --due`), as the admin who ran the installer. The installation stands whatever comes of it."""
    user = os.environ.get("SUDO_USER", "")
    if os.geteuid() != 0 or not user or user == "root":
        print("to time the machines for the Specifications page, an admin runs: gpujobs-pool measure --due")
        return
    entry = pwd.getpwnam(user)
    asked = components.run(["timeout", "-k", "5", str(TIME_MACHINES_S), "runuser", "-u", user, "--", "env", "-u", "XDG_STATE_HOME", "-u", "XDG_CONFIG_HOME",
                            f"HOME={entry.pw_dir}", f"XDG_RUNTIME_DIR=/run/user/{entry.pw_uid}", f"{tools_component.SHIM_DIR}/gpujobs-pool", "measure", "--due"])
    print((asked.stdout or "").strip() or ("no machine has to be timed" if asked.returncode == 0 else ""))
    if asked.returncode:
        print(f"WARNING: the machines could not be timed: {(asked.stderr or '').strip()[-300:]}", file=sys.stderr)


def cmd_part_time_apply(site, args, chown: Chown | None = _chown) -> int:
    """Join this machine to the cluster as the site file's part-time node `args.part_time` (plan B5)."""
    if not args.accept_cluster_trust:
        print(f"REFUSED: {part_time.TRUST_WARNING}", file=sys.stderr)
        return 1
    if problems := part_time.refusals(site, args):
        for r in problems:
            print(f"REFUSED: {r}", file=sys.stderr)
        return 1
    manager = package_manager(site)
    if shutil.which(manager) is None:
        print(f"REFUSED: {manager} is not on this machine", file=sys.stderr)
        return 1
    tools = components.load(site, ["tools"])

    def install_tools() -> None:
        if cmd_apply(site, args, tools, chown):
            raise SystemExit("installing the tools component failed")

    def install_site_copy() -> None:
        write_files(components.ROOT, agent_component.site_copy(site), chown)

    _run_all(part_time.steps(site, args, manager, install_tools, install_site_copy))
    print(f"{args.part_time}: joined as a part-time node; now run `install.py part-time add {args.part_time}` on the controller")
    return 0


def cmd_part_time(site, args, modules) -> int:
    return part_time.cmd_add(site, args)


BUILD_ERRORS = (slurm_build.SlurmBuildError, subprocess.CalledProcessError, OSError)


def cmd_upgrade_user(site, args) -> int:
    """`upgrade-slurm` for a user-mode site: user_upgrade.py has the order; this gives it the installer's file writer."""
    layout = layouts.layout_for(site)
    copy = site_copy(layout)
    return user_upgrade.upgrade(site, lambda rendered: write_files(args.root, {**rendered, **copy}, None),
                                backup_dir=args.backup_dir, extra={"slurm_conf": components.slurm_conf_extra(site)})


def cmd_upgrade(site, args, modules, chown: Chown | None = _chown) -> int:
    """Step a running slurm up to the site's `[slurm]` release, through each of its `steps` first (plan A5, A6.1).

    Builds every release first (a failed build leaves slurm untouched), closes the partitions, checks the queue
    again and drains the open nodes (so no waiting job starts before the end), stops the controller and nodes, backs up, then for each release installs it (no daemon starts by itself),
    converts the accounting database with a foreground slurmdbd and checks the history is intact. A failure before any
    package changed puts slurm back as it was; later ones print the commands that restore the backup (a downgrade is
    not supported once a newer daemon has started). Ends with an `apply`, so the settings files are the release's.
    """
    if components.in_user_mode(site):
        return cmd_upgrade_user(site, args)
    previous, running = slurm_component.running_version()
    if refusals := slurm_component.upgrade_refusals(site, running):
        for r in refusals:
            print(f"REFUSED: {r}", file=sys.stderr)
        return UpgradeExit.REFUSED
    manager = package_manager(site)
    try:
        built = slurm_component.build_all(site, running)
    except BUILD_ERRORS as error:
        print(f"slurm build failed: {error}\nslurm was not touched.", file=sys.stderr)
        return UpgradeExit.REFUSED
    state_save, user = slurm_component.config_value("StateSaveLocation"), slurm_component.config_value("SlurmUser")
    window = slurm_component.history_window(datetime.now())
    before = slurm_component.history(window)
    states = slurm_component.partition_states()
    stopped = installing = False
    version, folder = "", None
    drained: list[str] = []
    try:
        if failed := slurm_component.set_partitions(dict.fromkeys(states, slurm_component.INACTIVE)):  # nothing new can be queued
            raise SystemExit("could not close every partition; run by hand:\n" + "\n".join(f"  {c}" for c in failed))
        if slurm_component.queue_busy():
            raise SystemExit("jobs were queued after the first check; nothing was changed")
        drained = slurm_component.drain_open_nodes()
        _run_all(slurm_component.stop_daemons()[:1])
        stopped = True
        folder = slurm_component.backup(state_save)
        _run_all(slurm_component.stop_daemons()[1:])  # slurmdbd only after the dump
        installing = True
        for index, version in enumerate(built):
            print(f"upgrading slurm to {version}")
            if index:
                _run_all(slurm_component.stop_daemons())
            with slurm_component.daemons_held(manager):
                _run_all([lambda p=built[version]: slurm_component.install_commands(p)])
            slurm_component.convert_accounting(user, folder / CONVERSION_LOG)
            _run_all([["systemctl", "start", "slurmdbd"], ["systemctl", "start", "slurmctld"], ["systemctl", "start", "slurmd"]])
            slurm_component.await_answers(["sinfo", "-h"])
            if lost := before - slurm_component.history(window):
                raise SystemExit(f"sacct no longer lists {len(lost)} job(s) it listed before: {', '.join(sorted(lost)[:5])}")
    except slurm_component.ConversionUnfinished as error:
        reopen = "\n".join([*(f"  scontrol update PartitionName={name} State={state}" for name, state in states.items()),
                            *(f"  {' '.join(c)}" for c in slurm_component.resume_commands(drained))])
        print(f"UPGRADE STOPPED at slurm {version}: {error}\nThe backup is {folder}. Do not stop that slurmdbd or restore "
              f"while it runs. Once it answers, stop it (kill {error.pid}), then as root:\n  systemctl start slurmdbd slurmctld "
              f"slurmd\nand reopen the partitions and nodes, which the upgrade closed:\n{reopen}\nthen tell the part-time machines: "
              f"{' '.join(slurm_component.RECONFIGURE)}", file=sys.stderr)
        return UpgradeExit.CONVERSION_RUNNING
    except (SystemExit, *BUILD_ERRORS) as error:
        if not installing:
            print(f"UPGRADE REFUSED: {error}", file=sys.stderr)
            try:
                slurm_component.resume_unchanged(states, stopped)
                slurm_component.reopen_nodes(drained)
            except SystemExit as again:
                print(again, file=sys.stderr)
            else:
                print("No package was changed; slurm is running with its partitions as they were.", file=sys.stderr)
            return UpgradeExit.REFUSED
        print(f"UPGRADE FAILED at slurm {version}: {error}", file=sys.stderr)
        print(f"Nothing further was done. To go back, as root:\n"
              f"{slurm_component.restore_text(folder, state_save, previous, manager, states)}", file=sys.stderr)
        if drained:
            print("The upgrade drained these nodes; once slurm runs again, open them:\n"
                  + "\n".join(f"  {' '.join(c)}" for c in slurm_component.resume_commands(drained)), file=sys.stderr)
        return UpgradeExit.FAILED_AFTER_CHANGE
    if failed := slurm_component.set_partitions(states):
        by_hand = [*failed, *map(" ".join, slurm_component.resume_commands(drained))]
        print("could not reopen the partitions; run by hand:\n" + "\n".join(f"  {c}" for c in by_hand), file=sys.stderr)
        return UpgradeExit.FAILED_AFTER_CHANGE
    applied = cmd_apply(site, args, modules, chown)  # it refuses while a job runs, so the nodes open after it
    slurm_component.reopen_nodes(drained)
    return UpgradeExit.DONE if applied == 0 else UpgradeExit.FAILED_AFTER_CHANGE


def cmd_user(site, args, modules) -> int:
    if args.action is Action.CHECK:
        return cmd_user_check(site, args, modules)
    if args.action is Action.ADD:
        _run_all(components.accounting_adds(site, args.user))
    else:
        _run_all([["sacctmgr", "-i", "delete", "user", f"name={args.user}", f"account={site.account}",
                   f"cluster={site.cluster_name}"]])
    print(f"{args.user}: {args.action} user (slurm account {site.account} on cluster {site.cluster_name})")
    return 0


#: Seconds each as-the-user command of `user check` may take; `timeout` ends one that hangs (exit 124).
USER_CHECK_TIMEOUT_S = 60
#: Queueing a timing at another site takes about 20 s; there may be a few.
TIME_MACHINES_S = 240


def cmd_user_check(site, args, modules) -> int:
    """Whether a user added with `user add` can use the cluster: one PASS or FAIL line per check, exit 1 on any FAIL.

    Changes nothing: the tools run as the user with `runuser`, `submit.py` only with `--dry-run`, and the state
    folders are tested for writing, never written."""
    user, tools = args.user, Path(site.install_dir) / "slurm"
    results: list[tuple[str, bool, str]] = []  # (what, passed, remedy)

    def as_user(argv: list[str]) -> tuple[bool, str]:
        done = components.run(["timeout", str(USER_CHECK_TIMEOUT_S), "runuser", "-u", user, "--", *argv])
        lines = (done.stderr or "").strip().splitlines()
        return done.returncode == 0, lines[-1] if lines else ""

    try:
        entry = pwd.getpwnam(user)
        results.append((f"Unix user {user} exists (uid {entry.pw_uid})", True, ""))
    except KeyError:
        results.append((f"Unix user {user} exists", False, f"create the account on this machine (useradd {user})"))
    known = components.run(["sacctmgr", "-n", "-P", "show", "assoc", "where", f"cluster={site.cluster_name}",
                            f"account={site.account}", f"user={user}", "format=user"])
    results.append((f"slurm knows {user} in account {site.account}", known.returncode == 0 and bool(known.stdout.strip()),
                    f"run: sudo install.py user add {user}"))
    if results[0][1]:
        # a CPU-only dry run: a GPU one can be refused for the card's state or another site being idle (submit's
        # turing-first rule), which says nothing about the user; the lease line below covers what GPU jobs need
        runs = [
            ("squeue reaches slurmctld as the user", ["squeue", "-h", "-u", user], "start slurmctld, or check munge"),
            ("sacct reaches slurmdbd as the user", ["sacct", "-n", "-X", "-S", "now"], "start slurmdbd, or check munge"),
            ("status.py runs as the user", [sys.executable, str(tools / "status.py")], f"check that {tools} is readable by the user"),
            ("submit.py --dry-run accepts a job from the user",
             [sys.executable, str(tools / "submit.py"), "--project", "usercheck", "--what", "user check", "--class", "restart",
              "--cpus", "1", "--mem", "1G", "--no-check", "readiness check", "--local-reason", "readiness check", "--dry-run", "--", "true"],
             f"check that {tools} is readable and the user is in account {site.account}"),
        ]
        if site.lease:
            probe = f"import sys; sys.path.insert(0, {str(tools)!r}); import gpu_jobs; sys.exit(0 if gpu_jobs.lease_visible() else 1)"
            runs.append(("the user's GPU jobs can see whether slurm holds the GPU lease", [sys.executable, "-c", probe],
                         f"the lease folder and {site.state_dir}/keeper/keeper.json are both unreadable by the user: "
                         "reinstall the lease component (apply --component lease)"))
        for what, argv, remedy in runs:
            ok, why = as_user(argv)
            results.append((what, ok, f"{remedy} ({why})" if why else remedy))
        for folder in agent_component.STICKY:
            path = Path(site.state_dir) / folder
            ok, _ = as_user(["test", "-w", str(path)])
            results.append((f"{path} is writable by the user", ok, "fix its owner or mode (apply --component agent recreates it)"))
    for what, ok, remedy in results:
        print(f"PASS {what}" if ok else f"FAIL {what} -- {remedy}")
    if site.part_time_nodes:
        if site_config.may_use_part_time(site, user):
            print(f"INFO {user} may use the part-time machines: the user needs the same uid on each part-time node")
        else:
            print(f"INFO {user} is not in {site.part_time_group}, so jobs stay on the full machines "
                  f"(sudo install.py part-time-user add {user} to allow them)")
    return 0 if all(ok for _, ok, _ in results) else 1


def cmd_admin(site, args, modules) -> int:
    level = OPERATOR if args.action is Action.ADD else NO_LEVEL
    membership = (
        ["usermod", "-aG", site.admin_group, args.user]
        if args.action is Action.ADD
        else ["gpasswd", "-d", args.user, site.admin_group]
    )
    joins = components.accounting_adds(site, args.user) if args.action is Action.ADD else []  # an admin is a user too
    _run_all([*joins, membership,
              ["sacctmgr", "-i", "modify", "user", f"name={args.user}", "set", f"adminlevel={level}"], RELOAD_GROUPS])
    print(f"{args.user}: {args.action} admin ({site.admin_group}, slurm AdminLevel {level})")
    return 0


def _copy_keeping(src: Path, dest: Path) -> bool:
    """Copy a regular file keeping its mode, times and owner; False (nothing copied) for anything else.

    Root copies from a directory a user owns, so the source is opened without following a symlink (a file swapped
    for one after the walk is refused, never read through) and checked to be a regular file on the open descriptor.
    """
    try:
        fd = os.open(src, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except OSError:
        return False
    with os.fdopen(fd, "rb") as source:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            return False
        dest.parent.mkdir(parents=True, exist_ok=True)
        with dest.open("xb") as target:
            shutil.copyfileobj(source, target)
    dest.chmod(stat.S_IMODE(info.st_mode))
    os.utime(dest, ns=(info.st_atime_ns, info.st_mtime_ns))
    try:
        os.chown(dest, info.st_uid, info.st_gid)
    except PermissionError:  # not root: the copy is ours, and the owner is the thing that cannot be kept
        print(f"warning: could not give {dest} its owner (uid {info.st_uid}); run with sudo", file=sys.stderr)
    return True


def cmd_part_time_user(site, args, modules) -> int:
    """Who may use the part_time partition when the site limits it: membership of `part_time_group`, which slurm's AllowGroups reads."""
    if not site.part_time_group:
        print("REFUSED: the site file has no part_time_group, so every user may already use the part-time machines; "
              "set part_time_group first", file=sys.stderr)
        return 1
    if args.action is Action.ADD:
        _run_all([*components.accounting_adds(site, args.user), ["usermod", "-aG", site.part_time_group, args.user],
                  RELOAD_GROUPS])
    else:
        _run_all([["gpasswd", "-d", args.user, site.part_time_group], RELOAD_GROUPS])
    print(f"{args.user}: {args.action} part-time users ({site.part_time_group})")
    return 0


def _write_secret_for_caller(path_text: str, text: str) -> None:
    """Write `text` to a new file only its owner can read, owned by the user who ran sudo (SUDO_UID/SUDO_GID), so a
    script that adds accounts keeps the password without it passing through any terminal or log."""
    path = Path(path_text)  # its folder must exist: one made here would be root's, not the caller's
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)  # never an existing file: root
    with os.fdopen(fd, "w") as out:                                                  # would overwrite or delete it
        out.write(text)
        if os.environ.get("SUDO_UID"):
            os.fchown(out.fileno(), int(os.environ["SUDO_UID"]), int(os.environ.get("SUDO_GID", "-1")))


def person_uids(defs: Path | None = None) -> range:
    """The uids of people's accounts: UID_MIN to UID_MAX in login.defs (shadow-utils' 1000 and 60000 when unset), so
    root and both low system accounts and high ones such as nobody (65534) are outside it."""
    found = {"UID_MIN": DEFAULT_UID_MIN, "UID_MAX": DEFAULT_UID_MAX}
    try:
        for line in (defs or LOGIN_DEFS).read_text().splitlines():
            words = line.split()
            if len(words) == 2 and words[0] in found and words[1].isdigit():  # noqa: PLR2004 - key and value
                found[words[0]] = int(words[1])
    except OSError:
        pass
    return range(found["UID_MIN"], found["UID_MAX"] + 1)


def cmd_portal_user(site, args, modules) -> int:
    """Who may sign in to the jobs page when Dex holds the accounts (`portal.auth = "dex-local"`): an entry in the
    root-only users file with a bcrypt hash, never the password. `add` makes a password (shown once) or takes one on
    stdin (`--stdin`); a user already listed gets the new password and keeps their identity. `add --github NAME` lets that
    GitHub account in instead, with no password; a password they already have stays. `remove` works after the
    Unix account is gone; `list` names who may sign in. The page reads the file at the next `apply --component portal`."""
    if site.portal.auth is not site_config.AuthMode.DEX_LOCAL or "users_file" not in site.portal.auth_settings:
        print(f"REFUSED: the jobs page does not keep Dex's own accounts here (portal.auth = {site.portal.auth}); "
              "set portal.auth = \"dex-local\" and portal.auth_settings.users_file first", file=sys.stderr)
        return 1
    path = Path(site.portal.auth_settings["users_file"])
    if args.action is Action.LIST:  # reads only: no folder, no lock file
        return _portal_user_locked(site, args, path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path.parent / f".{path.name}.lock", "a") as lock:  # one change at a time: each rewrites the whole file
        fcntl.flock(lock, fcntl.LOCK_EX)
        return _portal_user_locked(site, args, path)


def _bcrypt_hash(password: str) -> str:
    """Dex's hash of `password`; ValueError says why there is none."""
    if not password or len(password.encode()) > BCRYPT_MAX_BYTES:
        raise ValueError(f"the password on stdin must be 1 to {BCRYPT_MAX_BYTES} bytes (bcrypt reads no more)")
    try:
        import bcrypt  # noqa: PLC0415 - only this command needs it
    except ImportError as exc:
        raise ValueError("the bcrypt module is missing for this python; install it (apt install python3-bcrypt)") from exc
    return bcrypt.hashpw(password.encode(), bcrypt.gensalt()).decode()


def _portal_user_locked(site, args, path: Path) -> int:
    try:
        entries = json.loads(path.read_text()) if path.exists() else []
    except (OSError, ValueError) as exc:
        entries = exc
    if not isinstance(entries, list) or not all(isinstance(e, dict) for e in entries):
        print(f"REFUSED: {path} is not a JSON list of accounts ({entries if isinstance(entries, Exception) else 'wrong shape'}); "
              "fix or move it, then add the accounts again", file=sys.stderr)
        return 1
    if args.action is Action.LIST:
        for entry in entries:
            github = f"  github={entry['github_login']}" if entry.get("github_login") else ""
            print(f"{entry.get('username', '?')}  {entry.get('email', '?')}{github}{'' if entry.get('hash') else '  (no password)'}")
        return 0
    if not args.user:
        print(f"REFUSED: portal-user {args.action} needs the user's name", file=sys.stderr)
        return 1
    if args.action is not Action.ADD and (args.stdin or args.password_file or args.github):
        print(f"REFUSED: --github, --stdin and --password-file belong to add, not {args.action}", file=sys.stderr)
        return 1
    domain = f"{site.name}.local"
    listed = any(portal_component.names_user(e, args.user) for e in entries)
    password = None
    if args.action is Action.REMOVE:
        if not listed:
            print(f"REFUSED: {args.user} has no page sign-in in {path} (portal-user list shows who has)", file=sys.stderr)
            return 1
        sign_in = None
    else:
        try:
            uid = pwd.getpwnam(args.user).pw_uid
        except KeyError:
            print(f"REFUSED: {args.user} has no Unix account here; the page runs as that account (create it first)",
                  file=sys.stderr)
            return 1
        people = person_uids()
        if uid not in people:
            print(f"REFUSED: {args.user} is a system account (uid {uid}, outside UID_MIN..UID_MAX {people.start}.."
                  f"{people.stop - 1} in {LOGIN_DEFS}); the page runs as the account it signs in, so only people's "
                  "accounts get one", file=sys.stderr)
            return 1
        try:
            if args.github:
                sign_in = portal_component.github_account(site, args.github)
            else:
                password = sys.stdin.read().rstrip("\r\n") if args.stdin else secrets.token_urlsafe(PASSWORD_BYTES)
                sign_in = {"hash": _bcrypt_hash(password)}
        except (portal_component.GithubError, ValueError) as exc:
            print(f"REFUSED: {exc}", file=sys.stderr)
            return 1
    try:
        updated = portal_component.with_page_user(entries, args.user, domain, sign_in)
    except ValueError as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return 1
    path.parent.mkdir(parents=True, exist_ok=True)
    # the made password reaches its file before the account changes: a failed write must not leave a new password
    # that nobody has; it is taken back if the account change is then refused
    if password is not None and args.password_file:
        try:
            _write_secret_for_caller(args.password_file, password + "\n")
        except OSError as exc:
            print(f"REFUSED: cannot create {args.password_file} ({exc}; it must be a new file in an existing folder); "
                  "nothing was changed", file=sys.stderr)
            return 1
    stored, temp = False, ""
    try:
        fd, temp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
        with os.fdopen(fd, "w") as out:  # mkstemp makes it 0600, owned by the installer's user: root-only
            json.dump(updated, out, indent=1)
        problems = portal_component.page_users_problems(Path(temp))
        if problems:
            print("REFUSED: " + "; ".join(problems), file=sys.stderr)
            return 1
        os.replace(temp, path)
        stored = True
    finally:
        if temp and os.path.exists(temp):
            os.unlink(temp)
        if not stored and password is not None and args.password_file:
            os.unlink(args.password_file)  # created by this run (O_EXCL): a password that was never stored
    if password is not None and args.password_file:
        print(f"password for {args.user} written to {args.password_file} (0600, the sudo caller's); it is not shown")
    elif password is not None and not args.stdin:
        print(f"password for {args.user} (shown once; hand it over privately): {password}")
    if sign_in and args.github:
        print(f"{args.user}: signs in with GitHub account {sign_in['github_login']} (number {sign_in['github_id']})")
    if args.action is Action.REMOVE and "github_client_id" not in site.portal.auth_settings:  # with GitHub the list decides
        print(f"{args.user}: a session already open stays signed in until it expires (portal session_days); remove "
              "the Unix account, or change the cookie passphrase (signs everyone out), to end it now")
    print(f"{args.user}: {args.action} page user ({path}); the page takes it at: sudo install.py apply --component portal")
    return 0


def cmd_service(site, args, modules) -> int:
    """Who may submit to the service partition (D20): membership of its Unix group, which slurm's AllowGroups reads."""
    if site.service is None:
        print("REFUSED: the site file has no [service] table, so there is no service partition", file=sys.stderr)
        return 1
    if args.action is Action.ADD:
        _run_all([*components.accounting_adds(site, args.user), ["usermod", "-aG", site.service.group, args.user],
                  RELOAD_GROUPS])
    else:
        _run_all([["gpasswd", "-d", args.user, site.service.group], RELOAD_GROUPS])
    print(f"{args.user}: {args.action} service ({site.service.group})")
    return 0


def cmd_migrate(site, args, modules) -> int:
    copied = skipped = 0
    for name in MIGRATED:
        source = args.source / name
        if source.is_symlink() or not source.is_dir():
            continue
        # os.walk does not descend into symlinked directories; _copy_keeping refuses anything but a regular file.
        for src in sorted(Path(d) / f for d, _dirs, files in os.walk(source) for f in files):
            dest = _under(args.root, site.state_dir) / name / src.relative_to(source)
            if dest.exists():
                skipped += 1
                continue
            if _copy_keeping(src, dest):
                copied += 1
            else:
                skipped += 1
    print(f"copied {copied} file(s), left {skipped} alone (already there, or not a plain file)")
    return 0


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--site", type=Path, default=site_config.SITE_FILE)
    ap.add_argument("--root", type=Path, default=Path("/"))
    # --site and --root are accepted before or after the subcommand
    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument("--site", type=Path, default=argparse.SUPPRESS)
    shared.add_argument("--root", type=Path, default=argparse.SUPPRESS)
    sub = ap.add_subparsers(dest="command", required=True)
    sub.add_parser("detect", parents=[shared])
    sub.add_parser("check", parents=[shared])
    sub.add_parser("check-image", parents=[shared]).add_argument("image", help="a job image that calls slurm, e.g. docker.io/library/ubuntu:24.04")
    upgrade = sub.add_parser("upgrade-slurm", parents=[shared])
    upgrade.add_argument("--backup-dir", type=Path, default=None,
                         help="user mode: the folder the backup goes under (default: <the install's root>/backup)")
    sub.add_parser("render", parents=[shared]).add_argument("--out", type=Path, required=True)
    apply = sub.add_parser("apply", parents=[shared])
    apply.add_argument("--component", action="append", choices=components.ORDER, dest="components")
    apply.add_argument("--replace-existing-slurm", action="store_true",
                       help="take over a slurm this installer did not set up (its settings files are replaced)")
    apply.add_argument("--smoke", action="store_true",
                       help="user mode: after starting, submit one-GPU jobs (one more than the GPUs) and check they run and are accounted")
    apply.add_argument("--part-time", metavar="NODE", help="join this machine as that part-time node of the site file")
    apply.add_argument("--i-accept-cluster-trust", action="store_true", dest="accept_cluster_trust")
    apply.add_argument("--controller", help="with --part-time: the controller's address (slurmd's --conf-server, the firewall)")
    apply.add_argument("--slurm-uid", type=int, help="with --part-time: the controller's uid for the slurm user")
    apply.add_argument("--slurm-gid", type=int, help="with --part-time: the controller's gid for the slurm group")
    away = sub.add_parser("part-time", parents=[shared])
    away.add_argument("action", type=part_time.PartTimeAction, choices=list(part_time.PartTimeAction))
    away.add_argument("node")
    for name in ("user", "admin", "service", "part-time-user", "portal-user"):
        who = sub.add_parser(name, parents=[shared])
        actions = {"user": [Action.ADD, Action.REMOVE, Action.CHECK], "portal-user": [Action.ADD, Action.REMOVE, Action.LIST]}
        who.add_argument("action", type=Action, choices=actions.get(name, [Action.ADD, Action.REMOVE]))
        who.add_argument("user", nargs="?" if name == "portal-user" else None)  # `portal-user list` takes none
        if name == "portal-user":
            given = who.add_mutually_exclusive_group()
            given.add_argument("--github", metavar="NAME", help="let this GitHub account sign in as USER, with no password")
            given.add_argument("--stdin", action="store_true", help="read the password from stdin instead of making one")
            given.add_argument("--password-file", metavar="PATH",
                               help="write the made password to PATH (0600, the sudo caller's) instead of printing it")
    sub.add_parser("migrate-state", parents=[shared]).add_argument("--from", type=Path, required=True, dest="source")
    return ap


COMMANDS = {
    "render": cmd_render,
    "check": cmd_check,
    "check-image": cmd_check_image,
    "user": cmd_user,
    "admin": cmd_admin,
    "service": cmd_service,
    "part-time-user": cmd_part_time_user,
    "portal-user": cmd_portal_user,
    "part-time": cmd_part_time,
    "migrate-state": cmd_migrate,
}


def main(argv: list[str] | None = None, chown: Chown | None = _chown) -> int:
    args = parser().parse_args(argv)
    if args.command == "detect":
        return detect.main([])
    try:
        site = site_config.load(args.site)
    except site_config.SiteError as error:
        print(error, file=sys.stderr)
        return 2
    components.SITE_PATH = args.site
    components.ROOT = getattr(args, "root", Path("/"))
    components.REPLACE_EXISTING_SLURM = getattr(args, "replace_existing_slurm", False)
    modules = components.load(site, getattr(args, "components", None))
    if args.command == "apply" and args.part_time:
        return cmd_part_time_apply(site, args, chown)
    if args.command == "apply":
        failed = cmd_apply(site, args, modules, chown)
        if not failed and args.root == Path("/") and any(module.NAME == tools_component.NAME for module in modules) and _this_host() not in {
                node.name for node in site.part_time_nodes}:
            time_machines(site)
        return failed
    if args.command == "upgrade-slurm":
        return cmd_upgrade(site, args, modules, chown)
    return COMMANDS[args.command](site, args, modules)


if __name__ == "__main__":
    sys.exit(main())
