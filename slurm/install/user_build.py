"""Build slurm from SchedMD's tarball without admin rights, inside a rootless container of the build OS (user mode).

The host often has no compiler and its package manager is out of reach, so slurm is compiled in a container whose root
is the account itself: the files it installs under the account's prefix belong to the account. The libraries a host
rarely has (the MariaDB client, libjwt, an HTTP parser) are copied to a folder beside the install and linked in by rpath,
so no daemon or client needs LD_LIBRARY_PATH.

The order is the point (build_deps.py, item 0): the container's package list is resolved in ONE repository query before
anything is installed, configure's findings are checked against config.h before the long compile, and the finished
build is checked on the host. Each step that can find gaps reports all of them together.

Reuses `slurm_build` for the release URL, the download, the sha256 check and the OS key.
"""

from __future__ import annotations

import hashlib
import json
import shlex
import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import build_deps
import slurm_build

if TYPE_CHECKING:
    from layouts import Layout
    from site_config import Site

Run = Callable[[list[str]], "subprocess.CompletedProcess[str]"]
#: In the build container's log, the lines the script prints for the installer to read (the container's own output
#: is long); each ends the script with its exit status.
MISSING_PACKAGES, CONFIGURE_MISSING, BUNDLE_MISSING, CONFIGURE_FAILED, BUILD_OK = (
    "MISSING-PACKAGES:", "CONFIGURE-MISSING:", "BUNDLE-MISSING:", "CONFIGURE-FAILED", "BUILD-OK")
MARKER = ".gpujobs-build.json"
CONTAINER_NAME = "slurm-build"


class UserBuildRefused(Exception):
    """The build cannot go ahead; `problems` lists every reason found together."""

    def __init__(self, problems: list[str]):
        super().__init__("\n".join(problems))
        self.problems = problems


@dataclass(frozen=True)
class BuildPlan:
    """Everything that decides what the build produces (so a cached build is reused only for the same plan)."""

    version: str
    sha256: str
    os_key: str
    image: str
    packages: tuple[str, ...]
    flags: tuple[str, ...]
    defines: tuple[str, ...]
    bundle: tuple[str, ...]

    def fingerprint(self) -> str:
        return hashlib.sha256(json.dumps(self.__dict__, sort_keys=True).encode()).hexdigest()


def plan_for(site: Site, conf_texts: tuple[str, ...], os_key: str) -> BuildPlan:
    version, sha256 = site.slurm_build  # user mode requires [slurm] (site_config.parse)
    deps = build_deps.needed(*conf_texts)
    return BuildPlan(version, sha256, os_key, site.user.build_image, tuple(build_deps.packages(deps, os_key)),
                     tuple(build_deps.configure_flags(deps)), tuple(build_deps.configure_defines(deps)),
                     tuple(build_deps.bundle_patterns(deps, site.user.bundle_libraries)))


def build_mounts(layout: Layout) -> tuple[Path, ...]:
    """The folders the build writes, and no others: the tarball and its unpacked tree, the prefix, the bundled libraries and
    the logs. The build runs the package scripts of an internet repository with network access, so the secrets (`etc/`)
    and the database (`mariadb/`, `state/`) are not mounted and not relabelled."""
    return (layout.src, layout.prefix, layout.deps, layout.log)


def container_command(site: Site, layout: Layout, script: str, image: str | None = None, *extra: str) -> list[str]:
    """`podman run` (or docker) of `script` in the build image, with the folders of `build_mounts` mounted at the same
    paths. Each mount is labelled `:z` (shared), never `:Z`: a private label (one pair of SELinux categories) kept every
    other container from reading or running slurm's binaries (measured 10 Dec on an enforcing node: 'Permission denied')."""
    mounts = [arg for folder in build_mounts(layout) for arg in ("-v", f"{folder}:{folder}:z")]
    return [site.user.container_runtime.value, "run", "--rm", "--label", "lifecycle=ephemeral", "--name", CONTAINER_NAME,
            *mounts, "-w", str(layout.src), *extra, image or site.user.build_image, "bash", "-c", script]


def build_script(layout: Layout, plan: BuildPlan, jobs: int) -> str:
    """The shell script the container runs; its steps, in order: repositories, ONE package query (refuse listing every
    missing package), install, configure with every required library forced on (configure otherwise drops a feature it
    cannot find, with a warning), check config.h for all of them, compile, install, copy the bundled libraries."""
    q = shlex.quote
    prefix, etc, deps, log = q(str(layout.prefix)), q(str(layout.etc)), q(str(layout.deps)), q(str(layout.log))
    src = f"slurm-{plan.version}"
    family = build_deps.FAMILIES[plan.os_key]
    repos = "\n".join(family.prepare)
    wanted = " ".join(map(q, plan.packages))
    flags = " ".join(map(q, plan.flags))
    defines = " ".join(plan.defines)
    patterns = " ".join(q(p) for p in plan.bundle)
    return f"""set -euo pipefail
{repos}
wanted="{wanted}"
found=$({family.offered} | sort -u)
missing=""
for p in $wanted; do printf '%s\\n' "$found" | grep -qx -- "$p" || missing="$missing $p"; done
if [ -n "$missing" ]; then echo "{MISSING_PACKAGES}$missing"; exit 3; fi
{family.install}
libdir="{family.lib_dir}"
rm -rf {q(src)}
tar xjf {q(f"{src}.tar.bz2")} --no-same-owner
cd {q(src)}
if ! ./configure --prefix={prefix} --sysconfdir={etc} --without-munge {flags} LDFLAGS={q(f"-Wl,-rpath,{layout.deps}")} >{log}/configure.log 2>&1; then
    echo "{CONFIGURE_FAILED}"; tail -n 20 {log}/configure.log; exit 6
fi
missing=""
for d in {defines}; do grep -q "^#define $d 1" config.h || missing="$missing $d"; done
if [ -n "$missing" ]; then echo "{CONFIGURE_MISSING}$missing"; grep WARNING {log}/configure.log || true; exit 4; fi
make -j{jobs} >{log}/make.log 2>&1
make install >{log}/install.log 2>&1
absent=""
for pattern in {patterns}; do
    set -- "$libdir"/$pattern
    if [ -e "$1" ]; then cp -L "$@" {deps}/; else absent="$absent $pattern"; fi
done
if [ -n "$absent" ]; then echo "{BUNDLE_MISSING}$absent"; exit 5; fi
cd .. && rm -rf {q(src)}
echo {BUILD_OK}
"""


def _container_problems(done: subprocess.CompletedProcess[str], plan: BuildPlan, log: Path) -> list[str]:
    text = (done.stdout or "") + (done.stderr or "")
    out = []
    for line in text.splitlines():
        if line.startswith(MISSING_PACKAGES):
            out.append(f"the build container's repositories lack package(s): {line.removeprefix(MISSING_PACKAGES).strip()} "
                       "(one query, after the extra repositories were enabled: "
                       f"{'; '.join(build_deps.FAMILIES[plan.os_key].prepare)}); build on an OS whose repositories have them")
        elif line.startswith(CONFIGURE_MISSING):
            out.append(f"configure found no library for: {line.removeprefix(CONFIGURE_MISSING).strip()} (config.h lacks the "
                       "macro; the lines of configure.log with WARNING follow)")
        elif line.startswith(BUNDLE_MISSING):
            out.append(f"the build container has no library file named {line.removeprefix(BUNDLE_MISSING).strip()} in "
                       "the container's library folder to copy beside slurm")
        elif line.startswith(CONFIGURE_FAILED):
            out.append("configure failed; its last lines are in the container output")
    if done.returncode != 0 and not out:
        out.append(f"the build container exited {done.returncode}: {text.strip()[-400:]} (a compile failure is in {log / 'make.log'}, "
                   f"an install failure in {log / 'install.log'})")
    return out


def os_release_of(site: Site, run: Run) -> str:
    done = run([site.user.container_runtime.value, "run", "--rm", "--label", "lifecycle=ephemeral", site.user.build_image,
                "cat", "/etc/os-release"])
    if done.returncode != 0:
        raise UserBuildRefused([(f"cannot read {site.user.build_image}'s /etc/os-release with {site.user.container_runtime.value}: "
                                 f"{(done.stderr or '').strip()[-300:]}")])
    return done.stdout or ""


def _cached(layout: Layout, plan: BuildPlan) -> bool:
    marker = layout.prefix / MARKER
    return marker.exists() and json.loads(marker.read_text()).get("fingerprint") == plan.fingerprint()


def build(site: Site, layout: Layout, conf_texts: tuple[str, ...], run: Run, *, jobs: int,
          download: slurm_build.Download = slurm_build._download, ldd: build_deps.Ldd | None = None) -> BuildPlan:
    """Make sure slurm is built under `layout.prefix` for these settings; raise `UserBuildRefused` listing every gap.

    A build made for the same release, tarball, OS, image, packages and flags is reused; the host checks run either way.
    """
    version, sha256 = site.slurm_build
    key = build_deps.os_key(os_release_of(site, run))
    try:
        plan = plan_for(site, conf_texts, key)
    except build_deps.UnsupportedOs as error:
        raise UserBuildRefused([str(error)]) from None
    tarball = layout.src / Path(slurm_build.tarball_url(version)).name
    for folder in build_mounts(layout):  # a bind mount needs its source to exist
        folder.mkdir(parents=True, exist_ok=True)
    if not _cached(layout, plan):
        if not tarball.exists():
            download(slurm_build.tarball_url(version), tarball)
        if (got := slurm_build._sha256(tarball)) != sha256:
            tarball.unlink()
            raise UserBuildRefused([f"{tarball.name} has sha256 {got}, not the {sha256} the site file names; nothing was built"])
        done = run(container_command(site, layout, build_script(layout, plan, jobs)))
        if problems := _container_problems(done, plan, layout.log):
            raise UserBuildRefused(problems)
    plugins = build_deps.required_plugin_files(*conf_texts)
    problems = [*build_deps.build_problems(layout.prefix, plugins, Path.exists),
                *build_deps.host_problems(layout.prefix, plugins, ldd or _host_ldd(run), Path.exists)]
    if problems:
        raise UserBuildRefused(problems)
    (layout.prefix / MARKER).write_text(json.dumps({"fingerprint": plan.fingerprint(), "plan": plan.__dict__}, indent=1) + "\n")
    return plan


def _host_ldd(run: Run) -> build_deps.Ldd:
    def ldd(path: Path) -> tuple[int, str]:
        done = run(["ldd", str(path)])
        return done.returncode, (done.stdout or "") + (done.stderr or "")

    return ldd
