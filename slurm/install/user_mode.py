"""The user-space install: slurm for an account without admin rights (`mode = "user"` in the site file).

What it writes (every path from `layouts.Layout`): slurm.conf, gres.conf, cgroup.conf (disabled), slurmdbd.conf and the
epilog under the account's etc folder; systemd USER units for sackd, slurmdbd, slurmctld and slurmd; a rootless
MariaDB container for accounting; a shell file that puts slurm on PATH. `apply` builds slurm from the pinned tarball in
a rootless container (user_build.py), checks every precondition first and refuses listing ALL failures (item 0c),
then starts the units in order. Proven by hand on gpu-node-1 on 10 Dec 2026; this is that bring-up as code.

What the install does NOT give, and says so (README, "Installing without admin rights"): no cgroup fencing (a job's GPUs
are set by CUDA_VISIBLE_DEVICES, cooperative), no munge, no root-owned state.
"""

from __future__ import annotations

import os
import re
import secrets
import shutil
import socket
import subprocess
import sys
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

import build_deps
import components
import layouts
import render
import site_config
import user_build
from site_config import ContainerRuntime, MetricsMode, PortalMode, SayWhere, UserAuth

if TYPE_CHECKING:
    from layouts import Layout
    from site_config import Site

#: podman's quadlet generator (the `.container` file) arrived in podman 4.4.0 (podman RELEASE_NOTES.md, "## 4.4.0": "Introduce Quadlet").
QUADLET_MIN = (4, 4)
#: The line in `loginctl show-user -p Linger` that keeps an account's user manager (and so its services) alive after logout.
LINGER_ON = "Linger=yes"
#: Kept in slurmdbd.conf and mariadb.env until `apply` makes the password.
PASSWORD_PLACEHOLDER = "<generated at apply into {etc}/db.pass>"
#: slurm.key: 1024 random bytes, any length is a valid HMAC key (src/plugins/auth/slurm/internal.c reads the file as the key).
KEY_BYTES = 1024
PASSWORD_CHARS = 32
SECRET_MODE = 0o600
#: Where systemd delegates controllers to a user's manager (`man systemd.resource-control`, Delegate=); a file of names.
DELEGATED = "/sys/fs/cgroup/user.slice/user-{uid}.slice/user@{uid}.service/cgroup.controllers"
#: How long `apply` waits for the database and for each daemon to answer, and how often it asks.
WAIT_S, POLL_S = 120, 2
#: Where the account's subordinate uid and gid ranges are listed; rootless podman maps the container's users into them.
SUBUID, SUBGID = Path("/etc/subuid"), Path("/etc/subgid")
#: Site-file tables that need a component user mode does not install, with what each is.
NOT_IN_USER_MODE = {"lease": "lease", "self_update": "self_update", "slurm_release": "slurm_release", "health_check": "health_check",
                    "outside": "outside", "storages": "storage"}  # field of the site -> its table; the last two need the leak guard's timer
Run = Callable[[list[str]], "subprocess.CompletedProcess[str]"]


@dataclass(frozen=True)
class Probes:
    """Everything the checks read from the machine, so a test supplies its own."""

    euid: Callable[[], int] = os.geteuid
    run: Run = lambda argv: components.run(argv)
    which: Callable[[str], str | None] = shutil.which
    hostname: Callable[[], str] = socket.gethostname
    exists: Callable[[Path], bool] = Path.exists
    writable: Callable[[Path], bool] = lambda p: os.access(p, os.W_OK)
    port_free: Callable[[int], bool] = field(default=lambda port: _bind_free(port))
    read_text: Callable[[Path], str | None] = lambda p: _read_text(p)


def _read_text(path: Path) -> str | None:
    """The file's text; None when it is absent or cannot be read (a permission error is a failure line, not a traceback)."""
    try:
        return path.read_text()
    except OSError:
        return None


def _bind_free(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)  # slurm's listeners set it too (src/common/net.c): a port in TIME_WAIT, a minute after a daemon stops, is free
        try:
            probe.bind(("0.0.0.0", port))
        except OSError:
            return False
    return True


# -- the files ---------------------------------------------------------------------------------------------------------

def _spec(content: str, mode: int, owner: str) -> render.FileSpec:
    return render.FileSpec(content, mode, owner)


def _unit(layout: Layout, name: str, description: str, command: str, after: Sequence[str] = (), extra: str = "") -> str:
    ordering = f"After={' '.join(after)}\nWants={' '.join(after)}\n" if after else ""
    return render.template("slurm/user", "unit.service").substitute(
        description=description, ordering=ordering, sack_socket=layout.sack_socket, extra=extra,
        exec_start=f"{layout.sbin / name} {command}")


CORE_KINDS_FILE = "core_kinds.xml"


def unit_files(layout: Layout, dbd_port: int, layout_file: bool = False) -> dict[str, str]:
    """The four daemons' user units, by file name. sackd serves the credential socket from systemd's RuntimeDirectory (the
    only daemon that honours RUNTIME_DIRECTORY, src/plugins/auth/slurm/sack.c) and must not reconfigure itself away."""
    db = f"{layouts.DB_UNIT}.service"
    return {
        "sackd.service": _unit(layout, "sackd", "Slurm credential kiosk for local clients (user space)", "-D", (),
                               f"RuntimeDirectory={layouts.SACK_FOLDER}\nEnvironment=SACKD_DISABLE_RECONFIG=1\n"),
        "slurmdbd.service": _unit(layout, "slurmdbd", "Slurm accounting daemon (user space)", "-D -s", (db, "sackd.service")),
        "slurmctld.service": _unit(layout, "slurmctld", "Slurm controller (user space)", "-D -s", ("slurmdbd.service",),
                                   render.accounting_wait_line(dbd_port)),
        # the DGX's core layout (render.core_kinds_xml): slurmd reads it through hwloc, so the GPUs' cores are one socket
        "slurmd.service": _unit(layout, "slurmd", "Slurm node daemon (user space)", "-D -s", ("slurmctld.service",),
                                f"Environment=HWLOC_XMLFILE={layout.etc / CORE_KINDS_FILE}\nEnvironment=HWLOC_THISSYSTEM=1\n"
                                if layout_file else ""),
    }


def user_epilog(layout: Layout, runtime: ContainerRuntime) -> str:
    """The DGX's job-containers epilog (it stops every container labelled slurm-job=<id> when the job's allocation is released),
    for the account's own runtime: rootless podman containers run under conmon, outside the job's process tree, so a cancelled
    or timed-out job would otherwise leave its container and GPU busy. slurmd gives an epilog no environment, so the account's
    runtime folder (rootless podman's socket) is set."""
    text = render.job_containers_epilog()
    for old, new in (("docker=${DOCKER:-docker}", f"docker=${{DOCKER:-{runtime.value}}}"),
                     ("export PATH\n", f"export PATH\nXDG_RUNTIME_DIR={layouts.RUNTIME_ROOT / str(layout.account.uid)}\nexport XDG_RUNTIME_DIR\n"),
                     # the comments of the DGX's script say docker and root
                     ("# slurmd epilog: remove the docker containers", f"# slurmd epilog: remove the {runtime.value} containers"),
                     ("# the docker daemon, not to the job's cgroup", f"# the {runtime.value} runtime, not to the job's cgroup"),
                     ("# slurmd runs this as root.", f"# slurmd runs this as {layout.account.name}, the account that runs slurm.")):
        if text.count(old) != 1:
            raise ValueError(f"the epilog template no longer has the line {old!r} that user mode adapts")
        text = text.replace(old, new)
    return text


def files(site: Site, extra: dict[str, str] | None = None, db_password: str | None = None) -> dict[str, render.FileSpec]:
    """Every file the user-space install writes, keyed by absolute path. The database password is a placeholder unless
    given: the render commands never read or print it."""
    layout = layouts.layout_for(site)
    values = render.slurm_values(site, extra or {}, layout)
    me, etc, user = layout.slurm_user, layout.etc, site.user
    password = db_password or PASSWORD_PLACEHOLDER.format(etc=etc)
    out = {
        str(etc / "slurm.conf"): _spec(render.template("slurm", "slurm.conf").substitute(values), render.FILE_MODE, me),
        str(etc / "gres.conf"): _spec(render.template("slurm", "gres.conf").substitute(values), render.FILE_MODE, me),
        str(etc / "cgroup.conf"): _spec(render.template("slurm/user", "cgroup.conf").substitute(values), render.FILE_MODE, me),
        str(etc / "slurmdbd.conf"): _spec(render.template("slurm/user", "slurmdbd.conf").substitute(
            **values, etc=etc, dbd_port=user.dbd_port, db_port=user.db_port, db_password=password), SECRET_MODE, me),
        str(etc / render.JOB_CONTAINERS_EPILOG_NAME): _spec(user_epilog(layout, user.container_runtime), render.EXEC_MODE, me),
        str(layout.secrets[layouts.MARIADB_ENV]): _spec(f"MARIADB_PASSWORD={password}\n", SECRET_MODE, me),
        str(layout.shell_env_file): _spec(render.template("slurm/user", "shell.sh").substitute(
            root=layout.root, bin=layout.bin, sack_socket=layout.sack_socket, man=layout.prefix / "share/man",
            site_copy=etc / layouts.SITE_COPY), render.FILE_MODE, me),
    }
    node = next(n for n in site.full_nodes)
    if node.fast_cpus:
        out[str(etc / CORE_KINDS_FILE)] = _spec(render.core_kinds_xml(node), render.FILE_MODE, me)
    for name, text in unit_files(layout, user.dbd_port, layout_file=bool(node.fast_cpus)).items():
        out[str(layout.unit_dir / name)] = _spec(text, render.FILE_MODE, me)
    out[str(layout.container_unit_dir / f"{layouts.DB_UNIT}.container")] = _spec(
        render.template("slurm/user", "mariadb.container").substitute(
            container_name=layouts.DB_UNIT, image=user.db_image, db_port=user.db_port, data=layout.db_data,
            env_file=layout.secrets[layouts.MARIADB_ENV], buffer_pool=user.db_buffer_pool, log_file=user.db_log_file,
            lock_wait_s=user.db_lock_wait_s), render.FILE_MODE, me)
    return out


def conf_texts(site: Site, extra: dict[str, str] | None = None) -> tuple[str, str, str]:
    """The three rendered settings files whose contents decide what must be built and what must be there at start."""
    rendered = files(site, extra)
    etc = layouts.layout_for(site).etc
    return tuple(rendered[str(etc / name)].content for name in ("slurm.conf", "slurmdbd.conf", "cgroup.conf"))  # type: ignore[return-value]


# -- what the site asks for that this mode cannot give ----------------------------------------------------------------

def site_refusals(site: Site) -> list[str]:
    """Settings of the site file that need root, munge or cgroups, or a component user mode does not install."""
    out = []
    if site.user.auth is UserAuth.MUNGE:
        out.append("[user] auth = \"munge\": munge's socket and key are root-owned; set auth = \"slurm\" (no daemon, no root)")
    if site.constrain_devices:
        out.append("constrain_devices = true: confining a job to its GPUs needs the cgroup devices controller, which is "
                   "not delegated to an account; set constrain_devices = false (jobs then see every GPU and use "
                   "CUDA_VISIBLE_DEVICES, cooperatively)")
    if site.job_swap_percent is not None:
        out.append("job_swap_percent is set: a swap cap is a cgroup memory limit, which an account cannot configure here; remove it")
    if site.user.container_runtime is ContainerRuntime.DOCKER:
        out.append("[user] container_runtime = \"docker\": the accounting database runs as a podman quadlet unit and a docker "
                   "bind mount would belong to the container's uid 999 (not proven); use podman, or build elsewhere")
    if site.fill_fast_cores:
        out.append("fill_fast_cores = true: its placeholder devices (/dev/gpujobs_fill*) are character devices only root can make "
                   "(systemd-tmpfiles), and gres.conf would name devices that do not exist, so slurmd would not start; set "
                   "fill_fast_cores = false")
    if site.pause_lower_levels:
        out.append("pause_lower_levels = true: the pause rule is run by the agent, a root service that user mode does not "
                   "install, so the setting would do nothing; remove pause_lower_levels")
    if site.say_where is not SayWhere.OFF:
        out.append(f"say_where = {site.say_where.value!r}: it asks jobs to name a results folder so that they may run on another machine, "
                   "and the timer that moves them is not installed in user mode; remove say_where")
    gaps = [f"[[nodes]] {n.name}: part_time (another person's machine needs root to open and close it)"
            for n in site.nodes if n.part_time]
    gaps += [f"[{table}]" for field_name, table in NOT_IN_USER_MODE.items() if getattr(site, field_name)]
    gaps += [f"[{name}] mode = {mode.value!r}" for name, mode, off in (("metrics", site.metrics.mode, MetricsMode.OFF),
                                                                       ("portal", site.portal.mode, PortalMode.OFF)) if mode is not off]
    if gaps:
        out.append("the site file asks for something user mode does not install (it installs the slurm component only): "
                   + "; ".join(gaps) + "; remove them from this site file")
    return out


# -- what the machine must have before a daemon starts (item 0c) ----------------------------------------------------

def cgroup_controllers_needed(cgroup_conf: str) -> set[str]:
    """Controllers the cgroup.conf asks slurm to use: none when CgroupPlugin=disabled (cgroup.conf(5))."""
    settings = {k.lower(): v.lower() for k, v in re.findall(r"^\s*(\w+)\s*=\s*(\S+)", cgroup_conf, re.MULTILINE)}
    if settings.get("cgroupplugin") == "disabled":
        return set()
    wanted = {"constraincores": "cpuset", "constrainramspace": "memory", "constrainswapspace": "memory",
              "constraindevices": "devices"}
    return {controller for key, controller in wanted.items() if settings.get(key) == "yes"}


def _podman_version(text: str) -> tuple[int, ...] | None:
    found = re.search(r"(\d+)\.(\d+)", text)
    return (int(found[1]), int(found[2])) if found else None


def preflight(site: Site, layout: Layout, probes: Probes, running: layouts.Account, cgroup_conf: str = "") -> list[str]:
    """Every precondition a user-space install assumes that this machine fails, all together (never the first only).
    `running` is the account the installer runs as; the layout's own account is the site file's, completed from it."""
    out = site_refusals(site)
    me = layout.account
    if probes.euid() == 0:
        out.append("running as root: user mode installs as the account that will run slurm (root uses the system install); "
                   "sign in as that account")
    if me.name != running.name or me.uid != running.uid:
        out.append(f"the site file names account {me.name} (uid {me.uid}) but this is {running.name} (uid {running.uid}); "
                   "run this as that account")
    node = next(n for n in site.nodes if not n.part_time)
    if probes.hostname().split(".")[0] != node.name:
        out.append(f"this machine is {probes.hostname().split('.')[0]!r} but the site file's node is {node.name!r}: slurmd runs "
                   "on its own node; run the install there")
    lingering = (probes.run(["loginctl", "show-user", me.name, "-p", "Linger"]).stdout or "").strip() == LINGER_ON
    if not lingering:
        out.append(f"linger is off for {me.name}: the services would stop at logout; an admin runs `loginctl enable-linger {me.name}`")
    if not probes.exists(layouts.RUNTIME_ROOT / str(me.uid)):
        out.append(f"{layouts.RUNTIME_ROOT / str(me.uid)} does not exist: the account has no systemd user manager "
                   "(enable linger, then log in again)")
    elif probes.run([*layout.systemctl, "show-environment"]).returncode != 0:
        out.append("systemctl --user cannot reach the account's manager: log in with a full session (not `su`), "
                   "or set XDG_RUNTIME_DIR=/run/user/<uid>")
    out += _fast_cpus_problems(site, probes)
    out += _runtime_problems(site, probes)
    out += _subid_problems(me, probes)
    out += _group_problems(site, probes)
    out += _port_problems(site, layout, probes)
    out += _cluster_problems(site, layout, probes)
    out += _folder_problems(layout, probes)
    needed = cgroup_controllers_needed(cgroup_conf)
    given = set((probes.read_text(Path(DELEGATED.format(uid=me.uid))) or "").split())
    if needed - given:
        out.append(f"the settings use cgroup controller(s) {', '.join(sorted(needed - given))}, but systemd delegates only "
                   f"{', '.join(sorted(given)) or 'none (the file is unreadable)'} to {me.name}")
    out += [f"GPU device {g.device} (node {node.name}) does not exist on this machine" for g in node.gpus
            if not probes.exists(Path(g.device))]
    # This install's own squeue, with its credential socket: before the build it does not exist, and with the daemons down it
    # cannot answer; both mean no running jobs (a failed call has no output). PATH is not used: before the build it holds no
    # squeue, or another slurm's.
    queued = probes.run([*layout.client_command("squeue"), "-h", "-t", "RUNNING,SUSPENDED,COMPLETING"])
    if jobs := (queued.stdout or "").strip():
        out.append(f"slurm has {len(jobs.splitlines())} running job(s); restarting its daemons would kill or requeue them")
    return out


def gpu_cpu_affinity(topo: str) -> dict[str, str]:
    """GPU name -> its CPU list, from `nvidia-smi topo -m` (the "CPU Affinity" column)."""
    lines = [ln for ln in topo.splitlines() if ln.strip()]
    header = next((ln.split("\t") for ln in lines if "CPU Affinity" in ln), None)
    if header is None:
        return {}
    column = [h.strip() for h in header].index("CPU Affinity")
    return {cols[0]: cols[column].strip() for ln in lines if ln.startswith("GPU") and len(cols := ln.split("\t")) > column}


def _fast_cpus_problems(site: Site, probes: Probes) -> list[str]:
    """`fast_cpus` is the DGX's name for the cores a GPU job is bound to. Here they are the cores of the GPUs' NUMA node, which
    `nvidia-smi topo -m` gives as every GPU's CPU affinity; on a node whose cores are all one kind they are not faster cores."""
    node = next(n for n in site.nodes if not n.part_time)
    if not node.fast_cpus or not node.gpus:
        return []
    affinity = gpu_cpu_affinity(probes.run(["nvidia-smi", "topo", "-m"]).stdout or "")
    if not affinity:
        return ["fast_cpus is set but `nvidia-smi topo -m` gives no CPU affinity for the GPUs: leave fast_cpus out, or fix nvidia-smi"]
    wrong = {gpu: cpus for gpu, cpus in affinity.items() if set(site_config.cpu_ids(cpus)) != set(node.fast_cpu_ids)}
    return [f"fast_cpus = {node.fast_cpus!r} is not the cores of the GPUs' NUMA node: " + ", ".join(f"{g} is on {c}" for g, c in wrong.items())
            + " (`nvidia-smi topo -m`); set fast_cpus to those cores"] if wrong else []


def _runtime_problems(site: Site, probes: Probes) -> list[str]:
    runtime = site.user.container_runtime.value
    if probes.which(runtime) is None:
        return [(f"no {runtime} on this machine: slurm is built and the accounting database runs in a rootless container; "
                 f"an admin installs {runtime}, or build elsewhere")]
    done = probes.run([runtime, "--version"])
    version = _podman_version(done.stdout or "")
    if site.user.container_runtime is ContainerRuntime.PODMAN and (version is None or version < QUADLET_MIN):
        return [(f"podman {'.'.join(map(str, version)) if version else '(version unreadable)'} has no quadlet generator; "
                 f"the database unit needs podman {'.'.join(map(str, QUADLET_MIN))} or newer")]
    return []


def _subid_problems(me: layouts.Account, probes: Probes) -> list[str]:
    """Rootless podman maps the database image's user (uid 999) into a subordinate range of the account: without one in
    /etc/subuid and /etc/subgid (or the account's own directory service, `getsubids`) the database container cannot start."""
    missing = []
    for path in (SUBUID, SUBGID):
        listed = (probes.read_text(path) or "").splitlines()
        if any(line.split(":", 1)[0] in (me.name, str(me.uid)) for line in listed):
            continue
        if probes.run(["getsubids", *(["-g"] if path == SUBGID else []), me.name]).returncode == 0:
            continue
        missing.append(path.name)
    if not missing:
        return []
    return [(f"{me.name} has no subordinate {' or '.join(missing)} range: rootless podman cannot map the database image's users; an "
             "admin gives it 65536 ids that overlap no line of /etc/subuid or /etc/subgid: "
             "`S=$(awk -F: '{e=$2+$3} e>m{m=e} END{print m}' /etc/subuid /etc/subgid)` prints the first free id S, then "
             f"`usermod --add-subuids $S-$((S+65535)) --add-subgids $S-$((S+65535)) {me.name}` (checked in /etc/subuid and "
             "/etc/subgid, then `getsubids`)")]


def _group_problems(site: Site, probes: Probes) -> list[str]:
    """The urgent partition's AllowGroups is the site's admin group: a group that does not exist refuses `urgent.py` for everyone."""
    if probes.run(["getent", "group", site.admin_group]).returncode != 0:
        return [(f"admin_group = {site.admin_group!r} is not a group on this machine (`getent group {site.admin_group}`): the urgent "
                 "partition would admit no one; set admin_group in the site file to the account's own group (`id -gn`)")]
    return []


CLUSTER_NAME_FILE = "clustername"  # slurmctld's own file in StateSaveLocation: `ClusterName|number` of the slurm that ran (a fact of slurm)


def _cluster_problems(site: Site, layout: Layout, probes: Probes) -> list[str]:
    """slurmctld refuses to start when its ClusterName differs from the one saved in its state folder (an earlier slurm of this
    account, by hand or by an older site file): refuse before the build, naming the name to use."""
    saved = (probes.read_text(layout.state_save / CLUSTER_NAME_FILE) or "").strip().partition("|")[0]
    if not saved or saved == site.cluster_name:
        return []
    return [(f"{layout.state_save} holds a slurm that ran as cluster {saved!r}, but the site file's cluster is {site.cluster_name!r} "
             f"(slurmctld would refuse to start): add `cluster_name = {saved!r}` at the top level of the site file (above the first "
             "table, beside `name`) to keep that slurm's accounting history, or choose another `[user] root` for a new one")]


def _port_problems(site: Site, layout: Layout, probes: Probes) -> list[str]:
    user = site.user
    ports = {"slurmctld": (user.ctld_port, "slurmctld.service"), "slurmd": (user.slurmd_port, "slurmd.service"),
             "slurmdbd": (user.dbd_port, "slurmdbd.service"), "the accounting database": (user.db_port, f"{layouts.DB_UNIT}.service")}
    out = []
    for what, (port, unit) in ports.items():
        ours = probes.run([*layout.systemctl, "is-active", unit]).returncode == 0  # a re-apply meets its own daemon
        if not ours and not probes.port_free(port):
            out.append(f"port {port} ({what}) is in use by another process; choose another in [user] of the site file")
    return out


def _folder_problems(layout: Layout, probes: Probes) -> list[str]:
    out = []
    for folder in (layout.root, layout.unit_dir, layout.container_unit_dir, layout.shell_env_file.parent):
        anchor = next(p for p in (folder, *folder.parents) if probes.exists(p))
        if not probes.writable(anchor):
            out.append(f"cannot create {folder}: {anchor} is not writable by this account")
    return out


# -- apply ---------------------------------------------------------------------------------------------------------------

def _report(problems: Iterable[str], prefix: str = "REFUSED") -> None:
    for problem in problems:
        print(f"{prefix}: {problem}", file=sys.stderr)


def make_secrets(layout: Layout, token: Callable[[int], str] = secrets.token_urlsafe) -> str:
    """Create the credential key and the database password if they do not exist (mode 600, never rewritten); return the password."""
    etc = layout.etc
    etc.mkdir(parents=True, exist_ok=True)
    key, password = layout.secrets[layouts.SLURM_KEY], layout.secrets[layouts.DB_PASS]
    if not key.exists():
        _write_secret(key, os.urandom(KEY_BYTES))
    if not password.exists():
        _write_secret(password, re.sub(r"[^A-Za-z0-9]", "", token(48))[:PASSWORD_CHARS].encode())
    return password.read_text()


def _write_secret(path: Path, data: bytes) -> None:
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, SECRET_MODE)
    with os.fdopen(fd, "wb") as handle:
        handle.write(data)


def start_commands(layout: Layout) -> list[list[str]]:
    """The units in dependency order: database, then the credential socket, accounting, controller and node daemon."""
    systemctl = list(layout.systemctl)
    return [[*systemctl, "daemon-reload"], [*systemctl, "restart", f"{layouts.DB_UNIT}.service"],
            *([*systemctl, "enable", u] for u in layouts.UNITS), *([*systemctl, "restart", u] for u in layouts.UNITS)]


SMOKE_FOLDER = "smoke"  # under the log folder: each smoke job's output, read back to see which card it got
SMOKE_SETTLE_S = 30  # how long the smoke waits for the one-GPU jobs to fill the node's GPUs, polling every POLL_S
_CARD_LINE = re.compile(r"CUDA_VISIBLE_DEVICES=(\S*)")


def smoke_script_argv(layout: Layout, gpus: int) -> list[list[str]]:
    """The jobs the smoke test submits: one more than the node has GPUs, each asking for one, printing and sleeping only; the
    output of each lands in the log folder (`%j` is the job id)."""
    out = str(layout.log / SMOKE_FOLDER / "%j.out")
    return [[str(layout.bin / "sbatch"), "--parsable", "--gres=gpu:1", "-c", "1", "--mem=1G", "-t", "2", "-J", f"smoke{i}", "-o", out,
             "--wrap", 'echo "$(hostname) CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"; sleep 20'] for i in range(gpus + 1)]


def _wait_until(condition: Callable[[], bool], limit_s: int, sleep: Callable[[float], None]) -> bool:
    """Ask `condition` every POLL_S seconds until it holds or `limit_s` has passed; whether it held."""
    for _ in range(max(limit_s // POLL_S, 0) + 1):
        if condition():
            return True
        sleep(POLL_S)
    return False


def smoke(site: Site, layout: Layout, run: Run, sleep: Callable[[float], None] = time.sleep,
          read_text: Callable[[Path], str] = lambda p: p.read_text(errors="replace")) -> list[str]:
    """Minutes-long check of the running slurm, `smoke.sh` as code: the node is idle; a step runs; with G GPUs, G+1 one-GPU
    jobs are submitted and exactly G run while one waits, each of the G in its own CUDA_VISIBLE_DEVICES (read back from the job
    outputs); accounting records them. Returns every failure."""
    gpus = sum(len(n.gpus) for n in site.nodes)
    if not gpus:
        return ["the node has no GPUs in the site file: the smoke test submits one-GPU jobs"]
    if not _wait_until(lambda: "idle" in (run([str(layout.bin / "sinfo"), "-h", "-o", "%T"]).stdout or "").split(), WAIT_S, sleep):
        return [(f"the node is not idle {WAIT_S} s after slurmd started (`sinfo -h -o %T`): it has not registered with slurmctld "
                 f"(see {layout.log}/slurmd.log), or it is drained (`sinfo -h -o '%T %E'` prints the reason; a drained node starts no "
                 "job, so for the test run `scontrol update nodename=NODE state=resume` and drain it again afterwards)")]
    failures: list[str] = []
    if run([str(layout.bin / "srun"), "-N1", "-n1", "-t", "1", "hostname"]).returncode != 0:
        failures.append("srun -N1 -n1 hostname failed")
    (layout.log / SMOKE_FOLDER).mkdir(parents=True, exist_ok=True)
    ids = [(run(argv).stdout or "").strip().split(";")[0] for argv in smoke_script_argv(layout, gpus)]
    states: list[str] = []

    def filled() -> bool:
        states[:] = (run([str(layout.bin / "squeue"), "-h", "-o", "%T", "-j", ",".join(ids)]).stdout or "").split()
        return states.count("RUNNING") == gpus

    filled_up = _wait_until(filled, SMOKE_SETTLE_S, sleep)
    if not filled_up or states.count("PENDING") != 1:
        failures.append(f"expected {gpus} running and 1 pending, saw {states.count('RUNNING')} and {states.count('PENDING')}")
    for _ in range(40):
        if not (run([str(layout.bin / "squeue"), "-h", "-j", ",".join(ids)]).stdout or "").strip():
            break
        sleep(3)
    done = (run([str(layout.bin / "sacct"), "-X", "-n", "-j", ",".join(ids), "-o", "State,AllocTRES%60"]).stdout or "").splitlines()
    if sum("COMPLETED" in line for line in done) != gpus + 1:
        failures.append(f"sacct lists {sum('COMPLETED' in line for line in done)} COMPLETED of {gpus + 1} jobs")
    if not all("gres/gpu=1" in line for line in done) or not done:
        failures.append("sacct does not record gres/gpu=1 for every job (AccountingStorageTRES=gres/gpu)")
    failures += _card_failures(layout, ids, gpus, read_text)
    return failures


def _card_failures(layout: Layout, ids: list[str], gpus: int, read_text: Callable[[Path], str]) -> list[str]:
    """The G jobs that ran together each need their own card: the G+1 outputs name exactly G different CUDA_VISIBLE_DEVICES."""
    cards = []
    for job in ids:
        path = layout.log / SMOKE_FOLDER / f"{job}.out"
        try:
            found = _CARD_LINE.search(read_text(path))
        except OSError:
            return [f"the smoke job's output {path} cannot be read: the jobs did not run where slurmd writes their output"]
        cards.append(found[1] if found else "")
    if "" in cards:
        return [f"{cards.count('')} smoke job(s) printed no CUDA_VISIBLE_DEVICES: slurm gave them no GPU number"]
    if len(set(cards)) != gpus:
        return [(f"the {gpus + 1} one-GPU jobs saw {len(set(cards))} different CUDA_VISIBLE_DEVICES ({', '.join(cards)}), not {gpus}: "
                 "jobs were given the same card")]
    return []


def client_environment(layout: Layout) -> None:
    """Put this slurm's commands and credential socket in the installer's own environment, so the `sacctmgr` calls the
    shared accounting code makes reach it (a one-shot command line: nothing else runs in this process afterwards)."""
    os.environ.update(layout.client_env())
    os.environ["PATH"] = f"{layout.bin}{os.pathsep}{os.environ.get('PATH', '')}"


def apply(site: Site, write_files: Callable[[dict[str, render.FileSpec]], None], *, run: Run | None = None,
          probes: Probes | None = None, account: layouts.Account | None = None, sleep: Callable[[float], None] = time.sleep,
          extra: dict[str, str] | None = None, smoke_after: bool = False) -> int:
    """Install, start and (with `smoke_after`) test the user-space slurm; refuse listing every failure found.

    `write_files` is the installer's own file writer (install.write_files), so modes and secrets are handled once."""
    run = run or components.run
    running = account or layouts.Account.current()
    layout = layouts.layout_for(site, running)
    texts = conf_texts(site, extra)
    problems = preflight(site, layout, probes or Probes(run=run), running, texts[2])
    if problems:
        _report(problems)
        return 1
    password = make_secrets(layout)
    try:
        user_build.build(site, layout, texts[:2], run, jobs=site.user.build_jobs or (os.cpu_count() or 1))
    except user_build.UserBuildRefused as refused:
        _report(refused.problems)
        return 1
    rendered = files(site, extra, db_password=password)
    for folder in (layout.db_data, layout.state_save, layout.spool, layout.log, layout.run):
        folder.mkdir(parents=True, exist_ok=True)
    write_files(rendered)
    client_environment(layout)
    if failed := _start(site, layout, run, sleep):
        _report([failed], prefix="ERROR")
        return 1
    print(f"installed {len(rendered)} file(s); units started. Add `source {layout.shell_env_file}` to your shell startup "
          "(a file in ~/.bashrc.d is read by the usual .bashrc).")
    if smoke_after:
        if failures := smoke(site, layout, run, sleep):
            _report(failures, prefix="SMOKE FAIL")
            return 1
        print("SMOKE OK")
    return 0


def _start(site: Site, layout: Layout, run: Run, sleep: Callable[[float], None]) -> str:
    """Start the units in order, giving accounting its records between slurmdbd and slurmctld; "" or the first failure."""
    database = [*layout.systemctl, "restart", f"{layouts.DB_UNIT}.service"]
    controller = [*layout.systemctl, "restart", "slurmctld"]
    # the first start would otherwise pull the image inside systemd's 90 s start limit for the unit
    # pulled only when missing, so a re-apply works with the registry out of reach and the image already local
    exists = [site.user.container_runtime.value, "image", "exists", site.user.db_image]
    pull = [site.user.container_runtime.value, "pull", site.user.db_image]
    if run(exists).returncode != 0 and (done := run(pull)).returncode != 0:
        return f"FAILED ({done.returncode}): {' '.join(pull)}\n{(done.stderr or '').strip()}"
    for argv in start_commands(layout):
        if argv == controller:
            components.wait_for_accounting(sleep=sleep, limit_s=WAIT_S, every_s=POLL_S)
            for add in components.accounting_adds(site, layout.slurm_user):
                if (done := run(add)).returncode != 0:
                    return f"FAILED ({done.returncode}): {' '.join(add)}\n{(done.stderr or '').strip()}"
        if (done := run(argv)).returncode != 0:
            return f"FAILED ({done.returncode}): {' '.join(argv)}\n{(done.stderr or '').strip()}"
        if argv == database:
            sleep(POLL_S)
    return ""


# -- the inventory of what is installed: this host, and a job image ----------------------------------------------------

def _plugins(site: Site, extra: dict[str, str] | None = None) -> list[str]:
    return build_deps.required_plugin_files(*conf_texts(site, extra)[:2])


def host_inventory(site: Site, layout: Layout, run: Run | None = None, extra: dict[str, str] | None = None) -> list[str]:
    """Every file of the installed slurm that is missing, unreadable or lacks a library on this host (item 0b), together."""
    run = run or components.run
    plugins = _plugins(site, extra)
    ldd = user_build._host_ldd(run)
    return [*build_deps.build_problems(layout.prefix, plugins, Path.exists),
            *build_deps.host_problems(layout.prefix, plugins, ldd, Path.exists)]


#: Run in the job image: for each file its ldd status and everything ldd printed, so an unreadable file is seen (never
#: dropped by filtering for `not found`: the first inventory of 10 Dec reported nothing because it could not read the files).
IMAGE_SCRIPT = 'for f in "$@"; do out=$(ldd "$f" 2>&1); printf "FILE %s %s\\n%s\\n" "$f" "$?" "$out"; done'


def parse_image_report(text: str) -> dict[str, tuple[int, str]]:
    report: dict[str, tuple[int, str]] = {}
    current = None
    for line in text.splitlines():
        if line.startswith("FILE "):
            _, path, status = line.rsplit(" ", 2)
            current = path
            report[current] = (int(status), "")
        elif current:
            report[current] = (report[current][0], report[current][1] + line + "\n")
    return report


def image_inventory(site: Site, layout: Layout, image: str, run: Run | None = None, extra: dict[str, str] | None = None) -> list[str]:
    """Every library any slurm file lacks inside `image` when a job container calls slurm (the options of
    `Layout.container_slurm_options`), and every file the container could not inspect, together (item 0b, job image)."""
    run = run or components.run
    plugins = _plugins(site, extra)
    files_ = [str(p) for p in build_deps.host_files(layout.prefix, plugins) if p.exists()]
    runtime = site.user.container_runtime
    done = run([runtime.value, "run", "--rm", "--label", "lifecycle=ephemeral", *layout.container_slurm_options(runtime), image,
                "sh", "-c", IMAGE_SCRIPT, "sh", *files_])
    if done.returncode != 0:
        return [f"the container could not run in {image}: {(done.stderr or done.stdout or '').strip()[-300:]}"]
    report = parse_image_report(done.stdout or "")
    where = f"the image {image}"
    problems = [f"{path} was not inspected in {where}" for path in files_ if path not in report]
    for path, (status, text) in report.items():
        problems += build_deps.ldd_problems(Path(path), status, text, where)
    return problems
