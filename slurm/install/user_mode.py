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

import components
import layouts
import render
import user_build
from site_config import ContainerRuntime, UserAuth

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
#: Site-file tables that need a component user mode does not install, with what each is.
NOT_IN_USER_MODE = ("lease", "self_update", "slurm_release", "health_check")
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
    read_text: Callable[[Path], str | None] = lambda p: p.read_text() if p.exists() else None


def _bind_free(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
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


def unit_files(layout: Layout) -> dict[str, str]:
    """The four daemons' user units, by file name. sackd serves the credential socket from systemd's RuntimeDirectory (the
    only daemon that honours RUNTIME_DIRECTORY, src/plugins/auth/slurm/sack.c) and must not reconfigure itself away."""
    db = f"{layouts.DB_UNIT}.service"
    return {
        "sackd.service": _unit(layout, "sackd", "Slurm credential kiosk for local clients (user space)", "-D", (),
                               f"RuntimeDirectory={layouts.SACK_FOLDER}\nEnvironment=SACKD_DISABLE_RECONFIG=1\n"),
        "slurmdbd.service": _unit(layout, "slurmdbd", "Slurm accounting daemon (user space)", "-D -s", (db, "sackd.service")),
        "slurmctld.service": _unit(layout, "slurmctld", "Slurm controller (user space)", "-D -s", ("slurmdbd.service",)),
        "slurmd.service": _unit(layout, "slurmd", "Slurm node daemon (user space)", "-D -s", ("slurmctld.service",)),
    }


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
        str(etc / render.JOB_CONTAINERS_EPILOG_NAME): _spec(render.job_containers_epilog(), render.EXEC_MODE, me),
        str(layout.secrets[layouts.MARIADB_ENV]): _spec(f"MARIADB_PASSWORD={password}\n", SECRET_MODE, me),
        str(layout.shell_env_file): _spec(render.template("slurm/user", "shell.sh").substitute(
            root=layout.root, bin=layout.bin, sack_socket=layout.sack_socket, man=layout.prefix / "share/man",
            site_copy=etc / layouts.SITE_COPY), render.FILE_MODE, me),
    }
    for name, text in unit_files(layout).items():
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
    gaps = [f"[[nodes]] {n.name}: {why}" for n in site.nodes for why in (
        ("part_time (another person's machine needs root to open and close it)",) if n.part_time else ()) +
        (("fast_cpus (the core layout file is a system drop-in and needs hwloc)",) if n.fast_cpus else ())]
    gaps += [f"[{table}]" for table in NOT_IN_USER_MODE if getattr(site, table)]
    gaps += [f"[{name}] mode = {getattr(site, name).mode.value!r}" for name in ("metrics", "portal")
             if getattr(site, name).mode.value != "off"]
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
    out += _runtime_problems(site, probes)
    out += _port_problems(site, layout, probes)
    out += _folder_problems(layout, probes)
    needed = cgroup_controllers_needed(cgroup_conf)
    given = set((probes.read_text(Path(DELEGATED.format(uid=me.uid))) or "").split())
    if needed - given:
        out.append(f"the settings use cgroup controller(s) {', '.join(sorted(needed - given))}, but systemd delegates only "
                   f"{', '.join(sorted(given)) or 'none (the file is unreadable)'} to {me.name}")
    out += [f"GPU device {g.device} (node {node.name}) does not exist on this machine" for g in node.gpus
            if not probes.exists(Path(g.device))]
    if (jobs := (probes.run(["squeue", "-h", "-t", "RUNNING,SUSPENDED,COMPLETING"]).stdout or "").strip()):
        out.append(f"slurm has {len(jobs.splitlines())} running job(s); restarting its daemons would kill or requeue them")
    return out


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


def smoke_script_argv(layout: Layout, gpus: int) -> list[list[str]]:
    """The jobs the smoke test submits: one more than the node has GPUs, each asking for one, printing and sleeping only."""
    return [[str(layout.bin / "sbatch"), "--parsable", "--gres=gpu:1", "-c", "1", "--mem=1G", "-t", "2", f"-J smoke{i}",
             "--wrap", 'echo "$(hostname) CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"; sleep 20'] for i in range(gpus + 1)]


def smoke(site: Site, layout: Layout, run: Run, sleep: Callable[[float], None] = time.sleep) -> list[str]:
    """Minutes-long check of the running slurm, `smoke.sh` as code: a step runs; with G GPUs, G+1 one-GPU jobs are submitted
    and exactly G run while one waits, each in its own CUDA_VISIBLE_DEVICES; accounting records them. Returns every failure."""
    gpus = sum(len(n.gpus) for n in site.nodes)
    if not gpus:
        return ["the node has no GPUs in the site file: the smoke test submits one-GPU jobs"]
    failures: list[str] = []
    if run([str(layout.bin / "srun"), "-N1", "-n1", "-t", "1", "hostname"]).returncode != 0:
        failures.append("srun -N1 -n1 hostname failed")
    ids = [(run(argv).stdout or "").strip().split(";")[0] for argv in smoke_script_argv(layout, gpus)]
    sleep(6)
    listed = run([str(layout.bin / "squeue"), "-h", "-o", "%T", "-j", ",".join(ids)]).stdout or ""
    states = listed.split()
    if states.count("RUNNING") != gpus or states.count("PENDING") != 1:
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
    return failures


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
    if smoke_after and (failures := smoke(site, layout, run, sleep)):
        _report(failures, prefix="SMOKE FAIL")
        return 1
    return 0


def _start(site: Site, layout: Layout, run: Run, sleep: Callable[[float], None]) -> str:
    """Start the units in order, giving accounting its records between slurmdbd and slurmctld; "" or the first failure."""
    database = [*layout.systemctl, "restart", f"{layouts.DB_UNIT}.service"]
    controller = [*layout.systemctl, "restart", "slurmctld"]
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
