"""Where a slurm install puts things, and the slurm.conf settings that follow from who installs it.

`layout_for(site)` is the one place that maps the site's install mode to a frozen `Layout`: every path, the service
manager's command, the unit folder, the owner of the files, and the values of the placeholders in `templates/slurm/`
that differ between a root install and an account without admin rights. Components, the renderer and the checks read the
layout; none of them branches on the mode.

Import as `import layouts` with `slurm/install/` on sys.path. `render.py` imports it inside a function only, because the
agent installs a copy of render.py on its own (`components/agent.py`), where this module is not.
"""

from __future__ import annotations

import os
import pwd
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from site_config import ContainerRuntime, InstallMode

if TYPE_CHECKING:
    from site_config import Site

#: Slurm's own account for a root install (Debian's and SchedMD's packages create it); a user-mode install runs as the account.
SYSTEM_SLURM_USER = "slurm"
#: The runtime folder systemd makes for a logged-in or lingering account: `man 5 pam_systemd`, $XDG_RUNTIME_DIR.
RUNTIME_ROOT = Path("/run/user")
#: The credential socket's name inside the runtime folder (slurm's sack.c names it `sack.socket`).
SACK_SOCKET = "sack.socket"
#: sackd's `RuntimeDirectory=slurm` folder, which systemd creates under RUNTIME_ROOT/<uid>/ (units/sackd.service).
SACK_FOLDER = "slurm"
#: Files a user-mode install creates; their names are part of the install, not a setting.
SLURM_KEY, DB_PASS, MARIADB_ENV, SITE_COPY = "slurm.key", "db.pass", "mariadb.env", "site.toml"
DB_UNIT = "gpujobs-mariadb"
UNITS = ("sackd", "slurmdbd", "slurmctld", "slurmd")  # in start order after the database

#: The process-tracking lines of a root install: cgroups track processes and constrain cores, memory and devices.
SYSTEM_PROCESS_BLOCK = (
    "# Processes are tracked by cgroup (v2, autodetected); devices, cores and CPU-side memory are constrained (cgroup.conf).\n"
    "ProctrackType=proctrack/cgroup\nTaskPlugin=task/cgroup\nJobAcctGatherType=jobacct_gather/cgroup\n"
)
#: ... and of an account without admin rights: only memory and pids controllers are delegated to a user (systemd's
#: Delegate=, `man systemd.resource-control`), so slurm tracks processes by their parent and gives a job its GPUs through
#: CUDA_VISIBLE_DEVICES alone (cooperative: a job can see the other cards). task/affinity binds a job's processes to its cores
#: with sched_setaffinity on the account's own processes, which needs no privilege (no uid check in src/plugins/task/affinity;
#: sched_setaffinity(2): CAP_SYS_NICE is only for other users' processes), and is what makes the GPUs' cores (gres.conf Cores=) bind.
USER_PROCESS_BLOCK = (
    "# No cgroup delegation for cpu, cpuset or devices to this account: processes are tracked by their parent, a job's cores\n"
    "# are bound with sched_setaffinity (task/affinity), and its GPUs are given by CUDA_VISIBLE_DEVICES (cooperative, not enforced).\n"
    "ProctrackType=proctrack/linuxproc\nTaskPlugin=task/affinity\nJobAcctGatherType=jobacct_gather/linux\n"
)


@dataclass(frozen=True)
class Account:
    """Who a user-mode install runs as."""

    name: str
    uid: int
    home: Path

    @classmethod
    def current(cls) -> Account:
        entry = pwd.getpwuid(os.getuid())
        return cls(entry.pw_name, entry.pw_uid, Path(entry.pw_dir))


@dataclass(frozen=True)
class Layout:
    mode: InstallMode
    slurm_user: str  # SlurmUser (and, for an account, SlurmdUser)
    etc: Path  # slurm.conf's folder
    state_save: Path  # StateSaveLocation
    spool: Path  # SlurmdSpoolDir
    log: Path
    run: Path  # pid files
    unit_dir: Path  # where systemd reads the daemons' units
    systemctl: tuple[str, ...]  # the service manager's command
    # -- user mode only; None / empty for a root install
    account: Account | None = None
    root: Path | None = None
    prefix: Path | None = None  # slurm's install prefix: <root>/<version>
    deps: Path | None = None  # libraries the host lacks, beside slurm (linked in by rpath)
    src: Path | None = None  # the tarball and the build's own logs' parent
    sack_socket: Path | None = None
    container_unit_dir: Path | None = None  # podman's quadlet folder
    shell_env_file: Path | None = None
    db_data: Path | None = None
    runtime: ContainerRuntime | None = None

    @property
    def user_mode(self) -> bool:
        return self.mode is InstallMode.USER

    @property
    def bin(self) -> Path:
        return self._prefix() / "bin"

    @property
    def sbin(self) -> Path:
        return self._prefix() / "sbin"

    def _prefix(self) -> Path:
        if self.prefix is None:
            raise ValueError("a root install has no slurm prefix of its own: the distribution's packages put slurm under /usr")
        return self.prefix

    @property
    def secrets(self) -> dict[str, Path]:
        """The files a user-mode install generates (never rendered from the site file), by name."""
        return {name: self.etc / name for name in (SLURM_KEY, DB_PASS, MARIADB_ENV)}

    @property
    def runtime_folder(self) -> Path:
        """The folder holding the credential socket: systemd's RuntimeDirectory=slurm of sackd."""
        if self.sack_socket is None:
            raise ValueError("a root install has no credential socket folder: slurm's daemons use /run")
        return self.sack_socket.parent

    def client_env(self) -> dict[str, str]:
        """The environment a client of this slurm needs besides PATH: the credential socket, which clients read from
        SLURM_SACK_SOCKET (src/common/sack_api.c). A root install has none. Libraries are found through the binaries' rpath."""
        return {"SLURM_SACK_SOCKET": str(self.sack_socket)} if self.user_mode else {}

    def client_command(self, name: str) -> list[str]:
        """The argv prefix that runs this install's own slurm command `name` with the environment its clients need, independent
        of the caller's PATH and environment (an installer checks the slurm it is about to restart, not whichever is on PATH)."""
        env = [f"{key}={value}" for key, value in self.client_env().items()]
        return [*(["env", *env] if env else []), str(self.bin / name)]

    def container_slurm_options(self, runtime: ContainerRuntime) -> list[str]:
        """The `run` options of a container that calls this slurm's commands (the press's barrier runs squeue inside its image).
        Each was needed, measured on an enforcing-SELinux node with rootless podman (10 Dec): the host user by name, because
        slurm resolves SlurmUser by name (`--userns=keep-id`, else 'Invalid user for SlurmUser'); the host network; the prefix
        read-only (its libraries are found by rpath, LD_LIBRARY_PATH is set too); the credential socket folder and its variable;
        and SELinux separation off, because a confined container may not connect to the unconfined sackd's socket (relabelling
        the socket with :z was not enough). Docker has no keep-id: refused, not guessed."""
        if not self.user_mode:
            raise ValueError("only a user-mode install has credentials a container can reach through a socket folder")
        if runtime is not ContainerRuntime.PODMAN:
            raise ValueError("calling slurm from a container is proven with rootless podman only (--userns=keep-id); docker has no equivalent")
        return ["--userns=keep-id", "--network", "host", "--security-opt", "label=disable",
                "-v", f"{self.prefix}:{self.prefix}:ro", "-v", f"{self.deps}:{self.deps}:ro",
                "-v", f"{self.etc / 'slurm.conf'}:{self.etc / 'slurm.conf'}:ro", "-e", f"SLURM_CONF={self.etc / 'slurm.conf'}",
                "-v", f"{self.runtime_folder}:{self.runtime_folder}", "-e", f"SLURM_SACK_SOCKET={self.sack_socket}",
                "-e", f"LD_LIBRARY_PATH={self.deps}",
                # in front of the IMAGE's own PATH (podman 4.3.0 added --env-merge; the quadlet minimum is 4.4): an image that
                # keeps its python under /opt/conda/bin must still find it by name
                "--env-merge", f"PATH={self.bin}:${{PATH}}"]

    def files(self, site: Site, extra: dict[str, str]) -> dict:
        """Every file of the slurm component for `site`, by absolute path: the mode decides which renderer writes them, here and
        nowhere else (a root install's templates under /etc/slurm, or the account's own folders). The renderers import this
        module, so they are imported when asked."""
        if self.user_mode:
            import user_mode

            return user_mode.files(site, extra)
        import render

        return render.render(site, "slurm", extra=extra)

    def slurm_values(self, site: Site) -> dict[str, str]:
        """The placeholders of `templates/slurm/slurm.conf` that depend on the install mode."""
        values = {
            "slurm_user": self.slurm_user,
            "state_save": str(self.state_save),
            "spool_dir": str(self.spool),
            "run_dir": str(self.run),
            "log_dir": str(self.log),
        }
        cred_expire = f"cred_expire={site.requeue_delay_s}"
        if not self.user_mode:
            return {**values, "epilog_runs_as": "root", "epilog_runtime": ContainerRuntime.DOCKER.value,
                    "port_lines": "", "auth_lines": "AuthType=auth/munge\n", "slurmd_user_line": "",
                    "auth_info": cred_expire, "process_block": SYSTEM_PROCESS_BLOCK, "accounting_port_line": ""}
        user = site.user
        return {
            **values,
            "epilog_runs_as": self.slurm_user,
            "epilog_runtime": user.container_runtime.value,
            "port_lines": f"SlurmctldPort={user.ctld_port}\nSlurmdPort={user.slurmd_port}\n",
            # cred/slurm is served by auth_slurm.so (src/interfaces/cred.c); disable_sack: the daemons cannot create the
            # /run folders their own credential socket hard-codes (src/plugins/auth/slurm/sack.c), sackd serves it instead
            "auth_lines": "AuthType=auth/slurm\nCredType=cred/slurm\n",
            "slurmd_user_line": f"SlurmdUser={self.slurm_user}\n",
            "auth_info": f"disable_sack,{cred_expire}",
            "process_block": USER_PROCESS_BLOCK,
            "accounting_port_line": f"AccountingStoragePort={user.dbd_port}\n",
        }


def system_layout() -> Layout:
    return Layout(
        mode=InstallMode.SYSTEM, slurm_user=SYSTEM_SLURM_USER, etc=Path("/etc/slurm"), state_save=Path("/var/spool/slurmctld"),
        spool=Path("/var/spool/slurmd"), log=Path("/var/log/slurm"), run=Path("/run"),
        unit_dir=Path("/etc/systemd/system"), systemctl=("systemctl",),
    )


def user_layout(site: Site, account: Account) -> Layout:
    user = site.user
    root = Path(user.root) if user.root else account.home / "slurm"
    version = site.slurm_build[0] if site.slurm_build else ""
    return Layout(
        mode=InstallMode.USER, slurm_user=account.name, etc=root / "etc", state_save=root / "state", spool=root / "spool",
        log=root / "log", run=root / "run", unit_dir=account.home / ".config/systemd/user", systemctl=("systemctl", "--user"),
        account=account, root=root, prefix=root / version, deps=root / "deps", src=root / "src",
        sack_socket=RUNTIME_ROOT / str(account.uid) / SACK_FOLDER / SACK_SOCKET,
        container_unit_dir=account.home / ".config/containers/systemd",
        shell_env_file=Path(user.shell_env_file) if user.shell_env_file else account.home / ".bashrc.d/slurm.sh",
        db_data=root / "mariadb", runtime=user.container_runtime,
    )


def account_for(site: Site, current: Account | None = None) -> Account:
    """The account a user-mode install runs as: the site file's `[user]` values, the rest from whoever runs the installer."""
    me = current or Account.current()
    user = site.user
    return Account(user.account or me.name, user.uid or me.uid, Path(user.home) if user.home else me.home)


def layout_for(site: Site, account: Account | None = None) -> Layout:
    """The layout of `site`'s install mode; `account` is who a user-mode install runs as (default: the site file's own
    `[user]` values, completed from the process running the installer)."""
    if site.mode is InstallMode.SYSTEM:
        return system_layout()
    return user_layout(site, account_for(site, account))


