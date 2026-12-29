"""The site file: every difference between one machine and another, read once and typed.

The TOML layout maps one-to-one onto the dataclasses below (`[[nodes]]`, `[[nodes.gpus]]`, `[lease]`,
`[lease.services]`, `[remote.NAME]`, `[outside.NAME]`, `[slurm]`, `[metrics]`, `[portal]`, `[portal.auth_settings]`). Unknown keys are an error at every
table level, so a typo cannot silently fall back to a default. `site.example.toml` documents each field.
"""

from __future__ import annotations

import calendar
import grp
import ipaddress
import math
import os
import pwd
import re
import tomllib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, fields, replace
from datetime import date, datetime
from enum import IntEnum, StrEnum
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import levels
from access import KEYS as ACCESS_KEYS
from access import Access
from outside.provider import Refused

SITE_FILE = Path(os.environ.get("GPUJOBS_SITE", "/etc/gpujobs/site.toml"))
MB_PER_GB = 1000  # site-file sizes are decimal gigabytes
SLURM_MB_PER_GB = 1e9 / 2**20  # slurm's "MB" (`real_memory_mb`, MemSpecLimit) is 2^20 bytes: a decimal GB is 953.67 of them
#: Health-check thresholds in GB when a node names none, by `part_time`: (close below, push back below).
_DEFAULT_THRESHOLDS_GB = {False: (16, 10), True: (6, 2)}
_CPU_SPEC_LIST = re.compile(r"\d+(-\d+)?(,\d+(-\d+)?)*")
#: Core kinds on a node with `fast_cpus`: slurm is shown one socket per kind (D46), and CoresPerSocket is one number.
CORE_KINDS = 2
#: The resource that steers `cpu_fill` jobs to the fast cores (`fill_fast_cores`): slurm's stock `nic` GRES, the one with
#: a plugin and device files that touches neither the GPU nor accounting (container proof, 2026-12-17). A slurm fact.
FILL_GRES = "nic"
#: What each fill job asks for: one of the node's slots (`fill_slots`). Each slot is used up while its job holds it, paused
#: ones included (slurm suspends cores only); `no_consume` did not lift that for this resource (container run 4264).
FILL_GRES_REQUEST = f"{FILL_GRES}:1"
#: A user-mode port: unprivileged ports start here (ip(7): ports below 1024 need root); 65535 is the largest port.
MIN_USER_PORT = 1024
MAX_PORT = 65535


def cpu_ids(spec: str) -> list[int]:
    """CPU numbers from a slurm/taskset list such as "0-4,10-14", sorted (the inverse of `cores.cpu_list`)."""
    ids: set[int] = set()
    for part in spec.split(","):
        low, _, high = part.partition("-")
        ids.update(range(int(low), int(high or low) + 1))
    return sorted(ids)


class MetricsMode(StrEnum):
    LOCAL = "local"
    EXTERNAL = "external"
    OFF = "off"


class PortalMode(StrEnum):
    INSTALL = "install"
    EXISTING = "existing"
    OFF = "off"


class AuthMode(StrEnum):
    OIDC = "oidc"
    DEX_LDAP = "dex-ldap"
    DEX_LOCAL = "dex-local"
    PROXY = "proxy"  # no sign-in: a trusted reverse proxy vouches for every request (see portal.py)
    SSH = "ssh"  # no sign-in page: each person's own ssh forward to the relay names them (D19, see portal.py)

    @property
    def signs_in(self) -> bool:
        """People sign in on a page and hold a session they can end; in the other modes something in front of the portal
        vouches for every request."""
        return self not in (AuthMode.PROXY, AuthMode.SSH)


#: Request headers the portal's Apache sets for the jobs page (components/portal.py), never taken from the browser: how
#: this person signed in, and the GitHub login a person signed in by password could use instead (D63).
SIGN_IN_HEADER = "X-Gpujobs-Sign-In"
GITHUB_OFFER_HEADER = "X-Gpujobs-Github-Offer"


class Policy(StrEnum):
    """One closed set for every off/recommend/enforce site field (`cpus_from_history`, `memory_from_size`, `sharing_from_history`, `require_check`)."""

    OFF = "off"  # do nothing: no query, no line
    RECOMMEND = "recommend"  # print what it would do; act as before
    ENFORCE = "enforce"  # do it (or refuse)


class SayWhere(StrEnum):
    """What a site does about a job that names neither its results folder, so that it may run elsewhere, nor that it stays (`say_where`), mildest first."""

    OFF = "off"  # nothing
    RECOMMEND = "recommend"  # tell it so, and queue it
    WAITING = "waiting"  # refuse a job with a GPU that would wait here; tell every other
    ENFORCE = "enforce"  # refuse it


class InstallMode(StrEnum):
    """Who installs the job layer and where it lives: `system` is the root install under /etc, /var and systemd; `user` is
    an account without admin rights, everything under its own folders and systemd user units (README, "Installing without
    admin rights")."""

    SYSTEM = "system"
    USER = "user"


class ContainerRuntime(StrEnum):
    """The rootless container runtime a user-mode install builds slurm in and runs its accounting database with."""

    PODMAN = "podman"
    DOCKER = "docker"


class UserAuth(StrEnum):
    """`[user] auth`: slurm's own credentials need no daemon. munge needs a root-owned socket, so it is only here to be
    refused by name when a site asks for it."""

    SLURM = "slurm"
    MUNGE = "munge"


@dataclass(frozen=True)
class UserMode:
    """`[user]`: the settings of a `mode = "user"` install. Each default is the value proven by hand on gpu-node-1
    (10 Dec 2026). Account, uid and home name whoever runs the installer when left out; a site file states them to be
    rendered on another machine."""

    account: str = ""  # the account slurm and its database run as; "" = the account running the installer
    uid: int = 0  # its numeric id (the runtime folder is /run/user/<uid>); 0 = the running account's
    home: str = ""  # its home folder; "" = the running account's
    root: str = ""  # one folder holding slurm's prefix, settings, state, spool and logs; "" = <home>/slurm
    ctld_port: int = 16817  # off slurm's own 6817-6819 so a system slurm installed later does not clash
    slurmd_port: int = 16818
    dbd_port: int = 16819
    db_port: int = 13306  # the accounting database's published port, on 127.0.0.1 only
    container_runtime: ContainerRuntime = ContainerRuntime.PODMAN
    shell_env_file: str = ""  # sourced by the account's shell to find slurm; "" = <home>/.bashrc.d/slurm.sh
    auth: UserAuth = UserAuth.SLURM
    build_image: str = "docker.io/library/almalinux:9"  # the container slurm is compiled in: the host's own OS family
    db_image: str = "docker.io/library/mariadb:11"
    # slurm's accounting guide (doc/html/accounting.shtml): buffer pool at least 4 GiB, log file 25% of it, lock wait 900 s
    db_buffer_pool: str = "4G"
    db_log_file: str = "1G"
    db_lock_wait_s: int = 900
    bundle_libraries: tuple[str, ...] = ()  # more library files (globs) to copy beside slurm; the ones slurm needs are derived
    build_jobs: int = 0  # `make -j`; 0 = the machine's core count


SHARDS_FROM_CORES = "cores"  # `shards = "cores"`: one shard per core the node holds for the card
MAX_SHARDS = 1024  # slurm gres.conf(5): a shard Count is limited in size (currently 1024)

#: The unit of `hold_max_gb` and `piece_max_gb`: services bill decimal gigabytes.
GB = 10**9
#: The most one upload request takes, as R2 and S3 state it (5 GiB).
ONE_REQUEST_MAX = 5 * 2**30
#: The longest a signed link may be valid (Signature Version 4, query parameters).
LINK_MAX_S = 604_800


class SiteError(Exception):
    """The site file is missing or wrong; the message says what to do."""


@dataclass(frozen=True)
class Gpu:
    index: int
    uuid: str
    device: str  # e.g. "/dev/nvidia0"
    type: str
    shards: int = 0  # slices of the card slurm may give to different jobs at once (gres/shard); 0: the card is one token


@dataclass(frozen=True)
class Node:
    name: str
    cpus: int
    real_memory_mb: int
    gpus: tuple[Gpu, ...]
    cores_per_gpu: int | None = None  # held for GPU jobs; CPU-only jobs never use them (slurm's RestrictedCoresPerGPU)
    part_time: bool = False  # someone's own machine, lent to the cluster when idle; the health check opens and closes it
    address: str | None = None  # slurm NodeAddr: where the controller reaches a part-time node (required with part_time)
    keep_cpus: str | None = None  # CpuSpecList: OS CPUs slurm never hands to jobs on a part-time node, e.g. "0-11"
    jobs_memory_gb: float | None = None  # memory jobs may use; MemSpecLimit is the real memory less this (full node: measured,
    # `status.py --reserve`)
    mains_only: bool | None = None  # health check: close on battery; None = decided at run time (true with a battery)
    close_below_gb: float | None = None  # health check: close the node below this much free memory
    push_back_below_gb: float | None = None  # health check: requeue a resume job below this much free memory
    cores_per_socket: int | None = None  # CoresPerSocket as `slurmd -C` prints it, when that is not `cpus` (hybrid Intel CPUs); None: cpus
    default_jobs: bool = True  # part-time: false keeps the node opt-in (`submit.py --anywhere`); true lets portable jobs go there unasked
    fast_cpus: str | None = None  # GPU node with two equal core kinds: OS CPUs of the fast kind, e.g. "5-9,15-19" (D46)
    access: Access = Access()  # who may use it, and from which projects (`access.py`)

    @property
    def gpu_cores(self) -> int:
        """Cores held for GPU jobs on this node: 0 when `cores_per_gpu` is unset."""
        return (self.cores_per_gpu or 0) * len(self.gpus)

    @property
    def shards(self) -> int:
        """Shards of all this node's cards together (slurm's `gres/shard` count for the node); 0: no card is shared."""
        return sum(gpu.shards for gpu in self.gpus)

    @property
    def close_below_mb(self) -> int:
        gb = self.close_below_gb if self.close_below_gb is not None else _DEFAULT_THRESHOLDS_GB[self.part_time][0]
        return round(gb * MB_PER_GB)

    @property
    def push_back_below_mb(self) -> int:
        gb = self.push_back_below_gb if self.push_back_below_gb is not None else _DEFAULT_THRESHOLDS_GB[self.part_time][1]
        return round(gb * MB_PER_GB)

    @property
    def mem_spec_limit_mb(self) -> int | None:
        """MemSpecLimit: memory slurm keeps from jobs; None unless `jobs_memory_gb` is set."""
        if self.jobs_memory_gb is None:
            return None
        return self.real_memory_mb - round(self.jobs_memory_gb * SLURM_MB_PER_GB)

    @property
    def cores_lent(self) -> int:
        """Cores slurm hands to jobs: its abstract cores (`cores_per_socket`, else `cpus`) less the ids in `keep_cpus`."""
        return (self.cores_per_socket or self.cpus) - (len(cpu_ids(self.keep_cpus)) if self.keep_cpus else 0)

    @property
    def sockets(self) -> tuple[int, int]:
        """(sockets, cores per socket) as slurmd sees the node: one socket per core kind with `fast_cpus`, whose layout
        file shows the kinds as packages (D46), else one socket of `cores_per_socket` or `cpus`."""
        if self.fast_cpus:
            return CORE_KINDS, self.cpus // CORE_KINDS
        return 1, self.cores_per_socket or self.cpus

    @property
    def fast_cpu_ids(self) -> list[int]:
        """The OS CPUs of the fast kind (`fast_cpus`); empty when unset."""
        return cpu_ids(self.fast_cpus) if self.fast_cpus else []

    @property
    def fast_cores(self) -> int:
        """Cores of the fast kind: the most a GPU job may ask for and still be held to them (D46); 0 when unset."""
        return len(self.fast_cpu_ids)

    @property
    def fast_socket(self) -> int:
        """The socket slurm numbers the fast kind under the layout file: hwloc orders packages by their lowest CPU."""
        slow = [cpu for cpu in range(self.cpus) if cpu not in self.fast_cpu_ids]
        return 0 if self.fast_cpu_ids and min(self.fast_cpu_ids) < min(slow) else 1

    @property
    def fast_socket_cores(self) -> str:
        """Slurm's own (abstract) numbers of the fast socket's cores, as gres.conf's `Cores=` wants them: "10-19"."""
        first = self.fast_socket * self.fast_cores
        return f"{first}-{first + self.fast_cores - 1}"

    @property
    def fill_slots(self) -> int:
        """Slots of the fill resource (`fill_fast_cores`): one per core jobs may hold for each job level, as a paused job
        keeps its slot and every core may hold one job paused at each level below the top plus one running. Deeper stacking
        (rare) makes a fill job wait for a slot, never lose work."""
        return self.cores_lent * len(levels.Level)

    @property
    def jobs_mb(self) -> int:
        """Memory slurm hands to jobs, in slurm MB: the real memory less `mem_spec_limit_mb`."""
        return self.real_memory_mb - (self.mem_spec_limit_mb or 0)


@dataclass(frozen=True)
class SelfUpdate:
    """`[self_update]`: each part-time machine installs the tools itself from `branch` of the public `repo`, checked
    every `every_s` seconds, so a pushed change reaches it with no one typing sudo there. Only what is on that branch
    is installed: nothing a local user writes can make root run it (the trust is the branch's own push rights)."""

    repo: str
    branch: str = "main"
    every_s: int = 1800  # Puppet's default run interval: one small request per check, an install only on a new commit


@dataclass(frozen=True)
class Maintenance:
    """`[maintenance]`: a restart slot run outside these tools (the site's own) writes `status_file`, a JSON status of
    the updates waiting for a restart, which the jobs page shows its admins; its buttons leave requests in
    `request_dir`, which that slot reads and decides on."""

    status_file: str
    request_dir: str


@dataclass(frozen=True)
class HealthCheck:
    """`[health_check]`: slurmd runs `node_check.py` on every node each `interval_s` seconds (slurm's HealthCheckInterval)."""

    interval_s: int
    reopen_after: int = 3  # consecutive passing runs before a node the check closed is reopened (D22)
    pushes_before_exclude: int = 2  # times a job is pushed off a node before it is barred from it (D22)


@dataclass(frozen=True)
class Lease:
    lease_dir: Path
    keeper_user: str
    python: Path
    services: dict[str, str]  # service name -> how it yields


@dataclass(frozen=True)
class Service:
    """The `service` partition (D20): background services' CPU stand-ins start at once by suspending `cpu` jobs."""

    cores: int  # per node, the partition's MaxCPUsPerNode
    group: str  # Unix group allowed to submit (slurm AllowGroups, with the admin group)


@dataclass(frozen=True)
class Metrics:
    mode: MetricsMode
    prometheus_url: str
    grafana_url: str
    grafana_port: int
    retention_days: int
    allow_from: tuple[str, ...] = ()  # networks that may reach Grafana and the exporters; empty = any


@dataclass(frozen=True)
class Portal:
    mode: PortalMode
    auth: AuthMode
    server_name: str
    tls_cert: Path | None
    tls_key: Path | None
    auth_settings: dict[str, str]
    session_days: int = 0  # how long one sign-in lasts, across browser restarts and reboots; 0 = OOD's 8 hours
    allow_from: tuple[str, ...] = ()  # networks that may reach the portal; empty = any


@dataclass(frozen=True)
class Storage:
    name: str
    endpoint: str
    bucket: str
    key_file: str
    region: str = "auto"
    hold_max_gb: float = 9.0
    writes_max: int = 100_000
    reads_max: int = 1_000_000
    keep_days: int = 1
    piece_max_gb: float = 1.0
    link_s: int = 3600

    def __post_init__(self) -> None:
        at = urlsplit(self.endpoint)
        local = at.scheme == "http" and at.hostname in ("127.0.0.1", "localhost")  # it never leaves this machine
        if not (at.scheme == "https" or local) or not at.netloc or at.path or at.query or "@" in at.netloc:
            raise Refused(f"storage {self.name}: `endpoint` is an https address without a path, not {self.endpoint!r}")
        if not 0 < self.piece_max_gb * GB <= min(ONE_REQUEST_MAX, self.hold_max_gb * GB):
            raise Refused(f"storage {self.name}: `piece_max_gb` is above 0, at most `hold_max_gb` and what one request takes (5 GiB)")
        if self.keep_days < 1 or not 1 <= self.link_s <= LINK_MAX_S:
            raise Refused(f"storage {self.name}: `keep_days` is at least 1, and `link_s` from 1 to {LINK_MAX_S}")


@dataclass(frozen=True)
class Remote:
    """Another site this one can send jobs to (`submit.py --site NAME`): its own slurm, reached over ssh."""

    host: str  # ssh destination (an ~/.ssh/config alias works)
    root: str  # folder there, relative to the login home or absolute; one subfolder per project holds its code and data
    submit_command: str = "gpujobs-submit"  # that site's own submit.py
    status_command: str = "gpujobs-status"
    data_root: str = ""  # absolute folder there for --data folders from outside the repo; empty: those are refused
    # Fetch-back (D52, `fetch_back.py`): a `submit_command` of "" makes this a remote it only fetches from.
    fetch_exclude: tuple[str, ...] = ()  # rsync patterns left out of every fetch from there
    fetch_keep_free_gb: float = 10.0  # a fetch waits rather than leave less than this free here
    fetch_wait_days: float = 7.0  # a record not fetched this long after it was written is given up
    fetch_retry_s: tuple[int, ...] = (60, 300, 900, 3600)  # pause after the 1st, 2nd, ... failure in a row; the last repeats
    fetch_lost_after_s: int = 3600  # a job id the accounting there has not known for this long is lost
    auth_expired_text: str = ""  # text in ssh's error when the login there has expired (a certificate); "" = never checked
    renew_hint: str = ""  # what to tell the user to run when it has
    status_timeout_s: float = 30.0  # how long a read of its queue may take (`submit.py` "Turing first"); then it counts as unreachable
    setup: str = ""  # a shell line run there before each of that site's own commands, for one whose tools are not on every shell's path
    link_max_mb: float = 0.0  # the most one submission may send there, or one fetched folder may bring home; 0 = no limit
    shared_account: bool = False  # several people log in there as one user: only jobs recorded here, of `my_projects` or in `my_folders` are ours
    my_projects: tuple[str, ...] = ()  # projects whose jobs there count as ours, whoever sent them
    my_folders: tuple[str, ...] = ()  # folders there: jobs that run in or below them count as ours, however they were sent
    access: Access = Access()  # who may use it, and from which projects (`access.py`)
    storage: str = ""  # a `[storage.NAME]`: what a job needs and writes crosses through it, not through `root`
    takes_reading: bool = False  # its `submit.py` knows `--expect` and `--reading` (`[reading]`); false: they are not sent
    guests: bool = False  # a project `projects` does not name may send a job without a GPU there, leaving nothing behind


#: `[remote.NAME]` texts that may be empty (an empty `submit_command` makes the remote fetch-only).
REMOTE_MAY_BE_EMPTY = frozenset({"submit_command", "data_root", "auth_expired_text", "renew_hint", "setup", "storage"})


#: Days in the longest month.
LONGEST_MONTH = 31


def guard_every_s(outside: Mapping[str, Outside]) -> int:
    """How often the leak guard passes: three times within the shortest time a machine may stay unwatched, at most once a minute."""
    return max(60, min((site.unwatched_s for site in outside.values()), default=Outside.unwatched_s) // 3)


class OutsideKind(StrEnum):
    """How an outside machine is driven: one class each in the `outside` package."""

    COLAB = "colab"  # Google Colab, over ssh through its own command line
    KAGGLE = "kaggle"  # Kaggle: a run is pushed whole and its files come back when it ends
    PULL = "pull"  # a machine that accepts no logins: its own worker fetches jobs and brings results
    CLUSTER = "cluster"  # a slurm cluster somebody else runs: plain batch jobs in its own queue
    SLURM = "slurm"  # another slurm, as one of the machines a job may run on (`outside/lenders.py` makes it of a [remote.NAME])

    @property
    def runs_alone(self) -> bool:
        """A run there is not watched (`Provider.goes_on_alone`): the job that drives it keeps a core here for minutes only."""
        return self is not OutsideKind.COLAB


class Runs(StrEnum):
    """What a job's code must support to use an accelerator."""

    CUDA = "cuda"
    TPU = "tpu"  # Google's
    MPS = "mps"  # Apple GPUs
    XPU = "xpu"  # Intel GPUs
    CPU = "cpu"

    @classmethod
    def _missing_(cls, value: object) -> Runs | None:
        """The word for TPUs in tables written before 27 December 2026, when it named a compiler."""
        return cls.TPU if value == "xla" else None


@dataclass(frozen=True)
class Accelerator:
    """One kind of machine an outside site offers (`[[outside.NAME.accelerators]]`)."""

    name: str  # as the service names it, and as `--accel` does
    runs: Runs
    cores: int
    ram_gb: float
    memory_gb: float = 0.0  # the accelerator's own memory; 0 = none, or shared with `ram_gb`
    count: int = 1  # accelerators in the machine, each with that memory
    rate: float = 0.0  # of the service's unit an hour, until the account book has measured it; 0 = costs nothing (only without `spend_required`)
    check: str = ""  # a shell line that must succeed there before the job's command: that it is the machine asked for
    options: tuple[str, ...] = ()  # on a cluster: further words for the `sbatch` of a job of this kind, such as its partition


#: On somebody else's cluster a run is looked at no more often than this: centres forbid it.
CLUSTER_POLL_LEAST_S = 60
#: What a cluster's table means where it says nothing, if not what any other `Outside` does: its own queue sorts out many jobs at once.
CLUSTER_DEFAULTS = {"poll_every_s": 120, "max_open": 10}


@dataclass(frozen=True)
class Cluster:
    """`[outside.NAME.cluster]`: how a slurm cluster that somebody else runs is reached, and what a job there is charged to."""

    login: Remote  # its keys `host`, `root`, `setup`, `data_root`, `link_max_mb`, `auth_expired_text` and `renew_hint` are those of a [remote.NAME]
    account: str = ""  # `sbatch --account`; "": the login's own
    options: tuple[str, ...] = ()  # further words for every `sbatch`, such as a quality of service or a reservation
    budget: float = 0.0  # what the allocation holds, in `unit`; 0: there is none, and jobs use the cluster freely
    since: date | None = None  # the day it began: what slurm there counted from then on is used
    unit: str = "hours"  # what `budget` and each kind's `rate` an hour are counted in
    left_command: str = ""  # a shell line there that prints how much is left, one number; it goes before `budget`


@dataclass(frozen=True)
class Outside:
    """A site outside every slurm (`submit.py --site NAME`): each job there is driven by a small job of this slurm."""

    kind: OutsideKind
    accelerators: tuple[Accelerator, ...]
    renews_day: int = 0  # the day of the month the account's credit renews (31: the last day); 0 = not told. Shown; it decides something only with `use_up_days`
    lapses_on: date | None = None  # the day the credit there now is lost, renewal or not, as its owner knows it; shown, and counted by `use_up_days`; None = not told
    use_up_days: int = 0  # so many days before either day the credit left counts as costing nothing, since it is lost then; 0 = never
    max_open: int = 1  # machines the account may have open at once; each user counts their own (`outside/driver.py`)
    session_max_h: float = 12.0  # the service ends a machine after this long
    spend_required: bool = True  # a job must say the most it may use (`--spend`)
    poll_every_s: int = 30  # the driver looks at the command this often
    sync_every_s: int = 300  # results are brought home this often
    unwatched_s: int = 900  # a machine whose job has had no running driver for this long is given back (`outside/guard.py`)
    uncollected_s: int = 3600  # work there ended and nobody here collects its results (this machine is off): it ends itself after this long
    idle_stop_s: int = 900  # a job that leaves its accelerator unused for this long is stopped, and its machine given back; 0 = never
    max_lost: int = 3  # machines a job may lose before it fails instead of opening another
    retry_no_machine_s: int = 1800  # no machine free there: the job is held this long, then tries again
    retry_no_credit_s: int = 21600  # too little credit, and the service names no refresh time: the same
    keep_work_days: int = 30  # a finished submission's frozen code and record stay on this machine this long
    # the kinds that cost credit and that a job may use without naming them, once it has waited `paid_after_s` (README, section 7)
    cheap: tuple[str, ...] = ()
    paid_after_s: int = 3600
    projects_refused: tuple[str, ...] = ()  # projects whose code and data may not go there
    # texts, upper and lower case alike: a repository whose git remote or real path, or a data folder whose real path, holds
    # one may not go there either, whatever --project says. Required, so that leaving it empty is a decision.
    repos_refused: tuple[str, ...] = ()
    tool: str = ""  # the service's own command line, each user's (`~` allowed)
    env_file: str = ""  # `NAME=value` lines set for it, each user's (`~` allowed); never a key or an account name in this file
    access: Access = Access()  # who may use it, and from which projects (`access.py`)
    slurm: Remote | None = None  # the other slurm a table of `kind = "slurm"` stands for; no key of a table
    cluster: Cluster | None = None  # for `kind = "cluster"`

    @property
    def timed(self) -> tuple[Accelerator, ...]:
        """The kinds that are timed and described apart: the cores of a machine with a GPU are timed with that GPU."""
        return tuple(kind for kind in self.accelerators if kind.runs is not Runs.CPU) or self.accelerators

    def accelerator(self, name: str) -> Accelerator | None:
        return next((a for a in self.accelerators if a.name == name), None)

    def renewal(self, today: date) -> date | None:
        """The next day the credit renews, today included, by `renews_day`; None when that is not told."""
        if not self.renews_day:
            return None
        following = date(today.year + today.month // 12, today.month % 12 + 1, 1)
        days = (month.replace(day=min(self.renews_day, calendar.monthrange(month.year, month.month)[1])) for month in (today, following))
        return next(day for day in days if day >= today)

    def lapse(self, today: date) -> date | None:
        """`lapses_on`, today included; None when it is not told, or past: what is there by then is other credit."""
        return self.lapses_on if self.lapses_on and self.lapses_on >= today else None

    def use_up_until(self, now: float) -> float | None:
        """In the `use_up_days` before the credit renews or lapses: when that day begins, for by then what is left is to be used. None at any other time."""
        today = date.fromtimestamp(now)
        ahead = [day for day in (self.renewal(today), self.lapse(today)) if day and 0 < (day - today).days <= self.use_up_days]
        if not ahead:
            return None
        day = min(ahead)
        return datetime(day.year, day.month, day.day).timestamp()  # this machine's own day, as `renews_day` is meant


@dataclass(frozen=True)
class Tuning:
    """Numbers a site may tune (`[tuning]` in the site file, coding standard 3: configurable, never hard-coded). Each
    default is today's value, ratified where a decision is named, so a site file without the table changes nothing."""

    auto_margin: float = 0.10  # --mem auto: the measured peak plus this share (D28, D35)
    unclean_margin: float = 0.25  # --mem auto with no clean run: the largest crashed or pre-empted peak plus this share
    oom_bump_ratio: float = 1.2  # after a memory kill the next ask is at least this many times what it was given (D35)
    oom_min_bump_mb: int = 100  # ... and at least this many slurm MB more (D35)
    cores_margin: float = 1.25  # cores from use: the average in use times this, rounded up (D35, D37)
    history_runs: int = 3  # sizes come from the highest of this many newest clean runs (D35)
    unclean_min_s: int = 600  # an unclean leg counts towards a size only after running this long
    size_extrapolation_limit: float = 2.0  # --size scales from the largest measured count up to this many times it (D48)
    cores_over_ask: float = 2.0  # a hand-set --cpus this many times the cores from history warns
    check_timeout_s: float = 240.0  # longest a --check may run (D47; the owner's limit)
    environment_timeout_s: float = 600.0  # longest another machine may take to build the job's environment from its lock file (D98)
    environment_keep_days: int = 30  # an environment in a project folder there that several jobs share goes once no job has asked for it this long
    check_reuse_s: float = 600.0  # a passed check from the same folder and user counts this long (D47)
    check_heavy_gb: float = 8.0  # a check holding more than this many GB is refused: such work is a job (D47)
    idle_every_s: float = 600.0  # the agent's idle check runs this often (D23 C2)
    idle_notice_every_s: float = 3600.0  # one idle notice per waiting/holding pair at most this often (D41)
    copy_every_s: float = 60.0  # the agent copies part-time nodes' state back this often (D22)
    outside_keep_days: int = 14  # days the record of GPU work found outside slurm is kept
    ended_kept: int = 5000  # how many ended jobs the agent remembers
    memory_guard_min_excess_gb: float = 1.0  # a job counts as over its ask only beyond this, above sampling noise (D44)
    fetch_every_s: int = 300  # the per-user fetch-back timer runs this often (D52)
    fetch_then_timeout_s: int = 3600  # a fetch-back's --fetch-then command is stopped after this long (D52)
    sites_every_s: float = 120.0  # another slurm's queue is read at most this often, and only while someone looks (D68)
    sites_metered_every_s: float = 600.0  # ... over a link with `link_max_mb`: a page left open would read all month
    facts_every_s: float = 86400.0  # what another slurm's machine is made of, its GPU driver and its PyTorch are read again after this long
    sent_days: int = 14  # a job sent to another site stays on the page this many days
    logs_a_reading: int = 20  # the logs of at most this many failed jobs come with one reading of another slurm, the rest with the next
    credit_every_s: float = 300.0  # what is left on an account is asked at most this often, and only while someone looks (D68)
    balance_record_s: float = 3600.0  # what is left on an account in use is written down this often, by the guard's timer
    stale_after: float = 3.0  # a reading older than this many times its pace above is shown as old, and as no news of what is free
    credit_use_days: float = 30.0  # the use of an account is counted over this many days
    ends_warn_days: float = 30.0  # a machine that goes on a known day is marked this many days before
    move_cost_s: float = 360.0  # what moving a job to another machine takes, until it has made such a copy and set-up itself
    credit_ask_share: float = 0.1  # the owner is asked before a project's queued jobs may use over this share of an account's credit
    credit_ask_days: float = 30.0  # ... and when, at the rate of the last `credit_rate_days`, it would be gone within this many days
    credit_rate_days: float = 7.0
    pause_settle_s: float = 120.0  # a hand pause's work is done once none of it was queued this long: a failed run is sent again (D62)
    busy_after_s: float = 1200.0  # a run's busy share of the card is used by waiting jobs once it was seen this long (D82)
    busy_skip_s: float = 120.0  # ... its start left out; a run that ended cleanly counts once it was seen this long after it
    moved_again_after_s: float = 3600.0  # a low job put back for a higher one is left alone until its next run has lasted this long (D103)
    brief_pause_s: float = 600.0  # a CPU job paused so that others can begin work elsewhere: after this long no new one of them keeps it paused, and once it goes on it is left alone for as long
    core_wait_s: float = 150.0  # a job that waits this long for a core only to begin or end work elsewhere has a CPU job paused for it: by then its user's own service has not taken it over (`outside/without_core.py`), or it only has to end
    drivers_without_core: int = 8  # so many of those services work at once
    stay_answer_s: float = 3600.0  # a job asked back because `--only here` costs it time goes through when it is handed in again within this long (D119)
    room_search_sets: int = 5000  # the pause rule tries at most this many sets of jobs of one size (D59; about 0.75 s)


@dataclass(frozen=True)
class RefusedJobs:
    """One `[[refuse_jobs]]` rule: jobs of these projects whose name or purpose matches `pattern` are not queued."""

    projects: frozenset[str]
    pattern: re.Pattern[str]  # searched in --name and --what, upper and lower case alike
    message: str  # what the submitter is told: why, and what to do instead
    allow: re.Pattern[str] | None = None  # a --what that matches this is queued all the same; None: no exception


@dataclass(frozen=True)
class CheckHint:
    """`[gpu_check_hint]`: what a GPU job is told when its `--check` runs nothing that matches `pattern`. Never a refusal."""

    pattern: re.Pattern[str]  # searched in the --check command
    message: str  # the question to put to the submitter, and the command that answers it


@dataclass(frozen=True)
class Reading:
    """`[reading]`: a long job is read by somebody else before it is queued (`reading.py`)."""

    policy: Policy
    command: tuple[str, ...]  # argv of the reader: the job as JSON on stdin, its answer as JSON on stdout; empty: this site has none
    over_minutes: float
    wait_minutes: float  # how long the reader may take
    keep_days: float  # how long a reading holds for the same job
    projects: frozenset[str]  # empty: every project
    users: frozenset[str]  # empty: every user
    leave_out: frozenset[str]  # `project:name` (shell patterns) of servers, backups and scheduled upkeep, which answer no question
    stop_share: float  # parts not kept refuse the job when they take this share of its time together


@dataclass(frozen=True)
class ShortJobs:
    """`[short_jobs]`: a short job that would wait goes in as urgent work or says why it can wait (`short_jobs.py`)."""

    policy: Policy
    under_minutes: float
    limit_minutes: float  # the time limit in the urgent command it is given: a run slower than the last one must not be cut off
    leave_out: frozenset[str]  # `project:name` (shell patterns) of what a program hands in with nobody there to answer


#: `[tuning]` keys that multiply a measured figure or bound one by a multiple of it: below 1 they would shrink or invert
#: the rule they belong to, so they are refused there.
TUNING_AT_LEAST_ONE = frozenset({"oom_bump_ratio", "cores_margin", "size_extrapolation_limit", "cores_over_ask"})


def _parse_tuning(raw: Any) -> Tuning:
    defaults = {f.name: f.default for f in fields(Tuning)}
    values = _table(raw, "tuning", set(), defaults)
    for key, value in values.items():
        whole = isinstance(defaults[key], int)
        kinds = int if whole else int | float
        least = 1 if key in TUNING_AT_LEAST_ONE else 0
        if isinstance(value, bool) or not isinstance(value, kinds) or not math.isfinite(value) or (value < 1 if least else value <= 0):
            kind = "a whole number" if whole else "a finite number"
            bound = "1 or more" if least else "above 0"
            raise SiteError(f"site file: tuning.{key} = {value!r}; expected {kind}, {bound} (default {defaults[key]})")
    return Tuning(**{key: value if isinstance(defaults[key], int) else float(value) for key, value in values.items()})


@dataclass(frozen=True)
class Site:
    name: str
    cluster_name: str  # slurm's ClusterName; Open OnDemand names its cluster file after it
    account: str  # the slurm account every user is added to (`install.py user add`)
    state_dir: Path
    install_dir: Path
    admin_group: str
    nodes: tuple[Node, ...]
    unified_memory: bool
    lease: Lease | None
    service: Service | None
    hostguard: bool
    dgx_gate: bool
    metrics: Metrics
    portal: Portal
    notify_command: tuple[str, ...]  # argv; empty means no notification
    slurm_build: tuple[str, str] | None = None  # ([slurm] version, sha256): build that release, not the distro's slurm
    slurm_steps: tuple[tuple[str, str], ...] = ()  # ([slurm] steps) the releases `upgrade-slurm` passes through, in order
    health_check: HealthCheck | None = None  # None: no health-check lines and no node_check.json
    maintenance: Maintenance | None = None  # None: no maintenance banner on the jobs page
    self_update: SelfUpdate | None = None  # None: part-time machines are updated by hand (install.py apply there)
    slurm_release: SlurmRelease | None = None  # None: no release watch
    constrain_devices: bool = True  # cgroup.conf ConstrainDevices: a job sees only the GPUs it holds
    # cgroup.conf ConstrainSwapSpace + AllowedSwapSpace: the swap a job may use, in percent of its --mem; 0 makes --mem a
    # hard cap (no swap). None: slurm's default, swap not limited, so a job at its cap goes on in swap
    job_swap_percent: float | None = None
    shared_state: bool = False  # the part-time nodes see this state_dir (a shared filesystem): nothing is copied back
    node_python: str = "/usr/bin/python3"  # the interpreter a part-time job's wrapper runs with, there
    remotes: dict[str, Remote] = field(default_factory=dict)  # `[remote.NAME]` tables
    outside: dict[str, Outside] = field(default_factory=dict)  # `[outside.NAME]` tables
    storages: dict[str, Storage] = field(default_factory=dict)  # `[storage.NAME]` tables
    requeue_delay_s: int = 60  # slurm.conf AuthInfo=cred_expire: how long a requeued job waits before it may start again
    sharing_memory_fraction: float | None = None  # a site's own tightening of the share of a node's jobs memory that co-running shard jobs may fill
    cpus_from_history: Policy = Policy.RECOMMEND  # cores for a named CPU-only job without --cpus (D35)
    memory_from_size: Policy = Policy.RECOMMEND  # memory for a job given --size, from runs of its project and unit (D48)
    sharing_from_history: Policy = Policy.RECOMMEND  # the share of a card a GPU job asks for, from how busy its program kept it (D82)
    require_check: Policy = Policy.RECOMMEND  # every submission states --check or --no-check REASON (D47)
    say_where: SayWhere = SayWhere.OFF  # a job names its results folder, so that it may run elsewhere, or says that it stays (D82, D111, D119)
    idle_alternative: str = ""  # a `[remote.NAME]` a local GPU job that cannot start now is refused for while it is idle; "" = none
    tuning: Tuning = field(default_factory=Tuning)  # `[tuning]`: the numbers a site may tune
    part_time_group: str = ""  # Unix group (and admins) allowed on the part_time partition (AllowGroups); "" = every user
    pause_lower_levels: bool = False  # the agent pauses lower-level CPU jobs for a waiting higher-level one (one full node)
    # `cpu_fill` jobs take the full node's fast cores first while free (soft binding through FILL_GRES); needs fast_cpus
    fill_fast_cores: bool = False
    priority_users: dict[str, levels.Level] = field(default_factory=dict)  # Unix user -> the lowest level their jobs count at
    refuse_jobs: tuple[RefusedJobs, ...] = ()  # kinds of job a site does not queue, by project and the job's own words
    gpu_check_hint: CheckHint | None = None  # a line for a GPU job whose --check leaves out the site's own test; None = no line
    reading: Reading | None = None  # None: no job is read before it is queued
    short_jobs: ShortJobs | None = None  # None: a short job waits like any other
    mode: InstallMode = InstallMode.SYSTEM  # who installs: root (`system`) or an account without admin rights (`user`)
    user: UserMode = field(default_factory=UserMode)  # `[user]`: the user-mode settings (used only with mode = "user")

    @property
    def driven_briefly(self) -> frozenset[str]:
        """The machines elsewhere whose jobs need a core here only to begin and to end (`OutsideKind.runs_alone`)."""
        return frozenset({*self.remotes, *(name for name, there in self.outside.items() if there.kind.runs_alone)})

    @property
    def cpu_job_cap(self) -> int | None:
        return _cpu_job_cap(self.nodes)

    @property
    def sharing(self) -> bool:
        """Whether any card is shared (declares shards)."""
        return any(node.shards for node in self.nodes)

    @property
    def default_mem_mb(self) -> int:
        """What slurm gives a job that names no memory (`DefMemPerNode`): within the smallest node, for more would refuse such jobs."""
        return min(DEF_MEM_MB, *(node.jobs_mb for node in self.nodes))

    @property
    def part_time_nodes(self) -> tuple[Node, ...]:
        return tuple(n for n in self.nodes if n.part_time)

    @property
    def full_nodes(self) -> tuple[Node, ...]:
        return tuple(n for n in self.nodes if not n.part_time)

    # What the install mode means for the tools that run after the install. The tools are copied to the machine without
    # `slurm/install/layouts.py`, so these four facts are read here, from the site file the tools already load, and nowhere
    # else: no tool compares the mode itself.
    @property
    def admin_command_prefix(self) -> list[str]:
        """The prefix of a command that changes slurm's own state: `sudo` for a root install, none where the account that
        runs the tools is slurm's own SlurmUser (a user-mode install)."""
        return [] if self.mode is InstallMode.USER else ["sudo"]

    @property
    def job_container_runtime(self) -> ContainerRuntime:
        """The runtime of the containers a job starts: docker on a root install, the account's own (`[user]
        container_runtime`) in user mode, where rootless containers belong to that account alone."""
        return self.user.container_runtime if self.mode is InstallMode.USER else ContainerRuntime.DOCKER

    @property
    def places_jobs(self) -> bool:
        """Whether the timer that gives a job its machine (`placement/placer.py`) is installed: it needs root's unit folder."""
        return self.mode is not InstallMode.USER

    @property
    def cooperative_gpus(self) -> bool:
        """Whether a job's cards are only what slurm puts in its environment (a user-mode install has no cgroup device fencing),
        so work on a card the job was not given is told by comparing cards, not by the job's cgroup."""
        return self.mode is InstallMode.USER


#: Slurm's default memory for a job that names none, before `Site.default_mem_mb` fits it to the nodes.
DEF_MEM_MB = 16384


def with_remote(site: Site, name: str, there: Remote) -> Site:
    """The site with that machine under that name: a user's own is not in the site file."""
    return replace(site, remotes={**site.remotes, name: there})


def gpu_node(site: Site) -> Node | None:
    """The node holding the GPUs (one-GPU-node sites, D44); None without GPUs."""
    return next((n for n in site.nodes if n.gpus), None)


def _cpu_job_cap(nodes: tuple[Node, ...]) -> int | None:
    """Cores a CPU-only job may use per node (its partitions' MaxCPUsPerNode): every node's cores less those held
    for its GPUs, at the tightest node; None when no node holds cores. slurm 23.11 has no per-node form, so a
    CPU-only node in a mixed site is capped too."""
    held = [n.cpus - n.gpu_cores for n in nodes if n.gpu_cores]
    return min(held) if held else None


_HINT = "run `slurm/install/install.py detect` to write one for this machine"


def _table(raw: Any, where: str, required: set[str], optional: dict[str, Any]) -> dict[str, Any]:
    """Check one table's keys: refuse unknown ones, demand the required ones, fill the defaults."""
    if not isinstance(raw, dict):
        raise SiteError(f"site file: [{where}] must be a table; {_HINT}")
    unknown = sorted(set(raw) - required - set(optional))
    if unknown:
        raise SiteError(f"site file: unknown key(s) in [{where}]: {', '.join(unknown)}")
    missing = sorted(required - set(raw))
    if missing:
        raise SiteError(f"site file: [{where}] is missing {', '.join(missing)}; {_HINT}")
    return {**optional, **raw}


def _enum[E: StrEnum](cls: type[E], value: str, where: str) -> E:
    try:
        return cls(value)
    except ValueError:
        allowed = ", ".join(m.value for m in cls)
        raise SiteError(f"site file: {where} = {value!r}; expected one of {allowed}") from None


def _names(value: Any, where: str, what: str) -> tuple[str, ...]:
    """A list of non-empty texts. A single text is refused: it would match by its letters."""
    if not isinstance(value, list | tuple) or not all(isinstance(v, str) and v.strip() for v in value):
        raise SiteError(f"site file: {where} = {value!r}; expected a list of {what}")
    return tuple(value)


def _day(value: Any, where: str) -> date | None:
    """A TOML date, or None where the key is absent."""
    if value is not None and (not isinstance(value, date) or isinstance(value, datetime)):  # a datetime is a date to Python
        raise SiteError(f"site file: {where} = {value!r}; expected a date without quotes, such as 2027-01-31")
    return value


def _access(table: dict[str, Any], where: str) -> Access:
    """`access.KEYS` of one machine's table."""
    ends = _day(table["ends"], f"{where}.ends")
    owner = _text(table["owner"], f"{where}.owner")
    if owner and not _UNIX_USER.fullmatch(owner):
        raise SiteError(f"site file: {where}.owner = {owner!r}; expected a Unix user's name")
    return Access(owner, _names(table["users"], f"{where}.users", "Unix users"),
                  _names(table["projects"], f"{where}.projects", "project names or folders"), ends,
                  _text(table["title"], f"{where}.title").strip(), _text(table["torch_python"], f"{where}.torch_python"))


def _networks(value: Any, where: str) -> tuple[str, ...]:
    """IP networks (`100.64.0.0/10`, `fd7a:115c:a1e0::/48`, or one address), as systemd's IPAddressAllow= takes."""
    if not isinstance(value, list):
        raise SiteError(f"site file: {where} must be a list of IP networks")
    for entry in value:
        try:
            ipaddress.ip_network(entry, strict=False)
        except (TypeError, ValueError):
            raise SiteError(f"site file: {where} entry {entry!r} is not an IP network such as 100.64.0.0/10") from None
    return tuple(value)


def _opt_path(value: str) -> Path | None:
    return Path(value) if value else None


def _parse_gpu(raw: Any, where: str, cores_per_gpu: Any) -> Gpu:
    """One `[[nodes.gpus]]` table; `shards` is a whole number of shards, or "cores" for one per core held for the card."""
    t = _table(raw, where, {"index", "uuid", "device", "type"}, {"shards": 0})
    shards = t["shards"]
    if shards == SHARDS_FROM_CORES:
        if type(cores_per_gpu) is not int:
            raise SiteError(f"site file: [{where}] shards = \"{SHARDS_FROM_CORES}\" needs the node's cores_per_gpu: one shard per core held for the card")
        shards = cores_per_gpu
    if type(shards) is not int or not 0 <= shards <= MAX_SHARDS:
        raise SiteError(f"site file: [{where}] shards = {t['shards']!r}; expected \"{SHARDS_FROM_CORES}\" or a whole number from 0 (not shared) "
                        f"to {MAX_SHARDS}")
    return Gpu(**{**t, "shards": shards})


def _parse_node(raw: Any, i: int) -> Node:
    where = f"nodes[{i}]"
    t = _table(raw, where, {"name", "cpus", "real_memory_mb"}, {
        "gpus": [], "cores_per_gpu": None, "part_time": False, "address": None, "keep_cpus": None,
        "jobs_memory_gb": None, "mains_only": None, "close_below_gb": None, "push_back_below_gb": None,
        "cores_per_socket": None, "default_jobs": True, "fast_cpus": None, **ACCESS_KEYS,
    })
    gpus = tuple(_parse_gpu(g, f"{where}.gpus[{j}]", t["cores_per_gpu"]) for j, g in enumerate(t["gpus"]))
    node = Node(t["name"], t["cpus"], t["real_memory_mb"], gpus, t["cores_per_gpu"], t["part_time"], t["address"],
                t["keep_cpus"], t["jobs_memory_gb"], t["mains_only"], t["close_below_gb"], t["push_back_below_gb"],
                t["cores_per_socket"], t["default_jobs"], t["fast_cpus"], _access(t, where))
    _check_part_time(node, where)
    _check_fast_cpus(node, where)
    if node.cores_per_socket is not None and not (type(node.cores_per_socket) is int and 1 <= node.cores_per_socket <= node.cpus):
        raise SiteError(f"site file: [{where}] cores_per_socket = {node.cores_per_socket!r}; expected a whole number from 1 to cpus ({node.cpus})")
    if node.cores_per_gpu is not None and not (
        type(node.cores_per_gpu) is int and gpus and node.cores_per_gpu >= 1 and node.gpu_cores < node.cpus
    ):
        raise SiteError(f"site file: [{where}] cores_per_gpu must be a whole number of at least 1, needs GPUs, and must leave CPU-only jobs a core "
                        f"({node.cores_per_gpu} x {len(gpus)} GPU(s) of {node.cpus} cores)")
    return node


def _check_fast_cpus(node: Node, where: str) -> None:
    if node.fast_cpus is None:
        return
    if not (isinstance(node.fast_cpus, str) and _CPU_SPEC_LIST.fullmatch(node.fast_cpus)):
        raise SiteError(f"site file: [{where}] fast_cpus = {node.fast_cpus!r}; expected CPU numbers and ranges such as \"5-9,15-19\"")
    if not node.gpus or node.part_time or node.keep_cpus is not None or node.cores_per_socket is not None:
        raise SiteError(f"site file: [{where}] fast_cpus binds the GPU to the fast cores: it needs a full node with GPUs, "
                        "and no keep_cpus or cores_per_socket")
    ids = node.fast_cpu_ids
    if not ids or ids[-1] >= node.cpus or len(ids) * CORE_KINDS != node.cpus:
        raise SiteError(f"site file: [{where}] fast_cpus = {node.fast_cpus!r}; expected exactly half of the node's {node.cpus} CPUs, "
                        "each below cpus (slurm gives every socket the same number of cores); `slurm/cores.py` lists the kinds, "
                        "or leave fast_cpus out")


def _check_part_time(node: Node, where: str) -> None:
    if type(node.part_time) is not bool or node.mains_only not in (None, True, False) or type(node.default_jobs) is not bool:
        raise SiteError(f"site file: [{where}] part_time, mains_only and default_jobs must be true or false")
    for key in ("close_below_gb", "push_back_below_gb"):
        value = getattr(node, key)
        if value is not None and (isinstance(value, bool) or not isinstance(value, int | float) or not 0 < value < math.inf):
            raise SiteError(f"site file: [{where}] {key} = {value!r}; expected a positive number of GB")
    if node.push_back_below_mb > node.close_below_mb:
        raise SiteError(f"site file: [{where}] push_back_below_gb must not exceed close_below_gb: "
                        "a node pushes jobs back only after it would already be closed")
    jobs = node.jobs_memory_gb
    if jobs is not None and (isinstance(jobs, bool) or not isinstance(jobs, int | float) or not math.isfinite(jobs)
                             or not 0 < round(jobs * SLURM_MB_PER_GB) < node.real_memory_mb):
        raise SiteError(f"site file: [{where}] jobs_memory_gb = {jobs!r}; expected more than 0 and less than the "
                        f"node's memory ({node.real_memory_mb / SLURM_MB_PER_GB:.1f} GB)")
    own = {"address": node.address, "keep_cpus": node.keep_cpus}
    if not node.part_time:
        stray = sorted(k for k, v in own.items() if v is not None)
        if stray:
            raise SiteError(f"site file: [{where}] {', '.join(stray)} apply only with part_time = true")
        return
    if not isinstance(node.address, str) or not node.address:
        raise SiteError(f"site file: [{where}] a part_time node needs address, where the controller reaches it")
    if node.gpus:
        raise SiteError(f"site file: [{where}] a part_time node cannot have GPUs")
    if node.keep_cpus is not None and not (isinstance(node.keep_cpus, str) and _CPU_SPEC_LIST.fullmatch(node.keep_cpus)):
        raise SiteError(f"site file: [{where}] keep_cpus = {node.keep_cpus!r}; expected CPU numbers and ranges "
                        "such as \"0-11\" or \"0,2,4-7\"")


#: The shortest `[health_check] interval_s`: slurm's HealthCheckTimeout must stay below it.
MIN_HEALTH_CHECK_S = 10


def _parse_self_update(raw: Any) -> SelfUpdate:
    t = _table(raw, "self_update", {"repo"}, {"branch": SelfUpdate.branch, "every_s": SelfUpdate.every_s})
    if not (isinstance(t["repo"], str) and t["repo"].startswith("https://")):
        raise SiteError(f"site file: self_update.repo = {t['repo']!r}; expected an https:// address of the repository")
    if not (isinstance(t["branch"], str) and t["branch"] and not t["branch"].startswith("-")):
        raise SiteError(f"site file: self_update.branch = {t['branch']!r}; expected a branch name")
    if type(t["every_s"]) is not int or t["every_s"] < 1:
        raise SiteError(f"site file: self_update.every_s = {t['every_s']!r}; expected whole seconds, 1 or more")
    return SelfUpdate(t["repo"], t["branch"], t["every_s"])


def _parse_maintenance(raw: Any) -> Maintenance:
    t = _table(raw, "maintenance", {"status_file", "request_dir"}, {})
    for key in ("status_file", "request_dir"):
        if not (isinstance(t[key], str) and t[key].startswith("/")):
            raise SiteError(f"site file: maintenance.{key} = {t[key]!r}; expected an absolute path")
    return Maintenance(t["status_file"], t["request_dir"])


def _parse_health_check(raw: Any) -> HealthCheck:
    t = _table(raw, "health_check", set(), {"interval_s": 30, "reopen_after": HealthCheck.reopen_after,
                                             "pushes_before_exclude": HealthCheck.pushes_before_exclude})
    for key in ("reopen_after", "pushes_before_exclude"):
        if type(t[key]) is not int or t[key] < 1:
            raise SiteError(f"site file: health_check.{key} = {t[key]!r}; expected a whole number, 1 or more")
    if type(t["interval_s"]) is not int or t["interval_s"] < MIN_HEALTH_CHECK_S:
        raise SiteError(f"site file: health_check.interval_s = {t['interval_s']!r}; expected a whole number of seconds, {MIN_HEALTH_CHECK_S} or more "
                        "(slurm's HealthCheckTimeout must stay below it)")
    return HealthCheck(t["interval_s"], t["reopen_after"], t["pushes_before_exclude"])


def _parse_lease(raw: Any) -> Lease:
    t = _table(raw, "lease", {"lease_dir", "keeper_user", "python"}, {"services": {}})
    return Lease(Path(t["lease_dir"]), t["keeper_user"], Path(t["python"]), dict(t["services"]))


def _parse_remotes(raw: Any) -> dict[str, Remote]:
    if not isinstance(raw, dict):
        raise SiteError(f"site file: [remote] must hold one [remote.NAME] table per site; {_HINT}")
    defaults = {f.name: f.default for f in fields(Remote) if f.name not in {"host", "root", "access"}} | ACCESS_KEYS
    remotes = {}
    for name, table in raw.items():
        t = _table(table, f"remote.{name}", {"host", "root"}, defaults)
        where = f"site file: remote.{name}"
        for key, value in t.items():
            if key in ACCESS_KEYS or not isinstance(defaults.get(key, ""), str):
                continue
            if not isinstance(value, str) or value != value.strip() or not (value or key in REMOTE_MAY_BE_EMPTY):
                raise SiteError(f"{where}.{key} = {value!r}; expected a non-empty text")
        if t["host"].startswith("-"):
            raise SiteError(f"{where}.host = {t['host']!r}; ssh would read it as an option")
        if ".." in Path(t["root"]).parts:
            raise SiteError(f"{where}.root = {t['root']!r}; no '..' in it")
        if t["data_root"] and not t["data_root"].startswith("/"):
            raise SiteError(f"{where}.data_root = {t['data_root']!r}; expected an absolute path")
        exclude, retry = t["fetch_exclude"], t["fetch_retry_s"]
        if not isinstance(exclude, list | tuple) or not all(isinstance(p, str) and p for p in exclude):
            raise SiteError(f"{where}.fetch_exclude = {exclude!r}; expected a list of rsync patterns")
        if not isinstance(retry, list | tuple) or not retry or not all(_whole(v) and v > 0 for v in retry):
            raise SiteError(f"{where}.fetch_retry_s = {retry!r}; expected a list of whole seconds above 0")
        if not _whole(t["fetch_lost_after_s"]) or t["fetch_lost_after_s"] <= 0:
            raise SiteError(f"{where}.fetch_lost_after_s = {t['fetch_lost_after_s']!r}; expected whole seconds above 0")
        for key in ("shared_account", "guests", "takes_reading"):
            if not isinstance(t[key], bool):
                raise SiteError(f"{where}.{key} = {t[key]!r}; expected true or false")
        if t["guests"] and not t["storage"]:
            raise SiteError(f"{where}.guests needs `storage`: a guest leaves no folder there, so its files cross through a [storage.NAME]")
        if t["guests"] and not t["projects"]:
            raise SiteError(f"{where}.guests needs `projects`: without it every project may use the machine, and none is a guest")
        for key, above_zero in (("fetch_keep_free_gb", False), ("fetch_wait_days", True), ("status_timeout_s", True), ("link_max_mb", False)):
            value = t[key]
            if (isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value)
                    or value < 0 or (above_zero and value == 0)):
                raise SiteError(f"{where}.{key} = {value!r}; expected a finite number{' above 0' if above_zero else ', 0 or more'}")
        my_folders = _names(t["my_folders"], f"remote.{name}.my_folders", "folders")
        if not all(folder.startswith("/") and folder.strip("/") for folder in my_folders):
            raise SiteError(f"{where}.my_folders = {list(my_folders)!r}; expected absolute paths of folders there, such as /scratch/me")
        remotes[name] = Remote(**{
            **{key: value for key, value in t.items() if key not in ACCESS_KEYS}, "access": _access(t, f"remote.{name}"),
            "my_projects": _names(t["my_projects"], f"remote.{name}.my_projects", "project names"),
            "my_folders": tuple(folder.rstrip("/") for folder in my_folders),
            "link_max_mb": float(t["link_max_mb"]), "fetch_exclude": tuple(exclude), "fetch_retry_s": tuple(retry),
            "fetch_keep_free_gb": float(t["fetch_keep_free_gb"]), "fetch_wait_days": float(t["fetch_wait_days"]),
            "status_timeout_s": float(t["status_timeout_s"]),
        })
    return remotes


#: A `[outside.NAME]` name is part of the mark on its jobs (`outside_mark`) and of file names.
_OUTSIDE_NAME = re.compile(r"[a-z][a-z0-9_]*", re.ASCII)
#: The kinds of machine each service offers, as measured: what a table without `accelerators` of its own offers.
CATALOGUE = Path(__file__).resolve().parent / "outside" / "catalogue.toml"
#: What others say of a GPU, each figure with its source (`specs.py` reads it). Named here because the installer ships it, and may
#: import nothing that reads the site file: a fresh machine has none.
PUBLISHED = Path(__file__).resolve().parent / "published.toml"


def _catalogue() -> dict[str, Any]:
    try:
        return tomllib.loads(CATALOGUE.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError) as error:
        raise SiteError(f"{CATALOGUE} cannot be read ({error}): install the tools again") from None


def _text(value: Any, where: str) -> str:
    if not isinstance(value, str) or value != value.strip():
        raise SiteError(f"site file: {where} = {value!r}; expected a text")
    return value


def _number(value: Any, where: str, *, whole: bool = False, zero: bool = False) -> float:
    """A finite number above 0 (0 too with `zero`), whole when asked."""
    kinds = int if whole else int | float
    if isinstance(value, bool) or not isinstance(value, kinds) or not math.isfinite(value) or value < 0 or (value == 0 and not zero):
        raise SiteError(f"site file: {where} = {value!r}; expected a {'whole ' if whole else ''}number {'of 0 or more' if zero else 'above 0'}")
    return value


_FOR_SBATCH = "words for sbatch, such as --partition=gpu"


def _parse_accelerator(raw: Any, where: str) -> Accelerator:
    a = _table(raw, where, {"name", "runs", "cores", "ram_gb"}, {"memory_gb": 0.0, "count": 1, "rate": 0.0, "check": "", "options": []})
    name = _text(a["name"], f"{where}.name")
    if not name or "," in name:  # `--accel A,B` splits at the comma
        raise SiteError(f"site file: {where}.name = {name!r}; expected a name without a comma")
    return Accelerator(
        name=name, runs=_enum(Runs, a["runs"], f"{where}.runs"), cores=int(_number(a["cores"], f"{where}.cores", whole=True)),
        ram_gb=float(_number(a["ram_gb"], f"{where}.ram_gb")),
        memory_gb=float(_number(a["memory_gb"], f"{where}.memory_gb", zero=True)),
        count=int(_number(a["count"], f"{where}.count", whole=True)),
        rate=float(_number(a["rate"], f"{where}.rate", zero=True)), check=_text(a["check"], f"{where}.check"),
        options=_names(a["options"], f"{where}.options", _FOR_SBATCH),
    )


#: The keys of a [remote.NAME] that say how a login is reached.
_SSH_REFUSED = "Permission denied"  # what OpenSSH says of a login the other side does not take, an expired certificate among them
_LOGIN_KEYS = ("setup", "data_root", "link_max_mb", "auth_expired_text", "renew_hint")


def _parse_cluster(raw: Any, where: str) -> Cluster:
    own = {f.name: f.default for f in fields(Cluster) if f.name != "login"}
    t = _table(raw, where, {"host", "root"}, own | {f.name: f.default for f in fields(Remote) if f.name in _LOGIN_KEYS} | {"auth_expired_text": _SSH_REFUSED})
    login = _parse_remotes({where: {key: t[key] for key in ("host", "root", *_LOGIN_KEYS)}})[where]
    if not login.root.startswith("/"):  # a run's folder is known then without asking, also while the login is expired
        raise SiteError(f"site file: {where}.root = {login.root!r}; expected an absolute folder there, such as /scratch/me/gpujobs")
    since = _day(t["since"], f"{where}.since")
    if t["budget"] and not since and not t["left_command"]:
        raise SiteError(f"site file: {where}.budget needs since: the day the allocation began, from which its use is counted")
    if not t["unit"]:
        raise SiteError(f"site file: {where}.unit is empty: say what the budget is counted in, such as \"node hours\"")
    return Cluster(login, _text(t["account"], f"{where}.account"), _names(t["options"], f"{where}.options", _FOR_SBATCH),
                   float(_number(t["budget"], f"{where}.budget", zero=True)), since, _text(t["unit"], f"{where}.unit"), _text(t["left_command"], f"{where}.left_command"))


def _parse_outside(raw: Any, remotes: dict[str, Remote]) -> dict[str, Outside]:
    if not isinstance(raw, dict):
        raise SiteError(f"site file: [outside] must hold one [outside.NAME] table per site; {_HINT}")
    defaults = {f.name: f.default for f in fields(Outside) if f.name not in {"kind", "accelerators", "access", "repos_refused", "slurm"}} | ACCESS_KEYS
    defaults |= dict.fromkeys((*CLUSTER_DEFAULTS, "spend_required"))  # what they are depends on the kind
    found = {}
    for name, table in raw.items():
        where = f"outside.{name}"
        t = _table(table, where, {"kind", "repos_refused"}, {"accelerators": None, **defaults})
        if not _OUTSIDE_NAME.fullmatch(name):
            raise SiteError(f"site file: [{where}]: a name of small letters, digits and _ (it marks the jobs that drive its machines)")
        if name in remotes:
            raise SiteError(f"site file: [{where}] and [remote.{name}] share a name, so --site {name} would mean both")
        kind = _enum(OutsideKind, t["kind"], f"{where}.kind")
        if kind is OutsideKind.SLURM:
            raise SiteError(f"site file: {where}.kind = {kind.value!r}: another slurm is a [remote.{name}] table")
        if (kind is OutsideKind.CLUSTER) is not (t["cluster"] is not None):
            raise SiteError(f"site file: [{where}.cluster] goes with kind = \"cluster\", and that kind needs it: at least its host and root")
        cluster = _parse_cluster(t["cluster"], f"{where}.cluster") if t["cluster"] is not None else None
        t |= {key: value if cluster else getattr(Outside, key) for key, value in CLUSTER_DEFAULTS.items() if t[key] is None}
        if t["spend_required"] is None:
            t["spend_required"] = not cluster or bool(cluster.budget or cluster.left_command)
        if cluster and isinstance(t["poll_every_s"], int) and t["poll_every_s"] < CLUSTER_POLL_LEAST_S:
            raise SiteError(f"site file: {where}.poll_every_s = {t['poll_every_s']}: at least {CLUSTER_POLL_LEAST_S} on a cluster, whose people forbid asking more often")
        if t["accelerators"] is None:
            t["accelerators"] = _catalogue().get(kind)
        if not isinstance(t["accelerators"], list) or not t["accelerators"]:
            raise SiteError(f"site file: {where}.accelerators: at least one [[{where}.accelerators]] table ({CATALOGUE.name} lists none for {kind})")
        accelerators = tuple(_parse_accelerator(a, f"{where}.accelerators[{i}]") for i, a in enumerate(t["accelerators"]))
        if odd := next((a.name for a in accelerators if (a.check if cluster else a.options)), ""):
            raise SiteError(f"site file: {where}.accelerators: {odd}: " + ("check does not go with a cluster: its slurm gives what is asked for" if cluster
                            else "options are words for the sbatch of a cluster"))
        if len({a.name for a in accelerators}) < len(accelerators):
            raise SiteError(f"site file: {where}.accelerators: two share a name")
        refused = {key: _names(t[key], f"{where}.{key}", what)
                   for key, what in (("projects_refused", "project names"), ("repos_refused", "texts"), ("cheap", "accelerators"))}
        if unknown := set(refused["cheap"]) - {a.name for a in accelerators}:
            raise SiteError(f"site file: {where}.cheap: no accelerator of it is called {', '.join(sorted(unknown))}")
        if not isinstance(t["spend_required"], bool):
            raise SiteError(f"site file: {where}.spend_required = {t['spend_required']!r}; expected true or false")
        if t["spend_required"] and (free := [a.name for a in accelerators if not a.rate]):
            raise SiteError(f"site file: {where}.accelerators: {', '.join(free)} without a rate, so --spend could not stop a job there; "
                            "give the units an hour, or spend_required = false for a site that costs nothing")
        whole = {key: int(_number(t[key], f"{where}.{key}", whole=True))
                 for key in ("max_open", "poll_every_s", "sync_every_s", "unwatched_s", "uncollected_s", "max_lost", "retry_no_machine_s", "retry_no_credit_s",
                             "keep_work_days", "paid_after_s")}
        whole["renews_day"] = int(_number(t["renews_day"], f"{where}.renews_day", whole=True, zero=True))
        if whole["renews_day"] > LONGEST_MONTH:
            raise SiteError(f"site file: {where}.renews_day = {t['renews_day']!r}; expected the day of the month, 1 to {LONGEST_MONTH}")
        whole["use_up_days"] = int(_number(t["use_up_days"], f"{where}.use_up_days", whole=True, zero=True))
        lapses_on = _day(t["lapses_on"], f"{where}.lapses_on")
        if whole["use_up_days"] and not (whole["renews_day"] or lapses_on):
            raise SiteError(f"site file: {where}.use_up_days needs renews_day or lapses_on: the day by which the credit is to be used")
        whole["idle_stop_s"] = int(_number(t["idle_stop_s"], f"{where}.idle_stop_s", whole=True, zero=True))
        found[name] = Outside(
            kind=kind, accelerators=accelerators, access=_access(t, where), cluster=cluster, lapses_on=lapses_on, **refused,
            session_max_h=float(_number(t["session_max_h"], f"{where}.session_max_h")), spend_required=t["spend_required"],
            tool=_text(t["tool"], f"{where}.tool"), env_file=_text(t["env_file"], f"{where}.env_file"), **whole,
        )
    return found


#: The folder of the lending services' sockets, one named after each lender: made by the installer, which runs before there is a site file.
LEND_SOCKETS = Path("/run/gpujobs-lend")

#: What `--extra` of a job that drives a machine of `[outside.NAME]` begins with; the name follows. Slurm keeps that text with
#: the job and shows it in its queue; it only acts on it at a site with `SchedulerParameters=extra_constraints`.
OUTSIDE_MARK = "outside="
#: The name in that mark of a job that may run on several machines while it has none: it holds itself when it starts (`placement`).
NOWHERE = "-"


def outside_mark(name: str) -> str:
    return f"{OUTSIDE_MARK}{name}"


def machine_tables(raw: dict[str, Any]) -> tuple[dict[str, Remote], dict[str, Outside]]:
    """The machines of `[remote.*]` and `[outside.*]` tables that stand in a file of their own (`machines.py`)."""
    found = _parse_remotes(raw.get("remote", {}))
    return found, _parse_outside(raw.get("outside", {}), found)


def _parse_storages(raw: Any) -> dict[str, Storage]:
    if not isinstance(raw, dict):
        raise SiteError(f"site file: [storage] must hold one [storage.NAME] table per bucket; {_HINT}")
    needed = {"endpoint", "bucket", "key_file"}
    defaults = {f.name: f.default for f in fields(Storage) if f.name not in needed | {"name"}}
    found = {}
    for name, table in raw.items():
        where = f"site file: storage.{name}"
        if not _OUTSIDE_NAME.fullmatch(name):
            raise SiteError(f"{where}: a name is a lower-case letter followed by letters, digits and _")
        t = _table(table, f"storage.{name}", needed, defaults)
        for key, value in t.items():
            if key in needed or isinstance(defaults[key], str):
                if not _text(value, f"storage.{name}.{key}"):
                    raise SiteError(f"{where}.{key} is empty")
            else:
                _number(value, f"storage.{name}.{key}", whole=isinstance(defaults[key], int))
        try:
            found[name] = Storage(name, **t)
        except Refused as error:
            raise SiteError(f"site file: {error}") from None
    return found


def check_storage(name: str, found: Remote, storages: dict[str, Storage]) -> None:
    """A `[remote.NAME]` names a `[storage.NAME]` of the site file, or none."""
    if found.storage and found.storage not in storages:
        raise SiteError(f"site file: remote.{name}.storage = {found.storage!r} names no [storage.NAME] table "
                        f"(known: {', '.join(sorted(storages)) or 'none'})")


def _idle_alternative(value: Any, remotes: dict[str, Remote]) -> str:
    """`idle_alternative`: "" (none) or the name of a `[remote.NAME]` that takes jobs (it has a `submit_command`)."""
    if not isinstance(value, str) or value != value.strip():
        raise SiteError(f"site file: idle_alternative = {value!r}; expected the name of a [remote.NAME] table, or \"\" for none")
    if value and (value not in remotes or not remotes[value].submit_command):
        known = ", ".join(sorted(n for n, r in remotes.items() if r.submit_command)) or "none"
        raise SiteError(f"site file: idle_alternative = {value!r} names no [remote.NAME] that takes jobs (known: {known})")
    return value


def _whole(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _parse_service(raw: Any, nodes: tuple[Node, ...]) -> Service:
    t = _table(raw, "service", {"cores"}, {"group": "gpujobs-service"})
    if len(nodes) != 1:  # the agent frees cores by suspending cpu jobs, and it counts one machine's cores
        raise SiteError("site file: [service] is built for a site of one node; leave the table out with several")
    cores, limit = t["cores"], _cpu_job_cap(nodes) or min(n.cpus for n in nodes)
    if type(cores) is not int or not 1 <= cores <= limit:
        raise SiteError(f"site file: service.cores = {cores!r}; expected a whole number from 1 to {limit}, the cores "
                        "CPU-only jobs may use, so suspending them can always make room")
    return Service(cores, t["group"])


#: A slurm release as SchedMD numbers it, and its tarball's digest: the `[slurm]` pin and the release tool check both.
RELEASE_VERSION = re.compile(r"\d+\.\d+\.\d+")
RELEASE_SHA256 = re.compile(r"[0-9a-f]{64}")
#: The first slurm on which a waiting job's GPU request can be taken away: 26.11.1 does it, 23.11.4 says yes and keeps the GPU (measured on
#: 24 December 2026; none between them was tried).
RESHAPES = (26, 11)


class UpgradeExit(IntEnum):
    """`install.py upgrade-slurm`'s exit status, for a caller that must know whether slurm was changed (a maintenance
    window reboots only after DONE, and alerts a person on FAILED_AFTER_CHANGE or CONVERSION_RUNNING)."""

    DONE = 0
    REFUSED = 1  # nothing was changed: slurm runs as before
    FAILED_AFTER_CHANGE = 2  # a package changed and a later step failed: the restore commands were printed
    CONVERSION_RUNNING = 3  # slurmdbd is still converting the accounting database: it must be left running


class Follow(StrEnum):
    """`[slurm_release] follow`: which newer releases the watch proposes."""

    PATCH = "patch"  # newer releases of the running series only
    SERIES = "series"  # also the next series, once it has its first maintenance release (x.y.1)


@dataclass(frozen=True)
class SlurmRelease:
    """`[slurm_release]`: watch SchedMD's releases and prove a newer one in the container before a maintenance window
    installs it (`slurm_release.py`)."""

    follow: Follow
    checkout: str  # a checkout of these tools holding tests/integration and the installer
    records: str  # the folder of test results, owned by test_user (or root), writable by nobody else
    test_user: str  # who runs the test (an admin: the window trusts only their records)
    project: str = "gpujobs"  # the project the test job is submitted under; its size is the test cluster's (compose.yml)


def _parse_slurm_release(raw: Any) -> SlurmRelease:
    t = _table(raw, "slurm_release", {"checkout", "records", "test_user"}, {"follow": "series", "project": "gpujobs"})
    for key in ("checkout", "records"):
        if not (isinstance(t[key], str) and t[key].startswith("/")):
            raise SiteError(f"site file: slurm_release.{key} = {t[key]!r}; expected an absolute path")
    if not (isinstance(t["test_user"], str) and t["test_user"]) or not isinstance(t["project"], str):
        raise SiteError("site file: slurm_release.test_user and project must be names")
    return SlurmRelease(_enum(Follow, t["follow"], "slurm_release.follow"), t["checkout"], t["records"], t["test_user"],
                        t["project"])


def with_slurm_pin(text: str, version: str, sha256: str, steps: Sequence[tuple[str, str]] = ()) -> str:
    """A site file's text with its `[slurm]` table pinned to one release, through `steps` (none: straight to it); every
    other line kept byte for byte, and the table appended when the file has none."""
    pin = [f'version = "{version}"\n', f'sha256 = "{sha256}"\n']
    if steps:
        pin.append("steps = [" + ", ".join(f'"{v}:{d}"' for v, d in steps) + "]\n")
    out: list[str] = []
    inside = seen = skipping = False  # skipping: inside an old `steps = [...]` spread over lines
    for line in text.splitlines(keepends=True):
        if header := re.match(r"\s*\[(\[?)([^\]]+)\]", line):
            inside = header[2].strip() == "slurm" and not header[1]
            if inside:
                seen = True
                out += [line, *pin]
                continue
        if inside and (skipping or re.match(r"\s*(version|sha256|steps)\s*=", line)):
            skipping = re.match(r"\s*steps\s*=", line) is not None or skipping
            skipping = skipping and "]" not in line
            continue
        out.append(line)
    if not seen:
        out.append(("\n" if text and not text.endswith("\n") else "") + "\n[slurm]\n" + "".join(pin))
    return "".join(out)


def _release(version: Any, sha256: Any, where: str) -> tuple[str, str]:
    if not isinstance(version, str) or not RELEASE_VERSION.fullmatch(version):
        raise SiteError(f"site file: {where}version = {version!r}; expected a release such as 26.05.5")
    if not isinstance(sha256, str) or not RELEASE_SHA256.fullmatch(sha256):
        raise SiteError(f"site file: {where}sha256 must be 64 lowercase hex digits, the release tarball's digest")
    return version, sha256


def _parse_slurm(raw: Any) -> tuple[tuple[str, str] | None, tuple[tuple[str, str], ...]]:
    """([slurm] version and sha256 or None, the `steps` entries `"<version>:<sha256>"` as pairs)."""
    t = _table(raw, "slurm", set(), {"version": "", "sha256": "", "steps": []})
    version, sha256, steps = t["version"], t["sha256"], t["steps"]
    if not version and not sha256:
        if steps:
            raise SiteError("site file: slurm.steps needs version and sha256, the release the last step leads to")
        return None, ()
    if not (version and sha256):
        raise SiteError("site file: [slurm] needs both version and sha256, or neither")
    if not isinstance(steps, list):
        raise SiteError("site file: slurm.steps must be a list of \"<version>:<sha256>\" strings")
    pairs = []
    for entry in steps:
        if not isinstance(entry, str) or entry.count(":") != 1:
            raise SiteError(f"site file: slurm.steps entry {entry!r}; expected \"<version>:<sha256>\"")
        pairs.append(_release(*entry.split(":"), "slurm.steps entry "))
    target = _release(version, sha256, "slurm.")
    order = [tuple(map(int, v.split("."))) for v, _ in (*pairs, target)]
    if any(a >= b for a, b in zip(order, order[1:])):
        raise SiteError("site file: slurm.steps must be in ascending order of release, each older than slurm.version "
                        f"(got {', '.join(v for v, _ in (*pairs, target))})")
    return target, tuple(pairs)


def _parse_user(raw: Any) -> UserMode:
    defaults = {f.name: f.default for f in fields(UserMode)}
    t = _table(raw, "user", set(), defaults)
    for key in ("account", "home", "root", "shell_env_file", "build_image", "db_image", "db_buffer_pool", "db_log_file"):
        if not isinstance(t[key], str):
            raise SiteError(f"site file: user.{key} = {t[key]!r}; expected a string")
    for key in ("home", "root", "shell_env_file"):
        if t[key] and not t[key].startswith("/"):
            raise SiteError(f"site file: user.{key} = {t[key]!r}; expected an absolute path (or leave it out)")
    ports = {key: t[key] for key in ("ctld_port", "slurmd_port", "dbd_port", "db_port")}
    for key, port in ports.items():
        if type(port) is not int or not MIN_USER_PORT <= port <= MAX_PORT:
            raise SiteError(f"site file: user.{key} = {port!r}; expected a port from {MIN_USER_PORT} to {MAX_PORT} "
                            "(below that needs root)")
    if len(set(ports.values())) != len(ports):
        raise SiteError(f"site file: [user] ports must differ from each other, got {ports}")
    for key in ("uid", "db_lock_wait_s", "build_jobs"):
        if type(t[key]) is not int or t[key] < 0:
            raise SiteError(f"site file: user.{key} = {t[key]!r}; expected a whole number, 0 or more")
    bundle = t["bundle_libraries"]
    if not isinstance(bundle, list | tuple) or not all(isinstance(b, str) and b for b in bundle):
        raise SiteError("site file: user.bundle_libraries must be a list of library file names (globs allowed), in addition to the ones the build derives")
    return UserMode(
        t["account"], t["uid"], t["home"], t["root"], t["ctld_port"], t["slurmd_port"], t["dbd_port"], t["db_port"],
        _enum(ContainerRuntime, t["container_runtime"], "user.container_runtime"), t["shell_env_file"],
        _enum(UserAuth, t["auth"], "user.auth"), t["build_image"], t["db_image"], t["db_buffer_pool"], t["db_log_file"],
        t["db_lock_wait_s"], tuple(bundle), t["build_jobs"],
    )


def parse(raw: dict[str, Any]) -> Site:
    top = _table(
        raw,
        "top level",
        {"name", "nodes"},
        {
            "cluster_name": None,
            "account": "gpujobs",
            "state_dir": "/var/lib/gpujobs",
            "install_dir": "/opt/gpujobs",
            "admin_group": "gpujobs-admin",
            "unified_memory": False,
            "lease": None,
            "service": None,
            "remote": {},
            "outside": {},
            "storage": {},
            "slurm": None,
            "health_check": None,
            "maintenance": None,
            "self_update": None,
            "slurm_release": None,
            "shared_state": False,
            "node_python": "/usr/bin/python3",
            "requeue_delay_s": 60,
            "sharing_memory_fraction": None,
            "cpus_from_history": Policy.RECOMMEND.value,
            "memory_from_size": Policy.RECOMMEND.value,
            "sharing_from_history": Policy.RECOMMEND.value,
            "require_check": Policy.RECOMMEND.value,
            "say_where": SayWhere.OFF.value,
            "idle_alternative": "",
            "part_time_group": "",
            "pause_lower_levels": False,
            "fill_fast_cores": False,
            "priority_users": {},
            "refuse_jobs": [],
            "gpu_check_hint": None,
            "reading": None,
            "short_jobs": None,
            "hostguard": False,
            "dgx_gate": False,
            "mode": InstallMode.SYSTEM.value,
            "user": {},
            "constrain_devices": None,  # None: on in system mode (a job sees only its GPUs), off in user mode (no cgroups)
            "job_swap_percent": None,
            "metrics": {},
            "portal": {},
            "notify_command": [],
            "tuning": {},
        },
    )
    m = _table(
        top["metrics"],
        "metrics",
        set(),
        {"mode": "off", "prometheus_url": "", "grafana_url": "", "grafana_port": 3000, "retention_days": 365,
         "allow_from": []},
    )
    p = _table(
        top["portal"],
        "portal",
        set(),
        {
            "mode": "off",
            "auth": "dex-local",
            "server_name": "",
            "tls_cert": "",
            "tls_key": "",
            "auth_settings": {},
            "session_days": 0,
            "allow_from": [],
        },
    )
    if not isinstance(p["session_days"], int) or isinstance(p["session_days"], bool) or p["session_days"] < 0:
        raise SiteError(f"site file: portal.session_days = {p['session_days']!r}; expected a whole number of days, 0 or more")
    remotes = _parse_remotes(top["remote"])
    storages = _parse_storages(top["storage"])
    for name, found in remotes.items():
        check_storage(name, found, storages)
    if type(top["shared_state"]) is not bool:
        raise SiteError("site file: shared_state must be true or false")
    if not isinstance(top["node_python"], str) or not top["node_python"].startswith("/"):
        raise SiteError(f"site file: node_python = {top['node_python']!r}; expected an absolute path")
    if type(top["requeue_delay_s"]) is not int or top["requeue_delay_s"] < 1:
        raise SiteError(f"site file: requeue_delay_s = {top['requeue_delay_s']!r}; expected a whole number of seconds, 1 or more")
    fraction = top["sharing_memory_fraction"]
    if fraction is not None and (isinstance(fraction, bool) or not isinstance(fraction, int | float) or not 0 < fraction <= 1):
        raise SiteError(f"site file: sharing_memory_fraction = {fraction!r}; expected a number above 0 and at most 1")
    swap = top["job_swap_percent"]
    if swap is not None and (isinstance(swap, bool) or not isinstance(swap, int | float) or swap < 0):
        raise SiteError(f"site file: job_swap_percent = {swap!r}; expected a number of percent, 0 or more (0: no swap)")
    nodes = tuple(_parse_node(n, i) for i, n in enumerate(top["nodes"]))
    if nodes and not any(not n.part_time for n in nodes):
        raise SiteError("site file: every node is part_time; slurmctld runs on a full node, so list at least one")
    _check_part_time_group(top["part_time_group"], nodes)
    pause_lower = _pause_lower_levels(top["pause_lower_levels"], nodes)
    fill_fast = _fill_fast_cores(top["fill_fast_cores"], nodes)
    floors = _parse_priority_users(top["priority_users"])
    slurm = _parse_slurm(top["slurm"]) if top["slurm"] is not None else (None, ())
    mode = _enum(InstallMode, top["mode"], "mode")
    if mode is InstallMode.USER and slurm[0] is None:
        raise SiteError('site file: mode = "user" builds slurm from its tarball: add a [slurm] table with version and sha256')
    if mode is InstallMode.USER and sum(not n.part_time for n in nodes) != 1:
        raise SiteError('site file: mode = "user" runs one machine: list exactly one node that is not part_time')
    return Site(
        name=top["name"],
        cluster_name=top["cluster_name"] or top["name"],
        account=top["account"],
        state_dir=Path(top["state_dir"]),
        install_dir=Path(top["install_dir"]),
        admin_group=top["admin_group"],
        nodes=nodes,
        unified_memory=top["unified_memory"],
        lease=_parse_lease(top["lease"]) if top["lease"] is not None else None,
        service=_parse_service(top["service"], tuple(n for n in nodes if not n.part_time)) if top["service"] is not None else None,
        hostguard=top["hostguard"],
        dgx_gate=top["dgx_gate"],
        metrics=Metrics(
            _enum(MetricsMode, m["mode"], "metrics.mode"),
            m["prometheus_url"],
            m["grafana_url"],
            m["grafana_port"],
            m["retention_days"],
            _networks(m["allow_from"], "metrics.allow_from"),
        ),
        portal=Portal(
            _enum(PortalMode, p["mode"], "portal.mode"),
            _enum(AuthMode, p["auth"], "portal.auth"),
            p["server_name"],
            _opt_path(p["tls_cert"]),
            _opt_path(p["tls_key"]),
            dict(p["auth_settings"]),
            p["session_days"],
            _networks(p["allow_from"], "portal.allow_from"),
        ),
        notify_command=tuple(top["notify_command"]),
        slurm_build=slurm[0],
        slurm_steps=slurm[1],
        health_check=_parse_health_check(top["health_check"]) if top["health_check"] is not None else None,
        maintenance=_parse_maintenance(top["maintenance"]) if top["maintenance"] is not None else None,
        self_update=_parse_self_update(top["self_update"]) if top["self_update"] is not None else None,
        slurm_release=_parse_slurm_release(top["slurm_release"]) if top["slurm_release"] is not None else None,
        constrain_devices=mode is InstallMode.SYSTEM if top["constrain_devices"] is None else top["constrain_devices"],
        job_swap_percent=None if swap is None else float(swap),
        shared_state=top["shared_state"],
        node_python=top["node_python"],
        remotes=remotes,
        storages=storages,
        outside=_parse_outside(top["outside"], remotes),
        requeue_delay_s=top["requeue_delay_s"],
        sharing_memory_fraction=None if fraction is None else float(fraction),
        cpus_from_history=_enum(Policy, top["cpus_from_history"], "cpus_from_history"),
        memory_from_size=_enum(Policy, top["memory_from_size"], "memory_from_size"),
        sharing_from_history=_enum(Policy, top["sharing_from_history"], "sharing_from_history"),
        require_check=_enum(Policy, top["require_check"], "require_check"),
        say_where=_enum(SayWhere, top["say_where"], "say_where"),
        idle_alternative=_idle_alternative(top["idle_alternative"], remotes),
        tuning=_parse_tuning(top["tuning"]),
        part_time_group=top["part_time_group"],
        pause_lower_levels=pause_lower,
        fill_fast_cores=fill_fast,
        priority_users=floors,
        refuse_jobs=_parse_refuse_jobs(top["refuse_jobs"]),
        gpu_check_hint=_parse_check_hint(top["gpu_check_hint"]),
        reading=_parse_reading(top["reading"]),
        short_jobs=_parse_short_jobs(top["short_jobs"]),
        mode=mode,
        user=_parse_user(top["user"]),
    )


#: A plausible Unix user name (a fact of useradd's convention): `priority_users` keys are checked against it, not
#: against the system's accounts, so a file can name a user before the account exists.
#: A user name of POSIX's portable set (letters, digits, '.', '_', '-', not '-' first), which useradd accepts; a
#: trailing '$' (a Samba machine account) is allowed as useradd allows it. A fact of the systems, not a choice.
_UNIX_USER = re.compile(r"[A-Za-z0-9_.][A-Za-z0-9_.-]*\$?")
_UNIX_USER_MAX = 32  # useradd's own limit on a user name's length


def _pause_lower_levels(value: object, nodes: tuple[Node, ...]) -> bool:
    if type(value) is not bool:
        raise SiteError(f"site file: pause_lower_levels = {value!r}; expected true or false")
    if value and sum(1 for n in nodes if not n.part_time) != 1:
        raise SiteError("site file: the pause rule runs on a site with exactly one full node; remove pause_lower_levels "
                        "or list one full node")
    return value


def _fill_fast_cores(value: object, nodes: tuple[Node, ...]) -> bool:
    if type(value) is not bool:
        raise SiteError(f"site file: fill_fast_cores = {value!r}; expected true or false")
    full = [n for n in nodes if not n.part_time]
    if value and not (len(full) == 1 and full[0].fast_cpus):
        raise SiteError("site file: fill_fast_cores steers fill jobs to the fast cores of the one full node, which needs "
                        "fast_cpus (`slurm/cores.py` lists the kinds); add fast_cpus there, or remove fill_fast_cores")
    return value


def _parse_priority_users(raw: object) -> dict[str, levels.Level]:
    if not isinstance(raw, dict):
        raise SiteError("site file: [priority_users] must be a table of user = \"level\" lines")
    floors = {}
    for user, level in raw.items():
        if not isinstance(user, str) or len(user) > _UNIX_USER_MAX or not _UNIX_USER.fullmatch(user):
            raise SiteError(f"site file: [priority_users] {user!r} is not a Unix user name; use the login name "
                            "(letters, digits, '.', '_' and '-', not '-' first)")
        floors[user] = _enum(levels.Level, level, f"priority_users.{user}")
        if not levels.has_lower(floors[user]):
            raise SiteError(f"site file: [priority_users] {user} = {level!r} lifts nothing (no level is lower); "
                            "remove the line or give a higher level")
    return floors


def _job_pattern(value: object, where: str) -> re.Pattern[str]:
    if not isinstance(value, str) or not value.strip():
        raise SiteError(f"site file: {where} = {value!r}; expected a regular expression")
    try:
        return re.compile(value, re.IGNORECASE)
    except re.error as error:
        raise SiteError(f"site file: {where} = {value!r} is not a regular expression: {error}") from None


def _shown_text(value: object, where: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise SiteError(f"site file: {where} = {value!r}; expected the text the submitter is shown")
    return value


def _parse_refuse_jobs(raw: object) -> tuple[RefusedJobs, ...]:
    if not isinstance(raw, list):
        raise SiteError("site file: refuse_jobs must be [[refuse_jobs]] tables")
    rules = []
    for index, entry in enumerate(raw):
        where = f"refuse_jobs[{index}]"
        rule = _table(entry, where, {"projects", "pattern", "message"}, {"allow": None})
        projects = rule["projects"]
        if not isinstance(projects, list) or not projects or not all(isinstance(p, str) and p.strip() for p in projects):
            raise SiteError(f"site file: {where}.projects = {projects!r}; expected a list of at least one project name")
        message = _shown_text(rule["message"], f"{where}.message")
        allow = None if rule["allow"] is None else _job_pattern(rule["allow"], f"{where}.allow")
        rules.append(RefusedJobs(frozenset(projects), _job_pattern(rule["pattern"], f"{where}.pattern"), message, allow))
    return tuple(rules)


def _parse_check_hint(raw: object) -> CheckHint | None:
    if raw is None:
        return None
    hint = _table(raw, "gpu_check_hint", {"pattern", "message"}, {})
    return CheckHint(_job_pattern(hint["pattern"], "gpu_check_hint.pattern"), _shown_text(hint["message"], "gpu_check_hint.message"))


def _refuse_wrong_fields(table: str, given: dict[str, Any], *, words: tuple[str, ...], numbers: tuple[str, ...]) -> None:
    for key in words:
        if not isinstance(given[key], list) or not all(isinstance(word, str) and word.strip() for word in given[key]):
            raise SiteError(f"site file: {table}.{key} = {given[key]!r}; expected a list of words")
    for key in numbers:
        if isinstance(given[key], bool) or not isinstance(given[key], int | float) or given[key] <= 0:
            raise SiteError(f"site file: {table}.{key} = {given[key]!r}; expected a number above 0")


def _parse_short_jobs(raw: object) -> ShortJobs | None:
    if raw is None:
        return None
    given = _table(raw, "short_jobs", {"policy"}, {"under_minutes": 15, "limit_minutes": 30, "leave_out": []})
    _refuse_wrong_fields("short_jobs", given, words=("leave_out",), numbers=("under_minutes", "limit_minutes"))
    return ShortJobs(_enum(Policy, given["policy"], "short_jobs.policy"), float(given["under_minutes"]), float(given["limit_minutes"]), frozenset(given["leave_out"]))


def _parse_reading(raw: object) -> Reading | None:
    if raw is None:
        return None
    given = _table(raw, "reading", {"policy"}, {"command": [], "over_minutes": 60, "wait_minutes": 20, "keep_days": 7, "projects": [], "users": [], "leave_out": [], "stop_share": 0.25})
    _refuse_wrong_fields("reading", given, words=("command", "projects", "users", "leave_out"), numbers=("over_minutes", "wait_minutes", "keep_days", "stop_share"))
    return Reading(_enum(Policy, given["policy"], "reading.policy"), tuple(given["command"]), float(given["over_minutes"]), float(given["wait_minutes"]),
                   float(given["keep_days"]), frozenset(given["projects"]), frozenset(given["users"]), frozenset(given["leave_out"]), float(given["stop_share"]))


def _check_part_time_group(group: object, nodes: tuple[Node, ...]) -> None:
    if not isinstance(group, str):
        raise SiteError(f"site file: part_time_group = {group!r}; expected the name of a Unix group, or \"\" for every user")
    if group and not any(n.part_time for n in nodes):
        raise SiteError(f"site file: part_time_group = {group!r} but no node is part_time; "
                        "remove the key or list a part-time machine as a [[nodes]] entry with part_time = true")


def load(path: Path | None = None) -> Site:
    path = path or SITE_FILE
    try:
        raw = tomllib.loads(path.read_text())
    except FileNotFoundError:
        raise SiteError(f"no site file at {path}; {_HINT}") from None
    except tomllib.TOMLDecodeError as exc:
        raise SiteError(f"site file {path} is not valid TOML: {exc}") from None
    except (OSError, UnicodeDecodeError) as exc:
        raise SiteError(f"cannot read site file {path}: {exc}") from None
    try:
        return parse(raw)
    except (TypeError, ValueError) as exc:  # a value of the wrong kind, say a number where a path belongs
        raise SiteError(f"site file {path} has a value of the wrong kind: {exc}") from None


def is_admin(site: Site, user: str) -> bool:
    """True when `user` is in the admin group, by listed membership or as the primary group."""
    return in_group(site.admin_group, user)


def may_submit_service(site: Site, user: str) -> bool:
    """True when `user` may use the service partition (D20): its group or the admin group, as its AllowGroups."""
    return site.service is not None and (in_group(site.service.group, user) or is_admin(site, user))


def may_use_part_time(site: Site, user: str) -> bool:
    """True when `user` may use the part_time partition: any user without `part_time_group`, else its group or the admin group."""
    return not site.part_time_group or in_group(site.part_time_group, user) or is_admin(site, user)


def in_group(name: str, user: str) -> bool:
    try:
        group = grp.getgrnam(name)
        primary = pwd.getpwnam(user).pw_gid
    except KeyError:
        return False
    return user in group.gr_mem or primary == group.gr_gid
