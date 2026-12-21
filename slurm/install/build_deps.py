"""What building and running slurm needs, worked out from the settings files before anything is built (item 0).

A hand build of slurm failed five times in a row, each time on the next missing piece: a package absent from the
default repositories, a library the host lacked, a plugin never built. This module answers all of it at once.

* `named_plugins` reads the rendered slurm.conf and slurmdbd.conf and lists every plugin file the settings name.
* `needed` maps those plugins (and the daemons' HTTP listener) to slurm's configure checks and to the packages that
  satisfy each on the build container's OS.
* `required_plugin_files` is the list the checks below use; `build_problems`, `host_problems` check a finished build the same way: every plugin the settings name was built, and
  every daemon, client and named plugin loads on the host (`ldd`).

Each check returns EVERY problem it finds, never the first. Facts from the slurm 26.05.6 source, read 10 Dec 2026.
Import as `import build_deps` with `slurm/install/` on sys.path.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path


class UnsupportedOs(Exception):
    """No package list is verified for the build container's OS; the message names the OS and what was verified."""


#: The OSes whose package names were read from their own repository index (10 Dec 2026): AlmaLinux 9 (BaseOS, AppStream, CRB,
#: extras and EPEL 9, x86_64) and Ubuntu 24.04 (noble and noble-updates, main and universe, amd64; file names from
#: `Contents-amd64`). The key is `ID` plus the major `VERSION_ID` of os-release.
class BuildOs(StrEnum):
    ALMALINUX9 = "almalinux9"
    UBUNTU24 = "ubuntu24"


ALMALINUX9, UBUNTU24 = BuildOs.ALMALINUX9, BuildOs.UBUNTU24
VERIFIED_OS = tuple(BuildOs)


@dataclass(frozen=True)
class FamilySteps:
    """The shell steps of one package family inside the build container."""

    prepare: tuple[str, ...]  # run first: switch on the repositories the packages come from
    offered: str  # prints, one per line, the names among $wanted that the repositories offer (ONE command)
    install: str  # installs $wanted
    lib_dir: str  # shell expression for the folder holding shared libraries; read AFTER `install`, so it may call a tool the install brings (gcc)


FAMILIES: dict[BuildOs, FamilySteps] = {
    # EPEL (libjwt) and CRB (json-c-devel, http-parser-devel) are off in a fresh container.
    ALMALINUX9: FamilySteps(
        prepare=("dnf -y -q install epel-release dnf-plugins-core", "dnf config-manager --set-enabled crb"),
        offered="dnf -q repoquery --available --qf '%{name}\\n' $wanted",
        install="dnf -y -q install $wanted >/dev/null", lib_dir="/usr/lib64"),
    # universe (libjwt-dev, libmariadb-dev, libhwloc-dev) is on in the Ubuntu 24.04 image's sources; the index is empty until updated.
    UBUNTU24: FamilySteps(
        prepare=("export DEBIAN_FRONTEND=noninteractive", "apt-get update -qq >/dev/null"),
        offered="apt-cache pkgnames",
        install="apt-get install -y -qq --no-install-recommends $wanted >/dev/null", lib_dir="/usr/lib/$(gcc -print-multiarch)"),
}

#: Pseudo-plugin: slurmctld and slurmd load an HTTP parser at start (`src/common/http_switch.c`, `http_switch_init`) unless
#: CommunicationParameters has disable_http; with none they log "cannot create http_parser context" and answer no HTTP.
HTTP_LISTENER = "http-listener"
#: Pseudo-plugin for what every build needs.
TOOLCHAIN = "toolchain"


@dataclass(frozen=True)
class Dependency:
    """One thing slurm's configure looks for, and what it enables."""

    key: str
    needed_for: str  # what in the settings makes it necessary, with the source file that says so
    triggers: tuple[str, ...]  # plugin files (or the pseudo-plugins above) that make it required
    packages: Mapping[BuildOs, tuple[str, ...]]  # os -> build-time packages
    configure_flag: str = ""  # makes configure fail where it would otherwise silently drop the feature
    defines: tuple[str, ...] = ()  # config.h macros that prove configure found it
    plugin_files: tuple[str, ...] = ()  # files that exist only when it was found
    optional: bool = False  # kept in the build because the hand-proven one had it, not because the settings need it
    bundle: tuple[str, ...] = ()  # runtime libraries (globs) copied beside slurm: a host or a job image may lack them


#: Runtime libraries, as file-name globs in the library folder, that a host or a job image may lack. Each is the soname of
#: the library its Dependency links against (names read from the same indexes as the packages).
DEPENDENCIES: tuple[Dependency, ...] = (
    Dependency(
        "toolchain", "compiler and the build's own scripts (configure, make, tar of the .bz2, the perl and python helpers); "
        "taken from the hand build that worked on 10 Dec, not from a configure check", (TOOLCHAIN,),
        {ALMALINUX9: ("gcc", "make", "bzip2", "tar", "perl", "python3"),
         UBUNTU24: ("gcc", "make", "bzip2", "tar", "perl", "python3", "pkg-config")}),
    Dependency(
        "json-c", "auth/slurm calls serializer_required(MIME_TYPE_JSON) when it loads (src/plugins/auth/slurm/auth_slurm.c, "
        "init); serializer/json is built only WITH_JSON_PARSER (src/plugins/serializer/Makefile.am, auxdir/x_ac_json.m4); "
        "the tools read `squeue --json` and `sacct --json`; a job image rarely has libjson-c (measured 10 Dec: Ubuntu image, "
        "'serializer_required: could not find plugin for application/json')", ("auth_slurm.so", "serializer_json.so"),
        {ALMALINUX9: ("json-c-devel",), UBUNTU24: ("libjson-c-dev",)}, "--with-json", ("HAVE_JSON",), ("serializer_json.so",),
        bundle=("libjson-c.so.[0-9]*",)),
    Dependency(
        "libjwt", "auth/slurm and cred/slurm are one plugin, built only WITH_JWT (src/plugins/auth/Makefile.am, "
        "auxdir/x_ac_jwt.m4); cred/slurm is served by auth_slurm.so (src/interfaces/cred.c)", ("auth_slurm.so",),
        {ALMALINUX9: ("libjwt-devel",), UBUNTU24: ("libjwt-dev",)}, "--with-jwt", ("HAVE_JWT",), ("auth_slurm.so",),
        bundle=("libjwt.so.[0-9]*",)),
    Dependency(
        "mariadb-connector-c", "slurmdbd.conf StorageType=accounting_storage/mysql: the plugin is built only WITH_MYSQL, "
        "which configure finds through mysql_config or mariadb_config (auxdir/x_ac_databases.m4)",
        ("accounting_storage_mysql.so",), {ALMALINUX9: ("mariadb-connector-c-devel",), UBUNTU24: ("libmariadb-dev",)},
        "--with-mysql_config=/usr/bin", ("HAVE_MYSQL",), ("accounting_storage_mysql.so",), bundle=("libmariadb.so.3",)),
    Dependency(
        "http-parser", "slurmctld and slurmd start an HTTP listener (their metrics endpoints) through the http_parser plugin "
        "(src/common/http_switch.c; auxdir/x_ac_http_parser.m4); without a parser they log \"cannot create http_parser "
        "context\" at start and answer no HTTP. Skipped when CommunicationParameters has disable_http",
        (HTTP_LISTENER, "http_parser_libhttp_parser.so"), {ALMALINUX9: ("http-parser-devel",), UBUNTU24: ("libhttp-parser-dev",)},
        "--with-libhttp-parser", ("HAVE_HTTP_PARSER",), ("http_parser_libhttp_parser.so",), bundle=("libhttp_parser.so.[0-9]*",)),
    Dependency(
        "hwloc", "slurmd reads the node's sockets, cores and threads through hwloc (auxdir/x_ac_hwloc.m4, src/slurmd/common/xcpuinfo.c); "
        "without it a two-socket node is seen as 96 one-core sockets, and the DGX's core layout file (HWLOC_XMLFILE, "
        "install.py core_kind_refusals) is read only by a slurmd built with it", (TOOLCHAIN,),
        {ALMALINUX9: ("hwloc-devel",), UBUNTU24: ("libhwloc-dev",)}, "--with-hwloc", ("HAVE_HWLOC",), (),
        bundle=("libhwloc.so.[0-9]*",)),
    Dependency(
        "numa", "task/affinity's --mem-bind (src/plugins/task/affinity: HAVE_NUMA; auxdir/x_ac_affinity.m4, which only warns when "
        "libnuma is absent)", ("task_affinity.so",), {ALMALINUX9: ("numactl-devel",), UBUNTU24: ("libnuma-dev",)}, "", ("HAVE_NUMA",),
        ("task_affinity.so",), optional=True, bundle=("libnuma.so.1",)),
    Dependency(
        "lz4", "not needed by the settings: it enables `srun --compress` and `sbcast --compress` (src/common/proc_args.c, "
        "auxdir/x_ac_lz4.m4); kept because the build proven by hand on 10 Dec had it", (TOOLCHAIN,),
        {ALMALINUX9: ("lz4-devel",), UBUNTU24: ("liblz4-dev",)}, "--with-lz4", ("HAVE_LZ4",), (), optional=True),
)

#: What is left out on purpose, and what that disables: shown by the inventory so a missing feature is a stated choice.
LEFT_OUT = (
    "munge: auth/slurm needs no daemon (configure --without-munge)",
    ("hwloc is built in, but a hybrid CPU (cores of two speeds) is mis-counted by it: slurm_build.py found 12 of 22 CPUs; "
     "the site file's fast_cpus layout file is the remedy there"),
    "dbus and libbpf: slurm's cgroup/v2 plugin needs both (src/plugins/cgroup/Makefile.am); CgroupPlugin=disabled loads none",
    "libyaml, libcurl, readline, pam: serializer/yaml, jobcomp/elasticsearch and openapi, command-line editing, pam_slurm",
)

#: slurm.conf / slurmdbd.conf keys that name a plugin, and the plugin type that is the file name's first part
#: (`<type>_<name>.so`, src/plugins/<type>/<name>). A value containing "none" is no plugin (src/common/read_config.c).
PLUGIN_KEYS: dict[str, str] = {
    "AuthType": "auth", "CredType": "cred", "SchedulerType": "sched", "SelectType": "select", "PriorityType": "priority",
    "PreemptType": "preempt", "ProctrackType": "proctrack", "TaskPlugin": "task", "JobAcctGatherType": "jobacct_gather",
    "JobCompType": "jobcomp", "AccountingStorageType": "accounting_storage", "StorageType": "accounting_storage",
    "GresTypes": "gres",
}
#: Daemons and clients that must load on the host, relative to the install prefix.
DAEMONS = ("sbin/slurmctld", "sbin/slurmd", "sbin/slurmdbd", "sbin/sackd")
CLIENTS = ("bin/sbatch", "bin/srun", "bin/squeue", "bin/sinfo", "bin/sacct", "bin/sacctmgr", "bin/scontrol", "bin/scancel")
PLUGIN_DIR = "lib/slurm"
_KEY_VALUE = re.compile(r"^\s*([A-Za-z]+)\s*=\s*(\S.*?)\s*$")
_NOT_FOUND = re.compile(r"^\s*(\S+)\s*=>\s*not found\s*$", re.MULTILINE)


def _settings(text: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for line in text.splitlines():
        if (found := _KEY_VALUE.match(line.split("#", 1)[0])) and not line.lstrip().startswith("#"):
            out[found[1]] = found[2]
    return out


def named_plugins(*conf_texts: str) -> list[str]:
    """Every plugin file the settings name (`auth_slurm.so`), plus the one a named plugin loads for itself. A cred/slurm
    is the auth/slurm file (src/interfaces/cred.c); `none` names no file."""
    files: set[str] = set()
    for text in conf_texts:
        for key, value in _settings(text).items():
            if key not in PLUGIN_KEYS or re.search("none", value, re.IGNORECASE):
                continue
            for name in (n.strip() for n in value.split(",")):
                short = name.rsplit("/", 1)[-1]
                kind = "auth" if (key, short) == ("CredType", "slurm") else PLUGIN_KEYS[key]
                files.add(f"{kind}_{short}.so")
    if "auth_slurm.so" in files:
        files.add("serializer_json.so")  # serializer_required(MIME_TYPE_JSON) in auth_slurm.c init()
    return sorted(files)


#: The plugin file the daemons' HTTP listener loads (src/plugins/http_parser/Makefile.am: WITH_LIBHTTP_PARSER).
HTTP_PLUGIN = "http_parser_libhttp_parser.so"


def http_listener_wanted(*conf_texts: str) -> bool:
    return not any("disable_http" in _settings(text).get("CommunicationParameters", "") for text in conf_texts)


def required_plugin_files(*conf_texts: str) -> list[str]:
    """`named_plugins` plus the HTTP parser the daemons load unless disable_http: every file the build must have made."""
    return sorted({*named_plugins(*conf_texts), *([HTTP_PLUGIN] if http_listener_wanted(*conf_texts) else [])})


def needed(*conf_texts: str) -> list[Dependency]:
    """The dependencies the settings call for, in table order."""
    triggered = {TOOLCHAIN, *named_plugins(*conf_texts)} | ({HTTP_LISTENER} if http_listener_wanted(*conf_texts) else set())
    return [d for d in DEPENDENCIES if triggered & set(d.triggers)]


def os_key(os_release_text: str) -> str:
    """`almalinux9` from the build container's os-release (ID and the major VERSION_ID)."""
    fields = dict(re.findall(r'^(\w+)="?([^"\n]*)"?$', os_release_text, re.MULTILINE))
    return f"{fields.get('ID', 'unknown')}{fields.get('VERSION_ID', '').split('.')[0]}"


def require_verified(key: str) -> None:
    if key not in VERIFIED_OS:
        raise UnsupportedOs(
            f"no package list is verified for {key}: the names were read from the package index of "
            f"{', '.join(VERIFIED_OS)} only (AlmaLinux 9 BaseOS, AppStream, CRB, extras and EPEL; Ubuntu 24.04 noble main and "
            f"universe; 10 Dec 2026). Set [user] build_image to one of those, or read {key}'s own index and add its package "
            "names to build_deps.DEPENDENCIES and FAMILIES")


def packages(deps: Iterable[Dependency], key: str) -> list[str]:
    """Every package the dependencies need on OS `key`, once each, in table order."""
    require_verified(key)
    return list(dict.fromkeys(p for d in deps for p in d.packages[key]))


def configure_flags(deps: Iterable[Dependency]) -> list[str]:
    return [d.configure_flag for d in deps if d.configure_flag]


def configure_defines(deps: Iterable[Dependency]) -> list[str]:
    return [m for d in deps for m in d.defines]


def missing_from_query(wanted: Iterable[str], found: Iterable[str]) -> list[str]:
    """The packages asked for that the one repository query did not return."""
    return sorted(set(wanted) - set(found))


def unresolved_libraries(ldd_output: str) -> list[str]:
    """Library names `ldd` printed as `=> not found`."""
    return _NOT_FOUND.findall(ldd_output)


#: ldd's own words for a file it could not inspect (`man ldd`; glibc's rtld prints the strerror text after the file name).
_UNREADABLE = re.compile(r"(Permission denied|No such file|cannot open|not a dynamic executable|cannot read|Operation not permitted)")
#: What ldd reports for a file: its exit status and everything it printed (standard output and error together).
Ldd = Callable[[Path], tuple[int, str]]


def ldd_problems(path: Path, status: int, output: str, where: str = "this host") -> list[str]:
    """Every library a file lacks on `where`, and a failure of its own when ldd could not inspect it at all: an unreadable file is a
    gap, never a clean bill (measured 10 Dec: ldd over files a private SELinux label hid printed nothing missing)."""
    missing = [f"{path} needs {lib}, which {where} does not have" for lib in unresolved_libraries(output)]
    if missing:
        return missing
    if status != 0 or _UNREADABLE.search(output):
        return [f"{path} could not be inspected on {where} (ldd exit {status}: {output.strip().splitlines()[-1] if output.strip() else 'no output'})"]
    return []


def bundle_patterns(deps: Iterable[Dependency], extra: Iterable[str] = ()) -> list[str]:
    """The runtime libraries to copy beside slurm: those of the dependencies in use, then the site's own, once each."""
    return list(dict.fromkeys([*(b for d in deps for b in d.bundle), *extra]))


def host_files(prefix: Path, plugins: Iterable[str]) -> list[Path]:
    """What must load on the host: every daemon, every client and every plugin the settings name."""
    return [*(prefix / d for d in DAEMONS), *(prefix / c for c in CLIENTS), *(prefix / PLUGIN_DIR / p for p in plugins)]


def build_problems(prefix: Path, plugins: Iterable[str], exists: Callable[[Path], bool]) -> list[str]:
    """Every daemon, client and named plugin the build did not produce."""
    made_by = {f: d.key for d in DEPENDENCIES for f in d.plugin_files}
    return [f"{path} was not built" + (f" (configure found no library for it: {made_by[path.name]})" if path.name in made_by else "")
            for path in host_files(prefix, plugins) if not exists(path)]


def host_problems(prefix: Path, plugins: Iterable[str], ldd: Ldd, exists: Callable[[Path], bool], where: str = "this host") -> list[str]:
    """Every library any of those files needs that `where` does not give it, and every file that could not be inspected
    (checked with no LD_LIBRARY_PATH: the binaries must find their libraries through their own rpath)."""
    out: list[str] = []
    for path in host_files(prefix, plugins):
        if exists(path):  # one that does not is reported by build_problems
            out += ldd_problems(path, *ldd(path), where=where)
    return out
