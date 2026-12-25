"""Render the installed settings files for one component from the site file.

Templates are `string.Template` files under `templates/<component>/`; `render` returns every file the component
installs, keyed by its absolute target path. Substitution is strict: a placeholder with no value is an error.
Import as `import render` with `slurm/install/` on sys.path (standalone drivers, not a package).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from string import Template
from typing import TYPE_CHECKING

from site_config import FILL_GRES

if TYPE_CHECKING:
    from collections.abc import Iterable

    from site_config import Node, Site

TEMPLATES = Path(__file__).resolve().parent / "templates"
UNITS = ("slurmctld", "slurmd", "munge", "slurmdbd")
DROPIN = "10-restart-protect.conf"
#: The controller's order after its accounting. The port is slurm's own default (slurmdbd.conf(5), DbdPort), which our slurmdbd.conf keeps;
#: the wait stays below systemd's own limit for a start (90 s).
AFTER_ACCOUNTING = "20-after-accounting.conf"
ACCOUNTING_PORT, ACCOUNTING_WAIT_S = 6819, 60
FILE_MODE = 0o644
#: In the first line of every slurm.conf this installer writes: a slurm.conf without it was set up by someone else.
RENDERED_MARK = "Rendered from the site file by slurm/install/render.py"
EXEC_MODE = 0o755
SECRET_MODE = 0o600
#: slurm's SlurmUser; `templates/slurm/slurm.conf` sets the same name.
SLURM_USER = "slurm"
#: The part-time nodes' NodeName lines live in their own file, which slurm.conf includes (no path, so configless ships it):
#: the agent rewrites it when an admin changes a machine's memory or kept cores on the page (agent.py, B4).
PART_TIME_CONF = "part_time_nodes.conf"
PART_TIME_CONF_PATH = f"/etc/slurm/{PART_TIME_CONF}"
#: SlurmUser's ssh key (under the state dir) for the read-only copy of a part-time machine's job state (B5b).
COPY_KEY = "agent/ssh/id_ed25519"


@dataclass(frozen=True)
class FileSpec:
    content: str
    mode: int
    owner: str


def ip_filter_lines(networks: tuple[str, ...]) -> str:
    """systemd lines that drop every packet of a service except to and from localhost and `networks` (empty: none).

    `man systemd.resource-control`, IPAddressAllow=: the allow list is checked first, then IPAddressDeny=. It filters
    both directions, so a service that connects out (Apache to its own server name) needs that address listed too.
    """
    if not networks:
        return ""
    return f"IPAddressDeny=any\nIPAddressAllow=localhost {' '.join(networks)}\n"


#: Networks that are not the public internet: RFC 1918, RFC 6598 (carrier NAT, which Tailscale uses), link-local, RFC 4193.
PRIVATE_NETWORKS = ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "100.64.0.0/10", "169.254.0.0/16", "fc00::/7", "fe80::/10")


def outbound_filter_lines(networks: Iterable[str]) -> str:
    """`ip_filter_lines` for a service that must also reach the public internet: private networks stay closed in both
    directions except `networks`. The filter cannot tell directions apart, so such a service must listen on loopback only."""
    return f"IPAddressDeny={' '.join(PRIVATE_NETWORKS)}\nIPAddressAllow={' '.join(['localhost', *networks])}\n"


def accounting_wait_line(port: int) -> str:
    """The line of slurmctld's unit that holds its start until slurmdbd answers on `port` (why: `AFTER_ACCOUNTING`'s template)."""
    return (f"ExecStartPre=-/usr/bin/timeout {ACCOUNTING_WAIT_S} /bin/bash -c "
            f"'until (: < /dev/tcp/localhost/{port}) 2>/dev/null; do sleep 0.5; done'\n")


def template(component: str, name: str) -> Template:
    return Template((TEMPLATES / component / name).read_text())


def _node_line(node: Node, fill: bool) -> str:
    # gres.conf(5) / slurm.conf(5) typed form: Gres=gpu:<type>:<count> (slurm.conf(5) example "Gres=gpu:tesla:1").
    kinds = [f"gpu:{node.gpus[0].type}:{len(node.gpus)}"] if node.gpus else []
    kinds += [f"shard:{node.shards}"] if node.shards else []  # the node's shards, summed over its sharing cards
    kinds += [f"{FILL_GRES}:{node.fill_slots}"] if fill else []  # fill_fast_cores (Node.fill_slots)
    gres = f" Gres={','.join(kinds)}" if kinds else ""
    address = f" NodeAddr={node.address}" if node.part_time else ""
    spec = f" CpuSpecList={node.keep_cpus}" if node.keep_cpus else ""
    spec += f" MemSpecLimit={node.mem_spec_limit_mb}" if node.mem_spec_limit_mb is not None else ""
    sockets, per_socket = node.sockets
    return (
        f"NodeName={node.name}{address} CPUs={node.cpus} Boards=1 SocketsPerBoard={sockets} CoresPerSocket={per_socket} "
        f"ThreadsPerCore=1 RealMemory={node.real_memory_mb}{spec}{gres} State=UNKNOWN\n"
    )


def _gres_lines(site: Site) -> str:
    """gres.conf lines: one per GPU with its Type (gres.conf(5) example: "Name=gpu Type=tesla File=/dev/nvidia1 COREs=2,3"),
    and for a sharing card a `Name=shard Count=<its shards>` line on the same device file (slurm copies Type and Cores)."""
    lines = ""
    if any(n.fast_cpus for n in site.nodes):  # NVML's GPU detection fails under a layout file; every GPU is listed below
        lines += "# The GPUs are listed by hand: detecting them through NVML fails when slurmd reads a layout file (D46).\nAutoDetect=off\n"
    for n in site.nodes:
        cores = f" Cores={n.fast_socket_cores}" if n.fast_cpus else ""  # D46: the card is bound to the fast cores
        for g in n.gpus:
            lines += f"NodeName={n.name} Name=gpu Type={g.type} File={g.device}{cores}\n"
            if g.shards:
                lines += f"NodeName={n.name} Name=shard Count={g.shards} File={g.device}{cores}\n"
    return lines + (_fill_gres_lines(site) if site.fill_fast_cores else "")


#: The placeholder devices behind the fill resource, one per slot: slurm binds a resource to cores only when it has device
#: files (gres_filter.c skips count-only ones), and needs nothing more of them than to be character devices.
FILL_DEVICE = "/dev/gpujobs_fill"
FILL_TMPFILES = "/etc/tmpfiles.d/gpujobs-fill.conf"
PROC_DEVICES = Path("/proc/devices")
#: Character majors the kernel keeps for local use (Documentation/admin-guide/devices.txt: "60-63 char LOCAL/EXPERIMENTAL
#: USE", "120-127 char ..."): no mainline driver takes them. A local driver could; `install.py check` then shows the drift.
LOCAL_CHAR_MAJORS = (*range(120, 128), *range(60, 64))
CHAR_SECTION = "Character devices:"


def _fill_gres_lines(site: Site) -> str:
    """fill_fast_cores: the fill resource on the full node, bound to its fast socket through the placeholder device, so a
    fill job asking for it gets fast cores while they are free and slow ones when not, never waiting. Only that node: a
    resource with `File=` must have it on every node that declares it (gres.conf(5)), and jobs offered the part-time
    machines do not ask (submit.fill_request)."""
    lines = "# Fill jobs take the fast cores first: a resource bound to them that fill jobs ask for (fill_fast_cores).\n"
    for n in site.full_nodes:
        if n.fast_cpus:
            lines += f"NodeName={n.name} Name={FILL_GRES} File={FILL_DEVICE}[0-{n.fill_slots - 1}] Cores={n.fast_socket_cores}\n"
    return lines


def free_local_major(proc_devices: Path) -> int:
    """The first of `LOCAL_CHAR_MAJORS` that no driver on this machine has taken (the "Character devices:" part of
    /proc/devices). The placeholder registers nothing, so the choice stays the same from one install to the next."""
    text = proc_devices.read_text()
    if CHAR_SECTION not in text:
        raise ValueError(f"{proc_devices} has no {CHAR_SECTION!r} section, so a free device major cannot be chosen; "
                         "render on the machine that runs slurmd, or remove fill_fast_cores")
    taken: set[int] = set()
    for line in text.split(CHAR_SECTION, 1)[1].split("Block devices:")[0].splitlines():
        fields = line.split()
        if fields and fields[0].isdigit():
            taken.add(int(fields[0]))
    for major in LOCAL_CHAR_MAJORS:
        if major not in taken:
            return major
    raise ValueError(f"every character major kept for local use ({LOCAL_CHAR_MAJORS}) is taken on this machine "
                     f"({proc_devices}); fill_fast_cores needs one for its placeholder device: remove fill_fast_cores")


def fill_tmpfiles(site: Site) -> str:
    """tmpfiles.d lines that create the fill resource's placeholder devices at boot (`c+!`: at boot only, replacing
    whatever is at the path, as tmpfiles.d(5) advises for static device nodes), mode 0600 so no one can open them."""
    major = free_local_major(PROC_DEVICES)
    lines = "# Placeholder devices for the fill resource (fill_fast_cores); slurm only checks they exist. Rendered.\n"
    for n in site.full_nodes:
        if n.fast_cpus:
            lines += "".join(f"c+! {FILL_DEVICE}{i} 0600 root root - {major}:{i}\n" for i in range(n.fill_slots))
    return lines


#: The hwloc layout slurmd reads on a node with `fast_cpus` (D46), and the slurmd drop-in that points it there.
CORE_KINDS_XML = "/etc/slurm/core_kinds.xml"
CORE_KINDS_DROPIN = "/etc/systemd/system/slurmd.service.d/20-core-kinds.conf"
BYTES_PER_SLURM_MB = 2**20


HWLOC_WORD_BITS = 32  # a fact of hwloc's text format: a cpuset is written as 32-bit words, most significant first, joined by commas


def _mask(cpus: list[int]) -> str:
    """A cpuset as hwloc reads it: comma-joined 32-bit hex words. One long hex number is mis-read from the 65th CPU on (measured
    on a 96-CPU node: CPUs 64-71 all became CPU 71)."""
    value = sum(1 << cpu for cpu in cpus)
    words = []
    while value:
        words.append(value & (2**HWLOC_WORD_BITS - 1))
        value >>= HWLOC_WORD_BITS
    if not words:
        return "0x0"
    return ",".join([f"0x{words[-1]:x}", *(f"0x{word:08x}" for word in reversed(words[:-1]))])


def core_kinds_xml(node: Node) -> str:
    """An hwloc 2 layout of `node` with one package per core kind, each core keeping its OS number, so slurm sees the
    kinds as sockets and its own core numbers run socket by socket (slurmd builds its CPU map from this tree). No XML
    comment: hwloc's built-in parser, used where libhwloc-plugins (libxml2) is absent, fails on one, and slurmd then
    stops ("Failed to detect hardware correctly"); the drop-in that points slurmd here says what it is."""
    fast = node.fast_cpu_ids
    kinds = sorted([[cpu for cpu in range(node.cpus) if cpu not in fast], fast])  # hwloc orders packages by lowest CPU
    every = _mask(list(range(node.cpus)))
    sets = 'nodeset="0x1" complete_nodeset="0x1"'
    out = ['<?xml version="1.0" encoding="UTF-8"?>', '<!DOCTYPE topology SYSTEM "hwloc2.dtd">',
           '<topology version="2.0">',
           f'<object type="Machine" os_index="0" cpuset="{every}" complete_cpuset="{every}" allowed_cpuset="{every}" {sets} allowed_nodeset="0x1" gp_index="1">',
           f'<object type="NUMANode" os_index="0" cpuset="{every}" complete_cpuset="{every}" {sets} gp_index="2" '
           f'local_memory="{node.real_memory_mb * BYTES_PER_SLURM_MB}"/>']
    index = 2
    for package, cpus in enumerate(kinds):
        index += 1
        out.append(f'<object type="Package" os_index="{package}" cpuset="{_mask(cpus)}" complete_cpuset="{_mask(cpus)}" {sets} gp_index="{index}">')
        for cpu in cpus:
            one = _mask([cpu])
            out += [f'<object type="Core" os_index="{cpu}" cpuset="{one}" complete_cpuset="{one}" {sets} gp_index="{index + 1}">',
                    f'<object type="PU" os_index="{cpu}" cpuset="{one}" complete_cpuset="{one}" {sets} gp_index="{index + 2}"/>',
                    "</object>"]
            index += 2
        out.append("</object>")
    return "\n".join([*out, "</object>", "</topology>", ""])


def core_kinds_dropin(site: Site) -> str:
    """slurmd's environment: the layout file when this site's node has `fast_cpus`, else nothing (always installed, so
    taking the field out clears it on the next apply)."""
    head = "# D46: slurmd reads the core kinds as sockets from a layout file, so the GPU can be bound to the fast cores.\n[Service]\n"
    if not any(n.fast_cpus for n in site.full_nodes):
        return head + "# Not used here: no node has fast_cpus in the site file.\n"
    return head + f"Environment=HWLOC_XMLFILE={CORE_KINDS_XML}\nEnvironment=HWLOC_THISSYSTEM=1\n"


def part_time_nodes_conf(site: Site) -> str:
    """The part-time nodes' NodeName lines: the content of `part_time_nodes.conf` ("" when the site has none)."""
    if not site.part_time_nodes:
        return ""
    return ("# The part-time nodes: written by slurm/install/render.py, and by the agent when the page changes a\n"
            "# machine's memory or kept cores.\n" + "".join(_node_line(n, fill=False) for n in site.part_time_nodes))


def _part_time_include(site: Site) -> str:
    return f"# The part-time nodes are in their own file.\nInclude {PART_TIME_CONF}\n" if site.part_time_nodes else ""


def _health_lines(site: Site) -> str:
    """HealthCheck* settings when the site has `[health_check]`, and configless mode (the part-time nodes read
    slurm.conf from the controller) when it has a part-time node."""
    lines = ""
    if site.health_check:
        lines += (
            "# Every node runs the health check as root each interval; it closes and reopens the node itself.\n"
            f"HealthCheckProgram={site.install_dir}/slurm/node_check.py\n"
            f"HealthCheckInterval={site.health_check.interval_s}\n"
        )
        if site.slurm_build:  # the distribution's 23.11 does not know the key and refuses to read the file with it
            # slurm's default timeout (60 s) must stay below the interval or slurmd logs an error at every start
            lines += f"HealthCheckTimeout={min(60, site.health_check.interval_s - 5)}\n"
        lines += "HealthCheckNodeState=ANY\n"
    if site.part_time_nodes:
        lines += "# Part-time nodes fetch their settings from slurmctld (slurmd --conf-server).\nSlurmctldParameters=enable_configless\n"
    return lines


def _part_time_partition(site: Site) -> str:
    """The `part_time` partition: only the part-time nodes, never pre-empted by slurm, no per-node CPU cap."""
    if not site.part_time_nodes:
        return ""
    names = ",".join(n.name for n in site.part_time_nodes)
    groups = f" AllowGroups={site.part_time_group},{site.admin_group}" if site.part_time_group else ""
    return ("# part_time: other people's machines, lent when idle (submit.py --anywhere); node_check.py closes them.\n"
            f"PartitionName=part_time Nodes={names} PriorityTier=1 PreemptMode=OFF MaxTime=INFINITE State=UP{groups}\n")


def node_check_json(site: Site) -> str:
    """`/etc/gpujobs/node_check.json`: each node's health-check settings, keyed by node name (the render system
    writes one file per path, so the nodes share one; node_check.py reads its own hostname's entry)."""
    return json.dumps({
        n.name: {
            "node": n.name,
            "close_below_mb": n.close_below_mb,
            "push_back_below_mb": n.push_back_below_mb,
            "mains_only": n.mains_only,
            "meminfo_path": "/proc/meminfo",
            "power_supply_dir": "/sys/class/power_supply",
            "state_path": "/var/lib/gpujobs/node_check/state.json",
            "log_path": "/var/log/gpujobs/node_check.log",
            **({"reopen_after": site.health_check.reopen_after,
                "pushes_before_exclude": site.health_check.pushes_before_exclude} if site.health_check else {}),
        } for n in site.nodes
    }, indent=2) + "\n"


def _service_partition(site: Site, names: list[str]) -> str:
    """The service partition (D20), when the site has one: background services' CPU stand-ins. The agent suspends
    CPU-only jobs to make room (agent.py, step 3b). Urgent work requeues it. PriorityTier=2, the tier of `normal`: slurm
    pre-empts only strictly lower tiers, so a GPU job never requeues a service job (C3 trial, D23)."""
    if site.service is None:
        return ""
    return (
        "# service: background services' CPU stand-ins (submit.py --service); the agent suspends cpu jobs to make room.\n"
        f"PartitionName=service Nodes={','.join(names)} PriorityTier=2 PreemptMode=REQUEUE MaxTime=INFINITE State=UP "
        f"MaxCPUsPerNode={site.service.cores} AllowGroups={site.service.group},{site.admin_group}\n"
    )


#: The epilog that removes an ended job's docker containers (label `slurm-job=<id>`), named with no path on slurm.conf's
#: first `Epilog=` line, like PART_TIME_CONF: slurmd finds it beside slurm.conf, runs it before a later line's scripts
#: (Jobstats' glob), and configless (part-time) nodes are sent it at slurmd start and every `scontrol reconfigure`
#: (slurm 26.05.5 `fetch_config.c`: an Epilog not starting with "/" is pushed, mode 0755; `slurmd.c` get_extra_conf_path).
JOB_CONTAINERS_EPILOG_NAME = "gpujobs_containers.sh"
JOB_CONTAINERS_EPILOG = f"/etc/slurm/{JOB_CONTAINERS_EPILOG_NAME}"


def job_containers_epilog() -> str:
    return (TEMPLATES / "slurm" / "job-containers-epilog.sh").read_text()


def slurm_values(site: Site, extra: dict[str, str], layout) -> dict[str, str]:
    """Every placeholder of `templates/slurm/` for `site`: what is the same in both install modes, then the layout's own."""
    names = [n.name for n in site.full_nodes]  # slurmctld and the partitions' Nodes: full nodes; part-time ones have theirs
    extra_conf = extra.get("slurm_conf", "")
    return {
        "site_name": site.name,
        "head_node": names[0],
        "cluster_name": site.cluster_name,
        "partition_nodes": ",".join(names),
        # slurm.conf(5) MaxCPUsPerNode: a partition limited to a subset of the cores keeps the rest for GPU jobs
        "cpu_job_limit": f" MaxCPUsPerNode={site.cpu_job_cap}" if site.cpu_job_cap else "",
        # a bound, not a tuning: no more pre-emption candidates than cores in the pre-emptable partitions (template comment)
        "preempt_reorder_count": sum(n.cores_lent for n in site.full_nodes),
        "node_lines": "".join(_node_line(n, fill=site.fill_fast_cores) for n in site.full_nodes),
        "part_time_include": _part_time_include(site),
        "gres_lines": _gres_lines(site),
        "gres_types": ",".join(["gpu", *(["shard"] if site.sharing else []), *([FILL_GRES] if site.fill_fast_cores else [])]),
        "accounting_tres": "gres/gpu,gres/shard" if site.sharing else "gres/gpu",
        "admin_group": site.admin_group,
        "constrain_devices": "yes" if site.constrain_devices else "no",
        "swap_space": "" if site.job_swap_percent is None else
        f"ConstrainSwapSpace=yes\nAllowedSwapSpace={site.job_swap_percent:g}\n",
        "requeue_delay_s": site.requeue_delay_s,
        "service_partition": _service_partition(site, names),
        "def_mem_mb": site.default_mem_mb,
        "health_lines": _health_lines(site),
        "part_time_partition": _part_time_partition(site),
        "extra_slurm_conf": extra_conf if not extra_conf or extra_conf.endswith("\n") else extra_conf + "\n",
        "job_containers_epilog": JOB_CONTAINERS_EPILOG_NAME,
        **layout.slurm_values(site),
    }


def _slurm(site: Site, extra: dict[str, str]) -> dict[str, FileSpec]:
    import layouts  # here, not at the top: the agent's installed copy of this file has no layouts.py beside it

    layout = layouts.layout_for(site)
    if layout.user_mode:
        raise ValueError(f"render.render writes a root install's files, and this site's mode is {site.mode!r}: "
                         "user_mode.files renders the user-space install")
    values = slurm_values(site, extra, layout)
    out = {
        "/etc/slurm/slurm.conf": FileSpec(template("slurm", "slurm.conf").substitute(values), FILE_MODE, "root"),
        "/etc/slurm/cgroup.conf": FileSpec(template("slurm", "cgroup.conf").substitute(values), FILE_MODE, "root"),
        "/etc/slurm/gres.conf": FileSpec(template("slurm", "gres.conf").substitute(values), FILE_MODE, "root"),
        "/etc/slurm/slurmdbd.conf": FileSpec(
            template("slurm", "slurmdbd.conf").substitute(values), SECRET_MODE, SLURM_USER
        ),
        "/etc/mysql/mariadb.conf.d/90-slurm.cnf": FileSpec(
            template("slurm", "mariadb-slurm.cnf").substitute(values), FILE_MODE, "root"
        ),
        JOB_CONTAINERS_EPILOG: FileSpec(job_containers_epilog(), EXEC_MODE, "root"),
    }
    out[CORE_KINDS_DROPIN] = FileSpec(core_kinds_dropin(site), FILE_MODE, "root")
    for node in site.full_nodes:  # the one full node (the controller): the layout describes it and no other machine
        if node.fast_cpus:
            out[CORE_KINDS_XML] = FileSpec(core_kinds_xml(node), FILE_MODE, "root")
    if site.fill_fast_cores:
        out[FILL_TMPFILES] = FileSpec(fill_tmpfiles(site), FILE_MODE, "root")
    if site.part_time_nodes:  # owned by SlurmUser: the agent, which runs as it, rewrites the file in place
        out[PART_TIME_CONF_PATH] = FileSpec(part_time_nodes_conf(site), FILE_MODE, SLURM_USER)
    out[f"/etc/systemd/system/slurmctld.service.d/{AFTER_ACCOUNTING}"] = FileSpec(
        template("slurm", AFTER_ACCOUNTING).substitute(
            wait_line=accounting_wait_line(ACCOUNTING_PORT), accounting_wait_s=ACCOUNTING_WAIT_S), FILE_MODE, "root")
    dropin = template("slurm", DROPIN).substitute(values)
    for unit in UNITS:
        out[f"/etc/systemd/system/{unit}.service.d/{DROPIN}"] = FileSpec(dropin, FILE_MODE, "root")
    return out


_COMPONENTS = {"slurm": _slurm}


def render(site: Site, component: str, extra: dict[str, str] | None = None) -> dict[str, FileSpec]:
    """Every file `component` installs for `site`, keyed by absolute target path."""
    try:
        build = _COMPONENTS[component]
    except KeyError:
        raise ValueError(f"unknown component {component!r}; known: {', '.join(_COMPONENTS)}") from None
    return build(site, extra or {})
