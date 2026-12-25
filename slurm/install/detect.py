"""Print a draft site file (TOML) for this machine, from read-only probes.

Usage: python3 slurm/install/detect.py [--reserve-mb N]
"""

import argparse
import grp
import os
import re
import socket
import subprocess
import sys
from collections.abc import Callable, Mapping
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # slurm/, a standalone driver like footprint.py

import cores  # noqa: E402 - path set just above
import site_config  # noqa: E402
import host_memory  # noqa: E402 - path set just above

DEFAULT_RESERVE_MB = 12288  # the host memory guard's 12 GiB
RESERVE_SHARE = 4  # ... but no more than this part of a small machine, or nothing would be left for jobs
NO_VALUE = "[N/A]"
GPU_QUERY = ["nvidia-smi", "--query-gpu=index,uuid,name,memory.total", "--format=csv,noheader"]

Runner = Callable[[list[str]], str | None]


def run_command(argv: list[str]) -> str | None:
    """stdout of a read-only command, or None when it is missing or fails."""
    try:
        done = subprocess.run(argv, capture_output=True, text=True, timeout=30, check=True)
    except (OSError, subprocess.SubprocessError):
        return None
    return done.stdout


def parse_mem_total_mb(meminfo: str) -> int:
    """MemTotal in slurm's MB (2^20 bytes)."""
    return host_memory.meminfo_text(meminfo)["MemTotal"] // host_memory.SLURM_MB


def parse_gpus(csv_text: str) -> list[dict]:
    """Rows of `index, uuid, name, memory.total`; memory is kept as text."""
    gpus = []
    for line in csv_text.strip().splitlines():
        index, uuid, name, memory = (field.strip() for field in line.split(",", 3))
        gpus.append({
            "index": int(index),
            "uuid": uuid,
            "device": f"/dev/nvidia{index}",
            "type": name.lower().replace(" ", "-"),
            "memory": memory,
        })
    return gpus


def is_unified_memory(gpus: list[dict]) -> bool:
    return bool(gpus) and all(gpu["memory"] == NO_VALUE for gpu in gpus)


def parse_os_name(os_release: str) -> str:
    match = re.search(r'^PRETTY_NAME="?([^"\n]*)"?', os_release, re.MULTILINE)
    return match.group(1) if match else "unknown"


def probe_gpus(run: Runner) -> list[dict]:
    out = run(GPU_QUERY)
    return parse_gpus(out) if out else []


def quote(value: str) -> str:
    return '"' + value.replace("\\", "\\\\").replace('"', '\\"') + '"'


SUDO_CHECK = ["sudo", "-n", "true"]
USER_MODE_NOTE = (
    "# This account has no root and no passwordless sudo, so the draft is for the user-space install (mode = \"user\"):\n"
    "# slurm is built from SchedMD's tarball in a rootless container and runs as this account under its own folders.\n"
    "# If you do have root and sudo only asks for your password, draft again: `sudo python3 slurm/install/install.py detect > site.toml`.\n"
    "# Fill in [slurm] (the release and the sha256 of its tarball), then `install.py apply`. README, \"Installing without admin rights\".\n"
)


def primary_group() -> str:
    """The name of the running account's primary group; "" when its gid has no name."""
    try:
        return grp.getgrgid(os.getgid()).gr_name
    except KeyError:
        return ""


def probe_user_mode(run: Runner, euid: int | None = None) -> bool:
    """True when this account can install only for itself: not root, and no passwordless sudo (`sudo -n true` fails)."""
    return (os.geteuid() if euid is None else euid) != 0 and run(SUDO_CHECK) is None


def render(
    *, hostname: str, cpus: int, real_memory_mb: int, gpus: list[dict], slurm_version: str, os_name: str,
    core_groups: Mapping[int, list[int]] | None = None, user_mode: bool = False, home: str = "", account_group: str = "",
) -> str:
    lines = [
        f"# Draft site file for {hostname}, from detect.py. Review before installing.",
        f"# OS: {os_name}",
        f"# Slurm: {slurm_version}",
        *([USER_MODE_NOTE.rstrip("\n")] if user_mode else []),
        f"name = {quote(hostname)}",
        *(['mode = "user"', f'state_dir = {quote(home + "/slurm/gpujobs")}', "constrain_devices = false"] if user_mode else
          ['state_dir = "/var/lib/gpujobs"', 'install_dir = "/opt/gpujobs"']),
        # a root install's admin group is made by the installer; an account cannot make one, so its own group is the draft's
        f"admin_group = {quote(account_group)}" if user_mode and account_group else 'admin_group = "gpujobs-admin"',
        f"unified_memory = {str(is_unified_memory(gpus)).lower()}",
        "hostguard = false",
        "dgx_gate = false",
        "notify_command = []",
        "",
        "[[nodes]]",
        f"name = {quote(hostname)}",
        f"cpus = {cpus}",
        f"real_memory_mb = {real_memory_mb}",
    ]
    for mhz, group in (core_groups or {}).items():  # only given when the cores differ
        lines.append(f"# top speed {mhz} MHz: {len(group)} cores ({cores.cpu_list(group)})")
    kinds = list((core_groups or {}).values())
    if gpus and len(kinds) == site_config.CORE_KINDS and len(kinds[0]) == len(kinds[1]) and sum(map(len, kinds)) == cpus:
        lines += ["# the GPU is bound to the fast cores, and a GPU job holds only the cores it asks for (D46)",
                  f"fast_cpus = {quote(cores.cpu_list(kinds[-1]))}"]
    elif core_groups:
        lines.append("# slurm hands cores out without telling these apart; `slurm/cores.py` lists them, each run records which it got")
    if not gpus:
        lines.append("# no GPUs detected (nvidia-smi missing or listed none)")
    for gpu in gpus:
        lines += [
            "",
            "[[nodes.gpus]]",
            f"index = {gpu['index']}",
            f"uuid = {quote(gpu['uuid'])}",
            f"device = {quote(gpu['device'])}",
            f"type = {quote(gpu['type'])}",
        ]
    lines += ["", "[metrics]", 'mode = "off"', "", "[portal]", 'mode = "off"',
              'auth = "dex-local"', 'server_name = ""', ""]
    if user_mode:
        lines += ["# user mode builds this release: take its sha256 from SchedMD's download page",
                  "# [slurm]", '# version = "26.05.6"', '# sha256 = ""', ""]
    return "\n".join(lines)


def detect(
    run: Runner = run_command,
    meminfo_path: Path = Path("/proc/meminfo"),
    os_release_path: Path = Path("/etc/os-release"),
    hostname: str | None = None,
    cpus: int | None = None,
    reserve_mb: int | None = None,
    cpu_root: Path = cores.CPU_ROOT,
    user_mode: bool | None = None,
    home: str | None = None,
    group: str | None = None,
) -> str:
    speeds = cores.CoreSpeeds.read(cpu_root)
    total_mb = parse_mem_total_mb(meminfo_path.read_text())
    os_text = os_release_path.read_text() if os_release_path.exists() else ""
    return render(
        hostname=hostname or socket.gethostname(),
        cpus=cpus or os.cpu_count() or 1,
        real_memory_mb=total_mb - (min(DEFAULT_RESERVE_MB, total_mb // RESERVE_SHARE) if reserve_mb is None else reserve_mb),
        gpus=probe_gpus(run),
        slurm_version=(run(["sinfo", "-V"]) or "not found").strip(),
        os_name=parse_os_name(os_text),
        core_groups=speeds.groups() if speeds.mixed else None,
        user_mode=probe_user_mode(run) if user_mode is None else user_mode,
        home=home if home is not None else str(Path.home()),
        account_group=group if group is not None else primary_group(),
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reserve-mb", type=int, default=None,
                        help="memory left to the host, subtracted from MemTotal (default 12288, or a quarter of a machine with less than four times that)")
    args = parser.parse_args(argv)
    sys.stdout.write(detect(reserve_mb=args.reserve_mb))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
