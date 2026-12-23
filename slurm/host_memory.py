"""This host's memory as `/proc/meminfo` reports it, in bytes.

Kept apart from `gpu_jobs`, which reads the site file when it is imported: the installer's `detect` parses meminfo on a
machine that has no site file yet. `gpu_jobs` re-exports these names for the tools.
"""

from __future__ import annotations

from pathlib import Path

KB_BYTES = 1024  # meminfo's "kB" is 2^10 bytes
SLURM_MB = 2**20  # slurm's "MB" (RealMemory, `--mem`, memory limits) is 2^20 bytes
MEMINFO = Path("/proc/meminfo")


def meminfo_text(text: str) -> dict[str, int]:
    """Every `Key: N kB` line of `/proc/meminfo` text, in bytes. Raises ValueError when MemTotal or MemAvailable is
    missing (an unreadable host is unknown, never zero)."""
    found: dict[str, int] = {}
    for line in text.splitlines():
        key, _, rest = line.partition(":")
        number, _, unit = rest.strip().partition(" ")
        if unit.strip() == "kB" and number.isdigit():
            found[key] = int(number) * KB_BYTES
    if not {"MemTotal", "MemAvailable"} <= found.keys():
        raise ValueError("meminfo has no MemTotal or no MemAvailable line")
    return found


def meminfo(path: Path = MEMINFO) -> dict[str, int]:
    """`meminfo_text` of a meminfo file."""
    return meminfo_text(path.read_text(encoding="ascii"))


#: Every use of memory the kernel itself accounts for (proc(5)). What a GPU driver takes on a unified pool is in none.
ACCOUNTED = ("MemFree", "Buffers", "Cached", "SReclaimable", "SUnreclaim", "AnonPages", "KernelStack", "PageTables")


def unaccounted(memory: dict[str, int]) -> int:
    """Bytes in use that the kernel puts under no heading: on a unified pool the GPU driver's, card memory included.

    It answers when `nvidia-smi` does not. Over 16,537 recorded minutes on a GB10 it ran a median 1.7 GB above
    `nvidia-smi`'s figure for the jobs (2026-12-23), so read its growth, not its level. Used swap is taken off because
    swap can be compressed memory (zram), whose pages are under no heading either."""
    swapped = memory.get("SwapTotal", 0) - memory.get("SwapFree", 0)
    return memory["MemTotal"] - sum(memory.get(key, 0) for key in ACCOUNTED) - swapped
