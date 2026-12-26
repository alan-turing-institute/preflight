"""What each machine is made of and how fast it is: read by the tools and measured by one short job, never typed.

`measure.py` runs on the machine and prints its facts and its times; `measuring.py` queues it and hands its result to `save`. One
file per machine: `STATE_DIR/measured/` for the machines of the site file, which only admins may write, and
`<user state>/gpujobs/measured/` for a user's own, which nobody else is to see (D67). A kind of machine at a service is kept under
the service's kind (`colab@T4`), whoever's account measured it.

`figures` finds what is known of a machine: its own record, else for the GPU the one of a machine with the same GPU, and for the
cores the one of a machine with the same processor.
"""

from __future__ import annotations

import functools
import json
import math
import re
import time
import tomllib
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path

import fetch_record
import gpu_jobs
import measure
import site_config

MEASURED = "measured"  # the folder's name, in either place
KIB = 1024
GB = 10**9
MHZ_PER_GHZ = 1000
#: `lspci` classes of a graphics card, and the makers whose cards compute; the others are a server's own small display chip.
DISPLAYS = ("VGA compatible controller", "3D controller", "Display controller")
GPU_MAKERS = ("NVIDIA", "Advanced Micro Devices", "Intel")
#: What a processor's name carries beside the name.
NAME_NOISE = re.compile(r"\((?:R|TM|r|tm)\)|\bCPU\b|\bProcessor\b|@.*$")
BASE_CLOCK = re.compile(r"@\s*([\d.]+)\s*GHz")
#: The processors `lscpu` may name that packages are built for.
ARCHITECTURE = re.compile(r"^Architecture:\s*(x86_64|aarch64)\s*$", re.MULTILINE)
#: Rounds that differ by more than this say that others worked on the machine meanwhile.
DISTURBED = 1.25
DAY_S = 86400
#: What reading a result that is damaged, or that a machine made up, may raise.
DAMAGED = (KeyError, ValueError, TypeError, AttributeError, OverflowError)


@dataclass(frozen=True)
class CoreKind:
    """Cores of one kind, alike in name and speed."""

    number: int
    threads: int  # CPUs the system makes of them
    name: str
    ghz: float | None  # the top speed; with `base`, the clock its name gives (a virtual machine tells no top speed)
    base: bool = False


@dataclass(frozen=True)
class Facts:
    """What a machine is made of."""

    cores: tuple[CoreKind, ...] = ()  # the fastest kind first
    memory_gb: float = 0.0
    cards: tuple[gpu_jobs.Card, ...] = ()
    other_gpu: str = ""  # a GPU `nvidia-smi` does not know, by the name on the bus
    system: str = ""  # "x86_64-linux", "aarch64-linux", "aarch64-darwin"; "": not told


@dataclass(frozen=True)
class OnGpu:
    """Milliseconds a training step, and what the GPU reads and writes in its memory a second."""

    name: str
    small_ms: float
    large_ms: float
    gb_s: float


@dataclass(frozen=True)
class OnCores:
    cores: int  # timed together
    small_ms: float
    one_core_ms: Mapping[str, float]  # what one core alone takes for the same work, by the top speed of its kind in MHz


@dataclass(frozen=True)
class Record:
    """One measurement of one machine."""

    machine: str  # what it is kept under (`key`)
    identity: str  # `identity` of the machine at the time: a name may be given to another one later
    at: float
    facts: Facts
    copy_cores: int
    copy_gb_s: float
    torch: str = ""
    torch_package: str = ""  # the version as its Python tells it without loading it
    gpu: OnGpu | None = None
    cores: OnCores | None = None
    spread: float = 1.0  # the slowest round over the best one
    problem: str = ""  # why a part is missing
    seen: Mapping[str, str] = field(default_factory=dict)  # what was known of the machine without a job when the timing was queued (`measuring.now_there`)


@dataclass(frozen=True)
class Figures:
    """What is known of one machine, and on which machine each part was measured."""

    facts: Facts | None = None
    own: Record | None = None
    gpu: Record | None = None  # the record its GPU's times are from
    cores: Record | None = None  # the record its cores' times and its memory's speed are from


@dataclass(frozen=True)
class Published:
    """What others have published of a GPU; None and "" where nobody has."""

    memory_gb_s: float | None = None  # the maker's stated maximum
    memory_source: str = ""
    tokens_s: float | None = None  # text a language model writes on it a second
    tokens_source: str = ""


@functools.cache
def published() -> Mapping[str, Published]:
    """By the name the GPU's own tool gives it."""
    return {name: Published(**said) for name, said in tomllib.loads(site_config.PUBLISHED.read_text(encoding="utf-8")).items()}


# -- reading what the machine said --------------------------------------------------------------------------------------


def _named(text: str) -> list[tuple[str, int]]:
    """Each kind of processor `lscpu` names, with its top speed in MHz (0: not told)."""
    found: list[tuple[str, int]] = []
    for line in text.splitlines():
        key, _, value = line.partition(":")
        if key.strip() == "Model name":
            found.append((value.strip(), 0))
        elif key.strip() == "CPU max MHz" and found:
            found[-1] = (found[-1][0], int(float(value)))
    return found


def _clean(name: str) -> str:
    return " ".join(NAME_NOISE.sub(" ", name).split())


def core_kinds(table: str, text: str) -> tuple[CoreKind, ...]:
    """The kinds of core of `measure.FACTS["cores"]` and `["lscpu"]`, the fastest first."""
    named, kinds, cores = _named(text), {}, measure.cores_table(table).values()
    kind = measure.kinds(mhz for _, _, mhz in cores)
    for core, socket, mhz in cores:
        kinds.setdefault(kind[mhz], []).append((core, socket))
    found = []
    for mhz, cpus in sorted(kinds.items(), reverse=True):
        name = next((one for one, top in named if top and top == mhz), "") or " / ".join(dict.fromkeys(one for one, _ in named))
        clock = BASE_CLOCK.search(name)
        found.append(CoreKind(len(set(cpus)), len(cpus), _clean(name), mhz / MHZ_PER_GHZ if mhz else float(clock[1]) if clock else None, not mhz and bool(clock)))
    return tuple(found)


def _other_gpu(devices: str) -> str:
    """The first computing GPU on the bus, by the name in its brackets."""
    for line in devices.splitlines():
        kind, colon, name = line.partition(" ")[2].partition(": ")
        if colon and kind in DISPLAYS and name.startswith(GPU_MAKERS):
            inside = re.findall(r"\[([^\]]+)\]", name)
            return inside[-1] if inside else re.sub(r"\s*\(rev \w+\)$", "", name)
    return ""


def _mac(said: str, displays: str) -> Facts:
    """macOS tells the chip, the cores of each kind (level 0 the fastest) and the memory, but no clock."""
    told = dict(line.partition(": ")[::2] for line in said.splitlines())
    chip, gpu_cores = told.get("machdep.cpu.brand_string", ""), re.search(r"Total Number of Cores: (\d+)", displays)
    kinds = (int(told.get(f"hw.perflevel{level}.physicalcpu", 0)) for level in (0, 1))
    return Facts(tuple(CoreKind(number, number, f"{chip} {kind}", None) for number, kind in zip(kinds, ("performance", "efficiency"), strict=True) if number),
                 int(told.get("hw.memsize", 0)) / GB, (), f"{chip} GPU{f' ({gpu_cores[1]} cores)' if gpu_cores else ''}",
                 f"{'aarch64' if chip.startswith('Apple') else 'x86_64'}-darwin")


def facts(raw: Mapping[str, str]) -> Facts:
    """`measure.FACTS`'s output, by name; a part that did not answer stays empty."""
    if raw.get("mac"):
        return _mac(raw["mac"], raw.get("mac_gpu", ""))
    memory = re.search(r"MemTotal:\s*(\d+) kB", raw.get("memory", ""))
    cards = gpu_jobs.parse_cards(raw.get("cards", ""))
    architecture = ARCHITECTURE.search(raw.get("lscpu", ""))
    return Facts(core_kinds(raw.get("cores", ""), raw.get("lscpu", "")), int(memory[1]) * KIB / GB if memory else 0.0, cards,
                 "" if cards else _other_gpu(raw.get("devices", "")),
                 f"{architecture[1]}-linux" if architecture else "")


def here() -> Facts:
    """This machine's facts, read now."""
    return facts({name: measure.told(argv) for name, argv in measure.FACTS.items()})


# -- records ------------------------------------------------------------------------------------------------------------


def _time(value: object) -> float:
    """A measured figure: a finite number above 0, or the record is damaged."""
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{value!r} is no measured figure")
    return float(value)


def record(machine: str, identity: str, raw: Mapping[str, object]) -> Record:
    """What `measure.py` printed, checked; raises one of `DAMAGED` when it is not that."""
    if raw["schema"] != measure.SCHEMA:
        raise ValueError(f"schema {raw['schema']!r}")
    if _time(raw["at"]) > time.time() + DAY_S:
        raise ValueError(f"it is dated {raw['at']!r}, which is still to come")
    copy, gpu, cores = raw["copy"], raw.get("gpu"), raw.get("cpu")
    return Record(
        machine, identity, _time(raw["at"]), facts({str(k): str(v) for k, v in raw["facts"].items()}), int(_time(copy["cores"])), _time(copy["gb_s"]),
        str(raw.get("torch", "")), str(raw.get("torch_package", "")),
        OnGpu(str(gpu["name"]), _time(gpu["small_ms"]), _time(gpu["large_ms"]), _time(gpu["gb_s"])) if gpu else None,
        OnCores(int(_time(cores["cores"])), _time(cores["small_ms"]), 
                {str(k): _time(v) * measure.CORES for k, v in cores["one_core_ms"].items()}) if cores else None,  # it was timed on its share of the work
        max(_time((part or {}).get("spread", 1.0)) for part in (gpu, cores)), str(raw.get("problem", "")),
        {str(k): str(v) for k, v in raw.get("seen", {}).items()})


def key(name: str, machine: site_config.Node | site_config.Remote | site_config.Outside, accelerator: str = "") -> str:
    """What a machine's record is kept under."""
    return f"{machine.kind}@{accelerator}" if isinstance(machine, site_config.Outside) else name


def identity(name: str, machine: site_config.Node | site_config.Remote | site_config.Outside, accelerator: str = "") -> str:
    """Which machine a record speaks of, whatever it is called later."""
    return machine.host if isinstance(machine, site_config.Remote) else key(name, machine, accelerator)


def shared() -> Path:
    return gpu_jobs.STATE_DIR / MEASURED


def private() -> Path:
    return fetch_record.user_state_home() / "gpujobs" / MEASURED


def save(folder: Path, machine: str, identity: str, raw: Mapping[str, object]) -> Record:
    """Keep a measurement, in place of the machine's last one; raises as `record` does, and OSError."""
    found = record(machine, identity, raw)
    folder.mkdir(parents=True, exist_ok=True, mode=fetch_record.PRIVATE_DIR)  # `shared` was made by the installer, with its own rights
    gpu_jobs.write_json(folder / f"{machine}.json", {**raw, "machine": machine, "identity": identity})
    return found


def load(folders: Iterable[Path] = ()) -> tuple[Record, ...]:
    """Every record this user may read, the newest first. A file that is none is left out: the machine then counts as not measured."""
    found = []
    for folder in folders or (shared(), private()):
        for path in folder.glob("*.json"):
            raw = gpu_jobs.read_json(path) or {}
            try:
                found.append(record(str(raw["machine"]), str(raw["identity"]), raw))
            except DAMAGED:
                continue
    return tuple(sorted(found, key=lambda one: -one.at))


# -- finding ------------------------------------------------------------------------------------------------------------


def _one_kind(cards: Iterable[gpu_jobs.Card]) -> tuple[str, float | None] | None:
    """The GPUs' name and memory when all are alike."""
    kinds = {(card.name, card.memory_gb) for card in cards}
    return next(iter(kinds)) if len(kinds) == 1 else None


def figures(records: Iterable[Record], machine: str, identity: str, known: Facts | None = None, *, gpus: bool = True) -> Figures:
    """What is known of a machine. `known`: its facts as read just now, which count before those of its last measurement; `gpus`: whether
    jobs may have a GPU there."""
    records = tuple(records)
    own = next((one for one in records if (one.machine, one.identity) == (machine, identity)), None)
    made_of = known if known and known.cores else own.facts if own else known
    kind = _one_kind(made_of.cards) if made_of and gpus else None
    same_gpu = own and own.gpu and (kind is None or _one_kind(own.facts.cards) == kind)  # it may have another one since
    same_cores = own and own.cores and (not made_of or own.facts.cores == made_of.cores)
    gpu = own if same_gpu else next((one for one in records if kind and one.gpu and _one_kind(one.facts.cards) == kind), None)
    cores = own if same_cores else next((one for one in records if made_of and made_of.cores and one.cores and one.facts.cores == made_of.cores), None)
    return Figures(made_of, own, gpu if gpus else None, cores)


def result_in(text: str) -> dict[str, object] | None:
    """The last result line in a job's log."""
    for line in reversed(text.splitlines()):
        if line.startswith(measure.MARK):
            try:
                found = json.loads(line[len(measure.MARK):])
            except ValueError:
                return None
            return found if isinstance(found, dict) else None
    return None
