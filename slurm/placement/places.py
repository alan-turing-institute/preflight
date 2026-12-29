"""The machines one job may run on, as they are now: how fast each is for it, what it costs, whether it is free, and why it is left out.

One `Now` is one look at everything, for a whole pass over the waiting line: what is given to a job (`take`) is no longer free for the
next one. Nothing is asked of a machine or a service here but its last reading, renewed first where that is old (`look`).
"""

from __future__ import annotations

import filecmp
import math
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from functools import cached_property
from pathlib import Path

import gpu_jobs
import jobs_view
import machines
import site_config
import sites_view
import specs
from outside import book, files, lenders, slurm_job
from outside.provider import Credit, Unreadable, Work
from outside.slurm_job import LEFT, SlurmJob
from site_config import Outside, OutsideKind, Remote, Runs

from placement import rules
from placement.record import CODE, DRIVER, Asked, Placed, Shape, folder_of, queued
from placement.rules import HOUR_S, Network, Paid, Place

#: What `--only` calls this slurm's own machines.
HERE = "here"
#: What the GPUs of a slurm of ours are.
HERE_RUNS = Runs.CUDA
#: A kind of hardware for a reader.
RUNS_ON = {Runs.CUDA: "an NVIDIA GPU", Runs.MPS: "an Apple GPU", Runs.XPU: "an Intel GPU", Runs.TPU: "a TPU", Runs.CPU: "a processor"}
UNKNOWN_MEMORY = "how much memory it needs is not known: say --mem, or --card-gb for the GPU's part"


@dataclass(frozen=True)
class Option:
    """One place for one job, now."""

    place: Place
    site: str = ""  # the machine or service, as `--site` calls it; "": this slurm
    kind: str = ""  # `Work.accelerators`' word for it
    busy: str = ""  # why it cannot be had now, "" when it can
    last: bool = False  # it is the account's last free place
    after_s: float = 0.0  # the account's owner lets a job use it once it has waited this long
    left_s: float = math.inf  # how long the job could use it with what is left of its --spend
    lapses: bool = False  # it has a price, and counts as without one: the credit is lost soon (`use_up_days`)

    @property
    def free(self) -> bool:
        return not (self.busy or self.place.out)

    def shut(self, paid: Paid, waited_s: float, *, moving: bool = False) -> str:
        """Why the job may not have it now, "" when it may."""
        return (self.place.out or self.busy or rules.waits_to_pay(self.place, paid, waited_s, self.after_s)
                or ("the account's last free place is kept for a job that cannot wait"
                    if self.place.paid and self.last and rules.keeps_a_place_free(paid, moving=moving) else ""))


def short_of_memory(asked: Asked, card_gb: float | None, other_gb: float) -> str:
    """`card_gb`: the GPU's own memory, None where it works in the machine's."""
    if asked.card_gb is None or asked.other_gb is None or asked.total_gb is None:
        return UNKNOWN_MEMORY
    if card_gb is None:
        return "" if asked.total_gb <= other_gb else f"it needs {asked.total_gb:.0f} GB of memory, and that machine has {other_gb:.0f}"
    if asked.card_gb > card_gb:
        if not asked.split_known:
            return f"that GPU has {card_gb:.0f} GB, and all {asked.card_gb:.0f} of --mem count as GPU memory until --card-gb N says what the job needs"
        return f"it needs {asked.card_gb:.0f} GB of GPU memory, and that GPU has {card_gb:.0f}"
    return "" if asked.other_gb <= other_gb else f"it needs {asked.other_gb:.0f} GB beside the GPU, and that machine has {other_gb:.0f}"


def admitted(only: Sequence[str], option: Option) -> bool:
    """Whether `--only` names this place, or the whole service it is a kind of."""
    return (option.place.name or HERE) in only or option.site in only


def code_changed(asked: Asked) -> str:
    """The first file of the job's code that is not here any more as it was handed in."""
    code = folder_of(asked.id) / CODE
    for name in asked.files:
        try:
            if not filecmp.cmp(code / name, Path(asked.repo) / name, shallow=False):
                return name
        except OSError:
            return name
    return ""


def look(mine: machines.Mine, names: Iterable[str], now: float) -> None:
    """Read afresh what is old about these machines and accounts, all at the same time."""
    known = {**mine.site.remotes, **mine.site.outside}
    old = [name for name in names if (there := known.get(name))
           and now - sites_view.saved(name, sites_view.identity(there)).at >= sites_view.every_s(mine.site.tuning, there)]
    if old:
        sites_view.refresh(mine.site, old)


def of_the_same_kind(mine: machines.Mine, there: Mapping[str, machines.Machine], site: str, kind: str, *, gpu: bool) -> tuple[str, ...]:
    """The places, as `--only` calls them, with the same type of GPU, or without `gpu` of processor, as `kind` at `site` ("": this slurm); none
    where that type is not known."""
    records = specs.load()

    def made_of(name: str, machine: site_config.Node | machines.Machine, kind: str = "") -> object:
        good = sites_view.saved(name, sites_view.identity(machine)).good if isinstance(machine, Remote) else None
        facts = specs.figures(records, specs.key(name, machine, kind), specs.identity(name, machine, kind), good.facts if isinstance(good, sites_view.Reading) else None).facts
        if facts is None:
            return None
        return ({card.name for card in facts.cards} or facts.other_gpu) if gpu else {(core.name, core.ghz) for core in facts.cores}

    node = site_config.gpu_node(mine.site) if gpu else next(iter(mine.site.full_nodes), None)
    found = {(HERE, ""): made_of(node.name, node)} if node else {}
    found |= {(name, one.name if isinstance(machine, Outside) else ""): made_of(name, machine, one.name if isinstance(machine, Outside) else "")
              for name, machine in there.items() for one in lenders.terms(machine).accelerators}
    wanted = found.get((site or HERE, kind if isinstance(there.get(site), Outside) else ""))
    return tuple(dict.fromkeys(f"{name}@{one}" if one else name for (name, one), made in found.items() if wanted and made == wanted))


class Now:
    """The machines at one moment, less what was given out since."""

    def __init__(self, mine: machines.Mine, queue: Sequence[gpu_jobs.QueuedJob], now: float, placed: Iterable[Placed] | None = None) -> None:
        """`placed`: `queued(queue)`, from one who has read it already."""
        self.mine, self.queue, self.now, self._placed = mine, queue, now, placed
        self.records = specs.load()
        self.rooms = jobs_view.rooms_now({job.job_id: job for job in queue}, mine.site)
        self.before_here = 0  # GPUs here (`parts`) that jobs before this one in the line wait for
        self.still_to_come = 0  # and, while a job that runs elsewhere is judged, those that jobs behind it wait for: slurm gives them to these
        self.given: defaultdict[str, list[Shape]] = defaultdict(list)  # to each site, the jobs of this pass

    def parts(self, gpus: int, shards: int) -> int:
        """How much of the GPUs here a job has: in parts of a card where the site cuts its cards into them, else in GPUs."""
        node = site_config.gpu_node(self.mine.site)
        return shards or gpus * ((node.gpus[0].shards if node else 0) or 1)

    def take(self, option: Option, here: Shape) -> None:
        if option.site:
            self.given[option.site].append(here)
        else:
            self.before_here += self.parts(here.gpus, here.shards)

    def runs_of(self, site: str, kind: str) -> Runs | None:
        """The hardware of a kind of machine at `site` ("": this slurm's own); None when it is no longer among the user's machines."""
        if not site:
            return HERE_RUNS
        there = {**self.mine.site.remotes, **self.mine.site.outside}.get(site)
        return next((one.runs for one in lenders.terms(there).accelerators if one.name == kind), None) if there else None

    def options(self, asked: Asked, works: Mapping[str, Work], job: str = "", *, elsewhere_before: bool = False, drives: bool = False,
                begun_on: str = "") -> list[Option]:
        """Every place for the job, the fastest first. `elsewhere_before`: it has run on another machine, from the frozen copy. `drives`: it
        has its core here for that already. `begun_on`: the kind of hardware its run has begun on, which a job that goes on from its
        checkpoints stays on."""
        asked = replace(asked, excluded=self._barred(asked, job))
        found = [self._here(asked, elsewhere_before=elsewhere_before)]
        for name, why in asked.out.items():
            there = {**self.mine.site.remotes, **self.mine.site.outside}.get(name)
            found.append(Option(Place(name, there.access.title or name if there else name, out=why), name))
        for name, work in works.items():
            there = {**self.mine.site.remotes, **self.mine.site.outside}.get(name)
            gone = "it is no longer among your machines" if there is None or there.access.file != work.machine_file else (
                "it is being removed" if name in self.mine.leaving else "")
            left = str((gpu_jobs.read_json(files.folder_of(work) / LEFT) or {}).get("why", ""))
            if there is None or gone:
                found.append(Option(Place(name, name, out=gone), name))
            elif isinstance(there, Remote):
                found.append(self._slurm(name, there, asked, left, job))
            else:
                mine = None if work.spend is None else work.spend - book.used_by(book.read(book.path_of(name)).values(), work.id)
                found += self._service(name, there, asked, mine, files.folder_of(work), job, left)
        if asked.only:
            found = [option if admitted(asked.only, option) else replace(option, place=replace(option.place, out=option.place.out or f"it is to run only on {', '.join(asked.only)}"))
                     for option in found]
        if begun_on and asked.resumes:
            stays = f"its run has begun on {RUNS_ON[Runs(begun_on)]}, and a run stays on one kind"
            found = [option if option.place.out or self.runs_of(option.site, option.kind) == begun_on else
                     replace(option, place=replace(option.place, out=stays)) for option in found]
        if not (drives or found[0].place.out) and (none := self._no_core(asked)):  # one that cannot run here waits for its core in its turn
            found = [replace(option, busy=option.busy or none) if option.site and option.site not in self.mine.site.driven_briefly else option for option in found]
        order = {place.name: at for at, place in enumerate(rules.ranked(option.place for option in found))}
        return sorted(found, key=lambda option: (bool(option.place.out), order[option.place.name]))

    def _barred(self, asked: Asked, job: str) -> tuple[str, ...]:
        """The nodes here that the job must not start on: as handed in, and as slurm has it now (a node that refused it is added there)."""
        shown = next((one.excluded for one in self.queue if one.job_id == job), "")
        return tuple(sorted({*asked.excluded, *(gpu_jobs.hostnames(shown) or ())}))

    def _no_core(self, asked: Asked) -> str:
        """Why the job could not drive a machine elsewhere for as long as it works there, "" when it could or slurm does not say. Where the run goes
        on alone, no core is needed (`outside/without_core.py`)."""
        need = jobs_view.Need(DRIVER.mem_mb, DRIVER.cpus, partitions=DRIVER.partition, excluded=frozenset(asked.excluded))
        return "no core is free here for the job that drives it" if self.rooms and all(room.lacks for room in self.rooms(need)) else ""

    def _ms(self, asked: Asked, name: str, machine: site_config.Node | machines.Machine, kind: str = "", known: specs.Facts | None = None) -> float | None:
        """None for a job without a GPU: what is timed is a GPU's work, and such a job goes elsewhere only for room."""
        if asked.here.cpu_only:
            return None
        on = specs.figures(self.records, specs.key(name, machine, kind), specs.identity(name, machine, kind), known).gpu
        if on is None or on.gpu is None:
            return None
        return on.gpu.small_ms if asked.network is Network.SMALL else on.gpu.large_ms

    def _here(self, asked: Asked, *, elsewhere_before: bool) -> Option:
        node, cpu_only = site_config.gpu_node(self.mine.site), asked.here.cpu_only
        if node is None and cpu_only:
            node = next(iter(self.mine.site.full_nodes), None)
        if node is None:
            return Option(Place("", "this machine", out="it has no GPU for jobs"))
        changed = code_changed(asked) if elsewhere_before else ""
        place = Place("", "this cluster" if cpu_only and len(self.mine.site.nodes) > 1 else node.access.title or node.name, self._ms(asked, node.name, node),
                      out=f"{changed} was changed here since the job was handed in, and it has run elsewhere from the old copy" if changed else
                      "" if cpu_only or HERE_RUNS in asked.runs else f"its code does not run on {RUNS_ON[HERE_RUNS]}")
        if self.rooms is None:
            return Option(place, busy="slurm does not say what is free")
        shards = asked.here.shards
        need = jobs_view.Need(asked.here.mem_mb, asked.here.cpus, 0 if shards else asked.here.gpus, shards, asked.bound, asked.here.partition, frozenset(asked.excluded))
        rooms = self.rooms(need)
        if cpu_only and any(not room.lacks for room in rooms):
            return Option(place)
        wants, before = self.parts(asked.here.gpus, shards), self.before_here + self.still_to_come
        if any(not room.lacks and (room.free_shards if node.gpus[0].shards else room.free_gpus) - before >= wants for room in rooms):
            return Option(place)
        if any(not room.lacks for room in rooms):
            return Option(place, busy="jobs before it in the line wait for it")
        return Option(place, busy="; ".join(f"no free {', '.join(room.lacks)}" for room in rooms) or "it takes no jobs now")

    def _slurm(self, name: str, there: Remote, asked: Asked, left: str, job: str) -> Option:
        good = sites_view.saved(name, sites_view.identity(there)).good
        good = good if isinstance(good, sites_view.Reading) else None
        cards = good.cards or (good.facts.cards if good.facts else ()) if good else ()
        here, kind = asked.here, lenders.CORES if asked.here.cpu_only else lenders.ANY_GPU
        out = left or ("" if here.cpu_only or HERE_RUNS in asked.runs else f"its code does not run on {RUNS_ON[HERE_RUNS]}")
        if good and not out and here.cpu_only:
            out = f"it needs {here.cpus} cores, and that machine has {good.cpus}" if here.cpus > good.cpus else "" if here.mem_mb <= good.mem_mb else (
                f"it needs {here.mem_mb / site_config.SLURM_MB_PER_GB:.0f} GB of memory, and that machine has {good.mem_mb / site_config.SLURM_MB_PER_GB:.0f}")
        elif good and not out:
            out = ("it has no GPU for jobs" if not good.gpus else "how much memory its GPU has is not known" if not cards
                   else short_of_memory(asked, cards[0].memory_gb, good.mem_mb / site_config.SLURM_MB_PER_GB))
        place = Place(name, there.access.title or name, self._ms(asked, name, there, known=good.facts if good else None), out=out)
        busy = "" if out else self._refused(name, kind, lenders.terms(there)) or sites_view.busy(name, there, gpu=not here.cpu_only)
        if not busy and good:
            busy = self._too_full(here, good, [*self._on_their_way(name, good.at, job), *self.given[name]])
        return Option(place, name, kind, busy)

    @staticmethod
    def _too_full(here: Shape, good: sites_view.Reading, coming: Sequence[Shape | None]) -> str:
        """Why that slurm's queue would take the job and not start it. `coming`: jobs of ours its last reading cannot show, None for one that says
        nothing of itself."""
        free_mb = good.mem_free_mb - sum(shape.mem_mb or good.mem_mb for shape in coming if shape)
        if here.cpu_only and here.cpus > (free := good.cpus_free - sum(shape.cpus for shape in coming if shape)):
            return f"only {max(free, 0)} of its cores are free"
        if (here.mem_mb or good.mem_mb) > free_mb:
            return f"only {max(free_mb, 0) / site_config.SLURM_MB_PER_GB:.0f} GB of its memory is free"
        if not here.cpu_only and good.gpus_free <= sum(shape is None or not shape.cpu_only for shape in coming):
            return "other jobs of yours are on their way there"
        return ""

    @cached_property
    def _shapes(self) -> dict[str, Shape]:
        return {one.job.job_id: one.asked.here for one in (queued(self.queue) if self._placed is None else self._placed)}

    def _on_their_way(self, name: str, read_at: float, but: str) -> list[Shape | None]:
        return [self._shapes.get(other.job_id) for other, folder in slurm_job.submissions(self.queue, name) if other.job_id != but and self._not_counted_yet(folder, read_at)]

    def _refused(self, name: str, kind: str, terms: Outside) -> str:
        return "none was free there a while ago" if files.refusals(name).get(kind, -math.inf) + terms.retry_no_machine_s > self.now else ""

    @staticmethod
    def _not_counted_yet(folder: Path | None, read_at: float) -> bool:
        """Whether a job of ours goes there that its last reading cannot show: while its files are copied it is in no queue there."""
        last = files.spells(folder)[1][-1:] if folder else []
        return not last or (not last[0].ended and (not last[0].begun or last[0].begun > read_at)) or (bool(last[0].ended) and not (folder / slurm_job.PARKED).exists())

    def _service(self, name: str, there: Outside, asked: Asked, mine: float | None, folder: Path, job: str, left: str) -> list[Option]:
        """`mine`: what is left of the job's --spend there, None without one; `folder`: that of its work there."""
        good = sites_view.saved(name, sites_view.identity(there)).good
        credit = good.credit if isinstance(good, sites_view.Balance) else None
        entries = book.read(book.path_of(name)).values()
        busy, last = self._account(name, there, credit, mine, job, folder)
        free_credit = credit is not None and (credit.free or math.isinf(credit.left))
        lapses = not free_credit and there.use_up_until(self.now) is not None
        out = left or ("it has used all it may (--spend)" if mine is not None and mine <= 0 else
                       f"say the most it may use there: --spend {name}=N" if there.spend_required and mine is None and not (free_credit or lapses) else "")
        found = []
        for kind in there.accelerators:
            rate = book.rate(entries, kind.name)
            price = kind.rate if rate is None else rate
            place = Place(f"{name}@{kind.name}", f"{there.access.title or name} {kind.name}", self._ms(asked, name, there, kind.name),
                          0.0 if free_credit or lapses else price, credit.unit if credit else "", kind.name in there.cheap,
                          kind.name in asked.named, math.inf if there.kind is OutsideKind.PULL else there.session_max_h * HOUR_S)  # nobody ends a machine of one's own
            why = out or ("" if kind.runs in asked.runs else f"its code does not run on {RUNS_ON[kind.runs]}") or (
                f"it needs {asked.here.cpus} cores, and that machine lends {kind.cores}" if asked.here.cpu_only and asked.here.cpus > kind.cores else "") or short_of_memory(asked, kind.memory_gb or None, kind.ram_gb)
            why = why or (f"only for a job that names it: --accel {kind.name}" if not place.named and lenders.by_name_only(there, kind.name) else "")
            why = why or ("" if asked.resumes else rules.cut_off(place, price, mine))
            left_s = max(mine, 0.0) / place.price * HOUR_S if place.paid and mine is not None else math.inf
            found.append(Option(replace(place, out=why), name, kind.name, busy or self._refused(name, kind.name, there), last, there.paid_after_s, left_s, lapses))
        return found

    def could_take(self, name: str, there: machines.Machine, asked: Asked) -> bool:
        """Whether a machine that the job, as it is written, cannot use would take it now, at no cost, if it were written in another way."""
        found = [self._slurm(name, there, asked, "", "")] if isinstance(there, Remote) else self._service(name, there, asked, None, Path(), "", "")
        return (name in self.mine.site.driven_briefly or not self._no_core(asked)) and any(option.free and not option.place.paid for option in found)

    def stands_free(self, name: str, there: Outside) -> bool:
        """Whether an account whose machines cost nothing has one for one more job now."""
        good = sites_view.saved(name, sites_view.identity(there)).good
        return not there.spend_required and isinstance(good, sites_view.Balance) and not self._account(name, there, good.credit, None, "", Path())[0]

    def _account(self, name: str, there: Outside, credit: Credit | None, mine: float | None, job: str, folder: Path) -> tuple[str, bool]:
        """Why no machine can be had there now, whatever its kind, and whether only one place is free."""
        if credit is None:
            return "what is left there has not been read yet", False
        try:
            taken = slurm_job.places_taken(name, self.queue, job) + len(self.given[name])
            promised = book.promised(book.read(book.path_of(name)).values(),
                                     {r.work: r.spend for r in SlurmJob(job or "0", folder, name).rivals(list(self.queue)) if r.spend is not None})
        except Unreadable as error:
            return str(error), False
        if taken >= there.max_open:
            return "all its places are in use", False
        left = credit.left - promised
        if left <= 0 or (mine is not None and left < mine):
            return f"too little credit: {max(left, 0):.1f} {credit.unit} free", False
        return lenders.away(name, there, self.now), there.max_open - taken == 1 < there.max_open  # an only place is not kept: nobody would ever have it


def table(options: Sequence[Option], paid: Paid, chosen: Option | None, *, waited_s: float = 0.0) -> list[str]:
    """The places from the fastest, for a reader."""
    ours = next((option.place for option in options if option.place.here), None)
    rows = []
    for option in options:
        place = option.place
        fast = rules.times_as_fast(place, ours) if ours else None
        cost = f"{place.price:g} {place.unit} an hour" if place.paid else "credit that is lost soon" if option.lapses else "no cost"
        state = f"left out: {place.out}" if place.out else option.shut(paid, waited_s) or "free"
        rows.append(("->" if option is chosen else "", place.title, "not timed" if fast is None else f"{fast:.1f} x", "" if place.out else cost, state))
    widths = [max(len(row[at]) for row in rows) for at in range(4)]
    return ["  ".join([*(cell.ljust(width) for cell, width in zip(row, widths, strict=False)), row[-1]]).rstrip() for row in rows]


def needs(name: str | None, mem_mb: int | None, card_gb: float | None) -> tuple[float | None, float | None, bool]:
    """The GPU memory a job needs, what it needs beside it, in GB, and whether the two are told apart: as said, else the highest of its last clean runs here plus the
    usual margin, else all of `--mem` for either, since nobody knows how it is shared out. None: not known."""
    said = mem_mb * gpu_jobs.SLURM_MB / gpu_jobs.GB if mem_mb else None
    runs = [(float(leg["peak_gpu_mib"]) * gpu_jobs.SLURM_MB, float(leg.get("peak_mem_bytes") or 0))
            for record in _newest(name) for leg in gpu_jobs.legs_here(record) if gpu_jobs._clean(leg) and leg.get("peak_gpu_mib")]
    more = (1 + gpu_jobs.AUTO_MARGIN) / gpu_jobs.GB
    card, other = (max(column) * more for column in zip(*runs, strict=True)) if runs else (said, said)
    if card_gb is not None:
        other = other if runs else max(said - card_gb, 0.0) if said else None
    return card_gb if card_gb is not None else card, other, bool(runs) or card_gb is not None


def _newest(name: str | None) -> list[Mapping[str, object]]:
    if name is None:
        return []
    return [peak.record for peak in gpu_jobs.newest_peaks(gpu_jobs.run_peaks(gpu_jobs.own_records(name), clean=True))]
