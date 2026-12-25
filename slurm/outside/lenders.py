"""Which class drives which kind of outside machine: the one place that maps `OutsideKind` to code, and makes a lender of another slurm."""

from __future__ import annotations

import functools
import re
from collections.abc import Mapping
from pathlib import Path

import gpu_jobs
from site_config import Accelerator, Outside, OutsideKind, Remote, Runs

from outside import borrowed, files, spool
from outside.bucket import Bucket
from outside.cluster import Cluster, Login
from outside.colab import Colab
from outside.kaggle import Kaggle
from outside.lent import LentColab, Loan
from outside.other_slurm import OtherSlurm, SlurmRun
from outside.provider import Provider, Refused, Work
from outside.pull import Pull
from outside.stored_run import StoredRun

#: Another slurm gives a job one of its GPUs, whichever kind it has, or only cores.
ANY_GPU, CORES = "GPU", "cores"
#: That slurm's own business how many, and for how long.
NO_LIMIT, YEARS_H = 10**6, 10**5


def terms(there: Remote | Outside) -> Outside:
    """The terms on which a machine is lent. Another slurm costs nothing here, lends one GPU a job or none, and is looked at as often as
    any lent machine, for results come home once the end of the job is seen; over a link with a limit, as rarely as that asks for."""
    if isinstance(there, Outside):
        return there
    tuning = gpu_jobs.TUNING
    pace = int(tuning.sites_metered_every_s) if there.link_max_mb else Outside.poll_every_s
    return Outside(OutsideKind.SLURM, (Accelerator(ANY_GPU, Runs.CUDA, cores=0, ram_gb=0.0), Accelerator(CORES, Runs.CPU, cores=0, ram_gb=0.0)), max_open=NO_LIMIT, session_max_h=YEARS_H, spend_required=False,
                   poll_every_s=min(pace, Outside.sync_every_s), sync_every_s=max(pace, Outside.sync_every_s), access=there.access, slurm=there)


def _account(name: str, there: Remote | Outside) -> tuple[str, ...]:
    """What two tables have in common when each one's `Provider.names` lists the runs of both: the service with one sign-in, or one folder at a slurm.
    A machine that calls here, and a lent account, is one of its own."""
    site = terms(there)
    if site.kind is OutsideKind.PULL or borrowed.owner_of(site.access.file):
        return (site.kind, name)
    if slurm := site.slurm or (site.cluster and site.cluster.login):
        return (slurm.host, slurm.root)
    return (site.kind, *(str(Path(path).expanduser()) if path else "" for path in (site.tool, site.env_file)))


def beside(name: str, there: Remote | Outside, sites: Mapping[str, Remote | Outside]) -> tuple[str, ...]:
    """The other tables of `sites` that name the account of this one, such as one for each kind of hour at Kaggle."""
    mine = _account(name, there)
    return tuple(other for other, table in sites.items() if other != name and _account(other, table) == mine)


def away(name: str, site: Outside, now: float) -> str:
    """Why a machine that calls here takes no work now, "" for any other."""
    return spool.away(spool.of(name), now) if site.kind is OutsideKind.PULL else ""


def sends_whole(kind: OutsideKind) -> bool:
    """Whether results come home only when a run has ended: then nothing is gained by taking one away while it works."""
    return kind is OutsideKind.KAGGLE and not Kaggle.results_while_running


def new_each_time(kind: OutsideKind) -> bool:
    """Whether every job gets a machine nobody used before and nobody uses after: packages may be added to its Python."""
    return kind in (OutsideKind.COLAB, OutsideKind.KAGGLE)


def by_name_only(site: Outside, kind: str) -> bool:
    """Whether a placed job goes to this kind of machine only when it names it: on somebody else's cluster, unless the table calls the kind `cheap`."""
    return site.kind is OutsideKind.CLUSTER and kind not in site.cheap


def lender(name: str, site: Outside, work: Work | None = None) -> Provider:
    """`work`: what it is asked for, when a machine may be opened; a lent account's owner is told its cap."""
    if owner := borrowed.owner_of(site.access.file):
        return _lent(Loan(owner, name.partition(borrowed.AT)[0], work), site)
    if site.kind is OutsideKind.COLAB:
        return Colab.of(site.tool, site.env_file, site=name, uncollected_s=site.uncollected_s, idle_stop_s=site.idle_stop_s)
    if site.kind is OutsideKind.KAGGLE:
        return Kaggle.of(site.tool, site.env_file, hours=Kaggle.hours_of(site.accelerators), idle_stop_s=site.idle_stop_s)
    if site.kind is OutsideKind.PULL:
        return Pull(spool.of(name), site.sync_every_s)
    whose = re.sub(r"[^A-Za-z0-9_.-]", "_", f"{gpu_jobs.load_site().cluster_name}-{gpu_jobs.current_user()}")
    if site.kind is OutsideKind.CLUSTER and site.cluster:
        return Cluster(site.cluster.login, whose, terms=site, login=Login(site.cluster.login, files.site_dir(name) / "signed-out"))
    if site.kind is OutsideKind.SLURM and site.slurm:
        machine = SlurmRun
        if site.slurm.storage:  # its data and results cross through object storage
            machine = functools.partial(StoredRun, bucket=Bucket(gpu_jobs.load_site().storages[site.slurm.storage]), where=name)
        return OtherSlurm(site.slurm, whose, lambda kind: _busy(name, site.slurm, kind), machine=machine)
    raise Refused(f"[outside.{name}] kind = {site.kind.value!r}: this version of the tools cannot drive it yet")


def _lent(loan: Loan, site: Outside) -> Provider:
    if site.kind is OutsideKind.COLAB:
        return LentColab(Path(), Path(), loan=loan, site=loan.name, uncollected_s=site.uncollected_s, idle_stop_s=site.idle_stop_s)
    raise Refused(f"{loan.name}: this version of the tools cannot use a lent machine of kind {site.kind.value!r}")


def _busy(name: str, there: Remote, kind: str) -> str:
    import sites_view  # it asks the lenders what an account holds, so it needs this module first

    return sites_view.busy(name, there, gpu=kind != CORES)
