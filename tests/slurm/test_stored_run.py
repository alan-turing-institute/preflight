"""A run whose data and results cross through object storage (`outside/stored_run.py`): the stand-ins of the tests of another slurm and of the
storage, with one more for what only this needs."""

from __future__ import annotations

import functools
import io
import shutil
import sys
import tarfile
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import credit
import pool_view
import pytest
import site_config
from outside import crossing, lenders
from outside.bucket import Bucket
from outside.other_slurm import OtherSlurm
from outside.provider import NotCopied, Phase, Refused, Status, Unreachable, Work
from outside.stored_run import StoredRun
from test_crossing import Clock, Service, _bucket, _site, keys, service  # noqa: F401  # fixtures
from test_outside_other_slurm import NAME, SQUEUE, SUBMIT, ended, home, started, work  # noqa: F401  # fixtures

#: That site's `submit.py` also writes the job's batch script and takes `--log`; its slurm says where the script is.
SCRIPTED = SUBMIT.replace('[ "$1" = --name ] && name=$2;', '[ "$1" = --name ] && name=$2; [ "$1" = --log ] && log=$2;').replace(
    'n=$(( $(ls "$HOME/queue" | wc -l) + 71 ));',
    'n=$(( $(ls "$HOME/queue" | wc -l) + 71 )); echo "$TMPDIR" >> "$HOME/at-submit"; mkdir -p "$HOME/state/scripts" "$HOME/script_of"; '
    's="$HOME/state/scripts/$name-20300101-120000.sbatch"; : > "$s"; printf %s "$s" > "$HOME/script_of/$n";').replace(
    '( setsid "$@" &', '( setsid env -u TMPDIR -u XDG_CACHE_HOME "$@" > "${log:-/dev/null}" 2>&1 &')  # a slurm that hands on none of them
SAYS_SCRIPT = SQUEUE.replace('for f in', 'case "$*" in *%o*) cat "$HOME/script_of/$(echo "$*" | sed "s/.*-j \\([0-9]*\\).*/\\1/")"; exit;; esac\nfor f in')
#: Each fails while the file of its name is in the login's home. Podman makes the empty folders of its store again when it ends.
PODMAN = """#!/bin/sh
[ -e "$HOME/podman-fails" ] && exit 1
shift; "$@"; code=$?
mkdir -p "$(sed -n 's/^graphroot = "\\(.*\\)"/\\1/p' "$CONTAINERS_STORAGE_CONF")/overlay"; exit $code
"""
TAR = '#!/bin/sh\ncase "$*" in *-xf*) [ -e "$HOME/unpack-fails" ] && exit 2;; *--files-from*) [ -e "$HOME/changes" ] && exit 1;; esac\nexec {tar} "$@"\n'
DF = '#!/bin/sh\n[ -e "$HOME/no-room" ] && {{ echo head; echo "x 0 0 1 0% /"; exit; }}\nexec {df} "$@"\n'
#: A job that writes wherever a program would keep something.
WRITES = """import os, pathlib, re
for name in ("XDG_CACHE_HOME", "XDG_DATA_HOME", "XDG_CONFIG_HOME", "TMPDIR", "PYTHONPYCACHEPREFIX"):
    if "/.placed/" in (value := os.environ.get(name, "")):  # a guest's are in the run's folder
        pathlib.Path(value, "left").write_text(name)
if conf := os.environ.get("CONTAINERS_STORAGE_CONF"):
    store = pathlib.Path(re.search('graphroot = "(.*)"', pathlib.Path(conf).read_text()).group(1))
    store.mkdir(parents=True)
    (store / "layer").write_text("x")
pathlib.Path("out2").mkdir(exist_ok=True); pathlib.Path("out2", "also").write_text("2")
out = pathlib.Path("out"); (out / "sub").mkdir(parents=True, exist_ok=True)
(out / "state").write_text((out / "state").read_text() + pathlib.Path("in/x").read_text())
(out / "sub" / "new").write_text("n"); print("said")
"""


@pytest.fixture
def lender(home: Path, service: Service, keys: Path) -> OtherSlurm:  # noqa: F811
    programs = home.parent / "bin"
    stand_ins = {"their-submit": SCRIPTED, "squeue": SAYS_SCRIPT, "podman": PODMAN, "tar": TAR.format(tar=shutil.which("tar")), "df": DF.format(df=shutil.which("df"))}
    for name, text in stand_ins.items():
        (programs / name).write_text(text)
        (programs / name).chmod(0o755)
    site = site_config.Remote("box", "sync", submit_command="their-submit", setup='export SITE_READY=yes; echo "at=$TMPDIR" >> "$HOME/at-setup"; false', data_root=str(home / "sets"), storage="mine")
    return OtherSlurm(site, "spark-me", machine=functools.partial(StoredRun, bucket=_bucket(_site(service, keys)), where="box"))


@pytest.fixture
def guest(work: Callable[..., Work]) -> Callable[..., Work]:  # noqa: F811
    """A job with data and an earlier result here, of a project the machine takes as a guest."""

    def made(**changed: object) -> Work:
        given = work(sys.executable, "run.py")
        (given.code / "run.py").write_text(WRITES)
        (given.repo / "out").mkdir(exist_ok=True)
        (given.repo / "out" / "state").write_text("9")
        return replace(given, **{"guest": True, **changed})

    return made


def test_every_step_of_a_guest_keeps_what_it_writes_in_the_runs_folder(lender: OtherSlurm, home: Path, service: Service,  # noqa: F811
                                                                      guest: Callable[..., Work], monkeypatch: pytest.MonkeyPatch) -> None:
    job = guest()
    job = replace(job, setup='echo "$TMPDIR" >> "$HOME/in-setup"', check='echo "$TMPDIR" >> "$HOME/in-check"', fetch=(*job.fetch, ("out2", job.repo / "out2")))
    keys_taken: list[str] = []
    reserve = Bucket.reserve
    monkeypatch.setattr(Bucket, "reserve", lambda self, key, size: (keys_taken.append(key), reserve(self, key, size))[1])
    run = lender.open(NAME, "gpu")
    run.start(job, check='echo "$TMPDIR" >> "$HOME/first"', until=0)
    root = Path(run.root)
    for noted in ("at-setup", "at-submit", "in-setup", "in-check", "first"):
        said = (home / noted).read_text().split()
        assert said and all(line.removeprefix("at=").startswith(str(root)) for line in said), noted
        assert all(len(line.removeprefix("at=")) <= len(str(root)) + 5 for line in said), "a socket's name must fit below it"
    assert (root / ".gpujobs-run" / "slurm.log").exists() and not (root / ".gpujobs-run" / "in.tar").exists()
    ended(run)
    assert list((root / ".gpujobs-run" / "home" / "cache").iterdir())  # the job's own command, which that slurm handed nothing
    bring = crossing.bring

    def first_folder_fails(*given: object, **named: object) -> None:
        monkeypatch.setattr(crossing, "bring", bring)
        raise NotCopied("a piece did not arrive")

    monkeypatch.setattr(crossing, "bring", first_folder_fails)
    with pytest.raises(NotCopied, match="did not arrive"):
        run.fetch(job, ended=True)
    assert (job.repo / "out2" / "also").read_text() == "2"  # one folder that fails keeps no other away
    assert len(keys_taken) > 1 and all(key.startswith(f"{NAME}.spark-me-") for key in keys_taken)
    service.buckets["moving"].update({f"{NAME}.spark-me-broken": b"x", "another": b"y"})  # what a broken try left, and somebody else's
    lender.close(NAME, "gpu")
    assert service.held == ["another"] and not root.exists()


def test_what_is_not_ours_is_not_sent_or_deleted(lender: OtherSlurm, home: Path, service: Service, guest: Callable[..., Work]) -> None:  # noqa: F811
    job = guest(data=(), fetch=(), guest=False)
    run = started(lender, job)
    assert not service.calls["PUT object"]  # an empty pack is not sent
    (home / "sync" / "p" / ".gpujobs-run").mkdir(parents=True)
    (home / "sync" / "p" / ".gpujobs-run" / "guest").touch()
    with pytest.raises(Refused, match="no folder of a run of ours"):
        replace(run, root=str(home / "sync" / "p")).remove()
    assert (home / "sync" / "p").exists()
    lender.close(NAME, "gpu")
    outer = job.repo.parent / "outer"
    outer.mkdir()
    with pytest.raises(Refused, match="would land outside"):
        started(lender, guest(data=("../outer",)))


def left(home: Path) -> list[str]:  # noqa: F811
    return sorted(str(path.relative_to(home / "sync")) for path in (home / "sync").rglob("*"))


@pytest.mark.parametrize("as_guest", [True, False])
def test_data_and_results_cross_and_nothing_of_the_run_stays(lender: OtherSlurm, home: Path, service: Service, guest: Callable[..., Work],  # noqa: F811
                                                             as_guest: bool, capsys: pytest.CaptureFixture[str]) -> None:
    job = guest(guest=as_guest)
    run = started(lender, job)
    assert ended(run) == Status(Phase.ENDED, 0), run.log(0)
    root = Path(run.root)
    assert (root / "in" / "x").read_text() == "5" and not (home / "sync" / "p").exists()  # in its own folder, in none that runs share
    assert bool(list(root.rglob("left"))) is as_guest  # what its programs kept is in the run's folder
    (root / ".gpujobs-run" / "log").write_text("said\n" * 20_000)
    crossed = run._call(f"tail -c +1 {root}/.gpujobs-run/log | gzip -c")
    assert run.log(0) == b"said\n" * 20_000 and run.log(5) == b"said\n" * 19_999 and run.log(100_000) == b"" and len(crossed) < 1000
    run.fetch(job, ended=False)
    assert (job.repo / "out" / "state").read_text() == "9"  # only at the end
    run.fetch(job, ended=True)
    assert (job.repo / "out" / "state").read_text() == "95" and (job.repo / "out" / "sub" / "new").read_text() == "n" and not service.held
    capsys.readouterr()
    lender.close(NAME, "gpu")
    said = capsys.readouterr().out
    assert left(home) == [".placed", ".placed/spark-me"] and not (home / "sets").exists() and not service.held and lender.names() == []
    if as_guest:
        assert "deleted on box: its folder (" in said and ", its containers, its script" in said and "none is left" in said
        assert "slurm's own record of job 71" in said and not list((home / "state" / "scripts").iterdir())
    else:
        assert not said and list((home / "state" / "scripts").iterdir())  # our own project's script stays, as before


def test_each_step_that_fails_says_so_and_loses_nothing(lender: OtherSlurm, home: Path, service: Service, guest: Callable[..., Work],  # noqa: F811
                                                       monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    job = guest()
    send = crossing.send

    def refused(*_: object, **__: object) -> None:
        raise Refused("the storage said no")

    monkeypatch.setattr(crossing, "send", refused)
    with pytest.raises(Refused, match="said no"):
        started(lender, job)
    lender.close(NAME, "gpu")
    assert "left on box" not in capsys.readouterr().out and left(home) == [".placed", ".placed/spark-me"]  # it was never handed in: no script
    monkeypatch.setattr(crossing, "send", send)
    for flag, match in (("no-room", "needs .* while it is unpacked"), ("unpack-fails", "failed")):
        (home / flag).touch()
        with pytest.raises(Refused, match=match):
            started(lender, job)
        lender.close(NAME, "gpu")
        (home / flag).unlink()
        assert left(home) == [".placed", ".placed/spark-me"] and not service.held, flag
    run = started(lender, job)
    ended(run)
    (home / "changes").touch()  # as tar says of a file that changed while it was read
    with pytest.raises(NotCopied, match="failed"):
        run.fetch(job, ended=True)
    (home / "changes").unlink()

    def lost(*_: object, **__: object) -> None:
        raise NotCopied("a piece did not arrive")

    with monkeypatch.context() as patch:
        patch.setattr(crossing, "bring", lost)
        with pytest.raises(NotCopied, match="did not arrive"):
            run.fetch(job, ended=True)

    def outside_the_folder(_bucket: object, _call: object, _there: str, here: Path, **_: object) -> None:
        with tarfile.open(here, "w") as made:
            member = tarfile.TarInfo("../escaped")
            member.size = 1
            made.addfile(member, io.BytesIO(b"x"))

    with monkeypatch.context() as patch:
        patch.setattr(crossing, "bring", outside_the_folder)
        with pytest.raises(NotCopied):
            run.fetch(job, ended=True)
    assert (job.repo / "out" / "state").read_text() == "9" and not (job.repo / "escaped").exists()
    run.fetch(job, ended=True)  # the results were still there
    assert (job.repo / "out" / "state").read_text() == "95"
    (home / "podman-fails").touch()
    with pytest.raises(Refused, match="left on box: .*, tried again"):
        lender.close(NAME, "gpu")
    assert Path(run.root).exists() and lender.names() == [NAME]
    (home / "podman-fails").unlink()
    lender.close(NAME, "gpu")
    assert left(home) == [".placed", ".placed/spark-me"] and lender.names() == []


def test_a_run_whose_job_will_not_leave_the_queue_is_not_deleted(lender: OtherSlurm, home: Path, guest: Callable[..., Work],  # noqa: F811
                                                                  monkeypatch: pytest.MonkeyPatch) -> None:
    job = guest()
    (job.code / "run.py").write_text("import time; time.sleep(61)")
    run = started(lender, job)
    stop = StoredRun.stop
    monkeypatch.setattr(StoredRun, "stop", lambda *_: None)
    with pytest.raises(Unreachable, match="has not left the queue"):
        run.remove()
    assert Path(run.root).exists()
    monkeypatch.setattr(StoredRun, "stop", stop)
    run.remove()  # which stops the job first
    assert not Path(run.root).exists()


def test_the_machine_of_a_remote_that_names_a_storage_is_this_one(monkeypatch: pytest.MonkeyPatch, service: Service, keys: Path) -> None:  # noqa: F811
    named = _site(service, keys)
    monkeypatch.setattr(lenders.gpu_jobs, "load_site", lambda: SimpleNamespace(storages={"mine": named}, cluster_name="spark"))
    for storage, expected in (("mine", StoredRun), ("", lenders.SlurmRun)):
        found = lenders.lender("box", lenders.terms(site_config.Remote("box", "sync", storage=storage))).machine
        assert getattr(found, "func", found) is expected


def test_the_guard_deletes_old_pieces_and_each_storage_has_its_line(monkeypatch: pytest.MonkeyPatch, service: Service, keys: Path,  # noqa: F811
                                                                    capsys: pytest.CaptureFixture[str]) -> None:
    clock, named = Clock(), _site(service, keys)
    for module in (credit, pool_view):
        monkeypatch.setattr(module, "Bucket", lambda site: _bucket(site, clock))
    assert not credit.sweep_storages([named]) and not service.calls  # nothing was ever sent through it: not asked
    _bucket(named, clock).ready()
    service.buckets["moving"]["left"] = b"x"
    assert not credit.sweep_storages([named]) and service.held  # a transfer may still be using it
    clock.now += named.link_s + credit.SWEEP_AFTER_S + 1
    assert not credit.sweep_storages([named]) and not service.held
    assert "deleted the old piece left" in capsys.readouterr().out
    before = service.calls.total()
    use = _bucket(named, clock).use()
    line = f"storage mine: 0.00 of {named.hold_max_gb:g} GB held; this month {use.writes} of {named.writes_max} writes and {use.reads} of {named.reads_max} reads used; costs nothing"
    assert pool_view.storage_lines([named]) == (line,)
    assert service.calls.total() == before
    site = replace(credit.site_config.load(), outside={}, remotes={}, storages={named.name: named})
    monkeypatch.setattr(credit.gpu_jobs, "load_site", lambda: site)
    monkeypatch.setattr(credit.gpu_jobs, "read_queue", list)
    assert credit.main([]) == 0 and "storage mine: 0.00 of" in capsys.readouterr().out
    assert pool_view.pool(credit.machines.Mine(site), credit.gpu_jobs.current_user(), [], now=clock.now).storages == pool_view.storage_lines([named])
    service.fail = 100
    assert credit.main(["guard"]) == 1 and "not swept" in capsys.readouterr().err
