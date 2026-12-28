"""Work sent as one file, and results that come home as one: what the services share that take a run whole (`kaggle.py`, `pull.py`)."""

from __future__ import annotations

import contextlib
import io
import os
import shlex
import shutil
import tarfile
from collections.abc import Callable, Collection, Iterable, Mapping
from pathlib import Path
from types import MappingProxyType

import remote

from outside import environment, kaggle_run
from outside.arrivals import ASIDE, PARTS, Arrivals
from outside.provider import NotCopied, Work
from outside.ssh_machine import TIME_UP_GRACE_S, WARDEN

#: `warden.py` only stops an idle command there: the run ends by itself, so nobody has to give it back.
NEVER_S = 10**7
#: Room for a pack and what is in it.
COPIES = 2


def add_data(made: tarfile.TarFile, work: Work, project: Path, data: Path, code: Collection[Path]) -> None:
    """The job's data folders and the folders it takes along, at their places below `project` and `data`."""
    for name in work.data:
        _add(made, work.repo / name, project / name, code)  # a data folder may hold code too, and the job runs the copy that was frozen
    for parent, name in work.data_outside:
        _add(made, Path(parent, name), data / name)
    for base, parent, name in work.carried:
        _add(made, Path(parent, name), project / base / name, code)


def add_results(made: tarfile.TarFile, work: Work, project: Path) -> None:
    """The results of earlier runs, as far as this machine has them."""
    for inside, here in work.fetch:  # the job finds what it would find here
        if Path(here).exists():
            _add(made, Path(here), project / inside, {project / inside / name for name in Arrivals.of(work).left_out(Path(here))})


def pack(work: Work, target: Path, tools: Iterable[Path] = (WARDEN, remote.IMPORT_CHECK, environment.THERE), texts: Mapping[str, str] = MappingProxyType({})) -> None:
    """Everything the run needs in one file: the project, its data, `tools` in their folder, and `texts`, files by name."""
    project, data = Path(kaggle_run.PROJECT), Path(kaggle_run.DATA)
    code = {project / name for name in work.files}
    Arrivals.of(work).note_sent(Path(here) for _, here in work.fetch)
    with tarfile.open(target, "w") as made:
        for name in work.files:
            made.add(work.code / name, project / name)
        add_data(made, work, project, data, code)
        for inside in work.made_first():
            entry = tarfile.TarInfo(str(project / inside))
            entry.type, entry.mode = tarfile.DIRTYPE, 0o755
            made.addfile(entry)
        add_results(made, work, project)
        for tool in tools:
            made.add(tool, Path(kaggle_run.TOOLS) / tool.name)
        for name, text in texts.items():
            entry = tarfile.TarInfo(name)
            entry.size = len(text.encode())
            made.addfile(entry, io.BytesIO(text.encode()))


def _add(made: tarfile.TarFile, folder: Path, name: Path, skip: Collection[Path] = ()) -> None:
    """A folder as `name`, with all that is in it but `skip` and what these tools keep in result folders. What is renamed or deleted meanwhile is left out."""
    top = folder.resolve()  # of one that is a link, tar would take the link
    made.add(top, name, recursive=False)
    for at, inside, files in os.walk(top):
        inside[:] = sorted({*inside} - {PARTS, ASIDE})
        for each in (*inside, *sorted(files)):
            path = Path(at, each)
            if (there := name / path.relative_to(top)) not in skip:
                with contextlib.suppress(FileNotFoundError):
                    made.add(path, there, recursive=False)


def plan_of(work: Work, *, check: str, limit_s: float, use: str = "", idle_s: float = 0.0, root: Path = kaggle_run.ROOT) -> dict[str, object]:
    """What `kaggle_run.main` and `pull_run.py` are given: the shell lines that must succeed first, each with its folder in the project, then the command."""
    work = work.at(str(root / kaggle_run.PROJECT), str(root / kaggle_run.DATA))
    to_root = os.path.relpath(".", work.workdir)
    shipped = remote.Plan(work.code, list(work.files), [], [], list(work.roots), list(work.names))
    imports = f"{remote.import_check_line(shipped, list(work.python), to_root)} < {shlex.quote(str(root / kaggle_run.TOOLS / remote.IMPORT_CHECK.name))}"
    built = environment.line("python3", work.environment, str(root / kaggle_run.PROJECT), program=root / kaggle_run.TOOLS / environment.THERE.name) if work.environment else ""
    steps = [("the set-up (--setup)", work.setup, "."), ("the environment", built, "."), ("the check of the machine", check, "."), ("the import check", imports, work.workdir),
             ("the job's own check (--check)", work.check, work.workdir)]
    env = ["env", f"{work.data_env}={root / kaggle_run.DATA}"] if work.data_env else []
    return {
        "limit_s": limit_s, "grace_s": TIME_UP_GRACE_S, "workdir": work.workdir, "steps": [step for step in steps if step[1]],
        "command": [*env, *work.command], "results": [inside for inside, _ in work.fetch],
        "warden": {"ends_in_s": NEVER_S, "copy_s": NEVER_S, "start_s": NEVER_S, "unseen_s": NEVER_S, "idle_s": idle_s if use else 0, "use": use,
                   "give_back": "true"}}


def bring(here: Path, size: int, get: Callable[[Path], Path], arrivals: Arrivals) -> None:
    """One pack of results of `size` bytes, which `get` puts into the folder it is given: unpacked beside, on the same disk, then each file
    is put in its place whole."""
    disk = next(folder for folder in (here, *here.parents) if folder.is_dir())  # the result may be one file: then `here` is no folder
    parts = arrivals.parts(disk)
    try:
        shutil.rmtree(parts, ignore_errors=True)
        if (free := shutil.disk_usage(disk).free) < COPIES * size:
            raise NotCopied(f"{here} has {free / kaggle_run.GB:.1f} GB free, and the results need {COPIES * size / kaggle_run.GB:.1f} while they are unpacked")
        parts.mkdir(parents=True)
        with tarfile.open(get(parts)) as made:
            plain = [entry for entry in made if entry.isreg()]
            if odd := next((entry.name for entry in plain if Path(entry.name).is_absolute() or ".." in Path(entry.name).parts), None):
                raise NotCopied(f"a pack of results names a file outside {here}: {odd!r}; none of it was taken")
            made.extractall(parts / "new", plain, filter="data")
            itself = made.pax_headers.get(kaggle_run.ITSELF) and [entry.name for entry in plain] == [here.name]
        home = here.parent if itself else here
        home.mkdir(parents=True, exist_ok=True)
        arrivals.put(home, parts / "new", [entry.name for entry in plain])
    except (OSError, tarfile.TarError) as error:
        raise NotCopied(f"the results could not be put into {here}: {error}") from None
    finally:
        arrivals.clear(disk)
