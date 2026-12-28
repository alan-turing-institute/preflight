"""A run on another slurm (`other_slurm.py`) whose data and results cross through object storage (`[storage.NAME]`), for a remote that
names one.

The code still goes by rsync. The data, and what earlier runs produced, go as one pack into the run's own folder, and at the end the new and changed result
files come back as one pack. Nothing is put in a folder shared between runs. A guest run (a job of a project the machine is not for) also writes its
caches, temporary files, containers and slurm's output into its own folder, so that deleting that folder leaves nothing of it there.
"""

from __future__ import annotations

import contextlib
import dataclasses
import gzip
import math
import os
import re
import shlex
import tarfile
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from site_config import GB

from outside import crossing, packed
from outside.arrivals import Arrivals
from outside.bucket import Bucket
from outside.other_slurm import OURS, SlurmRun
from outside.provider import NotCopied, Refused, Unreachable, Work
from outside.ssh_machine import LOG_BYTES, RUN_DIR

#: Below `RUN_DIR`: the data from outside the project, a guest's caches and containers, and the two packs while they cross.
DATA_DIR, HOME_DIR, IN_PACK, OUT_PACK, SLURM_LOG = "data", "home", "in.tar", "out.tar", "slurm.log"
#: What a guest's programs take as their folders, each below `HOME_DIR`.
GUEST_ENV = {"XDG_CACHE_HOME": "cache", "XDG_DATA_HOME": "data", "XDG_CONFIG_HOME": "config", "PYTHONPYCACHEPREFIX": "pycache",
             "CONTAINERS_STORAGE_CONF": "storage.conf"}
#: A guest's temporary folder, straight below the run's own: Linux takes 107 characters for the name of a socket, and Python's
#: multiprocessing adds 32 to this folder's.
TMP_DIR = ".tmp"
#: A pack and what it unpacks to stand side by side until the pack is deleted.
ROOM_TIMES = 2
#: Run in the containers' own namespace, with their folder: only the mount below it is let go, never one of the account's own containers.
EMPTY_STORE = 'umount "$1"/store/overlay 2>/dev/null; rm -rf "$1"'
#: The folder of that site's `submit.py` that holds its batch scripts.
SCRIPTS = "scripts"


@dataclass(frozen=True)
class StoredRun(SlurmRun):
    bucket: Bucket = None  # type: ignore[assignment]  # always given; a default must follow those of the parent
    where: str = ""  # the site's name here, for the lines that say what was deleted
    guest: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "there", dataclasses.replace(self.there, data_root=f"{self.root}/{RUN_DIR}/{DATA_DIR}"))

    @property
    def _label(self) -> str:
        """What the keys of this run's pieces in the storage start with."""
        return f"{self._job_name}-"

    @property
    def _home_dir(self) -> str:
        return f"{self._state}/{HOME_DIR}"

    @property
    def _guest_places(self) -> dict[str, str]:
        """The variables that point a guest's programs into the run's folder, each with its absolute path."""
        return {"TMPDIR": f"{self.root}/{TMP_DIR}"} | {name: f"{self._home_dir}/{inside}" for name, inside in GUEST_ENV.items()}

    @property
    def _export(self) -> str:
        return "export " + " ".join(f"{name}={shlex.quote(path)}" for name, path in self._guest_places.items()) + "; "

    def _as_guest(self) -> StoredRun:
        export = self._export
        return dataclasses.replace(self, guest=True, site=dataclasses.replace(self.site, setup=export + self.site.setup),
                                   there=dataclasses.replace(self.there, setup=export + self.there.setup))

    def start(self, work: Work, *, check: str, until: float) -> None:
        if work.guest and not self.guest:
            self._as_guest().start(work, check=check, until=until)
            return
        self._call(f"mkdir -p {shlex.quote(self._state)}")
        if self.guest:
            self._make_home()
            export = self._export
            work = dataclasses.replace(work, setup=export + work.setup if work.setup else "", check=export + work.check if work.check else "")
            check = export + check if check else ""
        super().start(work, check=check, until=until)

    def _make_home(self) -> None:
        """A guest's folders, the file that keeps its containers among them, and the mark that this run is a guest's. First of all, so that a run that
        fails at any step after is still cleaned as one."""
        home = self._home_dir
        folders = " ".join(shlex.quote(path) for name, path in self._guest_places.items() if name != "CONTAINERS_STORAGE_CONF")
        store = f'[storage]\ndriver = "overlay"\ngraphroot = "{home}/containers/store"\nrunroot = "{home}/containers/run"\n'
        self._call(f"mkdir -p {folders} && cat > {shlex.quote(home)}/{GUEST_ENV['CONTAINERS_STORAGE_CONF']} && touch {shlex.quote(self._state)}/guest",
                   stdin=store.encode())

    def _body(self, work: Work, under: tuple[str, ...] = ()) -> str:
        return (self._export if self.guest else "") + super()._body(work, under)

    def _submit_words(self) -> tuple[str, ...]:
        return ("--log", f"{self._state}/{SLURM_LOG}") if self.guest else ()

    def _handed_in(self) -> None:
        """A guest notes where that site keeps the job's script: slurm forgets it soon after the job has ended."""
        if not self.guest:
            return
        state = shlex.quote(self._state)
        with contextlib.suppress(Unreachable):  # the job is in the queue: `remove` says so when the script was not found
            self._slurm(f"[ -s {state}/script ] || squeue -h -t all -j \"$(cat {state}/job)\" -o %o > {state}/script")

    # -- there -------------------------------------------------------------------------------------------------------------

    def _python(self) -> str:
        """The Python that carries the pieces there, as an absolute path or a name."""
        named = self.site.access.torch_python or "python3"
        return self._call(f'printf %s "$HOME"/{shlex.quote(named[2:])}').decode() if named.startswith("~/") else named

    def _note_pieces(self, size: int) -> None:
        number = math.ceil(size / int(self.bucket.storage.piece_max_gb * GB))
        self._call(f"echo {number} >> {shlex.quote(self._state)}/pieces")

    def _send_data(self, work: Work) -> None:
        if work.data or work.data_outside or work.carried:
            code = {Path(name) for name in work.files}
            self._send_pack(work, lambda made: packed.add_data(made, work, Path(), Path(RUN_DIR, DATA_DIR), code))

    def _send_results(self, work: Work) -> None:
        if any(Path(here).exists() for _, here in work.fetch):
            self._send_pack(work, lambda made: packed.add_results(made, work, Path()))

    def _send_pack(self, work: Work, fill: Callable[[tarfile.TarFile], None]) -> None:
        """One pack of what `fill` puts into it, through the storage into the run's folder, and unpacked there."""
        there = f"{self._state}/{IN_PACK}"
        try:
            with tempfile.TemporaryDirectory(dir=work.code.parent) as temporary:
                target = Path(temporary, IN_PACK)
                with tarfile.open(target, "w") as made:
                    fill(made)
                    names = made.getnames()
                if odd := next((name for name in names if Path(name).is_absolute() or ".." in Path(name).parts), None):
                    raise Refused(f"{odd!r} would land outside the run's folder there: name it by a folder below the project")
                size = target.stat().st_size
                free = int(self._call(f"df -PB1 {shlex.quote(self._state)} | awk 'NR==2 {{print $4}}'"))
                if free < ROOM_TIMES * size:
                    raise Refused(f"{self.where} has {free / GB:.1f} GB free for this run, and sending its data needs {ROOM_TIMES * size / GB:.1f} GB "
                                  "while it is unpacked: send less, or make room there")
                crossing.send(self.bucket, self._call, target, there, python=self._python(), label=self._label)
        except (OSError, tarfile.TarError) as error:
            raise Refused(f"the pack for {self.where} could not be made here: {error}") from None
        self._note_pieces(size)
        self._call(f"tar -xf {shlex.quote(there)} -C {shlex.quote(self.root)} && rm -f {shlex.quote(there)}", timeout=self.copy_timeout_s)

    # -- the way home ------------------------------------------------------------------------------------------------------

    def fetch(self, work: Work, *, ended: bool, limit_s: float | None = None) -> None:
        """Only at the end of a run: each result folder's new and changed files as one pack through the storage."""
        if not ended:
            return
        arrivals, failed = Arrivals.of(work), []
        for number, (inside, here) in enumerate(work.fetch):
            folder = f"{self.root}/{inside}"
            missing = self._missing(arrivals, folder, Path(here))
            try:
                self._home(arrivals, folder, Path(here), self._new_in(number, folder, ended=True), limit_s)
                if self._wrote_file(folder):
                    self._home(arrivals, os.path.dirname(folder), Path(here).parent, os.fsencode(Path(inside).name) + b"\0", limit_s)
                if missing is not None:
                    arrivals.note_deleted(Path(here), missing)
            except NotCopied as error:  # it keeps no other folder away
                failed.append(str(error))
        if failed:
            raise NotCopied("; ".join(failed))
        self._say_left(work)

    def _home(self, arrivals: Arrivals, folder: str, here: Path, names: bytes, limit_s: float | None) -> None:
        """The files `names` (each ended by a zero byte) of a folder there, into `here`."""
        if not names:
            return
        there = f"{self._state}/{OUT_PACK}"
        try:
            # tar fails when a file changes while it is read, and then nothing of the pack is taken
            self._call(f"cd {shlex.quote(folder)} && tar --null --no-recursion --files-from=- -cf {shlex.quote(there)}", stdin=names,
                       timeout=limit_s or self.copy_timeout_s)
            size = int(self._call(f"stat -c %s {shlex.quote(there)}"))

            def get(parts: Path) -> Path:
                crossing.bring(self.bucket, self._call, there, parts / OUT_PACK, python=self._python(), label=self._label)
                self._note_pieces(size)
                return parts / OUT_PACK

            packed.bring(here, size, get, arrivals)
        except Refused as error:
            raise NotCopied(f"{here}: {error}") from None

    def log(self, offset: int) -> bytes:
        """Compressed on its way: it goes over the link that costs, and a log may have megabytes."""
        return gzip.decompress(self._call(f"tail -c +{offset + 1} {shlex.quote(self._state)}/log 2>/dev/null | head -c {LOG_BYTES} | gzip -c"))

    # -- the end -----------------------------------------------------------------------------------------------------------

    def remove(self) -> None:
        """Take the job out of the queue there, then every piece of this run out of the storage, then what is its own there. A guest's clean-up
        says what it deleted. The run's folder goes last, so that a clean-up that failed is done again from the start."""
        if not OURS.fullmatch(Path(self.root).name):
            raise Refused(f"{self.root} on {self.there.host} is no folder of a run of ours: it is not deleted")
        self.stop(0)
        number = self._number()
        if number and self._slurm(f"all=$(squeue -h -o %i) || exit; printf '%s\\n' \"$all\" | grep -x {number} || true").strip():
            raise Unreachable(f"job {number} has not left the queue there yet")
        try:
            for key in self.bucket.keys_held(self._label):
                self.bucket.drop(key)
            if held := self.bucket.keys_held(self._label):
                raise Refused(f"{len(held)} pieces of this run are still in the storage {self.bucket.storage.name}")
            if self._call(f"[ -f {shlex.quote(self._state)}/guest ] && echo guest || true").strip():
                self._remove_guest(number)
            else:
                super().remove()
        except Refused as error:
            raise Refused(f"{error}; left on {self.where}: {self.root} and what is in it, tried again") from None

    def _remove_guest(self, number: str) -> None:
        state, containers = shlex.quote(self._state), shlex.quote(f"{self._home_dir}/containers")
        pieces = sum(map(int, self._call(f"cat {state}/pieces 2>/dev/null || true").split()))
        # in the containers' own user namespace, for their files belong to other users of it; with the guest's folders, or podman makes its own
        # podman keeps the store mounted there on itself, and makes its empty folders again when it ends: these go with the run's folder
        had = self._call(f"[ -e {containers} ] || exit 0; {self._export}podman unshare sh -c {shlex.quote(EMPTY_STORE)} sh {containers} && echo made",
                         timeout=self.copy_timeout_s).strip()
        script = self._remove_script(state)
        root = shlex.quote(self.root)
        count, size = self._call(f"find {root} -type f -printf '%s\\n' | awk '{{n++; s+=$1}} END {{printf \"%d %.0f\", n, s}}'").split()
        self._call(f"rm -rf {root} && [ ! -e {root} ]", timeout=self.copy_timeout_s)
        self.out(f"[outside] deleted on {self.where}: its folder ({int(count)} files, {int(size) / GB:.2f} GB), "
                 f"{'its containers' if had else 'its containers (it made none)'}{', its script' if script else ''}")
        self.out(f"[outside] deleted from storage: every piece ({pieces}), none is left")
        if number and not script:
            self.out(f"[outside] left on {self.where}: the job's script in that site's {SCRIPTS} folder, whose name was not learned")
        if number:
            self.out(f"[outside] left on {self.where}: slurm's own record of job {number} (number, name, command, times)")

    def _remove_script(self, state: str) -> bool:
        """Delete the script that site's `submit.py` wrote for this run; whether its name was known."""
        said = self._call(f"cat {state}/script 2>/dev/null || true").decode(errors="replace").strip()
        script = Path(said)
        own = re.fullmatch(rf"{re.escape(self._job_name)}-\d{{8}}-\d{{6}}(-\d+)?\.sbatch", script.name)
        if not (script.is_absolute() and script.parent.name == SCRIPTS and own):
            return False
        self._call(f"rm -f -- {shlex.quote(said)} && [ ! -e {shlex.quote(said)} ]")
        return True
