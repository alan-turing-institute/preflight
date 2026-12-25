#!/usr/bin/env python3
"""Runs ON a machine that accepts no logins and takes jobs from a pool all the same: it calls there over ssh, takes one job at a time, and
sends its log and results back. Standard library only, one file, Python 3.9 or newer (Apple's own is 3.9).

    ssh HOST gpujobs-pool worker | python3 - install --host HOST --name NAME [--title TEXT] [--on-battery] [--nice N]
    python3 ~/.gpujobs/worker.py off | on | status | uninstall

`off`: take no new job, and let the one here stand still until `on`. On battery it does both by itself, unless installed with `--on-battery`.
It renews itself from the pool, and needs no root. It runs under launchd on macOS and under the
user's own systemd on Linux; elsewhere start `worker.py run` your own way.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import platform
import plistlib
import shlex
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

HOME = Path(os.environ.get("GPUJOBS_WORKER_HOME") or "~/.gpujobs").expanduser()
SELF, SETTINGS, KEY, RUNS, OFF, SAID, CALLED = (HOME / name for name in ("worker.py", "worker.json", "key", "runs", "off", "worker.log", "called"))
LABEL = "org.gpujobs.worker"
AGENT = Path("~/Library/LaunchAgents").expanduser() / f"{LABEL}.plist"
UNIT = Path("~/.config/systemd/user/gpujobs-worker.service").expanduser()
#: Where Linux says what feeds the machine.
POWER = Path("/sys/class/power_supply")
#: Asked of the Python with PyTorch: the name of an Intel GPU it can use.
INTEL_GPU = "import torch; print(torch.xpu.get_device_name(0) if torch.xpu.is_available() else '')"
#: Seconds between two calls, and while there is work here.
IDLE_S, BUSY_S = 30, 10
CALL_S, COPY_S = 60, 6 * 3600
#: The most of a log one call sends, the size `ssh_machine.py` reads.
LOG_BYTES = 4_000_000
#: Room for a pack and what is in it.
COPIES = 2
#: So long after its start a runner may not have made its lock yet.
START_S = 30
UNLOAD_TRIES = 10
#: The installer waits this long for the worker to reach the pool: macOS may refuse it what a program in a terminal may do (Apple TN3179).
FIRST_CALL_S = 75
#: Where a Python with PyTorch usually is: here, in the home folder or up to so many folders below it.
ENVIRONMENT, BELOW = ".venv/bin/python", 3
#: Folders of the home folder that macOS lets a program see only once the user agrees, for each, and those of its own programs.
APART = frozenset({"Library", "Desktop", "Documents", "Downloads", "Movies", "Music", "Pictures"}) if platform.system() == "Darwin" else frozenset()
#: No folder is opened after so long a search: one of a cloud drive that is offline can take a minute to answer.
SEARCH_S = 60
#: One connection for many calls, where its socket's path is short enough: 104 bytes on macOS, with 41 for `%C` and 17 that ssh adds.
SHARED = ("-o", "ControlMaster=auto", "-o", f"ControlPath={HOME}/ssh-%C", "-o", "ControlPersist=600") if len(os.fsencode(HOME)) < 40 else \
    ("-o", "ControlMaster=no", "-o", "ControlPath=none")  # nor a connection the user has open with their own key


class CannotTake(Exception):
    """The work cannot be run here; the message names why."""


class NoCall(Exception):
    """The pool could not be reached, or did not take what was sent."""


def say(line: str) -> None:
    print(time.strftime("%F %T"), line, flush=True)


def told(*argv: str) -> str:
    try:
        return subprocess.run(argv, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL, check=False, timeout=CALL_S).stdout.decode(errors="replace")
    except (OSError, subprocess.TimeoutExpired):
        return ""


def on_battery() -> bool:
    """When it is not told, the machine counts as on mains."""
    if platform.system() == "Linux":
        try:
            mains = [(supply / "online").read_text().strip() for supply in POWER.iterdir() if (supply / "type").read_text().strip() == "Mains"]
        except OSError:
            return False
        return bool(mains) and "1" not in mains
    return "Battery Power" in told("pmset", "-g", "batt").partition("\n")[0]


class Worker:
    def __init__(self, settings: dict) -> None:
        self.settings = settings
        self.sent: dict[str, int] = {}  # how much of each log the pool has

    # -- calls --------------------------------------------------------------------------------------------------------

    def call(self, *words: str, given=subprocess.DEVNULL, data: bytes | None = None, into=subprocess.PIPE, limit_s: float = CALL_S) -> bytes:
        argv = ["ssh", "-i", str(KEY), "-o", "IdentitiesOnly=yes", "-o", "IdentityAgent=none", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", "-o", "ServerAliveInterval=15",
                "-o", "ServerAliveCountMax=3", "-o", "ClearAllForwardings=yes", *SHARED, self.settings["host"], shlex.join(words)]
        try:
            done = subprocess.run(argv, stdout=into, stderr=subprocess.PIPE, check=False, timeout=limit_s, **({"stdin": given} if data is None else {"input": data}))
        except subprocess.TimeoutExpired:
            raise NoCall(f"`{words[0]}` took over {limit_s:g} s") from None
        if done.returncode:
            raise NoCall(f"`{words[0]}` failed: {done.stderr.decode(errors='replace').strip()[-300:] or done.returncode}")
        return done.stdout or b""

    # -- the runs here ------------------------------------------------------------------------------------------------

    def held(self) -> list[str]:
        return sorted(path.name for path in RUNS.iterdir() if (path / "plan.json").exists()) if RUNS.is_dir() else []

    def lives(self, run: Path) -> bool:
        """Its runner holds a lock for as long as it lives; a process number may be another's after a restart."""
        try:
            since = time.time() - (run / "started").stat().st_mtime
        except FileNotFoundError:
            return False
        if 0 <= since < START_S and not (run / "alive").exists():
            return True
        try:
            with (run / "alive").open("r+") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except FileNotFoundError:
            return False
        except OSError:
            return True
        return False

    def take(self, name: str, size: int) -> None:
        """Fetch and unpack it; the next look starts it, if it is still wanted then."""
        fresh = RUNS / (name + ".part")
        shutil.rmtree(fresh, ignore_errors=True)
        fresh.mkdir(parents=True)
        try:
            if (free := shutil.disk_usage(fresh).free) < COPIES * size:
                raise CannotTake(f"that machine has {free / 1e9:.1f} GB free, and the work needs {COPIES * size / 1e9:.1f} while it is unpacked")
            self.unpack(name, size, fresh)
            fresh.rename(RUNS / name)
        except CannotTake as error:
            self.end(fresh, {"refused": str(error)})
            self.put(name, fresh / "outcome.json")
        finally:
            shutil.rmtree(fresh, ignore_errors=True)

    def unpack(self, name: str, size: int, fresh: Path) -> None:
        pack = fresh / "work.bin"
        with pack.open("wb") as target:
            self.call("get", name, into=target, limit_s=COPY_S)
        if pack.stat().st_size != size:
            raise NoCall(f"{pack.stat().st_size} bytes of {size} came")
        done = subprocess.run(["tar", "-xf", str(pack), "-C", str(fresh)], check=False, stdin=subprocess.DEVNULL, stderr=subprocess.PIPE)
        if done.returncode:
            raise CannotTake(f"the work could not be unpacked there: {done.stderr.decode(errors='replace').strip()[-300:]}")
        pack.unlink()

    def end(self, run: Path, how: dict) -> None:
        beside = run / "outcome.part"
        beside.write_text(json.dumps(dict(how, over=time.time())))
        beside.rename(run / "outcome.json")

    def end_command(self, run: Path) -> None:
        """End what a runner that was killed has left at work. By number and start time: the number may be another's by now."""
        try:
            command = json.loads((run / "command.json").read_text())
            if command["began"] and told("env", "LC_ALL=C", "ps", "-o", "lstart=", "-p", str(command["pid"])).strip() == command["began"]:
                os.killpg(command["pid"], signal.SIGKILL)
        except (OSError, ValueError, KeyError):
            return

    def start(self, run: Path) -> None:
        (run / "started").touch()
        awake = ["caffeinate", "-s"] if shutil.which("caffeinate") else []  # valid on mains only (caffeinate(8))
        with (run / "log").open("ab") as log:
            subprocess.Popen([*awake, "nice", "-n", str(self.settings["nice"]), sys.executable, str(run / "tools" / "pull_run.py"), str(run)],
                             stdin=subprocess.DEVNULL, stdout=log, stderr=log, start_new_session=True, cwd=run, env={**os.environ, "PYTHONUNBUFFERED": "1"})
        say(f"{run.name} started")

    def tell(self, run: Path, stop: float | None, *, freeze: bool) -> None:
        if stop is not None and not (run / "stop").exists():
            beside = run / "stop.part"
            beside.write_text(f"{stop:g}")
            beside.rename(run / "stop")
        if freeze:
            (run / "freeze").touch()
        else:
            (run / "freeze").unlink(missing_ok=True)

    def send(self, run: Path, *, full: bool) -> None:
        """All that is new: results and how it ended, in that order, with the log before the end. `full`: the pool has not unpacked the last
        results, so more of them wait, but for the end."""
        ended, lives = (run / "outcome.json").exists(), self.lives(run)
        if not ended and not lives and not (run / "outcome.json").exists():  # looked at again: it may have ended between the two
            self.end_command(run)
            self.end(run, {"why": "the machine was restarted, or the run was ended there by hand"})
            ended = True
        while new := self.new_log(run):
            self.sent[run.name] = int(self.call("log", run.name, str(self.sent.get(run.name, 0)), str(len(new)), data=new, limit_s=COPY_S))
        packs = [] if full and lives else (run / "out").glob("results-*.tar")
        for pack in sorted(packs, key=lambda path: [int(word) for word in path.stem.split("-")[1:]]):
            self.put(run.name, pack)
            pack.unlink()
        if ended and not (run / "told").exists():
            self.put(run.name, run / "outcome.json")
            (run / "told").touch()
            say(f"{run.name} ended")

    def new_log(self, run: Path) -> bytes:
        with (run / "log").open("rb") as log:
            log.seek(self.sent.get(run.name, 0))
            return log.read(LOG_BYTES)

    def put(self, name: str, file: Path) -> None:
        with file.open("rb") as source:
            self.call("put", name, file.name, str(file.stat().st_size), given=source, limit_s=COPY_S)

    def drop(self, run: Path) -> bool:
        """Delete a run the pool no longer wants, once nothing of it runs."""
        if self.lives(run):
            self.tell(run, 0.0, freeze=False)
            return False
        self.end_command(run)
        shutil.rmtree(run, ignore_errors=True)
        self.sent.pop(run.name, None)
        say(f"{run.name} deleted")
        return True

    # -- the loop -----------------------------------------------------------------------------------------------------

    def holds(self) -> str:
        return "it was switched off there" if OFF.exists() else "it runs on its battery" if self.settings["mains_only"] and on_battery() else ""

    def renew(self, wanted: str) -> None:
        if hashlib.sha256(SELF.read_bytes()).hexdigest() == wanted:
            return
        text = self.call("worker")
        if hashlib.sha256(text).hexdigest() != wanted:
            raise NoCall("the new worker did not come whole")
        compile(text, "worker", "exec")  # never one this Python cannot read
        write(SELF, text)
        say("renewed")
        os.execv(sys.executable, [sys.executable, str(SELF), "run"])

    def look(self) -> bool:
        """One round; whether there is work here."""
        holds, held = self.holds(), self.held()
        answer = json.loads(self.call("look", data=json.dumps({"at": time.time(), "root": str(RUNS), "holds": holds, "runs": held}).encode()))
        for name in held:
            run = RUNS / name
            wanted = answer["runs"].get(name)
            if wanted is None:
                self.drop(run)
            elif (run / "started").exists():
                self.tell(run, wanted["stop"], freeze=bool(holds))
                self.send(run, full=wanted["full"])
            elif wanted["stop"] is not None:
                (run / "started").touch()  # told to stop before it began: it ends without having run
            elif not holds:
                self.start(run)
        self.renew(answer["worker"])
        if not holds and not self.held():
            for name, wanted in answer["runs"].items():
                if wanted["size"] and wanted["stop"] is None:
                    self.take(name, wanted["size"])
                    return self.look() if self.held() else False  # at once: it may have been cancelled while it was on its way
        return bool(self.held())

    def run(self) -> None:
        trouble, busy = "", False
        while True:
            try:
                busy = self.look()
                CALLED.touch()
                if trouble:
                    say("the pool answers again")
                trouble = ""
            except (NoCall, OSError, ValueError, KeyError, subprocess.SubprocessError, SyntaxError) as error:
                if type(error).__name__ + str(error)[:40] != trouble:  # once, not each half minute of a night
                    say(f"{error}; tried again")
                trouble = type(error).__name__ + str(error)[:40]
            time.sleep(BUSY_S if busy else IDLE_S)


# -- putting it there, and taking it away -------------------------------------------------------------------------------


def write(path: Path, content: bytes, mode: int = 0o600) -> None:
    beside = path.with_name(path.name + ".new")
    beside.write_bytes(content)
    beside.chmod(mode)
    beside.replace(path)


def environments() -> list[str]:
    """The Pythons in the usual places, the nearest first. Hidden folders and links are left out (macOS shows a cloud drive as a link),
    and a folder that cannot be read is passed over."""
    found, folders, until = [], [Path.home()], time.monotonic() + SEARCH_S
    for _ in range(BELOW + 1):
        below = []
        for folder in folders:
            if time.monotonic() > until:
                return found
            try:
                if (folder / ENVIRONMENT).exists():
                    found.append(str(folder / ENVIRONMENT))
                with os.scandir(folder) as inside:
                    names = sorted(one.name for one in inside if one.is_dir(follow_symlinks=False) and not one.name.startswith("."))
            except OSError:
                continue
            below += [folder / name for name in names if folder != Path.home() or name not in APART]
        folders = below
    return found


def torch_python() -> str:
    """The Python of this user with the newest PyTorch, of the usual places; "" for none."""
    found = []
    for python in ["python3", *environments()]:
        version = told(python, "-c", 'import importlib.metadata as m; print(m.version("torch"))').strip()
        if version:
            found.append(([int(word) for word in version.partition("+")[0].split(".") if word.isdigit()], python))
    return max(found)[1] if found else ""


def facts() -> dict[str, object]:
    """What the pool lists the machine as."""
    python = torch_python()
    if platform.system() == "Darwin":
        chip, memory = told("sysctl", "-n", "machdep.cpu.brand_string").strip(), int(told("sysctl", "-n", "hw.memsize") or 0)
        runs = "mps" if platform.machine() == "arm64" else "cpu"
    else:
        gpu = told(python, "-c", INTEL_GPU).strip() if python else ""
        chip, memory, runs = gpu or platform.machine(), os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES"), "xpu" if gpu else "cpu"
    for word in ("Apple", "(R)", "(TM)", "Graphics"):  # no part of a short name
        chip = chip.replace(word, "")
    name = "".join(letter for letter in chip if letter.isascii() and letter.isalnum()) or "CPU"
    return {"name": name, "runs": runs, "cores": os.cpu_count() or 1, "ram_gb": round(memory / 1e9, 1), "torch_python": python}


def by_systemd() -> bool:
    """Whether this user's own systemd can run the worker."""
    return platform.system() == "Linux" and bool(told("systemctl", "--user", "show-environment"))


def unload() -> None:
    if platform.system() == "Linux":
        if UNIT.exists():
            subprocess.run(["systemctl", "--user", "disable", "--now", UNIT.name], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
        return
    subprocess.run(["launchctl", "bootout", f"gui/{os.getuid()}/{LABEL}"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)


def load() -> None:
    if platform.system() == "Linux":
        UNIT.parent.mkdir(parents=True, exist_ok=True)
        # KillMode=process: a job has a session of its own and outlives a worker that renews itself, as under launchd
        write(UNIT, (f"[Unit]\nDescription=lifecycle=service gpujobs worker\n\n[Service]\nExecStart=\"{sys.executable}\" \"{SELF}\" run\nRestart=always\nRestartSec={IDLE_S}\nKillMode=process\n"
                     f"StandardOutput=append:{SAID}\nStandardError=append:{SAID}\n\n[Install]\nWantedBy=default.target\n").encode(), 0o644)
        for words in (("daemon-reload",), ("enable", UNIT.name), ("restart", UNIT.name)):
            subprocess.run(["systemctl", "--user", *words], check=True)
        return
    AGENT.parent.mkdir(parents=True, exist_ok=True)
    # Interactive: no limits of launchd's own (launchd.plist(5)); the command runs under `nice`
    write(AGENT, plistlib.dumps({"Label": LABEL, "ProgramArguments": [sys.executable, str(SELF), "run"], "RunAtLoad": True, "KeepAlive": True,
                                 "ProcessType": "Interactive", "StandardOutPath": str(SAID), "StandardErrorPath": str(SAID),
                                 "EnvironmentVariables": {"PATH": os.environ["PATH"]}}), 0o644)
    unload()
    for _ in range(UNLOAD_TRIES):  # the old one may take a moment to go
        done = subprocess.run(["launchctl", "bootstrap", f"gui/{os.getuid()}", str(AGENT)], stderr=subprocess.PIPE, check=False)
        if not done.returncode:
            return
        time.sleep(1)
    raise SystemExit(f"launchctl did not start it: {done.stderr.decode(errors='replace').strip()}")


def install(asked: argparse.Namespace) -> None:
    HOME.mkdir(mode=0o700, parents=True, exist_ok=True)
    by_hand = ["ssh", "-o", "ClearAllForwardings=yes", asked.host]  # with the key this user has
    text = subprocess.run([*by_hand, "gpujobs-pool worker"], stdout=subprocess.PIPE, stdin=subprocess.DEVNULL, check=True).stdout
    write(SELF, text)
    if not KEY.exists():
        subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-C", f"gpujobs-worker-{asked.name}", "-f", str(KEY)], check=True, stdin=subprocess.DEVNULL)
    write(SETTINGS, json.dumps({"host": asked.host, "name": asked.name, "mains_only": not asked.on_battery, "nice": asked.nice}).encode())
    words = ["gpujobs-pool", "add", asked.name, "--kind", "pull", "--worker-key", KEY.with_suffix(".pub").read_text().strip(), "--facts", json.dumps(facts()), "--yes",
             *(["--title", asked.title] if asked.title else [])]
    done = subprocess.run([*by_hand, shlex.join(words)], stdin=subprocess.DEVNULL, check=False)
    if done.returncode:
        raise SystemExit("the pool did not take this machine: see above")
    if platform.system() == "Darwin" or by_systemd():
        CALLED.unlink(missing_ok=True)
        load()
        until = time.monotonic() + FIRST_CALL_S
        while not CALLED.exists() and time.monotonic() < until:
            time.sleep(1)
        if not CALLED.exists():
            allow = f"If {asked.host} is on your own network, allow Python and ssh in System Settings, Privacy & Security, Local Network; " if platform.system() == "Darwin" else ""
            raise SystemExit(f"the worker runs but could not reach the pool:\n{told('tail', '-n', '3', str(SAID))}{allow}the worker goes on trying by itself")
        print(f"[worker] {asked.name} takes jobs now. `python3 {SELF} off` stops that, `on` starts it again, `uninstall` removes it")
    else:
        print(f"[worker] start it with: {shlex.join([sys.executable, str(SELF), 'run'])}")


def uninstall() -> None:
    unload()
    AGENT.unlink(missing_ok=True)
    UNIT.unlink(missing_ok=True)
    for run in RUNS.iterdir() if RUNS.is_dir() else ():
        if Worker({}).lives(run):
            (run / "stop").write_text("0")
            print(f"[worker] {run.name} was at work and is stopped")
    print(f"[worker] stopped. Delete {HOME} when you like, and run `gpujobs-pool remove NAME` in the pool")


def status() -> None:
    settings = json.loads(SETTINGS.read_text())
    worker = Worker(settings)
    print(f"{settings['name']}, for the pool at {settings['host']}: {worker.holds() or 'takes jobs'}; here: {', '.join(worker.held()) or 'no job'}")
    print(told("tail", "-n", "5", str(SAID)), end="")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="what", required=True)
    new = sub.add_parser("install")
    new.add_argument("--host", required=True, help="how ssh reaches the pool from here")
    new.add_argument("--name", required=True, help="what the pool calls this machine")
    new.add_argument("--title", default="", help="what its pages call it")
    new.add_argument("--on-battery", action="store_true", help="work on battery too")
    new.add_argument("--nice", type=int, default=10, help="how far jobs stand back behind your own programs, 0 to 19 (default 10)")
    for name in ("run", "on", "off", "status", "uninstall"):
        sub.add_parser(name)
    asked = parser.parse_args()
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    if asked.what == "install":
        install(asked)
    elif asked.what == "run":
        Worker(json.loads(SETTINGS.read_text())).run()
    elif asked.what == "off":
        OFF.touch()
    elif asked.what == "on":
        OFF.unlink(missing_ok=True)
    elif asked.what == "status":
        status()
    else:
        uninstall()
    return 0


if __name__ == "__main__":
    sys.exit(main())
