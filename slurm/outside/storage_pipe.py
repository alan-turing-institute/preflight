"""The way in to a machine that can only be handed commands, as an ssh ProxyCommand: a connection to a port there that crosses a `[storage.NAME]`.

    storage_pipe.py STORAGE PORT COMMAND...

COMMAND is handed one shell line as its last word, and that line's input: it must run it there, as `ssh HOST LINE` would. So ssh, rsync and all that uses
them work while no direct way is open. The login, its encryption and the check of the host's key stay ssh's own: the storage sees what a wire would.
A round trip takes about half a second to two seconds, so callers should share one connection (`remote.shared_ssh`), and `ServerAliveInterval` must be set,
at most a minute. Every call is counted before it is sent, for both ends, in the storage's own record (`bucket.py`), whose monthly limit ends the pipe.
"""

from __future__ import annotations

import contextlib
import dataclasses
import os
import signal
import subprocess
import sys
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

sys.path[:] = [str(Path(__file__).resolve().parent.parent), *(entry for entry in sys.path if Path(entry or ".").resolve() != Path(__file__).resolve().parent)]

import site_config

from outside import storage_pipe_there as pipe
from outside.bucket import PUT_HEADERS, Bucket, Cost, presigned
from outside.provider import Refused, Unreachable

THERE = Path(pipe.__file__)
#: Places in each ring: the storage takes one write a second to a name.
PLACES = 32
#: How long the links live: a connection older than this breaks, and ssh makes a new one.
LINKS_S = 86400
#: Calls are booked this many at a time, for both ends; what is not sent is given back when the connection ends.
BOOKED = 50
#: How long the other end has to say goodbye.
GOODBYE_S = 10.0
DROPPERS = 8
START_S = 90.0
#: Run there: keeps the program it is handed in a file only its user can read, which deletes itself, and leaves it running.
START_LINE = 'f=$(mktemp) && cat > "$f" && (setsid nohup python3 "$f" >/dev/null 2>&1 </dev/null &)'


class Counter:
    """Books calls of both ends a batch at a time, before they are sent."""

    def __init__(self, bucket: Bucket) -> None:
        self.bucket, self.left, self.lock, self.ahead = bucket, dict.fromkeys((Cost.READ, Cost.WRITE), 0), threading.Lock(), BOOKED

    def __call__(self, reads: int, writes: int) -> None:
        with self.lock:
            for cost, uses in ((Cost.READ, reads), (Cost.WRITE, writes)):
                if self.left[cost] < uses:
                    more = max(self.ahead, uses)
                    self.bucket.book(cost, more)
                    self.left[cost] += more
                self.left[cost] -= uses

    def settle(self, notes: int) -> None:
        """Give back what was booked and not sent, but for ``notes``: writes of the other end that this one never sees. What is sent after this is booked call by call."""
        with self.lock:
            self.left[Cost.WRITE] -= notes
            for cost, unsent in self.left.items():
                self.bucket.book(cost, -unsent)
            self.left, self.ahead = dict.fromkeys(self.left, 0), 0


def ends(bucket: Bucket, prefix: str) -> tuple[pipe.Links, pipe.Links]:
    """The links of this end and of the other."""
    when = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")

    def link(method: str, name: str) -> str:
        site = bucket.storage
        return presigned(method, site.endpoint, f"/{site.bucket}/{prefix}/{name}", {"host": bucket.host, **(PUT_HEADERS if method == "PUT" else {})}, bucket.keys, site.region, when, LINKS_S)

    up, down = ([f"{way}{place}" for place in range(PLACES)] for way in ("up", "down"))

    def end(write: list[str], read: list[str], theirs: str, ours: str) -> pipe.Links:
        return pipe.Links([link("PUT", name) for name in write], [link("GET", name) for name in read], link("GET", theirs), link("PUT", ours))

    return end(up, down, "up-read", "down-read"), end(down, up, "down-read", "up-read")


def program(links: pipe.Links, port: int) -> bytes:
    return f"{THERE.read_text(encoding='utf-8')}\n\nos.unlink(__file__)\nserve(Links(**{dataclasses.asdict(links)!r}), {port})\n".encode()


def connect(bucket: Bucket, port: int, command: list[str], here: int = 0, out: int = 1) -> bool:
    """Until either side ends; whether it did so in good order."""
    bucket.ready()
    prefix = f"pipe/{uuid.uuid4().hex}"
    mine, theirs = ends(bucket, prefix)
    counter = Counter(bucket)
    end = pipe.End(mine, counter)
    done = subprocess.run([*command, START_LINE], input=program(theirs, port), capture_output=True, check=False, timeout=START_S)
    if done.returncode:
        raise Unreachable(f"the other end could not be started (exit {done.returncode}): {done.stderr.decode(errors='replace').strip()[-300:]}")
    failed: list[Exception] = []

    def receive() -> None:
        try:
            end.receive(lambda data: pipe.write_all(out, data))
        except (pipe.Broken, Refused, OSError) as error:
            failed.append(error)
        end.over.set()

    def send() -> None:
        try:
            end.send(lambda: pipe.gathered(here))
        except (pipe.Broken, Refused, OSError) as error:
            failed.append(error)
            end.over.set()
        sent.set()

    sent = threading.Event()
    threads = [threading.Thread(target=work, daemon=True) for work in (receive, send)]
    for thread in threads:
        thread.start()
    try:
        while not sent.wait(0.5) and not end.over.is_set():
            pass
        if not failed:
            end.over.wait(GOODBYE_S)
    finally:
        end.over.set()
        if failed:
            print(f"storage_pipe: the connection through the storage broke: {failed[0]}", file=sys.stderr, flush=True)
        for file in (here, out, 2) if here == 0 else ():  # whoever waits for the end of ssh's output need not wait for the clearing
            os.dup2(os.open(os.devnull, os.O_RDWR), file)
        used = [*(f"up{place}" for place in range(min(PLACES, end.frames["sent"]))), *(f"down{place}" for place in range(min(PLACES, end.frames["got"] + 1))),
                "up-read", "down-read"]
        try:
            with ThreadPoolExecutor(DROPPERS) as each:
                list(each.map(lambda name: bucket.drop(f"{prefix}/{name}"), used))
        finally:
            with contextlib.suppress(Refused):  # past the limit nothing can be given back either
                counter.settle(end.frames["sent"] // (PLACES // 2))
    return not failed


def main(argv: list[str]) -> int:
    signal.signal(signal.SIGHUP, signal.SIG_IGN)  # ssh sends it when it ends; the end of its input says the same, and the other end is told first
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(255))  # a service that ends takes its ssh along: what is in the storage is still cleared
    name, port, *command = argv
    try:
        return 0 if connect(Bucket(site_config.load().storages[name]), int(port), command) else 255
    except (Unreachable, Refused, subprocess.TimeoutExpired, KeyError) as error:
        print(f"storage_pipe: {error if not isinstance(error, subprocess.TimeoutExpired) else 'the other end did not start in time'}", file=sys.stderr)
        return 255


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
