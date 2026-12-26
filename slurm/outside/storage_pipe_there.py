"""Both ends of one connection that crosses object storage (`storage_pipe.py` says what for). It also runs ON the other machine, sent there with
its links after it: one file, standard library only, Python 3.9.

Each direction is a ring of objects. The writer puts frame n (its number, then the bytes) on place n of the ring; the reader asks for the next place until
that number stands there, and says now and then how far it has read, so that no frame is written over before it was read. An empty frame is the end.
"""

from __future__ import annotations

import contextlib
import http.client
import os
import select
import socket
import struct
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from urllib.parse import urlsplit

NUMBER = struct.Struct(">Q")
#: Most bytes of a frame, and how long the writer waits for more before it sends a small one: each frame is a call that is counted.
FRAME, GATHER_S = 1 << 20, 0.02
#: How long the reader waits between two looks: a tenth of the quiet so far, within these.
LOOK_MIN_S, LOOK_MAX_S = 0.1, 2.0
#: The other end sends nothing for this long: it is gone. ssh must say something more often (`ServerAliveInterval`).
QUIET_S = 300.0
SOCKET_S = 60.0
#: Signed into every link that writes (`bucket.PUT_HEADERS`): only this class has a free allowance.
PUT_HEADERS = {"x-amz-storage-class": "STANDARD"}
TRIES = 6
OK, MISSING, TOO_MANY, SERVER_ERROR = 200, 404, 429, 500


class Broken(Exception):
    pass


@dataclass
class Links:
    """What one end may do: a link for each place of the ring it writes and of the one it reads, and for the two notes of how far was read."""

    write: list[str]
    read: list[str]
    read_note: str  # what the other end has read
    write_note: str  # what this end has read


@dataclass
class End:
    links: Links
    count: Callable[[int, int], None] = lambda _reads, _writes: None  # books the calls of both ends, before they are sent
    active: float = field(default_factory=time.monotonic)
    over: threading.Event = field(default_factory=threading.Event)
    frames: dict[str, int] = field(default_factory=lambda: {"sent": 0, "got": 0})
    kept: dict[int, http.client.HTTPConnection] = field(default_factory=dict)

    def _call(self, method: str, link: str, body: bytes | None = None) -> bytes | None:
        """What the storage answers, None for an object that is not there. Each thread keeps one connection of its own."""
        at, me, why = urlsplit(link), threading.get_ident(), ""
        for attempt in range(TRIES):
            if attempt:
                time.sleep(0.25 * 2 ** attempt)  # a place written twice within a second is refused for a moment
            if me not in self.kept:
                self.kept[me] = (http.client.HTTPSConnection if at.scheme == "https" else http.client.HTTPConnection)(at.netloc, timeout=SOCKET_S)
            self.count(*((2, 0) if method == "GET" else (1, 1)))  # the other end looks as often as this one, and reads what this one writes
            try:
                self.kept[me].request(method, f"{at.path}?{at.query}", body=body, headers=PUT_HEADERS if method == "PUT" else {})
                answer = self.kept[me].getresponse()
                said = answer.read()
            except (OSError, http.client.HTTPException) as error:
                self.kept.pop(me).close()
                why = type(error).__name__
                continue
            if answer.status == OK:
                return said
            if answer.status == MISSING and method == "GET":
                return None
            why = f"HTTP {answer.status}"
            if answer.status != TOO_MANY and answer.status < SERVER_ERROR:
                break
        raise Broken(f"the storage did not take a {method} ({why})")  # never the link: it is as good as a key

    def _look_again(self) -> None:
        self.over.wait(min(max((time.monotonic() - self.active) / 10, LOOK_MIN_S), LOOK_MAX_S))

    def send(self, take: Callable[[], bytes]) -> None:
        """Until `take` gives nothing more, which is sent too."""
        places, read_there, data = len(self.links.write), 0, b"."
        for number in range(1 << 62):
            if not data or self.over.is_set():
                return
            data = take()
            while number - read_there >= places:
                note = self._call("GET", self.links.read_note)
                read_there = NUMBER.unpack(note)[0] if note else 0
                if number - read_there >= places:
                    self._look_again()
                    if self.over.is_set():
                        return
            self._call("PUT", self.links.write[number % places], NUMBER.pack(number) + data)
            self.active, self.frames["sent"] = time.monotonic(), number + 1

    def receive(self, give: Callable[[bytes], None]) -> None:
        """Until the other end has sent its last frame."""
        places, heard, number = len(self.links.read), time.monotonic(), 0
        while not self.over.is_set():
            frame = self._call("GET", self.links.read[number % places])
            if not frame or NUMBER.unpack_from(frame)[0] != number:
                if time.monotonic() - heard > QUIET_S:
                    raise Broken(f"the other end said nothing for {QUIET_S:.0f} s")
                self._look_again()
                continue
            self.count(0, 1)  # the other end wrote it
            self.active = time.monotonic()
            number += 1
            self.frames["got"] = number
            if len(frame) == NUMBER.size:
                return
            give(frame[NUMBER.size:])
            heard = time.monotonic()  # not before: who takes it may be slow
            if number % (places // 2) == 0:
                self._call("PUT", self.links.write_note, NUMBER.pack(number))


def gathered(file: int) -> bytes:
    """What can be read there now, and what follows at once; empty at its end."""
    parts = [os.read(file, FRAME)]
    while parts[-1] and sum(map(len, parts)) < FRAME and select.select([file], [], [], GATHER_S)[0]:
        parts.append(os.read(file, FRAME - sum(map(len, parts))))
    return b"".join(parts)


def write_all(file: int, data: bytes) -> None:
    left = memoryview(data)
    while left:
        left = left[os.write(file, left):]


def serve(links: Links, port: int) -> None:
    """Join the pipe to a port of this machine, until either side ends."""
    end = End(links)
    with socket.create_connection(("127.0.0.1", port)) as there:

        def back() -> None:
            with contextlib.suppress(Broken, OSError):
                end.send(lambda: gathered(there.fileno()))
            end.over.set()

        thread = threading.Thread(target=back, daemon=True)
        thread.start()
        with contextlib.suppress(Broken, OSError):
            end.receive(there.sendall)
        with contextlib.suppress(OSError):
            there.shutdown(socket.SHUT_RDWR)  # `back` reads the end, and sends it
        thread.join(SOCKET_S)
