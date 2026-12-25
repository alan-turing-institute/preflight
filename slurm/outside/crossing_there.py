"""Runs ON the other machine: one order of `crossing.py`, as JSON on standard input, answered by one JSON line.
Python 3.9, standard library only, one file. No answer and no error holds a link.

    fetch     a piece by its link into PATH.part at its place, and check its hash
    finish    check the whole of PATH.part and give it its name
    describe  the size and the hashes of PATH and of its pieces
    put       a piece of PATH to its link
"""

from __future__ import annotations

import hashlib
import http.client
import json
import os
import sys
import time
import urllib.error
import urllib.request

BLOCK = 1 << 20
SOCKET_S = 120


class Failed(Exception):
    pass


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *_args):  # a followed redirect is a call nobody counted
        return None


class Piece:
    """`size` bytes of a file as the body of an upload, cut off at `until`."""

    def __init__(self, source, size, until):
        self.source, self.left, self.until = source, size, until

    def read(self, count=-1):
        if time.monotonic() > self.until:
            raise Failed("the upload took too long")
        data = self.source.read(min(self.left, BLOCK if count < 0 else count))
        if not data and self.left:
            raise Failed("the file became shorter while it was sent")
        self.left -= len(data)
        return data


def sent(order, request, take):
    """Send `request()` at most `tries` times: a dropped connection is tried again."""
    opener, why = urllib.request.build_opener(NoRedirect), ""
    for attempt in range(order["tries"]):
        if attempt:
            time.sleep(2 ** attempt)
        try:
            with opener.open(request(), timeout=SOCKET_S) as answer:
                return take(answer)
        except urllib.error.HTTPError as error:
            why = f"HTTP {error.code}"
            error.close()
            if error.code < 500 and error.code != 429:
                break
        except (OSError, http.client.HTTPException) as error:
            why = type(getattr(error, "reason", error)).__name__
    raise Failed(f"the piece did not get through ({why})")


def hashed(path, offset=0, size=None):
    found = hashlib.sha256()
    with open(path, "rb") as handle:
        handle.seek(offset)
        left = os.path.getsize(path) if size is None else size
        while left:
            data = handle.read(min(left, BLOCK))
            if not data:
                raise Failed("the file became shorter while it was read")
            found.update(data)
            left -= len(data)
    return found.hexdigest()


def fetch(order, path, until):
    def take(answer):
        found, got = hashlib.sha256(), 0
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with os.fdopen(os.open(path + ".part", os.O_WRONLY | os.O_CREAT, 0o666), "wb") as handle:
            handle.seek(order["offset"])
            while got <= order["size"]:
                data = answer.read(BLOCK)
                if not data:
                    break
                if time.monotonic() > until:
                    raise Failed("the download took too long")
                got += len(data)
                if got <= order["size"]:
                    found.update(data)
                    handle.write(data)
        if got != order["size"] or found.hexdigest() != order["sha256"]:
            raise Failed("a piece arrived damaged")
        return {}

    return sent(order, lambda: urllib.request.Request(order["url"]), take)


def finish(order, path, _until):
    part = path + ".part"
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with os.fdopen(os.open(part, os.O_WRONLY | os.O_CREAT, 0o666), "wb") as handle:
        handle.truncate(order["size"])
    if hashed(part) != order["sha256"]:
        raise Failed("the whole file differs from the one that was sent")
    os.replace(part, path)
    return {}


def describe(order, path, _until):
    size = os.path.getsize(path)
    pieces = [hashed(path, offset, min(order["piece"], size - offset)) for offset in range(0, size, order["piece"])]
    return {"size": size, "sha256": hashed(path, 0, size), "pieces": pieces}


def put(order, path, until):
    with open(path, "rb") as handle:
        def request():
            handle.seek(order["offset"])
            headers = dict(order["headers"], **{"Content-Length": str(order["size"])})
            return urllib.request.Request(order["url"], data=Piece(handle, order["size"], until), headers=headers, method="PUT")

        return sent(order, request, lambda answer: {})


def main():
    order = json.load(sys.stdin)
    until = time.monotonic() + order["within_s"]
    try:
        act = {"fetch": fetch, "finish": finish, "describe": describe, "put": put}[order["do"]]
        answer = act(order, os.path.expanduser(order["path"]), until)
    except Failed as error:
        answer = {"error": str(error)}
    except OSError as error:
        answer = {"error": f"{type(error).__name__}: {error.strerror or 'no reason given'}"}
    except Exception as error:  # noqa: BLE001  whatever it is: its text may hold the link
        answer = {"error": type(error).__name__}
    print(json.dumps(answer))


if __name__ == "__main__":
    main()
