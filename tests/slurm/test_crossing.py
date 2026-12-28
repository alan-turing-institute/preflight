"""A file crosses to another machine and back through a bucket, against a stand-in for the storage service on this machine."""

from __future__ import annotations

import base64
import dataclasses
import hashlib
import io
import json
import os
import shlex
import socket
import subprocess
import sys
import threading
import urllib.error
import urllib.request
from collections import Counter
from collections.abc import Iterator
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qsl, unquote, urlsplit
from xml.etree import ElementTree

import pytest
from outside import bucket as storage
from outside import crossing
from outside.provider import NotCopied, Refused, Unreachable

MB = 10**6
PIECE = 2 * MB
KEY_ID, SECRET = "stand-in-id", "stand-in-secret"
START = datetime(2030, 1, 31, 12, tzinfo=UTC).timestamp()


class Service(ThreadingHTTPServer):
    """Just enough of an S3 service. It checks no signature; it does refuse an upload whose length differs from the signed one."""

    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), Handler)
        self.buckets: dict[str, dict[str, bytes]] = {}
        self.rules: dict[str, bytes] = {}
        self.calls: Counter[str] = Counter()
        self.page = 2
        self.damage = self.fail = 0  # that many downloads arrive changed; that many requests are answered 500
        self.forget_rules = False
        self.peak = 0

    @property
    def held(self) -> list[str]:
        return [key for objects in self.buckets.values() for key in objects]


class Handler(BaseHTTPRequestHandler):
    server: Service

    def log_message(self, *_args: object) -> None:
        pass

    def answer(self, status: int = 200, body: bytes = b"", code: str = "") -> None:
        if code:
            body = f"<Error><Code>{code}</Code></Error>".encode()
        self.send_response(status)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def serve(self) -> None:
        url = urlsplit(self.path)
        query = dict(parse_qsl(url.query, keep_blank_values=True))
        name, _, key = unquote(url.path).lstrip("/").partition("/")
        body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        service = self.server
        kind = "lifecycle" if "lifecycle" in query else "object" if key else "bucket" if name else "service"
        service.calls[f"{self.command} {kind}"] += 1
        if service.fail:
            service.fail -= 1
            return self.answer(500)
        if "X-Amz-Signature" in query:
            signed = query["X-Amz-SignedHeaders"].split(";")
            if any(self.headers.get(one) is None for one in signed):
                return self.answer(403, code="SignatureDoesNotMatch")
        elif not self.headers.get("Authorization", "").startswith("AWS4-HMAC-SHA256 "):
            return self.answer(403, code="AccessDenied")
        objects = service.buckets.get(name)
        if kind == "service":
            names = "".join(f"<Bucket><Name>{one}</Name></Bucket>" for one in sorted(service.buckets))
            return self.answer(body=f"<ListAllMyBucketsResult><Buckets>{names}</Buckets></ListAllMyBucketsResult>".encode())
        if self.command == "PUT" and kind == "bucket":
            service.buckets[name] = {}
            return self.answer()
        if objects is None:
            return self.answer(404, code="NoSuchBucket")
        if kind == "lifecycle":
            if self.command == "PUT":
                assert self.headers["Content-MD5"] == base64.b64encode(hashlib.md5(body).digest()).decode()
                service.rules[name] = b"<LifecycleConfiguration/>" if service.forget_rules else body
                return self.answer()
            return self.answer(body=service.rules[name]) if name in service.rules else self.answer(404, code="NoSuchLifecycleConfiguration")
        if kind == "bucket":
            return self.listing(objects, int(query.get("continuation-token", 0))) if query else self.answer()
        if self.command == "PUT":
            assert self.headers["x-amz-storage-class"] == "STANDARD"
            stated = self.headers.get("x-amz-content-sha256")
            assert not stated or stated == hashlib.sha256(body).hexdigest()
            objects[key] = body
            total = sum(len(data) for held in service.buckets.values() for data in held.values())
            service.peak = max(service.peak, total)
            return self.answer()
        if self.command == "DELETE":
            objects.pop(key, None)
            return self.answer(204)
        if key not in objects:
            return self.answer(404, code="NoSuchKey")
        data = objects[key]
        if service.damage:
            service.damage -= 1
            data = bytes([data[0] ^ 1]) + data[1:]
        return self.answer(body=data)

    def listing(self, objects: dict[str, bytes], start: int) -> None:
        keys = sorted(objects)
        end = start + self.server.page
        rows = "".join(f"<Contents><Key>{k}</Key><Size>{len(objects[k])}</Size><LastModified>2030-01-31T12:00:00.000Z</LastModified>"
                       "</Contents>" for k in keys[start:end])
        more = f"<IsTruncated>true</IsTruncated><NextContinuationToken>{end}</NextContinuationToken>" if end < len(keys) else ""
        xmlns = "http://s3.amazonaws.com/doc/2006-03-01/"
        self.answer(body=f'<ListBucketResult xmlns="{xmlns}">{rows}{more}</ListBucketResult>'.encode())

    do_GET = do_PUT = do_HEAD = do_DELETE = serve


class Clock:
    def __init__(self) -> None:
        self.now = START

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds


@pytest.fixture()
def service() -> Iterator[Service]:
    server = Service()
    threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True).start()
    yield server
    server.shutdown()
    server.server_close()


@pytest.fixture()
def keys(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    path = tmp_path / "storage.env"
    path.write_text(f"ACCESS_KEY_ID={KEY_ID}\nSECRET_ACCESS_KEY='{SECRET}'\n")
    path.chmod(0o600)
    return path


def _site(service: Service, keys: Path, **changed: object) -> storage.Storage:
    given = storage.Storage("mine", f"http://127.0.0.1:{service.server_address[1]}", "moving", str(keys), piece_max_gb=PIECE / 1e9)
    return dataclasses.replace(given, **changed)


def _bucket(site: storage.Storage, clock: Clock | None = None) -> storage.Bucket:
    clock = clock or Clock()
    return storage.Bucket(site, opener=storage.no_redirects(urllib.request.ProxyHandler({})), clock=clock, sleep=clock.sleep)


def _here(lines: list[str] | None = None) -> crossing.Call:
    """The other machine is this one: the line runs in `sh`, and only what goes over the connection is given to it."""

    def call(line: str, *, stdin: bytes | None = None, timeout: float | None = None) -> bytes:
        (lines if lines is not None else []).append(line)
        done = subprocess.run(["sh", "-c", line.replace("python3", shlex.quote(sys.executable), 1)], input=stdin,
                              capture_output=True, timeout=timeout, check=False)
        if done.returncode:
            raise Refused(f"the line there failed: {done.stderr.decode()[-500:]}")
        return done.stdout

    return call


def _file(path: Path, size: int) -> Path:
    path.write_bytes(hashlib.shake_256(path.name.encode()).digest(size))
    return path


def test_signatures_are_amazons_worked_examples() -> None:
    # developerguide: sig-v4-header-based-auth and sigv4-query-string-auth
    keys = storage.Keys("AKIAIOSFODNN7EXAMPLE", "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY")
    host, when, empty = "examplebucket.s3.amazonaws.com", "20130524T000000Z", hashlib.sha256(b"").hexdigest()
    plain = {"host": host, "x-amz-content-sha256": empty, "x-amz-date": when}
    body = hashlib.sha256(b"Welcome to Amazon S3.").hexdigest()
    upload = {"date": "Fri, 24 May 2013 00:00:00 GMT", "host": host, "x-amz-content-sha256": body, "x-amz-date": when,
              "x-amz-storage-class": "REDUCED_REDUNDANCY"}
    worked = [("GET", "/test.txt", [], {**plain, "range": "bytes=0-9"}, empty, ("f0e8bdb87c964420e857bd35b5d6ed31"
               "0bd44f0170aba48dd91039c6036bdb41")),
              ("PUT", "/test$file.text", [], upload, body, "98ad721746da40c64f1a55b78f14c238d841ea1380cd77a1b5971af0ece108bd"),
              ("GET", "/", [("lifecycle", "")], plain, empty, "fea454ca298b7da1c68078a5d1bdbfbbe0d65c699e0f91ac7a200a0136783543"),
              ("GET", "/", [("max-keys", "2"), ("prefix", "J")], plain, empty,
               "34b48302e7b5fa45bde8084f4b7868a86f0a534bc59db6670ed5711ef69dc6f7")]
    for method, path, query, headers, payload, signature in worked:
        given = storage.authorization(method, path, query, headers, payload, keys, "us-east-1", when)
        assert given.endswith(f"Signature={signature}"), (method, path, query)
    link = storage.presigned("GET", f"https://{host}", "/test.txt", {"host": host}, keys, "us-east-1", when, 86400)
    assert link.endswith("&X-Amz-Signature=aeeed9bbccd4d02ee5c0109b86d86835f995330da4c265957d157751f604d404")


def test_a_file_crosses_both_ways_and_leaves_nothing(service: Service, keys: Path, tmp_path: Path) -> None:
    held = _bucket(_site(service, keys, hold_max_gb=PIECE / 1e9))  # room for one piece: each must leave before the next
    source = _file(tmp_path / "data.bin", PIECE * 5 // 2)
    lines: list[str] = []
    there, back = tmp_path / "there" / "copy.bin", tmp_path / "back.bin"
    crossing.send(held, _here(lines), source, str(there))
    crossing.bring(held, _here(lines), str(there), back)
    assert there.read_bytes() == back.read_bytes() == source.read_bytes()
    assert not service.held and service.peak <= PIECE and not list(tmp_path.rglob("*.part"))
    empty = _file(tmp_path / "empty.bin", 0)
    crossing.send(held, _here(), empty, str(tmp_path / "there" / "empty.bin"))
    crossing.bring(held, _here(), str(tmp_path / "there" / "empty.bin"), tmp_path / "empty.back")
    assert (tmp_path / "there" / "empty.bin").read_bytes() == (tmp_path / "empty.back").read_bytes() == b""
    assert service.calls["PUT object"] == service.calls["GET object"] == 6
    assert not any(SECRET in line or "X-Amz" in line or "127.0.0.1" in line for line in lines)  # links go on standard input
    record = held.record
    assert record.stat().st_mode & 0o777 == 0o600 and record.parent.stat().st_mode & 0o777 == 0o700
    text = record.read_text() + repr(held.keys)
    assert SECRET not in text and KEY_ID not in text and "X-Amz" not in text
    use = held.use()
    # every call that is not a delete was counted: links as often as they may be sent, the rest as they went
    sent = sum(n for kind, n in service.calls.items() if not kind.startswith("DELETE"))
    assert use.writes + use.reads == sent + 2 * crossing.TRIES * 3 - 2 * 3  # six links, three tries each, one used


def test_damage_on_the_way_is_seen(service: Service, keys: Path, tmp_path: Path) -> None:
    held = _bucket(_site(service, keys))
    source = _file(tmp_path / "data.bin", MB)
    service.damage = 1
    with pytest.raises(NotCopied, match="damaged"):
        crossing.send(held, _here(), source, str(tmp_path / "copy.bin"))
    assert not (tmp_path / "copy.bin").exists() and not service.held
    service.damage = 1
    with pytest.raises(NotCopied, match="content"):
        crossing.bring(held, _here(), str(source), tmp_path / "back.bin")
    assert not (tmp_path / "back.bin").exists() and not service.held
    run = _here()

    def spoiled(line: str, **given: object) -> bytes:  # every piece was right, the whole file there is not
        if b'"finish"' in given["stdin"]:
            (tmp_path / "copy.bin.part").write_bytes(bytes(MB))
        return run(line, **given)

    with pytest.raises(NotCopied, match="whole file"):
        crossing.send(held, spoiled, source, str(tmp_path / "copy.bin"))
    assert not (tmp_path / "copy.bin").exists() and not service.held


def test_a_file_that_changes_there_is_not_delivered(service: Service, keys: Path, tmp_path: Path) -> None:
    source = _file(tmp_path / "data.bin", MB)
    run = _here()

    def call(line: str, **given: object) -> bytes:
        out = run(line, **given)
        if b'"describe"' in given["stdin"]:
            source.write_bytes(bytes(MB))
        return out

    held = _bucket(_site(service, keys))
    with pytest.raises(NotCopied):
        crossing.bring(held, call, str(source), tmp_path / "back.bin")
    assert not (tmp_path / "back.bin").exists() and not service.held

    def between(line: str, **given: object) -> bytes:  # it changed between the hashes of its pieces and that of the whole
        out = run(line, **given)
        if b'"describe"' in given["stdin"]:
            out = json.dumps({**json.loads(out), "sha256": "0" * 64}).encode()
        return out

    with pytest.raises(NotCopied, match="changed there"):
        crossing.bring(held, between, str(source), tmp_path / "back.bin")
    assert not list(tmp_path.glob("back*")) and not service.held


def test_two_uploaders_cannot_both_take_the_last_room(service: Service, keys: Path) -> None:
    # nothing is listed yet: only the reservation stands between the two
    site = _site(service, keys, hold_max_gb=PIECE * 3 / 2 / 1e9)
    _bucket(site).ready()
    # each pauses between reading the records and writing its own: without the lock both would find the room free
    code = ("import sys, time, urllib.request\nfrom outside import bucket as s\n"
            "read = s.Bucket._account\n"
            "def slow(self):\n    found = read(self)\n    time.sleep(0.2)\n    return found\n"
            "s.Bucket._account = slow\n"
            f"held = s.Bucket(s.Storage(**{dataclasses.asdict(site)!r}), opener=s.no_redirects(urllib.request.ProxyHandler({{}})))\n"
            "sys.stdin.readline()\ntry:\n    held.reserve(sys.argv[1], %d)\n    print('got')\n"
            "except s.NoRoom:\n    print('none')\n" % PIECE)
    slurm = str(Path(storage.__file__).parent.parent)
    both = [subprocess.Popen([sys.executable, "-c", f"import sys; sys.path.insert(0, {slurm!r})\n{code}", name],
                             stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) for name in ("one", "two")]
    for one in both:
        one.stdin.write("go\n")
        one.stdin.flush()
    assert sorted(one.communicate(timeout=30)[0].strip() for one in both) == ["got", "none"]


def test_what_others_hold_counts_and_a_reservation_ends(service: Service, keys: Path, tmp_path: Path) -> None:
    clock = Clock()
    held = _bucket(_site(service, keys, hold_max_gb=PIECE * 3 / 2 / 1e9), clock)
    service.buckets["another"] = {f"k{n}": bytes(MB // 2) for n in range(3)}  # 1.5 MB on two pages
    with pytest.raises(storage.NoRoom, match=r"0\.002 GB held"):
        held.reserve("a", PIECE)
    service.buckets["another"] = {}
    held.reserve("a", PIECE)
    with pytest.raises(Refused, match="reserve"):
        held.put("b", _file(tmp_path / "data.bin", PIECE), 0, PIECE)  # nothing starts without its own room
    with pytest.raises(Refused, match="already"):
        held.reserve("a", MB)
    with pytest.raises(storage.NoRoom):
        held.reserve("b", PIECE)
    started = clock()
    # a crossing waits for room, and only as long as it was told
    with pytest.raises(storage.NoRoom), crossing._room(held, 0, PIECE, 100.0):
        pass
    assert clock() - started == 90
    clock.now = started + held.storage.link_s + storage.RESERVE_SPARE_S + 1
    held.reserve("b", PIECE)
    with pytest.raises(Refused, match="piece_max_gb"):
        held.reserve("c", PIECE + 1)
    with pytest.raises(Refused, match="too old"):
        clock.sleep(storage.RESERVE_SPARE_S + 1)
        held.link("b", "PUT", PIECE)


def test_the_months_calls(service: Service, keys: Path, tmp_path: Path) -> None:
    clock = Clock()
    site = _site(service, keys, writes_max=7)
    held = _bucket(site, clock)
    held.ready()  # 2 writes, 1 list
    held.reserve("a", MB)  # 2 lists
    held.put("a", _file(tmp_path / "data.bin", MB), 0, MB)  # 1
    before = service.calls.total()
    with pytest.raises(storage.Spent, match="next calendar month"):
        held.link("a", "PUT", MB, uses=2)
    assert service.calls.total() == before
    service.fail = 1
    with pytest.raises(storage.Spent):  # the failed listing was the last write, so there is none for a second try
        held.reserve("b", MB)
    with pytest.raises(storage.Spent):  # a second name for the same account shares the month
        _bucket(dataclasses.replace(site, name="again"), clock).reserve("c", MB)
    assert service.calls.total() - before == 3 and held.use().writes == 7  # that listing, and the other's look at the bucket and its rules
    held.drop("a")  # deletes are never held back
    assert not service.held
    clock.now += 86400  # the first of February
    held.reserve("a", MB)
    assert held.use().writes == 2


def test_a_failed_call_counts_and_an_unreachable_service_says_so(service: Service, keys: Path) -> None:
    held = _bucket(_site(service, keys))
    service.fail = storage.TRIES
    with pytest.raises(Unreachable):
        held.ready()
    assert held.use().reads == storage.TRIES == service.calls["HEAD bucket"]


def test_rules_that_do_not_read_back_stop_every_upload(service: Service, keys: Path, tmp_path: Path) -> None:
    service.forget_rules = True
    held = _bucket(_site(service, keys))
    with pytest.raises(Refused, match="lifecycle"):
        crossing.send(held, _here(), _file(tmp_path / "data.bin", MB), str(tmp_path / "copy.bin"))
    assert not service.calls["PUT object"]


def test_a_bucket_that_holds_something_else_is_left_as_it_is(service: Service, keys: Path) -> None:
    """Its owner's files would be deleted after a day. One that is empty, or deletes by the same rules, is taken."""
    service.buckets["moving"] = {"family-photo": b"x"}
    with pytest.raises(Refused, match="bucket of its own"):
        _bucket(_site(service, keys)).ready()
    assert not service.rules and not service.calls["PUT lifecycle"]
    service.buckets["moving"] = {}
    _bucket(_site(service, keys)).ready()
    service.buckets["moving"] = {"a-piece": b"x"}
    _bucket(_site(service, keys)).ready()
    assert service.calls["PUT lifecycle"] == 1


@pytest.mark.parametrize("failing", ["after the upload", "the call there", "the line is lost"])
def test_every_way_out_leaves_the_bucket_empty(service: Service, keys: Path, tmp_path: Path, failing: str) -> None:
    held = _bucket(_site(service, keys))
    source = _file(tmp_path / "data.bin", MB)
    error = {"after the upload": KeyboardInterrupt, "the call there": Refused, "the line is lost": Unreachable}[failing]
    run = _here()

    def call(line: str, **given: object) -> bytes:
        if b'"do": "put"' in given["stdin"] or b'"do": "fetch"' in given["stdin"]:
            run(line, **given)
            raise error("stopped here")
        return run(line, **given)

    with pytest.raises(error):
        crossing.send(held, call, source, str(tmp_path / "copy.bin"))
    assert not service.held and not json.loads(held.record.read_text())["reserved"]
    with pytest.raises(error):
        crossing.bring(held, call, str(source), tmp_path / "back.bin")
    assert not service.held and not list(tmp_path.glob("back*"))
    # an upload there that may still be running keeps its room until the reservation ends
    reserved = json.loads(held.record.read_text())["reserved"]
    assert len(reserved) == (0 if failing == "the call there" else 1)


def test_no_key_and_no_link_in_a_message(service: Service, keys: Path, tmp_path: Path) -> None:
    held = _bucket(_site(service, keys))
    held.reserve("a", MB)
    link = held.link("a", "PUT", MB)
    orders = {"do": "put", "path": str(_file(tmp_path / "data.bin", MB)), "url": link, "offset": 0, "size": MB, "headers": {},
              "tries": 1, "within_s": 30}
    with pytest.raises(NotCopied) as told:  # the storage class is missing, so the signed headers are not all there
        crossing._there(held, _here(), "python3", **{k: v for k, v in orders.items() if k not in ("tries", "within_s")})
    assert "X-Amz" not in str(told.value) and "403" in str(told.value)
    with pytest.raises(NotCopied) as told:
        crossing._there(held, _here(), "python3", do="put", path=orders["path"], url="/" + link,  # no address at all: urllib's own error would quote it
                         offset=0, size=MB, headers={})
    assert "X-Amz" not in str(told.value)
    keys.chmod(0o644)
    with pytest.raises(Refused, match="chmod 600") as refused:
        _bucket(held.storage).ready()
    assert SECRET not in str(refused.value)


def test_no_redirect_is_followed(service: Service, keys: Path) -> None:
    held = _bucket(_site(service, keys))

    class Moved(Handler):
        def serve(self) -> None:
            self.server.calls["moved"] += 1
            self.send_response(302)
            self.send_header("Location", "/elsewhere")
            self.send_header("Content-Length", "0")
            self.end_headers()

        do_HEAD = do_GET = serve

    service.RequestHandlerClass = Moved
    with pytest.raises(Refused, match="302"):
        held.ready()
    assert service.calls["moved"] == 1


def test_a_token_is_asked_for_its_id_once(tmp_path: Path, keys: Path) -> None:
    keys.write_text("CLOUDFLARE_R2_TOKEN=the-token\n")
    asked: list[str] = []

    class Stand:
        def open(self, request: urllib.request.Request, timeout: float) -> io.BytesIO:
            asked.append(request.get_header("Authorization"))
            if "bad" in asked[-1]:
                raise urllib.error.HTTPError(request.full_url, 401, "no", None, None)
            return io.BytesIO(json.dumps({"result": {"id": f"id-{len(asked)}"}}).encode())

    first = storage.Keys.read(keys, opener=Stand())
    again = storage.Keys.read(keys, opener=Stand())
    assert first == again == storage.Keys("id-1", hashlib.sha256(b"the-token").hexdigest()) and len(asked) == 1
    kept = next(storage.state_folder().glob("*.id"))
    assert first.secret not in kept.read_text() and "the-token" not in kept.read_text() and kept.stat().st_mode & 0o777 == 0o600
    keys.write_text("CLOUDFLARE_R2_TOKEN=bad-token\n")
    with pytest.raises(Refused, match="user API token") as refused:
        storage.Keys.read(keys, opener=Stand())
    assert "bad-token" not in str(refused.value) and len(asked) == 2


def test_a_sweep_takes_only_what_is_old(service: Service, keys: Path) -> None:
    clock = Clock()
    held = _bucket(_site(service, keys), clock)
    held.ready()
    service.buckets["moving"].update({"left": b"x", "older": b"y", "third": b"z"})
    assert held.sweep(60) == [] and len(service.held) == 3
    clock.now += 61
    assert held.sweep(60) == ["left", "older", "third"] and not service.held


def test_settings_that_could_cost_are_refused() -> None:
    good = {"name": "n", "endpoint": "https://account.example", "bucket": "b", "key_file": "k"}
    storage.Storage(**good)
    bad = [{"endpoint": "http://account.example"}, {"endpoint": "https://account.example/path"}, {"piece_max_gb": 6.0},
           {"piece_max_gb": 2.0, "hold_max_gb": 1.0}, {"keep_days": 0}, {"link_s": 0}, {"link_s": 700_000}]
    for change in bad:
        with pytest.raises(Refused):
            storage.Storage(**{**good, **change})
    assert ElementTree.fromstring(storage._rules(1)).findall(".//{*}Days")[0].text == "1"


@pytest.mark.parametrize("answers", [True, False])
def test_a_connection_crosses_the_storage_and_leaves_nothing(answers: bool, service: Service, keys: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from outside import storage_pipe, storage_pipe_there

    monkeypatch.setattr(storage_pipe, "PLACES", 4)  # so that each ring is written over many times
    monkeypatch.setattr(storage_pipe_there, "FRAME", 20_000)
    given = hashlib.shake_256(b"there and back").digest(400_000)
    taken, back = bytearray(), bytearray()
    with socket.create_server(("127.0.0.1", 0)) as listening:

        def answer() -> None:  # like a program that answers while it is still being told, and closes last
            there, _ = listening.accept()
            with there:
                while data := there.recv(50_000):
                    if answers:
                        there.sendall(data[::-1])
                    else:
                        taken.extend(data)

        threading.Thread(target=answer, daemon=True).start()
        (here, say), (hear, out) = os.pipe(), os.pipe()

        def talk() -> None:
            for start in range(0, len(given), 8_000):  # each waits for the answer to the one before
                os.write(say, given[start:start + 8_000])
                got = b""
                while answers and len(got) < len(given[start:start + 8_000]):
                    got += os.read(hear, 65_536)
                back.extend(sorted(got))
            os.close(say)

        threading.Thread(target=talk, daemon=True).start()
        bucket = storage.Bucket(_site(service, keys), opener=storage.no_redirects(urllib.request.ProxyHandler({})))
        assert storage_pipe.connect(bucket, listening.getsockname()[1], ["sh", "-c"], here, out)
    in_order = b"".join(bytes(sorted(given[start:start + 8_000])) for start in range(0, len(given), 8_000))
    assert (bytes(back), bytes(taken)) == ((in_order, b"") if answers else (b"", given))
    assert service.held == []
    used, sent = bucket.use(), service.calls
    assert used.reads >= sent["GET object"] and used.writes >= sent["PUT object"]
    others = sum(calls for call, calls in sent.items() if call not in ("GET object", "PUT object", "DELETE object"))
    assert used.writes <= sent["PUT object"] + others + 2, "what was booked and not sent is given back"
