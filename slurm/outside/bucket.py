"""A bucket of an S3-compatible service that holds files on their way to or from another machine, and can never cost anything.

The service has no spending limit of its own, so this is the only one. What is held never passes `hold_max_gb`, all buckets of the account
counted: room is reserved before an upload starts, under one lock for all processes of this user. Every call but a delete is counted before
it is sent, and at the month's limit nothing more goes out. The bucket deletes everything itself after `keep_days`, which is read back
before the first upload. Objects are of the standard storage class and are uploaded in one request.

Requests are signed with AWS Signature Version 4 (service `s3`, path style). No key and no link stands in a message, a log or a record.
Standard library only.
"""

from __future__ import annotations

import base64
import contextlib
import dataclasses
import hashlib
import hmac
import http.client
import json
import os
import re
import stat
import tempfile
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from functools import cached_property
from pathlib import Path
from typing import BinaryIO, Literal, TypeVar
from urllib.parse import quote, urlsplit
from xml.etree import ElementTree

import fetch_record
import gpu_jobs

from outside import book, borrowed
from outside.provider import NotCopied, Refused, Unreachable

#: Where a Cloudflare API token of one user says its own id, which is its access key id (developers.cloudflare.com/r2/api/tokens).
VERIFY_URL = "https://api.cloudflare.com/client/v4/user/tokens/verify"
#: The unit of `hold_max_gb` and `piece_max_gb`: services bill decimal gigabytes.
GB = 10**9
#: The most one upload request takes, as R2 and S3 state it (5 GiB).
ONE_REQUEST_MAX = 5 * 2**30
#: The longest a signed link may be valid (Signature Version 4, query parameters).
LINK_MAX_S = 604_800
#: How often a request is sent before the service counts as unreachable, and the growing waits between.
TRIES = 3
WAITS_S = (1.0, 4.0)
#: The longest one read or write on the connection may stand still.
SOCKET_S = 120.0
#: A reservation outlives the longest link by this much, for clocks that differ and the last bytes of an upload.
RESERVE_SPARE_S = 600
BLOCK = 1 << 20
#: Sent with every upload: a bucket may have another class as its default, and only this one has a free allowance.
PUT_HEADERS: Mapping[str, str] = {"x-amz-storage-class": "STANDARD"}
ALGORITHM = "AWS4-HMAC-SHA256"
UNSIGNED = "UNSIGNED-PAYLOAD"

Answer = TypeVar("Answer")
Opener = urllib.request.OpenerDirector
Method = Literal["GET", "PUT", "HEAD", "DELETE"]


class NoRoom(Refused):
    """The piece does not fit below `hold_max_gb` now; it does once other pieces have left."""


class Spent(Refused):
    """The calls of this calendar month are used up; the next month (UTC) starts from nothing."""


class Cost(StrEnum):
    """How the service bills a call; the value is the ledger's field. Deletes are free and are not counted."""

    WRITE = "writes"  # writing and listing (Class A)
    READ = "reads"  # reading (Class B)
    FREE = "free"


@dataclass(frozen=True)
class Storage:
    name: str
    endpoint: str
    bucket: str
    key_file: str
    region: str = "auto"
    hold_max_gb: float = 9.0
    writes_max: int = 100_000
    reads_max: int = 1_000_000
    keep_days: int = 1
    piece_max_gb: float = 1.0
    link_s: int = 3600

    def __post_init__(self) -> None:
        at = urlsplit(self.endpoint)
        local = at.scheme == "http" and at.hostname in ("127.0.0.1", "localhost")  # it never leaves this machine
        if not (at.scheme == "https" or local) or not at.netloc or at.path or at.query or "@" in at.netloc:
            raise Refused(f"storage {self.name}: `endpoint` is an https address without a path, not {self.endpoint!r}")
        if not 0 < self.piece_max_gb * GB <= min(ONE_REQUEST_MAX, self.hold_max_gb * GB):
            raise Refused(f"storage {self.name}: `piece_max_gb` is above 0, at most `hold_max_gb` and what one request takes (5 GiB)")
        if self.keep_days < 1 or not 1 <= self.link_s <= LINK_MAX_S:
            raise Refused(f"storage {self.name}: `keep_days` is at least 1, and `link_s` from 1 to {LINK_MAX_S}")


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """A redirect that is followed is a call nobody counted."""

    def redirect_request(self, *_args: object) -> None:
        return None


def no_redirects(*handlers: urllib.request.BaseHandler) -> Opener:
    return urllib.request.build_opener(_NoRedirect, *handlers)


def state_folder(env: Mapping[str, str] = os.environ) -> Path:
    """The private folder of the records, made on first use."""
    folder = fetch_record.user_state_home(env) / borrowed.STORE / "storage"
    folder.mkdir(parents=True, exist_ok=True, mode=fetch_record.PRIVATE_DIR)
    folder.chmod(fetch_record.PRIVATE_DIR)
    return folder


def _write_private(path: Path, payload: dict[str, object]) -> None:
    """Atomically, and readable by its owner only from the first byte: `mkstemp` creates it 0600."""
    fd, temp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as out:
            json.dump(payload, out, indent=1, sort_keys=True)
        Path(temp).replace(path)
    except BaseException:
        Path(temp).unlink(missing_ok=True)
        raise


@dataclass(frozen=True)
class Keys:
    key_id: str = field(repr=False)
    secret: str = field(repr=False)

    @classmethod
    def read(cls, path: Path, *, env: Mapping[str, str] = os.environ, opener: Opener | None = None, verify_url: str = VERIFY_URL) -> Keys:
        """From lines `NAME=VALUE`: `ACCESS_KEY_ID` and `SECRET_ACCESS_KEY`, or `CLOUDFLARE_R2_TOKEN`."""
        try:
            with path.open(encoding="utf-8") as handle:
                mode = os.fstat(handle.fileno()).st_mode
                text = handle.read()
        except (OSError, UnicodeDecodeError) as error:
            raise Refused(f"the key file {path} cannot be read ({type(error).__name__}); it holds lines NAME=VALUE") from None
        if stat.S_IMODE(mode) & 0o077:
            raise Refused(f"others may read the key file {path}: `chmod 600 {path}`")
        given = {}
        for line in text.splitlines():
            name, sign, value = line.strip().removeprefix("export ").partition("=")
            if sign and not name.startswith("#"):
                given[name.strip()] = value.strip().strip("\"'")
        if given.get("ACCESS_KEY_ID") and given.get("SECRET_ACCESS_KEY"):
            return cls(given["ACCESS_KEY_ID"], given["SECRET_ACCESS_KEY"])
        token = given.get("CLOUDFLARE_R2_TOKEN")
        if not token:
            raise Refused(f"{path} needs ACCESS_KEY_ID and SECRET_ACCESS_KEY, or CLOUDFLARE_R2_TOKEN")
        # The secret is the token's SHA-256, so the mark that tells a changed token is another hash of it.
        mark = hashlib.sha256(b"which token:" + token.encode()).hexdigest()
        kept = state_folder(env) / f"{hashlib.sha256(str(path.resolve()).encode()).hexdigest()[:16]}.id"
        known = gpu_jobs.read_json(kept) or {}
        key_id = known.get("id") if known.get("token") == mark else None
        if not isinstance(key_id, str):
            key_id = _token_id(token, opener or no_redirects(), verify_url)
            _write_private(kept, {"token": mark, "id": key_id})
        return cls(key_id, hashlib.sha256(token.encode()).hexdigest())


def _token_id(token: str, opener: Opener, url: str) -> str:
    remedy = ("only a user API token that is still valid is taken here, not an account token; for any other key give "
              "ACCESS_KEY_ID and SECRET_ACCESS_KEY in the key file")
    try:
        with opener.open(urllib.request.Request(url, headers={"Authorization": f"Bearer {token}"}), timeout=SOCKET_S) as response:
            return str(json.load(response)["result"]["id"])
    except urllib.error.HTTPError as error:
        kind = Unreachable if error.code >= 500 or error.code == 429 else Refused
        raise kind(f"the token was not verified (HTTP {error.code}): {remedy}") from None
    except (OSError, http.client.HTTPException) as error:
        raise Unreachable(f"the token could not be verified ({type(error).__name__})") from None
    except (ValueError, KeyError, TypeError):
        raise Refused(f"the answer on the token was not understood: {remedy}") from None


# --- AWS Signature Version 4 ---


def _encoded(text: str, safe: str = "") -> str:
    return quote(text, safe="-_.~" + safe)


def _query_text(query: Sequence[tuple[str, str]]) -> str:
    return "&".join(f"{name}={value}" for name, value in sorted((_encoded(n), _encoded(v)) for n, v in query))


def _signature(keys: Keys, region: str, when: str, canonical: str) -> str:
    scope = f"{when[:8]}/{region}/s3/aws4_request"
    signing = f"AWS4{keys.secret}".encode()
    for part in scope.split("/"):
        signing = hmac.digest(signing, part.encode(), "sha256")
    signed = "\n".join((ALGORITHM, when, scope, hashlib.sha256(canonical.encode()).hexdigest()))
    return hmac.new(signing, signed.encode(), "sha256").hexdigest()


def _canonical(method: str, path: str, query: str, headers: Mapping[str, str], payload: str) -> tuple[str, str]:
    given = sorted((name.lower(), value.strip()) for name, value in headers.items())
    names = ";".join(name for name, _ in given)
    lines = "".join(f"{name}:{value}\n" for name, value in given)
    return "\n".join((method, _encoded(path, "/"), query, lines, names, payload)), names


def authorization(method: str, path: str, query: Sequence[tuple[str, str]], headers: Mapping[str, str], payload: str,
                  keys: Keys, region: str, when: str) -> str:
    """The `Authorization` header; `headers` are all that are signed, `payload` the body's SHA-256, `when` as 20130524T000000Z."""
    canonical, names = _canonical(method, path, _query_text(query), headers, payload)
    scope = f"{keys.key_id}/{when[:8]}/{region}/s3/aws4_request"
    return f"{ALGORITHM} Credential={scope},SignedHeaders={names},Signature={_signature(keys, region, when, canonical)}"


def presigned(method: str, origin: str, path: str, headers: Mapping[str, str], keys: Keys, region: str, when: str, expires_s: int) -> str:
    """A link that does this one request; `headers` (with `host`) must be sent with it, exactly as they are."""
    query = [("X-Amz-Algorithm", ALGORITHM), ("X-Amz-Credential", f"{keys.key_id}/{when[:8]}/{region}/s3/aws4_request"),
             ("X-Amz-Date", when), ("X-Amz-Expires", str(expires_s)), ("X-Amz-SignedHeaders", ";".join(sorted(n.lower() for n in headers)))]
    text = _query_text(query)
    canonical, _ = _canonical(method, path, text, headers, UNSIGNED)
    return f"{origin}{_encoded(path, '/')}?{text}&X-Amz-Signature={_signature(keys, region, when, canonical)}"


# --- the records ---


@dataclass(frozen=True)
class Reservation:
    bucket: str
    key: str
    size: int
    made: float


@dataclass(frozen=True)
class Ledger:
    """What one storage's record says: this month's calls, the room that is reserved, and what was last seen held."""

    endpoint: str
    month: str
    writes: int = 0
    reads: int = 0
    held: int = 0
    reserved: tuple[Reservation, ...] = ()

    def without(self, bucket: str, key: str) -> Ledger:
        return dataclasses.replace(self, reserved=tuple(r for r in self.reserved if (r.bucket, r.key) != (bucket, key)))


@dataclass(frozen=True)
class Use:
    held: int  # bytes, as last seen
    writes: int
    reads: int
    hold_max: int
    writes_max: int
    reads_max: int


@dataclass(frozen=True)
class Held:
    """One object as a listing gives it."""

    bucket: str
    key: str
    size: int
    modified: float


class _Paced:
    """A piece of a file as the body of one upload, cut off when its room is no longer reserved."""

    def __init__(self, source: BinaryIO, size: int, until: float, clock: Callable[[], float]) -> None:
        self.source, self.left, self.until, self.clock = source, size, until, clock

    def read(self, count: int = -1) -> bytes:
        if self.clock() > self.until:
            raise Unreachable("the upload took longer than its room is reserved for: raise `link_s`, or lower `piece_max_gb`")
        data = self.source.read(min(self.left, BLOCK if count < 0 else count))
        self.left -= len(data)
        return data


def _digest(source: BinaryIO, offset: int, size: int) -> str:
    source.seek(offset)
    found, left = hashlib.sha256(), size
    while left:
        data = source.read(min(left, BLOCK))
        if not data:
            raise NotCopied(f"{source.name} became shorter while it was read")
        found.update(data)
        left -= len(data)
    return found.hexdigest()


def _xml(body: bytes) -> ElementTree.Element:
    """The document without its namespaces, which services differ in."""
    try:
        root = ElementTree.fromstring(body)
    except ElementTree.ParseError:
        raise Refused("the storage service answered with something that is not XML: is `endpoint` its S3 address?") from None
    for element in root.iter():
        element.tag = element.tag.rpartition("}")[2]
    return root


def _refusal(what: str, status: int, body: bytes) -> Refused:
    """Only the service's error code is repeated: its messages may quote the request, and so a link or a key id."""
    code = re.search(rb"<Code>(\w+)</Code>", body)
    return Refused(f"the storage service refused to {what} (HTTP {status}{', ' + code[1].decode() if code else ''}): "
                   "check `endpoint`, `bucket` and the key's permissions")


def _rules(days: int) -> bytes:
    rule = "<Rule><ID>{}</ID><Filter><Prefix></Prefix></Filter><Status>Enabled</Status>{}</Rule>"
    return ('<LifecycleConfiguration xmlns="http://s3.amazonaws.com/doc/2006-03-01/">'
            + rule.format("gpujobs-expire", f"<Expiration><Days>{days}</Days></Expiration>")
            + rule.format("gpujobs-unfinished", f"<AbortIncompleteMultipartUpload><DaysAfterInitiation>{days}</DaysAfterInitiation>"
                                                "</AbortIncompleteMultipartUpload>")
            + "</LifecycleConfiguration>").encode()


def _actions(body: bytes) -> set[tuple[str, str, str, str]]:
    """What a lifecycle configuration does, as (status, prefix, action, days), however its rules are grouped and named."""
    found = set()
    for rule in _xml(body).iter("Rule"):
        status, prefix = rule.findtext("Status", ""), rule.findtext("Filter/Prefix") or rule.findtext("Prefix") or ""
        for part in rule:
            if part.tag == "Filter":
                found.update((status, prefix, f"filter {inner.tag}", "") for inner in part if inner.tag != "Prefix")
            elif part.tag not in ("ID", "Status", "Prefix"):
                found.add((status, prefix, part.tag, " ".join((inner.text or "").strip() for inner in part)))
    return found


class Bucket:
    def __init__(self, storage: Storage, *, opener: Opener | None = None, clock: Callable[[], float] = time.time,
                 sleep: Callable[[float], None] = time.sleep, env: Mapping[str, str] = os.environ) -> None:
        self.storage, self.clock, self.sleep, self.env = storage, clock, sleep, env
        self.opener = opener or no_redirects()
        self.host = urlsplit(storage.endpoint).netloc
        self._checked = False

    @cached_property
    def keys(self) -> Keys:
        return Keys.read(Path(self.storage.key_file).expanduser(), env=self.env, opener=self.opener)

    # --- the record ---

    @property
    def record(self) -> Path:
        return state_folder(self.env) / f"{self.storage.name}.json"

    @contextlib.contextmanager
    def _locked(self) -> Iterator[None]:
        """One lock for every storage of this user: two names may be one account."""
        with book.locked(state_folder(self.env) / "storage.json"):
            yield

    def _load(self, path: Path) -> Ledger:
        month = datetime.fromtimestamp(self.clock(), UTC).strftime("%Y-%m")
        if not os.path.lexists(path):
            return Ledger(self.storage.endpoint, month)
        try:
            given = dict(gpu_jobs.read_json(path) or {})
            given["reserved"] = tuple(gpu_jobs.typed(Reservation(**one)) for one in given.pop("reserved"))
            ledger = gpu_jobs.typed(Ledger(**given))
        except (TypeError, ValueError, KeyError):
            raise Refused(f"the record {path} cannot be read, so what was used is not known: nothing is sent until it is "
                          "repaired, or removed by someone who has seen the service's own figures") from None
        return ledger if ledger.month == month else dataclasses.replace(ledger, month=month, writes=0, reads=0)

    def _save(self, ledger: Ledger) -> None:
        _write_private(self.record, dataclasses.asdict(ledger))

    def _account(self) -> list[Ledger]:
        """The records of every storage at this endpoint, ours included."""
        others = [self._load(path) for path in sorted(self.record.parent.glob("*.json")) if path != self.record]
        return [self._load(self.record), *(one for one in others if one.endpoint == self.storage.endpoint)]

    def _count(self, cost: Cost, uses: int) -> None:
        """Book `uses` calls before they are sent; under the lock."""
        used = sum(getattr(one, cost) for one in self._account())
        limit = self.storage.writes_max if cost is Cost.WRITE else self.storage.reads_max
        ledger = self._load(self.record)
        if used + uses > limit:
            raise Spent(f"storage {self.storage.name}: {used} of {limit} {cost} of {ledger.month} are used; nothing more is sent "
                        "until the next calendar month (UTC), except deletes")
        self._save(dataclasses.replace(ledger, **{cost: getattr(ledger, cost) + uses}))

    def use(self) -> Use:
        with self._locked():
            account = self._account()
        return Use(max(one.held for one in account), sum(one.writes for one in account), sum(one.reads for one in account),
                   int(self.storage.hold_max_gb * GB), self.storage.writes_max, self.storage.reads_max)

    # --- requests ---

    def _now(self) -> str:
        return datetime.fromtimestamp(self.clock(), UTC).strftime("%Y%m%dT%H%M%SZ")

    def _request(self, method: Method, path: str, *, cost: Cost, take: Callable[[int, BinaryIO], Answer], what: str,
                 query: Sequence[tuple[str, str]] = (), headers: Mapping[str, str] = {}, body: Callable[[], object] | None = None,
                 payload: str = hashlib.sha256(b"").hexdigest(), locked: bool = False) -> Answer:
        """Send one signed request and give `take` the status and the answer. Each try is counted before it goes;
        `locked`: the caller holds the lock."""
        keys = self.keys
        url = self.storage.endpoint + _encoded(path, "/") + (f"?{_query_text(query)}" if query else "")
        why = ""
        for attempt in range(TRIES):
            if attempt:
                self.sleep(WAITS_S[attempt - 1])
            if cost is not Cost.FREE:
                with contextlib.nullcontext() if locked else self._locked():
                    self._count(cost, 1)
            when = self._now()
            signed = {"host": self.host, "x-amz-content-sha256": payload, "x-amz-date": when, **headers}
            signed["Authorization"] = authorization(method, path, query, signed, payload, keys, self.storage.region, when)
            request = urllib.request.Request(url, data=body() if body else None, headers=signed, method=method)
            try:
                with self.opener.open(request, timeout=SOCKET_S) as response:
                    return take(response.status, response)
            except urllib.error.HTTPError as error:
                with error:
                    if error.code < 500 and error.code != 429:
                        return take(error.code, error)
                why = f"HTTP {error.code}"
            except (OSError, http.client.HTTPException) as error:
                why = type(getattr(error, "reason", error)).__name__
        raise Unreachable(f"the storage service did not {what} in {TRIES} tries ({why})")

    def _ask(self, method: Method, path: str, *, cost: Cost, what: str, ok: tuple[int, ...] = (200,), **more: object) -> tuple[int, bytes]:
        status, body = self._request(method, path, cost=cost, what=what, take=lambda status, answer: (status, answer.read()), **more)
        if status not in ok:
            raise _refusal(what, status, body)
        return status, body

    # --- the bucket ---

    def ready(self) -> None:
        """See that the bucket is there and deletes everything by itself; once a process. Its rules are set only while it is new or empty: in
        a bucket that holds something else they would delete that."""
        if self._checked:
            return
        path, rules = f"/{self.storage.bucket}", _rules(self.storage.keep_days)
        wanted = _actions(rules)
        status, _ = self._ask("HEAD", path, cost=Cost.READ, what="look for the bucket", ok=(200, 404))
        if status == 404:
            status, body = self._ask("PUT", path, cost=Cost.WRITE, what="make the bucket", ok=(200, 409))
            if status == 409 and b"BucketAlreadyOwnedByYou" not in body:
                raise _refusal("make the bucket", status, body)
        elif self._deletes() == wanted:
            self._checked = True
            return
        if self._objects(self.storage.bucket, locked=False):
            raise Refused(f"bucket {self.storage.bucket} holds something and does not delete it after {self.storage.keep_days} day(s): name a "
                          "bucket of its own in `bucket` (it is made when it is missing), or empty this one")
        md5 = base64.b64encode(hashlib.md5(rules, usedforsecurity=False).digest()).decode()
        self._ask("PUT", path, cost=Cost.WRITE, what="set the lifecycle rules", query=[("lifecycle", "")],
                  headers={"content-md5": md5}, body=lambda: rules, payload=hashlib.sha256(rules).hexdigest())
        if (found := self._deletes()) != wanted:
            raise Refused(f"bucket {self.storage.bucket}: the lifecycle rules read back are {sorted(found)}, not {sorted(wanted)}: "
                          "nothing is uploaded; set exactly these in the service's settings, or name another bucket")
        self._checked = True

    def _deletes(self) -> set[tuple[str, str, str, str]]:
        """What the bucket's lifecycle rules do now."""
        status, body = self._ask("GET", f"/{self.storage.bucket}", cost=Cost.READ, what="read the lifecycle rules", query=[("lifecycle", "")], ok=(200, 404))
        if status == 404 and b"NoSuchLifecycleConfiguration" not in body:
            raise _refusal("read the lifecycle rules", status, body)
        return _actions(body) if status == 200 else set()

    def _pages(self, path: str, query: list[tuple[str, str]], token: str, *, locked: bool) -> Iterator[ElementTree.Element]:
        """The pages of a listing; `token`: the answer's element that leads to the next one."""
        after: list[tuple[str, str]] = []
        while True:
            status, body = self._ask("GET", path, cost=Cost.WRITE, what="list", query=query + after, ok=(200, 404), locked=locked)
            if status == 404:
                if b"NoSuchBucket" not in body:
                    raise _refusal("list", status, body)
                return
            page = _xml(body)
            yield page
            following = page.findtext(token)
            if page.findtext("IsTruncated") != "true" and (token != "ContinuationToken" or not following):
                return
            if not following:
                raise Refused("the storage service cut a listing short without saying where it goes on")
            after = [("continuation-token", following)]

    def _objects(self, bucket: str, *, locked: bool) -> list[Held]:
        pages = self._pages(f"/{bucket}", [("list-type", "2")], "NextContinuationToken", locked=locked)
        return [Held(bucket, one.findtext("Key", ""), int(one.findtext("Size", "")),
                     datetime.fromisoformat(one.findtext("LastModified", "")).timestamp())
                for page in pages for one in page.iter("Contents")]

    def _held(self) -> list[Held]:
        """Every object of every bucket of the account; under the lock."""
        names = [one.findtext("Name", "") for page in self._pages("/", [], "ContinuationToken", locked=True)
                 for one in page.iter("Bucket")]
        return [one for name in names for one in self._objects(name, locked=True)]

    # --- pieces ---

    def _end(self, reservation: Reservation) -> float:
        return reservation.made + self.storage.link_s + RESERVE_SPARE_S

    def reserve(self, key: str, size: int) -> None:
        """Keep room for an object of `size` bytes, or raise `NoRoom`."""
        limit = int(self.storage.hold_max_gb * GB)
        if not 0 < size <= min(int(self.storage.piece_max_gb * GB), limit):
            raise Refused(f"a piece is 1 byte to `piece_max_gb` ({self.storage.piece_max_gb:g} GB), not {size} bytes")
        self.ready()
        with self._locked():
            held = self._held()
            there = {(one.bucket, one.key) for one in held}
            now = self.clock()
            waiting = [one for ledger in self._account() for one in ledger.reserved
                       if (one.bucket, one.key) not in there and self._end(one) > now]
            mine = (self.storage.bucket, key)
            if mine in there or any((one.bucket, one.key) == mine for one in waiting):
                raise Refused(f"{key} is already there or reserved: every upload takes a new key")
            stored, promised = sum(one.size for one in held), sum(one.size for one in waiting)
            ledger = self._load(self.record)
            kept = tuple(one for one in ledger.reserved if self._end(one) > now)
            ledger = dataclasses.replace(ledger, held=stored, reserved=kept)
            if stored + promised + size > limit:
                self._save(ledger)
                first = min((self._end(one) for one in waiting), default=None)
                when = (f"at the latest at {datetime.fromtimestamp(first, UTC):%H:%M} UTC" if first else
                        f"when the service deletes what is held, after {self.storage.keep_days} day(s)")
                raise NoRoom(f"storage {self.storage.name}: {stored / GB:.3f} GB held and {promised / GB:.3f} GB reserved, "
                             f"{size / GB:.3f} GB more would pass {self.storage.hold_max_gb:g} GB; it goes on once a piece "
                             f"leaves, {when}")
            self._save(dataclasses.replace(ledger, reserved=(*kept, Reservation(*mine, size, now))))

    def _reservation(self, key: str, size: int) -> Reservation:
        """The live reservation of exactly this upload: without it none starts."""
        with self._locked():
            found = next((one for one in self._load(self.record).reserved
                          if (one.bucket, one.key, one.size) == (self.storage.bucket, key, size)), None)
        if found is None or self._end(found) <= self.clock():
            raise Refused(f"no room is reserved for {size} bytes as {key}: `reserve` it first")
        return found

    def put(self, key: str, source: Path, offset: int, size: int) -> str:
        """Upload a reserved piece of a file here; its SHA-256."""
        until = self._end(self._reservation(key, size))
        with source.open("rb") as handle:
            digest = _digest(handle, offset, size)

            def body() -> _Paced:
                handle.seek(offset)
                return _Paced(handle, size, until, self.clock)

            self._ask("PUT", f"/{self.storage.bucket}/{key}", cost=Cost.WRITE, what="take the upload",
                      headers={**PUT_HEADERS, "content-length": str(size)}, body=body, payload=digest)
        return digest

    def take(self, key: str, target: Path, offset: int, size: int, sha256: str) -> None:
        """Download an object into `target` at `offset`, and see that it is `size` bytes with this hash."""

        def write(status: int, answer: BinaryIO) -> None:
            if status != 200:
                raise _refusal("give the object", status, answer.read())
            found, got = hashlib.sha256(), 0
            with os.fdopen(os.open(target, os.O_WRONLY | os.O_CREAT, 0o666), "wb") as handle:
                handle.seek(offset)
                while got <= size and (data := answer.read(BLOCK)):
                    got += len(data)
                    if got <= size:
                        found.update(data)
                        handle.write(data)
            if got != size or found.hexdigest() != sha256:
                raise NotCopied(f"{target.name}: the piece from byte {offset} came with another length or content than it left with")

        self._request("GET", f"/{self.storage.bucket}/{key}", cost=Cost.READ, what="give the object", take=write)

    def link(self, key: str, method: Literal["GET", "PUT"], size: int, *, uses: int = 1) -> str:
        """A link for another machine, as good as a key while it lives: never log it. `uses`: how often it may be sent;
        each is counted now."""
        path, headers = f"/{self.storage.bucket}/{key}", {"host": self.host}
        if method == "PUT":
            if self.clock() - self._reservation(key, size).made > RESERVE_SPARE_S:
                raise Refused(f"the reservation of {key} is too old for a link that would outlive it: drop it and reserve again")
            headers |= {**PUT_HEADERS, "content-length": str(size)}
        keys = self.keys
        with self._locked():
            self._count(Cost.WRITE if method == "PUT" else Cost.READ, uses)
        return presigned(method, self.storage.endpoint, path, headers, keys, self.storage.region, self._now(), self.storage.link_s)

    def drop(self, key: str, *, free: bool = True) -> None:
        """Delete an object and free its room. `free=False`: an upload by a link may still be on its way, so the room stays
        reserved until the reservation ends."""
        self._ask("DELETE", f"/{self.storage.bucket}/{key}", cost=Cost.FREE, what="delete the object", ok=(200, 204, 404))
        if free:
            with self._locked():
                self._save(self._load(self.record).without(self.storage.bucket, key))

    def sweep(self, older_than_s: float) -> list[str]:
        """Delete what a broken run left in the bucket; the keys."""
        before = self.clock() - older_than_s
        old = [one.key for one in self._objects(self.storage.bucket, locked=False) if one.modified <= before]
        for key in old:
            self.drop(key)
        return old
