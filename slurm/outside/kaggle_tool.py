"""Run with the Python of Kaggle's own command (`kaggle`): what a run there needs, one call at a time, each printing one JSON object.

    kaggle_tool.py credit gpu|tpu|none | names | find NAME | upload NAME FOLDER | push NAME ACCELERATOR LIMIT_S FILE
                   | state NAME | log NAME OFFSET | bring NAME FILE FOLDER | close NAME

A run is one private script (`FILE`) with one private dataset, whose files are those of FOLDER. The dataset is called NAME-data: Kaggle
gives no title twice, not even to a run and a dataset (HTTP 409, measured 24 December 2026).

Kaggle answers "permission denied" for a run that is not there. So one counts as gone only when the list of the account's own runs, which
shows a new one at once, does not have it either; a search there would find it only once it has ended.
"""

from __future__ import annotations

import base64
import json
import queue
import re
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Iterator
from datetime import UTC
from pathlib import Path

# Its own folder holds our `kaggle.py`, which would be found in place of Kaggle's library.
sys.path[:] = [entry for entry in sys.path if Path(entry or ".").resolve() != Path(__file__).resolve().parent]
sys.path.append(str(Path(__file__).resolve().parent.parent))

from outside.colab_tool import Exit

#: The names the driver gives (`Driver._new_spell`): nothing else of the account is ever listed as ours, let alone deleted.
OURS = re.compile(r"gj-\d+-\d+")
DATA = "-data"
NO_ACCELERATOR = "CPU"
#: `KernelWorkerStatus` of its library, as the caller knows them; every other one is an end.
WAITS, RUNS = frozenset({"QUEUED", "NEW_SCRIPT"}), frozenset({"RUNNING", "CANCEL_REQUESTED"})
#: How the refusal of a run too many begins and ends: "Maximum batch GPU session count of 2 reached".
FULL = re.compile(r"session count of \d+ reached", re.IGNORECASE)
#: `DatabundleVersionStatus`: the dataset can be used, or never will.
READY, BROKEN = "ready", frozenset({"failed", "deleted"})
#: HTTP codes: not signed in; not there, or not ours; and those of the rest below 500 that asking again may change.
SIGNED_OUT, HIDDEN, PASSING = 401, frozenset({403, 404}), frozenset({408, 429})
CLIENT_ERROR, SERVER_ERROR = 400, 500
LOOK_S = 3
PAGE = 100
#: The live log does not end by itself: it is read until nothing came for this long, and no longer than the second in all.
QUIET_S, LOG_S = 3.0, 45.0
#: The most of the log one call brings.
LOG_BYTES = 4_000_000
OUTCOME = "outcome.json"
HOUR_S = 3600


def _api():
    """Kaggle's library, which signs in by itself when it is loaded."""
    import kaggle

    if not kaggle.api.config_values.get("username"):
        raise SystemExit(Exit.SIGN_IN)
    return kaggle.api


def _user() -> str:
    return str(_api().config_values["username"])


def _ref(name: str) -> str:
    return f"{_user()}/{name}"


def _pages(ask: Callable[..., list | None]) -> Iterator[str]:
    """The names in every page of a list of the account's own things."""
    number = 1
    while found := ask(mine=True, page=number):
        yield from (str(entry.ref).rpartition("/")[2] for entry in found)
        number += 1


def _runs() -> set[str]:
    return {name for name in _pages(lambda **how: _api().kernels_list(page_size=PAGE, sort_by="dateCreated", **how)) if OURS.fullmatch(name)}


def _datasets() -> set[str]:
    """By the name of their run."""
    return {name.removesuffix(DATA) for name in _pages(_api().dataset_list) if name.endswith(DATA) and OURS.fullmatch(name.removesuffix(DATA))}


def _run(name: str):
    """The run's state as Kaggle gives it, None when there is no such run."""
    try:
        return _api().kernels_status(_ref(name))
    except ValueError as error:  # the library's word for HTTP 401 and 403
        if name in _runs():
            raise RuntimeError(f"{name} is in the account's list, but {error}") from None
        return None


def _dataset(name: str) -> str | None:
    """The state of its dataset, None when there is none."""
    from requests import HTTPError

    try:
        return str(_api().dataset_status(_ref(name + DATA)))
    except HTTPError as error:
        if error.response.status_code not in HIDDEN or name in _datasets():
            raise
        return None


def credit(kind: str) -> dict[str, object]:
    """The hours left this week, None where Kaggle sets no limit; and how many of our runs the account has."""
    left = refreshes_at = None
    if kind != "none":
        found = _api().quota_view()
        hours = getattr(found, f"{kind}_quota")
        left = max((hours.total_time_allowed - hours.time_used).total_seconds(), 0.0) / HOUR_S
        refreshes_at = found.quota_refresh_time.replace(tzinfo=UTC).timestamp()  # UTC, without saying so
    return {"left": left, "refreshes_at": refreshes_at, "open": len(_runs())}


def names() -> dict[str, object]:
    return {"names": sorted(_runs() | _datasets())}


def find(name: str) -> dict[str, object]:
    return {"run": _run(name) is not None, "data": _dataset(name) is not None}


def _title(name: str) -> dict[str, str]:
    return {"id": _ref(name), "title": name}


def upload(name: str, folder: str) -> dict[str, object]:
    """Make the dataset from the folder's files, unless it is there: it appears whole or not at all, so an earlier try left it whole."""
    state = _dataset(name)
    if state in BROKEN:
        _api().dataset_delete(_user(), name + DATA, no_confirm=True)
        state = None
    if state is None:
        Path(folder, "dataset-metadata.json").write_text(json.dumps({**_title(name + DATA), "licenses": [{"name": "other"}]}))
        made = _api().dataset_create_new(folder, public=False, quiet=True)
        if made.error:
            _refuse(f"no dataset was made: {made.error}")
    while (state := _dataset(name)) != READY:  # None: it does not show yet
        if state in BROKEN:
            raise RuntimeError(f"Kaggle could not make the dataset: {state}")
        time.sleep(LOOK_S)
    return {}


def push(name: str, accelerator: str, limit_s: str, file: str) -> dict[str, object]:
    """Start the run, unless it is there: a second push would start it over."""
    if _run(name) is not None:
        return {}
    source = _ref(name + DATA)
    with tempfile.TemporaryDirectory() as folder:
        Path(folder, "run.py").write_bytes(Path(file).read_bytes())
        Path(folder, "kernel-metadata.json").write_text(json.dumps({
            **_title(name), "code_file": "run.py", "language": "python", "kernel_type": "script", "is_private": True, "enable_internet": True,
            "dataset_sources": [source]}))
        made = _api().kernels_push(folder, timeout=limit_s, acc=None if accelerator == NO_ACCELERATOR else accelerator)
    if made.error and FULL.search(made.error):
        print(made.error, file=sys.stderr)
        raise SystemExit(Exit.NO_PLACE)
    if made.error or made.invalid_dataset_sources:
        _refuse(made.error or f"it does not accept the dataset {source}")
    return {}


def _refuse(why: str) -> None:
    print(why, file=sys.stderr)
    raise SystemExit(Exit.REFUSED)


def state(name: str) -> dict[str, object]:
    """`phase`: "none", "waits", "runs" or "over", and then `outcome`, what the run itself wrote of its end, if it did."""
    found = _run(name)
    if found is None:
        return {"phase": "none"}
    word = found.status.name
    if word in WAITS or word in RUNS:
        return {"phase": "waits" if word in WAITS else "runs"}
    with tempfile.TemporaryDirectory() as folder:
        _bring(name, OUTCOME, folder)
        outcome = Path(folder, OUTCOME)
        return {"phase": "over", "word": word, "why": found.failure_message or "", "outcome": json.loads(outcome.read_text()) if outcome.exists() else None}


def _text(event: dict[str, str]) -> str:
    """What one event of the log says. While a run is at work the library reads its log as Latin-1 although it is UTF-8 (2.2.6), which is
    undone here; the log of an ended run it reads rightly, and turning that back fails or changes nothing."""
    said = event.get("data", "")
    try:
        return said.encode("latin-1").decode()
    except UnicodeError:
        return said


def log(name: str, offset: str) -> dict[str, object]:
    """What the run printed from this byte on. Kaggle gives the log from its start each time. Its own lines come on `stderr`, all of ours
    on `stdout`."""
    events: queue.Queue[dict[str, str] | Exception | None] = queue.Queue()

    def read() -> None:
        try:
            for event in _api().kernels_logs_stream(_ref(name)):
                events.put(event)
            events.put(None)
        except Exception as error:  # noqa: BLE001  raised where it is waited for
            events.put(error)

    threading.Thread(target=read, daemon=True).start()
    said, until = bytearray(), time.monotonic() + LOG_S
    while (left := until - time.monotonic()) > 0 and len(said) < int(offset) + LOG_BYTES:
        try:
            event = events.get(timeout=min(QUIET_S, left))
        except queue.Empty:
            break
        if isinstance(event, Exception):
            raise event
        if event is None:
            break
        said += _text(event).encode() if event.get("stream_name") == "stdout" else b""
    return {"log": base64.b64encode(bytes(said[int(offset):int(offset) + LOG_BYTES])).decode()}


def _bring(name: str, file: str, folder: str) -> None:
    _api().kernels_output(_ref(name), folder, file_pattern=f"^{re.escape(file)}$", force=True, quiet=True)


def bring(name: str, file: str, folder: str) -> dict[str, object]:
    """Copy one file the run left there into the folder."""
    _bring(name, file, folder)
    return {"there": Path(folder, file).exists()}


def close(name: str) -> dict[str, object]:
    """Delete the run, at work or not, and its dataset."""
    from requests import HTTPError

    for delete, there in ((lambda: _api().kernels_delete(_ref(name), no_confirm=True), _runs),
                          (lambda: _api().dataset_delete(_user(), name + DATA, no_confirm=True), _datasets)):
        try:
            delete()
        except HTTPError as error:
            if error.response.status_code not in HIDDEN or name in there():
                raise
    return {}


CALLS = {"credit": credit, "names": names, "find": find, "upload": upload, "push": push, "state": state, "log": log, "bring": bring, "close": close}
#: Calls whose refusal is about the work itself: asked again it would be refused again.
FINAL = frozenset({"upload", "push"})


def main(words: list[str]) -> int:
    from requests import HTTPError

    try:
        print("\n" + json.dumps(CALLS[words[0]](*words[1:])))
    except HTTPError as error:
        code = error.response.status_code
        print(f"HTTP {code}: {error.response.text[:300]}", file=sys.stderr)
        if code == SIGNED_OUT:
            return Exit.SIGN_IN
        return Exit.REFUSED if words[0] in FINAL and CLIENT_ERROR <= code < SERVER_ERROR and code not in PASSING else 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
