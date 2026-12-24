"""Run with the Python of Google's own Colab tool (`google-colab-cli`): the few calls its command line does not offer safely.

    colab_tool.py credit | open NAME ACCELERATOR | find NAME ACCELERATOR | close NAME | names [NAME...]

Each prints one JSON object. Why not the `colab` command: it opens a machine under a random id and writes the name here only
after Google has answered, so a machine whose opening was cut short has no name anywhere. Here the id is derived from the
name: asking again with the same name finds that machine, and finding one never opens another.

Two ways lead to a machine. With `GPUJOBS_COLAB_PROJECT` set (a Google Cloud project of the account, with
colaboratory.googleapis.com switched on) it is Google's public API: it gives the bigger GPUs, and says why when it does not.
Without it, it is the way the `colab` command takes, which mostly gives a T4 or no GPU (measured 24 December 2026).
Reference: https://developers.google.com/colab/api/reference/rest/v1beta/runtimes
"""

from __future__ import annotations

import json
import os
import sys
import time
import uuid
from datetime import UTC, datetime
from enum import IntEnum
from types import SimpleNamespace

#: The ids of this layer's machines are derived from their names under this one (any fixed UUID would do).
NAMESPACE = uuid.UUID("6f1d5c1e-6f0b-4b53-9a55-0d2c1c7c1f65")


class Exit(IntEnum):
    """What the caller can tell apart without reading a message."""

    NO_PLACE = 3  # HTTP 412: as many machines open as the account allows
    NO_MACHINE = 4  # HTTP 502 to 504: none of this kind is free now
    REFUSED = 5  # HTTP 400, or 403 from the public API: this account may not have this kind
    SIGN_IN = 6  # the tool wants to be signed in, which nobody can do here


NONE_FREE = frozenset({502, 503, 504})
BAD_REQUEST, FORBIDDEN, NOT_FOUND = 400, 403, 404
PROJECT, API = "GPUJOBS_COLAB_PROJECT", "https://colaboratory.googleapis.com/v1beta/"
#: Errors of an operation (google.rpc.Code), and Google's reason for "none of this kind is free now".
ALREADY_EXISTS, NO_RUNTIMES = 6, "NO_RUNTIMES"
#: One call's limit; how long an opening may take before it is given up, and how often it is looked at. An L4 took 16 s and a
#: refusal 32 s (24 December 2026); the whole must end within `Colab.open_timeout_s`.
CALL_S, READY_S, LOOK_S = 20, 75, 3


def _hash(name: str) -> uuid.UUID:
    return uuid.uuid5(NAMESPACE, name)


def _runtime(name: str) -> str:
    """Its id in the public API: small letters, digits and hyphens (RFC 1034)."""
    return f"runtimes/gj-{_hash(name).hex}"


def _public() -> bool:
    return bool(os.environ.get(PROJECT))


def _call(method: str, path: str, **more) -> dict[str, object] | None:
    """One call to the public API, None for something that is not there."""
    from colab_cli.common import state

    answer = state.client.session.request(method, API + path, headers={"x-goog-user-project": os.environ[PROJECT]}, timeout=CALL_S, **more)
    if answer.status_code == NOT_FOUND:
        return None
    if not answer.ok:
        print(f"HTTP {answer.status_code}: {answer.text[:300]}", file=sys.stderr)
        raise SystemExit(Exit.REFUSED if answer.status_code == FORBIDDEN else 1)
    return answer.json() if answer.content else {}


def _find_public(name: str, accelerator: str) -> dict[str, object]:
    from colab_cli.client import ConnectionInfo, RuntimeProxyInfo

    found = _call("GET", _runtime(name))
    if not found:
        return {}
    kind = (found.get("runtimeSpec") or {}).get("accelerator")
    if kind != accelerator or not found.get("connectionInfo"):  # one still being made or going away: not ours to use, and not gone
        print(f"{name} is there as {kind}, not ready as {accelerator}", file=sys.stderr)
        raise SystemExit(1)
    link = ConnectionInfo(**found["connectionInfo"])
    seconds = int((datetime.fromisoformat(link.expire_time) - datetime.now(UTC)).total_seconds())
    info = RuntimeProxyInfo(token=link.token, tokenExpiresInSeconds=max(seconds, 0), url=link.url)
    return _keep(name, *_kind(accelerator), SimpleNamespace(runtime_proxy_info=info, endpoint=link.endpoint or found["name"].removeprefix("runtimes/")))


def _open_public(name: str, accelerator: str) -> dict[str, object]:
    began = time.monotonic()
    offered = (_call("GET", "runtimespecs") or {}).get("runtimeSpecs", [])
    keys = [spec["key"] for spec in offered if spec.get("eligible") and spec["key"].get("accelerator") == accelerator]
    if not keys:
        print(f"Colab does not offer {accelerator} to this account", file=sys.stderr)
        raise SystemExit(Exit.REFUSED)
    key = min(keys, key=lambda k: k.get("shape") != "SHAPE_STANDARD")  # the catalogue's figures are the standard shape's
    step = _call("POST", "runtimes", params={"runtimeId": _runtime(name).removeprefix("runtimes/"), "requestId": str(uuid.uuid4())},
                 json={"runtimeSpec": key}) or {}
    while not step.get("done") and time.monotonic() - began < READY_S:
        time.sleep(LOOK_S)
        step = _call("GET", str(step["name"])) or {}
    error = step.get("error") or {}
    if step.get("done") and error.get("code") in (None, ALREADY_EXISTS) and (found := _find_public(name, accelerator)):
        return found
    reasons = [detail.get("reason") for detail in error.get("details", [])]
    print(f"code {error.get('code')} {reasons}: {error.get('message', f'not ready within {READY_S} s')}", file=sys.stderr)
    close(name)
    raise SystemExit(Exit.NO_MACHINE if NO_RUNTIMES in reasons or not step.get("done") else 1)


def _kind(accelerator: str):
    from colab_cli.client import Accelerator, Variant, resolve_assign_shape

    chosen = Accelerator(accelerator)
    variant = Variant.DEFAULT if chosen is Accelerator.NONE else Variant.TPU if chosen.value.startswith("V") else Variant.GPU
    return variant, chosen, resolve_assign_shape(chosen)


def _keep(name: str, variant, accelerator, shape, found) -> dict[str, object]:
    """Write the tool's own record of the machine, so that its ssh works on the name."""
    from colab_cli.common import state
    from colab_cli.state import SessionState

    info = found.runtime_proxy_info
    state.store.add(SessionState(name=name, token=info.token, url=info.url, endpoint=found.endpoint, token_expires_at=info.expires_at(),
                                 variant=variant.value, accelerator=accelerator.value, machine_shape=shape.name))
    return {"endpoint": found.endpoint}


def find(name: str, accelerator: str) -> dict[str, object]:
    """The machine opened under this name, `{}` when there is none. Asks only; Google lends nothing for a GET."""
    if _public():
        return _find_public(name, accelerator)
    from colab_cli.client import Assignment
    from colab_cli.common import state

    variant, chosen, shape = _kind(accelerator)
    found = state.client._get_assignment(_hash(name), variant, chosen, shape)
    if not isinstance(found, Assignment):
        return {}
    listed = {a.endpoint: a for a in state.client.list_assignments()}  # the connection as it is now
    return _keep(name, variant, chosen, shape, listed[found.endpoint]) if found.endpoint in listed else {}


def open_machine(name: str, accelerator: str) -> dict[str, object]:
    if _public():
        return _open_public(name, accelerator)
    from colab_cli.client import ColabRequestError, TooManyAssignmentsError
    from colab_cli.common import state
    from colab_cli.utils import get_status_code

    variant, chosen, shape = _kind(accelerator)
    try:
        found = state.client.assign(_hash(name), variant=variant, accelerator=chosen, shape=shape)
    except TooManyAssignmentsError as error:
        print(error, file=sys.stderr)
        raise SystemExit(Exit.NO_PLACE) from None
    except ColabRequestError as error:
        status = get_status_code(error)
        print(error, file=sys.stderr)
        raise SystemExit(Exit.NO_MACHINE if status in NONE_FREE else Exit.REFUSED if status == BAD_REQUEST else 1) from None
    return _keep(name, variant, chosen, shape, found)


def close(name: str) -> dict[str, object]:
    from colab_cli.common import state

    known = state.store.get(name)
    endpoint = known.endpoint if known else ""
    if _public():
        _call("DELETE", _runtime(name), params={"allowMissing": "true"})  # by its id: right for one whose answer was lost, too
    elif endpoint and endpoint in {a.endpoint for a in state.client.list_assignments()}:
        state.client.unassign(endpoint)
    if known:
        state.store.remove(name)
    return {"closed": endpoint}


def names(*ours: str) -> dict[str, object]:
    """Every open machine: endpoint -> the name it has here, "" for one opened elsewhere (a browser). `ours`: names given out
    before, by which one is known whose answer never came."""
    from colab_cli.common import state

    known = {s.endpoint: s.name for s in state.store.list().values()}
    if _public():
        ids = {_runtime(name): name for name in ours}
        for found in (_call("GET", "runtimes") or {}).get("runtimes", []):
            if found["name"] in ids:
                known[(found.get("connectionInfo") or {}).get("endpoint") or found["name"].removeprefix("runtimes/")] = ids[found["name"]]
    return {a.endpoint: known.get(a.endpoint, "") for a in state.client.list_assignments()}


def credit() -> dict[str, object]:
    from colab_cli.common import state

    found = state.client.get_consumption_user_info()
    return {"left": found.paid_compute_units_balance, "rate": found.consumption_rate_hourly, "open": found.assignments_count}


CALLS = {"credit": credit, "open": open_machine, "find": find, "close": close, "names": names}

if __name__ == "__main__":
    os.environ.setdefault("COLAB_CLI_ASSIGN_RETRIES", "0")  # the driver decides when to ask again
    try:
        answer = CALLS[sys.argv[1]](*sys.argv[2:])
    except EOFError:  # its sign-in asks for a code on standard input, which `colab.py` keeps empty
        raise SystemExit(Exit.SIGN_IN) from None
    print(json.dumps(answer))
