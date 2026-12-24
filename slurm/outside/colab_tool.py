"""Run with the Python of Google's own Colab tool (`google-colab-cli`): the few calls its command line does not offer safely.

    colab_tool.py credit | open NAME ACCELERATOR | find NAME ACCELERATOR | close NAME [ENDPOINT] | names

Each prints one JSON object. Why not the `colab` command: it opens a machine under a random id and writes the name here only
after Google has answered, so a machine whose opening was cut short has no name anywhere. Here the id is derived from the
name: asking again with the same name finds that machine, and finding one never opens another.
"""

from __future__ import annotations

import json
import os
import sys
import uuid
from enum import IntEnum

#: The ids of this layer's machines are derived from their names under this one (any fixed UUID would do).
NAMESPACE = uuid.UUID("6f1d5c1e-6f0b-4b53-9a55-0d2c1c7c1f65")


class Exit(IntEnum):
    """What the caller can tell apart without reading a message."""

    NO_PLACE = 3  # HTTP 412: as many machines open as the account allows
    NO_MACHINE = 4  # HTTP 502 to 504: none of this kind is free now
    REFUSED = 5  # HTTP 400: this account may not have this kind
    SIGN_IN = 6  # the tool wants to be signed in, which nobody can do here


NONE_FREE = frozenset({502, 503, 504})
BAD_REQUEST = 400


def _hash(name: str) -> uuid.UUID:
    return uuid.uuid5(NAMESPACE, name)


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
    from colab_cli.client import Assignment
    from colab_cli.common import state

    variant, chosen, shape = _kind(accelerator)
    found = state.client._get_assignment(_hash(name), variant, chosen, shape)
    if not isinstance(found, Assignment):
        return {}
    listed = {a.endpoint: a for a in state.client.list_assignments()}  # the connection as it is now
    return _keep(name, variant, chosen, shape, listed[found.endpoint]) if found.endpoint in listed else {}


def open_machine(name: str, accelerator: str) -> dict[str, object]:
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


def close(name: str, endpoint: str = "") -> dict[str, object]:
    from colab_cli.common import state

    known = state.store.get(name)
    endpoint = endpoint or (known.endpoint if known else "")
    if endpoint and endpoint in {a.endpoint for a in state.client.list_assignments()}:
        state.client.unassign(endpoint)
    if known:
        state.store.remove(name)
    return {"closed": endpoint}


def names() -> dict[str, object]:
    """Every open machine: endpoint -> the name it has here, "" for one opened elsewhere (a browser)."""
    from colab_cli.common import state

    known = {s.endpoint: s.name for s in state.store.list().values()}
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
