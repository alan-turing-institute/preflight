"""outside/colab_tool.py against a stand-in for Google's library: what each answer of the public API means, and that a machine is
found and given back whichever way it was opened."""

from __future__ import annotations

import sys
import uuid
from enum import Enum
from types import ModuleType, SimpleNamespace

import pytest
from outside import colab_tool
from outside.colab_tool import Exit

LINK = {"expireTime": "2099-01-01T00:00:00+00:00", "url": "u", "token": "t"}


class Kind(str, Enum):
    NONE, T4, L4, A100 = "NONE", "T4", "L4", "A100"


class Assignment(SimpleNamespace):
    pass


class Google:
    """Both of its ways: the public API's runtimes by id, and the tool's own list with its records on this machine."""

    def __init__(self) -> None:
        self.runtimes: dict[str, dict] = {}
        self.listed: dict[str, SimpleNamespace] = {}
        self.records: dict[str, SimpleNamespace] = {}
        self.by_hash: dict[uuid.UUID, str] = {}
        self.eligible, self.refuse, self.answer, self.calls = ["T4", "A100"], 0, {"done": True}, []
        store = SimpleNamespace(get=self.records.get, remove=self.records.pop, add=lambda s: self.records.__setitem__(s.name, s), list=lambda: self.records)
        client = SimpleNamespace(session=self, list_assignments=lambda: list(self.listed.values()), unassign=self.listed.pop,
                                 _get_assignment=lambda key, *_: Assignment(endpoint=self.by_hash[key]) if key in self.by_hash else SimpleNamespace())
        self.state = SimpleNamespace(client=client, store=store)

    def lend(self, endpoint: str) -> None:
        self.listed[endpoint] = SimpleNamespace(endpoint=endpoint, runtime_proxy_info=SimpleNamespace(token="t", url="u", expires_at=lambda: None))

    def request(self, method: str, url: str, *, headers: dict, timeout: float, params: dict | None = None, json: dict | None = None) -> SimpleNamespace:
        path = url.removeprefix(colab_tool.API)
        self.calls.append((method, path))
        assert headers == {"x-goog-user-project": "mine"}
        if self.refuse:
            return SimpleNamespace(status_code=self.refuse, ok=False, text="USER_PROJECT_DENIED", content=b"x")
        body: dict | None = {}
        if path == "runtimespecs":
            body = {"runtimeSpecs": [{"eligible": k in self.eligible, "key": {"accelerator": k, "shape": shape}}
                                     for k in ("T4", "L4", "A100") for shape in ("SHAPE_HIGHMEM", "SHAPE_STANDARD")]}
        elif method == "POST":
            if "error" not in self.answer:
                self.runtimes[f"runtimes/{params['runtimeId']}"] = {"runtimeSpec": json["runtimeSpec"], "connectionInfo": LINK, "name": f"runtimes/{params['runtimeId']}"}
            body = {"name": "operations/1", **self.answer}
        elif path == "runtimes":
            body = {"runtimes": list(self.runtimes.values())}
        elif path == "operations/1":
            body = {"name": path, **self.answer}
        elif method == "DELETE":
            self.runtimes.pop(path, None)
        else:
            body = self.runtimes.get(path)
        return SimpleNamespace(status_code=200 if body is not None else 404, ok=True, content=b"x", json=lambda: body, text="")


@pytest.fixture
def google(monkeypatch: pytest.MonkeyPatch) -> Google:
    found = Google()
    parts = {
        "client": {"Assignment": Assignment, "Accelerator": Kind, "Variant": Enum("Variant", {n: n for n in ("DEFAULT", "GPU", "TPU")}, type=str),
                   "resolve_assign_shape": lambda _, high_mem: SimpleNamespace(name="HIGH_RAM" if high_mem else "STANDARD"),
                   "ConnectionInfo": lambda expireTime, url, token, endpoint=None: SimpleNamespace(expire_time=expireTime, url=url, token=token, endpoint=endpoint),
                   "RuntimeProxyInfo": lambda token, tokenExpiresInSeconds, url: SimpleNamespace(token=token, url=url, expires_at=lambda: None)},
        "common": {"state": found.state}, "state": {"SessionState": SimpleNamespace},
    }
    monkeypatch.setitem(sys.modules, "colab_cli", ModuleType("colab_cli"))
    for name, content in parts.items():
        module = ModuleType(f"colab_cli.{name}")
        module.__dict__.update(content)
        monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setenv(colab_tool.PROJECT, "mine")
    monkeypatch.setattr(colab_tool.time, "sleep", lambda _: None)
    return found


def ended(call: object, *words: str) -> int:
    with pytest.raises(SystemExit) as stop:
        call(*words)
    return int(stop.value.code)


def test_a_machine_is_opened_in_the_standard_shape_and_found_and_closed_by_its_name(google: Google) -> None:
    opened = colab_tool.open_machine("gj-1", "A100")
    assert next(iter(google.runtimes.values()))["runtimeSpec"] == {"accelerator": "A100", "shape": "SHAPE_STANDARD"}
    assert opened == colab_tool.find("gj-1", "A100") and google.records["gj-1"].accelerator == "A100"
    assert ended(colab_tool.find, "gj-1", "T4") == 1  # another kind under that name is not the one asked for, and not "gone"
    colab_tool.close("gj-1", "T4")  # given back all the same
    assert not google.runtimes and not google.records and colab_tool.find("gj-1", "A100") == {}
    assert colab_tool.offered() == {"offered": ["A100", "A100-HIGHMEM", "T4", "T4-HIGHMEM"]}


def test_the_machine_with_more_memory_is_a_kind_of_its_own(google: Google) -> None:
    colab_tool.open_machine("gj-2", "A100-HIGHMEM")
    assert next(iter(google.runtimes.values()))["runtimeSpec"] == {"accelerator": "A100", "shape": "SHAPE_HIGHMEM"}
    assert colab_tool.find("gj-2", "A100-HIGHMEM") and google.records["gj-2"].machine_shape == "HIGH_RAM"
    colab_tool.close("gj-2", "A100-HIGHMEM")
    colab_tool.open_machine("gj-3", "A100")
    assert ended(colab_tool.find, "gj-3", "A100-HIGHMEM") == 1  # the smaller one is not what was asked for
    only = {"accelerator": "L4", "shape": "SHAPE_HIGHMEM"}
    assert colab_tool._name_of(only, [only]) == "L4"  # it comes in one shape, whatever Google calls that


@pytest.mark.parametrize(("answer", "code"), [
    ({"done": True, "error": {"code": 9, "message": "none", "details": [{"reason": "NO_RUNTIMES"}]}}, Exit.NO_MACHINE),
    ({"done": True, "error": {"code": 9, "message": "full", "details": [{"reason": "TOO_MANY_ACTIVE_RUNTIMES"}]}}, Exit.NO_PLACE),
    ({"done": True, "error": {"code": 9, "message": "too many", "details": [{"reason": "OTHER"}]}}, 1),  # only that reason says none is free
    ({"done": False}, Exit.NO_MACHINE),  # not ready in time
])
def test_a_machine_that_did_not_come_is_given_back_and_the_reason_told(google: Google, answer: dict, code: int, monkeypatch: pytest.MonkeyPatch) -> None:
    google.answer = answer
    monkeypatch.setattr(colab_tool, "READY_S", 0)
    assert ended(colab_tool.open_machine, "gj-1", "A100") == code
    assert not google.runtimes and google.calls[-1][0] == "DELETE"


def test_one_that_exists_already_is_gone_on_with_only_when_it_is_the_kind_asked_for(google: Google) -> None:
    colab_tool.open_machine("gj-1", "A100")
    google.answer = {"done": True, "error": {"code": 6, "message": "exists"}}
    assert colab_tool.open_machine("gj-1", "A100")
    assert ended(colab_tool.open_machine, "gj-1", "T4") == 1 and google.runtimes  # not known: neither used nor forgotten


def test_a_refusal_that_may_pass_ends_no_job(google: Google) -> None:
    assert ended(colab_tool.open_machine, "gj-1", "L4") == Exit.NO_MACHINE  # not offered now: the next kind is asked for, or the job waits
    google.refuse = 403
    for call, words in ((colab_tool.open_machine, ("gj-1", "T4")), (colab_tool.find, ("gj-1", "T4")), (colab_tool.offered, ())):
        assert ended(call, *words) == 1


def test_a_machine_is_found_and_closed_after_the_setting_changed(google: Google, monkeypatch: pytest.MonkeyPatch) -> None:
    google.lend("m-1")
    google.by_hash[colab_tool._hash("gj-1")] = "m-1"  # opened by the tool's own way, before the project was set
    assert colab_tool.find("gj-1", "T4") == {"endpoint": "m-1"}
    colab_tool.close("gj-1", "T4")
    assert not google.listed and not google.records
    google.lend("m-1")
    google.refuse = 403  # set to a project where the API is off
    assert colab_tool.find("gj-1", "T4") == {"endpoint": "m-1"}
    colab_tool.close("gj-1", "T4")
    assert not google.listed and ended(colab_tool.close, "gj-1", "T4") == ended(colab_tool.find, "gj-1", "T4") == 1  # none found: not the same as none there
    google.refuse = 0
    endpoint = str(colab_tool.open_machine("gj-2", "T4")["endpoint"])  # and one opened by the public API, before it was taken out
    google.lend(endpoint)
    monkeypatch.delenv(colab_tool.PROJECT)
    assert colab_tool.find("gj-2", "T4") == {"endpoint": endpoint} and colab_tool.offered() == {"offered": None}
    colab_tool.close("gj-2", "T4")
    assert not google.listed and not google.records


def test_a_machine_of_ours_that_the_list_shows_under_another_id_keeps_its_name(google: Google) -> None:
    """Else the page tells the owner to close, as opened elsewhere, the machine our own job works on (job 5460, 26 December 2026)."""
    colab_tool.open_machine("gj-1", "A100")
    found = next(iter(google.runtimes.values()))
    found["connectionInfo"] = {**found["connectionInfo"], "url": "https://8080-gpu-a100-x1-b.region.example"}
    google.lend("gpu-a100-x1")
    google.lend("gpu-a100-x")  # opened in a browser
    assert colab_tool.names("gj-1", "gj-2") == {"gpu-a100-x1": "gj-1", "gpu-a100-x": ""}
