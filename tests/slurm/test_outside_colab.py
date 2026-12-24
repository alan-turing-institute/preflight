"""outside/colab.py with a stand-in for Google's tool: what each of its answers means here."""

from __future__ import annotations

import json
import shlex
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from outside import colab, own_tool
from outside.colab_tool import Exit
from outside.provider import Credit, NoMachine, NoPlace, Refused, SignedOut, Unreadable


def answering(tmp_path: Path, *, code: int = 0, out: str = "{}", seen: list | None = None) -> colab.Colab:
    def run(argv: list[str], **kwargs: object) -> SimpleNamespace:
        if seen is not None:
            seen.append((argv, kwargs))
        return SimpleNamespace(returncode=code, stdout=out, stderr="why")

    return colab.Colab(tmp_path / "colab", tmp_path / "python", {"KEY": "a b"}, str(tmp_path / "own env"), run=run)


def test_each_answer_of_the_service_is_its_own_case(tmp_path: Path) -> None:
    seen: list = []
    good = answering(tmp_path, out='a warning\n{"left": 5.5, "rate": 1.3, "open": 1}\n', seen=seen)
    assert good.credit() == Credit(5.5, "units", 1, rate=1.3)
    argv, kwargs = seen[0]
    assert kwargs["stdin"] is subprocess.DEVNULL  # else a sign-in question would wait for the person at the terminal
    assert argv[0] == str(tmp_path / "python") and kwargs["env"]["KEY"] == "a b" and kwargs["start_new_session"] is True
    for code, kind in ((Exit.NO_PLACE, NoPlace), (Exit.NO_MACHINE, NoMachine), (Exit.REFUSED, Refused), (1, Unreadable)):
        with pytest.raises(kind, match="why"):
            answering(tmp_path, code=code).open("gj-1", "T4")
    assert [answering(tmp_path, out=out).offered() for out in ('{"offered": null}', '{"offered": ["T4"]}')] == [None, frozenset({"T4"})]
    for out in ("", "not json", '{"left": null, "open": 0}', "{}"):  # never read as a balance of 0, nor as plenty
        with pytest.raises(Unreadable):
            answering(tmp_path, out=out).credit()


def test_a_missing_sign_in_is_told_with_the_command_that_ends_it(tmp_path: Path) -> None:
    package = tmp_path / "lib" / "colab_cli"
    package.mkdir(parents=True)
    (package / "__init__.py").touch()
    (package / "common.py").write_text("class State:\n    @property\n    def client(self):\n        print('open this page')\n        input('code: ')\n"
                                       "state = State()\n")
    signed_out = colab.Colab(tmp_path / "colab", Path(sys.executable), {"PYTHONPATH": str(package.parent)}, "~/own/env")
    with pytest.raises(SignedOut) as told:
        signed_out.credit()
    assert f"run `env $(cat ~/own/env) {tmp_path}/colab usage`" in str(told.value) and "PYTHONPATH" not in str(told.value)  # it may hold a key


def test_a_machine_is_reached_by_a_route_that_never_opens_one(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    found = answering(tmp_path, out=json.dumps({"endpoint": "e"})).attach("gj-1", "T4")
    proxy = next(word for word in found.there.ssh if word.startswith("ProxyCommand=")).removeprefix("ProxyCommand=")
    words = shlex.split(proxy)
    assert "a b" not in proxy and words[-2:] == ["-s", "gj-1"]  # every user can list a command line
    (tmp_path / "own env").write_text("export KEY='a b'\n")
    (tmp_path / "colab").write_text('#!/bin/sh\necho "$KEY|$1"\n')
    (tmp_path / "colab").chmod(0o755)
    assert subprocess.run(proxy, shell=True, capture_output=True, text=True, check=True).stdout == "a b|ssh\n"  # noqa: S602 - as ssh runs it
    (tmp_path / "own env").unlink()
    gone = subprocess.run(proxy, shell=True, capture_output=True, text=True, check=False)  # noqa: S602
    assert gone.returncode == 1 and "cannot be read" in gone.stderr
    assert colab.Colab(tmp_path / "colab", tmp_path / "python").bridge("gj-1")[0] == str(tmp_path / "colab")
    assert words[words.index("--colab-internal-mode") + 1] == "cmd"  # without it the tool opens a machine for an unknown name
    assert answering(tmp_path).attach("gj-1", "T4") is None
    assert found.self_end.use and not answering(tmp_path, out='{"endpoint": "e"}').attach("gj-1", "NONE").self_end.use  # no GPU to be idle
    environ = tmp_path / "environ"
    environ.write_bytes(b"A=1\0TBE_RUNTIME_ADDR=10.0.0.1:80\0B=2\0")
    asked = colab.UNASSIGN.replace("/proc/[0-9]*/environ", str(environ)).replace("curl", "echo")
    assert subprocess.run(["sh", "-c", asked], capture_output=True, text=True, check=True).stdout.endswith("http://10.0.0.1:80/unassign\n")
    environ.write_bytes(b"A=1\0")
    assert subprocess.run(["sh", "-c", colab.ADDRESS.replace("/proc/[0-9]*/environ", str(environ))], check=False).returncode != 0
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    routes = {(m.there.host, *(w for w in m.there.ssh if w.startswith("ControlPath"))) for name in ("gj-1", "gj-2")
              for m in [answering(tmp_path, out='{"endpoint": "e"}').attach(name, "T4")]}
    assert len(routes) == 2 and len({path for _, path in routes}) == 2  # two machines never share a connection


def test_the_tool_and_its_settings_are_each_users_own(tmp_path: Path) -> None:
    tool, env = tmp_path / "colab", tmp_path / "env"
    with pytest.raises(Refused, match="install Google's"):
        colab.Colab.of(str(tool), "")
    tool.write_text("#!/opt/tool/bin/python\nimport sys\n")
    with pytest.raises(Refused, match="own sign-in"):
        colab.Colab.of(str(tool), str(env))
    env.write_text("# settings\nexport A=1\nB='x y'\n")
    made = colab.Colab.of(str(tool), str(env))
    assert (made.python, made.env) == (Path("/opt/tool/bin/python"), {"A": "1", "B": "x y"})
    tool.write_text("binary")
    with pytest.raises(Refused, match="path of its Python"):
        colab.Colab.of(str(tool), "")


@pytest.mark.parametrize(("content", "why"), [(b'A=1\nexport TOKEN="abc\n', "line 2"), (b"A=\xff\n", "no text file")])
def test_settings_that_cannot_be_read_are_named_and_never_quoted(tmp_path: Path, content: bytes, why: str) -> None:
    (tmp_path / "env").write_bytes(content)
    with pytest.raises(Refused, match=why) as refused:
        own_tool.read_env(str(tmp_path / "env"))
    assert str(tmp_path / "env") in str(refused.value) and "abc" not in str(refused.value)


def test_a_call_that_hangs_is_unreadable(tmp_path: Path) -> None:
    def hang(argv: list[str], **kwargs: object) -> None:
        raise subprocess.TimeoutExpired(argv, 1)

    with pytest.raises(Unreadable, match="in time"):
        colab.Colab(tmp_path, tmp_path, run=hang).names()
