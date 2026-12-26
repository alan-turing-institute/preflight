"""outside/kaggle.py with a stand-in for Kaggle that really runs the text pushed to it, in folders of the test: what is sent, what comes
home, and what each answer of the service means here."""

from __future__ import annotations

import base64
import dataclasses
import json
import os
import math
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path

import pytest
from conftest import with_folders_from_here
from outside import kaggle, kaggle_run, packed
from outside.provider import (
    Credit,
    NotCopied,
    Phase,
    Refused,
    Status,
    Unreachable,
    Unreadable,
    Work,
)
from site_config import Accelerator, Runs

T4, NONE = Accelerator("NvidiaTeslaT4", Runs.CUDA, 4, 31.0, rate=1.0), Accelerator("CPU", Runs.CPU, 4, 31.0)


class Service:
    """Kaggle, as `kaggle_tool.py` shows it: one dataset and one run by name."""

    def __init__(self, base: Path) -> None:
        self.base, self.calls, self.state = base, [], {"phase": "none"}
        self.fails: dict[str, Exception] = {}
        self.data, self.ran, self.said = False, False, b""

    def __call__(self, what: str, *words: str, timeout: float | None = None) -> dict[str, object]:
        self.calls.append(what)
        if what in self.fails:
            raise self.fails[what]
        return getattr(self, what)(*words)

    def find(self, name: str) -> dict[str, object]:
        return {"run": self.ran, "data": self.data}

    def upload(self, name: str, folder: str) -> dict[str, object]:
        there = self.base / "input" / "datasets" / "me" / name
        there.mkdir(parents=True)
        (Path(folder) / "work.bin").rename(there / "work.bin")
        self.data = True
        return {}

    def push(self, name: str, accelerator: str, limit_s: str, file: str) -> dict[str, object]:
        text = Path(file).read_text()
        for real, ours in (("/kaggle/input", "input"), ("/kaggle/working", "working"), ("/tmp/gpujobs", "there")):
            assert real in text
            text = text.replace(real, str(self.base / ours))
        (self.base / "working").mkdir()
        self.limit, self.ran = float(limit_s), True
        done = subprocess.run([sys.executable, "-c", text], capture_output=True, check=False, timeout=60, cwd=self.base)
        self.said = done.stdout
        assert done.returncode == 0, done.stderr
        self.outcome = json.loads((self.base / "working" / "outcome.json").read_text())
        self.state = {"phase": "over", "word": "COMPLETE", "outcome": self.outcome}
        return {}

    def state_of(self) -> dict[str, object]:
        return self.state

    def log(self, name: str, offset: str) -> dict[str, object]:
        return {"log": base64.b64encode(self.said[int(offset):]).decode()}

    def bring(self, name: str, file: str, folder: str) -> dict[str, object]:
        (Path(folder) / file).write_bytes((self.base / "working" / file).read_bytes())
        return {"there": True}


@pytest.fixture
def service(tmp_path: Path) -> Service:
    (tmp_path / "kaggle").mkdir()
    return Service(tmp_path / "kaggle")


def run_of(service: Service, use: str = "") -> kaggle.KaggleRun:
    return kaggle.KaggleRun("gj-1-0", "CPU", lambda what, *words, **how: service.state_of() if what == "state" and what not in service.fails else service(what, *words, **how),
                            60.0, use)


@pytest.fixture
def work(tmp_path: Path) -> Work:
    """A project whose command goes on from its earlier results, reads both kinds of data, and leaves its input as it is."""
    repo, code = tmp_path / "repo", tmp_path / "frozen" / "code"
    for path, text in {
        code / "pkg" / "__init__.py": "", code / "pkg" / "tool.py": "NAME = 'tool'\n",
        code / "job" / "go.py": ("import os, sys\nfrom pathlib import Path\nsys.path.insert(0, '..')\nfrom pkg.tool import NAME\n"
                                 "print('héllo', NAME, Path('../inside/a.txt').read_text(), Path(os.environ['DATA'], 'far/b.txt').read_text(), flush=True)\n"
                                 "out = Path('../out')\nstep = int((out / 'step').read_text()) + 1\n(out / 'step').write_text(str(step))\n"
                                 "(out / 'was').rename(out / 'now')\nos.link(out / 'step', out / 'same')\n"
                                 "(out / 'deep').mkdir()\n(out / 'deep' / 'new').write_text('new')\n(out / 'link').symlink_to('/etc/passwd')\nsys.exit(3)\n"),
        repo / "inside" / "a.txt": "A", tmp_path / "else" / "far" / "b.txt": "B", repo / "out" / "step": "7", repo / "out" / "old": "old",
        repo / "out" / "was" / "kept": "kept",
        repo / "out" / packed.PARTS / "half": "x",
    }.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    return Work(id="w", project="p", site="k", command=(sys.executable, "go.py"), accelerators=("CPU",), code=code, files=("pkg/__init__.py", "pkg/tool.py", "job/go.py"),
                roots=(".",), names=("pkg",), python=(sys.executable,), repo=repo, workdir="job", data=("inside",), data_outside=((str(tmp_path / "else"), "far"),),
                data_env="DATA", fetch=(("out", str(repo / "out")), ("empty", str(repo / "empty"))), setup="echo set up > made-by-setup", resumes=True)


def test_a_run_from_the_pack_to_its_results_at_home(service: Service, work: Work) -> None:
    run, before = run_of(service), time.time()
    assert run.poll() == Status(Phase.UNSTARTED)
    run.start(work, check="test -f made-by-setup", until=time.time() + 100)
    status = run.poll()
    assert (status.phase, status.exit, status.idle, status.time_up, status.refused) == (Phase.ENDED, 3, False, False, "")
    assert before <= status.began <= status.over <= time.time() and 100 < service.limit - kaggle.SAVE_S + 1 <= 101
    assert "héllo tool A B\n".encode() in run.log(0) and run.log(5) == run.log(0)[5:] and run.log(0).startswith(b"[there] began ")
    out = Path(work.fetch[0][1])
    (out / "old").write_text("changed here since")
    run.fetch(work, ended=False)
    assert (out / "step").read_text() == "7"
    run.fetch(work, ended=True)
    assert (out / "step").read_text() == "8" and (out / "deep" / "new").read_text() == "new"
    assert (out / "same").read_text() == "8" and (out / "now" / "kept").read_text() == "kept"  # a second name of a file, a folder renamed
    assert (out / "old").read_text() == "changed here since"  # what was only sent there never comes back
    assert not (out / "link").exists() and [path.name for path in (out / packed.PARTS).iterdir()] == ["half"] and not (service.base / "there" / "project" / "out" / packed.PARTS).exists()
    assert not list(work.code.parent.glob("to-kaggle-*"))  # nothing of the packing stays


@pytest.mark.parametrize(("command", "limit_s", "expected"), [
    ("echo 1 > ../out/x; exec sleep 30", 2, {"exit": 124, "time_up": True}),
    ("exit 124", 60, {"exit": 124, "time_up": False}),  # the command's own
    ("touch $PWD/../../run/idle; exit 143", 60, {"exit": 143, "idle": True}),
    ("setsid sleep 20 & echo 1 > ../out/x; echo done", 60, {"exit": 0, "time_up": False}),  # left behind, with the log still open
])
def test_how_the_command_ended_is_told(service: Service, work: Work, monkeypatch: pytest.MonkeyPatch, command: str, limit_s: int, expected: dict) -> None:
    text = kaggle.RUN_SCRIPT.read_text().replace("LINGER_S = 30", "LINGER_S = 0.5")
    shorter = service.base / "run.py"
    shorter.write_text(text)
    monkeypatch.setattr(kaggle, "RUN_SCRIPT", shorter)
    began = time.time()
    run_of(service).start(Work(**{**work.__dict__, "command": ("sh", "-c", command), "setup": ""}), check="", until=time.time() + limit_s)
    assert time.time() - began < 15 and {key: service.outcome[key] for key in expected} == expected
    assert (service.outcome["sizes"][0] > 0) == ("out/x" in command)  # also of a command that was stopped


def test_work_that_cannot_run_there_is_refused_with_the_reason(service: Service, work: Work) -> None:
    run = run_of(service)
    run.start(work, check="echo no T4 here; exit 1", until=time.time() + 100)
    assert "the check of the machine failed (exit 1): no T4 here" in run.poll().refused
    assert "héllo" not in run.log(0).decode()
    run.fetch(work, ended=True)  # nothing to bring, and no error


def test_results_that_cannot_be_saved_there_take_no_others_with_them(service: Service, work: Work) -> None:
    command = "echo 1 > ../out/x; mkdir ../empty; echo 1 > ../empty/y; chmod 0 ../empty/y; exit 5"
    run = run_of(service)
    run.start(Work(**{**work.__dict__, "command": ("sh", "-c", command)}), check="", until=time.time() + 100)
    status = run.poll()
    assert status.exit == 5 and "ended with 5, but its results in empty" in status.refused
    run.fetch(work, ended=True)
    assert (Path(work.fetch[0][1]) / "x").exists()


@pytest.mark.parametrize(("how", "said"), [("exit 0", "environment built there from uv.lock"), ("echo no wheel >&2; exit 2", "could not be built there from uv.lock: no wheel")])
def test_the_environment_is_built_there_first_and_a_run_without_it_never_starts(service: Service, work: Work, built_by: Callable[[str], str], how: str, said: str) -> None:
    run_of(service).start(dataclasses.replace(work, environment=built_by(how)), check="", until=time.time() + 100)
    assert said in run_of(service).log(0).decode() and (service.outcome.get("exit") == 3) == (how == "exit 0")


def test_a_package_of_the_machine_does_not_stand_in_for_the_jobs(service: Service, work: Work) -> None:
    run_of(service).start(Work(**{**work.__dict__, "names": ("pkg", "json")}), check="", until=time.time() + 100)
    assert "the import check failed" in service.outcome["refused"] and "json ->" in service.outcome["refused"]


def test_a_start_that_is_tried_again_sends_nothing_twice(service: Service, work: Work) -> None:
    run = run_of(service)
    service.fails["push"] = Unreadable("cut")
    with pytest.raises(Unreachable):
        run.start(work, check="", until=time.time() + 100)
    service.fails.clear()
    run.start(work, check="", until=time.time() + 100)
    run.start(work, check="", until=time.time() + 100)  # its answer was lost, but it is there
    assert (service.calls.count("upload"), service.calls.count("push")) == (1, 2)


def test_each_state_of_a_run_is_its_own_case(service: Service) -> None:
    run = run_of(service)
    service.state = {"phase": "waits"}
    assert run.poll() == Status(Phase.QUEUED)
    service.state = {"phase": "runs"}
    assert run.poll() == Status(Phase.RUNNING)  # its log says nothing yet
    service.said = b"[there] began 123.5\nmore"
    assert [run.poll().began, service.calls.count("log"), run.poll().began, service.calls.count("log")] == [123.5, 2, 123.5, 2]
    silent = run_of(service)
    service.fails["log"] = Unreadable("cut")
    assert silent.poll() == Status(Phase.RUNNING)  # at work all the same
    service.state = {"phase": "over", "word": "COMPLETE", "outcome": None}
    with pytest.raises(Unreachable, match="do not show yet"):  # never taken for an end without results
        run.poll()
    run.clock = lambda: time.time() + kaggle.SHOW_S + 1
    assert "no reason given" in run.poll().why
    service.state = {"phase": "over", "word": "CANCEL_ACKNOWLEDGED", "outcome": None}
    assert "stopped at its page" in run.poll().refused  # by a person: it is not started over
    service.state = {"phase": "over", "word": "ERROR", "why": "out of memory", "outcome": None}
    ended = run.poll()
    assert (ended.phase, ended.exit) == (Phase.ENDED, None) and "out of memory" in ended.why
    service.fails["state"] = Unreadable("cut")
    with pytest.raises(Unreachable):
        run.poll()


def test_results_that_do_not_fit_here_leave_what_is_here_alone(service: Service, work: Work, monkeypatch: pytest.MonkeyPatch) -> None:
    run = run_of(service)
    run.start(work, check="", until=time.time() + 100)
    service.outcome["sizes"][0] = 10**18
    with pytest.raises(NotCopied, match="GB free"):
        run.fetch(work, ended=True)
    service.outcome["sizes"][0] = 1
    monkeypatch.setattr(service, "bring", lambda name, file, folder: (Path(folder) / file).write_bytes(b"half of it") and {"there": True})
    with pytest.raises(NotCopied, match="could not be put"):
        run.fetch(work, ended=True)
    assert (Path(work.fetch[0][1]) / "step").read_text() == "7" and "bring" not in service.calls[:-1]


def account(tmp_path: Path, answer: object, *accelerators: Accelerator) -> kaggle.Kaggle:
    def run(argv: list[str], **_: object) -> subprocess.CompletedProcess:
        return subprocess.CompletedProcess(argv, 0, json.dumps(answer), "")

    return kaggle.Kaggle(tmp_path, tmp_path, run=run, hours=kaggle.Kaggle.hours_of(accelerators or (T4,)))


def test_each_kind_of_hour_is_an_account_of_its_own(tmp_path: Path) -> None:
    assert account(tmp_path, {"left": 29.5, "open": 1, "refreshes_at": 5.0}).credit() == Credit(29.5, "hours", 1, refreshes_at=5.0, free=True)
    free = account(tmp_path, {"left": None, "open": 0, "refreshes_at": None}, NONE).credit()
    assert math.isinf(free.left) and free.said == "no limit"
    with pytest.raises(Unreadable):  # never read as no limit
        account(tmp_path, {"open": 0}).credit()
    for kinds in ((T4, NONE), (Accelerator("M2", Runs.MPS, 1, 1.0),)):
        with pytest.raises(Refused, match="table of its own"):
            kaggle.Kaggle.hours_of(kinds)


def test_a_run_is_there_while_it_or_its_data_is(tmp_path: Path) -> None:
    found = [account(tmp_path, {"run": run, "data": data}).attach("gj-1-0", "T4") is not None for run, data in ((True, False), (False, True), (False, False))]
    assert found == [True, True, False]
    assert account(tmp_path, {}).attach("gj-1-0", "T4") is None
    assert kaggle.GPU_USE == account(tmp_path, {}).open("gj-1-0", "T4").use and not account(tmp_path, {}, NONE).open("gj-1-0", "CPU").use


def test_the_text_of_the_run_needs_nothing_but_pythons_own_library() -> None:
    text = kaggle.script_of({"it's": 'a "plan"\n'})
    assert "from __future__" in text and "import remote" not in text
    assert text.rstrip().endswith("))") and compile(text, "run.py", "exec")
    assert kaggle_run.PACK.endswith(".bin")  # Kaggle unpacks .tar and .zip by itself, into a folder where nothing can be written


def test_folders_from_outside_the_repository_go_in_the_pack_and_come_home(service: Service, work: Work, tmp_path: Path) -> None:
    run, work = run_of(service), with_folders_from_here(work, tmp_path / "here")
    run.start(work, check="", until=time.time() + 100)
    assert run.poll().exit == 0
    run.fetch(work, ended=True)
    assert (tmp_path / "here" / "far" / "writes" / "new").read_text() == "readearlier"


def test_the_pack_has_the_frozen_code_and_not_what_vanished_and_a_result_may_be_one_file(
        service: Service, work: Work, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A data folder that also holds code, edited since; a file that is gone when tar comes to it; a result named as a file."""
    for folder, text in ((work.code, "frozen"), (work.repo, "edited since")):
        (folder / "inside").mkdir(exist_ok=True)
        (folder / "inside" / "lib.py").write_text(text)
    walk = os.walk
    monkeypatch.setattr(packed.os, "walk", lambda top: ((at, folders, [*names, "gone"]) for at, folders, names in walk(top)))
    work = dataclasses.replace(work, files=(*work.files, "inside/lib.py"), command=("sh", "-c", "cat ../inside/lib.py > ../table"), fetch=(("table", str(work.repo / "table")),))
    run = run_of(service)
    run.start(work, check="", until=time.time() + 100)
    assert run.poll().exit == 0
    run.fetch(work, ended=True)
    assert (work.repo / "table").read_text() == "frozen"
