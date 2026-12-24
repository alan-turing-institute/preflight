"""outside/kaggle_tool.py against a stand-in for Kaggle's library: when something is gone, what a refusal means, and what the log says."""

from __future__ import annotations

import base64
import subprocess
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
from outside import kaggle_tool
from outside.colab_tool import Exit


class HTTPError(Exception):
    def __init__(self, code: int) -> None:
        super().__init__(str(code))
        self.response = SimpleNamespace(status_code=code, text="why")


class Kaggle:
    """An account with runs and datasets by name; `kernels_status` and the others answer as version 2.2.6 of the library does."""

    def __init__(self) -> None:
        self.config_values, self.runs, self.data = {"username": "me"}, {}, {}
        self.hidden, self.error, self.pushed, self.fail = set(), "", [], None
        self.events: list[dict] = []
        self.endless = False
        self.files: dict[str, str] = {}

    def kernels_list(self, *, page: int, **_: object) -> list:
        return [SimpleNamespace(ref=f"me/{name}") for name in self.runs][(page - 1) * 2:page * 2]  # pages of two

    def dataset_list(self, *, page: int, mine: bool) -> list:
        return [SimpleNamespace(ref=f"me/{name}") for name in self.data] if page == 1 else []

    def kernels_status(self, ref: str) -> SimpleNamespace:
        name = ref.removeprefix("me/")
        if name not in self.runs or name in self.hidden:
            raise ValueError("Permission 'kernels.get' was denied")
        return SimpleNamespace(status=SimpleNamespace(name=self.runs[name]), failure_message="")

    def dataset_status(self, ref: str) -> str:
        if ref.removeprefix("me/") not in self.data:
            raise HTTPError(403)
        return self.data[ref.removeprefix("me/")]

    def dataset_create_new(self, folder: str, *, public: bool, quiet: bool) -> SimpleNamespace:
        assert public is False
        self.data["gj-1-0-data"] = "ready"
        return SimpleNamespace(error=None)

    def dataset_delete(self, owner: str, name: str, *, no_confirm: bool) -> None:
        if self.data.pop(name, None) is None:
            raise HTTPError(403)

    def kernels_delete(self, ref: str, *, no_confirm: bool) -> None:
        if self.fail or self.runs.pop(ref.removeprefix("me/"), None) is None:
            raise HTTPError(self.fail or 403)

    def kernels_push(self, folder: str, *, timeout: str, acc: str | None) -> SimpleNamespace:
        if self.fail:
            raise HTTPError(self.fail)
        self.pushed.append((Path(folder, "kernel-metadata.json").read_text(), timeout, acc))
        return SimpleNamespace(error=self.error, invalid_dataset_sources=[])

    def kernels_logs_stream(self, ref: str):
        yield from self.events
        if self.endless:
            time.sleep(60)

    def kernels_output(self, ref: str, folder: str, *, file_pattern: str, force: bool, quiet: bool) -> None:
        for name, text in self.files.items():
            if name == file_pattern.strip("^$").replace("\\", ""):
                Path(folder, name).write_text(text)

    def quota_view(self) -> SimpleNamespace:
        def quota(used: float) -> SimpleNamespace:
            return SimpleNamespace(time_used=timedelta(hours=used), total_time_allowed=timedelta(hours=30))

        return SimpleNamespace(quota_refresh_time=datetime(2026, 12, 26), gpu_quota=quota(1.5), tpu_quota=quota(31))


@pytest.fixture
def account(monkeypatch: pytest.MonkeyPatch) -> Kaggle:
    found = Kaggle()
    for name, holds in (("kaggle", {"api": found}), ("requests", {"HTTPError": HTTPError})):
        module = ModuleType(name)
        module.__dict__.update(holds)
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(kaggle_tool, "QUIET_S", 0.2)
    monkeypatch.setattr(kaggle_tool, "LOOK_S", 0)
    return found


def test_a_run_is_gone_only_when_the_accounts_own_list_says_so_too(account: Kaggle) -> None:
    assert kaggle_tool.find("gj-1-0") == {"run": False, "data": False}
    account.runs = {"other": "COMPLETE", "third": "COMPLETE", "gj-1-0": "RUNNING"}  # on the second page
    account.hidden = {"gj-1-0"}  # refused for some other reason: not signed in to it, say
    with pytest.raises(RuntimeError, match="in the account's list"):
        kaggle_tool.find("gj-1-0")
    with pytest.raises(RuntimeError):
        kaggle_tool.state("gj-1-0")


def test_only_names_the_driver_gave_are_ever_listed(account: Kaggle) -> None:
    account.runs = {"gj-1-0": "RUNNING", "my-notebook": "RUNNING", "gj-1-0-copy": "RUNNING"}
    account.data = {"gj-2-1-data": "ready", "gj-3-0": "ready", "books": "ready"}
    assert kaggle_tool.names() == {"names": ["gj-1-0", "gj-2-1"]}  # the second is a dataset whose run was never pushed


def test_a_push_once_and_what_its_refusals_mean(account: Kaggle, tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    (tmp_path / "run.py").write_text("x")
    push = ["push", "gj-1-0", "CPU", "600", str(tmp_path / "run.py")]
    assert kaggle_tool.main(push) == 0
    meta, limit, accelerator = account.pushed[0]
    assert '"is_private": true' in meta and '"me/gj-1-0-data"' in meta and (limit, accelerator) == ("600", None)
    account.runs["gj-1-0"] = "QUEUED"
    assert kaggle_tool.main(push) == 0 and len(account.pushed) == 1  # a second push would start it over
    account.runs.clear()
    for error, code in (("Maximum batch GPU session count of 2 reached.", Exit.NO_PLACE), ("Phone verification needed", Exit.REFUSED)):
        account.error = error
        with pytest.raises(SystemExit) as ended:
            kaggle_tool.main(push)
        assert ended.value.code == code and error in capsys.readouterr().err
    for http, code in ((409, Exit.REFUSED), (429, 1), (503, 1), (401, Exit.SIGN_IN)):  # asked again, or never
        account.fail = http
        assert kaggle_tool.main(push) == code


def test_a_dataset_is_made_once_and_a_broken_one_anew(account: Kaggle, tmp_path: Path) -> None:
    kaggle_tool.upload("gj-1-0", str(tmp_path))
    account.dataset_create_new = lambda *_, **__: pytest.fail("it is there")
    kaggle_tool.upload("gj-1-0", str(tmp_path))
    account.data["gj-1-0-data"] = "failed"
    account.dataset_create_new = lambda *_, **__: account.data.update({"gj-1-0-data": "ready"}) or SimpleNamespace(error=None)
    assert kaggle_tool.upload("gj-1-0", str(tmp_path)) == {}


def test_the_state_of_a_run_and_what_it_wrote_of_its_end(account: Kaggle) -> None:
    assert kaggle_tool.state("gj-1-0") == {"phase": "none"}
    for word, phase in (("QUEUED", "waits"), ("RUNNING", "runs"), ("CANCEL_REQUESTED", "runs")):
        account.runs["gj-1-0"] = word
        assert kaggle_tool.state("gj-1-0") == {"phase": phase}
    account.runs["gj-1-0"] = "ERROR"
    assert kaggle_tool.state("gj-1-0")["outcome"] is None
    account.files = {"outcome.json": '{"exit": 0}'}
    assert kaggle_tool.state("gj-1-0")["outcome"] == {"exit": 0}


@pytest.mark.parametrize("endless", [False, True])
def test_the_log_is_ours_alone_in_the_same_bytes_live_and_after(account: Kaggle, endless: bool) -> None:
    said = "héllo ✓\n"
    account.endless = endless  # the live one goes on until nothing comes any more
    shown = said.encode().decode("latin-1") if endless else said
    account.events = [{"stream_name": "stdout", "data": shown}, {"stream_name": "stderr", "data": "[NbConvertApp]\n"}, {"stream_name": "stdout", "data": "end\n"}]
    whole = (said + "end\n").encode()
    assert [base64.b64decode(kaggle_tool.log("gj-1-0", str(at))["log"]) for at in (0, 3, len(whole))] == [whole, whole[3:], b""]


def test_closing_takes_both_away_and_is_sure_of_it(account: Kaggle) -> None:
    account.runs, account.data = {"gj-1-0": "RUNNING", "mine": "RUNNING"}, {"gj-1-0-data": "ready"}
    kaggle_tool.close("gj-1-0")
    assert (list(account.runs), account.data) == (["mine"], {})
    kaggle_tool.close("gj-1-0")  # already gone is no error
    account.runs, account.fail = {"gj-1-0": "RUNNING"}, 403
    with pytest.raises(HTTPError):  # refused, but it is still there
        kaggle_tool.close("gj-1-0")


def test_what_is_left_of_each_kind_of_hour(account: Kaggle) -> None:
    account.runs = {"gj-1-0": "RUNNING"}
    assert kaggle_tool.credit("gpu") == {"left": 28.5, "refreshes_at": 1798243200.0, "open": 1}  # 26 December 00:00 UTC
    assert kaggle_tool.credit("tpu")["left"] == 0.0 and kaggle_tool.credit("none")["left"] is None


def test_run_as_a_program_it_finds_kaggles_library_and_not_our_file_of_that_name(tmp_path: Path) -> None:
    (tmp_path / "kaggle.py").write_text("from types import SimpleNamespace\napi = SimpleNamespace(config_values={})\n")
    (tmp_path / "requests.py").write_text("class HTTPError(Exception):\n    pass\n")
    done = subprocess.run([sys.executable, kaggle_tool.__file__, "find", "gj-1-0"], capture_output=True, text=True, check=False,
                          env={"PYTHONPATH": str(tmp_path), "PATH": "/usr/bin:/bin"})
    assert done.returncode == Exit.SIGN_IN, done.stderr  # it got as far as asking who is signed in
