"""self_update.py and its units (D56): a part-time machine installs the tools from the site's branch when it moves."""

from __future__ import annotations

import importlib
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import self_update
import site_config
from conftest import SLURM

sys.path.insert(0, str(SLURM / "install"))  # the installer's own modules, as install.py puts them on its path
components = importlib.import_module("components")
part_time = importlib.import_module("components.part_time")
CFG = site_config.SelfUpdate("https://example.com/org/preflight")
HEAD, NEXT = "a" * 40, "b" * 40


class Git:
    """Stands in for subprocess.run: the branch is at `head`; the install of the fetched commit exits `install_rc`."""

    def __init__(self, head: str, install_rc: int = 0) -> None:
        self.head, self.install_rc, self.calls = head, install_rc, []

    def __call__(self, argv: list[str], **_kw: object) -> SimpleNamespace:
        self.calls.append(argv)
        out = ""
        if argv[:2] == ["git", "ls-remote"]:
            out = f"{self.head}\trefs/heads/main\n"
        elif argv[:2] == ["git", "init"]:
            (Path(argv[-1]) / ".git").mkdir(parents=True)
        elif "rev-parse" in argv:
            out = self.head + "\n"
        rc = self.install_rc if argv[1:2] and argv[1].endswith("install.py") else 0
        return SimpleNamespace(returncode=rc, stdout=out, stderr="")


def test_installs_only_a_new_commit_and_keeps_the_last_good_one_when_the_install_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    state = tmp_path / "state"
    state.mkdir(mode=0o700)
    monkeypatch.setattr(self_update, "private_folder", lambda _s: None)  # the real check wants root: tested below
    fake = Git(HEAD)
    monkeypatch.setattr(subprocess, "run", fake)
    site = Path("/etc/gpujobs/site.toml")
    assert self_update.update(CFG, state, site) == f"[self-update] installed {HEAD[:12]} (main; was none)"
    install = next(c for c in fake.calls if c[1].endswith("install.py"))
    assert install[1:] == [str(state / "src/slurm/install/install.py"), "--site", str(site), "apply", "--component", "tools"]
    assert ["git", "-C", str(state / "src"), "clean", "-q", "-fdx"] in fake.calls  # nothing left from an earlier commit
    # the same commit again: one ls-remote, nothing fetched or installed
    fake.calls.clear()
    assert self_update.update(CFG, state, site) == f"[self-update] up to date at {HEAD[:12]} (main)"
    assert [c[:2] for c in fake.calls] == [["git", "ls-remote"]]
    # a new commit whose install fails: refused, and the record still names the last good install
    fake.head, fake.install_rc = NEXT, 1
    with pytest.raises(self_update.UpdateError, match=f"tools of {HEAD[:12]} stay in place"):
        self_update.update(CFG, state, site)
    assert (state / self_update.INSTALLED).read_text().strip() == HEAD


def test_a_state_folder_root_does_not_own_is_refused(tmp_path: Path) -> None:
    folder = tmp_path / "s"
    folder.mkdir(mode=0o700)  # owned by the test's user, not root: root would run code another user put there
    with pytest.raises(self_update.UpdateError, match="must be owned by root"):
        self_update.private_folder(folder)


def test_the_units_follow_the_site_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(components, "ROOT", tmp_path)
    units = tmp_path / "etc/systemd/system"
    on = SimpleNamespace(self_update=CFG, install_dir=Path("/opt/gpujobs"))
    assert part_time._self_update_units(on)[-1] == ["systemctl", "enable", "--now", "gpujobs-self-update.timer"]
    service = (units / "gpujobs-self-update.service").read_text()
    assert "ExecStart=/usr/bin/python3 /opt/gpujobs/slurm/self_update.py --site /etc/gpujobs/site.toml" in service
    assert "StateDirectoryMode=0700" in service and "TimeoutStartSec=1800s" in service
    assert "OnUnitActiveSec=1800s" in (units / "gpujobs-self-update.timer").read_text()
    off = SimpleNamespace(self_update=None)
    assert part_time._self_update_units(off)[0] == ["systemctl", "disable", "--now", "gpujobs-self-update.timer"]
    assert not list(units.iterdir())  # turned off in the site file: turned off here
    assert part_time._self_update_units(off) == []  # and nothing to do when it was never on
    with pytest.raises(site_config.SiteError, match="https://"):
        site_config._parse_self_update({"repo": "git@github.com:org/preflight.git"})
    assert site_config._parse_self_update({"repo": CFG.repo}) == CFG  # branch main, every 1800 s by default
