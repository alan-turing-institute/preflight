"""access.py and machines.py: who may send what where, and the machines a user added for themselves."""

from __future__ import annotations

import dataclasses
import subprocess
from datetime import date
from pathlib import Path

import machines
import pytest
import site_config
import status
from access import Access

SITE = """
name = 'x'
[[nodes]]
name = 'n'
cpus = 4
real_memory_mb = 1000
[remote.there]
host = 'h'
root = 'r'
"""
REMOTE = "[remote.lent]\nhost = 'box'\nroot = 'sync'\n"


def test_a_project_counts_by_name_or_by_where_its_code_really_is(tmp_path: Path) -> None:
    inside, elsewhere = tmp_path / "team" / "study", tmp_path / "other"
    for repo in (inside, elsewhere):
        repo.mkdir(parents=True)
        for words in (["init", "-q"], ["-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "--allow-empty", "-m", "x"]):
            subprocess.run(["git", "-C", str(repo), *words], check=True)
    worktree, link = tmp_path / "cache" / "wt", tmp_path / "team" / "link"
    subprocess.run(["git", "-C", str(inside), "worktree", "add", "-q", str(worktree)], check=True, capture_output=True)
    link.symlink_to(elsewhere)
    rule = Access(projects=("named", str(tmp_path / "team")))
    assert not rule.refusal("m", "me", "study", inside) and not rule.refusal("m", "me", "study", worktree)
    assert not rule.refusal("m", "me", "named", elsewhere)
    assert not rule.refusal("m", "me", "x", tmp_path / "team")  # the folder itself
    for place in (elsewhere, link, tmp_path / "team2"):  # a link out of the folder, and a folder that only begins alike
        assert "m takes only jobs of named" in rule.refusal("m", "me", "study", place)
    assert "takes only" in Access(projects=("team",)).refusal("m", "me", "study", inside)  # a bare name is no folder
    hers = Access(owner="ann", users=("bob",))
    assert not hers.refusal("m", "bob", "study", inside) and "not open to eve" in hers.refusal("m", "eve", "study", inside)


@pytest.fixture
def folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    return machines.folder()


@pytest.fixture
def site(tmp_path: Path) -> site_config.Site:
    (tmp_path / "site.toml").write_text(SITE)
    return site_config.load(tmp_path / "site.toml")


def test_a_file_that_cannot_be_used_is_named_and_the_others_count(folder: Path, site: site_config.Site) -> None:
    machines.save("lent", REMOTE)
    bad = {
        "there": REMOTE.replace("lent", "there"),  # the site's own name
        "typo": REMOTE.replace("lent", "typo") + "hots = 1\n",
        "two": REMOTE.replace("lent", "two") + REMOTE,
        "other": REMOTE,  # not the machine the file is named after
        "extra": "admin_group = 'all'\n" + REMOTE.replace("lent", "extra"),  # nothing else of a site file is read here
        "broken": "[remote",
    }
    for name, content in bad.items():
        machines.save(name, content)
    machines.save("open", REMOTE.replace("lent", "open")).chmod(0o666)  # anyone could put a command there
    mine = machines.mine(site)
    assert "unknown key(s)" in mine.problem("typo") and not mine.problem("lent") and not mine.problem("typ")
    assert mine.own == {"lent"} and set(mine.site.remotes) == {"there", "lent"}
    assert len(mine.problems) == len(bad) + 1
    text = "\n".join(mine.problems)
    for said in ("already has a machine called there", "unknown key(s) in [remote.typo]: hots", "writable by nobody else", "expected one [remote.other]"):
        assert said in text


def test_the_status_of_a_users_own_machine_is_asked_there(folder: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    machines.save("lent", REMOTE)
    asked = []
    monkeypatch.setattr(status.remote, "_run", lambda argv, *_a, **_k: asked.append(argv) or "its queue")
    monkeypatch.setattr("sys.argv", ["status.py", "--site", "lent"])
    assert status.main() == 0 and "its queue" in capsys.readouterr().out and asked[0][-2:] == ["box", "gpujobs-status"]
    machines.save("lent", REMOTE + "hots = 1\n")
    assert status.main() == 1 and "unknown key(s)" in capsys.readouterr().err


def test_the_day_credit_renews_holds_for_the_owner_of_the_table_alone(folder: Path, site: site_config.Site, monkeypatch: pytest.MonkeyPatch) -> None:
    """25 December 2026: a site's one Colab table told every user that their own credit was lost on the day its owner's plan renews, so their jobs would have used it unasked."""
    kinds = (site_config.Accelerator("T4", site_config.Runs.CUDA, 2, 13.0, 16.0, rate=1.0),)

    lapse = date(2027, 2, 28)

    def table(owner: str) -> site_config.Outside:
        return site_config.Outside(site_config.OutsideKind.COLAB, kinds, renews_day=30, lapses_on=lapse, use_up_days=7, access=Access(owner=owner))

    site = dataclasses.replace(site, outside={"ann": table("ann"), "all": table("")})
    for who, days in (("ann", {"ann": (30, lapse, 7), "all": (30, lapse, 7)}), ("bob", {"ann": (0, None, 0), "all": (30, lapse, 7)})):
        monkeypatch.setattr(machines.gpu_jobs, "current_user", lambda who=who: who)
        seen = machines.mine(site).site.outside
        assert {name: (there.renews_day, there.lapses_on, there.use_up_days) for name, there in seen.items()} == days
        assert {name: machines.table_for(site, site_config.Outside, name, "") for name in seen} == seen  # a job at work is judged by the same days
        assert not seen["ann"].access.refusal("ann", who, "p", folder)  # it is open to both
