"""Folders outside the repository that go with a job, and what its command calls them on another machine."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from outside import carried
from outside.carried import FROM_HERE, Places
from outside.provider import DATA, PROJECT, Refused

GUARD = Path(__file__).resolve().parents[2] / "hostguard"


@pytest.fixture
def known(tmp_path: Path) -> Places:
    for name in ("repo/conf", "cache/results/mine", "cache/results/other", "cache/results2", "sets/gpe/x"):
        (tmp_path / name).mkdir(parents=True)
    return Places(tmp_path / "repo", tmp_path / "alias", (tmp_path / "cache/results/mine", tmp_path / "cache/results/other"), tmp_path / "sets", ("gpe",))


def test_each_path_of_a_command_is_what_it_is_there(known: Places, tmp_path: Path) -> None:
    here, there = str(tmp_path), f"{PROJECT}/{FROM_HERE}{tmp_path}"
    for word, expected in {
        f"RESULTS={here}/cache/results": f"RESULTS={there}/cache/results",  # a parent of both
        f"--out={here}/cache/results/mine/": f"--out={there}/cache/results/mine/",
        f"a:{here}/cache/results/other/x.csv,b": f"a:{there}/cache/results/other/x.csv,b",
        f"cd '{here}/repo/conf' && ls {here}/repo": f"cd '{PROJECT}/conf' && ls {PROJECT}",
        f"{here}/alias/conf": f"{PROJECT}/conf",
        f"path={here}/sets/gpe/x root={here}/sets": f"path={DATA}/gpe/x root={DATA}",
        "--only /zurich_delays/s0/,/news/s0/": "--only /zurich_delays/s0/,/news/s0/",  # no paths: nothing here is called that
        "/usr/bin/env conf/a.yaml 1/2 https://x.org/home": "/usr/bin/env conf/a.yaml 1/2 https://x.org/home",
        "/dev/null /tmp /tmp/no-such-file-here": "/dev/null /tmp /tmp/no-such-file-here",
        f"PYTHONPATH={GUARD}:src": f"PYTHONPATH={GUARD}:src",
    }.items():
        assert known.translate(word) == expected
    for word in (f"{here}/cache/results2", f"{here}/repo/../cache/results2", f"x={here}/sets/other", f"{Path.home()}/no-such-folder/out.csv"):
        (tmp_path / "sets" / "other").mkdir(exist_ok=True)
        with pytest.raises(Refused, match="not sent there: name each folder with --fetch-back"):
            known.refuse_left([f"{here}/repo/x", word], known.repo)
    assert carried.outside_folders([f"--out={here}/cache/results2", f"{here}/repo/x", "/s0/", "/usr/bin/env", "5 // 2"], known.repo) == [f"{here}/cache/results2"]


@given(st.lists(st.text("abc-_.2", min_size=1, max_size=4).filter(lambda name: set(name) != {"."}), min_size=1, max_size=4), st.sampled_from(["", "x=", "x:", "a,", "'"]))
@settings(max_examples=60, deadline=None)
def test_a_path_keeps_its_place_below_the_folder_that_was_sent(parts: list[str], before: str) -> None:
    folder = Path("/tmp/sent-with-a-job")
    path = folder.joinpath(*parts)
    assert Places(Path("/tmp/a-repo"), Path("/tmp/a-repo"), (folder,)).translate(f"{before}{path}") == f"{before}{PROJECT}/{carried.landing(folder)}/{'/'.join(parts)}"


def test_no_machine_may_write_where_programs_keys_or_code_are(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    home, code = tmp_path / "home", tmp_path / "code"
    for folder in (home / ".ssh", home / "bin", home / "results", code / "src"):
        folder.mkdir(parents=True)
    subprocess.run(["git", "init", "-q", str(code)], check=True)
    (code / "src" / "a.py").write_text("")
    subprocess.run(["git", "-C", str(code), "add", "."], check=True)
    (tmp_path / "link").symlink_to(home / ".ssh")
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("PATH", f"{home / 'bin'}:{os.environ['PATH']}")
    for folder, why in ((home, "a folder of their own"), (tmp_path, "a folder of their own"), (home / ".ssh" / "x", "hidden"), (tmp_path / "link", "hidden"),
                        (home / "bin", "programs"), (code / "src", "source files"), (Path("/usr/share"), "may not write"), (code / "src" / "a.py", "not a folder")):
        with pytest.raises(Refused, match=why):
            carried.refuse_written(folder)
    carried.refuse_written(home / "results")
    carried.refuse_written(home / "results" / "new")


def test_paths_in_the_jobs_own_files_are_told_unless_they_will_be_found(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    home, repo = tmp_path / "home", tmp_path / "repo"
    for folder in (home / "sets" / "a", home / "sets" / "b", repo):
        folder.mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    (repo / "a.yaml").write_text(f"root: ~/sets/a\nother: '~/sets/b/'\ngone: ~/not-here\nout: {tmp_path}/home/sets  # {tmp_path}/repo-notes\n")
    (repo / "a.py").write_text(f"ROOT = '~/sets/a'\nEXAMPLE = '{home}'\n")
    (repo / "a.bin").write_bytes(b"\xff\xfe")
    known = Places(repo, repo, (home / "sets" / "a",))
    assert carried.named_in_files(known, ["a.py", "a.bin", "a.yaml"], same_home=False) == {"~/sets/a": "a.py", "~/sets/b/": "a.yaml", str(home / "sets"): "a.yaml"}
    assert set(carried.named_in_files(known, ["a.py", "a.yaml"], same_home=True)) == {"~/sets/b/", str(home / "sets")}


def test_what_goes_with_the_code_and_which_script_is_run(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    for name in ("pkg/run.py", "pkg/tool/__main__.py", "src/lib/go.py", "conf/a.yaml", "conf/b.yaml", "conf/not-tracked.yaml", "big.bin"):
        (repo / name).parent.mkdir(parents=True, exist_ok=True)
        (repo / name).write_text("")
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    subprocess.run(["git", "-C", str(repo), "add", "pkg", "src", "conf/a.yaml", "conf/b.yaml"], check=True)
    assert carried.named_files(["python", "--config=conf/a.yaml", "big.bin", str(repo / "conf/b.yaml"), "conf", "x" * 5000], repo, repo) == ["conf/a.yaml", "conf/b.yaml"]
    assert carried.also(repo, ["conf", "big.bin"]) == ["conf/a.yaml", "conf/b.yaml", "big.bin"]
    for wrong in ("no-such", "..", "/etc/hosts"):
        with pytest.raises(Refused, match="inside --repo"):
            carried.also(repo, [wrong])
    for words, expected in {("-m", "pkg.run"): ("pkg/run.py", True), ("-u", "-X", "dev", "-m", "pkg.tool"): ("pkg/tool/__main__.py", True), ("-m", "lib.go"): ("src/lib/go.py", True),
                            ("pkg/run.py", "x"): ("pkg/run.py", False), ("-c", "import x"): None, ("-m", "pytest"): None, (): None}.items():
        found = carried.entry_of(["env", "A=1", "python", *words], 2, repo, [repo / "src"])
        assert found == (expected and (repo / expected[0], expected[1]))
