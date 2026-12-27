"""Folders outside the repository that go with a job, and what its command calls them on another machine."""

from __future__ import annotations

import argparse
import dataclasses
import os
import subprocess
import tarfile
from pathlib import Path
from unittest import mock

import pytest
import site_config
import submit
from hypothesis import assume, given, settings
from hypothesis import strategies as st
from outside import carried, kaggle_run, packed, submission
from outside.carried import FROM_HERE, Places
from outside.provider import DATA, PROJECT, Refused
from placement import hand_in

GUARD = Path(__file__).resolve().parents[2] / "hostguard"


@pytest.fixture
def known(tmp_path: Path) -> Places:
    for name in ("repo/conf", "cache/results/mine", "cache/results/other", "cache/results2", "sets/gpe/x"):
        (tmp_path / name).mkdir(parents=True)
    return Places(tmp_path / "repo", tmp_path / "alias", (tmp_path / "cache/results/mine", tmp_path / "cache/results/other"), tmp_path / "sets", ("gpe",), workdir=tmp_path / "repo")


def test_each_path_of_a_command_is_what_it_is_there(known: Places, tmp_path: Path) -> None:
    here, there = str(tmp_path), f"{PROJECT}/{FROM_HERE}{tmp_path}"
    for word, expected in {
        f"RESULTS={here}/cache/results": f"RESULTS={there}/cache/results",  # a parent of both
        f"--out={here}/cache/results/mine/": f"--out={there}/cache/results/mine/",
        f"a:{here}/cache/results/other/x.csv,b": f"a:{there}/cache/results/other/x.csv,b",
        f"cd '{here}/repo/conf' && ls {here}/repo": f"cd '{PROJECT}/conf' && ls {PROJECT}",
        f"{here}/alias/conf": f"{PROJECT}/conf",
        f"PYTHONPATH={here}/repo/src:{here}/repo/lib": f"PYTHONPATH={PROJECT}/src:{PROJECT}/lib",
        f"path={here}/sets/gpe/x root={here}/sets": f"path={DATA}/gpe/x root={DATA}",
        "--only /zurich_delays/s0/,/news/s0/": "--only /zurich_delays/s0/,/news/s0/",  # no paths: nothing here is called that
        "/usr/bin/env conf/a.yaml 1/2 https://x.org/home": "/usr/bin/env conf/a.yaml 1/2 https://x.org/home",
        "/dev/null /tmp /tmp/no-such-file-here": "/dev/null /tmp /tmp/no-such-file-here",
        f"PYTHONPATH={GUARD}:src": f"PYTHONPATH={GUARD}:src",
    }.items():
        assert known.translate(word) == known.word(word) == expected
    (known.repo / "deep").mkdir()
    known = dataclasses.replace(known, workdir=known.repo / "deep")
    for line, expected in {
        "cd new && python ../go.py ../out/s": "cd new && python ../go.py ../out/s",  # the line has gone elsewhere by then
        f"--path=new/../src:{here}/cache/results/mine": f"--path=new/../src:{there}/cache/results/mine",
        "cd new/../study; python one.py": "cd new/../study; python one.py",
    }.items():
        assert known.word(line) == expected
    with pytest.raises(Refused, match="cache/results2, not sent there"):
        known.refuse_left([f"python new/../go.py {here}/cache/results2"])
    known = dataclasses.replace(known, workdir=known.repo)
    for word in (f"{here}/cache/results2", f"{here}/repo/../cache/results2", f"x={here}/sets/other", f"{Path.home()}/no-such-folder/out.csv"):
        (tmp_path / "sets" / "other").mkdir(exist_ok=True)
        with pytest.raises(Refused, match="not sent there: name each folder with --fetch-back"):
            known.refuse_left([f"{here}/repo/x", word])
    assert known.word("--x=../cache/results/mine/a=1/new.csv") == f"--x={there}/cache/results/mine/a=1/new.csv"  # neither stands here yet
    assert known.word("../cache/results/mine/a=1/new.csv") == f"{there}/cache/results/mine/a=1/new.csv"
    (known.repo / "a=1").mkdir()
    (known.repo / "a=1" / "f").write_text("")
    with pytest.raises(Refused, match="a=1/f, not sent"):
        known.refuse_left(["a=1/f"])
    assert carried.outside_folders([f"--out={here}/cache/results2", f"{here}/repo/x", "/s0/", "/usr/bin/env", "5 // 2"], known.repo) == [f"{here}/cache/results2"]


@given(st.lists(st.text("abc-_.2", min_size=1, max_size=4).filter(lambda name: set(name) != {"."}), min_size=1, max_size=4), st.sampled_from(["", "x=", "x:", "a,", "'"]))
@settings(max_examples=60, deadline=None)
def test_a_path_keeps_its_place_below_the_folder_that_was_sent(parts: list[str], before: str) -> None:
    folder = Path("/tmp/sent-with-a-job")
    path = folder.joinpath(*parts)
    assert Places(Path("/tmp/a-repo"), Path("/tmp/a-repo"), (folder,)).translate(f"{before}{path}") == f"{before}{PROJECT}/{carried.landing(folder)}/{'/'.join(parts)}"


#: Names that hold what ends a path elsewhere in a command.
NAME = st.text("ab1=,._+ ", min_size=1, max_size=5).filter(lambda name: name.strip() == name and name.strip(".") == name)


@given(name=NAME, below=NAME, place=st.sampled_from(["repo", "repo/link", "disk", "home/sets", "home/link", "alias"]), form=st.sampled_from(["whole", "relative", "winding", "home", "parent"]),
       option=st.sampled_from(["", "--x=", "A="]), deep=st.booleans(), flag=st.sampled_from(["--data", "--fetch-back"]))
@settings(max_examples=150, deadline=None)
def test_a_file_named_here_is_there_under_the_name_the_command_has_for_it(
        tmp_path_factory: pytest.TempPathFactory, name: str, below: str, place: str, form: str, option: str, *, deep: bool, flag: str) -> None:
    """The whole way: the submission's own reading of the options, the pack that is sent, and the command as a machine runs it."""
    base = tmp_path_factory.mktemp("world").resolve()
    repo, there = base / "repo", base / "there"
    for folder in (repo / "sub", base / "disk", base / "home" / "sets", base / "far", base / "alias"):
        folder.mkdir(parents=True)
    for link in (repo / "link", base / "home" / "link"):
        link.symlink_to(base / "far")
    (repo / "run.py").write_text("")
    folder = base / place / name
    if place == "alias":  # the folder itself is a link
        (base / "far" / name).mkdir()
        folder.symlink_to(base / "far" / name)
    (folder / below).mkdir(parents=True)
    (folder / below / "f").write_text("here")
    workdir = repo / "sub" if deep else repo
    assume(form != "home" or place.startswith("home/"))
    path = {"whole": f"{folder}/{below}/f", "relative": f"{os.path.relpath(folder, workdir)}/{below}/f", "winding": f"./../{workdir.name}/{os.path.relpath(folder, workdir)}/{below}/f", "home": f"~/{place.removeprefix('home/')}/{name}/{below}/f", "parent": str(folder.parent)}[form]
    assume(form != "parent" or place not in ("repo", "alias"))  # that one is the repository, or holds other names than the folder that goes
    given_ = argparse.Namespace(**vars(submit.parser().parse_args(["--project", "p", "--what", "w", "--class", "resume", "--repo", str(repo), "--workdir", str(workdir), "--entry", "run.py", flag, str(folder)])))
    given_.command = ["python", "run.py", f"{option}{path}"]
    with mock.patch.dict(os.environ, HOME=str(base / "home")):
        sent, known = hand_in._parcel(given_)
        known.refuse_left(hand_in.words_to_find(given_.command))
        words = submission.words_there(given_.command, "", "python3", translate=known.translate, translate_word=known.word)
    work = submission.work_of(given_, "m", site_config.Outside(site_config.OutsideKind.COLAB, ()), sent, words, work_id=base.name, code=repo, kinds=("T4",), spend=None)
    if work.fetch:
        work = dataclasses.replace(work, fetch=((work.fetch[0][0], str(folder)),))  # as `--fetch-to` may name it: through a link
    packed.pack(work, base / "pack.tar")
    with tarfile.open(base / "pack.tar") as made:
        made.extractall(there, filter="fully_trusted")
    (there / kaggle_run.PROJECT / work.workdir).mkdir(exist_ok=True)
    said = work.at(str(there / kaggle_run.PROJECT), str(there / kaggle_run.DATA)).command[-1].removeprefix(option)
    found = there / kaggle_run.PROJECT / work.workdir / said
    assert ((found / name / below / "f") if form == "parent" else found).read_text() == "here"
    assert found.resolve().is_relative_to(there)  # nor by a link back to this machine's


@given(folder=st.sampled_from(["repo/out", "repo/exp/x", "repo/latest", "repo/runs/one", "disk/one", "far/mine"]), asked=st.sampled_from(["whole", "from the top", "by a link"]),
       form=st.sampled_from(["whole", "relative", "by a link", "whole by a link"]), wrap=st.sampled_from(["{}", "--out={}", "A=1:{}", "python go.py {}", "cd . && python go.py {}"]),
       new=st.sampled_from(["", "/new"]), deep=st.booleans())
@settings(max_examples=250, deadline=None)
def test_the_job_writes_where_its_results_are_fetched_or_is_refused(
        tmp_path_factory: pytest.TempPathFactory, folder: str, asked: str, form: str, wrap: str, new: str, *, deep: bool) -> None:
    base = tmp_path_factory.mktemp("world").resolve()
    repo = base / "repo"
    for each in (repo / "sub", repo / "exp" / "x", base / "disk", base / "far"):
        each.mkdir(parents=True)
    (repo / "runs").symlink_to(base / "disk")
    (repo / "latest").symlink_to("exp/x")
    (base / "link").symlink_to(repo)
    (repo / "run.py").write_text("")
    links = {"repo/exp/x": "repo/latest", "repo/latest": "repo/exp/x", "repo/runs/one": "disk/one", "disk/one": "repo/runs/one", "repo/out": "link/out"}
    other, workdir = base / links.get(folder, folder), repo / "sub" if deep else repo
    where = {"whole": str(base / folder), "from the top": os.path.relpath(base / folder, repo), "by a link": str(other)}[asked] + new
    path = {"whole": str(base / folder), "relative": os.path.relpath(base / folder, workdir), "by a link": os.path.relpath(other, workdir), "whole by a link": str(other)}[form] + new
    given_ = argparse.Namespace(**vars(submit.parser().parse_args(["--project", "p", "--what", "w", "--class", "resume", "--repo", str(repo), "--workdir", str(workdir), "--entry", "run.py", "--fetch-back", where])))
    given_.command = ["python", "run.py", wrap.format(f"{path}/s")]
    try:
        sent, known = hand_in._parcel(given_)
        known.refuse_left(hand_in.words_to_find(given_.command))
    except Refused:
        return
    word = submission.words_there(given_.command, "", "python3", translate=known.translate, translate_word=known.word).command[-1]
    before, after = wrap.split("{}")
    written = word.removeprefix(before).removesuffix(after).replace(PROJECT, "/there")
    assert os.path.normpath(Path("/there") / workdir.relative_to(repo) / written) == os.path.normpath(f"/there/{sent.folders[0][0]}/s"), word


def test_no_machine_may_write_where_programs_keys_or_code_are(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    home, code = tmp_path / "home", tmp_path / "code"
    for folder in (home / ".ssh", home / "bin", home / "results", home / "env" / "lib", code / "src"):
        folder.mkdir(parents=True)
    (home / "env" / "pyvenv.cfg").touch()
    subprocess.run(["git", "init", "-q", str(code)], check=True)
    (code / "src" / "a.py").write_text("")
    subprocess.run(["git", "-C", str(code), "add", "."], check=True)
    (tmp_path / "link").symlink_to(home / ".ssh")
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("PATH", f"{home / 'bin'}:{os.environ['PATH']}")
    for folder, why in ((home, "a folder of their own"), (tmp_path, "a folder of their own"), (home / ".ssh" / "x", "hidden"), (tmp_path / "link", "hidden"),
                        (home / "bin", "programs"), (code / ".git" / "hooks", "programs"), (home / "env" / "lib", "programs"), (code / "src", "source files"), (Path("/usr/share"), "may not write"), (code / "src" / "a.py", "not a folder")):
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
    named = carried.named_in_files(known, ["a.py", "a.bin", "a.yaml"])
    assert named == {"~/sets/a": "a.py", "~/sets/b/": "a.yaml", str(home / "sets"): "a.yaml"}
    assert [path for path in named if known.found_from_home(path)] == ["~/sets/a"]
    assert not Places(repo, repo, base=home / "sets", based=("a",)).found_from_home("~/sets/a")  # it goes to the data folder there, not below the home
    assert not Places(home, home, sent=("sets/a",)).found_from_home("~/sets/a")  # it goes with the repository


def test_what_goes_with_the_code_and_which_script_is_run(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    for name in ("pkg/run.py", "pkg/tool/__main__.py", "src/lib/go.py", "conf/a.yaml", "conf/b.yaml", "conf/not-tracked.yaml", "big.bin"):
        (repo / name).parent.mkdir(parents=True, exist_ok=True)
        (repo / name).write_text("")
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    subprocess.run(["git", "-C", str(repo), "add", "pkg", "src", "conf/a.yaml", "conf/b.yaml"], check=True)
    assert carried.named_files(["python", "--config=conf/a.yaml", "big.bin", str(repo / "conf/b.yaml"), "conf", "x" * 5000], repo, repo) == ["conf/a.yaml", "conf/b.yaml"]
    assert carried.also(repo, ["conf", "big.bin"]) == ["conf/a.yaml", "conf/b.yaml", "big.bin"]
    (repo / "conf" / "café.yaml").write_text("")
    (tmp_path / "private").write_text("")
    (repo / "conf" / "link").symlink_to(tmp_path / "private")  # what it names is no file of the repository
    subprocess.run(["git", "-C", str(repo), "add", "conf/café.yaml", "conf/link"], check=True)
    assert carried.also(repo, ["conf"]) == ["conf/a.yaml", "conf/b.yaml", "conf/café.yaml"]
    assert carried.named_files(["conf/café.yaml", "conf/link", "conf/[a].yaml"], repo, repo) == ["conf/café.yaml"]
    for wrong in ("no-such", "..", "/etc/hosts"):
        with pytest.raises(Refused, match="inside --repo"):
            carried.also(repo, [wrong])
    for words, expected in {("-m", "pkg.run"): ("pkg/run.py", True), ("-u", "-X", "dev", "-m", "pkg.tool"): ("pkg/tool/__main__.py", True), ("-m", "lib.go"): ("src/lib/go.py", True),
                            ("pkg/run.py", "x"): ("pkg/run.py", False), ("-c", "import x"): None, ("-m", "pytest"): None, (): None}.items():
        found = carried.entry_of(["env", "A=1", "python", *words], 2, repo, [repo / "src"])
        assert found == (expected and (repo / expected[0], expected[1]))
