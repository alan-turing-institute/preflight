"""outside/packages.py and packages_there.py: a machine that is new each time gets what the sent code imports, and nothing else is touched there."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest
from outside import lenders, packages, packages_there
from site_config import OutsideKind


@pytest.mark.parametrize(("version", "source", "asked"), [
    ("5.1.0", None, "x==5.1.0"),
    ("2.9.0+cu128", None, "x==2.9.0"),  # an index does not know a build for one GPU
    ("1", {"url": "https://h/x.git", "vcs_info": {"vcs": "git", "commit_id": "abc", "requested_revision": "main"}}, "x @ git+https://h/x.git@abc"),
    ("1", {"url": "https://h/x.git", "vcs_info": {"vcs": "git", "commit_id": "abc"}, "subdirectory": "py"}, "x @ git+https://h/x.git@abc#subdirectory=py"),
    ("1", {"url": "https://h/x.whl", "archive_info": {}}, "x @ https://h/x.whl"),
    ("1", {"url": "https://user:key@h/x.git", "vcs_info": {"vcs": "git", "commit_id": "abc"}}, ""),  # a sign-in goes nowhere
    ("1", {"url": "https://h/x.whl?token=key", "archive_info": {}}, ""),
    ("1", {"url": "file:///home/me/x", "dir_info": {"editable": True}}, ""),
    ("1", {"url": "ssh://git@h/x.git", "vcs_info": {"vcs": "git", "commit_id": "abc"}}, ""),
])
def test_the_same_package_is_asked_for_and_no_sign_in_leaves(version: str, source: dict | None, asked: str) -> None:
    assert packages.requirement("x", version, source) == asked


def environment(base: Path, **brings: tuple[str, str, str]) -> Path:
    """A folder of installed packages: name imported -> (package, version, its direct_url.json)."""
    for name, (package, version, source) in brings.items():
        (base / name).mkdir(parents=True)
        (base / name / "__init__.py").write_text("")
        info = base / f"{package.replace('-', '_')}-{version}.dist-info"
        info.mkdir()
        (info / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {package}\nVersion: {version}\n")
        (info / "RECORD").write_text(f"{name}/__init__.py,,\n")
        if source:
            (info / "direct_url.json").write_text(source)
    return base


def test_what_the_code_imports_is_named_as_the_jobs_own_python_has_it(tmp_path: Path) -> None:
    repo, there = tmp_path / "repo", environment(tmp_path / "installed", zz_index=("zz-dist", "1.2", ""), zz_folder=("zz-mine", "3", '{"url": "file:///x", "dir_info": {}}'),
                                                 zz_unused=("zz-unused", "1", ""), own=("own-dist", "1", ""))
    environment(there, zz_half=("zz-half", "1", ""))
    (there / "zz_half-1.dist-info").rename(there / "zz-half-1.dist-info")  # not found again by its name
    environment(there, zz_no_version=("zz-no-version", "", ""))
    (there / "zz_editable.py").write_text("")  # as an editable install leaves it: nothing says which package brings it
    (repo / "src" / "own").mkdir(parents=True)
    (repo / "zz_index").mkdir()  # a folder of its logs, not its code
    (repo / "src" / "own" / "__init__.py").write_text("def later():\n    import zz_index.part\n")
    (repo / "run.py").write_text("import os, own, zz_half, zz_no_version, zz_editable\nfrom zz_folder import x\ntry:\n    import zz_not_here\nexcept ImportError:\n    pass\n")
    (repo / "half.py").write_text("import {{ name }}\n")
    asked = (repo, ("run.py", "src/own/__init__.py", "half.py", "zz_index/notes.yaml"), (".", "src"))
    found = packages.of(*asked, ("env", f"PYTHONPATH={there}", sys.executable, "run.py"), repo)
    assert found == packages.Packages((("zz_index", "zz-dist==1.2"),), ("zz_editable", "zz_folder"))
    assert packages.of(*asked, ("sh", "run.sh"), repo) == packages.of(*asked, ("no/such/python", "run.py"), repo) == packages.Packages()


@pytest.mark.parametrize(("lock", "variable", "asked"), [
    ("", "", True),
    ("", "https://download.pytorch.org/whl/cu128", True),
    ("", "corp=https://pip.corp.example/simple", False),  # any package may be from there, and PyPI's of that name somebody else's
    ("https://pypi.org/simple", "https://pip.corp.example/simple", True),  # the lock file knows
    ("https://pip.corp.example/simple", "", False),
])
def test_a_package_of_a_private_index_is_never_asked_of_pypi(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, lock: str, variable: str, asked: bool) -> None:  # noqa: FBT001
    for name in packages.INDEX_VARIABLES:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(packages, "PIP_FILES", ())
    monkeypatch.setattr(packages, "UV_FILE", tmp_path / "none")
    monkeypatch.setenv("UV_INDEX", variable)
    if lock:
        (tmp_path / "uv.lock").write_text(f'[[package]]\nname = "zz-dist"\nsource = {{ registry = "{lock}" }}\n')
    assert packages.private(tmp_path)("ZZ_dist") is not asked


def test_an_index_set_in_a_file_counts_too(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(packages, "PIP_FILES", (tmp_path / "pip.conf",))
    monkeypatch.setattr(packages, "UV_FILE", tmp_path / "none")
    (tmp_path / "pip.conf").write_text("[global]\nextra-index-url = https://a.example/simple\n")
    (tmp_path / "pyproject.toml").write_text('[[tool.uv.index]]\nurl = "https://b.example/simple"\n')
    assert {"https://a.example/simple", "https://b.example/simple"} <= set(packages._set_indexes(tmp_path))


def test_of_a_package_installed_twice_the_one_in_use_is_held(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for folder, version in (("later", "1.0"), ("first", "2.0")):
        monkeypatch.syspath_prepend(environment(tmp_path / folder, zz_twice=("zz-twice", version, "")))
    assert [line for line in packages_there.installed() if "twice" in line] == ["zz-twice==2.0\n"]


@pytest.mark.parametrize("version", ["1.0-1", "2.0.0.dev", "1.0rc", "v1.2", "1!2.0", "2.9.0+cu126", "1.0.post1"])
def test_every_form_of_a_version_is_held(version: str) -> None:
    assert packages_there.VERSION.fullmatch(version)


def test_only_what_is_missing_is_added_and_one_that_cannot_be_had_keeps_no_other_away() -> None:
    needs, tried = [["json", "json==1"], ["zz_a", "a==1"], ["zz_b", "b==2"], ["zz_c", "a==1"]], []

    def install(held: str, asked: list[str]) -> str:
        assert any(line.startswith("pytest==") for line in Path(held).read_text().splitlines())  # held at the version it has
        tried.append(asked)
        return "ERROR: no" if "b==2" in asked else ""

    assert packages_there.add(needs, install) == "packages added there: a==1; not added: b==2 (ERROR: no)"
    assert tried == [["a==1", "b==2"], ["a==1"], ["b==2"]]
    assert packages_there.add(needs[:1], install) == ""


def test_the_step_there_never_fails_and_looks_past_the_folder_it_stands_in(tmp_path: Path) -> None:
    (tmp_path / "zz_logs").mkdir()  # Python would take it for a package
    offline = {"PIP_NO_INDEX": "1", "PATH": "/usr/bin:/bin"}

    def said(python: str, needs: list[tuple[str, str]]) -> str:
        return subprocess.run(["sh", "-c", packages.line([python], needs, program=packages.THERE)], cwd=tmp_path, env=offline, capture_output=True, text=True, check=True).stdout

    assert said(sys.executable, [("zz_logs", "zz-logs==1")]).startswith("not added: zz-logs==1 (")
    assert said("no-such-python", [("zz_logs", "zz-logs==1")]) == "packages: not all could be added there (exit 127)\n"


def test_packages_are_added_only_to_machines_nobody_else_uses() -> None:
    assert {kind for kind in OutsideKind if lenders.new_each_time(kind)} == {OutsideKind.COLAB, OutsideKind.KAGGLE}
