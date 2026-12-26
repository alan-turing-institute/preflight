"""outside/environment.py and environment_there.py: a job gets its lock file's environment on any machine, and nothing installed there."""

from __future__ import annotations

import functools
import json
import os
import shutil
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

import pytest
from outside import environment, environment_there, submission
from outside.provider import Refused
from site_config import Runs

INDEX = 'registry = "https://pypi.org/simple"'


def package(name: str, *needs: str, source: str = INDEX, more: str = "", wheel: str = "py3-none-any") -> str:
    brings = ", ".join(f'{{ name = "{need}" }}' for need in needs)
    return (f'[[package]]\nname = "{name}"\nversion = "1"\nsource = {{ {source} }}\ndependencies = [{brings}]\n'
            f'wheels = [{{ url = "https://files.pythonhosted.org/{name}-1-{wheel}.whl", hash = "sha256:{"0" * 64}" }}]\n{more}')


def torch(build: str) -> str:
    return f'[{{ name = "torch", version = "1", source = {{ registry = "https://download.pytorch.org/whl/{build}" }} }}]'


PROJECT = f"""version = 1
conflicts = [[{{ package = "p", extra = "cpu" }}, {{ package = "p", extra = "gpu" }}, {{ package = "p", extra = "newer" }}]]
requires-python = ">=3.10"
[[package]]
name = "p"
version = "1"
source = {{ virtual = "." }}
dependencies = [{{ name = "base" }}]
[package.optional-dependencies]
cpu = {torch("cpu")}
gpu = {torch("cu126")}
newer = {torch("cu132")}
plots = [{{ name = "drawing" }}]
much = [{{ name = "drawing" }}, {{ name = "heavy" }}, {{ name = "under" }}]
[package.dev-dependencies]
dev = [{{ name = "testing" }}]
""" + "".join([package("base", "under"), package("under"), *(package("torch", source=f'registry = "https://download.pytorch.org/whl/{build}"') for build in ("cpu", "cu126", "cu132")),
               package("drawing", "colours"), package("colours"), package("heavy"), package("testing")])
BUILDS = (("cpu", "--extra", "cpu"), ("cu126", "--extra", "gpu"), ("cu132", "--extra", "newer"))


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    here = tmp_path / "repo"
    (here / "src" / "own").mkdir(parents=True)
    (here / "logs").mkdir()  # a folder of its logs, not its code
    (here / "src" / "own" / "__init__.py").write_text("def later():\n    import logs.part\n")
    (here / "half.py").write_text("import {{ name }}\n")
    (here / "pyproject.toml").write_text('[project]\nname = "p"\nversion = "1"\nrequires-python = ">=3.10"\nreadme = "README.md"\nlicense = {file = "GONE"}\n')
    (here / "README.md").write_text("x")
    (here / "uv.lock").write_text(PROJECT)
    return here


def of(repo: Path, imports: str, *, python: tuple[str, ...] = (sys.executable,)) -> environment.Recipe | None:
    (repo / "run.py").write_text(f"import os, own\n{imports}\n")
    return environment.of(repo, ("run.py", "src/own/__init__.py", "half.py", "logs/notes.yaml"), (".", "src"), (*python, "run.py"), repo)


@pytest.mark.parametrize(("imports", "words", "builds"), [
    ("import under", (), ()),
    ("import colours", ("--extra", "plots"), ()),  # what an extra brings along counts, and the smaller one does
    ("import heavy, colours", ("--extra", "much"), ()),
    ("import testing", ("--group", "dev"), ()),
    ("import torch, base", (), BUILDS),
])
def test_the_extras_and_groups_that_bring_what_is_imported_are_chosen(repo: Path, imports: str, words: tuple, builds: tuple) -> None:
    recipe = of(repo, imports)
    assert (recipe.words, recipe.builds, recipe.files) == (words, builds, ("uv.lock", "pyproject.toml", "README.md"))


def test_extras_that_do_not_exclude_each_other_are_no_builds_to_choose_from(repo: Path) -> None:
    (repo / "uv.lock").write_text(PROJECT.replace("conflicts", "other"))
    recipe = of(repo, "import torch, heavy")
    assert recipe.words == ("--extra", "cpu", "--extra", "much") and not recipe.builds


def test_of_two_builds_for_one_machine_the_one_that_brings_what_is_imported_is_offered(repo: Path) -> None:
    more = PROJECT.replace("plots = [", f'fast = {torch("cu132")[:-1]}, {{ name = "heavy" }}]\nplots = [').replace('extra = "newer" }]]', 'extra = "newer" }, { package = "p", extra = "fast" }]]')
    (repo / "uv.lock").write_text(more)
    assert of(repo, "import torch, heavy").builds[-1] == ("cu132", "--extra", "fast") and of(repo, "import torch").builds[-1] == ("cu132", "--extra", "newer")


def test_a_job_on_the_cores_does_not_change_the_pytorch_of_one_on_the_gpu(repo: Path) -> None:
    recipe = of(repo, "import torch")
    folders = [json.loads(recipe.text(runs))["folder"] for runs in (Runs.CUDA, Runs.CPU)]
    assert folders[0] != folders[1] and [recipe.python(repo, repo / "src", runs) for runs in (Runs.CUDA, Runs.CPU)] == [f"../{folder}/bin/python" for folder in folders]


def test_a_package_that_only_this_machine_has_is_named_or_refused(repo: Path, tmp_path: Path) -> None:
    there = tmp_path / "installed"
    (there / "zz_mine").mkdir(parents=True)
    (there / "zz_mine" / "__init__.py").write_text("")
    (there / "zz_dist-1.dist-info").mkdir()
    (there / "zz_dist-1.dist-info" / "METADATA").write_text("Metadata-Version: 2.1\nName: zz-dist\nVersion: 1\n")
    (there / "zz_dist-1.dist-info" / "RECORD").write_text("zz_mine/__init__.py,,\n")
    python = ("env", f"PYTHONPATH={there}", sys.executable)
    assert of(repo, "import base, zz_mine", python=python).not_locked == ("zz-dist",)
    assert of(repo, "import json") is None
    first = of(repo, "import base").folder
    (repo / "uv.lock").write_text(PROJECT + package("more"))
    assert of(repo, "import base").folder != first  # one environment for each lock file
    (repo / "uv.lock").write_text(PROJECT + package("beside", source='editable = "../beside"'))
    assert of(repo, "import base").away == ("beside",) and "outside the repository" in submission.not_locked([of(repo, "import base")])[0]
    (repo / "uv.lock").unlink()
    assert of(repo, "import zz_not_here", python=python) is None
    with pytest.raises(Refused, match=r"no uv.lock.*zz_mine"):
        of(repo, "import zz_mine", python=python)


@pytest.mark.parametrize(("runs", "driver", "fit"), [
    (Runs.CUDA, 13, ["cu132", "cu128", "cu92"]), (Runs.CUDA, 12, ["cu128", "cu92"]), (Runs.CUDA, 8, []), (Runs.CUDA, None, ["cu132", "cu128", "cu92"]),
    (Runs.XPU, None, ["xpu", "cpu", "cu132", "cu128", "cu92"]), (Runs.MPS, None, ["cpu", "cu132", "cu128", "cu92"]),
])
def test_the_pytorch_that_the_machine_can_run_is_chosen(runs: Runs, driver: int | None, fit: list[str]) -> None:
    assert environment_there.fitting(["cu92", "xpu", "cu132", "cpu", "cu128"], runs, driver) == fit


@pytest.mark.parametrize("says", ["| Driver Version: 580.1  CUDA Version: 13.0 |", "| KMD Version: 595.1  CUDA UMD Version: 13.2 |"])
def test_the_driver_is_read_from_either_form(says: str) -> None:
    assert environment_there.DRIVER.search(says)[1] == "13"


def there(root: Path, text: str) -> subprocess.CompletedProcess[str]:
    line = environment.line(sys.executable, text, str(root), program=environment.THERE)
    return subprocess.run(["/bin/sh", "-c", line], capture_output=True, text=True, check=False)


def test_nothing_of_the_machine_gets_in_and_old_environments_go(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, built_by: Callable[..., str]) -> None:
    for name in ("UV_SYSTEM_PYTHON", "PYTHONPATH", "VIRTUAL_ENV", "UV_INDEX_MINE_PASSWORD"):
        monkeypatch.setenv(name, "machine")
    root = tmp_path / "p"
    for name, days in ((".gpujobs-env-old", 31), (".gpujobs-env-used", 29), (".gpujobs-env-new-cuda", 99), ("data", 99)):
        (root / name).mkdir(parents=True)
        os.utime(root / name, (0, environment_there.time.time() - days * 86400))
    done = there(root, built_by("exit 0", builds=BUILDS[1:2], away=("beside",)))
    assert done.returncode == 0 and "(gpu, plots)" in done.stdout
    calls, seen = (tmp_path / "uv-calls").read_text().splitlines(), (tmp_path / "uv-env").read_text()
    assert len(calls) == 2 and all("--frozen --no-default-groups" in call and "--extra gpu --extra plots --no-install-package beside" in call for call in calls) and "--no-install-local --inexact" in calls[0] and "--inexact" not in calls[1]
    assert "UV_INDEX_MINE_PASSWORD=machine" in seen and "XDG_CONFIG_HOME=/nonexistent" in seen and seen.count("=machine") == 1
    assert sorted(path.name for path in root.iterdir()) == [".gpujobs-env-new-cuda", ".gpujobs-env-used", "data"]


def test_a_machine_without_git_gets_one_only_for_packages_from_repositories(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, built_by: Callable[..., str]) -> None:
    (tmp_path / "p").mkdir()
    texts = {need: built_by("exit 0", git=need) for need in (True, False)}
    for name in ("sh", "env", "mkdir", "chmod", "cat", "rm"):
        (tmp_path / "uv-bin" / name).symlink_to(shutil.which(name))
    (tmp_path / "uv-bin" / "curl").write_text("""#!/bin/sh\necho "$@" >> "$XDG_CACHE_HOME"/asked\necho '#!/bin/sh
mkdir -p git/bin; printf "#!/bin/sh\\necho 1" > git/bin/git; chmod +x git/bin/git'\n""")
    (tmp_path / "uv-bin" / "curl").chmod(0o755)
    (tmp_path / "cache").mkdir()
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.setenv("PATH", str(tmp_path / "uv-bin"))
    assert there(tmp_path / "p", texts[False]).returncode == 0 and not (tmp_path / "cache" / "asked").exists()
    for _ in range(2):  # the second time it is there
        done = there(tmp_path / "p", texts[True])
        assert done.returncode == 0, done.stderr
    assert f"{tmp_path}/cache/gpujobs-git/git/bin" in (tmp_path / "uv-env").read_text() and len((tmp_path / "cache" / "asked").read_text().splitlines()) == 1


def test_pytorch_gets_a_compiler_where_the_machine_has_none(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ours, packages, asked = tmp_path / "cache" / "gpujobs-gxx" / "gxx" / "bin", tmp_path / "packages", []
    packages.mkdir()
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.setenv("PATH", str(tmp_path / "bin"))
    for name in environment_there.COMPILERS:
        monkeypatch.delenv(name, raising=False)

    def fetched(argv: list[str], *_: object) -> subprocess.CompletedProcess[str]:
        asked.append(argv[-1])
        ours.mkdir(parents=True)
        (ours / "g++").write_text("#!/bin/sh\necho 1\n")
        (ours / "g++").chmod(0o755)
        return subprocess.CompletedProcess(argv, 0, "", "")

    monkeypatch.setattr(environment_there, "run", fetched)
    give = functools.partial(environment_there.give_compilers, packages, lambda: 60.0)
    assert give() == "" and not asked  # no PyTorch
    (packages / "torch").mkdir()
    assert "ours" in give() and "ours" in give() and asked == ["gxx"]  # the second time it is there
    code = f"import os, site; site.addsitedir({str(packages)!r}); print(os.environ['CC'], os.environ['CXX'])"
    started = subprocess.run([sys.executable, "-c", code], env={"CXX": "mine"}, capture_output=True, text=True, check=True)
    assert started.stdout.split() == [f"{ours}/gcc", "mine"]  # one the job names itself stays
    (tmp_path / "bin").mkdir()
    for name in ("clang", "g++"):
        (tmp_path / "bin" / name).symlink_to("/bin/true")
    assert give() == "" and not (packages / environment_there.COMPILERS_FILE).exists()  # the machine has got its own
    (tmp_path / "bin" / "clang").unlink()
    monkeypatch.setattr(environment_there, "said", lambda _: "")
    monkeypatch.setattr(environment_there, "run", lambda argv, *_: subprocess.CompletedProcess(argv, 1, "", "no network"))
    assert "no network" in give()  # told, and the environment stands


def test_a_project_that_cannot_be_built_is_told_and_a_missing_package_ends_it(tmp_path: Path, built_by: Callable[..., str]) -> None:
    (tmp_path / "p").mkdir()
    done = there(tmp_path / "p", built_by('case "$*" in *--no-install-local*) ;; *) echo no setup.py >&2; exit 1;; esac'))
    assert done.returncode == 0 and done.stdout.strip().endswith("the project itself could not be installed in it: no setup.py")
    done = there(tmp_path / "p", built_by("echo no wheel >&2; exit 2"))
    assert done.returncode == 1 and done.stderr.strip() == "the environment could not be built there from uv.lock: no wheel"


@pytest.mark.skipif(shutil.which("uv") is None, reason="asks uv itself")
def test_a_machine_for_which_a_package_has_no_build_is_known_before(repo: Path) -> None:
    (repo / "uv.lock").write_text(PROJECT.replace("under-1-py3-none-any", "under-1-py3-none-manylinux_2_28_x86_64"))
    recipe = of(repo, "import base")
    assert [environment.without_build(recipe, repo, system, Runs.CPU).partition("=")[0] for system in ("x86_64-linux", "aarch64-linux", "aarch64-darwin", "")] == ["", "under", "under", ""]


def test_the_text_for_the_machine_is_plain_json(repo: Path) -> None:
    assert {"folder", "words", "builds", "uv", "git", "away", "runs", "within_s", "prefix", "keep_days"} == json.loads(of(repo, "import base").text(Runs.CPU)).keys()


def test_uv_comes_to_our_folder_whatever_folder_the_machine_names(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """uv's installer puts the machine's own UV_INSTALL_DIR first, which Kaggle sets."""
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.setenv("UV_INSTALL_DIR", str(tmp_path / "theirs"))
    monkeypatch.setattr(environment_there, "PLACES", ())
    monkeypatch.setattr(environment_there.shutil, "which", lambda _name: None)
    monkeypatch.setattr(environment_there, "download", lambda _address: (
        "echo 'd=${UV_INSTALL_DIR:-$UV_UNMANAGED_INSTALL}; mkdir -p $d; printf \"#!/bin/sh\\necho uv 0.14.0\\n\" > $d/uv; chmod +x $d/uv'"))
    assert environment_there.find_uv("0.14.0", lambda: 20.0) == str(tmp_path / "cache" / "gpujobs-uv" / "0.14.0" / "uv")
