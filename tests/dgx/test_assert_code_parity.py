"""Tests for the Turing DGX code-parity gate.

Each test names the mutation it would catch. A gate seen only green is not
evidence -- that is how the 2026-09-16 grid passed `--status` and `--dry-run`
and still died four seconds after winning the card.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import textwrap
from pathlib import Path

import assert_code_parity as mod
import pytest
from assert_code_parity import (
    closure,
    digest,
    main,
    parse_allowances,
    resolve_module,
)


CANNOT_RUN = 2  # the gate's exit code when it could not check at all (bad input, missing manifest, no box named)

@pytest.fixture(autouse=True)
def _box(monkeypatch: pytest.MonkeyPatch) -> None:
    """The gate has no tracked default box: the tests name one, as a caller's environment would."""
    monkeypatch.setenv("AUTOCAST_DGX_HOST", "site-b")
    monkeypatch.setenv("AUTOCAST_DGX_ROOT", "/data/site/user1/project-a")


def write(path: Path, body: str) -> Path:
    """Write a module, trimming the fixture's own indentation."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(textwrap.dedent(body), encoding="utf-8")
    return path


@pytest.fixture
def study(tmp_path: Path) -> Path:
    """The 2026-09-16 shape: a caller that imports its callee INSIDE a function.

    This is not a contrived arrangement -- the real launcher defers the import
    on purpose, so that `--status` and `--dry-run` need not pull torch.
    """
    root = tmp_path / "repo"
    write(root / "scripts" / "callee.py", "VALUE = 1\n")
    write(
        root / "scripts" / "entry.py",
        """\
        import argparse

        def run():
            from callee import VALUE  # deferred on purpose
            return VALUE
        """,
    )
    return root


def test_closure_follows_a_function_body_import(study: Path) -> None:
    """MUTATION: walking `tree.body` instead of `ast.walk(tree)`.

    That mutation makes the closure miss exactly the import that broke the grid,
    and the gate would report a stale box clean.
    """
    entry = study / "scripts" / "entry.py"
    found, _ = closure(entry, [study / "scripts"])
    assert study / "scripts" / "callee.py" in found


def test_closure_includes_the_init_of_every_package_above_an_imported_module(tmp_path: Path) -> None:
    """2026-11-16: `import pkg.sub.mod` reached `pkg/sub/mod.py` only, so the box held `pkg` without its `__init__.py`
    and Python there loaded `pkg` from a venv's editable install of another checkout.

    MUTATION: dropping `parent_packages` from `closure` (the closure then lacks both `__init__.py`).
    """
    root = tmp_path / "repo"
    write(root / "src" / "pkg" / "__init__.py", "")
    write(root / "src" / "pkg" / "sub" / "__init__.py", "from pkg import helper\n")
    write(root / "src" / "pkg" / "sub" / "mod.py", "")
    write(root / "src" / "pkg" / "helper.py", "")
    write(root / "src" / "namespace" / "leaf.py", "")  # no __init__ anywhere: nothing to add
    write(root / "scripts" / "entry.py", "import pkg.sub.mod\nimport namespace.leaf\n")
    found, _ = closure(root / "scripts" / "entry.py", [root / "src", root / "scripts"])
    assert {p.relative_to(root).as_posix() for p in found} == {
        "scripts/entry.py", "src/pkg/__init__.py", "src/pkg/sub/__init__.py", "src/pkg/sub/mod.py", "src/pkg/helper.py",
        "src/namespace/leaf.py",
    }  # and the parent's own imports are followed (helper.py)


def test_closure_follows_relative_imports_from_the_importers_own_package(tmp_path: Path) -> None:
    """2026-11-28: `autocast/nn/__init__.py` was shipped without the `.residual` it imports, so nine Turing jobs died
    at start-up after the copy and the import check had passed.

    MUTATION: dropping the `level > 0` branch from `closure` (every file below except the entry and the two absolute
    ones goes missing); dropping the package walk in `relative_targets` (`sub/deep/__init__.py` goes missing).
    """
    root = tmp_path / "repo"
    write(root / "src" / "pkg" / "__init__.py", "from .residual import Block\nfrom . import sibling\n")
    write(root / "src" / "pkg" / "residual.py", "class Block: ...\n")
    write(root / "src" / "pkg" / "sibling.py", "")
    write(root / "src" / "pkg" / "helper.py", "")
    write(root / "src" / "pkg" / "unused.py", "")  # imported by nobody: must stay out
    write(root / "src" / "pkg" / "sub" / "__init__.py", "")
    write(root / "src" / "pkg" / "sub" / "mod.py", "from ..helper import thing\nfrom .deep.leaf import value\n")
    write(root / "src" / "pkg" / "sub" / "deep" / "__init__.py", "")
    write(root / "src" / "pkg" / "sub" / "deep" / "leaf.py", "")
    write(root / "scripts" / "entry.py", "import pkg.sub.mod\n")
    found, unresolved = closure(root / "scripts" / "entry.py", [root / "src", root / "scripts"])
    assert {p.relative_to(root).as_posix() for p in found} == {
        "scripts/entry.py", "src/pkg/__init__.py", "src/pkg/residual.py", "src/pkg/sibling.py", "src/pkg/helper.py",
        "src/pkg/sub/__init__.py", "src/pkg/sub/mod.py", "src/pkg/sub/deep/__init__.py", "src/pkg/sub/deep/leaf.py",
    }
    assert unresolved == set()  # a class (Block, thing, value) is never a missing module


def test_stdlib_imports_are_not_first_party(study: Path) -> None:
    """MUTATION: resolving unknown modules to a path anyway.

    `argparse` belongs to the box's own environment; checksumming it would make
    the gate refuse on every interpreter difference.
    """
    assert resolve_module("argparse", [study / "scripts"]) is None


def test_a_differing_file_is_refused(
    study: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """MUTATION: comparing only the entrypoint, not the whole closure.

    The entrypoint was byte-identical on 2026-09-16; the callee was not.
    """
    monkeypatch.setattr(
        mod,
        "remote_digests",
        lambda *args: {
            "scripts/entry.py": digest(study / "scripts" / "entry.py"),
            "scripts/callee.py": "0" * 32,
        },
    )
    monkeypatch.setattr(
        "sys.argv",
        ["p", str(study / "scripts" / "entry.py"), "--local-root", str(study)],
    )
    assert main() == 1
    assert "DIFFERS" in capsys.readouterr().err


def test_a_missing_remote_file_is_refused_as_missing(
    study: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """MUTATION: treating an absent remote file as equal.

    `dict.get` returning None must not compare equal to a local digest.
    """
    monkeypatch.setattr(
        mod,
        "remote_digests",
        lambda *args: {"scripts/entry.py": digest(study / "scripts" / "entry.py")},
    )
    monkeypatch.setattr(
        "sys.argv",
        ["p", str(study / "scripts" / "entry.py"), "--local-root", str(study)],
    )
    assert main() == 1
    assert "MISSING" in capsys.readouterr().err


def test_a_declared_difference_passes_and_is_printed(
    study: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """MUTATION: silencing a declared difference instead of printing it.

    An exception nobody sees again is a permanent hole.
    """
    monkeypatch.setattr(
        mod,
        "remote_digests",
        lambda *args: {
            "scripts/entry.py": digest(study / "scripts" / "entry.py"),
            "scripts/callee.py": "0" * 32,
        },
    )
    monkeypatch.setattr(
        "sys.argv",
        [
            "p",
            str(study / "scripts" / "entry.py"),
            "--local-root",
            str(study),
            "--allow-diff",
            "scripts/callee.py=uncommitted work that must not reach the box",
        ],
    )
    assert main() == 0
    assert "DECLARED difference" in capsys.readouterr().out


def test_an_allowance_without_a_reason_is_refused() -> None:
    """MUTATION: accepting a bare path.

    Without a reason, an exception is indistinguishable from silencing the gate.
    """
    with pytest.raises(ValueError, match="needs a reason"):
        parse_allowances(["scripts/callee.py"])


def test_a_stale_allowance_is_reported(
    study: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """MUTATION: dropping the no-op notice.

    An exception that no longer applies should be retired, not left standing.
    """
    monkeypatch.setattr(
        mod,
        "remote_digests",
        lambda *args: {name: digest(study / name) for name in args[2]},
    )
    monkeypatch.setattr(
        "sys.argv",
        [
            "p",
            str(study / "scripts" / "entry.py"),
            "--local-root",
            str(study),
            "--allow-diff",
            "scripts/callee.py=no longer differs",
        ],
    )
    assert main() == 0
    assert "did not differ" in capsys.readouterr().out


def test_an_unparseable_file_refuses_rather_than_passing(
    study: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """MUTATION: swallowing SyntaxError and checking the rest.

    A gate that cannot measure must not report that it did.
    """
    write(study / "scripts" / "callee.py", "def (:\n")
    monkeypatch.setattr(
        "sys.argv",
        ["p", str(study / "scripts" / "entry.py"), "--local-root", str(study)],
    )
    assert main() == CANNOT_RUN


def test_manifest_round_trip_passes(
    study: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """MUTATION: recording THIS clone's digests instead of the box's.

    The check runs on the box, where a declared exception legitimately differs.
    Recording local digests makes a correctly-declared difference refuse every
    launch -- and a gate that always refuses is one that gets switched off.
    """
    remote = {
        "scripts/entry.py": digest(study / "scripts" / "entry.py"),
        "scripts/callee.py": "0" * 32,  # the declared exception
    }
    monkeypatch.setattr(mod, "remote_digests", lambda *args: remote)
    manifest = tmp_path / "manifest.json"
    monkeypatch.setattr(
        "sys.argv",
        [
            "p",
            str(study / "scripts" / "entry.py"),
            "--local-root",
            str(study),
            "--write-manifest",
            str(manifest),
            "--allow-diff",
            "scripts/callee.py=declared",
        ],
    )
    assert main() == 0
    recorded = json.loads(manifest.read_text())
    assert recorded["digests"]["scripts/callee.py"] == "0" * 32


def test_manifest_check_refuses_a_file_changed_since_arming(
    study: Path, tmp_path: Path
) -> None:
    """MUTATION: comparing the manifest against itself rather than the disk.

    This is the leg that would have made the 5h40m wait safe.
    """
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "digests": {"scripts/callee.py": digest(study / "scripts/callee.py")},
                "allowances": {},
            }
        )
    )
    assert mod.check_manifest(manifest, study) == 0
    (study / "scripts" / "callee.py").write_text("VALUE = 2\n")
    assert mod.check_manifest(manifest, study) == 1


def test_an_empty_or_unreadable_manifest_refuses(tmp_path: Path, study: Path) -> None:
    """MUTATION: treating a missing or empty manifest as a pass.

    A check that cannot run must not report that it did.
    """
    assert mod.check_manifest(tmp_path / "nope.json", study) == CANNOT_RUN
    empty = tmp_path / "empty.json"
    empty.write_text(json.dumps({"digests": {}}))
    assert mod.check_manifest(empty, study) == CANNOT_RUN


def test_also_covers_a_non_python_file(study: Path) -> None:
    """MUTATION: dropping --also from the covered set.

    The closure walks python imports, so the shell supervisor that launches the
    job is invisible to it -- and that supervisor is itself hand-copied.
    """
    supervisor = write(study / "scripts" / "supervise.sh", "#!/bin/bash\necho hi\n")
    covered = mod.covered_files(
        closure(study / "scripts" / "entry.py", [study / "scripts"])[0],
        study,
        ["scripts/supervise.sh"],
    )
    assert covered is not None
    assert "scripts/supervise.sh" in covered
    assert supervisor.is_file()


def test_a_python_file_of_also_brings_its_package_and_what_it_imports(study: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """MUTATION: covering an --also module alone, so its package is loaded from another checkout (job 5097, 2026-12-25)."""
    write(study / "src" / "pkg" / "__init__.py", "from pkg import base\n")
    write(study / "src" / "pkg" / "base.py", "")
    write(study / "src" / "pkg" / "deep" / "__init__.py", "")
    write(study / "src" / "pkg" / "deep" / "chosen.py", "from .near import x\nimport pkg.far\nimport torch\n")
    write(study / "src" / "pkg" / "deep" / "near.py", "x = 1\n")
    write(study / "src" / "pkg" / "far.py", "")
    write(study / "src" / "pkg" / "unused.py", "")
    write(study / "tools" / "script.py", "import beside\nimport hidden\n")
    write(study / "tools" / "beside.py", "")
    write(study / "elsewhere" / "hidden.py", "")
    write(study / "conf" / "template.py", "import {{ name }}")
    also = ["src/pkg/deep/chosen.py", "tools/script.py", "conf/template.py", "scripts/entry.py"]
    planned = mod.plan_comparison(argparse.Namespace(entry=study / "scripts" / "entry.py", search=[], allow_diff=[], also=also), study)
    assert planned is not None
    assert planned[1] == sorted(["scripts/callee.py", *also, "tools/beside.py", *(f"src/pkg/{name}.py" for name in ("__init__", "base", "far", "deep/__init__", "deep/near"))])
    said = capsys.readouterr().out
    assert "--search elsewhere" in said and "conf/template.py" in said


def test_also_naming_a_missing_file_refuses(study: Path) -> None:
    """MUTATION: silently skipping an --also entry that does not exist.

    A gate told to cover something it cannot find must not cover less.
    """
    assert mod.covered_files(set(), study, ["scripts/not_here.sh"]) is None


def test_a_first_party_import_off_the_search_path_is_refused(
    study: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """MUTATION: reporting OK on a closure that silently shrank.

    ⛔ THE GATE'S OWN FAILURE MODE, found by testing it on 2026-09-18. Run
    without the right --search root, the real closure fell from 77 files to 18
    and still said OK -- and the 59 it dropped included the module whose
    staleness cost ~40 GPU-hours. Checking a quarter of what you were asked to
    and passing is worse than not checking at all.
    """
    write(study / "elsewhere" / "helper.py", "VALUE = 3\n")
    write(
        study / "scripts" / "entry.py",
        """\
        def run():
            from helper import VALUE
            return VALUE
        """,
    )
    monkeypatch.setattr(
        "sys.argv",
        ["p", str(study / "scripts" / "entry.py"), "--local-root", str(study)],
    )
    assert main() == CANNOT_RUN
    assert "add --search elsewhere" in capsys.readouterr().err
    # a package is found from the folder above its own: the folder named first was its own, and following it was refused again (26 December 2026)
    (study / "elsewhere" / "helper.py").unlink()
    write(study / "elsewhere" / "helper" / "__init__.py", "VALUE = 3\n")
    assert main() == CANNOT_RUN
    assert "add --search elsewhere\n" in capsys.readouterr().err


def test_a_class_imported_from_a_module_is_not_a_missing_module(
    study: Path,
) -> None:
    """MUTATION: counting `from mod import ClassName` as an unresolved module.

    A class never resolves to a file. Treating that as a missing search root
    produced two false refusals the first time this check was written, and a
    gate that cries wolf gets bypassed.
    """
    write(study / "scripts" / "callee.py", "class Thing:\n    pass\n")
    write(
        study / "scripts" / "entry.py",
        """\
        from callee import Thing

        def run():
            return Thing
        """,
    )
    _, unresolved = mod.closure(study / "scripts" / "entry.py", [study / "scripts"])
    assert mod.unreachable_first_party(unresolved, study) == {}


@pytest.mark.parametrize("installed", [True, False])
def test_an_installed_package_sharing_a_repo_file_name_is_not_stranded(study: Path, installed: bool) -> None:
    """MUTATION: refusing a third-party import because a repository file has its name.

    service-c has `service-c/generate/llama_cpp.py` and imports the installed
    `llama_cpp` package bare; the stranded check refused v3's submission on it
    (2026-10-17). Installed in the project's .venv, it is third-party; not
    installed, the refusal stands.
    """
    write(study / "src" / "pkg" / "llama_cpp.py", "import llama_cpp\n")
    write(study / "scripts" / "entry.py", "def run():\n    import llama_cpp\n    return llama_cpp\n")
    if installed:
        write(study / ".venv" / "lib" / "python3.13" / "site-packages" / "llama_cpp" / "__init__.py", "")
    _, unresolved = mod.closure(study / "scripts" / "entry.py", [study / "scripts"])
    stranded = mod.unreachable_first_party(unresolved, study)
    assert ("llama_cpp" in stranded) is not installed


def test_host_and_root_come_from_the_environment_then_the_local_file_never_a_tracked_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Mutation caught: a tracked default host or root silently returning (the box of whoever wrote it)."""
    local = tmp_path / "dgx.local.env"
    local.write_text("AUTOCAST_DGX_HOST=filehost\nAUTOCAST_DGX_ROOT=/file/root\n")
    monkeypatch.delenv("AUTOCAST_DGX_HOST", raising=False)
    monkeypatch.delenv("AUTOCAST_DGX_ROOT", raising=False)
    assert mod.local_default("AUTOCAST_DGX_HOST", local) == "filehost"
    monkeypatch.setenv("AUTOCAST_DGX_HOST", "envhost")  # the environment wins over the file
    assert mod.local_default("AUTOCAST_DGX_HOST", local) == "envhost"
    assert mod.local_default("AUTOCAST_DGX_ROOT", tmp_path / "absent.env") is None
    # dgx_submit.sh's own reader agrees with local_default on a hand-edited file: spaces, no final newline
    local.write_text("AUTOCAST_DGX_HOST = filehost\nAUTOCAST_DGX_ROOT= /file/root")
    script = (Path(mod.__file__).with_name("dgx_submit.sh")).read_text().splitlines()
    start = next(i for i, line in enumerate(script) if line.startswith("HERE="))
    stop = next(i for i, line in enumerate(script) if line.startswith("REMOTE_ROOT="))
    probe = tmp_path / "probe.sh"
    probe.write_text("set -euo pipefail\n" + "\n".join(script[start : stop + 1]) + '\necho "$HOST|$REMOTE_ROOT"\n')
    env = {k: v for k, v in os.environ.items() if not k.startswith("AUTOCAST_DGX_")}
    shell = subprocess.run(["bash", str(probe)], env=env, capture_output=True, text=True, check=True).stdout.strip()
    monkeypatch.delenv("AUTOCAST_DGX_HOST")
    python = f'{mod.local_default("AUTOCAST_DGX_HOST", local)}|{mod.local_default("AUTOCAST_DGX_ROOT", local)}'
    assert shell == python == "filehost|/file/root"
    monkeypatch.setattr(mod, "LOCAL_DEFAULTS", tmp_path / "absent.env")
    monkeypatch.setattr("sys.argv", ["assert_code_parity.py", "some_entry.py"])
    assert main() == CANNOT_RUN and "--host and --remote-root are required" in capsys.readouterr().err


def test_a_relative_root_on_this_machine_starts_at_home_as_it_does_over_ssh(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "sync").mkdir()
    (tmp_path / "sync" / "a.py").write_text("x")
    monkeypatch.setenv("HOME", str(tmp_path))
    assert mod.remote_digests("localhost", "sync", ["a.py"]) == {"a.py": mod.digest(tmp_path / "sync" / "a.py")}
