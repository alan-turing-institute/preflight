"""Item 0: the build's dependency inventory, its host checks, and the container build command list (no real build)."""

from __future__ import annotations

import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

import site_config

ROOT = Path(__file__).resolve().parents[2]
INSTALL = str(ROOT / "slurm" / "install")
if INSTALL not in sys.path:
    sys.path.append(INSTALL)
import build_deps  # noqa: E402 - path set just above
import layouts  # noqa: E402
import slurm_build  # noqa: E402
import user_build  # noqa: E402
import user_mode  # noqa: E402

SITE = site_config.load(Path(__file__).parent / "fixtures" / "user_mode" / "site_gpu01.toml")
LAYOUT = layouts.layout_for(SITE)
CONF = user_mode.conf_texts(SITE)
ALMA = 'ID="almalinux"\nVERSION_ID="9.8"\n'
ALL_PACKAGES = ["gcc", "make", "bzip2", "tar", "perl", "python3", "json-c-devel", "libjwt-devel", "mariadb-connector-c-devel",
                "http-parser-devel", "hwloc-devel", "numactl-devel", "lz4-devel"]
def done(stdout: str = "", returncode: int = 0, stderr: str = "") -> subprocess.CompletedProcess[str]:
    return subprocess.CompletedProcess([], returncode, stdout, stderr)


def command_of(script: str) -> list[str]:
    return user_build.container_command(SITE, LAYOUT, script)


def test_the_build_script_resolves_every_package_in_one_query_after_enabling_the_repositories():
    plan = user_build.plan_for(SITE, CONF, "almalinux9")
    script = user_build.build_script(LAYOUT, plan, jobs=32)
    query = [ln for ln in script.splitlines() if "repoquery" in ln]
    assert len(query) == 1 and query[0].endswith("$wanted | sort -u)") and "for " not in query[0]  # one query for the whole list
    assert script.count("dnf -y -q install $wanted") == 1  # and one install
    for package in ALL_PACKAGES:
        assert f"{package}" in script.split("found=")[0], package  # every package is in the list the query checks
    order = [script.index(s) for s in ("install epel-release dnf-plugins-core", "--set-enabled crb", "repoquery",
                                       "dnf -y -q install $wanted", "./configure", "config.h", "make -j32", "make install", "cp -L")]
    assert order == sorted(order)
    assert "tar xjf slurm-26.05.6.tar.bz2 --no-same-owner" in script
    configure = next(ln for ln in script.splitlines() if ln.startswith("if ! ./configure"))
    assert 'libdir="/usr/lib64"' in script and "dnf config-manager --set-enabled crb" in script
    for flag in ("--prefix=/home/slurm-user/slurm/26.05.6", "--sysconfdir=/home/slurm-user/slurm/etc", "--without-munge",
                 "--with-json", "--with-jwt", "--with-mysql_config=/usr/bin", "--with-libhttp-parser", "--with-hwloc", "--with-lz4",
                 "LDFLAGS=-Wl,-rpath,/home/slurm-user/slurm/deps"):
        assert flag in configure
    assert all(macro in script for macro in ("HAVE_JSON", "HAVE_JWT", "HAVE_MYSQL", "HAVE_HTTP_PARSER", "HAVE_HWLOC", "HAVE_NUMA", "HAVE_LZ4"))
    assert "'libjwt.so.[0-9]*'" in script and "libmariadb.so.3" in script and "'libjson-c.so.[0-9]*'" in script  # bundled, quoted globs
    assert "-v" in command_of(script) and ":z" in " ".join(user_build.container_command(SITE, LAYOUT, script)) and ":Z" not in " ".join(
        user_build.container_command(SITE, LAYOUT, script))  # a shared label: a private one hid slurm from every other container
    command = user_build.container_command(SITE, LAYOUT, "true")
    assert command[:7] == ["podman", "run", "--rm", "--label", "lifecycle=ephemeral", "--name", "slurm-build"]
    assert command[-4:] == ["docker.io/library/almalinux:9", "bash", "-c", "true"]
    # only what the build writes is mounted: never the secrets (etc/), the database (mariadb/) or the accounting state
    mounted = [command[i + 1] for i, arg in enumerate(command) if arg == "-v"]
    root = str(LAYOUT.root)
    assert mounted == [f"{folder}:{folder}:z" for folder in (LAYOUT.src, LAYOUT.prefix, LAYOUT.deps, LAYOUT.log)]
    assert not any(m.startswith((f"{root}:", f"{root}/etc", f"{root}/mariadb", f"{root}/state")) for m in mounted)


def test_missing_packages_configure_gaps_and_bundle_gaps_each_arrive_together():
    plan = user_build.plan_for(SITE, CONF, "almalinux9")
    out = user_build._container_problems(done("MISSING-PACKAGES: libjwt-devel json-c-devel http-parser-devel\n", 3), plan, LAYOUT.log)
    assert len(out) == 1 and all(p in out[0] for p in ("libjwt-devel", "json-c-devel", "http-parser-devel"))
    out = user_build._container_problems(done("CONFIGURE-MISSING: HAVE_JWT HAVE_HTTP_PARSER\nBUNDLE-MISSING: libjwt.so.[0-9]* libmariadb.so.3\n", 4), plan, LAYOUT.log)
    assert out[0].startswith("configure found no library for: HAVE_JWT HAVE_HTTP_PARSER")
    assert out[1].startswith("the build container has no library file named libjwt.so.[0-9]* libmariadb.so.3 in the container's library folder")
    out = user_build._container_problems(done("", 2, "make: *** [all] Error 2"), plan, LAYOUT.log)  # a compile failure names its log
    assert len(out) == 1 and f"{LAYOUT.log}/make.log" in out[0] and "exited 2" in out[0]


def fake_build(tmp_path, *, tarball_sha: str | None = None, container: subprocess.CompletedProcess | None = None, ldd: str = ""):
    """A user-mode build with every outside effect replaced; returns (site, layout, calls, kwargs for `build`)."""
    site = site_config.parse({**tomllib.loads((Path(__file__).parent / "fixtures/user_mode/site_gpu01.toml").read_text()),
                              "user": {"account": "slurm-user", "uid": 1009, "home": str(tmp_path / "home")}})
    layout = layouts.layout_for(site)
    calls: list[list[str]] = []

    def run(argv):
        calls.append(argv)
        if argv[-2:] == ["cat", "/etc/os-release"]:
            return done(ALMA)
        if argv[0] == "podman":
            for rel in (*build_deps.DAEMONS, *build_deps.CLIENTS):
                (layout.prefix / rel).parent.mkdir(parents=True, exist_ok=True)
                (layout.prefix / rel).write_text("")
            (layout.prefix / build_deps.PLUGIN_DIR).mkdir(parents=True, exist_ok=True)
            for name in build_deps.required_plugin_files(*user_mode.conf_texts(site)):
                (layout.prefix / build_deps.PLUGIN_DIR / name).write_text("")
            return container or done("BUILD-OK\n")
        return done(ldd)

    def download(url, dest):
        dest.write_bytes(b"tarball")

    return site, layout, calls, run, download


def test_a_finished_build_is_cached_by_release_os_and_packages_and_the_host_is_checked_every_time(tmp_path, monkeypatch):
    site, layout, calls, run, download = fake_build(tmp_path)
    digest = slurm_build._sha256
    monkeypatch.setattr(slurm_build, "_sha256", lambda path: site.slurm_build[1])
    conf = user_mode.conf_texts(site)[:2]
    assert user_build.build(site, layout, conf, run, jobs=4, download=download)
    assert sum(c[0] == "podman" and c[1] == "run" and "bash" in c for c in calls) == 1
    calls.clear()
    user_build.build(site, layout, conf, run, jobs=4, download=download)
    assert not any("bash" in c for c in calls) and any(c[0] == "ldd" for c in calls)  # no second build, the host check again
    assert digest  # the real hash function is untouched outside this test
    other = site_config.parse({**tomllib.loads((Path(__file__).parent / "fixtures/user_mode/site_gpu01.toml").read_text()),
                               "user": {"account": "slurm-user", "uid": 1009, "home": str(tmp_path / "home"), "bundle_libraries": ["libextra.so.1"]}})
    calls.clear()
    user_build.build(other, layout, conf, run, jobs=4, download=download)
    assert any("bash" in c for c in calls)  # a different bundle is a different build


def test_a_wrong_tarball_digest_and_an_unverified_os_stop_before_any_build(tmp_path):
    site, layout, calls, run, download = fake_build(tmp_path)
    with pytest.raises(user_build.UserBuildRefused, match="has sha256"):
        user_build.build(site, layout, user_mode.conf_texts(site)[:2], run, jobs=4, download=download)
    assert not any("bash" in c for c in calls)
    calls.clear()
    with pytest.raises(user_build.UserBuildRefused, match="fedora45"):
        user_build.build(site, layout, user_mode.conf_texts(site)[:2], lambda argv: done('ID="fedora"\nVERSION_ID="45"\n'), jobs=4, download=download)
