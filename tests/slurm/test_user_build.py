"""Item 0: the build's dependency inventory, its host checks, and the container build command list (no real build)."""

from __future__ import annotations

import re
import shutil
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
UBUNTU_PACKAGES = ["gcc", "make", "bzip2", "tar", "perl", "python3", "pkg-config", "libjson-c-dev", "libjwt-dev", "libmariadb-dev",
                   "libhttp-parser-dev", "libhwloc-dev", "libnuma-dev", "liblz4-dev"]


def done(stdout: str = "", returncode: int = 0, stderr: str = "") -> subprocess.CompletedProcess[str]:
    return subprocess.CompletedProcess([], returncode, stdout, stderr)


def test_the_settings_name_the_plugins_and_the_plugins_name_every_package():
    # auth/slurm brings serializer/json; cred/slurm is the auth/slurm file; task/none, mpi none and a disabled cgroup load nothing
    assert build_deps.named_plugins(*CONF) == sorted([
        "accounting_storage_mysql.so", "accounting_storage_slurmdbd.so", "auth_slurm.so", "gres_gpu.so", "jobacct_gather_linux.so",
        "jobcomp_filetxt.so", "preempt_partition_prio.so", "priority_basic.so", "proctrack_linuxproc.so", "sched_backfill.so",
        "select_cons_tres.so", "serializer_json.so", "task_affinity.so"])
    assert build_deps.http_listener_wanted(*CONF) and build_deps.HTTP_PLUGIN in build_deps.required_plugin_files(*CONF)
    wanted = build_deps.packages(build_deps.needed(*CONF), build_deps.ALMALINUX9)
    assert sorted(wanted) == sorted(ALL_PACKAGES)  # the hand build's list, plus the HTTP parser, hwloc and numa it lacked
    assert sorted(build_deps.packages(build_deps.needed(*CONF), build_deps.UBUNTU24)) == sorted(UBUNTU_PACKAGES)
    assert build_deps.bundle_patterns(build_deps.needed(*CONF), ["libextra.so.1"]) == [
        "libjson-c.so.[0-9]*", "libjwt.so.[0-9]*", "libmariadb.so.3", "libhttp_parser.so.[0-9]*", "libhwloc.so.[0-9]*", "libnuma.so.1",
        "libextra.so.1"]
    # a site that turns the HTTP listener off needs no parser; one that asks for no accounting needs no database client
    quiet = CONF[0] + "CommunicationParameters=disable_http\n"
    assert "http-parser-devel" not in build_deps.packages(build_deps.needed(quiet, CONF[1]), build_deps.ALMALINUX9)
    assert "mariadb-connector-c-devel" not in build_deps.packages(build_deps.needed(CONF[0].replace(
        "accounting_storage/slurmdbd", "accounting_storage/none")), build_deps.ALMALINUX9)


def test_an_os_without_a_verified_package_index_is_refused_naming_what_was_verified():
    assert build_deps.os_key('ID="rocky"\nVERSION_ID="9.4"\n') == "rocky9"
    assert build_deps.os_key('ID=ubuntu\nVERSION_ID="24.04"\n') == build_deps.UBUNTU24 and build_deps.os_key(ALMA) == build_deps.ALMALINUX9
    for dep in build_deps.DEPENDENCIES:  # every dependency has its packages for every verified family
        assert set(dep.packages) == set(build_deps.VERIFIED_OS), dep.key
    with pytest.raises(build_deps.UnsupportedOs, match="rocky9.*almalinux9"):
        build_deps.packages(build_deps.needed(*CONF), "rocky9")


def command_of(script: str) -> list[str]:
    return user_build.container_command(SITE, LAYOUT, script)


def test_the_ubuntu_build_script_asks_apt_once_and_finds_its_library_folder_itself():
    plan = user_build.plan_for(SITE, CONF, build_deps.UBUNTU24)
    script = user_build.build_script(LAYOUT, plan, jobs=8)
    assert sorted(plan.packages) == sorted(UBUNTU_PACKAGES)
    assert 'libdir="/usr/lib/$(gcc -print-multiarch)"' in script and "apt-get update" in script and "dnf" not in script
    assert [ln for ln in script.splitlines() if "apt-cache" in ln] == ["found=$(apt-cache pkgnames | sort -u)"]
    assert script.count("apt-get install -y -qq --no-install-recommends $wanted") == 1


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


def test_the_host_check_lists_every_missing_plugin_and_every_missing_library_together(tmp_path):
    prefix = tmp_path / "slurm" / "26.05.6"
    plugins = build_deps.required_plugin_files(*CONF)
    for rel in (*build_deps.DAEMONS, *build_deps.CLIENTS):
        (prefix / rel).parent.mkdir(parents=True, exist_ok=True)
        (prefix / rel).write_text("")
    (prefix / build_deps.PLUGIN_DIR).mkdir(parents=True)
    for name in plugins:
        if name not in ("auth_slurm.so", "http_parser_libhttp_parser.so"):
            (prefix / build_deps.PLUGIN_DIR / name).write_text("")  # these two were never built
    needs = {"sbin/slurmdbd": "\tlibmariadb.so.3 => not found\n", "bin/sbatch": "\tlibjwt.so.1 => not found\n\tlibc.so.6 => /lib/libc.so.6 (0x1)\n",
             "lib/slurm/accounting_storage_mysql.so": "\tlibmariadb.so.3 => not found\n"}

    needs["sbin/slurmctld"] = "\tnot a dynamic executable\n"  # ldd could not read it: a failure, not a clean bill
    needs["bin/squeue"] = "ldd: /x/squeue: Permission denied\n"

    def ldd(path: Path) -> tuple[int, str]:
        text = needs.get(str(path.relative_to(prefix)), "")
        return (1 if "Permission" in text or "not a dynamic" in text else 0), text

    built = build_deps.build_problems(prefix, plugins, Path.exists)
    host = build_deps.host_problems(prefix, plugins, ldd, Path.exists)
    assert [p.split(" was not built")[0].rsplit("/", 1)[-1] for p in built] == ["auth_slurm.so", "http_parser_libhttp_parser.so"]
    assert "configure found no library for it: libjwt" in built[0]
    assert [h.split(" needs ")[1].split(",")[0] for h in host if " needs " in h] == ["libmariadb.so.3", "libjwt.so.1", "libmariadb.so.3"]
    assert sorted(Path(h.split(" could not")[0]).name for h in host if "could not be inspected" in h) == ["slurmctld", "squeue"]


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


def run_script(tmp_path, *, repo_has: list[str], configure_defines: list[str], libs: list[str],
               os_key: str = "almalinux9") -> subprocess.CompletedProcess[str]:
    """The real build script under bash, with the package manager, `tar`, `make` and slurm's `configure` replaced by stubs.
    The PATH holds only the plain tools the script needs, so a compiler exists only once the stubbed install provides one."""
    site = site_config.parse({**tomllib.loads((Path(__file__).parent / "fixtures/user_mode/site_gpu01.toml").read_text()),
                              "user": {"account": "slurm-user", "uid": 1009, "home": str(tmp_path / "home"), "root": str(tmp_path / "root")}})
    layout = layouts.layout_for(site)
    plan = user_build.plan_for(site, user_mode.conf_texts(site), os_key)
    bin_dir = tmp_path / "bin"
    lib_dir = tmp_path / "usr" / ("lib/x86_64-linux-gnu" if os_key == "ubuntu24" else "lib64")  # where the stubbed system keeps libraries
    for folder in (layout.src, layout.deps, layout.log, lib_dir, bin_dir):
        folder.mkdir(parents=True, exist_ok=True)
    for tool in ("sort", "grep", "rm", "cp", "tail", "cat", "mkdir", "chmod"):
        (bin_dir / tool).symlink_to(shutil.which(tool))
    for lib in libs:
        (lib_dir / lib).write_text("")
    gcc = "#!/bin/sh\necho x86_64-linux-gnu\n"
    stubs = {
        "dnf": f'#!/bin/sh\nif [ "$2" = "repoquery" ] || [ "$3" = "repoquery" ]; then printf "%s\\n" {" ".join(repo_has)}; fi\nexit 0\n',
        "apt-get": f"#!/bin/sh\nif [ \"$1\" = install ]; then printf '%s' '{gcc}' > {bin_dir}/gcc; chmod +x {bin_dir}/gcc; fi\nexit 0\n",
        "apt-cache": f'#!/bin/sh\nprintf "%s\\n" {" ".join(repo_has)}\n',
        "tar": "#!/bin/sh\nmkdir -p slurm-26.05.6\ncat > slurm-26.05.6/configure <<'EOS'\n#!/bin/sh\n"
               + "".join(f'echo "#define {d} 1" >> config.h\n' for d in configure_defines)
               + 'echo "configure: WARNING: unable to locate a library"\n: > config.h.touch\nEOS\nchmod +x slurm-26.05.6/configure\n',
        "make": "#!/bin/sh\nexit 0\n",
    }
    for name, text in stubs.items():
        (bin_dir / name).write_text(text)
        (bin_dir / name).chmod(0o755)
    script = user_build.build_script(layout, plan, jobs=2)
    # point the family's library folder into the scratch tree, keeping its own expression (Ubuntu: `$(gcc -print-multiarch)`)
    script = script.replace('libdir="/usr/', f'libdir="{tmp_path}/usr/')
    return subprocess.run([shutil.which("bash"), "-c", script], cwd=layout.src, capture_output=True, text=True, check=False,
                          env={"PATH": str(bin_dir)})


def test_the_build_script_under_bash_lists_every_missing_package_every_configure_gap_and_every_bundle_gap(tmp_path):
    plan_packages = user_build.plan_for(SITE, CONF, "almalinux9").packages
    short = run_script(tmp_path / "a", repo_has=[p for p in plan_packages if p not in ("libjwt-devel", "http-parser-devel", "json-c-devel")],
                       configure_defines=[], libs=[])
    lacking = " ".join(p for p in plan_packages if p in ("json-c-devel", "libjwt-devel", "http-parser-devel"))  # in the plan's order
    assert short.returncode == 3 and short.stdout.strip() == f"MISSING-PACKAGES: {lacking}"
    gap = run_script(tmp_path / "b", repo_has=list(plan_packages), configure_defines=["HAVE_JSON", "HAVE_LZ4"], libs=["libmariadb.so.3"])
    assert gap.returncode == 4 and "CONFIGURE-MISSING: HAVE_JWT HAVE_MYSQL HAVE_HTTP_PARSER HAVE_HWLOC HAVE_NUMA" in gap.stdout and "WARNING" in gap.stdout
    every = ["HAVE_JSON", "HAVE_JWT", "HAVE_MYSQL", "HAVE_HTTP_PARSER", "HAVE_HWLOC", "HAVE_NUMA", "HAVE_LZ4"]
    bundle = run_script(tmp_path / "c", repo_has=list(plan_packages), configure_defines=every, libs=["libmariadb.so.3"])
    assert bundle.returncode == 5 and bundle.stdout.strip().endswith(
        "BUNDLE-MISSING: libjson-c.so.[0-9]* libjwt.so.[0-9]* libhttp_parser.so.[0-9]* libhwloc.so.[0-9]* libnuma.so.1")
    ok = run_script(tmp_path / "d", repo_has=list(plan_packages), configure_defines=every,
                    libs=["libmariadb.so.3", "libjwt.so.1", "libhttp_parser.so.2", "libjson-c.so.5", "libhwloc.so.15", "libnuma.so.1"])
    assert ok.returncode == 0 and ok.stdout.strip().endswith("BUILD-OK"), ok.stdout + ok.stderr


def test_the_ubuntu_build_script_runs_under_bash_on_an_image_with_no_compiler_until_its_install(tmp_path):
    """A fresh ubuntu:24.04 has no gcc: the library folder is read after the install brings it, not before (exit 127 under set -e)."""
    plan = user_build.plan_for(SITE, CONF, build_deps.UBUNTU24)
    every = ["HAVE_JSON", "HAVE_JWT", "HAVE_MYSQL", "HAVE_HTTP_PARSER", "HAVE_HWLOC", "HAVE_NUMA", "HAVE_LZ4"]
    libs = ["libmariadb.so.3", "libjwt.so.1", "libhttp_parser.so.2", "libjson-c.so.5", "libhwloc.so.15", "libnuma.so.1"]
    ran = run_script(tmp_path, repo_has=list(plan.packages), configure_defines=every, libs=libs, os_key=build_deps.UBUNTU24)
    assert ran.returncode == 0 and ran.stdout.strip().endswith("BUILD-OK"), ran.stdout + ran.stderr
