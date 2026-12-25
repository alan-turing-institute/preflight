"""The user-space install's files against what was proven by hand on gpu-node-1 (10 Dec 2026), and the site file's mode."""

from __future__ import annotations

import dataclasses
import re
import subprocess
import sys
from pathlib import Path

import pytest

import site_config

ROOT = Path(__file__).resolve().parents[2]
INSTALL = str(ROOT / "slurm" / "install")
if INSTALL not in sys.path:
    sys.path.append(INSTALL)
import layouts  # noqa: E402 - path set just above
import render  # noqa: E402
import user_mode  # noqa: E402

FIXTURES = Path(__file__).parent / "fixtures" / "user_mode"
REFERENCE = FIXTURES / "node_reference"
HOME = "/home/slurm-user"
ETC = f"{HOME}/slurm/etc"


@pytest.fixture(scope="module")
def site() -> site_config.Site:
    return site_config.load(FIXTURES / "site_gpu01.toml")


@pytest.fixture(scope="module")
def rendered(site) -> dict[str, render.FileSpec]:
    return user_mode.files(site)


def settings(text: str) -> dict[str, str]:
    """`Key=value` lines of a slurm settings file (comments dropped); the last of a repeated key wins."""
    return dict(re.findall(r"^(\w+)=(.*)$", "\n".join(ln for ln in text.splitlines() if not ln.startswith("#")), re.MULTILINE))


def lines(text: str) -> dict[str, list[str]]:
    """A unit file as {section.key: [values]}, empty values dropped."""
    out: dict[str, list[str]] = {}
    section = ""
    for line in text.splitlines():
        if line.startswith("["):
            section = line.strip("[]")
        elif "=" in line and not line.startswith("#"):
            key, _, value = line.partition("=")
            if value:
                out.setdefault(f"{section}.{key}", []).append(value)
    return out


def test_slurm_conf_keeps_every_setting_proven_on_the_node_and_differs_only_where_stated(rendered):
    got = settings(rendered[f"{ETC}/slurm.conf"].content)
    want = settings((REFERENCE / "etc/slurm.conf").read_text())
    # the proven file's own differences: the layer's policy (ReturnToService), the site's requeue delay beside the
    # proven AuthInfo, the node and partition lines (typed GPUs, the layer's partitions) compared below
    stated = {"ReturnToService": ("2", "1"), "AuthInfo": ("disable_sack", "disable_sack,cred_expire=60"),
              "TaskPlugin": ("task/none", "task/affinity")}  # binds a job to its cores; the node ran with none
    differing = {k for k in want if k in got and got[k] != want[k]}
    assert {k: (want[k], got[k]) for k in differing - {"NodeName", "PartitionName"}} == stated
    assert set(want) - set(got) == set()  # nothing the node ran with is missing
    node = dict(re.findall(r"(\w+)=(\S+)", f"NodeName={got['NodeName']}"))
    assert (node["CPUs"], node["RealMemory"], node["Gres"]) == ("96", "240000", "gpu:a100:4")  # the node's `Gres=gpu:4`, typed
    # with the layout file slurmd sees two sockets (the GPUs' cores and the rest), not the 96 one-core sockets of a build without hwloc
    assert (node["SocketsPerBoard"], node["CoresPerSocket"], node["ThreadsPerCore"]) == ("2", "48", "1")
    normal = re.search(r"^PartitionName=normal (.*)$", rendered[f"{ETC}/slurm.conf"].content, re.MULTILINE)[1]
    assert {"Nodes=gpu-node-1", "Default=YES", "MaxTime=INFINITE", "State=UP"} <= set(normal.split())


def test_the_other_settings_files_and_the_database_unit_equal_the_proven_ones(rendered):
    assert rendered[f"{ETC}/cgroup.conf"].content == (REFERENCE / "etc/cgroup.conf").read_text()
    gres = [ln for ln in rendered[f"{ETC}/gres.conf"].content.splitlines() if not ln.startswith("#")]
    # `File=/dev/nvidia[0-3]`, each card typed and bound to the socket of the GPUs' cores (slurm's core numbers: socket 0 is 0-47)
    assert gres == ["AutoDetect=off", *(f"NodeName=gpu-node-1 Name=gpu Type=a100 File=/dev/nvidia{i} Cores=0-47" for i in range(4))]
    dbd = settings(rendered[f"{ETC}/slurmdbd.conf"].content)
    ref = settings((REFERENCE / "etc/slurmdbd.conf").read_text())
    assert {k: v for k, v in dbd.items() if k != "StoragePass"} == {k: v for k, v in ref.items() if k != "StoragePass"}
    assert dbd["StoragePass"].startswith("<generated at apply")  # a render never holds the password
    assert (rendered[f"{ETC}/slurmdbd.conf"].mode, rendered[f"{ETC}/mariadb.env"].mode) == (0o600, 0o600)
    container = rendered[f"{HOME}/.config/containers/systemd/gpujobs-mariadb.container"].content
    assert container == (REFERENCE / "units/gpujobs-mariadb.container").read_text()


def test_units_equal_the_proven_ones_except_the_library_path_that_rpath_replaces(rendered):
    for name in ("sackd", "slurmdbd", "slurmctld", "slurmd"):
        got = lines(rendered[f"{HOME}/.config/systemd/user/{name}.service"].content)
        want = lines((REFERENCE / f"units/{name}.service").read_text())
        want["Service.Environment"] = [e for e in want["Service.Environment"] if not e.startswith("LD_LIBRARY_PATH=")]
        if name == "slurmd":  # the layout file the DGX's practice adds
            want["Service.Environment"] += [f"HWLOC_XMLFILE={ETC}/core_kinds.xml", "HWLOC_THISSYSTEM=1"]
        if name == "slurmctld":  # newer than the node's files: started before accounting answers it spoils the job history (24 December 2026)
            (wait,) = got.pop("Service.ExecStartPre")
            assert "/dev/tcp/localhost/16819)" in wait
        assert got == want, name
    slurmd = rendered[f"{HOME}/.config/systemd/user/slurmd.service"].content
    assert f"Environment=HWLOC_XMLFILE={ETC}/core_kinds.xml" in slurmd and "Environment=HWLOC_THISSYSTEM=1" in slurmd
    assert "HWLOC_XMLFILE" not in rendered[f"{HOME}/.config/systemd/user/slurmctld.service"].content  # only slurmd reads it
    assert rendered[f"{ETC}/core_kinds.xml"].content.count('type="Package"') == 2  # the GPUs' cores and the others, as the DGX's layout
    env = rendered[f"{HOME}/.bashrc.d/slurm.sh"].content
    ref = (REFERENCE / "shell_env_and_host.txt").read_text()
    for export in ("export PATH=/home/slurm-user/slurm/26.05.6/bin:$PATH", "export SLURM_SACK_SOCKET=/run/user/1009/slurm/sack.socket",
                   "export MANPATH=/home/slurm-user/slurm/26.05.6/share/man:${MANPATH:-}"):
        assert export in env and export in ref
    assert "LD_LIBRARY_PATH" not in env  # the build links its libraries by rpath (user_build.py)
    assert f"export GPUJOBS_SITE={ETC}/site.toml" in env  # where the tools find the site


def test_the_epilog_stops_the_jobs_podman_containers_as_the_dgx_epilog_stops_docker_ones(rendered):
    epilog = rendered[f"{ETC}/gpujobs_containers.sh"]
    assert epilog.mode == 0o755
    assert "docker=${DOCKER:-podman}" in epilog.content and "XDG_RUNTIME_DIR=/run/user/1009\nexport XDG_RUNTIME_DIR\n" in epilog.content
    assert "label=slurm-job=$job" in epilog.content  # the label gpu_container.py gives a job's containers
    root_comments = {"# the docker daemon, not": "# the docker runtime, not",  # the DGX script's comments, worded for the account
                     "# slurmd runs this as root.": "# slurmd runs this as slurm-user, the account that runs slurm."}
    expected = render.job_containers_epilog()
    for old, new in root_comments.items():
        expected = expected.replace(old, new)
    assert epilog.content.replace("podman", "docker").replace("XDG_RUNTIME_DIR=/run/user/1009\nexport XDG_RUNTIME_DIR\n", "") == expected  # nothing else differs
    assert "as root" not in epilog.content and "remove the podman containers of the job" in epilog.content
    conf = rendered[f"{ETC}/slurm.conf"].content  # and the slurm.conf comment that names the epilog says who runs it and what it removes
    assert "run as slurm-user on every node" in conf and "removes the job's podman containers" in conf and "as root" not in conf.split("Epilog=")[0].split("KillWait")[1]


def test_the_root_render_refuses_a_user_mode_site(site):
    with pytest.raises(ValueError, match="user_mode.files"):
        render.render(site, "slurm")


def test_site_mode_defaults_to_system_and_user_mode_changes_only_the_cgroup_default():
    raw = {"name": "n", "nodes": [{"name": "h", "cpus": 4, "real_memory_mb": 1000}]}
    root = site_config.parse(raw)
    assert (root.mode, root.constrain_devices) == (site_config.InstallMode.SYSTEM, True)
    user = site_config.parse({**raw, "mode": "user", "slurm": {"version": "26.05.6", "sha256": "0" * 64}})
    assert (user.mode, user.constrain_devices, user.user.ctld_port) == (site_config.InstallMode.USER, False, 16817)


@pytest.mark.parametrize("change, message", [
    ({"slurm": None}, "add a \\[slurm\\] table"),
    ({"user": {"ctld_port": 80}}, "below that needs root"),
    ({"user": {"ctld_port": 20000, "dbd_port": 20000}}, "must differ"),
    ({"user": {"container_runtime": "lxc"}}, "expected one of podman, docker"),
    ({"nodes": []}, "exactly one node"),
    ({"mode": "root"}, "expected one of system, user"),
])
def test_user_mode_site_file_errors_name_the_fix(change, message):
    raw = {"name": "n", "mode": "user", "slurm": {"version": "26.05.6", "sha256": "0" * 64},
           "nodes": [{"name": "h", "cpus": 4, "real_memory_mb": 1000}]}
    raw = {**raw, **change}
    with pytest.raises(site_config.SiteError, match=message):
        site_config.parse({k: v for k, v in raw.items() if v is not None})


def test_the_layout_follows_the_account_and_the_site_root():
    site = site_config.parse({"name": "n", "mode": "user", "slurm": {"version": "26.05.6", "sha256": "0" * 64},
                              "nodes": [{"name": "h", "cpus": 4, "real_memory_mb": 1000}],
                              "user": {"root": "/data/slurm", "shell_env_file": "/home/x/slurm.sh"}})
    layout = layouts.layout_for(site, layouts.Account("x", 4242, Path("/home/x")))
    assert (layout.prefix, layout.etc, layout.sack_socket, layout.shell_env_file) == (
        Path("/data/slurm/26.05.6"), Path("/data/slurm/etc"), Path("/run/user/4242/slurm/sack.socket"), Path("/home/x/slurm.sh"))
    assert layout.systemctl == ("systemctl", "--user") and layouts.layout_for(site_config.parse(
        {"name": "n", "nodes": [{"name": "h", "cpus": 4, "real_memory_mb": 1000}]})).systemctl == ("systemctl",)


GUIDES = ROOT / "slurm"
#: The check commands of the two guides that a reader runs on its own scripts or on the queue, exactly as the guides print them.
RULE3 = "grep -c -E '(podman|docker) run' YOUR_SCRIPT"
MINE = "squeue -h -o '%i %j' | awk -v p=\"$PROJECT:\" 'index($2,p)==1 {print $1}'"


def sh(command: str, stdin: str = "", **env: str) -> str:
    return subprocess.run(["bash", "-c", command], input=stdin, capture_output=True, text=True, env={"PATH": "/usr/bin:/bin", **env}, check=False).stdout.strip()


def test_the_guides_print_the_checks_and_counts_the_code_gives(site, tmp_path):
    use, install = (GUIDES / "USER_MODE_USE.md").read_text(), (GUIDES / "USER_MODE_INSTALL.md").read_text()
    assert RULE3 in use and MINE in use  # the guide says what the test runs
    script = tmp_path / "job.sh"
    script.write_text("python3 submit.py --gpus 2 -- python3 gpu_container.py -- -v /data:/data img python x.py\n")  # rule 7's --gpus is no container line
    assert sh(RULE3.replace("YOUR_SCRIPT", str(script))) == "0"
    for raw in ("podman run --rm --privileged img", "podman run --rm img python train.py",  # no helper: no slurm-job label
                "podman run --device=/dev/nvidia0 img x", "docker run --volume /dev:/dev img x"):
        script.write_text(raw + "\n")
        assert sh(RULE3.replace("YOUR_SCRIPT", str(script))) == "1", raw
    queue = "12 myproject:restart:demo\n13 other:resume:x\n14 myproject2:restart:y\n"  # one account submits everyone's jobs: the project says whose
    assert sh(MINE.replace("squeue -h -o '%i %j' |", "cat |"), queue, PROJECT="myproject") == "12"
    # `apply` prints as many files as `render` writes: 12, or 13 with the core layout file (not the 13 and 14 the guide once said)
    plain = dataclasses.replace(site, nodes=(dataclasses.replace(site.nodes[0], fast_cpus=""),))
    assert (len(user_mode.files(plain)), len(user_mode.files(site))) == (12, 13)
    assert "installed 12 file(s); units started" in install and "(13 files with `fast_cpus`" in install
    assert "rendered 12 file(s)" in install and "(13 with `fast_cpus`)" in install


def hwloc_cpus(cpuset: str) -> set[int]:
    """The CPUs of an hwloc text cpuset: comma-separated 32-bit hex words, most significant first (what hwloc parses)."""
    value = 0
    for word in cpuset.split(","):
        value = (value << 32) | int(word, 16)
    return {bit for bit in range(value.bit_length()) if value >> bit & 1}


def test_layout_file_names_every_cpu_beyond_the_64th_in_hwloc_words(site):
    """slurmd read a long single hex number as CPU 71 for each of CPUs 64-71 on the 96-CPU node (measured with `slurmd -C`), so every
    job was bound to one CPU; each core and PU must carry exactly its own CPU, and a small node's masks keep their short form."""
    node = dataclasses.replace(site.nodes[0], cpus=96, fast_cpus="0-23,48-71")
    xml = render.core_kinds_xml(node)
    pus = re.findall(r'<object type="PU" os_index="(\d+)" cpuset="([^"]+)"', xml)
    assert sorted(int(i) for i, _ in pus) == list(range(96))
    assert all(hwloc_cpus(cpuset) == {int(index)} for index, cpuset in pus)
    packages = re.findall(r'<object type="Package" os_index="(\d)" cpuset="([^"]+)"', xml)
    assert [hwloc_cpus(cpuset) for _, cpuset in packages] == [set(range(0, 24)) | set(range(48, 72)), set(range(24, 48)) | set(range(72, 96))]
    assert render._mask([0]) == "0x1" and render._mask([0, 4, 5]) == "0x31" and render._mask([32]) == "0x1,0x00000000"
