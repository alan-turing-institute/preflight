"""site_config.py: the shipped site files load, defaults hold, typos and a missing file are refused."""

from __future__ import annotations

import grp
import os
import pwd
import re
import subprocess
import sys
from datetime import date
from pathlib import Path
from types import SimpleNamespace

import pytest
import site_config as gpujobs_site
from conftest import SLURM

ROOT = Path(__file__).resolve().parents[2]


MINIMAL = """
name = "x"
[[nodes]]
name = "n"
cpus = 2
real_memory_mb = 1000
"""
SHA = "ab" * 32
GPU = "[[nodes.gpus]]\nindex = 0\nuuid = 'u'\ndevice = 'd'\ntype = 't'\n"
EIGHT_CORES = MINIMAL.replace("cpus = 2", "cpus = 8")
SHARING_NODE = EIGHT_CORES + "cores_per_gpu = 6\n" + GPU  # a node holding 6 cores for its one card


def write(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "site.toml"
    path.write_text(text)
    return path


LOCAL_SITE_FILES = sorted((ROOT / "machine" / "slurm").glob("site*.toml"))  # this machine's own, untracked


@pytest.mark.skipif(not LOCAL_SITE_FILES, reason="no machine-local site files in this checkout")
@pytest.mark.parametrize("path", LOCAL_SITE_FILES, ids=lambda p: p.name)
def test_each_local_site_file_still_loads(path: Path) -> None:
    """The machine's real site files are git-ignored now; a typo in one must still fail here, not at install."""
    assert gpujobs_site.load(path).nodes


def test_the_idle_alternative_defaults_to_none_and_names_a_remote_that_takes_jobs(tmp_path: Path) -> None:
    plain = gpujobs_site.load(write(tmp_path, MINIMAL + "[remote.t]\nhost = 'h'\nroot = 'r'\n"))
    assert (plain.idle_alternative, plain.remotes["t"].status_timeout_s) == ("", 30.0)
    named = gpujobs_site.load(write(tmp_path, "idle_alternative = 't'\n" + MINIMAL
                                    + "[remote.t]\nhost = 'h'\nroot = 'r'\nstatus_timeout_s = 5\n"))
    assert (named.idle_alternative, named.remotes["t"].status_timeout_s) == ("t", 5.0)


def test_the_pause_rule_and_priority_users_default_off_and_are_read(tmp_path: Path) -> None:
    plain = gpujobs_site.load(write(tmp_path, MINIMAL))
    assert (plain.pause_lower_levels, plain.priority_users) == (False, {})
    both = gpujobs_site.load(write(tmp_path, "pause_lower_levels = true\n" + MINIMAL
                                   + PART_TIME + "address = 'a'\n[priority_users]\nalice = 'normal'\n_svc = 'high'\n'J.Smith' = 'normal'\n"))
    assert both.pause_lower_levels and both.priority_users == {"alice": "normal", "_svc": "high", "J.Smith": "normal"}  # a part-time node is not a full one


RULE = "[[refuse_jobs]]\nprojects = ['p']\npattern = 'demo'\nmessage = 'ask first'\n"


def test_refuse_jobs_defaults_to_none_and_is_read(tmp_path: Path) -> None:
    assert gpujobs_site.load(write(tmp_path, MINIMAL)).refuse_jobs == ()
    plain, excused = gpujobs_site.load(write(tmp_path, MINIMAL + RULE + RULE + "allow = 'ticket'\n")).refuse_jobs
    assert (plain.projects, plain.message, plain.allow) == ({"p"}, "ask first", None)
    assert plain.pattern.search("A DEMO") and excused.allow.search("Ticket 3")


HINT = "[gpu_check_hint]\npattern = 'settings require'\nmessage = 'does it load a model?'\n"


def test_gpu_check_hint_defaults_to_none_and_is_read(tmp_path: Path) -> None:
    assert gpujobs_site.load(write(tmp_path, MINIMAL)).gpu_check_hint is None
    hint = gpujobs_site.load(write(tmp_path, MINIMAL + HINT)).gpu_check_hint
    assert hint.message == "does it load a model?" and hint.pattern.search("tool Settings Require --model m")
    for broken in (HINT.replace("'settings require'", "''"), HINT.replace("'does it load a model?'", "' '"), HINT + "extra = 1\n"):
        with pytest.raises(gpujobs_site.SiteError, match="gpu_check_hint"):
            gpujobs_site.load(write(tmp_path, MINIMAL + broken))


OUTSIDE = "[outside.c]\nkind = 'colab'\nrepos_refused = []\n"
T4 = "[[outside.c.accelerators]]\nname = 'T4'\nruns = 'cuda'\ncores = 2\nram_gb = 12\n"
RATE = "rate = 1.32\n"


def test_outside_machines_default_to_none_and_are_read(tmp_path: Path) -> None:
    assert gpujobs_site.load(write(tmp_path, MINIMAL)).outside == {}
    found = gpujobs_site.load(write(tmp_path, MINIMAL + OUTSIDE + "max_open = 2\nrenews_day = 31\nlapses_on = 2027-02-28\ntitle = 'Team account'\n" + T4 + RATE)).outside["c"]
    assert (found.renews_day, found.lapses_on, found.access.title) == (31, date(2027, 2, 28), "Team account")
    assert (found.kind, found.max_open, found.spend_required) == (gpujobs_site.OutsideKind.COLAB, 2, True)
    assert found.accelerator("T4") == gpujobs_site.Accelerator("T4", gpujobs_site.Runs.CUDA, 2, 12.0, rate=1.32)
    assert found.accelerator("A100") is None
    free = gpujobs_site.load(write(tmp_path, MINIMAL + OUTSIDE + "spend_required = false\n" + T4)).outside["c"]
    assert free.accelerator("T4").rate == 0


CLUSTER = "[outside.c]\nkind = 'cluster'\nrepos_refused = []\n"
TABLE = "[outside.c.cluster]\nhost = 'h'\nroot = '/big'\n"


def test_a_cluster_somebody_else_runs_is_read_with_what_goes_without_saying(tmp_path: Path) -> None:
    free = gpujobs_site.load(write(tmp_path, MINIMAL + CLUSTER + T4 + "options = ['--partition=x']\n" + TABLE)).outside["c"]
    assert (free.spend_required, free.max_open, free.poll_every_s, free.accelerators[0].options) == (False, 10, 120, ("--partition=x",))
    assert (free.cluster.login.host, free.cluster.login.root, free.cluster.login.auth_expired_text) == ("h", "/big", "Permission denied")
    budget = "budget = 5\nsince = 2027-01-31\n"
    paid = gpujobs_site.load(write(tmp_path, MINIMAL + CLUSTER + "max_open = 3\n" + T4 + RATE + TABLE + budget)).outside["c"]
    assert paid.spend_required and paid.max_open == 3 and (paid.cluster.budget, str(paid.cluster.since)) == (5.0, "2027-01-31")
    assert gpujobs_site.load(write(tmp_path, MINIMAL + OUTSIDE + T4 + RATE)).outside["c"].max_open == 1


@pytest.mark.parametrize(("text", "said"), [
    (CLUSTER + T4, "needs it"),
    (OUTSIDE + T4 + RATE + TABLE, "goes with kind"),
    (CLUSTER + T4 + TABLE.replace("/big", "big"), "absolute folder"),
    (CLUSTER + T4 + RATE + TABLE + "budget = 5\n", "needs since"),
    (CLUSTER + T4 + TABLE + "budget = 5\nsince = 2027-01-31\n", "without a rate"),
    (CLUSTER + "poll_every_s = 30\n" + T4 + TABLE, "at least 60"),
    (CLUSTER + T4 + "check = 'true'\n" + TABLE, "check does not go"),
    (OUTSIDE + T4 + RATE + "options = ['--x']\n", "options are words"),
])
def test_a_clusters_table_with_a_mistake_is_refused(tmp_path: Path, text: str, said: str) -> None:
    with pytest.raises(gpujobs_site.SiteError, match=said):
        gpujobs_site.load(write(tmp_path, MINIMAL + text))


def test_fixture_site_file_loads(tmp_path: Path) -> None:
    site = gpujobs_site.load(ROOT / "tests/slurm/fixtures/site.toml")
    assert (site.name, site.cluster_name, site.account) == ("gpu-node-1", "spark", "local") and site.unified_memory and site.hostguard and site.dgx_gate
    gpu = site.nodes[0].gpus[0]
    assert (site.nodes[0].real_memory_mb, gpu.device, gpu.type) == (100000, "/dev/nvidia0", "gb10")
    assert set(site.lease.services) == {"service-a", "service-b", "service-c-app"}
    assert site.service == gpujobs_site.Service(4, "gpujobs-service")
    assert site.remotes == {"turing": gpujobs_site.Remote("site-b", "gpujobs-sync", data_root="/data/site/user1/datasets")}
    fetch_only = gpujobs_site.load(write(tmp_path, MINIMAL + "[remote.t]\nhost = 'h'\nroot = 'r'\nsubmit_command = ''\n"
                                         "fetch_exclude = ['snapshot-*.ckpt']\nfetch_retry_s = [5]\n")).remotes["t"]
    assert (fetch_only.submit_command, fetch_only.fetch_exclude, fetch_only.fetch_retry_s) == ("", ("snapshot-*.ckpt",), (5,))
    fedora = site.part_time_nodes[0]  # what a job may ask of it: 16 abstract cores less keep_cpus "8-15"; 12 GB of 31.5
    assert (fedora.cores_lent, fedora.jobs_mb, fedora.default_jobs) == (8, 11444, True)
    assert site.lease.lease_dir == Path("/home/user1/.local/state/gpu-lease")
    assert (site.metrics.mode, site.metrics.grafana_port) == (gpujobs_site.MetricsMode.LOCAL, 3001)
    assert site.metrics.allow_from == ("100.64.0.0/10", "fd7a:115c:a1e0::/48", "192.0.2.8/32")  # Tailscale + NAS Caddy
    assert site.metrics.grafana_url == "https://jobs-grafana.home.example.com"
    assert (site.portal.mode, site.portal.auth) == (gpujobs_site.PortalMode.INSTALL, gpujobs_site.AuthMode.PROXY)
    assert site.portal.server_name == "jobs.home.example.com"  # a *.home name, like every service
    assert site.portal.auth_settings == {"user": "user1", "key_file": "/etc/gpujobs/portal/proxy_key"}  # no login
    assert site.portal.allow_from == ("192.0.2.8/32",)  # only the NAS Caddy
    assert site.portal.tls_cert is None and site.notify_command == ()


PART_TIME = "[[nodes]]\nname = 'p'\ncpus = 4\nreal_memory_mb = 8000\npart_time = true\n"


def test_example_loads_and_minimal_file_gets_every_default(tmp_path: Path) -> None:
    example = gpujobs_site.load(ROOT / "slurm/site.example.toml")
    assert example.nodes[0].gpus[0].index == 0 and example.lease is not None
    site = gpujobs_site.load(write(tmp_path, MINIMAL))
    assert (site.state_dir, site.install_dir, site.admin_group) == (
        Path("/var/lib/gpujobs"),
        Path("/opt/gpujobs"),
        "gpujobs-admin",
    )
    assert site.lease is None and not site.hostguard and not site.dgx_gate
    assert site.metrics.mode is gpujobs_site.MetricsMode.OFF and site.portal.mode is gpujobs_site.PortalMode.OFF
    assert site.metrics.allow_from == ()
    assert site.nodes[0].gpus == ()
    assert site.cluster_name == site.name and site.account == "gpujobs"  # defaults
    assert site.constrain_devices  # default: jobs are confined to their GPUs
    assert (site.shared_state, site.node_python) == (False, "/usr/bin/python3")  # part-time job state is copied back
    shared = gpujobs_site.load(write(tmp_path, 'shared_state = true\nnode_python = "/opt/py/bin/python"\n' + MINIMAL))
    assert (shared.shared_state, shared.node_python) == (True, "/opt/py/bin/python")
    assert site.service is None  # no [service] table: no service partition
    service = gpujobs_site.load(write(tmp_path, MINIMAL + "[service]\ncores = 2\n")).service
    assert service == gpujobs_site.Service(2, "gpujobs-service")  # no cores held for GPUs: up to the node's cores
    assert site.slurm_build is None and gpujobs_site.load(write(tmp_path, MINIMAL + "[slurm]\n")).slurm_build is None
    built = gpujobs_site.load(write(tmp_path, MINIMAL + f"[slurm]\nversion = '26.05.5'\nsha256 = '{SHA}'\n"))
    assert built.slurm_build == ("26.05.5", SHA) and built.slurm_steps == ()
    stepped = gpujobs_site.load(write(tmp_path, MINIMAL + f"[slurm]\nversion = '26.05.5'\nsha256 = '{SHA}'\nsteps = ['25.05.9:{SHA}']\n"))
    assert stepped.slurm_steps == (("25.05.9", SHA),)
    # the release tool's pin: only the [slurm] table changes, a multi-line steps goes, an absent table is appended
    other, text = "cd" * 32, MINIMAL + f"[slurm]\nversion = '26.05.5'\nsha256 = '{SHA}'\nsteps = [\n  '25.05.9:{SHA}',\n]\n[metrics]\n"
    pinned = gpujobs_site.with_slurm_pin(text, "26.11.1", other)
    assert pinned.startswith(MINIMAL + "[slurm]\n") and pinned.endswith("[metrics]\n") and "25.05.9" not in pinned
    again = gpujobs_site.load(write(tmp_path, pinned))
    assert (again.slurm_build, again.slurm_steps) == (("26.11.1", other), ())
    appended = gpujobs_site.load(write(tmp_path, gpujobs_site.with_slurm_pin(MINIMAL.rstrip("\n"), "26.11.1", other, [("26.05.5", SHA)])))
    assert (appended.slurm_build, appended.slurm_steps) == (("26.11.1", other), (("26.05.5", SHA),))
    assert site.slurm_release is None  # no [slurm_release]: no release watch
    watch = gpujobs_site.load(write(tmp_path, MINIMAL + "[slurm_release]\ncheckout = '/c'\nrecords = '/r'\ntest_user = 'u'\n"))
    assert watch.slurm_release == gpujobs_site.SlurmRelease(gpujobs_site.Follow.SERIES, "/c", "/r", "u", "gpujobs")
    # part-time nodes: their own limits, and the health check only when its table is there
    mixed = gpujobs_site.load(write(tmp_path, MINIMAL + PART_TIME + "address = 'a'\njobs_memory_gb = 5\nkeep_cpus = '0,2-3'\n"
                                   "[health_check]\n"))
    full, part = mixed.nodes
    assert (mixed.full_nodes, mixed.part_time_nodes) == ((full,), (part,)) and mixed.health_check == gpujobs_site.HealthCheck(30)
    assert (full.close_below_mb, full.push_back_below_mb, part.close_below_mb, part.push_back_below_mb) == (16000, 10000, 6000, 2000)
    assert (part.mem_spec_limit_mb, full.mem_spec_limit_mb, part.mains_only) == (8000 - 4768, None, None)  # 5 decimal GB is 4768 of slurm's 2^20-byte MB
    assert site.health_check is None
    # a full node may hold a measured reserve too (D44): 0.5 decimal GB is 477 of slurm's 2^20-byte MB
    assert gpujobs_site.load(write(tmp_path, MINIMAL + "jobs_memory_gb = 0.5\n")).nodes[0].mem_spec_limit_mb == 1000 - 477
    # card sharing (D28): absent = the card is one token; "cores" = one shard per core held for the card; a number as given
    def shared(extra: str, head: str = "") -> gpujobs_site.Site:
        return gpujobs_site.load(write(tmp_path, head + SHARING_NODE + extra))

    cores = shared("").nodes[0].cores_per_gpu
    assert (shared("").sharing, shared("").nodes[0].shards, site.sharing_memory_fraction) == (False, 0, None)
    assert (shared("shards = 'cores'\n").nodes[0].shards, shared("shards = 'cores'\n").sharing) == (cores, True)
    assert (shared("shards = 4\n").nodes[0].gpus[0].shards, shared("shards = 0\n").sharing) == (4, False)
    assert shared("", "sharing_memory_fraction = 0.5\n").sharing_memory_fraction == pytest.approx(0.5)
    # cores from history (D35): recommend unless the site says otherwise
    assert (site.cpus_from_history, shared("", "cpus_from_history = 'enforce'\n").cpus_from_history) == (
        gpujobs_site.Policy.RECOMMEND, gpujobs_site.Policy.ENFORCE)
    for field in ("memory_from_size", "require_check"):  # the other two off/recommend/enforce fields (D47, D48)
        assert (getattr(site, field), getattr(shared("", f"{field} = 'off'\n"), field),
                getattr(shared("", f"{field} = 'enforce'\n"), field)) == (
            gpujobs_site.Policy.RECOMMEND, gpujobs_site.Policy.OFF, gpujobs_site.Policy.ENFORCE)
    # [tuning] (coding standard 3): absent = today's values; a key given replaces only itself, an int may stand for a float
    tuned = gpujobs_site.load(write(tmp_path, MINIMAL + "[tuning]\nhistory_runs = 5\nauto_margin = 1\n")).tuning
    assert site.tuning == gpujobs_site.Tuning() and (tuned.history_runs, tuned.auto_margin, tuned.cores_margin) == (5, 1.0, 1.25)
    checked = gpujobs_site.load(write(tmp_path, MINIMAL + "[health_check]\nreopen_after = 5\npushes_before_exclude = 4\n")).health_check
    assert (checked.reopen_after, checked.pushes_before_exclude) == (5, 4)
    # and the tools read it: a fresh import under that site file sizes, checks and paces by it
    tuned_file = write(tmp_path, MINIMAL + "[tuning]\nhistory_runs = 5\ncheck_timeout_s = 30\nidle_every_s = 7\n")
    probe = "import gpu_jobs, checks, agent; print(gpu_jobs.HISTORY_RUNS, checks.CHECK_TIMEOUT_S, agent.IDLE_EVERY_S)"
    read = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, check=True, cwd=SLURM,
                          env={**os.environ, "GPUJOBS_SITE": str(tuned_file), "PYTHONPATH": str(SLURM)})
    assert read.stdout.split() == ["5", "30.0", "7.0"]


@pytest.mark.parametrize(
    "text, fragment",
    [
        (MINIMAL + PART_TIME, "a part_time node needs address"),
        (MINIMAL + PART_TIME + "address = 'a'\n" + GPU, "a part_time node cannot have GPUs"),
        (MINIMAL + PART_TIME + "address = 'a'\njobs_memory_gb = 9\n", "jobs_memory_gb = 9"),
        (MINIMAL + PART_TIME + "address = 'a'\njobs_memory_gb = nan\n", "jobs_memory_gb = nan"),
        (MINIMAL + PART_TIME + "address = 'a'\njobs_memory_gb = inf\n", "jobs_memory_gb = inf"),
        (MINIMAL + "close_below_gb = nan\n", "close_below_gb = nan"),
        (MINIMAL + "close_below_gb = inf\n", "close_below_gb = inf"),
        (MINIMAL + PART_TIME + "address = 'a'\nkeep_cpus = '0-'\n", "keep_cpus = '0-'"),
        (EIGHT_CORES + "fast_cpus = '4-'\n" + GPU, "fast_cpus = '4-'"),
        (EIGHT_CORES + "fast_cpus = '4-7'\n", "it needs a full node with GPUs"),
        (EIGHT_CORES + "fast_cpus = '4-6'\n" + GPU, "exactly half of the node's 8 CPUs"),  # kinds of unequal size
        (EIGHT_CORES + "fast_cpus = '6-9'\n" + GPU, "exactly half of the node's 8 CPUs"),  # a CPU the node lacks
        (EIGHT_CORES + "fast_cpus = '5-4'\n" + GPU, "exactly half of the node's 8 CPUs"),  # a reversed range names none
        ("fill_fast_cores = true\n" + MINIMAL, "the one full node, which needs fast_cpus"),  # nothing to steer fill jobs to
        ("fill_fast_cores = true\n" + MINIMAL + PART_TIME + "address = 'a'\n", "the one full node, which needs fast_cpus"),
        ("fill_fast_cores = true\n" + EIGHT_CORES + "fast_cpus = '4-7'\n" + GPU + "[[nodes]]\nname = 'm'\ncpus = 2\nreal_memory_mb = 8000\n",
         "the one full node, which needs fast_cpus"),  # a second full node: fill jobs there could never get the resource
        ("fill_fast_cores = 'yes'\n" + MINIMAL, "fill_fast_cores = 'yes'; expected true or false"),
        (MINIMAL + "address = 'a'\n", "apply only with part_time = true"),
        (MINIMAL + "jobs_memory_gb = 9\n", "jobs_memory_gb = 9"),  # a full node's reserve is checked as a part-time one's
        (MINIMAL + "close_below_gb = 4\npush_back_below_gb = 5\n", "push_back_below_gb must not exceed"),
        (PART_TIME.replace("[[nodes]]", 'name = "x"\n[[nodes]]', 1) + "address = 'a'\n", "every node is part_time"),
        (MINIMAL + "[health_check]\ninterval_s = 0\n", "health_check.interval_s = 0"),
        (MINIMAL + "[maintenance]\nstatus_file = 's.json'\nrequest_dir = '/r'\n", "maintenance.status_file = 's.json'"),
        (MINIMAL + "[maintenance]\nstatus_file = '/s.json'\n", "[maintenance] is missing request_dir"),
        (MINIMAL + "[slurm_release]\ncheckout = 'c'\nrecords = '/r'\ntest_user = 'u'\n", "slurm_release.checkout = 'c'"),
        (MINIMAL + "[slurm_release]\ncheckout = '/c'\nrecords = '/r'\ntest_user = 'u'\nfollow = 'minor'\n", "slurm_release.follow = 'minor'"),
        (MINIMAL + "[slurm_release]\ncheckout = '/c'\nrecords = '/r'\n", "[slurm_release] is missing test_user"),
        (MINIMAL + "[health_check]\ninterval_s = 9\n", "health_check.interval_s = 9"),
        (MINIMAL + "[health_check]\nintervals = 5\n", "unknown key(s) in [health_check]"),
        ("shared_state = 'yes'\n" + MINIMAL, "shared_state must be true or false"),
        ("node_python = 'python3'\n" + MINIMAL, "node_python = 'python3'; expected an absolute path"),
        ("hostgaurd = true\n" + MINIMAL, "unknown key(s) in [top level]: hostgaurd"),
        (MINIMAL + "[metrics]\nmodee = 'off'\n", "unknown key(s) in [metrics]"),
        (MINIMAL + GPU + "extra = 1\n", "unknown key(s) in [nodes[0].gpus[0]]"),
        (MINIMAL + "[metrics]\nmode = 'sideways'\n", "metrics.mode"),
        (MINIMAL + "[metrics]\nallow_from = ['tailnet']\n", "metrics.allow_from entry 'tailnet' is not an IP network"),
        (MINIMAL + "[metrics]\nallow_from = '100.64.0.0/10'\n", "metrics.allow_from must be a list"),
        (MINIMAL + "[portal]\nsession_days = -1\n", "portal.session_days = -1"),
        (MINIMAL + "[portal]\nallow_from = ['ts']\n", "portal.allow_from entry 'ts'"),
        ('name = "x"\n', "missing nodes"),
        (MINIMAL + PART_TIME + "address = 'a'\ndefault_jobs = 'no'\n", "default_jobs must be true or false"),
        (MINIMAL + "cores_per_gpu = 1\n", "cores_per_gpu must be"),  # no GPUs: nothing to hold cores for
        (MINIMAL + "cores_per_gpu = 1.5\n" + GPU, "cores_per_gpu must be"),  # would render MaxCPUsPerNode=0.5
        (MINIMAL + "cores_per_gpu = 2\n" + GPU, "must leave CPU-only jobs a core"),  # 2 of 2: CPU jobs could never run
        ("state_dir = 5\n" + MINIMAL, "has a value of the wrong kind"),
        (MINIMAL + "cores_per_gpu = 1\n" + GPU + "[service]\ncores = 2\n", "service.cores = 2"),  # beyond the CPU pool
        (SHARING_NODE + "shards = 'all'\n", "shards = 'all'; expected \"cores\""),
        (SHARING_NODE + "shards = 1025\n", "shards = 1025"),  # slurm's limit on a shard Count
        (SHARING_NODE + "shards = -1\n", "shards = -1"),
        (SHARING_NODE + "shards = true\n", "shards = True"),  # a flag is not a count
        (MINIMAL + GPU + "shards = 'cores'\n", "needs the node's cores_per_gpu"),  # nothing says how many cores the card holds
        ("sharing_memory_fraction = 1.5\n" + MINIMAL, "sharing_memory_fraction = 1.5"),
        ("sharing_memory_fraction = 0\n" + MINIMAL, "sharing_memory_fraction = 0"),
        ("sharing_memory_fraction = true\n" + MINIMAL, "sharing_memory_fraction = True"),
        ("cpus_from_history = 'always'\n" + MINIMAL, "cpus_from_history"),
        ("memory_from_size = 'maybe'\n" + MINIMAL, "memory_from_size"),
        ("require_check = 'maybe'\n" + MINIMAL, "require_check"),
        ("idle_alternative = 'nowhere'\n" + MINIMAL, "idle_alternative = 'nowhere' names no [remote.NAME] that takes jobs"),
        ("idle_alternative = 'f'\n" + MINIMAL + "[remote.f]\nhost = 'h'\nroot = 'r'\nsubmit_command = ''\n",
         "idle_alternative = 'f' names no"),  # a fetch-only remote takes no job
        ("idle_alternative = 3\n" + MINIMAL, "idle_alternative = 3; expected the name"),
        (MINIMAL + "[tuning]\nhistory_runs = 2.5\n", "tuning.history_runs = 2.5"),  # a count of runs is whole
        (MINIMAL + "[tuning]\nauto_margin = 0\n", "tuning.auto_margin = 0"),
        (MINIMAL + "[tuning]\nauto_margin = true\n", "tuning.auto_margin = True"),
        (MINIMAL + "[tuning]\nmargin = 1\n", "unknown key(s) in [tuning]: margin"),
        (MINIMAL + "[tuning]\ncheck_timeout_s = inf\n", "tuning.check_timeout_s = inf"),  # would lift the limit
        (MINIMAL + "[tuning]\nauto_margin = nan\n", "tuning.auto_margin = nan"),
        (MINIMAL + "[tuning]\noom_bump_ratio = 0.5\n", "tuning.oom_bump_ratio = 0.5"),  # would shrink after a kill
        (MINIMAL + "[health_check]\nreopen_after = 0\n", "health_check.reopen_after = 0"),
        (MINIMAL + "[health_check]\npushes_before_exclude = 1.5\n", "health_check.pushes_before_exclude = 1.5"),
        (MINIMAL + "[service]\ncores = 0\n", "service.cores = 0"),
        (MINIMAL + "[priority_users]\nalice = 'urgent'\n", "priority_users.alice = 'urgent'"),  # not one of the levels
        (MINIMAL + "[priority_users]\n'Bad Name' = 'normal'\n", "'Bad Name' is not a Unix user name"),
        (MINIMAL + "[priority_users]\n'-x' = 'normal'\n", "'-x' is not a Unix user name"),
        (MINIMAL + "[priority_users]\nalice = 'low'\n", "lifts nothing"),  # the lowest level is no floor
        (MINIMAL + RULE.replace("['p']", "'p'"), "refuse_jobs[0].projects = 'p'"),  # a string would match by its letters
        (MINIMAL + RULE.replace("['p']", "[]"), "refuse_jobs[0].projects = []"),
        (MINIMAL + RULE.replace("'demo'", "''"), "refuse_jobs[0].pattern = ''"),  # empty matches every job
        (MINIMAL + RULE.replace("'demo'", "'('"), "is not a regular expression"),
        (MINIMAL + RULE.replace("'ask first'", "' '"), "refuse_jobs[0].message = ' '"),
        (MINIMAL + RULE + "unless = 'x'\n", "unless"),
        ("pause_lower_levels = 'yes'\n" + MINIMAL, "pause_lower_levels = 'yes'"),  # a string is truthy: refused
        ("pause_lower_levels = true\n" + MINIMAL + "[[nodes]]\nname = 'm'\ncpus = 2\nreal_memory_mb = 1000\n",
         "the pause rule runs on a site with exactly one full node"),
        ("pause_lower_levels = true\nname = 'x'\nnodes = []\n", "exactly one full node"),  # no full node: the agent needs one
        ("part_time_group = 'lent'\n" + MINIMAL, "no node is part_time"),  # a group that limits nothing would hide a typo
        ("part_time_group = 5\n" + MINIMAL + PART_TIME + "address = 'a'\n", "expected the name of a Unix group"),
        (MINIMAL + OUTSIDE.replace("repos_refused = []\n", "") + T4, "missing repos_refused"),  # an empty list is a decision
        (MINIMAL + OUTSIDE + "accelerators = []\n", "at least one [[outside.c.accelerators]]"),
        (MINIMAL + OUTSIDE.replace("colab", "cloud") + T4 + RATE, "outside.c.kind = 'cloud'"),
        (MINIMAL + (OUTSIDE + T4).replace("outside.c", "outside.C-1"), "it marks the jobs that drive its machines"),
        (MINIMAL + "[remote.c]\nhost = 'h'\nroot = 'r'\n" + OUTSIDE + T4, "would mean both"),
        (MINIMAL + OUTSIDE + "max_open = 0\n" + T4 + RATE, "outside.c.max_open = 0"),
        (MINIMAL + OUTSIDE + "renews_day = 32\n" + T4 + RATE, "outside.c.renews_day = 32"),
        (MINIMAL + OUTSIDE + "use_up_days = 5\n" + T4 + RATE, "use_up_days needs renews_day"),
        (MINIMAL + OUTSIDE + "lapses_on = '2027-02-28'\n" + T4 + RATE, "outside.c.lapses_on = '2027-02-28'; expected a date without quotes"),
        (MINIMAL + OUTSIDE + "projects_refused = 'p'\n" + T4, "projects_refused = 'p'"),  # would match by its letters
        (MINIMAL + OUTSIDE + "spend_required = 'no'\n" + T4, "spend_required = 'no'"),  # a string is truthy
        (MINIMAL + OUTSIDE + T4 + T4, "two share a name"),
        (MINIMAL + OUTSIDE + T4.replace("'T4'", "'T4,L4'"), "a name without a comma"),
        (MINIMAL + OUTSIDE + T4 + "rate = -1\n", "accelerators[0].rate = -1"),
        (MINIMAL + OUTSIDE + T4, "T4 without a rate, so --spend could not stop a job there"),
        (MINIMAL + "[remote.t]\nhost = 'h'\n", "[remote.t] is missing root"),
        (MINIMAL + "[remote.t]\nhost = 'h'\nroot = '../x'\n", "no '..'"),
        (MINIMAL + "[remote.t]\nhost = ' '\nroot = 'r'\n", "remote.t.host = ' '"),
        (MINIMAL + "[remote.t]\nhost = '-oProxyCommand=x'\nroot = 'r'\n", "ssh would read it as an option"),
        (MINIMAL + "[remote.t]\nhost = 'h'\nroot = 'r'\nprojects = 'p'\n", "remote.t.projects = 'p'; expected a list"),  # would match by its letters
        (MINIMAL + "[remote.t]\nhost = 'h'\nroot = 'r'\nends = '2027-01-11'\n", "expected a date without quotes"),
        (MINIMAL + "[remote.t]\nhost = 'h'\nroot = 'r'\nshared_account = 'no'\n", "shared_account = 'no'"),  # a string is truthy
        (MINIMAL + "[remote.t]\nhost = 'h'\nroot = 'r'\nmy_folders = ['/']\n", "my_folders = ['/']"),  # it would claim everybody's jobs
        (MINIMAL + "[remote.t]\nhost = 'h'\nroot = 'r'\nstorage = 'gone'\n", "names no [storage.NAME] table (known: none)"),
        (MINIMAL + "[remote.t]\nhost = 'h'\nroot = 'r'\nguests = true\nprojects = ['p']\n", "guests needs `storage`"),
        (MINIMAL + "[remote.t]\nhost = 'h'\nroot = 'r'\nguests = true\nstorage = 'gone'\n", "guests needs `projects`"),
        (MINIMAL + "[storage.mine]\nbucket = 'b'\nkey_file = 'k'\n", "[storage.mine] is missing endpoint"),
        (MINIMAL + OUTSIDE.replace("colab", "pull"), "catalogue.toml lists none for pull"),
        (MINIMAL + "[remote.t]\nhost = 'h'\nroot = 'r'\ndata_root = 'd'\n", "expected an absolute path"),
        (MINIMAL + "[remote.t]\nhost = 'h'\nroot = 'r'\nstatus_command = ''\n", "remote.t.status_command = ''"),
        (MINIMAL + "[remote.t]\nhost = 'h'\nroot = 'r'\nfetch_retry_s = []\n", "remote.t.fetch_retry_s = []"),
        (MINIMAL + "[remote.t]\nhost = 'h'\nroot = 'r'\nfetch_retry_s = [60, 0]\n", "fetch_retry_s = [60, 0]"),
        (MINIMAL + "[remote.t]\nhost = 'h'\nroot = 'r'\nfetch_exclude = '*.ckpt'\n", "expected a list of rsync patterns"),
        (MINIMAL + "[remote.t]\nhost = 'h'\nroot = 'r'\nfetch_keep_free_gb = -1\n", "fetch_keep_free_gb = -1"),
        (MINIMAL + "[remote.t]\nhost = 'h'\nroot = 'r'\nfetch_lost_after_s = 0\n", "fetch_lost_after_s = 0"),
        (MINIMAL + "[remote.t]\nhost = 'h'\nroot = 'r'\nstatus_timeout_s = 0\n", "status_timeout_s = 0"),
        (MINIMAL + "[[nodes]]\nname = 'm'\ncpus = 2\nreal_memory_mb = 1000\n[service]\ncores = 1\n", "a site of one node"),
        (MINIMAL + "[service]\ncores = 1\ngroups = 'g'\n", "unknown key(s) in [service]: groups"),
        (MINIMAL + "[slurm]\nversion = '26.05.5'\n", "needs both version and sha256"),
        (MINIMAL + f"[slurm]\nsha256 = '{SHA}'\n", "needs both version and sha256"),
        (MINIMAL + f"[slurm]\nversion = '26.05'\nsha256 = '{SHA}'\n", "slurm.version = '26.05'"),
        (MINIMAL + "[slurm]\nversion = '26.05.5'\nsha256 = 'abc'\n", "slurm.sha256 must be 64"),
        (MINIMAL + f"[slurm]\nversion = '26.05.5'\nsha256 = '{SHA}'\nsteps = ['25.05.9']\n", "expected \"<version>:<sha256>\""),
        (MINIMAL + f"[slurm]\nversion = '26.05.5'\nsha256 = '{SHA}'\nsteps = ['25.5:{SHA}']\n", "slurm.steps entry version = '25.5'"),
        (MINIMAL + f"[slurm]\nversion = '26.05.5'\nsha256 = '{SHA}'\nsteps = ['25.05.9:abc']\n", "slurm.steps entry sha256 must be 64"),
        (MINIMAL + f"[slurm]\nsteps = ['25.05.9:{SHA}']\n", "steps needs version and sha256"),
        # steps run oldest first and each is older than version: out of order, repeated or not below it are refused
        (MINIMAL + f"[slurm]\nversion = '26.05.5'\nsha256 = '{SHA}'\nsteps = ['25.05.9:{SHA}', '24.11.1:{SHA}']\n", "ascending order"),
        (MINIMAL + f"[slurm]\nversion = '26.05.5'\nsha256 = '{SHA}'\nsteps = ['25.05.9:{SHA}', '25.05.9:{SHA}']\n", "ascending order"),
        (MINIMAL + f"[slurm]\nversion = '26.05.5'\nsha256 = '{SHA}'\nsteps = ['26.05.5:{SHA}']\n", "ascending order"),
    ],
)
def test_bad_site_files_are_refused(tmp_path: Path, text: str, fragment: str) -> None:
    with pytest.raises(gpujobs_site.SiteError, match=re.escape(fragment)):
        gpujobs_site.load(write(tmp_path, text))


def test_missing_file_names_the_detect_command(tmp_path: Path) -> None:
    with pytest.raises(gpujobs_site.SiteError, match="slurm/install/install.py detect"):
        gpujobs_site.load(tmp_path / "absent.toml")
    (tmp_path / "latin1.toml").write_bytes(b'name = "caf\xe9"\n')
    for unreadable in (tmp_path, tmp_path / "latin1.toml"):  # a SiteError, which every tool turns into one line
        with pytest.raises(gpujobs_site.SiteError, match="cannot read site file"):
            gpujobs_site.load(unreadable)


def test_is_admin(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    site = gpujobs_site.load(write(tmp_path, MINIMAL))
    gids = {"listed": 1001, "primary": 2000, "other": 1002}
    monkeypatch.setattr(grp, "getgrnam", lambda _n: SimpleNamespace(gr_mem=["listed"], gr_gid=2000))
    monkeypatch.setattr(pwd, "getpwnam", lambda u: SimpleNamespace(pw_gid=gids[u]))  # KeyError for unknown
    assert gpujobs_site.is_admin(site, "listed") and gpujobs_site.is_admin(site, "primary")
    assert not gpujobs_site.is_admin(site, "other") and not gpujobs_site.is_admin(site, "ghost")

    def no_group(name: str) -> None:
        raise KeyError(name)

    monkeypatch.setattr(grp, "getgrnam", no_group)
    assert not gpujobs_site.is_admin(site, "listed")
