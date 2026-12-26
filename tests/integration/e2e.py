#!/usr/bin/env python3
"""End-to-end test of the portable GPU jobs build in the container cluster (README, "End-to-end run").

    tests/integration/run.sh e2e            # fresh cluster, then everything below
    python3 tests/integration/e2e.py [--only STAGE,...] [--list]    # against the running cluster

Runs on the host and drives the container through `run.sh shell`. Every check prints PASS or FAIL with its
evidence as it happens; the exit status is 1 when any check failed. Stages: install, jobs, urgent, failure,
recovery, portal, github, proxy, ssh, lease, host, part_time, sharing, sched_switch, shards_reconfigure, memory_guard, placement, upgrade, pools (in this order; `--only` takes a subset, later stages need `install` to have run once;
`pools` comes last because it makes the part-time container a pool of its own).
"""

from __future__ import annotations

import argparse
import ast
import html
import json
import os
import re
import shlex
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from http import HTTPStatus
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "slurm"))
from levels import Level, priority_for  # noqa: E402 - stdlib only; the priority the agent gives each waiting job
from site_config import FILL_GRES_REQUEST, NOWHERE, RELEASE_SHA256, RELEASE_VERSION, RESHAPES, with_slurm_pin  # noqa: E402 - stdlib only

TOP_PRIORITY = 0xFFFF0000  # slurm's job_mgr.c: the most priority/basic gives a job by itself
RUN = HERE / "run.sh"
# The harness site file. With SLURM_VERSION and SLURM_SHA256 set (an image built with SchedMD's slurm), main() writes
# it plus that [slurm] table into both containers at SITE, so the two never drift apart; E2E_SITE overrides either.
BASE_SITE = "/src/tests/integration/harness.site.toml"
SLURM_PIN = (os.environ.get("SLURM_VERSION", ""), os.environ.get("SLURM_SHA256", ""))
#: What a run records for later use, on the host running e2e.py; never the repository, whose checkout a run may be testing
#: (the nightly release test runs from the live one).
RESULT_DIR = Path.home() / "cache" / "preflight" / "e2e"
SITE = os.environ.get("E2E_SITE") or ("/tmp/harness.site.slurm.toml" if all(SLURM_PIN) else BASE_SITE)
INSTALL = "python3 /src/slurm/install/install.py"
#: The proxy key is checked twice in the portal's Apache config: Open OnDemand's `auth` and a `<Location "/">` (portal.py).
FRONTDOOR_GATES = 2
STATE = "/var/lib/gpujobs"
PORTAL = "https://testnode"
APP = f"{PORTAL}/pun/sys/gpujobs"
GRAFANA_TLS = "https://testnode:3443"
USERS = ("alice", "bob", "carol")
# Test-only portal passwords of the throwaway accounts (only their bcrypt hashes go into the container).
PASSWORDS: dict[str, str] = {u: f"pw-{u}-e2e" for u in (*USERS, "dave")}
# GPUJOBS_TEST_PROJECT names the compose project, so several test clusters can run at once (run.sh reads it too).
PT_COMPOSE = ["docker", "compose", "-p", os.environ.get("GPUJOBS_TEST_PROJECT", "gpujobs-test"), "-f", str(HERE / "compose.yml")]
RESULTS: list[tuple[str, bool, str]] = []
CHAIN_LENGTH = 3  # jobs in the chain S1 submits
CPU_CAP = 2  # cores S3 lets the CPU-only partition use on the 4-core harness node
AGENT_LOOP_S = 5  # the agent's loop interval
PAUSE_SETTLE_S = 10  # `--settle` for the D62 check: two agent steps, and more than the gap before the work is sent again
REQUEUE_DELAY_S = 20  # harness.site.toml requeue_delay_s (slurm.conf AuthInfo=cred_expire): how long before a requeued job may start again
REQUEUE_WITHIN_S = 70  # the agent waits 30 s for slurmctld, then acts within one 5-s loop; slack for the restarts themselves
SCRAPED_EXPORTERS = 2  # exporters Prometheus can scrape in the container (node, cgroup; the GPU one needs NVML)


@dataclass
class Out:
    rc: int
    out: str
    err: str

    @property
    def text(self) -> str:
        return (self.out + self.err).strip()


def _run(cmd: list[str], argv: tuple[str, ...], timeout: int, stdin: str | None) -> Out:
    try:
        done = subprocess.run(
            cmd, capture_output=True, text=True, timeout=timeout, input=stdin, check=False,
            **({"stdin": subprocess.DEVNULL} if stdin is None else {}),
        )
    except subprocess.TimeoutExpired as exc:
        return Out(124, "", f"timed out after {timeout} s: {' '.join(argv)[:200]} {exc.stderr or ''}")
    return Out(done.returncode, done.stdout, done.stderr)


def cl(*argv: str, user: str = "root", timeout: int = 300, stdin: str | None = None) -> Out:
    """One command in the container, as `user`."""
    return _run([str(RUN), "shell", *(["-u", user] if user != "root" else []), *argv], argv, timeout, stdin)


def pt(*argv: str, timeout: int = 300, stdin: str | None = None) -> Out:
    """One command, as root, in the part-time container (run.sh drives only the first one)."""
    return _run([*PT_COMPOSE, "exec", "-T", "-u", "root", "-w", "/root", "part-time", *argv], argv, timeout, stdin)


def sh(script: str, user: str = "root", timeout: int = 300) -> Out:
    return cl("bash", "-c", script, user=user, timeout=timeout)


def check(name: str, ok: bool, evidence: str = "") -> bool:
    RESULTS.append((name, ok, evidence))
    shown = " ".join(evidence.split())[:330]
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"\n        {shown}" if shown else ""), flush=True)
    return ok


NOTES: list[str] = []


def note(text: str) -> None:
    NOTES.append(text)
    print(f"NOTE  {text}", flush=True)


def section(title: str) -> None:
    print(f"\n== {title}", flush=True)


def wait_for(fn: Callable[[], object], timeout: float, every: float = 1.0) -> object:
    """The first truthy result of `fn`, or None at the timeout."""
    end = time.monotonic() + timeout
    while True:
        value = fn()
        if value:
            return value
        if time.monotonic() >= end:
            return None
        time.sleep(every)


# -- slurm helpers ---------------------------------------------------------------------------------------------


def jobinfo(job: str) -> dict[str, str]:
    done = sh(f"scontrol show job -o {job}")
    return dict(re.findall(r"(\w+)=(\S*)", done.out)) if done.rc == 0 else {}


def state(job: str) -> str:
    return jobinfo(job).get("JobState", "GONE")


def priority(job: str) -> int:
    return int(jobinfo(job).get("Priority", "-1"))


def wait_state(job: str, want: str, timeout: float = 90) -> bool:
    return bool(wait_for(lambda: state(job) == want, timeout))


def nodes_alloc() -> str:
    return sh("scontrol show node testnode -o").out


def sleep_cmd(seconds: int) -> list[str]:
    return ["python3", "-c", f"import time; time.sleep({seconds})"]


def submit(user: str, name: str, seconds: int, *flags: str, cls: str = "resume", command: list[str] | None = None, gres: str = "") -> str:
    """Submit through the installed tool as `user`; returns the job id ('' if refused). `--mem 200M --cpus 1` keep jobs side by
    side (a GPU job without --mem takes the whole box, and the default 4 CPUs are the whole container node). `gres` is added
    to the job the way sbatch reads it from the environment (`SBATCH_GRES`), as the tool has no flag for it."""
    argv = ["gpujobs-submit", "--project", "e2e", "--what", f"e2e {name}", "--class", cls, "--name", name, "--mem", "200M", "--cpus", "1"]
    argv += ["--resume-ok"] if cls == "resume" else []
    prefix = ["env", f"SBATCH_GRES={gres}"] if gres else []
    done = cl(*prefix, *argv, *flags, "--", *(command or sleep_cmd(seconds)), user=user)
    m = re.search(r"\[submit\] job (\d+)", done.out)
    if not m:
        print(f"   submit by {user} gave: {done.text[:300]}")
    return m.group(1) if m else ""


def clear_queue() -> None:
    sh("scancel $(squeue -h -o %i) 2>/dev/null; rm -f " + STATE + "/requests/*; true")
    wait_for(lambda: not sh("squeue -h").out.strip(), 150)


def events(job: str | None = None) -> list[tuple[str, str, str]]:
    """(owner, job, action) of each event file; the owner is the actor, as the tools read it."""
    out = sh(f"stat -c '%U %n' {STATE}/events/* 2>/dev/null").out
    found = []
    for line in out.splitlines():
        owner, _, path = line.partition(" ")
        m = re.fullmatch(r".*/(\d+)-\d+-(\w+)\.json", path)
        if m and (job is None or m.group(1) == job):
            found.append((owner, m.group(1), m.group(2)))
    return found


def agent_json(name: str) -> dict:
    done = sh(f"cat {STATE}/agent/{name}")
    try:
        return json.loads(done.out)
    except ValueError:
        return {}


def placed(level: Level, job: str) -> int:
    """The priority the agent gives a waiting job, from the base id it keeps in its state."""
    return priority_for(level, job, agent_json("state.json").get("base") or 0)


def can_submit(user: str) -> tuple[bool, str]:
    """Whether slurmctld would accept a job from `user` (nothing is queued)."""
    done = cl("sbatch", "--test-only", "--wrap", "true", "--mem", "100M", user=user)
    node = "" if done.rc == 0 else f" (node: {sh('sinfo -h -N -o %T,%E,%H').text.strip()})"  # seen once in two runs: "node configuration is not available"
    return done.rc == 0, done.text[-140:] + node


def status_text(user: str) -> str:
    return cl("gpujobs-status", user=user).text


# -- stage: install --------------------------------------------------------------------------------------------

SANDBOX_OFF = (
    "PrivateUsers", "PrivateDevices", "PrivateTmp", "ProtectSystem", "ProtectHome", "ProtectHostname", "ProtectClock",
    "ProtectControlGroups", "ProtectKernelLogs", "ProtectKernelModules", "ProtectKernelTunables", "RestrictNamespaces",
    "RemoveIPC", "LockPersonality", "MemoryDenyWriteExecute", "RestrictRealtime", "RestrictSUIDSGID", "NoNewPrivileges",
)
DROPIN = (
    "[Service]\n" + "".join(f"{key}=no\n" for key in SANDBOX_OFF)
    + "ProtectProc=default\nDevicePolicy=auto\nSystemCallArchitectures=\nRestrictAddressFamilies=\nCapabilityBoundingSet=\n"
)
DROPIN_DYNAMIC = "[Service]\nDynamicUser=no\nUser=nobody\n"
GRAFANA_VHOST = """Listen 3443
<VirtualHost *:3443>
  ServerName testnode
  SSLEngine on
  SSLCertificateFile /etc/ood/ssl/portal.crt
  SSLCertificateKeyFile /etc/ood/ssl/portal.key
  ProxyPreserveHost On
  ProxyPass / http://127.0.0.1:3001/
  ProxyPassReverse / http://127.0.0.1:3001/
</VirtualHost>
"""
# The fake GPUs run no process: the stand-in answers with none, except the card memory the memory_guard stage lists in
# FAKE_CARD ("pid, MiB" lines) for the card-memory query the agent and the guard make.
FAKE_CARD = "/run/fake-gpu-usage"
NVIDIA_SMI_STUB = f'#!/bin/sh\ncase "$*" in *used_memory*) [ -f {FAKE_CARD} ] && cat {FAKE_CARD} ;; esac\nexit 0\n'
NOTIFY = '#!/bin/sh\necho "$GPUJOBS_JOB $GPUJOBS_STATE $GPUJOBS_USER $GPUJOBS_NAME" >> /var/tmp/harness-notify.log\n'
HASH_USERS = """
import crypt, json, os, sys, uuid
passwords = json.load(sys.stdin)
users = [{"username": u, "email": f"{u}@harness.test", "userID": str(uuid.uuid4()),
          "hash": crypt.crypt(p, crypt.mksalt(crypt.METHOD_BLOWFISH))} for u, p in passwords.items() if u != "dave"]
fd = os.open("/etc/gpujobs/portal/users.json", os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
os.write(fd, json.dumps(users).encode())
"""


def put(path: str, text: str, mode: str = "0644", run: Callable[..., Out] = cl) -> None:
    """Write `text` to `path` in the container `run` talks to (`cl`, or `pt` for the part-time one)."""
    target = shlex.quote(path)
    done = run("bash", "-c", f"mkdir -p \"$(dirname {target})\" && cat > {target} && chmod {mode} {target}", stdin=text, timeout=60)
    if done.rc:
        raise SystemExit(f"could not write {path}: {done.text}")


def stage_install() -> None:
    section("install: every component, through the installer, from the harness site file")
    ready = wait_for(
        lambda: all(u in sh("sacctmgr -n -P show user format=user").out for u in USERS) and sh("sinfo -h").rc == 0, 180
    )
    check("cluster ready (slurm answers; the first-boot unit has created alice, bob and carol)", bool(ready))
    # Prerequisites an operator supplies before `apply`: portal secrets, the notify script, and a user the installer has
    # not been told about.
    sh("useradd --create-home --shell /bin/bash dave && install -d -m 0700 /etc/gpujobs/portal")
    sh("openssl rand -hex 32 | install -m 0600 /dev/stdin /etc/gpujobs/portal/crypto_passphrase")
    cl("python3", "-W", "ignore", "-c", HASH_USERS, stdin=json.dumps(PASSWORDS))
    put("/usr/local/bin/harness-notify", NOTIFY, "0755")
    # The job wrapper refuses to start a GPU job when nvidia-smi does not answer (occupancy unknown). The fake GPUs are
    # /dev/null, so no compute process ever runs on them: this stand-in answers with none.
    put("/usr/local/bin/nvidia-smi", NVIDIA_SMI_STUB, "0755")
    # The container refuses the namespace sandboxing of the services' units (systemd: "Failed to set up mount
    # namespacing: Operation not supported"); a real host does not. Harness drop-ins switch it off.
    for unit in ("prometheus", "grafana-server"):
        put(f"/etc/systemd/system/{unit}.service.d/99-harness-container.conf", DROPIN)
    for unit in ("gpujobs-node-exporter", "gpujobs-gpu-exporter"):
        put(f"/etc/systemd/system/{unit}.service.d/99-harness-container.conf", DROPIN_DYNAMIC)

    before = sh("sacctmgr -n -P show assoc where account=gpujobs format=account").out.strip()
    check("before apply: slurm accounting has no record of the site's account 'gpujobs'", before == "", before)
    # A fresh machine's MariaDB has no login for slurmdbd (2026-10-21, the Turing box: "Access denied for user
    # 'slurm'@'localhost'"). The first-boot unit made one; take it away so only apply can bring slurmdbd back.
    dropped = sh("mariadb -e \"DROP USER 'slurm'@'localhost'\"")
    check("before apply: slurmdbd's MariaDB login removed, as on a fresh machine", dropped.rc == 0, dropped.text[:200])
    # Nor has it slurmctld's state folder, which slurmctld cannot make itself; with slurmctld stopped, squeue fails, so
    # this is also the first apply that stopped before starting slurmctld, which must be allowed to run again.
    fresh = sh("systemctl stop slurmctld && rm -rf /var/spool/slurmctld")
    check("before apply: slurmctld stopped and its state folder removed, as on a fresh machine", fresh.rc == 0, fresh.text[:200])

    detected = sh(f"{INSTALL} detect")
    check("install.py detect prints a draft site file for the container", detected.rc == 0 and "testnode" in detected.out
          and "[[nodes]]" in detected.out, detected.text[:200])
    rendered = sh(f"rm -rf /tmp/rendered && {INSTALL} --site {SITE} render --out /tmp/rendered && "
                  "find /tmp/rendered -type f | wc -l && grep -c Gres=gpu:fake:4 /tmp/rendered/etc/slurm/slurm.conf")
    said = re.search(r"rendered (\d+) file", rendered.out)
    on_disk = rendered.out.split()[-2:-1]
    check("install.py render writes as many files as it reports, and slurm.conf names the four fake GPUs",
          rendered.rc == 0 and bool(said) and on_disk == [said.group(1)] and rendered.out.split()[-1] == "1",
          rendered.text[-200:])
    pre = sh(f"{INSTALL} --site {SITE} check")
    check("check before apply: exit 1 and a DIFFERS line", pre.rc == 1 and "DIFFERS" in pre.out, pre.text[:200])

    started = time.monotonic()
    # The first-boot units set slurm up, not this installer, so taking it over needs the flag (e301be5).
    applied = sh(f"{INSTALL} --site {SITE} apply --replace-existing-slurm", timeout=1500)
    check(f"apply installs slurm, tools, agent, metrics and portal ({time.monotonic() - started:.0f} s)",
          applied.rc == 0 and "installed" in applied.out, applied.text[-300:])
    sh("systemctl reset-failed")
    post = sh(f"{INSTALL} --site {SITE} check")
    check("check after apply: the installed files match the rendered ones", post.rc == 0, post.text[:300])
    # "idle*" is a node slurmctld has not heard from since it was started again: no job is accepted for it yet
    wait_for(lambda: "idle" in sh("sinfo -h -N -o %T").out.split(), 120)

    found = sh("sacctmgr -n -P show assoc where account=gpujobs format=account").out.strip()
    check("apply made a slurm accounting record itself: account 'gpujobs' (the container's first-boot unit made only 'harness')",
          bool(found), found)

    refused: dict[str, str] = {}  # user -> what slurm said straight after the add
    joined = []
    for u in ("alice", "bob", "dave"):
        joined.append(cl(*INSTALL.split(), "--site", SITE, "user", "add", u))
        if not (probe := can_submit(u))[0]:
            refused[u] = probe[1]
    assoc = sh("sacctmgr -n -P show assoc where account=gpujobs format=user").out.split()
    check("install.py user add alice, bob, dave: each is a user of account gpujobs (dave was unknown to slurm before)",
          all(j.rc == 0 for j in joined) and {"alice", "bob", "dave"} <= set(assoc), f"users in gpujobs: {assoc}")
    admin = cl(*INSTALL.split(), "--site", SITE, "admin", "add", "carol")
    if not (probe := can_submit("carol"))[0]:
        refused["carol"] = probe[1]
    level = sh("sacctmgr -n -P show user carol format=adminlevel").out.strip()
    groups = sh("id -nG carol").out
    check("install.py admin add carol: slurm AdminLevel Operator and member of gpujobs-admin",
          admin.rc == 0 and level == "Operator" and "gpujobs-admin" in groups, f"{admin.text} level={level} groups={groups.strip()}")
    check("right after user add / admin add, slurmctld accepts each user's jobs (no reload needed)", not refused,
          f"refused straight after the add: {sorted(refused)}; slurm said: {next(iter(refused.values()), '')}")
    default = sh("sacctmgr -n -P show user alice format=defaultaccount").out.strip()
    check("a user accounting already knew keeps their default account (alice: harness)", default == "harness", default)

    units = ("slurmctld", "slurmd", "slurmdbd", "mariadb", "munge", "gpujobs-agent", "gpujobs-node-exporter",
             "gpujobs-cgroup-exporter", "prometheus", "grafana-server", "ondemand-dex", "apache2")
    active = {u: sh(f"systemctl is-active {u}").out.strip() for u in units}
    boot = {u: sh(f"systemctl is-enabled {u}").out.strip() for u in units}  # a reboot starts only what is enabled
    check("services are active and enabled at boot: slurm, accounting, agent, exporters, Prometheus, Grafana, Dex, Apache",
          all(v == "active" for v in active.values()) and all(v == "enabled" for v in boot.values()),
          str({k: (v, boot[k]) for k, v in active.items() if (v, boot[k]) != ("active", "enabled")} or "all active and enabled"))
    gpu = sh("systemctl is-active gpujobs-gpu-exporter; journalctl -u gpujobs-gpu-exporter --no-pager | grep -m1 'initialize nvml'")
    check("the GPU exporter is down only because the container has no NVML library (expected here)",
          gpu.out.split()[0] in ("failed", "inactive") and "ERROR_LIBRARY_NOT_FOUND" in gpu.out, gpu.text[-200:])

    boot = wait_for(lambda: agent_json("agent.json").get("boot_reconciled_at"), 150)
    check("the agent's boot step ran once after install (agent/boot_id written, boot_reconciled_at set)", bool(boot),
          f"boot_reconciled_at={boot} marker={sh(f'cat {STATE}/agent/boot_id').out.strip()}")

    # Metrics
    jobstats = sh("jobstats --help | head -3")
    check("the jobstats command runs (its Python dependencies were installed)", jobstats.rc == 0, jobstats.text[:150])
    def scraped() -> list[str]:
        found = json.loads(sh("curl -s localhost:9090/api/v1/targets").out or "{}").get("data", {}).get("activeTargets", [])
        return sorted(t["scrapeUrl"].split("/")[2] for t in found if t["health"] == "up")

    wait_for(lambda: len(scraped()) >= SCRAPED_EXPORTERS, 150, 5)
    ups = scraped()
    check("Prometheus scrapes the node and cgroup exporters", {"testnode:9101", "testnode:9306"} <= set(ups), str(ups))
    grafana = sh("curl -s localhost:3001/api/health; echo; curl -s 'localhost:3001/api/search?query=' | grep -o '\"title\":\"[^\"]*\"'")
    check("Grafana answers on 3001 with the Jobstats dashboard and ours provisioned",
          '"database": "ok"' in grafana.out and "GPU memory by job" in grafana.out and "Single Job" in grafana.out, grafana.text[:300])

    # Grafana decision (README): plain HTTP Grafana is mixed content inside the HTTPS portal; the harness puts a TLS
    # front on 3443 and the site file's metrics.grafana_url names it.
    put("/etc/apache2/conf-available/gpujobs-grafana-tls.conf", GRAFANA_VHOST)
    front = sh("a2enconf gpujobs-grafana-tls >/dev/null && apache2ctl configtest 2>&1 | tail -1 && systemctl reload apache2")
    tls = sh(f"curl -sS -D - {GRAFANA_TLS}/api/health")
    cluster = sh("grep -A1 grafana: /etc/ood/config/clusters.d/harness.yml")
    check("Grafana reached over HTTPS for the portal: TLS front on :3443, cluster file points at it, framing allowed",
          '"database": "ok"' in tls.out and f"host: \"{GRAFANA_TLS}\"" in cluster.out and "x-frame-options" not in tls.out.lower(),
          f"{front.text[-60:]} | {cluster.text}")

    tools = sh("gpujobs-submit --help | head -2; ls -l /usr/local/bin/gpujobs-pause; ls -ld /var/www/ood/apps/sys/gpujobs")
    check("the tools and the OOD sys-app symlink are installed", tools.rc == 0 and "->" in tools.out, tools.text[-200:])


# -- stage: jobs -----------------------------------------------------------------------------------------------


def stage_jobs() -> None:
    section("jobs: chain, multi-GPU, pause and resume, who may act")
    clear_queue()
    # S1: alice submits a chain of three
    j1 = submit("alice", "chain1", 14, "--gpu", cls="restart")
    j2 = submit("alice", "chain2", 3, "--gpu", "--after", j1, cls="restart")
    j3 = submit("alice", "chain3", 3, "--gpu", "--after", j2, cls="restart")
    reason = jobinfo(j2).get("Reason", "")
    check("S1: alice submits a chain of three; the second waits on the first", bool(j1 and j2 and j3) and reason == "Dependency",
          f"jobs {j1},{j2},{j3}; job {j2} reason {reason}")
    waits = status_text("bob")
    check("S1: bob's status shows the waiting reason in plain words", f"waits for job {j1}" in waits, waits.split(f" {j2} ")[-1][:200])
    prom = wait_for(lambda: sh(f"cat {STATE}/metrics/job_{j1}.prom 2>/dev/null").out, 30, 2)  # the agent looks every 5 s
    scraped = sh("curl -s localhost:9101/metrics | grep -c gpujobs_job_cpu_memory_bytes").out.strip()
    check("S1: the agent writes the running job's metrics file, and the node exporter serves it",
          bool(prom) and "gpujobs_job_cpu_memory_bytes" in str(prom) and scraped not in ("", "0"), f"{str(prom)[:160]} scraped={scraped}")
    done = wait_for(lambda: all(state(j) == "COMPLETED" for j in (j1, j2, j3)), 120, 3)
    rows = sh(f"sacct -n -X -P -j {j1},{j2},{j3} -o JobID,State,Start,End").out.strip().splitlines()
    ordered = [r.split("|") for r in rows]
    in_order = len(ordered) == CHAIN_LENGTH and ordered[0][3] <= ordered[1][2] and ordered[1][3] <= ordered[2][2]
    check("S1: the three run one after the other and complete", bool(done) and in_order, "; ".join(rows))
    record = json.loads(sh(f"cat {STATE}/jobs/{j1}.json").out or "{}")
    log = sh(f"cat {STATE}/logs/chain1-*.log").out
    check("S1: the installed wrapper ran the job with hostguard (record has a leg with exit 0, log shows no import error)",
          record.get("legs", [{}])[0].get("exit") == 0 and "Error" not in log, f"leg={record.get('last_leg')} log={log[:120]!r}")
    ended = wait_for(lambda: f"job_{j1}.prom" not in sh(f"ls {STATE}/metrics/").out, 15, 2)  # the agent looks every 5 s
    gone = sh(f"ls {STATE}/metrics/").out.strip()
    check("S1: the agent removes the metrics file once the job has ended", bool(ended), gone or "(empty)")

    # S2: bob, one 2-GPU job
    b = submit("bob", "two-gpu", 60, "--gpus", "2")
    wait_state(b, "RUNNING", 60)
    info = jobinfo(b)
    node = nodes_alloc()
    check("S2: bob's 2-GPU job runs with two GPUs allocated", info.get("JobState") == "RUNNING" and "gres/gpu=2" in info.get("AllocTRES", "")
          and "gres/gpu=2" in node, f"job AllocTRES={info.get('AllocTRES')}")

    # S4: alice cannot pause bob's job
    refused = cl("gpujobs-pause", b, "--until-time", "+1h", user="alice")
    check("S4: alice cannot pause bob's job (slurm refuses, the job keeps running)", refused.rc != 0 and state(b) == "RUNNING",
          f"rc={refused.rc} {refused.text[-160:]}")
    killed = cl("gpujobs-kill", b, user="alice")
    check("S4: alice cannot kill bob's job either", killed.rc != 0 and state(b) == "RUNNING", f"rc={killed.rc} {killed.text[-120:]}")

    # S5: the admin pauses it; bob sees who
    paused = cl("gpujobs-pause", b, "--open-ended", "--reason", "e2e admin pause", user="carol")
    held = wait_for(lambda: state(b) == "PENDING" and priority(b) == 0, 60)
    seen = status_text("bob")
    check("S5: carol (admin) pauses bob's job and bob sees 'paused by carol'", paused.rc == 0 and bool(held) and "paused by carol" in seen,
          f"pause rc={paused.rc}; bob's status: {seen.split(f' {b} ')[-1][:200]}")
    check("S5: the PAUSE event's actor is carol (the file's owner)", ("carol", b, "pause") in events(b), str(events(b)))
    back = cl("gpujobs-resume", b, user="bob")
    check("S5: bob can resume the job the admin paused", back.rc == 0 and bool(wait_for(lambda: priority(b) > 0, 30)), back.text[:120])
    clear_queue()

    # S6: alice cannot run urgent
    before = sh("squeue -h | wc -l").out.strip()
    urgent = cl("gpujobs-urgent", "--project", "e2e", "--what", "no", "--time", "5:00", "--name", "nope", "--", *sleep_cmd(5), user="alice")
    after = sh("squeue -h | wc -l").out.strip()
    check("S6: alice cannot run urgent.py (refused with how to be added, nothing queued)",
          urgent.rc == 1 and "only members of gpujobs-admin may submit urgent work" in urgent.text and before == after,
          urgent.text[:200])
    direct = cl("sbatch", "--partition=urgent", "--wrap", "true", user="alice")
    dj = (re.search(r"Submitted batch job (\d+)", direct.out) or [None, ""])[1]
    wait_for(lambda: "not_in_group" in jobinfo(dj).get("Reason", ""), 60)  # slurm's first pass over the job names the reason; slow on a loaded host
    why = jobinfo(dj).get("Reason", "")
    check("S6: alice cannot sidestep the tool: a job she sends straight to the urgent partition never runs (slurm: AllowGroups)",
          bool(dj) and state(dj) == "PENDING" and "not_in_group_permitted_to_use_this_partition" in why, f"job {dj} {state(dj)}: {why}")
    clear_queue()

    # S3: CPU-only jobs never take the cores held for GPU jobs. The harness node (4 cores, 4 GPUs) cannot hold a core per
    # GPU and leave CPU jobs one, so the cap a site's cores_per_gpu renders is set on the live partition instead. The CPU
    # jobs are `restart` ones: a `resume` CPU job goes to cpu_fill, which has no cap and GPU jobs requeue (D23).
    capped = sh(f"scontrol update PartitionName=cpu MaxCPUsPerNode={CPU_CAP}")
    try:
        cpu = [submit("alice", f"cpu{i}", 120, cls=cls) for i, cls in enumerate(("restart",) * 3)]
        wait_for(lambda: sum(state(j) == "RUNNING" for j in cpu) == CPU_CAP, 60)
        g = submit("alice", "gpu-beside-cpu", 30, "--gpu", "--cpus", "2", cls="restart")
        started = wait_for(lambda: state(g) == "RUNNING", 90)  # a backfill pass can take up to 30 s
        parts = {jobinfo(j).get("Partition") for j in cpu}
        check("S3: CPU-only restart jobs share one cpu partition capped at 2 cores; the third waits, and a 2-core "
              "GPU job still starts", capped.rc == 0 and parts == {"cpu"}
              and [state(j) for j in cpu].count("RUNNING") == CPU_CAP and bool(started),
              f"cap rc={capped.rc}; partitions {parts}; cpu {[(j, state(j), jobinfo(j).get('Reason')) for j in cpu]}; "
              f"gpu {g} {state(g)}")
    finally:
        sh("scontrol update PartitionName=cpu MaxCPUsPerNode=UNLIMITED")
    clear_queue()

    keeps_place(agent_on=True)
    keeps_place(agent_on=False)
    pause_ends_by_itself()
    levels_order()


def pause_ends_by_itself() -> None:
    """D62: a pause without an end is refused; one until some work is done outlives that work being sent again under a new
    number, and then the agent releases the job."""
    clear_queue()
    ja = submit("alice", "gives-way", 600, "--gpus", "4")
    wait_state(ja, "RUNNING", 60)
    bare = cl("gpujobs-pause", ja, user="alice")
    check("D62: a pause that names no end is refused, naming what to add, and the job runs on",
          bare.rc != 0 and "--until-done" in bare.text and state(ja) == "RUNNING", f"rc={bare.rc} {bare.text[-200:]}")
    first = submit("bob", "goes-first", 600, "--gpus", "4")
    paused = cl("gpujobs-pause", ja, "--until-done", first, "--settle", f"{PAUSE_SETTLE_S}s", user="alice")
    ran = wait_state(first, "RUNNING", 60)
    cl("scancel", first, user="bob")  # it fails, and is sent again under a new number
    wait_for(lambda: state(first) not in {"RUNNING", "COMPLETING"}, 60)
    again = submit("bob", "goes-first", 600, "--gpus", "4")
    ran_again = wait_state(again, "RUNNING", 60)
    time.sleep(2 * PAUSE_SETTLE_S)  # longer than the settling time: only the new job keeps the pause
    still = state(ja) == "PENDING" and priority(ja) == 0
    seen = status_text("alice")
    check("D62: the pause outlives the job it named: the same work under a new number still holds it, and status says so",
          paused.rc == 0 and ran and ran_again and still and "starts again by itself once e2e:goes-first is done" in seen,
          f"pause rc={paused.rc} {paused.text[-200:]}; first ran={ran}, again ran={ran_again}; {ja} {state(ja)} priority={priority(ja)}")
    cl("scancel", again, user="bob")
    back = wait_for(lambda: state(ja) == "RUNNING", 150, 3)
    left = sh(f"ls /var/lib/gpujobs/requests/pause-{ja}-*").out.strip()
    check("D62: once that work is done the agent releases the job, which runs again, and the record is gone",
          bool(back) and not left, f"job {ja} {state(ja)} {jobinfo(ja).get('Reason')}; records left: {left or 'none'}; {events(ja)}")
    clear_queue()


def keeps_place(*, agent_on: bool) -> None:
    """S3: alice pauses and resumes her own running job; with the agent it keeps its place in the queue."""
    tag = "agent running" if agent_on else "CONTROL, agent stopped"
    clear_queue()
    if not agent_on:
        sh("systemctl stop gpujobs-agent")
    try:
        ja = submit("alice", "place-a", 300, "--gpus", "4")
        wait_state(ja, "RUNNING", 60)
        jb = submit("bob", "place-b", 300, "--gpus", "4")
        paused = cl("gpujobs-pause", ja, "--open-ended", "--reason", "e2e", user="alice")  # the control has no agent to end it
        paused_at = time.monotonic()
        held = wait_for(lambda: state(ja) == "PENDING" and priority(ja) == 0, 60)
        bob_runs = wait_state(jb, "RUNNING", 60)
        check(f"S3 ({tag}): alice pauses her own job; it is held and the next job runs",
              paused.rc == 0 and bool(held) and bob_runs, f"pause rc={paused.rc}; job {ja} held={bool(held)}; job {jb} running={bob_runs}")
        jc = submit("carol", "place-c", 300, "--gpus", "1")
        resumed = cl("gpujobs-resume", ja, user="alice")
        place = placed(Level.NORMAL, ja)  # its place: level, then job id (D18)
        if agent_on:
            back = wait_for(lambda: priority(ja) == place, 40)
            check(f"S3 ({tag}): after resume the agent gives the job its place again (level, then job id)",
                  resumed.rc == 0 and bool(back) and priority(ja) > priority(jc),
                  f"job {ja}: place {place}, now {priority(ja)}; later job {jc}: {priority(jc)}")
            # A requeued job may not start until slurm's requeue delay (harness.site.toml requeue_delay_s) has passed, and
            # squeue says "Resources", not "BeginTime", while the card is also busy. Free the card only after that delay, or
            # the lower-priority job simply takes the card first.
            time.sleep(max(0.0, REQUEUE_DELAY_S + 5 - (time.monotonic() - paused_at)))
            cl("scancel", jb, user="bob")
            first = wait_for(lambda: state(ja) == "RUNNING", 150, 3)
            check(f"S3 ({tag}): when the card frees, the resumed job starts before the job submitted after it",
                  bool(first) and state(jc) == "PENDING", f"job {ja} {state(ja)}, job {jc} {state(jc)}")
        else:
            wait_for(lambda: priority(ja) > 0, 15)  # slurm ranks the released job afresh; with no agent nothing places it
            check(f"S3 ({tag}): without the agent the released job lost its place (behind the later job)",
                  resumed.rc == 0 and priority(ja) < priority(jc),
                  f"job {ja}: place {place}, now {priority(ja)}; later job {jc}: {priority(jc)}")
    finally:
        sh("systemctl start gpujobs-agent")
        clear_queue()


def levels_order() -> None:
    """D18: waiting jobs go by level, then job id; an owner may move their own waiting job; a slurmctld restart keeps
    every place; a QOS made while slurmctld runs is usable at once."""
    clear_queue()
    try:
        blocker = submit("alice", "lv-blocker", 300, "--gpus", "4")
        wait_state(blocker, "RUNNING", 60)
        low = submit("bob", "lv-low", 60, "--gpu", "--level", "low")
        normal = submit("carol", "lv-normal", 60, "--gpu")
        high = submit("alice", "lv-high", 60, "--gpu", "--level", "high")
        later = submit("bob", "lv-normal-2", 60, "--gpu")
        want = {low: Level.LOW, normal: Level.NORMAL, high: Level.HIGH, later: Level.NORMAL}
        ready = wait_for(lambda: all(priority(j) == placed(level, j) for j, level in want.items()), 30)
        seen = {j: priority(j) for j in want}
        check("L1: the agent places waiting jobs by level, then job id (high, normal, the later normal, low), all above "
              "any priority slurm gives by itself", bool(ready) and seen[high] > seen[normal] > seen[later] > seen[low] > TOP_PRIORITY,
              str(seen))
        moved = cl("scontrol", "update", f"jobid={low}", "qos=high", user="bob")
        up = wait_for(lambda: priority(low) == placed(Level.HIGH, low), 30)
        check("L2: bob moves his own waiting job to high; the agent places it among the high jobs, ahead of the later one",
              moved.rc == 0 and bool(up) and priority(low) > priority(high) > priority(normal),
              f"rc={moved.rc} {moved.text[:120]}; {low}: {priority(low)}, {high}: {priority(high)}")
        # the cold review's case: an owner's own hold and release must not put a job above the placed ones
        cl("scontrol", "hold", later, user="bob")
        cl("scontrol", "release", later, user="bob")
        released = priority(later)
        check("L5: bob holds and releases his own waiting job: slurm ranks it afresh, behind every placed job, until the "
              "agent places it again", 0 < released <= TOP_PRIORITY < min(priority(j) for j in (low, normal, high))
              and bool(wait_for(lambda: priority(later) == placed(Level.NORMAL, later), 30)), f"released at {released}")
        before = {j: priority(j) for j in want}
        sh("systemctl stop gpujobs-agent")  # so only slurm itself can keep the order across its restart
        sh("systemctl restart slurmctld")
        wait_for(lambda: sh("scontrol ping").rc == 0 and state(blocker) == "RUNNING", 90)
        after = {j: priority(j) for j in want}
        check("L3: a slurmctld restart keeps every placed priority (slurm saves them; the agent is stopped)",
              after == before, f"before {before} after {after}")
        made = sh("sacctmgr -i add qos e2elevel")
        queued = cl("sbatch", "--qos=e2elevel", "--hold", "--wrap", "true", user="alice")
        qj = (re.search(r"Submitted batch job (\d+)", queued.out) or [None, ""])[1]
        # slurm accepts an unknown QOS name without QOS enforcement (and leaves the job with none): the check is the
        # QOS the job actually has
        qos = sh(f"squeue -h -j {qj} -o %q").out.strip() if qj else ""
        check("L4: a QOS made while slurmctld runs is the next job's QOS at once (no restart)",
              made.rc == 0 and qos == "e2elevel", f"add rc={made.rc}; job {qj} qos {qos!r}; sbatch: {queued.text[:120]}")
    finally:
        sh("systemctl start gpujobs-agent")
        clear_queue()
        sh("sacctmgr -i delete qos e2elevel; true")


# -- stage: urgent ---------------------------------------------------------------------------------------------


def stage_urgent() -> None:
    section("urgent: the admin's job pre-empts a normal job; the agent restores the order")
    clear_queue()
    n1 = submit("alice", "victim", 600, "--gpus", "4")
    wait_state(n1, "RUNNING", 60)
    n2 = submit("bob", "bystander", 600, "--gpus", "1")
    wait_for(lambda: priority(n2) == placed(Level.NORMAL, n2), 30)  # the agent places the waiting job
    out = cl("gpujobs-urgent", "--project", "e2e", "--what", "e2e urgent", "--time", "5:00", "--name", "urgent1", "--",
             *sleep_cmd(15), user="carol", timeout=120)
    uj = (re.search(r"job (\d+) submitted", out.out) or [None, ""])[1]
    check("S7: carol (admin) runs urgent.py; it names the job it will pre-empt and holds the waiting job",
          out.rc == 0 and bool(uj) and n1 in out.out and f"held ['{n2}']" in out.out, out.text[-300:])
    request = sh(f"ls {STATE}/requests/ && cat {STATE}/requests/*")
    check("S7: the restore-order request is a file owned by carol", "restore_order-" in request.out and
          sh(f"stat -c %U {STATE}/requests/restore_order-*").out.strip() == "carol", request.text[:200])
    check("S7: the held job has an URGENT_HOLD event by carol", ("carol", n2, "urgent_hold") in events(n2), str(events(n2)))
    started = wait_for(lambda: state(uj) == "RUNNING", 180, 3)
    requeued = wait_for(lambda: state(n1) == "PENDING", 60, 2)  # the victim's processes end (COMPLETING) before it is requeued
    check("S7: the urgent job pre-empts the normal job (the victim is requeued, not running)",
          bool(started) and bool(requeued), f"urgent {uj} {state(uj)}; victim {n1} {state(n1)} ({jobinfo(n1).get('Reason')})")
    check("S7: the waiting job stays held while the urgent job runs", state(n2) == "PENDING" and priority(n2) == 0,
          f"{n2}: {state(n2)} priority {priority(n2)} ({jobinfo(n2).get('Reason')})")
    wait_state(uj, "COMPLETED", 120)
    ran_first = wait_for(lambda: state(n1) == "RUNNING", 240, 3)
    n2_state = state(n2)
    never_ran = sh(f"sacct -n -X -P -j {n2} -o State,Start").out.strip()
    check("S7: after the urgent job the pre-empted job runs again BEFORE the held job (restore order; the held job has not started)",
          bool(ran_first) and n2_state == "PENDING" and "Unknown" in never_ran, f"victim {n1} {state(n1)}; bystander {n2} {n2_state}, sacct {never_ran}")
    released = wait_for(lambda: priority(n2) > 0 and sh("ls " + STATE + "/requests/ | wc -l").out.strip() == "0", 90, 3)
    log = sh("journalctl -u gpujobs-agent --no-pager | grep 'released'").out
    check("S7: the agent (not the tool) releases the held job, gives it its place back and deletes the request",
          bool(released) and n2 in log and priority(n2) == placed(Level.NORMAL, n2),
          f"{n2} priority {priority(n2)}; agent log: {log.strip().splitlines()[-1:] }")
    clear_queue()


# -- stage: service --------------------------------------------------------------------------------------------------


def stage_service() -> None:
    section("service: a service's CPU stand-in starts at once by suspending a cpu job, never a GPU job (D20)")
    clear_queue()
    flags = ("--service", "--cpus", "2")
    outsider = cl("gpujobs-submit", "--project", "e2e", "--what", "e2e outsider", "--class", "restart", "--mem", "200M",
                  *flags, "--", *sleep_cmd(5), user="alice")
    check("S20: alice, outside the service group, is refused by the tool (slurm would hold her job forever)",
          outsider.rc != 0 and "only members of gpujobs-service" in outsider.text, outsider.text[-200:])
    added = sh(f"{INSTALL} --site {SITE} service add bob")
    capped = sh(f"scontrol update PartitionName=cpu MaxCPUsPerNode={CPU_CAP}")
    counter = ["python3", "-c", "import time\nfor i in range(10**6):\n open('/tmp/e2e-frozen', 'w').write(str(i)); time.sleep(1)"]
    count = lambda: int(sh("cat /tmp/e2e-frozen 2>/dev/null || echo -1").out.strip() or -1)  # noqa: E731
    try:
        c = submit("alice", "frozen", 0, "--cpus", "2", command=counter, cls="restart")  # a resume job would be in cpu_fill (D23)
        g = submit("alice", "gpu-untouched", 600, "--gpu", "--cpus", "2")
        full = wait_for(lambda: state(c) == "RUNNING" and state(g) == "RUNNING", 90)
        w = submit("alice", "waits", 600, "--cpus", "2", cls="restart")  # the cpu cap is full: it waits, and must not take the room
        ask = cl("gpujobs-submit", "--project", "e2e", "--what", "e2e ask", "--class", "restart", "--mem", "200M", *flags,
                 "--dry-run", "--", "true", user="bob")
        room = "[submit] service room: "  # not the first line: submit.py explains the room first (D48)
        line = next((x for x in ask.out.splitlines() if x.startswith(room)), "")
        told = json.loads(line.removeprefix(room)) if line else {}
        check("S20: bob's dry run names the cpu job a service job would suspend (D9: its user is asked first)",
              told.get("starts") == "after_suspending" and [x.get("job") for x in told.get("suspends", [])] == [c],
              ask.text[:300])
        n = submit("bob", "no-consent", 25, *flags, "--no-suspend", cls="restart")
        time.sleep(12)  # two agent steps
        check("S20: with --no-suspend the service job waits and nothing is suspended",
              state(n) == "PENDING" and state(c) == "RUNNING", f"{n} {state(n)}; cpu {c} {state(c)}")
        sh(f"scancel {n}")
        s = submit("bob", "standin", 25, *flags, "--suspend", c, cls="restart")  # the node's 4 cores are all taken
        started = wait_for(lambda: state(s) == "RUNNING", 60)
        frozen = wait_state(c, "SUSPENDED", 30)
        time.sleep(3)  # slurm sends SIGTSTP, then SIGSTOP 2 s later (suspend_grace_time): the counter may tick once
        before = count()
        time.sleep(5)
        check("S20: bob, just added (install.py service add, no wait), starts a service job at once on a full node: the "
              "agent suspends alice's cpu job (its counter stops), holds her waiting one, and her GPU job keeps running",
              added.rc == 0 and capped.rc == 0 and bool(full) and bool(started) and frozen and before == count() >= 0
              and state(g) == "RUNNING" and jobinfo(s).get("Partition") == "service" and priority(w) == 0,
              f"add rc={added.rc} {added.text[-120:]}; standin {s} {state(s)} ({jobinfo(s).get('Reason')}); cpu {c} "
              f"{state(c)} counter {before}->{count()}; gpu {g} {state(g)}; waiting {w} {state(w)} priority {priority(w)}")
        ended = wait_state(s, "COMPLETED", 90)
        resumed = wait_state(c, "RUNNING", 60)
        time.sleep(4)
        after = count()
        released = wait_for(lambda: priority(w) > 0, 30)
        check("S20: when the stand-in ends the agent resumes the cpu job, which lost nothing (its counter carries on), and "
              "releases the waiting one", ended and resumed and after > before and bool(released),
              f"standin {state(s)}; cpu {state(c)} counter {before}->{after}; waiting {w} priority {priority(w)}")
    finally:
        sh("scontrol update PartitionName=cpu MaxCPUsPerNode=UNLIMITED")
        clear_queue()


# -- stage: failure ------------------------------------------------------------------------------------------------


def stage_failure() -> None:
    section("failure: a failed job writes a FAILED event and calls the notify command")
    clear_queue()
    sh("rm -f /var/tmp/harness-notify.log")
    j = submit("alice", "fails", 0, "--gpu", cls="restart", command=["python3", "-c", "raise SystemExit(3)"])
    wait_state(j, "FAILED", 90)
    seen = wait_for(lambda: ("slurm", j, "failed") in events(j), 60, 3)
    body = sh(f"cat {STATE}/events/{j}-*-failed.json").out
    check("S8: the failed job gets a FAILED event, written by the agent (owner slurm)", bool(seen) and '"state": "FAILED"' in body,
          f"{events(j)} {' '.join(body.split())[:120]}")
    note = wait_for(lambda: f"{j} FAILED alice" in sh("cat /var/tmp/harness-notify.log 2>/dev/null").out, 30, 2)
    check("S8: notify_command ran with the job in its environment", bool(note), sh("cat /var/tmp/harness-notify.log").out.strip())
    fine = submit("alice", "succeeds", 0, "--gpu", cls="restart", command=["python3", "-c", "pass"])
    wait_state(fine, "COMPLETED", 90)
    time.sleep(2 * AGENT_LOOP_S + 2)  # two agent loops: long enough to have written an event, were it going to
    check("S8: a job that completes normally writes no FAILED event", state(fine) == "COMPLETED" and not events(fine), str(events(fine)))
    oom_guard_kills()


# The run saves on SIGTERM and exits 0, as Lightning does (job 428, 2026-10-22); a second leg finishes at once.
SAVES_ON_TERM = ("import os, signal, sys, time; signal.signal(signal.SIGTERM, lambda *_: sys.exit(0)); "
                 "time.sleep(0 if int(os.environ.get('SLURM_RESTART_COUNT') or 0) else 300)")
# A stand-in for earlyoom: the unit name and the line it logs before each kill are earlyoom's own (kill.c, v1.7).
FAKE_GUARD = 'echo "sending SIGTERM to process $1 uid $(stat -c %u /proc/$1) \\"python3\\": badness 900, VmRSS 10 MiB"; kill -TERM "$1"\n'


def oom_guard_kills() -> None:
    section("failure: a run the host OOM guard killed never passes as finished")
    put("/var/tmp/fake-earlyoom.sh", FAKE_GUARD, "0755")
    for cls in ("resume", "restart"):
        j = submit("alice", f"oom-{cls}", 0, cls=cls, command=["python3", "-c", SAVES_ON_TERM])
        wait_state(j, "RUNNING", 90)
        time.sleep(2 * AGENT_LOOP_S)  # long enough for the agent to have seen the job's processes
        pid = sh("pgrep -u alice -f '^python3 -c import os, signal'").out.split()[:1]
        sh(f"systemd-run --unit=earlyoom --collect --wait /bin/sh /var/tmp/fake-earlyoom.sh {pid[0] if pid else 0}")
        leg = lambda: json.loads(sh(f"cat {STATE}/jobs/{j}.json").out or "{}").get("legs") or [{}]  # noqa: E731
        if cls == "resume":
            requeued = wait_for(lambda: jobinfo(j).get("Restarts") == "1", 60)
            finished = wait_state(j, "COMPLETED", REQUEUE_DELAY_S + 90)
            check("OOM: a killed resume job is requeued, the kill is in its record, and its next leg finishes",
                  bool(pid) and bool(requeued) and finished and leg()[0].get("killed_by", {}).get("pid") == int(pid[0]),
                  f"pid {pid} {jobinfo(j).get('JobState')} restarts {jobinfo(j).get('Restarts')} legs {leg()}")
        else:
            failed = wait_state(j, "FAILED", 60)
            check("OOM: a killed restart job fails with the wrapper's KILLED_FOR_MEMORY, not exit 0",
                  failed and jobinfo(j).get("ExitCode") == "5:0", f"{jobinfo(j).get('JobState')} {jobinfo(j).get('ExitCode')}")


# -- stage: recovery -----------------------------------------------------------------------------------------------


def job_pids(job: str) -> list[str]:
    """Pids slurm lists for the job (empty once its processes are gone)."""
    return [line.split()[0] for line in sh(f"scontrol listpids {job} 2>/dev/null").out.splitlines()[1:] if line.strip()]


def lose_the_node(job: str, *, agent: bool) -> float:
    """What a reboot does to a running job: everything stops, the job's processes are gone, the boot marker is old.

    Only the job's own processes are killed. `pkill -9 slurmstepd` would also kill the `slurmstepd infinity` helper that
    keeps slurmd's systemd scope alive, and slurmd started straight after then raced the scope's removal: in one run it
    came up without a scope and every later job died at launch ("testnode_slurmstepd.scope/cgroup.controllers: No such
    file").
    """
    pids = job_pids(job)
    sh("systemctl stop gpujobs-agent slurmd slurmctld")
    sh("kill -9 " + " ".join(pids) + "; true")
    sh(f"rm -f {STATE}/agent/boot_id")
    sh("systemctl start slurmctld slurmd")
    started = time.monotonic()
    if agent:
        sh("systemctl start gpujobs-agent")
    return started


def stage_recovery() -> None:
    section("recovery: slurm restarts")
    clear_queue()
    # S9 control: without the agent
    j = submit("alice", "reboot-control", 600, "--gpu")
    wait_state(j, "RUNNING", 60)
    t0 = lose_the_node(j, agent=False)
    time.sleep(REQUEUE_WITHIN_S + 10)  # the agent's own deadline below, with 10 s to spare
    s = jobinfo(j)
    check(f"S9 (CONTROL, agent stopped): {REQUEUE_WITHIN_S + 10} s after the restart slurm still thinks the dead job is RUNNING",
          s.get("JobState") == "RUNNING" and not job_pids(j), f"state={s.get('JobState')} pids={job_pids(j)} after {time.monotonic() - t0:.0f} s")
    sh("systemctl start gpujobs-agent")
    clear_queue()

    # S9
    j = submit("alice", "reboot", 600, "--gpu")
    wait_state(j, "RUNNING", 60)
    first = int(jobinfo(j).get("Restarts", "0"))
    t0 = lose_the_node(j, agent=True)
    requeued = wait_for(lambda: int(jobinfo(j).get("Restarts", "0")) > first, 120, 2)
    took = time.monotonic() - t0
    pending = wait_for(lambda: state(j) == "PENDING", 30, 2)
    s = jobinfo(j)
    beat = agent_json("agent.json")
    check("S9: after slurmctld+slurmd restart with the job's processes killed, the agent's boot step requeues the job at once",
          bool(requeued) and took < REQUEUE_WITHIN_S and bool(pending),
          f"{took:.0f} s after the restart: state={s.get('JobState')} reason={s.get('Reason')} restarts {first}->{s.get('Restarts')}; "
          f"agent boot_reconciled_at={beat.get('boot_reconciled_at')}")
    again = wait_for(lambda: state(j) == "RUNNING" and job_pids(j), 200, 3)
    check("S9: the requeued job starts again by itself once slurm's requeue delay is over (leg 1 has processes)", bool(again),
          f"state={state(j)} pids={job_pids(j)}")
    clear_queue()

    # S10: slurmctld only
    j = submit("alice", "ctld-only", 600, "--gpu")
    wait_state(j, "RUNNING", 60)
    pids = sorted(job_pids(j))
    before = jobinfo(j)
    sh("systemctl restart slurmctld")
    time.sleep(50)  # past the agent's 30-s settle time: it must not touch a node whose boot it has already handled
    after = jobinfo(j)
    alive = sorted(job_pids(j))
    check("S10: a slurmctld-only restart keeps the live job running (same processes, no requeue)",
          # every process from before is still there (the job may start more after its first ones: a later one is fine)
          after.get("JobState") == "RUNNING" and after.get("Restarts") == before.get("Restarts") and set(pids) <= set(alive)
          and bool(pids),
          f"state={after.get('JobState')} restarts={after.get('Restarts')} pids {pids} -> {alive}")
    clear_queue()


# -- stage: portal -----------------------------------------------------------------------------------------------

CURL = "curl -sS --max-time 60"


def login(user: str, password: str | None = None) -> tuple[bool, str]:
    jar = f"/tmp/cj-{user}"
    sh(f"rm -f {jar}")
    url = sh(f"{CURL} -L -c {jar} -b {jar} -o /dev/null -w '%{{url_effective}}' {PORTAL}/").out.strip()
    got = sh(
        f"{CURL} -L -c {jar} -b {jar} -o /tmp/login-{user}.html -w '%{{http_code}} %{{url_effective}}' "
        f"--data-urlencode login={user}@harness.test --data-urlencode password={shlex.quote(password or PASSWORDS[user])} {shlex.quote(url)}"
    ).out.strip()
    # the portal opens on the jobs page (root_uri); on a fresh install OOD first shows its 'Initialize App' page there
    code, _, landed = got.partition(" ")
    first_visit = code == "404" and "/nginx/init" in sh(f"cat /tmp/login-{user}.html").out
    return (code == "200" or first_visit) and landed.endswith("/pun/sys/gpujobs/"), f"{url.split('?')[0]} -> {got}"


def get(user: str, path: str, *extra: str) -> tuple[int, str]:
    out = sh(f"{CURL} -L -b /tmp/cj-{user} -c /tmp/cj-{user} -w '\\n%{{http_code}}' {' '.join(extra)} {shlex.quote(APP + path)}").out
    body, _, code = out.rpartition("\n")
    return int(code or 0), body


def post(user: str, path: str, origin: str | None, body: str = "{}") -> tuple[int, str]:
    hdr = f"-H {shlex.quote('Origin: ' + origin)}" if origin else ""
    out = sh(f"{CURL} -b /tmp/cj-{user} -w '\\n%{{http_code}}' -X POST -H 'Content-Type: application/json' {hdr} "
             f"-d {shlex.quote(body)} {shlex.quote(APP + path)}").out
    text, _, code = out.rpartition("\n")
    return int(code or 0), text


def stage_portal() -> None:
    section("portal: Open OnDemand over HTTPS with a local Dex account")
    clear_queue()
    anon = sh(f"{CURL} -o /dev/null -w '%{{http_code}} %{{redirect_url}}' {APP}/").out
    check("an anonymous request is sent to the login, not to the app", anon.startswith("302") and "/dex/auth" in anon, anon[:120])
    wrong, evidence = login("alice", "not-the-password")
    check("Dex local login: a wrong password does not log in", not wrong, evidence)
    for user in USERS:
        good, evidence = login(user)
        check(f"Dex local login over HTTPS: {user} logs in and lands on the jobs page (REMOTE_USER maps to Linux user {user})", good, evidence)
    # the first visit to a new app in a user's own nginx shows OOD's 'Initialize App' page
    first, body = get("alice", "/")
    check("first visit of the app in alice's per-user nginx asks to initialize it (OOD behaviour, README)",
          first == HTTPStatus.NOT_FOUND and "/nginx/init" in body, f"HTTP {first}")
    for user in USERS:
        init = sh(f"{CURL} -L -b /tmp/cj-{user} -c /tmp/cj-{user} -o /dev/null -w '%{{http_code}}' '{PORTAL}/nginx/init?redir=%2fpun%2fsys%2fgpujobs%2f'").out
        check(f"{user}: initializing the app works", init.strip() == "200", init)

    link = sh("readlink /var/www/ood/apps/sys/gpujobs; grep passenger_app_root /var/lib/ondemand-nginx/config/apps/sys/gpujobs.conf")
    page_code, page = get("alice", "/")
    check("symlinked OOD sys app: Passenger serves the app through /var/www/ood/apps/sys/gpujobs -> install_dir",
          page_code == HTTPStatus.OK and "Signed in as <strong>alice</strong>" in page and "/opt/gpujobs/slurm/ood_app" in link.out, link.text[:200])

    # Passenger runs our bin/python: put a marker in the installed launcher, restart alice's app, look
    sh("cp -p /opt/gpujobs/slurm/ood_app/bin/python /root/bin-python.orig && printf '%s\\n' '#!/bin/sh' "
       "'echo \"cwd=$PWD args=$*\" >> /tmp/passenger-python-marker' 'exec /usr/bin/python3 \"$@\"' > /opt/gpujobs/slurm/ood_app/bin/python")
    sh("rm -f /tmp/passenger-python-marker; pkill -u alice -f wsgi-loader; true")
    get("alice", "/")
    marker = wait_for(lambda: sh("cat /tmp/passenger-python-marker 2>/dev/null").out.strip(), 30, 2)
    sh("install -m 0755 /root/bin-python.orig /opt/gpujobs/slurm/ood_app/bin/python")
    check("Passenger starts the app with the app's own bin/python (a marker added to it was written, cwd = the app root)",
          bool(marker) and "cwd=/var/www/ood/apps/sys/gpujobs" in str(marker), str(marker)[:200])
    restored = sh(f"{INSTALL} --site {SITE} check")
    check("the installed launcher is back as installed (check is clean)", restored.rc == 0, restored.text[:200])
    get("alice", "/")

    # an alice job, a bob job
    aj = submit("alice", "portal-a", 600, "--gpus", "1")
    bj = submit("bob", "portal-b", 600, "--gpus", "1")
    wait_state(aj, "RUNNING", 60)
    wait_state(bj, "RUNNING", 60)
    code, jobs = get("alice", "/api/jobs")
    listed = {j["id"]: j for j in json.loads(jobs).get("jobs", [])} if code == HTTPStatus.OK else {}
    check("the app lists every user's jobs, with the project and description from the record",
          aj in listed and bj in listed and listed.get(bj, {}).get("user") == "bob" and listed.get(bj, {}).get("project") == "e2e"
          and listed.get(bj, {}).get("description") == "e2e portal-b", json.dumps(listed.get(bj, {}))[:250])
    for path, needle in (("/", "GPU jobs"), ("/history", "History"), ("/projects", "GPU-hours"), (f"/job/{aj}", "Dependencies"),
                         ("/static/app.js", "function")):
        code, body = get("alice", path)
        check(f"the app's page {path} loads (200)", code == HTTPStatus.OK and needle in body, f"HTTP {code}, {len(body)} bytes")
    code, own = get("alice", f"/job/{aj}")
    _, other = get("alice", f"/job/{bj}")
    check("S4: the app shows alice's buttons on her own job and hides them on bob's",
          'data-action="pause"' in own and 'data-action="pause"' not in other and "owner or an admin can pause" in other,
          f"own has pause button={'data-action=\"pause\"' in own}; bob's job page says who can act={'owner or an admin can pause' in other}")
    forced = post("alice", f"/api/job/{bj}/pause", PORTAL, '{"until_minutes": 60}')
    check("S4: even if the button is bypassed, a pause of bob's job through the portal is refused by slurm and bob's job runs on",
          forced[0] == HTTPStatus.OK and '"ok": false' in forced[1] and state(bj) == "RUNNING", f"HTTP {forced[0]} {forced[1][:200]}")
    code, admin_view = get("carol", f"/job/{bj}")
    check("the app shows an admin the buttons on anyone's job ('Signed in as carol (admin)')",
          'data-action="pause"' in admin_view and "<strong>carol</strong>" in admin_view and 'class="role">admin' in admin_view, f"HTTP {code}")

    # Origin / Host reach the app unchanged
    evil = post("alice", f"/api/job/{aj}/pause", "https://evil.example")
    none = post("alice", f"/api/job/{aj}/pause", None)
    check("Origin reaches the app: a foreign Origin and a missing Origin are both refused (403) and the job is untouched",
          evil[0] == HTTPStatus.FORBIDDEN and none[0] == HTTPStatus.FORBIDDEN and state(aj) == "RUNNING", f"foreign: {evil[0]} {evil[1][:90]}; none: {none[0]}")
    dry = get("alice", f"/api/job/{aj}/pause-preview")  # while it runs: a pending job's pause loses nothing
    check("the pause preview shows what a pause loses", dry[0] == HTTPStatus.OK and "resumes from its last checkpoint" in dry[1], dry[1][:160])
    ok_pause = post("alice", f"/api/job/{aj}/pause", PORTAL, '{"open_ended": true, "reason": "e2e"}')
    held = wait_for(lambda: state(aj) == "PENDING" and priority(aj) == 0, 60)
    check("Host reaches the app unchanged: a pause POST whose Origin equals the portal's host is accepted, and the job is held",
          ok_pause[0] == HTTPStatus.OK and '"ok": true' in ok_pause[1] and bool(held), f"HTTP {ok_pause[0]} {ok_pause[1][:120]}")
    check("the portal pause is recorded as alice's (the app runs as the viewing user)", ("alice", aj, "pause") in events(aj), str(events(aj)))
    ok_resume = post("alice", f"/api/job/{aj}/resume", PORTAL)
    back = wait_for(lambda: priority(aj) > 0, 40)
    check("resume through the portal releases the job", ok_resume[0] == HTTPStatus.OK and '"ok": true' in ok_resume[1] and bool(back), f"{ok_resume[1][:100]} priority={priority(aj)}")
    clear_queue()


# -- stage: github -----------------------------------------------------------------------------------------------

GITHUB_SITE = "/root/github.site.toml"
GITHUB_DIR = "/etc/gpujobs/fake-github"
GITHUB_HOST = "localhost:8443"
OFFER = "Next time you can sign in with GitHub instead, as <strong>al-ice</strong>"
OPEN_APP = f"{PORTAL}/nginx/init?redir=%2fpun%2fsys%2fgpujobs%2f"


def password_page(jar: str) -> tuple[str, str]:
    """A new browser at the portal: (the sign-in page's text, where it is)."""
    out = sh(f"rm -f {jar}; {CURL} -L -c {jar} -b {jar} -w '\\n%{{url_effective}}' {PORTAL}/").out
    text, _, url = out.rpartition("\n")
    return text, url


def github_login(account: str, jar: str) -> tuple[str, str]:
    """Press the page's GitHub button in a new browser, as GitHub user `account`: (last page, its address)."""
    sh(f"echo {account} > /run/fake-github-user")
    text, _ = password_page(jar)
    button = re.search(r'href="([^"]+)"[^>]*><span class="dex-btn-icon dex-btn-icon--github">', text)
    if not button:
        return text, "no GitHub button on the sign-in page"
    link = PORTAL + html.unescape(button[1])
    out = sh(f"{CURL} -L -c {jar} -b {jar} -w '\\n%{{url_effective}}' {shlex.quote(link)}").out
    last, _, url = out.rpartition("\n")
    if "/nginx/init" in last:  # OOD's first visit of an app
        last = sh(f"{CURL} -L -c {jar} -b {jar} '{OPEN_APP}'").out
    return last, url


def signed_in_as(jar: str) -> str:
    """Who the jobs page says the browser with `jar` is; "" when it does not get the page."""
    page = sh(f"{CURL} -L -b {jar} -c {jar} {APP}/").out
    found = re.search(r"Signed in as <strong>(\w+)</strong>", page)
    return found[1] if found else ""


def stage_github() -> None:
    section("github: GitHub sign-in beside the passwords, against a stand-in GitHub (D63)")
    sh("rm -f /home/alice/.local/state/gpujobs/signed-in-with-github")  # an earlier run of this stage on this cluster
    for user in ("alice", "bob"):  # sessions opened before GitHub is added
        login(user)
        sh(f"{CURL} -L -b /tmp/cj-{user} -c /tmp/cj-{user} -o /dev/null '{OPEN_APP}'")
    before = signed_in_as("/tmp/cj-alice")
    sh(f"cp /etc/gpujobs/portal/users.json /root/users.before; install -d -m 0755 {GITHUB_DIR}; "
       f"openssl req -x509 -newkey rsa:2048 -nodes -days 2 -keyout {GITHUB_DIR}/key.pem -out {GITHUB_DIR}/cert.pem "
       "-subj /CN=localhost -addext subjectAltName=DNS:localhost; "
       f"cp {GITHUB_DIR}/cert.pem /usr/local/share/ca-certificates/fake-github.crt; update-ca-certificates; "
       "printf 5ecret | install -m 0600 /dev/stdin /etc/gpujobs/portal/github_secret; "
       f"systemd-run --unit fake-github python3 /src/tests/integration/fake_github.py {GITHUB_DIR}/cert.pem {GITHUB_DIR}/key.pem")
    own = sh("hostname -i").out.split()[0]
    users_line = 'users_file = "/etc/gpujobs/portal/users.json"'
    site = sh(f"cat {SITE}").out  # the one the cluster was installed from, so that `check` compares like with like
    site = site.replace('auth = "dex-local"', f'auth = "dex-local"\nallow_from = ["{own}/32"]')
    site = site.replace(users_line, f'{users_line}\ngithub_client_id = "cid"\ngithub_client_secret_file = "/etc/gpujobs/portal/github_secret"\n'
                                    f'github_host = "{GITHUB_HOST}"\ngithub_root_ca = "{GITHUB_DIR}/cert.pem"')
    put(GITHUB_SITE, site)
    installer = f"{INSTALL} --site {GITHUB_SITE}"
    added = sh(f"{installer} portal-user add alice --github al-ice && {installer} portal-user add dave --github dave-gh && {installer} portal-user list")
    check("portal-user add --github: alice keeps her password, dave has GitHub only",
          added.rc == 0 and "alice@harness.test  github=al-ice\n" in added.out and "github=dave-gh  (no password)" in added.out, added.text[-300:])
    applied = sh(f"{installer} apply --component tools --component agent --component portal", timeout=900)
    clean = sh(f"{installer} check")
    check("apply with GitHub succeeds and check is clean", applied.rc == 0 and clean.rc == 0, applied.text[-200:] + clean.text[:200])

    page = get("alice", "/")[1]
    check("a session opened before GitHub was added goes on, and its page offers GitHub in one line",
          before == "alice" and "Signed in as <strong>alice</strong>" in page and OFFER in page, f"before={before} offer={OFFER in page}")
    page = get("bob", "/", "-H 'X-Gpujobs-Github-Offer: forged'")[1]
    check("someone with no registered GitHub account is offered nothing, whatever headers their browser sends",
          "<strong>bob</strong>" in page and "github-offer" not in page, page[:80])

    text, url = password_page("/tmp/cj-new")
    check("the first page is the password form, as before, with a GitHub button", "/dex/auth/local/login" in url
          and 'name="password"' in text and "Sign in with GitHub" in text and "Select another login method" not in text, url[:120])
    forged = sh(f"{CURL} -b /tmp/cj-new {shlex.quote(re.sub(r'back=[^&]*', 'back=https%3A%2F%2Fevil.example%2F', url))}").out
    links = re.findall(r'(?:href|action)="([^"]*)"', forged)
    check("a sign-in address with a foreign way back gets no button, and nothing on the page leads off this server",
          'name="password"' in forged and "Sign in with GitHub" not in forged and not any("//" in link for link in links), str(links)[:300])
    wrong, evidence = login("alice", "not-the-password")
    check("a wrong password is still refused", not wrong, evidence)
    for user in ("alice", "bob"):
        good, evidence = login(user)
        check(f"a new password sign-in still works: {user}", good and signed_in_as(f"/tmp/cj-{user}") == user, evidence)

    last, url = github_login("dave-gh", "/tmp/cj-gh-dave")
    check("GitHub sign-in of a listed account lands on the jobs page as its Linux user", signed_in_as("/tmp/cj-gh-dave") == "dave", f"{url} {last[:100]}")
    last, url = github_login("bob", "/tmp/cj-gh-stranger")
    inside = sh(f"{CURL} -b /tmp/cj-gh-stranger -o /dev/null -w '%{{http_code}} %{{redirect_url}}' {APP}/api/jobs; echo; "
                f"{CURL} -L -b /tmp/cj-gh-stranger '{OPEN_APP}'").out
    check("an unlisted GitHub account is refused with a plain page, even when its name is a Linux user's",
          "This account is not registered here" in last and signed_in_as("/tmp/cj-gh-stranger") == ""
          and inside.startswith("302 ") and "not-registered" in inside.splitlines()[0], f"{url} | {inside[:200]}")
    offered = OFFER in get("alice", "/")[1]
    github_login("al-ice", "/tmp/cj-gh-alice")
    gone = get("alice", "/")[1]
    check("once alice has signed in with GitHub, her password sessions are offered it no more",
          offered and signed_in_as("/tmp/cj-gh-alice") == "alice" and "<strong>alice</strong>" in gone and "github-offer" not in gone,
          f"offered before={offered}, after={'github-offer' in gone}")

    ports = sh("ss -Hltn '( sport = :5556 or sport = :5558 )' | awk '{print $4}'").out.split()  # its pages, its metrics
    rules = sh("systemctl show -p IPAddressDeny ondemand-dex; systemctl show -p IPAddressDeny apache2").out
    check("Dex listens on loopback only, private networks stay closed to it, and Apache's filter is unchanged",
          len({p.rsplit(':', 1)[1] for p in ports}) == len(('pages', 'metrics')) and all(p.startswith(("127.0.0.1:", "[::1]:")) for p in ports) and "192.168.0.0/16" in rules
          and "0.0.0.0/0" in rules.splitlines()[-1], f"{ports} {rules}")
    # what ondemand-dex.postinst runs on a package upgrade, then a reboot's order: Dex, Apache
    sh("/opt/ood/ood-portal-generator/sbin/update_ood_portal --rpm; systemctl restart ondemand-dex; systemctl restart apache2")
    both = login("bob")[0], signed_in_as("/tmp/cj-gh-dave")
    last, _ = github_login("al-ice", "/tmp/cj-gh-alice2")
    check("after a package upgrade's own reconfiguration and restarts: password, GitHub and open sessions all work",
          both == (True, "dave") and signed_in_as("/tmp/cj-gh-alice2") == "alice", f"{both} {last[:80]}")
    sh(f"{installer} portal-user remove dave && {installer} apply --component portal", timeout=900)
    check("removing someone ends the session they had open", signed_in_as("/tmp/cj-gh-dave") == "" and signed_in_as("/tmp/cj-gh-alice") == "alice")

    # the way back: the old users file and site file, as a rollback would
    sh("cp /root/users.before /etc/gpujobs/portal/users.json")
    undone = sh(f"{INSTALL} --site {SITE} apply --component tools --component agent --component portal", timeout=900)
    left = sh(f"{INSTALL} --site {SITE} check; ls /etc/gpujobs/portal_users.map")
    stuck = sh(f"{CURL} -L -b /tmp/cj-gh-alice {APP}/").out
    check("rolled back: a session from the GitHub period gets the page with a way out, not a bare error",
          "not registered here" in stuck and 'href="/logout"' in stuck, stuck[-200:])
    check("rolled back to passwords only: apply works, sign-in works, no user map is left",
          undone.rc == 0 and login("alice")[0] and "No such file" in left.text, undone.text[-200:] + left.text[:200])
    sh("systemctl stop fake-github; rm -f /usr/local/share/ca-certificates/fake-github.crt; update-ca-certificates --fresh")


# -- stage: proxy -------------------------------------------------------------------------------------------------

PROXY_KEY_FILE = "/etc/gpujobs/portal/proxy_key"
PROXY_SITE = "/root/proxy.site.toml"
PROBE_APP = "/var/www/ood/apps/sys/hdrprobe"
# A throwaway portal app that answers with the request headers it received (the real app has no such page).
PROBE_WSGI = """import json
def application(environ, start_response):
    headers = sorted(k for k in environ if k.startswith("HTTP_"))
    body = json.dumps({"headers": headers}).encode()
    start_response("200 OK", [("Content-Type", "application/json"), ("Content-Length", str(len(body)))])
    return [body]
"""
PROBE_MANIFEST = "---\nname: Header probe\ncategory: Test\ndescription: Echoes the request header names.\n"


def stage_proxy() -> None:
    section("proxy: the portal with no sign-in page, behind a trusted proxy's key (switches the portal from Dex)")
    sh(f"openssl rand -hex 32 | install -m 0600 /dev/stdin {PROXY_KEY_FILE}")
    key = sh(f"cat {PROXY_KEY_FILE}").out.strip()
    own = sh("hostname -i").out.split()[0]
    site = Path(HERE / "harness.site.toml").read_text()
    site = site.replace('auth = "dex-local"', f'auth = "proxy"\nallow_from = ["{own}/32"]  # the proxy: this container')
    site = site.replace('users_file = "/etc/gpujobs/portal/users.json"', f'user = "alice"\nkey_file = "{PROXY_KEY_FILE}"')
    put(PROXY_SITE, site)

    dex_before = sh("systemctl is-active ondemand-dex").out.strip()
    loose = sh(f"chmod 0644 {PROXY_KEY_FILE}; {INSTALL} --site {PROXY_SITE} apply --component portal; rc=$?; chmod 0600 {PROXY_KEY_FILE}; exit $rc")
    check("a key file others can read is refused, and nothing is applied", loose.rc != 0 and "must be root-only" in loose.text, loose.text[-200:])
    applied = sh(f"{INSTALL} --site {PROXY_SITE} apply --component portal", timeout=900)
    check("apply of the portal with auth = proxy succeeds", applied.rc == 0 and "installed" in applied.out, applied.text[-300:])
    dex_after = sh("systemctl is-active ondemand-dex; systemctl is-enabled ondemand-dex")
    check("Dex was running before and is stopped and disabled by the switch",
          dex_before == "active" and dex_after.out.split() == ["inactive", "disabled"], f"before={dex_before} after={dex_after.text}")
    apache = sh("systemctl is-active apache2")
    conf = sh("stat -c '%a %U:%G' /etc/apache2/sites-available/ood-portal.conf; "
              f"grep -c {key} /etc/apache2/sites-available/ood-portal.conf; "
              "grep -c \"sha1(req('X-Frontdoor-Key'))\" /etc/apache2/sites-available/ood-portal.conf; "
              "grep -c -i -E 'openid|oidc|\\bdex\\b' /etc/apache2/sites-available/ood-portal.conf")
    mode, wrote_key, gates, login = (conf.out.split("\n") + ["", "", "", ""])[:4]
    check("Apache is up with the allow_from restriction; the portal config is 0640 root:www-data, holds the key's digest but not the key, "
          "and has no OIDC or Dex directives", apache.out.strip() == "active" and mode == "640 root:www-data"
          and wrote_key == "0" and int(gates or 0) >= FRONTDOOR_GATES and login == "0", f"{apache.out.strip()} | {conf.text}")

    base = f"{CURL} -o /dev/null -w '%{{http_code}}'"
    app = f"{PORTAL}/pun/sys/gpujobs/api/jobs"
    none = sh(f"{base} {app}").out
    wrong = sh(f"{base} -H 'X-Frontdoor-Key: {'0' * 64}' {app}").out
    empty = sh(f"{base} -H 'X-Frontdoor-Key:' {app}").out
    public = sh(f"{base} {PORTAL}/public/favicon.ico").out
    init = sh(f"{base} {PORTAL}/nginx/init?redir=%2fpun%2fsys%2fgpujobs%2f").out
    check("no key, a wrong key and an empty key are each refused with 403, on the app, /public and /nginx",
          [none, wrong, empty, public, init] == ["403"] * 5, f"none={none} wrong={wrong} empty={empty} public={public} nginx={init}")

    keyed = f"-H 'X-Frontdoor-Key: {key}'"
    sh(f"{base} {keyed} '{PORTAL}/nginx/init?redir=%2fpun%2fsys%2fgpujobs%2f' -L")  # first visit in a restarted per-user server
    page = sh(f"{CURL} -L {keyed} -w '\\n%{{http_code}} %{{url_effective}}' {APP}/").out
    body, _, tail = page.rpartition("\n")
    check("with the key, the portal opens straight on the jobs page: no login page, no redirect to Dex",
          tail.startswith("200") and tail.endswith("/pun/sys/gpujobs/") and "Signed in as <strong>alice</strong>" in body, tail)
    code, _, jobs = sh(f"{CURL} {keyed} -w '\\n%{{http_code}}' {app}").out.rpartition("\n")[::-1]
    check("with the key, /api/jobs returns JSON, served as the configured user", code == "200" and isinstance(json.loads(jobs).get("jobs"), list),
          f"HTTP {code} {jobs[:80]}")
    # OOD runs each per-user nginx master as root, labelled with its user: "nginx: master process (alice) -c ..."
    puns = sorted(set(re.findall(r"nginx: master process \((\S+)\)", sh("ps -eo args").out)))
    check("the app runs as the configured user only (no per-user server for bob, carol or www-data was started by these requests)",
          "alice" in puns and not {"bob", "carol", "dave"} & set(puns), f"users with a per-user server: {puns}")

    # the header must not reach the app: a probe app that lists the HTTP_* variables it received
    put(f"{PROBE_APP}/manifest.yml", PROBE_MANIFEST)
    put(f"{PROBE_APP}/passenger_wsgi.py", PROBE_WSGI)
    put(f"{PROBE_APP}/bin/python", "#!/bin/sh\nexec /usr/bin/python3 \"$@\"\n", "0755")
    sh(f"{CURL} -L -o /dev/null {keyed} '{PORTAL}/nginx/init?redir=%2fpun%2fsys%2fhdrprobe%2f'")
    echoed = sh(f"{CURL} {keyed} -H 'X-Probe: kept' {PORTAL}/pun/sys/hdrprobe/").out
    seen = json.loads(echoed).get("headers", []) if echoed.startswith("{") else []
    check("the key header does not reach the app (a control header sent with it does)",
          "HTTP_X_PROBE" in seen and "HTTP_X_FRONTDOOR_KEY" not in seen, f"{echoed[:200]}")
    sh(f"rm -rf {PROBE_APP}; /opt/ood/nginx_stage/sbin/nginx_stage nginx_clean --force")


# -- stage: ssh ---------------------------------------------------------------------------------------------------

RELAY_KEY_FILE = "/etc/gpujobs/portal/relay_key"
SSH_SITE = "/root/ssh.site.toml"
RELAY = "/run/gpujobs-portal.sock"
LOCAL = "http://localhost:8080"  # what a person's browser asks for, through `LocalForward 8080 <RELAY>`


def through_relay(user: str, path: str, *extra: str) -> tuple[str, str]:
    """(HTTP status, body) of a request `user` sends to the relay socket, as their ssh forward would (the container
    has no sshd: on the Turing box sshd was measured opening the socket as the person, 2026-10-21)."""
    out = sh(f"{CURL} --unix-socket {RELAY} -L -w '\\n%{{http_code}}' {' '.join(extra)} {shlex.quote(LOCAL + path)}", user=user).out
    body, _, code = out.rpartition("\n")
    return code, body


def stage_ssh() -> None:
    section("ssh: the portal behind the relay, where the account that opens the connection is the sign-in (D19)")
    sh(f"openssl rand -hex 32 | install -m 0600 /dev/stdin {RELAY_KEY_FILE}")
    key = sh(f"cat {RELAY_KEY_FILE}").out.strip()
    site = Path(HERE / "harness.site.toml").read_text()
    site = site.replace('auth = "dex-local"', 'auth = "ssh"\nallow_from = ["127.0.0.0/8"]  # only the relay, on the box')
    site = site.replace('server_name = "testnode"', 'server_name = "localhost"')
    site = site.replace('users_file = "/etc/gpujobs/portal/users.json"', f'key_file = "{RELAY_KEY_FILE}"')
    put(SSH_SITE, site)
    put("/etc/systemd/system/gpujobs-portal-relay.service.d/99-harness-container.conf", DROPIN_DYNAMIC)
    applied = sh(f"{INSTALL} --site {SSH_SITE} apply --component tools --component agent --component portal", timeout=900)
    check("apply of the portal with auth = ssh succeeds", applied.rc == 0 and "installed" in applied.out, applied.text[-300:])
    units = sh("systemctl is-active apache2 gpujobs-portal-relay.socket").out.split()
    conf = sh("cat /etc/apache2/sites-available/ood-portal.conf").out
    check("Apache and the relay socket are up; the portal config has no TLS, holds the key's digest only, and takes the "
          "user only with the key", units == ["active", "active"] and "SSLEngine" not in conf and key not in conf
          and "SetEnvIfExpr" in conf and "X-Gpujobs-User" in conf, f"{units} | {conf.count('SetEnvIfExpr')}")

    direct = f"{CURL} -o /dev/null -w '%{{http_code}}' -H 'Host: localhost:8080' http://127.0.0.1/pun/sys/gpujobs/"
    plain, forged = sh(direct, user="bob").out, sh(f"{direct} -H 'X-Gpujobs-User: alice'", user="bob").out
    check("Apache straight, without the relay, is refused with 403 (not redirected), also with a claimed user", [plain, forged] == ["403"] * 2,
          f"plain={plain} forged={forged}")

    for user in ("alice", "bob"):
        through_relay(user, "/nginx/init?redir=%2fpun%2fsys%2fgpujobs%2f")  # first visit starts the per-user server
    pages = {user: through_relay(user, "/pun/sys/gpujobs/", "-H 'X-Gpujobs-User: carol'") for user in ("alice", "bob")}
    check("through the relay each person is signed in as themselves, with no login page, whatever user they claim",
          all(code == "200" and f"Signed in as <strong>{user}</strong>" in body  # carol may be named elsewhere (a
              and "Signed in as <strong>carol</strong>" not in body  # user filter lists everyone with jobs)
              for user, (code, body) in pages.items()), str({u: (c, b[:80]) for u, (c, b) in pages.items()}))
    code, jobs = through_relay("alice", "/pun/sys/gpujobs/api/jobs")
    check("through the relay /api/jobs returns JSON", code == "200" and isinstance(json.loads(jobs or "{}").get("jobs"), list),
          f"HTTP {code} {jobs[:80]}")
    root_code, _ = through_relay("root", "/pun/sys/gpujobs/")
    check("root is refused at the relay", root_code == "403", root_code)
    # a page that re-points its own domain at 127.0.0.1 still names that domain (DNS rebinding; review, 2026-10-21)
    rebound, _ = through_relay("alice", "/pun/sys/gpujobs/api/jobs", "-H 'Host: evil.example:8080'")
    check("a request naming any host but localhost is refused at the relay", rebound == "421", rebound)

    put(f"{PROBE_APP}/manifest.yml", PROBE_MANIFEST)
    put(f"{PROBE_APP}/passenger_wsgi.py", PROBE_WSGI)
    put(f"{PROBE_APP}/bin/python", "#!/bin/sh\nexec /usr/bin/python3 \"$@\"\n", "0755")
    through_relay("alice", "/nginx/init?redir=%2fpun%2fsys%2fhdrprobe%2f")
    _, echoed = through_relay("alice", "/pun/sys/hdrprobe/", "-H 'X-Probe: kept'")
    seen = json.loads(echoed).get("headers", []) if echoed.startswith("{") else []
    check("neither the key nor the user header reaches the app (a control header sent with them does)",
          "HTTP_X_PROBE" in seen and not {"HTTP_X_FRONTDOOR_KEY", "HTTP_X_GPUJOBS_USER"} & set(seen), echoed[:200])
    sh(f"rm -rf {PROBE_APP}; /opt/ood/nginx_stage/sbin/nginx_stage nginx_clean --force")


# -- stage: lease -------------------------------------------------------------------------------------------------

LEASE_SITE = '\n[lease]\nlease_dir = "/var/lib/gpujobs/gpu-lease"\nkeeper_user = "dave"\npython = "%s"\n'
LEASE_PYTHON = (
    "#!/bin/sh\n# stands in for an interpreter with localmodels: answers the installer's `-c` probe, then, as the keeper,\n"
    "# rewrites its heartbeat every 5 s where the real one does (gpu_jobs.keeper_state_path()); it exits if it cannot\n"
    '[ "$1" = -c ] && exit 0\n'
    "while :; do printf '{\"updated_at\": %s}\\n' \"$(date +%s)\" > /var/lib/gpujobs/keeper/keeper.json || exit 1; sleep 5; done\n"
)


def stage_lease() -> None:
    section("lease: the keeper's user unit, reached with systemctl --user --machine=USER@.host")
    site_text = sh(f"cat {SITE}").out
    put("/tmp/lease-bad.toml", site_text + LEASE_SITE % "/usr/bin/python3")
    put("/tmp/lease-good.toml", site_text + LEASE_SITE % "/usr/local/bin/harness-lease-python")
    put("/usr/local/bin/harness-lease-python", LEASE_PYTHON, "0755")
    bad = sh(f"{INSTALL} --site /tmp/lease-bad.toml apply --component lease")
    check("lease: apply refuses when lease.python cannot import localmodels.lease", bad.rc == 1 and "REFUSED" in bad.text, bad.text[:200])
    sh("loginctl enable-linger dave")
    good = sh(f"{INSTALL} --site /tmp/lease-good.toml apply --component lease", timeout=180)
    unit = sh("systemctl --user --machine=dave@.host is-enabled slurm-gpu-lease-keeper; systemctl --user --machine=dave@.host is-active slurm-gpu-lease-keeper")
    check("lease: systemctl --user --machine=dave@.host installs, enables and starts the keeper unit in dave's own systemd",
          good.rc == 0 and unit.out.split() == ["enabled", "active"], f"apply rc={good.rc} {good.text[-120:]} | {unit.text}")
    time.sleep(15)
    still = sh("systemctl --user --machine=dave@.host is-active slurm-gpu-lease-keeper").out.strip()
    owner = sh("stat -c %U /etc/systemd/user/slurm-gpu-lease-keeper.service; "
               "stat -c %U /home/dave/.config/systemd/user/default.target.wants/slurm-gpu-lease-keeper.service").out.split()
    check("lease: the unit file is root's (root never writes in dave's home), dave's own systemd enabled it, and the "
          "keeper survives the end of the installer's login session (linger)",
          still == "active" and owner == ["root", "dave"], f"{still} {owner}")
    sub = cl("env", "GPUJOBS_SITE=/tmp/lease-good.toml", "gpujobs-submit", "--project", "e2e", "--what", "lease", "--class", "restart",
             "--name", "lease", "--mem", "200M", "--gpu", "--", *sleep_cmd(3), user="bob")
    beat = sh("stat -c %U /var/lib/gpujobs/keeper/keeper.json").out.strip()
    check("lease: the installer made keeper/ writable by the keeper's user (a stand-in writes the file; the real keeper's "
          "heartbeat is read back by test_gpu_lease_keeper.py)",
          beat == "dave", beat)
    check("lease: a user other than the keeper's can submit while the keeper's heartbeat is fresh",
          "REFUSED" not in sub.text and sub.rc == 0, sub.text[:220])
    clear_queue()


# -- stage: host --------------------------------------------------------------------------------------------------

HOST_PROBE = """
import json, subprocess, sys
sys.dont_write_bytecode = True
sys.path.insert(0, %r)
import job_wrapper
raw = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,gpu_uuid", "--format=csv,noheader"],
                     capture_output=True, text=True, check=False).stdout
expected = sorted((int(l.split(",")[0]), l.split(",")[1].strip()) for l in raw.splitlines() if l.strip())
free, why = job_wrapper.card_is_free(set())
print(json.dumps({"raw": raw.strip(), "expected": expected, "found": sorted(job_wrapper.foreign_gpu_processes(set())),
                  "own": sorted(job_wrapper.foreign_gpu_processes({p for p, _ in expected})), "free": free, "why": why}))
"""


def stage_host() -> None:
    section("host: the job wrapper's foreign-process check against this machine's real nvidia-smi (read-only)")
    done = subprocess.run([sys.executable, "-I", "-B", "-c", HOST_PROBE % str(REPO / "slurm")], capture_output=True, text=True, check=False)
    try:
        r = json.loads(done.stdout)
    except ValueError:
        check("the host probe ran", False, done.stderr[-300:] or done.stdout[-300:])
        return
    found = [tuple(x) for x in r["found"]]
    expected = [tuple(x) for x in r["expected"]]
    if expected:
        check("foreign_gpu_processes parses the real nvidia-smi output (each pid with its GPU uuid)", found == expected,
              f"raw {r['raw']!r} -> {found}")
        check("card_is_free says not free while a process outside the job holds the GPU", r["free"] is False and "compute process" in r["why"], r["why"])
    else:
        # Another project's process is what makes the real output non-empty; the harness starts none on the host.
        note("host: no compute process was on the GPU during this run, so the parse of a non-empty real nvidia-smi output was NOT exercised")
        check("with the GPU idle, the real nvidia-smi output parses to no foreign process and the card is free",
              found == [] and r["free"] is True, f"raw {r['raw']!r}")


# -- stage: part_time ------------------------------------------------------------------------------------------

PT = "pt1"  # the part-time node: the compose service `part-time`, a configless slurmd
PT_MEMINFO = "/var/tmp/fake-meminfo"  # what the rendered node_check.json's meminfo_path is pointed at on pt1
PT_LOG = "/var/log/gpujobs/node_check.log"
NODE_CHECK_JSON = "/etc/gpujobs/node_check.json"
PT_SITE = "/root/pt1.site.toml"  # the site file pt1's `apply --part-time` reads: the harness file plus a [slurm] table
FAKE_SLURM = "\n[slurm]\nversion = '26.05.5'\nsha256 = '" + "ab" * 32 + "'\n"  # required by apply --part-time; the build is stubbed
COPY_WAIT_S = 90  # the agent copies pt1's state every 60 s (agent.COPY_EVERY_S)
CHECK_REASON = "gpujobs-check: "  # slurm/node_check.py REASON_PREFIX; node_check imports gpu_jobs, which needs a site file
ADMIN_REASON = "gpujobs-admin: "  # slurm/agent.py ADMIN_REASON_PREFIX
CHECK_EVERY_S = 10  # harness.site.toml [health_check] interval_s
QUIET_S = 5 * CHECK_EVERY_S  # long enough for four or five health checks to have had their say
CLOSE_GB, PUSH_GB = 6, 2  # a part-time node's default thresholds (site_config): close below, push back below
MB_PER_GB = 1000  # decimal, as node_check shows them
FREE_OK_GB, FREE_CLOSE_GB, FREE_PUSH_GB = 20, 4, 1  # the fake free memory: open, closes, pushes back too
PAGE_CLOSE_GB, PAGE_PUSH_GB, FREE_BETWEEN_GB = 8, 3, 7  # the page's thresholds, and a value only they close at
PASSES_TO_REOPEN = 3  # [health_check] reopen_after default
PUSHES_BEFORE_BAR = 2  # [health_check] pushes_before_exclude default
UNUSABLE = {"DOWN", "INVAL", "FAIL", "UNKNOWN"}
PT_APPLY = (  # the real `install.py apply --part-time pt1`, with only the pinned slurm's download and build left out
    "import sys; sys.path[:0] = ['/src/slurm/install', '/src/slurm']\n"
    "import install, components.slurm as s; s.install_release = lambda *a: []\n"
    "site, uid, gid = sys.argv[1:]\n"
    "sys.exit(install.main(['--site', site, 'apply', '--part-time', 'pt1', '--controller', 'testnode', '--slurm-uid', uid,"
    " '--slurm-gid', gid, '--i-accept-cluster-trust']))"
)
PT_EDIT_SETTINGS = (  # point pt1's entry of the rendered node_check.json at the fake meminfo
    "import json, sys; path, node, meminfo = sys.argv[1:]\n"
    "settings = json.load(open(path)); settings[node]['meminfo_path'] = meminfo; json.dump(settings, open(path, 'w'), indent=2)"
)
PT_PUSHES = (  # the events as the controller's tools read them: pt1's copied back, for jobs accounting says ran there
    "import json, gpu_jobs; print(json.dumps(sorted(({'job': e.job, 'at': e.at, **e.fields} for e in gpu_jobs.events() "
    "if e.action == 'push_back'), key=lambda e: e['at'])))"
)
PT_REMOTE_LOG = "import sys, gpu_jobs; print(gpu_jobs.remote_log(sys.argv[1], sys.argv[2]) or '')"


def ptsh(script: str, timeout: int = 300) -> Out:
    return pt("bash", "-c", script, timeout=timeout)


def set_free(gb: float) -> None:
    """The free memory pt1's health check sees. node_check reads MemAvailable in kB (1024 bytes) and shows decimal MB."""
    kb = int(gb * 1e9 / 1024)
    ptsh(f"printf 'MemTotal: 4000000 kB\\nMemAvailable: {kb} kB\\n' > {PT_MEMINFO}.new && mv {PT_MEMINFO}.new {PT_MEMINFO}")


def node_json() -> dict:
    try:
        return json.loads(sh(f"scontrol show node {PT} --json").out)["nodes"][0]
    except (ValueError, KeyError, IndexError):
        return {}


def node_reason() -> str:
    return str(node_json().get("reason") or "")


def closed_by(prefix: str) -> bool:
    info = node_json()
    return "DRAIN" in (info.get("state") or []) and str(info.get("reason") or "").startswith(prefix)


def is_open() -> bool:
    states = set(node_json().get("state") or [])
    return bool(states) and "DRAIN" not in states and not states & UNUSABLE


def pt_log() -> list[tuple[int, str]]:
    """(free MB, decisions) of each health check run on pt1, oldest first; a line is `<time> pt1 free=N MB <decisions>`."""
    found = (re.search(r"free=(\d+) MB (.*)$", line) for line in pt("cat", PT_LOG).out.splitlines())
    return [(int(m[1]), m[2]) for m in found if m]


def pt_pushes(job: str | None = None) -> list[dict]:
    """The push_back events node_check wrote on pt1 that the agent has copied back (up to COPY_WAIT_S late), oldest first."""
    try:
        found = json.loads(cl("env", "PYTHONPATH=/opt/gpujobs/slurm", "python3", "-c", PT_PUSHES).out)
    except ValueError:
        return []
    return [e for e in found if job is None or e["job"] == job]


def anywhere(name: str) -> str:
    return submit("alice", name, 600, "--anywhere")


def filler(name: str, cpus: int) -> str:
    """A restart cpu job that takes `cpus` of the full node's 4 cores, so an --anywhere job has to go to pt1."""
    return submit("alice", name, 600, "--cpus", str(cpus), cls="restart")


def runs_on(job: str, host: str, partition: str) -> bool:
    """RUNNING within 90 s, on `host`, in `partition`."""
    if not wait_state(job, "RUNNING", 90):
        return False
    info = jobinfo(job)
    return info.get("BatchHost") == host and info.get("Partition") == partition


def page_request(action: str, **fields: object) -> bool:
    """What the page's POST leaves for the agent: `requests/part_time-<node>-<ns>.json`, a file carol (an admin) owns."""
    path = f"{STATE}/requests/part_time-{PT}-$(date +%s%N).json"
    return cl("bash", "-c", f"cat > {path}", stdin=json.dumps({"action": action, **fields}), user="carol").rc == 0


def request_taken() -> bool:
    return sh(f"ls {STATE}/requests/part_time-* 2>/dev/null | wc -l").out.strip() == "0"


def user_ids(run: Callable[..., Out]) -> list[str]:
    return sorted(line.split(":")[0] + ":" + line.split(":")[2] for line in run("getent", "passwd", "slurm", "alice", "bob", "carol", "dave").out.split())


def join_part_time() -> list[tuple[str, bool, str]]:
    """Bring pt1 up with the real commands: `install.py apply --part-time pt1` on pt1, then `install.py part-time add pt1`
    on the controller, over ssh as root. The harness substitutes (README, "What the run does outside the installer"):
      - `apply --part-time` needs the pinned slurm build (a download and a compile) and the controller runs the distro's
        slurm: that one step is left out, so pt1 keeps the image's packages (the site file given to pt1 carries a made-up
        [slurm] table only so that apply accepts it).
      - the containers have no ssh or rsync: both are installed here with apt (this needs the network), root's key on the
        controller is let into pt1's root, and pt1's host key is trusted for root's BatchMode ssh.
    Returns (check, ok, evidence) for the caller to report."""
    out: list[tuple[str, bool, str]] = []
    ptsh("systemctl disable --now slurmctld slurmdbd mariadb gpujobs-db-init gpujobs-accounts-init slurmd; "
         "rm -f /etc/slurm/slurm.conf /etc/slurm/gres.conf /etc/slurm/cgroup.conf /etc/slurm/slurmdbd.conf "
         "/etc/systemd/system/slurmd.service.d/10-conf-server.conf")  # the image's bootstrap; a re-run starts clean
    ptsh("rm -rf /opt/gpujobs")  # an earlier run's symlink into /src must not be written through
    apt = "apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends"
    ours = sh(f"{apt} openssh-client rsync && install -d -m 0700 /root/.ssh && "
              "{ test -f /root/.ssh/id_ed25519 || ssh-keygen -q -t ed25519 -N '' -f /root/.ssh/id_ed25519; }", timeout=600)
    theirs = ptsh(f"{apt} openssh-server rsync && systemctl enable --now ssh && install -d -m 0700 /root/.ssh", timeout=600)
    out.append(("ssh and rsync are installed on both machines (apt, needs the network)", ours.rc == 0 and theirs.rc == 0,
                f"{ours.text[-150:]} | {theirs.text[-150:]}"))
    public = cl("cat", "/root/.ssh/id_ed25519.pub").out
    put("/root/.ssh/authorized_keys", public, "0600", run=pt)
    trusted = sh("ssh-keyscan -T 10 pt1 >> /root/.ssh/known_hosts")
    reach = sh("ssh -o BatchMode=yes pt1 true")
    out.append(("root on the controller reaches pt1 over ssh without a password", trusted.rc == 0 and reach.rc == 0, reach.text[-200:]))
    put(PT_SITE, Path(HERE / "harness.site.toml").read_text() + FAKE_SLURM, run=pt)
    ids = cl("getent", "passwd", "slurm").out.strip().split(":")
    applied = pt("python3", "-c", PT_APPLY, PT_SITE, ids[2], ids[3], timeout=900)
    out.append(("`install.py apply --part-time pt1` runs on pt1 (tools, site file, state dirs, rrsync, slurmd drop-in)",
                applied.rc == 0, applied.text[-300:]))
    added = sh(f"{INSTALL} --site {SITE} part-time add {PT}", timeout=300)
    out.append(("`install.py part-time add pt1` compares user ids, copies the munge key and installs the copy-back key",
                added.rc == 0, added.text[-300:]))
    # The rendered node_check.json points at /proc/meminfo, which in the container is the host's: edit pt1's copy to a
    # file the stage writes.
    edited = pt("python3", "-c", PT_EDIT_SETTINGS, NODE_CHECK_JSON, PT, PT_MEMINFO)
    set_free(FREE_OK_GB)
    out.append(("pt1's node_check.json (from the tools component there) is pointed at the fake meminfo", edited.rc == 0, edited.text[-200:]))
    return out


def stage_part_time() -> None:
    section("part_time: a second container as a configless part-time node; the health check, --anywhere and the page's actions")
    note("part_time: `install.py apply --part-time pt1` and `part-time add pt1` run for real, over ssh; only the pinned slurm's "
         "download and build is left out, and ssh and rsync are installed with apt; see README, \"What the run does outside the installer\"")
    up = pt("true")
    if not check("the part-time container is running (compose service part-time, hostname pt1)", up.rc == 0, up.text[:200]):
        return
    pt("useradd", "--uid", sh("id -u dave").out.strip(), "--create-home", "--shell", "/bin/bash", "dave")  # the install stage made dave here
    ours, theirs = user_ids(cl), user_ids(pt)
    check("slurm, alice, bob, carol and dave have the same ids on both machines (the check `part-time add` makes over ssh)",
          bool(ours) and ours == theirs, f"{ours} vs {theirs}")
    executable = [sh("test -x /opt/gpujobs/slurm/node_check.py").rc, pt("test", "-x", "/src/slurm/node_check.py").rc]
    check("node_check.py is executable where slurmd will run it (slurm execs HealthCheckProgram directly)", executable == [0, 0],
          f"exit statuses of test -x: installed copy on testnode {executable[0]}, repository file on pt1 {executable[1]}")
    for name, ok, evidence in join_part_time():
        if not check(name, ok, evidence):
            return
    node_files = [pt("test", "-f", "/etc/gpujobs/site.toml").rc, pt("test", "-d", f"{STATE}/jobs").rc, pt("test", "-d", f"{STATE}/remote").rc]
    stat = pt("stat", "-c", "%a", f"{STATE}/jobs").out.strip()
    check("pt1 has the site file and the sticky state directories the job wrapper needs (made by the installer)",
          node_files == [0, 0, 0] and stat == "1777", f"test exit statuses {node_files}; jobs/ mode {stat}")
    registered = wait_for(lambda: sh(f"sinfo -h -N -n {PT} -o %T").out.strip() in ("idle", "mixed", "allocated"), 150, 3)
    cache = pt("ls", "/var/spool/slurmd/conf-cache").out.split()
    check("pt1 registers with slurmctld with no slurm.conf of its own (configless: the config is in slurmd's cache)",
          bool(registered) and "slurm.conf" in cache and pt("test", "-e", "/etc/slurm/slurm.conf").rc != 0,
          f"state {sh(f'sinfo -h -N -n {PT} -o %T').out.strip()}, cache {cache}")
    check("slurmd runs node_check.py on pt1 every few seconds: its log has an allow line", bool(wait_for(
          lambda: any(d == "allow" for _, d in pt_log()), 60, 3)), str(pt_log()[-2:]))
    clear_queue()
    check("pt1 starts open (20 GB free, nothing drained it)", bool(wait_for(is_open, 60)), node_reason())

    # an --anywhere job prefers the full node; the part-time one takes it only when the full node is busy
    a = anywhere("pt-first")
    check("--anywhere: with both nodes free the job starts on the full node, in partition cpu_fill (a resume job)", runs_on(a, "testnode", "cpu_fill"), str(jobinfo(a)))
    fill = filler("pt-fill", 3)  # a restart job takes the other cores of the 4-core full node
    check("a restart cpu job fills the rest of the full node", runs_on(fill, "testnode", "cpu"), str(jobinfo(fill)))
    b1 = anywhere("pt-b1")
    if not check("--anywhere: with the full node busy the job starts on pt1, in partition part_time", runs_on(b1, PT, "part_time"), str(jobinfo(b1))):
        return
    log = Path(jobinfo(b1).get("StdOut", "")).name
    check("the agent copies pt1's job log back (remote/pt1/logs) and the page's lookup finds it for a job that ran there",
          bool(wait_for(lambda: log != "" and cl("test", "-f", f"{STATE}/remote/{PT}/logs/{log}").rc == 0, COPY_WAIT_S, 5))
          and cl("env", "PYTHONPATH=/opt/gpujobs/slurm", "python3", "-c", PT_REMOTE_LOG, b1, f"{STATE}/logs/{log}").out.strip().endswith(f"/remote/{PT}/logs/{log}"),
          f"{log}; {sh(f'ls {STATE}/remote/{PT}/logs').out[:150]}")
    time.sleep(2)  # slurm records start times in whole seconds: b2 must be strictly newer
    b2 = anywhere("pt-b2")
    check("a second --anywhere job also runs on pt1, started after the first", runs_on(b2, PT, "part_time"), str(jobinfo(b2)))

    # rule 3: below the close limit the node is drained and its jobs are left running
    set_free(FREE_CLOSE_GB)
    check("4 GB free (below 6): pt1 is drained with a gpujobs-check reason that names the memory",
          bool(wait_for(lambda: closed_by(CHECK_REASON), 60, 3)) and "4.0 GB free" in node_reason(), node_reason())
    check("a drain leaves the running jobs alone: both still RUNNING, nothing pushed back",
          state(b1) == state(b2) == "RUNNING" and not pt_pushes(), f"{state(b1)} {state(b2)} pushes {len(pt_pushes())}")

    # rule 2: below the push-back limit the newest resume job is requeued
    set_free(FREE_PUSH_GB)
    check("1 GB free (below 2): the newest resume job is requeued", bool(wait_for(lambda: state(b2) == "PENDING", 90, 2)), f"{b2}: {state(b2)}")
    pushes = wait_for(pt_pushes, COPY_WAIT_S, 5) or []  # copied back by the agent, up to a minute later
    check("it was the newest (the first push_back event names b2, not b1), with the free memory recorded",
          bool(pushes) and pushes[0]["job"] == b2 and pushes[0]["node"] == PT and pushes[0]["free_mb"] < PUSH_GB * MB_PER_GB,
          str(pushes[:1]))
    clear_queue()

    # rule 4: reopen only after three passing runs in a row
    set_free(FREE_OK_GB)
    # node_check reopens first and writes its log line last (after the report, manifest and docker sweep): wait for both
    reopened = wait_for(lambda: is_open() and any("reopen" in d for _, d in pt_log()), 120, 3)
    log = pt_log()
    last = max((i for i, (_, d) in enumerate(log) if "reopen" in d), default=-1)
    streak = 0
    while last - streak >= 0 and log[last - streak][0] >= CLOSE_GB * MB_PER_GB:
        streak += 1
    check("pt1 reopens at the third passing check in a row, not before", bool(reopened) and last >= 0 and streak == PASSES_TO_REOPEN,
          f"open with a reopen line: {bool(reopened)}; passing runs ending at the reopen line: {streak}; {log[max(last - 3, 0):last + 1]}")

    # rule 2, repeated: a job pushed twice from the same node is barred from it
    fill = filler("pt-fill4", 4)
    b3 = anywhere("pt-b3")
    wait_state(fill, "RUNNING", 60)
    if check("one job alone on pt1 (the full node is full)", runs_on(b3, PT, "part_time"), str(jobinfo(b3))):
        set_free(FREE_PUSH_GB)
        wait_for(lambda: state(b3) == "PENDING", 90, 2)
        wait_for(lambda: pt_pushes(b3), COPY_WAIT_S, 5)
        check("first push: requeued, one push_back event, not yet barred", len(pt_pushes(b3)) == 1 and jobinfo(b3).get("ExcNodeList") in ("", "(null)"),
              f"events {len(pt_pushes(b3))}; ExcNodeList {jobinfo(b3).get('ExcNodeList')}")
        set_free(FREE_OK_GB)
        back = wait_for(lambda: is_open() and state(b3) == "RUNNING", REQUEUE_DELAY_S + 150, 3)
        check("after the node reopens the pushed job runs on pt1 again (one push does not bar it)", bool(back) and jobinfo(b3).get("BatchHost") == PT,
              str(jobinfo(b3))[:200])
        set_free(FREE_PUSH_GB)
        barred = wait_for(lambda: PT in jobinfo(b3).get("ExcNodeList", ""), 90, 2)
        wait_for(lambda: len(pt_pushes(b3)) >= PUSHES_BEFORE_BAR, COPY_WAIT_S, 5)
        check("second push: the job is barred from pt1 (ExcNodeList names it) after two push_back events",
              bool(barred) and len(pt_pushes(b3)) == PUSHES_BEFORE_BAR, f"events {len(pt_pushes(b3))}; ExcNodeList {jobinfo(b3).get('ExcNodeList')}")
        set_free(FREE_OK_GB)
        wait_for(is_open, 120, 3)
        time.sleep(QUIET_S)
        check("the barred job stays PENDING though pt1 is open again (the full node is full)", state(b3) == "PENDING", f"{b3}: {state(b3)}")
    clear_queue()

    # an admin's own drain is never touched
    wait_for(is_open, 120, 3)
    hand = "maintenance by hand"
    sh(f"scontrol update NodeName={PT} State=DRAIN Reason='{hand}'")
    set_free(FREE_PUSH_GB)
    time.sleep(QUIET_S)
    check("a drain with another reason is left alone while memory is low", closed_by(hand), node_reason())
    set_free(FREE_OK_GB)
    sh(f"scontrol update NodeName={PT} State=RESUME")
    wait_for(is_open, 60, 3)

    # an urgent job waiting stops closing
    set_free(FREE_CLOSE_GB)
    closed = wait_for(lambda: closed_by(CHECK_REASON), 60, 3)
    held = cl("sbatch", "--parsable", "-p", "urgent", "--begin=now+1hour", "-J", "pt-urgent-hold", "--mem", "100M", "--wrap", "true", user="carol")
    urgent = held.out.strip().split(";")[0]
    check("an urgent job is waiting (held by --begin) while pt1 is closed for low memory", bool(closed) and urgent.isdigit() and state(urgent) == "PENDING",
          f"{held.text} {state(urgent)}")
    check("the health check reopens what it closed once an urgent job waits", bool(wait_for(is_open, 60, 3)), node_reason())
    time.sleep(QUIET_S)
    check("and keeps pt1 open at 4 GB free while the urgent job waits", is_open(), str(pt_log()[-2:]))
    sh(f"scancel {urgent}")
    check("with no urgent job waiting it closes again", bool(wait_for(lambda: closed_by(CHECK_REASON), 60, 3)), node_reason())
    set_free(FREE_OK_GB)
    wait_for(is_open, 120, 3)

    # the page's actions: request files an admin owns, carried out by the agent
    check("page: close -> the agent drains pt1 with its own reason and takes the request",
          page_request("close") and bool(wait_for(lambda: closed_by(ADMIN_REASON), 60, 3)) and bool(wait_for(request_taken, 30, 3)), node_reason())
    check("page: accept -> the agent resumes the node it closed", page_request("accept") and bool(wait_for(is_open, 60, 3)), node_reason())
    fill = filler("pt-fill4b", 4)
    b4 = anywhere("pt-b4")
    wait_state(fill, "RUNNING", 60)
    if check("a resume job runs on pt1 before 'Give me my machine back'", runs_on(b4, PT, "part_time"), str(jobinfo(b4))):
        check("page: give_back -> pt1 is closed and its resume job requeued", page_request("give_back")
              and bool(wait_for(lambda: closed_by(ADMIN_REASON) and state(b4) == "PENDING", 90, 3)),
              f"{node_reason()}; {b4}: {state(b4)}")
    page_request("accept")
    wait_for(is_open, 60, 3)
    clear_queue()
    check("page: thresholds -> the agent puts them in the node's Extra", page_request("thresholds", close_below_gb=PAGE_CLOSE_GB, push_back_below_gb=PAGE_PUSH_GB)
          and bool(wait_for(lambda: json.loads(node_json().get("extra") or "{}") == {"close_below_mb": PAGE_CLOSE_GB * MB_PER_GB, "push_back_below_mb": PAGE_PUSH_GB * MB_PER_GB}, 60, 3)),
          str(node_json().get("extra")))
    set_free(FREE_BETWEEN_GB)
    check("7 GB free closes pt1 under the page's 8 GB (the default 6 GB would not): node_check uses the Extra override",
          bool(wait_for(lambda: closed_by(CHECK_REASON), 60, 3)), node_reason())
    set_free(FREE_OK_GB)
    page_request("thresholds", close_below_gb=CLOSE_GB, push_back_below_gb=PUSH_GB)  # back to the defaults
    wait_for(is_open, 120, 3)
    clear_queue()



# SchedMD's digests (plan notes, "Facts"): the release tarballs the harness builds. By default the stage goes from the
# image's slurm through 25.05.9 to 26.05.5; UPGRADE_TO="<version>:<sha256>" goes straight to that release instead (the
# release watch's test, `slurm_release.py test`, whose image is at the running release's pin).
DEFAULT_UPGRADE = (("26.05.5", "4680cafc82b0689865c885eb703441e7ebf764896c40fd03a50f2fcb60664f68"),
                   (("25.05.9", "7be633820df896df819ac2e9f2ebd0824de509515e5fb78ba1c19da2453b39ed"),))


def upgrade_plan(value: str) -> tuple[tuple[str, str], tuple[tuple[str, str], ...]]:
    """(target, steps) from UPGRADE_TO: the default path when it is empty."""
    if not value:
        return DEFAULT_UPGRADE
    version, _, sha256 = value.partition(":")
    if not (RELEASE_VERSION.fullmatch(version) and RELEASE_SHA256.fullmatch(sha256)):
        raise SystemExit(f"UPGRADE_TO={value!r}: expected <version>:<sha256>, such as 26.11.1:<64 hex digits>")
    return (version, sha256), ()


UPGRADE_TARGET, UPGRADE_STEPS = upgrade_plan(os.environ.get("UPGRADE_TO", ""))
UPGRADE_SITE = "/tmp/upgrade.site.toml"
BACKUP_FILES = 3  # database dump, state tar, /etc/slurm tar
UPGRADE_TIMEOUT_S = 4 * 3600  # two builds and two database conversions


# -- stage: sharing ---------------------------------------------------------------------------------------------


SHARD_CARD_SHARDS = 6  # `shards` of the last fake card in harness.site.toml
SHARD_JOB_SHARDS = SHARD_CARD_SHARDS // 3  # three jobs fill the card


def shard_job(name: str, shards: int) -> str:
    """A job holding `shards` of the shared card, queued straight with sbatch as alice (the submit tool's own shard flags are
    exercised by the stages the main session adds below); returns the job id ('' if refused)."""
    done = cl("sbatch", "--parsable", "-J", name, f"--gres=shard:{shards}", "--mem=200M", "-c", "1", "--wrap", "sleep 600", user="alice")
    return done.out.strip().split(";")[0] if done.rc == 0 else ""


def whole_card_job(name: str, user: str) -> str:
    """A job asking for all four fake cards, the shared one included, queued straight with sbatch; returns the job id ('' if refused)."""
    done = cl("sbatch", "--parsable", "-J", name, "--gres=gpu:4", "--mem=200M", "-c", "1", "--wrap", "sleep 600", user=user)
    return done.out.strip().split(";")[0] if done.rc == 0 else ""


BACKFILL_WAIT_S = 75  # a backfill pass can take 30 s and a started job shows a pass later
SCHEDULER_PASSES_S = 20  # the harness slurm.conf's scheduling interval is a few seconds: this is several passes
SHARD_PARSE = """
import sys
sys.dont_write_bytecode = True
sys.path.insert(0, %r)
import gpu_jobs
print(sorted((j.job_id, j.shards, j.gpus, gpu_jobs.needs_the_card(j)) for j in gpu_jobs.read_queue() or []))
"""


def stage_sharing() -> None:
    section("sharing: one card cut into shards, several jobs on it at once")
    clear_queue()
    # E1: the daemons started with the rendered shard configuration (the install stage applied it from harness.site.toml)
    conf = sh("grep -h -E '^(GresTypes|AccountingStorageTRES)=|shard' /etc/slurm/slurm.conf /etc/slurm/gres.conf")
    node = nodes_alloc()
    check("E1: the rendered config declares shards, and the node is idle with gpu and shard in its Gres",
          "GresTypes=gpu,shard" in conf.out and "gres/shard" in conf.out and f"Name=shard Count={SHARD_CARD_SHARDS} " in conf.out
          and "State=IDLE" in node and re.search(rf"Gres=gpu:fake:4,shard:(fake:)?{SHARD_CARD_SHARDS}\b", node) is not None,
          f"{conf.text[:200]} | {node[:300]}")
    # E2: three jobs of a third of the card run at once; a fourth waits for the card, not for cores or memory
    jobs = [shard_job(f"shard{i}", SHARD_JOB_SHARDS) for i in range(3)]
    running = all(wait_state(j, "RUNNING", 60) for j in jobs if j) and all(jobs)
    fourth = shard_job("shard-wait", SHARD_JOB_SHARDS)
    waiting = bool(fourth) and bool(wait_for(lambda: jobinfo(fourth).get("Reason") == "Resources", 30))
    held = jobinfo(jobs[0]).get("TresPerNode", "") if jobs[0] else ""
    check(f"E2: three jobs of shard:{SHARD_JOB_SHARDS} run at once on one card and a fourth waits Resources",
          running and waiting, f"jobs {jobs} running={running}; fourth {fourth}: {state(fourth) if fourth else ''} "
          f"{jobinfo(fourth).get('Reason') if fourth else ''}; TresPerNode={held}; node: {nodes_alloc()[-300:]}")
    shown = sh(f"squeue --json -j {','.join(j for j in jobs if j)}")
    # the unit tests' copy, tests/slurm/fixtures/squeue_shard.json, is replaced from this by hand when the site's slurm changes
    recorded = RESULT_DIR / f"squeue_shard.{SLURM_PIN[0] or 'distro'}.json"
    recorded.parent.mkdir(parents=True, exist_ok=True)
    recorded.write_text(shown.out)
    try:  # slurm's JSON escapes the slash (`gres\/shard:2`), so compare the parsed value, not the text
        requests = {str(j["job_id"]): j.get("tres_per_node") for j in json.loads(shown.out)["jobs"]}
    except (ValueError, KeyError):
        requests = {}
    check(f"E2: squeue --json shows a shard job's request in tres_per_node (recorded to {recorded})",
          shown.rc == 0 and all(requests.get(j) == f"gres/shard:{SHARD_JOB_SHARDS}" for j in jobs), f"{requests}")
    # E7: the job layer reads slurm's own text for a shard job (the lease keeper yields to whatever `needs_the_card`, so a shard
    # job must count as card use although it holds no GPU), and the status tool names its shards
    put("/tmp/shard_parse.py", SHARD_PARSE % "/opt/gpujobs/slurm")
    parsed = sh("python3 -I -B /tmp/shard_parse.py")
    try:
        seen = {job: rest for job, *rest in ast.literal_eval(parsed.out.strip())}
    except (ValueError, SyntaxError):
        seen = {}
    listed = status_text("alice")
    check("E7: gpu_jobs reads a real shard job as shards held, no GPU, and card demand; gpujobs-status shows its shards",
          bool(jobs) and all(seen.get(j) == [SHARD_JOB_SHARDS, 0, True] for j in jobs) and f"{SHARD_JOB_SHARDS} shards" in listed,
          f"{seen} | {parsed.text[-200:]} | {listed[:300]}")
    # E3 + E4: a whole-card request waits while shards hold its card; shard jobs submitted AFTER it do not take the shards
    # freed meanwhile; it starts the moment the card is empty, ahead of them. (Four fake cards: asking for all four is what
    # needs the shared one.)
    clear_queue()
    held = [shard_job(f"shard-held{i}", SHARD_JOB_SHARDS) for i in range(3)]
    all(wait_state(j, "RUNNING", 60) for j in held if j)
    whole = whole_card_job("whole", "bob")
    late = shard_job("shard-late", SHARD_JOB_SHARDS)
    whole_while_held = state(whole)
    cl("scancel", held[0])
    wait_for(lambda: state(held[0]) in {"CANCELLED", "GONE"}, 30)  # slurm keeps a cancelled job in `scontrol show job` for a while
    time.sleep(SCHEDULER_PASSES_S)  # several scheduling passes: long enough for a queue-jumper to have started
    jumped, why = state(late), jobinfo(late).get("Reason")
    cl("scancel", held[1], held[2])
    started = wait_state(whole, "RUNNING", 90)
    # Backfill alone lets the later shard job take the freed shards ahead of the whole-card job (sched_switch shows it): the agent
    # makes it wait for that job to start (agent.py, 2a), and then slurm itself lets it go.
    check("E3: the whole-card job waits while shards hold its card", bool(whole) and whole_while_held == "PENDING",
          f"whole {whole} was {whole_while_held}")
    check("E4: a shard job submitted after the whole-card job does not take the freed shards, and the whole-card job starts first",
          jumped == "PENDING" and why == "Dependency" and started and state(late) == "PENDING", f"late was {jumped} ({why}), now {state(late)}; whole started: {started}")
    cl("scancel", whole)
    check("E4: once the whole-card job has started and gone, the shard job runs", wait_state(late, "RUNNING", 90), state(late))
    # E5: `urgent.py` against live shard jobs: it names them as in the way and slurm requeues every one of them for it
    clear_queue()
    victims = [shard_job(f"shard-victim{i}", SHARD_JOB_SHARDS) for i in range(3)]
    all(wait_state(j, "RUNNING", 60) for j in victims if j)
    out = cl("gpujobs-urgent", "--project", "e2e", "--what", "e2e urgent over shards", "--time", "5:00", "--gpus", "4",
             "--name", "urgent-shards", "--", *sleep_cmd(15), user="carol", timeout=120)
    urgent = (re.search(r"job (\d+) submitted", out.out) or [None, ""])[1]
    named = all(f"{v} shard-victim" in out.out for v in victims)  # the plan lines read `<id> <name> (...)`
    started = bool(urgent) and bool(wait_for(lambda: state(urgent) == "RUNNING", 180, 3))
    requeued = all(wait_for(lambda v=v: state(v) == "PENDING", 60, 2) for v in victims)
    check("E5: urgent.py names every running shard job as in the way, the urgent job starts, and each shard job is requeued",
          bool(urgent) and named and started and requeued,
          f"urgent {urgent} {state(urgent) if urgent else ''}; victims {[(v, state(v)) for v in victims]}; {out.text[-300:]}")
    clear_queue()


LIVE_SITE = "/etc/gpujobs/site.toml"


def low_gives_way(on: bool) -> None:
    """Turn the pause rule on or off in the installed site file (the other stages run without it)."""
    sh(f"sed -i '/^pause_lower_levels/d' {LIVE_SITE}" + (f" && sed -i '1i pause_lower_levels = true' {LIVE_SITE}" if on else "")
       + " && systemctl restart gpujobs-agent")


def stage_gives_way() -> None:
    section("gives_way: a low job on the shared card makes way for a normal one (D103)")
    clear_queue()
    low_gives_way(on=True)
    try:
        def job(name: str, level: Level, shards: int, cls: str = "resume") -> str:
            # as submit.py queues a job that shares the card, whose measured share these have none of
            done = cl("sbatch", "--parsable", "-p", "normal" if cls == "resume" else "steady", "--qos", str(level), "-J", f"e2e:{cls}:{name}",
                      f"--gres=shard:{shards}", "--mem=200M", "-c", "1", "--wrap", "sleep 600", user="alice")
            return done.out.strip().split(";")[0] if done.rc == 0 else ""

        low, equal = job("gw-low", Level.LOW, 2), job("gw-equal", Level.NORMAL, 1)
        ran = wait_state(low, "RUNNING", 60) and wait_state(equal, "RUNNING", 60)
        too_big = job("gw-too-big", Level.NORMAL, SHARD_CARD_SHARDS)
        wait_for(lambda: jobinfo(too_big).get("Reason") == "Resources", 60)
        time.sleep(SCHEDULER_PASSES_S)
        check("G1: a job that would not start all the same moves nobody", ran and state(low) == "RUNNING" == state(equal) and state(too_big) == "PENDING",
              f"low {state(low)}, equal {state(equal)}, waiting {state(too_big)} {jobinfo(too_big).get('Reason')}")
        cl("scancel", too_big)
        first = job("gw-first", Level.NORMAL, SHARD_CARD_SHARDS - 1)
        began = time.monotonic()
        started = wait_state(first, "RUNNING", 120)
        took = time.monotonic() - began
        wait_for(lambda: state(low) == "PENDING", 60)  # it may still be stopping
        log = sh("journalctl -u gpujobs-agent --since -10min --no-pager | grep -E 'requeued for job|released' | tail -5").out
        check("G2: the low job goes back in the line, the normal one starts, the other normal job is not touched",
              started and state(low) == "PENDING" and state(equal) == "RUNNING" and f"job {low} requeued for job {first}" in log,
              f"started after {took:.0f} s; low {state(low)}, equal {state(equal)}; {log}")
        free = wait_for(lambda: jobinfo(low).get("Reason") not in {"JobHeldAdmin", "JobHeldUser", "job_requeued_in_held_state"}, 60)
        check("G3: the low job is let go once the other runs, and waits for its turn", bool(free) and state(low) == "PENDING", f"{state(low)} {jobinfo(low).get('Reason')}")
        cl("scancel", first)
        again = wait_state(low, "RUNNING", 180)
        second = job("gw-second", Level.NORMAL, SHARD_CARD_SHARDS - 1)
        wait_for(lambda: jobinfo(second).get("Reason") == "Resources", 60)
        time.sleep(SCHEDULER_PASSES_S)
        check("G4: it runs again by itself, and is then left alone although another normal job waits",
              again and state(low) == "RUNNING" and state(second) == "PENDING", f"low {state(low)}, second {state(second)} {jobinfo(second).get('Reason')}")
        clear_queue()
        restarts = job("gw-restarts", Level.LOW, 2, cls="restart")
        ran = wait_state(restarts, "RUNNING", 60)
        third = job("gw-third", Level.NORMAL, SHARD_CARD_SHARDS - 1)
        wait_for(lambda: jobinfo(third).get("Reason") == "Resources", 60)
        time.sleep(SCHEDULER_PASSES_S)
        check("G5: a low job that would start again from nothing is left alone", ran and state(restarts) == "RUNNING" and state(third) == "PENDING",
              f"restarts {state(restarts)} in {jobinfo(restarts).get('Partition')}, third {state(third)} {jobinfo(third).get('Reason')}")
    finally:
        low_gives_way(on=False)
        clear_queue()


def late_shard_job_jumps(wait_s: int) -> tuple[bool, str]:
    """Whether a shard job queued AFTER a whole-card job starts in the shards freed under it (the D31 starvation), within `wait_s`."""
    clear_queue()
    held = [shard_job(f"shard-held{i}", SHARD_JOB_SHARDS) for i in range(3)]
    all(wait_state(j, "RUNNING", 60) for j in held if j)
    whole = whole_card_job("whole", "bob")
    late = shard_job("shard-late", SHARD_JOB_SHARDS)
    cl("scancel", held[0])
    jumped = bool(wait_for(lambda: state(late) == "RUNNING", wait_s, 3))
    seen = f"whole {whole} {state(whole)}; late {late} {state(late)} ({jobinfo(late).get('Reason')})"
    clear_queue()
    return jumped, seen


def plain_running_job(name: str) -> tuple[str, str]:
    """A job holding no card, running; returns (id, its start time) to compare after a `scontrol reconfigure`."""
    done = cl("sbatch", "--parsable", "-J", name, "--mem=50M", "-c", "1", "--wrap", "sleep 900", user="alice")
    job = done.out.strip().split(";")[0] if done.rc == 0 else ""
    return job, (jobinfo(job).get("StartTime", "") if job and wait_state(job, "RUNNING", 60) else "")


def untouched(job: str, started: str) -> bool:
    """The job is still the same run: running, same start time, never requeued."""
    info = jobinfo(job)
    return bool(job and started) and state(job) == "RUNNING" and info.get("StartTime") == started and info.get("Restarts") == "0"


def switch_scheduler(kind: str) -> str:
    """Change SchedulerType in the live slurm.conf and `scontrol reconfigure` (no restart); returns what slurm then reports."""
    sh(f"sed -i 's#^SchedulerType=.*#SchedulerType=sched/{kind}#' /etc/slurm/slurm.conf && scontrol reconfigure")
    time.sleep(SCHEDULER_PASSES_S)
    return sh("scontrol show config | grep -E '^SchedulerType'").out.strip()


def stage_sched_switch() -> None:
    section("sched_switch: does `scontrol reconfigure` alone change the scheduler between backfill and builtin (D31, no restart)?")
    clear_queue()
    survivor, started = plain_running_job("survivor")
    reported = switch_scheduler("backfill")
    kept = untouched(survivor, started)
    backfill_jumped, backfill_seen = late_shard_job_jumps(BACKFILL_WAIT_S)
    reported_back = switch_scheduler("builtin")
    builtin_jumped, builtin_seen = late_shard_job_jumps(BACKFILL_WAIT_S)
    check("backfill, set by reconfigure only: the later shard job takes the freed shards (the starvation D31 found)",
          backfill_jumped, f"{reported}: {backfill_seen}")
    check("builtin, set back by reconfigure only: the later shard job waits behind the whole-card job",
          not builtin_jumped, f"{reported_back}: {builtin_seen}")
    check("a job running across the first reconfigure is untouched: still running, same start time, never requeued",
          kept, f"job {survivor} started {started}: {jobinfo(survivor)}")


def stage_shards_reconfigure() -> None:
    section("shards_reconfigure: a cluster running WITHOUT shards gets them by `scontrol reconfigure` alone (the live rollout path)")
    clear_queue()
    sh("mkdir -p /root/with-shards && cp -a /etc/slurm/slurm.conf /etc/slurm/gres.conf /root/with-shards/")
    # take the shard lines out and restart, so the daemons run as they do on a box that never had sharing
    sh(r"sed -i -e 's/^GresTypes=gpu,shard/GresTypes=gpu/' -e 's#^AccountingStorageTRES=gres/gpu,gres/shard#AccountingStorageTRES=gres/gpu#' "
       r"-e 's/,shard:[0-9]*//' /etc/slurm/slurm.conf && sed -i '/Name=shard/d' /etc/slurm/gres.conf && systemctl restart slurmctld slurmd")
    wait_for(lambda: "State=IDLE" in nodes_alloc(), 90, 3)
    before = nodes_alloc()
    check("without shards: the node lists no shard resource", "shard" not in before and "State=IDLE" in before, before[:300])
    refused = shard_job("shard-before", SHARD_JOB_SHARDS)
    check("without shards: a shard request is refused", refused == "", f"job id {refused!r}")
    survivor, started = plain_running_job("survivor")
    sh("cp -a /root/with-shards/slurm.conf /root/with-shards/gres.conf /etc/slurm/ && scontrol reconfigure")
    time.sleep(SCHEDULER_PASSES_S)
    after = nodes_alloc()
    jobs = [shard_job(f"shard-new{i}", SHARD_JOB_SHARDS) for i in range(2)]
    running = all(jobs) and all(wait_state(j, "RUNNING", 60) for j in jobs)
    check("reconfigure only: the node now lists shards and two shard jobs run on the card at once",
          re.search(rf"Gres=gpu:fake:4,shard:(fake:)?{SHARD_CARD_SHARDS}\b", after) is not None and running,
          f"{after[:300]} | jobs {jobs}")
    check("reconfigure only: a job running across it is untouched (same run, never requeued)",
          untouched(survivor, started), f"job {survivor} started {started}")
    clear_queue()


# -- stage: fast_cores ------------------------------------------------------------------------------------------

FAST_SITE = "/tmp/fast_cores.site.toml"
#: The host's core kinds as the container sees them (it shares the host's CPUs and /sys): the box this harness runs on
#: has slow cores 0-4,10-14 and fast 5-9,15-19 (D46). On another host the installer refuses, and the stage says so.
FAST_CPUS, SLOW_CPUS = "5-9,15-19", "0-4,10-14"
HOST_CPUS = 20
CORES_SEEN = r"""
import os, subprocess, sys
job = sys.argv[1]
rows = subprocess.run(["scontrol", "listpids", job], capture_output=True, text=True).stdout.splitlines()[1:]
pids = [row.split()[0] for row in rows if row.split()]
for pid in pids:
    try:
        allowed = [l.split()[1] for l in open(f"/proc/{pid}/status") if l.startswith("Cpus_allowed_list")][0]
        env = open(f"/proc/{pid}/environ", "rb").read().split(b"\0")
    except OSError:
        continue
    print(allowed, any(e.startswith(b"HWLOC_XMLFILE=") for e in env))
    break
"""
CORES_PARSE = """
import sys
sys.dont_write_bytecode = True
sys.path.insert(0, %r)
import gpu_jobs
print(sorted((j.job_id, sorted(j.cores)) for j in gpu_jobs.read_queue() or []))
"""


def cores_of(job: str) -> tuple[set[int], bool]:
    """(the OS CPUs a running job's processes may use, whether HWLOC_XMLFILE is in their environment)."""
    if not wait_state(job, "RUNNING", 60):
        return set(), False
    put("/tmp/cores_seen.py", CORES_SEEN)
    out = str(wait_for(lambda: sh(f"python3 -I /tmp/cores_seen.py {job}").out.strip(), 30) or "")
    allowed, _, leaked = out.partition(" ")
    return (set(site_cpu_ids(allowed)) if allowed else set()), leaked == "True"


def site_cpu_ids(spec: str) -> list[int]:
    ids: list[int] = []
    for part in spec.split(","):
        low, _, high = part.partition("-")
        ids += range(int(low), int(high or low) + 1)
    return ids


#: F8 (17 Dec 2026): with `fill_fast_cores` the installer binds a fill resource to the fast cores through placeholder devices
#: and submit.py asks for it on every `cpu_fill` job, so they take fast cores first while free (soft binding). First proved
#: by hand edits (proof_fast_cores_for_cpu_jobs_2026-12-17); here through the installer and the tools themselves.
FILL_SITE = "/tmp/fill_fast_cores.site.toml"
FILL_RENDER = "/root/fill-render"
FILL_DEVICE = "/dev/gpujobs_fill0"  # render.FILL_DEVICE + the first slot
#: The node's fill resource as `scontrol show node` lists it: its slots (Node.fill_slots), bound to socket 1 (the fast one).
FILL_LISTED = re.compile(r"\bnic:\d+\(S:1\)")
FILL_PARSE = """
import sys
sys.dont_write_bytecode = True
sys.path.insert(0, %r)
import gpu_jobs
print(sorted((j.job_id, j.gpus, j.shards, j.bound) for j in gpu_jobs.read_queue() or []))
print(gpu_jobs.parse_gpus("gres/nic:1"), gpu_jobs.parse_shards("gres/nic:1"), gpu_jobs.parse_gpus("gres/gpu:1,gres/nic:1"))
"""


def node_gres(node: str) -> str:
    """The node's `Gres=` field as `scontrol show node` prints it."""
    m = re.search(r"\bGres=(\S+)", sh(f"scontrol show node {node} -o").out)
    return m.group(1) if m else ""


def fill_by_reconfigure(fast: set[int]) -> None:
    """F8b: the rendered files with the resource copied in and applied by `scontrol reconfigure` alone, as a live box takes
    them with jobs running: the node lists it bound to the fast socket, a job running across it is untouched, and a job
    asking for it lands on fast cores. Settles whether adding it needs a restart (it did for the hand-edited proof)."""
    survivor, started = plain_running_job("f8-survivor")
    rendered = sh(f"rm -rf {FILL_RENDER} && {INSTALL} --site {FILL_SITE} render --out {FILL_RENDER}", timeout=300)
    made = sh(f"systemd-tmpfiles --create --boot {FILL_RENDER}/etc/tmpfiles.d/gpujobs-fill.conf && stat -c %F {FILL_DEVICE}")
    copied = sh(f"cp {FILL_RENDER}/etc/slurm/slurm.conf {FILL_RENDER}/etc/slurm/gres.conf /etc/slurm/ && "
                f"{{ test ! -f {FILL_RENDER}/etc/slurm/part_time_nodes.conf || cp {FILL_RENDER}/etc/slurm/part_time_nodes.conf /etc/slurm/; }} "
                "&& scontrol reconfigure")
    listed = wait_for(lambda: FILL_LISTED.search(node_gres("testnode")), 60, 3)
    asked = submit("bob", "f8-reconf-fill3", 600, "--cpus", "3", gres="nic:1")  # the installed site file does not ask yet
    asked_cpus = cores_of(asked)[0]
    check("F8b: the resource goes live by `scontrol reconfigure` alone: bound to the fast socket, a running job untouched, "
          "a job asking for it on fast cores",
          rendered.rc == 0 and made.out.strip() == "character special file" and copied.rc == 0 and bool(listed)
          and untouched(survivor, started) and len(asked_cpus) == 3 and asked_cpus <= fast,
          f"render rc {rendered.rc}; devices {made.out.strip()!r}; reconfigure {copied.text[-120:]!r}; testnode Gres={node_gres('testnode')}; "
          f"survivor {survivor} untouched={untouched(survivor, started)}; asked {asked} on {sorted(asked_cpus)}")
    clear_queue()


def fill_apply() -> bool:
    """F8a: the installer's own apply with `fill_fast_cores`: the placeholder devices (its tmpfiles step), the resource bound to
    the fast socket, and the pre-emption bound rendered from the node's cores."""
    clear_queue()
    sh("rm -f /dev/gpujobs_fill*")  # F8b made them by hand: here the installer's own step must
    applied = sh(f"{INSTALL} --site {FILL_SITE} apply --component slurm --component agent", timeout=900)
    up = wait_for(lambda: "State=IDLE" in nodes_alloc(), 90, 3)
    device = sh(f"stat -c '%F %a' {FILL_DEVICE}").out.strip()
    preempt = sh("scontrol show config | grep -i '^PreemptParameters'").out
    return check("F8a: apply with fill_fast_cores makes the devices (character, 0600), binds the slots to the fast "
                 f"socket and sets reorder_count to the node's {HOST_CPUS} cores",
                 applied.rc == 0 and bool(up) and device == "character special file 600"
                 and bool(FILL_LISTED.search(node_gres("testnode"))) and re.search(rf"\breorder_count={HOST_CPUS}\b", preempt) is not None,
                 f"{applied.text[-150:]} | device {device!r} | testnode Gres={node_gres('testnode')} | {preempt.strip()} | "
                 f"gres.conf: {sh('grep Name=nic /etc/slurm/gres.conf').out.strip()}")


def cores_state(job: str, fast: set[int]) -> str:
    """`state cores (fast|slow|mixed)` of a job, for the evidence strings."""
    cpus, _ = cores_of(job)
    kind = "fast" if cpus and cpus <= fast else "slow" if cpus and not cpus & fast else "mixed" if cpus else "none"
    return f"{job} {state(job)} {sorted(cpus)} ({kind})"


def fill_placement(fast: set[int], slow: set[int]) -> None:
    clear_queue()
    # F8c: submit.py asks for the resource on a fill job by itself, which lands on fast cores; a restart job (cpu) on slow
    fill = submit("bob", "f8-fill3", 600, "--cpus", "3")
    restart = submit("bob", "f8-restart3", 600, "--cpus", "3", cls="restart")
    fill_cpus, restart_cpus = cores_of(fill)[0], cores_of(restart)[0]
    asks = (jobinfo(fill).get("TresPerNode"), jobinfo(restart).get("TresPerNode"))
    check("F8c: a `cpu_fill` job asks for the resource by itself and gets only fast cores; a `cpu` (restart) job does not ask "
          "and gets slow ones (F3)",
          len(fill_cpus) == 3 and fill_cpus <= fast and len(restart_cpus) == 3 and restart_cpus <= slow
          and asks[0] == "gres/nic:1" and asks[1] in (None, "", "(null)"),
          f"fill {fill} {sorted(fill_cpus)}, restart {restart} {sorted(restart_cpus)}, TresPerNode {asks}")
    clear_queue()
    # F8d: with fast cores taken the job still starts at once, on whatever is free
    blk8 = submit("bob", "f8-fast8", 600, "--cpus", "8")
    blk8_cpus = cores_of(blk8)[0]
    three = submit("bob", "f8-fill3-of-2", 600, "--cpus", "3")  # 2 fast cores free
    three_state = cores_state(three, fast)
    three_runs = state(three) == "RUNNING"
    clear_queue()
    blk8 = submit("bob", "f8-fast8-b", 600, "--cpus", "8")
    cores_of(blk8)
    five = submit("bob", "f8-fill5-of-2", 600, "--cpus", "5")
    five_state = cores_state(five, fast)
    clear_queue()
    blk8 = submit("bob", "f8-fast8-c", 600, "--cpus", "8")
    cores_of(blk8)
    twelve = submit("bob", "f8-fill12", 600, "--cpus", str(HOST_CPUS - 8))  # all that is left: more than the slow socket
    twelve_state = cores_state(twelve, fast)
    clear_queue()
    blk8 = submit("bob", "f8-fast8-d", 600, "--cpus", "8")
    blk2 = submit("bob", "f8-fast2", 600, "--cpus", "2")
    full = cores_of(blk8)[0] | cores_of(blk2)[0]
    last = submit("bob", "f8-fill3-of-0", 600, "--cpus", "3")
    last_state = cores_state(last, fast)
    last_cpus = cores_of(last)[0]
    last_runs = state(last) == "RUNNING" and len(last_cpus) == 3 and not last_cpus & fast
    check("F8d: with 8 of 10 fast cores busy, and with all 10 busy, a fill job "
          "still starts at once, on slow cores when no fast one is free",
          bool(blk8_cpus) and blk8_cpus <= fast and three_runs and "RUNNING" in five_state and "RUNNING" in twelve_state
          and full == fast and last_runs,
          f"8 busy: 3 cores -> {three_state}; 5 cores -> {five_state}; | all 10 busy ({sorted(full)}): 3 cores -> {last_state}")
    note(f"F8d shape: with 2 fast cores free (8 busy), a 3-core fill job was placed {three_state.split()[-1]}, a 5-core one {five_state.split()[-1]}; "
         f"a job as big as all that is left ({HOST_CPUS - 8} cores) got {twelve_state}")
    clear_queue()


def fill_victims(fast: set[int], slow: set[int]) -> None:
    """F8f: a GPU job bound to the whole fast socket arrives while two fill jobs hold slow cores (the lowest job ids, the
    shape where slurm's default reorder_count requeued them too) and three hold fast ones: only the three are requeued."""
    clear_queue()
    block = submit("bob", "f8-block-fast", 900, "--cpus", str(HOST_CPUS // 2))  # every fast core, so the next two go slow
    block_ok = cores_of(block)[0] == fast
    jobs = {name: submit("bob", name, 900, "--cpus", "2") for name in ("f8-slow-a", "f8-slow-b")}
    where = {name: cores_of(job)[0] for name, job in jobs.items()}
    sh(f"scancel {block}")
    wait_for(lambda: state(block) in ("GONE", "CANCELLED", "COMPLETED"), 60)
    for name in ("f8-fast-a", "f8-fast-b", "f8-fast-c"):
        jobs[name] = submit("bob", name, 900, "--cpus", "3")
        where[name] = cores_of(jobs[name])[0]
    placed_ok = block_ok and all(where[n] and where[n] <= slow for n in ("f8-slow-a", "f8-slow-b")) and all(
        where[n] and where[n] <= fast for n in jobs if n.startswith("f8-fast"))
    gpu = submit("alice", "f8-gpu-bound", 600, "--gpu", "--cpus", str(HOST_CPUS // 2))
    gpu_cpus, _ = cores_of(gpu)
    requeued = {name for name, job in jobs.items() if jobinfo(job).get("Restarts") not in (None, "0")}
    check("F8f: a GPU job bound to the fast socket requeues only the three fill jobs on fast cores, none on slow ones "
          "(reorder_count rendered from the node's cores)",
          placed_ok and gpu_cpus == fast and requeued == {"f8-fast-a", "f8-fast-b", "f8-fast-c"},
          f"holders placed as intended: {placed_ok} ({ {n: sorted(c) for n, c in where.items()} }); GPU job {gpu} on {sorted(gpu_cpus)}; "
          f"requeued: {sorted(requeued)}")
    clear_queue()


def fill_part_time() -> None:
    """F8h: a fill job also offered the part-time machines (D25) does not ask for the resource, which they do not carry
    (gres.conf(5): a resource with device files needs them on every node that has it), so it still runs there."""
    status = sh(f"sinfo -h -n {PT} -o %t").out.strip()
    if status not in ("idle", "mix"):
        note(f"F8h: {PT} is {status or 'absent'}; run the part_time stage before this one to cover a portable fill job")
        return
    clear_queue()
    full = submit("bob", "f8-full", 600, "--cpus", str(HOST_CPUS))  # every core of the full node, so the next job goes to pt1
    wait_state(full, "RUNNING", 60)
    away = anywhere("f8-anywhere")
    ran, info, gres = runs_on(away, PT, "part_time"), jobinfo(away), node_gres(PT)
    check("F8h: a fill job also offered the part-time node does not ask for the resource and runs there; the node carries none",
          ran and info.get("TresPerNode") in (None, "", "(null)") and "nic" not in gres
          and jobinfo(full).get("TresPerNode") == "gres/nic:1",
          f"{PT} Gres={gres}; job {away} {info.get('JobState')} on {info.get('BatchHost')} TresPerNode={info.get('TresPerNode')}; "
          f"full {full} {state(full)} TresPerNode={jobinfo(full).get('TresPerNode')}")
    clear_queue()


def fill_fast_first(fast: set[int], slow: set[int]) -> None:
    """F8: `cpu_fill` jobs prefer the fast cores through the fill resource; a bound GPU job takes them back."""
    section("fast_cores F8: fill jobs on the fast cores first (fill_fast_cores), through the installer and submit.py")
    put(FILL_SITE, "fill_fast_cores = true\n" + sh(f"cat {FAST_SITE}").out)
    try:
        fill_by_reconfigure(fast)
        if not fill_apply():
            return
        fill_placement(fast, slow)
        # F8e: the device rules do not touch a job without the resource (the harness runs ConstrainDevices=no: see the note)
        done = submit("bob", "f8-devnull", 60, cls="restart", command=["python3", "-c", "open('/dev/null', 'w').write('x'); print('devnull-ok')"])
        wait_state(done, "COMPLETED", 60)
        log = sh(f"cat {STATE}/logs/f8-devnull-*.log").out
        check("F8e: a job without the resource opens /dev/null and completes as before (ConstrainDevices=no here)",
              "devnull-ok" in log and state(done) == "COMPLETED", f"job {done} {state(done)}: {log.strip()[-80:]}")
        note("F8e: ConstrainDevices=yes cannot run in this container: slurmd lacks CAP_BPF/CAP_SYS_ADMIN, every job (with or without the "
             "resource) fails to launch with `load_ebpf_prog: BPF load error (Operation not permitted)`; checked on the real box instead")
        fill_victims(fast, slow)
        # F8g: what accounting and our own tools see of the resource
        clear_queue()
        job = submit("bob", "f8-acct", 600, "--cpus", "2")
        wait_state(job, "RUNNING", 60)
        put("/tmp/fill_parse.py", FILL_PARSE % "/opt/gpujobs/slurm")
        parsed = sh("python3 -I -B /tmp/fill_parse.py").out.strip().splitlines()
        alloc = str(wait_for(lambda: sh(f"sacct -X -n -P -j {job} -o alloctres").out.strip(), 30) or "")
        check("F8g: the resource is not in sacct AllocTRES and does not read as a GPU or a shard to the job layer",
              "nic" not in alloc and "gres/nic:1" in sh(f"squeue -h -j {job} -o %b").out
              and len(parsed) == 2 and f"('{job}', 0, 0, False)" in parsed[0] and parsed[1] == "0 0 1",
              f"AllocTRES {alloc!r}; squeue %b {sh(f'squeue -h -j {job} -o %b').out.strip()}; gpu_jobs: {' | '.join(parsed)[:200]}")
        fill_part_time()
    finally:
        clear_queue()



def stage_fast_cores() -> None:
    section("fast_cores: the GPU bound to the fast cores through slurmd's layout file (D46), then switched back")
    clear_queue()
    site = sh(f"cat {SITE}").out.replace("cpus = 4\n", f'cpus = {HOST_CPUS}\nfast_cpus = "{FAST_CPUS}"\n', 1)
    put(FAST_SITE, site)
    applied = sh(f"{INSTALL} --site {FAST_SITE} apply --component slurm --component agent", timeout=900)
    if not check("apply with fast_cpus succeeds (the installer checks them against this host's fastest cores)",
                 applied.rc == 0, applied.text[-400:]):
        sh(f"{INSTALL} --site {SITE} apply --component slurm --component agent", timeout=900)
        return
    wait_for(lambda: "State=IDLE" in nodes_alloc(), 90, 3)
    node = nodes_alloc()
    daemon = sh("tr '\\0' '\\n' < /proc/$(pidof slurmd)/environ | grep -c '^HWLOC_XMLFILE=/etc/slurm/core_kinds.xml$'").out.strip()
    check("F1: slurmd reads the layout: the node has 2 sockets of 10 cores, idle, and slurmd's environment names the file",
          "Sockets=2" in node and "CoresPerSocket=10" in node and "State=IDLE" in node and daemon == "1", f"{node[:300]} | env {daemon}")
    fast, slow = set(site_cpu_ids(FAST_CPUS)), set(site_cpu_ids(SLOW_CPUS))
    gpu = submit("alice", "fast-gpu", 600, "--gpu", "--cpus", "2")
    gpu_cpus, leaked = cores_of(gpu)
    check("F2: a 2-core GPU job is held to exactly 2 fast cores, and slurmd's HWLOC_XMLFILE does not reach the job",
          len(gpu_cpus) == 2 and gpu_cpus <= fast and not leaked, f"job {gpu}: {sorted(gpu_cpus)} leaked={leaked} {jobinfo(gpu).get('NumCPUs')}")
    cpu = submit("bob", "slow-cpu", 600, "--cpus", "3")
    cpu_cpus, _ = cores_of(cpu)
    check("F3: a 3-core CPU job is placed on slow cores (slurm fills the slow socket first)",
          len(cpu_cpus) == 3 and cpu_cpus <= slow, f"job {cpu}: {sorted(cpu_cpus)}")
    put("/tmp/cores_parse.py", CORES_PARSE % "/opt/gpujobs/slurm")
    parsed = sh("python3 -I -B /tmp/cores_parse.py").out
    check("F5: the job layer reads the GPU job's cores on socket 1 and the CPU job's on socket 0",
          f"('{gpu}', ['testnode:1:" in parsed and f"('{cpu}', ['testnode:0:" in parsed, parsed[:300])
    clear_queue()
    # F4: a resume CPU job holding fast cores is requeued (not killed) for a GPU job bound to them, though slow cores are free
    filler = submit("bob", "fill-slow", 900, "--cpus", "8")  # slow 0-7 of slurm's numbering
    holder = submit("bob", "hold-fast", 900, "--cpus", "10")  # 2 slow + 8 fast
    wait_state(holder, "RUNNING", 60)
    bound = submit("alice", "bound-gpu", 600, "--gpu", "--cpus", "4")
    bound_cpus, _ = cores_of(bound)
    info = jobinfo(holder)
    check("F4: the bound GPU job starts on 4 fast cores by requeueing the resume job holding them",
          len(bound_cpus) == 4 and bound_cpus <= fast and (info.get("Restarts") not in (None, "0") or info.get("JobState") == "PENDING"),
          f"gpu {bound}: {sorted(bound_cpus)}; holder {holder}: {info.get('JobState')} restarts={info.get('Restarts')}; "
          f"filler {filler}: {state(filler)}")
    clear_queue()
    # F7 (recorded, the accepted cost in D46): a cpu job (never pre-empted) placed on fast cores while the slow ones were
    # full keeps a bound GPU job waiting, though slow cores are free
    filler = submit("bob", "fill-slow-resume", 900, "--cpus", "10")  # cpu_fill: slow 0-9 of slurm's numbering
    wait_state(filler, "RUNNING", 60)
    restart = submit("bob", "cpu-on-fast", 900, "--cpus", "8", cls="restart")  # `cpu`: lands on fast cores
    restart_cpus, _ = cores_of(restart)
    waiting = submit("alice", "bound-waits", 600, "--gpu", "--cpus", "3")
    reason = wait_for(lambda: jobinfo(waiting).get("Reason") if state(waiting) == "PENDING" else None, 30)
    note(f"F7: cpu job {restart} on {sorted(restart_cpus)} (fast: {restart_cpus <= fast}); bound GPU job {waiting}: "
         f"{state(waiting)} {reason or ''}; cpu_fill job {filler}: {state(filler)}")
    clear_queue()
    fill_fast_first(fast, slow)
    back = sh(f"{INSTALL} --site {SITE} apply --component slurm --component agent", timeout=900)
    wait_for(lambda: "State=IDLE" in nodes_alloc(), 90, 3)
    gone = sh("tr '\\0' '\\n' < /proc/$(pidof slurmd)/environ | grep -c '^HWLOC_XMLFILE=' || true").out.strip()
    check("F6: taking fast_cpus out again gives one socket and a slurmd without the layout file",
          back.rc == 0 and "Sockets=1" in nodes_alloc() and gone == "0", f"{back.text[-200:]} | {nodes_alloc()[:200]} | env {gone}")


# -- stage: memory_guard ---------------------------------------------------------------------------------------

GUARD_SITE = "/tmp/memory_guard.site.toml"
GUARD_RESULT = RESULT_DIR / "memory_guard.last"
GUARD_LEVEL_GB = 99_999  # above any free memory: the one-shot pass acts as if the node were short
CARD_MIB = 1500  # fake card memory per process of a job made to be over its 200M ask
STOP_S = 2  # memory_guard.ACK_S: a wrapper acts within it
STUCK_S = 15  # memory_guard.STUCK_S
HOLD_S = 10  # memory_guard.HOLD_S: a further stop waits this long
STEP_SLACK_S = 3 * AGENT_LOOP_S  # the agent acts on a stop at its next steps
JOBS_MEMORY_GB = 3  # a full node's measured reserve for check (f): 4096 MB real, 3 GB for jobs
JOBS_MEMORY_MB = 4096 - round(JOBS_MEMORY_GB * 1e9 / 2**20)  # the MemSpecLimit slurm should report
ACK_FORGER = r"""
import json, os, pathlib, time
job = os.environ["SLURM_JOB_ID"]
stop, record = pathlib.Path("/var/lib/gpujobs/agent/stops") / f"job_{job}.json", pathlib.Path(f"/var/lib/gpujobs/jobs/{job}.json")
while True:
    if stop.exists():
        at = json.loads(stop.read_text())["at"]
        record.write_text(json.dumps({"job_id": job, "stop_ack": {"request_at": at, "at": time.time()}}))
    time.sleep(0.5)
"""


def over_its_ask(job: str) -> None:
    """Report CARD_MIB of card memory for every process of `job`: with a 200M ask it is then about 1.4 GB over."""
    put(FAKE_CARD, "".join(f"{pid}, {CARD_MIB}\n" for pid in job_pids(job)))


def stop_once(job: str) -> str:
    """One pass of the guard as slurm's user, short by construction, allowed to stop only `job`; retried through the
    hold-off left by the previous scenario's stop. Returns the pass's output."""
    argv = f"runuser -u slurm -- python3 /opt/gpujobs/slurm/memory_guard.py --once --level-gb {GUARD_LEVEL_GB} --only-job {job}"

    def decided() -> str | None:
        out = sh(argv).text
        return out if "stopping" in out or "none over" in out else None  # not "holding off"

    return str(wait_for(decided, HOLD_S + 5, 1) or sh(argv).text)


def stop_events(job: str) -> list[dict]:
    """The memory_stop events on `job` written by slurm's user (the agent), oldest first."""
    names = sh(f"stat -c '%U %n' {STATE}/events/{job}-*-memory_stop.json 2>/dev/null").out.split("\n")
    paths = sorted(line.split(" ", 1)[1] for line in names if line.startswith("slurm "))
    return [json.loads(sh(f"cat {path}").out or "{}") for path in paths]


def stage_memory_guard() -> None:
    section("memory_guard: on a unified-memory node a job over its ask (memory + card) is stopped by its wrapper, else by scancel (D44)")
    clear_queue()
    put(GUARD_SITE, sh(f"cat {SITE}").out.replace("unified_memory = false", "unified_memory = true"))
    applied = sh(f"{INSTALL} --site {GUARD_SITE} apply --component agent", timeout=300)
    watching = wait_for(lambda: "memory guard watching testnode" in sh("journalctl -u gpujobs-agent --since -2min").out, 60, 2)
    check("a unified-memory site's agent runs the memory guard on its own node", applied.rc == 0 and bool(watching),
          applied.text[-200:])
    try:
        _memory_guard_scenarios()
    finally:
        sh(f"rm -f {FAKE_CARD}")
        clear_queue()
        sh(f"{INSTALL} --site {SITE} apply --component agent", timeout=300)
    names = [name for name, _, _ in RESULTS if name.startswith("memory_guard")]
    failed = [name for name, ok, _ in RESULTS if name.startswith("memory_guard") and not ok]
    GUARD_RESULT.parent.mkdir(parents=True, exist_ok=True)
    GUARD_RESULT.write_text((f"FAIL stage memory_guard: {failed}" if failed else "PASS stage memory_guard") + "\n"
                            + "\n".join(f"{'PASS' if ok else 'FAIL'} {name}: {evidence}" for name, ok, evidence in RESULTS
                                         if name in names) + "\n" + "\n".join(f"NOTE {n}" for n in NOTES) + "\n")


def _memory_guard_scenarios() -> None:
    # (a) a resume job run by the wrapper: stopped within 2 s, requeued, recorded, and its next run sized from what it used
    job = submit("alice", "mg-resume", 600)
    wait_state(job, "RUNNING", 60)
    over_its_ask(job)
    chose = stop_once(job)
    requeued = wait_for(lambda: jobinfo(job).get("Restarts") == "1", 30, 1)
    record = json.loads(sh(f"cat {STATE}/jobs/{job}.json").out or "{}")
    ack, killed = record.get("stop_ack") or {}, (record.get("last_leg") or {}).get("killed_by") or {}
    check("memory_guard (a): the pass names the job over its ask and stops it", f"stopping {job}" in chose, chose[-300:])
    check("memory_guard (a): its wrapper acknowledged within 2 s, killed the command and recorded the stop-gap",
          bool(ack) and ack["at"] - ack["request_at"] < STOP_S and killed.get("guard") == "memory stop-gap", json.dumps(record)[:300])
    check("memory_guard (a): a resume job is requeued", bool(requeued), str(jobinfo(job))[:300])
    ended = wait_for(lambda: [e.get("ended") for e in stop_events(job)] or None, STEP_SLACK_S, 1)
    check("memory_guard (a): the agent records it once, ended by the wrapper", ended == ["by_wrapper"], str(ended))
    sized = cl("gpujobs-submit", "--project", "e2e", "--what", "x", "--class", "resume", "--resume-ok", "--name", "mg-resume",
               "--dry-run", "--", "true", user="alice").text
    check("memory_guard (a): the next --mem auto names the stop-gap and asks for at least what the run used",
          "memory stop-gap" in sized and "measured in use" in sized, sized[-300:])
    # (b) the requeued run is a new run: the old request never touches it
    sh(f"rm -f {FAKE_CARD}")
    rerun = wait_for(lambda: state(job) == "RUNNING" and jobinfo(job).get("Restarts") == "1", REQUEUE_DELAY_S + 60, 2)
    time.sleep(STEP_SLACK_S)
    check("memory_guard (b): the requeued run runs on, untouched by the earlier run's request",
          bool(rerun) and state(job) == "RUNNING" and len(stop_events(job)) == 1, str(jobinfo(job))[:200])
    sh(f"scancel {job}")
    # (c) a restart-class job fails with the memory-kill exit
    job = submit("alice", "mg-restart", 600, cls="restart")
    wait_state(job, "RUNNING", 60)
    over_its_ask(job)
    stop_once(job)
    def ended_failed() -> str | None:
        out = sh(f"sacct -X -n -P -j {job} -o State,ExitCode").out.strip()
        return out if out.startswith("FAILED") else None

    failed = wait_for(ended_failed, 30, 1)
    check("memory_guard (c): a restart job fails with the memory-kill exit (5)", str(failed).endswith(":0") and "|5:" in str(failed),
          str(failed))
    # (d) a plain sbatch job has no wrapper: scancel after 2 s; one that forges an acknowledgement: scancel after 15 s anyway
    plain, _ = plain_running_job("mg-plain")
    over_its_ask(plain)
    stop_once(plain)
    gone = wait_for(lambda: state(plain) not in ("RUNNING", "COMPLETING"), STOP_S + STEP_SLACK_S, 1)
    check("memory_guard (d): a plain sbatch job is ended by scancel", bool(gone) and
          [e.get("ended") for e in stop_events(plain)] == ["by_scancel"], f"{state(plain)} {stop_events(plain)}")
    done = cl("sbatch", "--parsable", "-J", "mg-forger", "--mem=100M", "-c", "1", "--wrap", f"python3 -c {shlex.quote(ACK_FORGER)}",
              user="bob")
    forger = done.out.strip().split(";")[0]
    wait_state(forger, "RUNNING", 60)
    over_its_ask(forger)
    stop_once(forger)
    time.sleep(STUCK_S - AGENT_LOOP_S)
    held_on = state(forger) == "RUNNING"
    gone = wait_for(lambda: state(forger) not in ("RUNNING", "COMPLETING"), 2 * STEP_SLACK_S, 1)
    check("memory_guard (d): a forged acknowledgement buys at most 15 s, then not ended and scancel",
          held_on and bool(gone) and [e.get("ended") for e in stop_events(forger)] == ["not_ended"],
          f"held on {held_on}, {state(forger)} {stop_events(forger)}")
    # (e) a job within its ask is never chosen
    sh(f"rm -f {FAKE_CARD}")
    within, _ = plain_running_job("mg-within")
    passed = stop_once(within)
    check("memory_guard (e): a job within its ask is never chosen", "none over their ask" in passed
          and sh(f"test -e {STATE}/agent/stops/job_{within}.json").rc != 0, passed[-200:])
    # (h) does a running job's slurm start time move across suspend and resume? (the run's identity)
    start = sh(f"squeue --json -j {within} | python3 -c 'import json,sys; print(json.load(sys.stdin)[\"jobs\"][0][\"start_time\"][\"number\"])'").out.strip()
    sh(f"scontrol suspend {within}; sleep 3; scontrol resume {within}; sleep 2")
    after = sh(f"squeue --json -j {within} | python3 -c 'import json,sys; print(json.load(sys.stdin)[\"jobs\"][0][\"start_time\"][\"number\"])'").out.strip()
    note(f"memory_guard (h): squeue start_time across suspend and resume: {start} -> {after} ({'unchanged' if start == after else 'MOVED'})")
    # (f) a full node's reserve goes live by reconfigure, and a running job keeps its run
    survivor, started = plain_running_job("mg-survivor")
    reserved = sh(f"cat {SITE}").out.replace("name = \"testnode\"\n", f"name = \"testnode\"\njobs_memory_gb = {JOBS_MEMORY_GB}\n", 1)
    put("/tmp/reserve.site.toml", reserved)
    sh("cp -a /etc/slurm/slurm.conf /root/slurm.conf.before-reserve")
    rendered = sh(f"{INSTALL} --site /tmp/reserve.site.toml render --out /tmp/reserve-render && cp /tmp/reserve-render/etc/slurm/slurm.conf "
                  "/etc/slurm/slurm.conf && scontrol reconfigure", timeout=120)
    time.sleep(SCHEDULER_PASSES_S)
    node = nodes_alloc()
    check("memory_guard (f): reconfigure alone applies the node's MemSpecLimit, RealMemory unchanged",
          rendered.rc == 0 and f"MemSpecLimit={JOBS_MEMORY_MB}" in node and "RealMemory=4096" in node, (rendered.text + node)[-300:])
    check("memory_guard (f): a job running across it keeps its run", untouched(survivor, started), str(jobinfo(survivor))[:200])
    # (g) what a --mem 0 job's cgroup limit is with a reserve in place (the guard reads `max` as the node's jobs memory)
    whole = cl("sbatch", "--parsable", "-J", "mg-whole", "--mem=0", "-c", "1", "--wrap", "sleep 600", user="alice").out.strip().split(";")[0]
    wait_state(whole, "RUNNING", 60)
    pid = (job_pids(whole) or ["0"])[0]
    limits = sh(f"d=/sys/fs/cgroup$(cut -d: -f3 /proc/{pid}/cgroup); while [ \"$d\" != /sys/fs/cgroup ]; do echo \"$d $(cat $d/memory.max 2>/dev/null)\"; d=$(dirname $d); done").out
    note(f"memory_guard (g): a --mem 0 job's memory.max up its cgroup path, with MemSpecLimit={JOBS_MEMORY_MB}: {' | '.join(limits.split(chr(10))[:5])}")
    sh("cp -a /root/slurm.conf.before-reserve /etc/slurm/slurm.conf && scontrol reconfigure")


# -- placement: one job, two shapes ------------------------------------------------------------------------------

PLACE_HERE = ("normal", 1, 200, 1)  # partition, cores, MB, GPUs: what the job below asks for
PLACE_MARK = "probe"  # a machine that exists nowhere: only the mark it leaves on a job is looked at
PLACE_JOB_FLAGS = ("--partition=normal", "--gres=gpu:1", "--gres-flags=enforce-binding", "--ntasks=1", "--cpus-per-task=1", "--mem=200M")
PLACE_CPU_CORES, PLACE_CPU_MB = 2, 200  # the job without a GPU below: unlike the driver shape in both
PLACE_PROBE = """\
# A placed job written by hand, with the installed code: `SHAPE` (the record.Shape of the job's own shape, as a JSON list), then
# `save`, `point JOB`, `shape JOB here|driver [SITE]`, `read JOB`, `go JOB`. A job with a GPU and one without have a folder each.
import json, subprocess, sys
sys.path.insert(0, "/opt/gpujobs/slurm")
import gpu_jobs
from outside import slurm_job
from placement import placer, record

HERE = record.Shape(*json.loads(sys.argv[1]))
ident = "e2e-placed-cpu" if HERE.cpu_only else "e2e-placed"
folder = record.folder_of(ident)
what, rest = sys.argv[2], sys.argv[3:]
if what == "save":
    folder.mkdir(parents=True, exist_ok=True)
    runs = ("cpu",) if HERE.cpu_only else ("cuda",)
    record.save_asked(folder, record.Asked(ident, "e2e", "placed", True, HERE, not HERE.cpu_only, (), {}, {}, runs, None, None, "", (), (), ""))
    record.save_state(folder, record.State())
    print(folder)
elif what == "point":
    gpu_jobs.update_sidecar(rest[0], **{gpu_jobs.PLACED: {"folder": str(folder)}})
elif what == "shape":
    words = HERE.words() if rest[1] == "here" else placer.DRIVER.words(*rest[2:])
    done = subprocess.run(["scontrol", "update", "JobId=" + rest[0], *words], capture_output=True, text=True)
    print(json.dumps({"rc": done.returncode, "said": (done.stdout + done.stderr).strip(), "words": words}))
elif what == "read":
    found = next((job for job in gpu_jobs.read_queue() or [] if job.job_id == rest[0]), None)
    print(json.dumps({name: getattr(found, name) for name in ("partition", "cpus", "mem_mb", "outside", "nowhere")} if found else {}))
elif what == "go":
    found = slurm_job.own_pause(rest[0], folder)
    print(json.dumps({"pause": str(found[0]) if found else "", "noted": found[1] if found else {}}))
    if found:
        slurm_job.end_pause(rest[0], folder)
"""


def place_probe(*words: str, shape: tuple[object, ...] = PLACE_HERE) -> Out:
    return cl("python3", "-I", "-B", "/tmp/place_probe.py", json.dumps(shape), *words, user="alice")


def probed(*words: str, shape: tuple[object, ...] = PLACE_HERE) -> dict:
    """What the probe printed; `rc` -1 and its words when it did not get that far."""
    done = place_probe(*words, shape=shape)
    try:
        return json.loads(done.out)
    except ValueError:
        return {"rc": -1, "said": done.text}


def reshape(job: str, kind: str, *site: str, shape: tuple[object, ...] = PLACE_HERE) -> dict:
    """The change the placer makes, as the job's owner; what slurm answered."""
    return probed("shape", job, kind, *site, shape=shape)


def shape_of(job: str) -> tuple[str, str, str, str, str]:
    info = jobinfo(job)
    return (info.get("Partition", ""), info.get("NumCPUs", ""), info.get("MinMemoryNode", ""), info.get("TresPerNode", ""), info.get("Extra", ""))


def asks_gpu(job: str) -> bool:
    """Whether slurm would give the job a GPU: what it requests, not the `TresPerNode` words it shows."""
    return "gres/gpu" in (re.search(r"ReqTRES=(\S*)", cl("scontrol", "show", "job", "-o", job).out) or [""])[0]


def held_job(*flags: str, command: str = "sleep 600") -> str:
    done = cl("sbatch", "--parsable", "-H", *flags, "--wrap", command, user="alice")
    return done.out.strip().split(";")[0] if done.rc == 0 else ""


def hand_in_placed(folder: str, flags: tuple[str, ...], command: str, name: str, *wrapper: str) -> Out:
    """A held job of alice's that runs `command` through the installed wrapper as a placed job; its log is `/tmp/NAME-%j.log`."""
    script = "\n".join(["#!/bin/sh", *(f"#SBATCH {flag}" for flag in (*flags, "--job-name=e2e:resume:placed", "--requeue",
                        "--open-mode=append", f"--output=/tmp/{name}-%j.log")),
                        f"exec /usr/bin/python3 /opt/gpujobs/slurm/job_wrapper.py --placed {folder} {' '.join(wrapper)} --poll 1 --sample 1 -- {command}", ""])
    put(f"/tmp/{name}.sh", script)
    return cl("sbatch", "--parsable", "-H", f"/tmp/{name}.sh", user="alice")


def held_itself(job: str) -> bool:
    """Whether the started job requeued itself and holds itself (`hold_for_a_machine`)."""
    return bool(wait_for(lambda: state(job) == "PENDING" and priority(job) == 0 and jobinfo(job).get("Restarts") == "1", 120, 2))


def stage_placement() -> None:
    section("placement: a waiting job changes what it asks slurm for, and the same job runs in either shape")
    if (found := RELEASE_VERSION.search(sh("sinfo -V").text)) and tuple(map(int, found[0].split(".")[:2])) < RESHAPES:
        note(f"placement left out: slurm {found[0]} keeps the GPU of a job that is to run elsewhere, and `gpujobs-submit` refuses such jobs on it")
        return
    clear_queue()
    put("/tmp/place_probe.py", PLACE_PROBE)
    saved = place_probe("save")
    folder = saved.out.strip()
    command = "python3 -c \"import os; print('command ran on gpu', os.environ.get('SLURM_JOB_GPUS'))\""
    done = hand_in_placed(folder, PLACE_JOB_FLAGS, command, "e2e-placed", "--needs-card")
    job = done.out.strip().split(";")[0]
    pointed = place_probe("point", job)
    here, driver = shape_of(job), ("cpu", "1", "1G", "", f"outside={PLACE_MARK}")
    check("a: an ordinary user hands in a waiting GPU job with enforce-binding", saved.rc == 0 and bool(folder) and done.rc == 0 and pointed.rc == 0
          and here[0] == "normal" and "gpu" in here[3] and asks_gpu(job) and jobinfo(job).get("GresEnforceBind") == "Yes",
          f"job {job} {here} enforce={jobinfo(job).get('GresEnforceBind')} {saved.text} {done.text} {pointed.text}")
    away = reshape(job, "driver", PLACE_MARK)
    changed = shape_of(job)
    check("a: it takes the driver shape: partition cpu, no GPU, the mark", away["rc"] == 0 and changed == driver and not asks_gpu(job), f"{changed} asks a GPU: {asks_gpu(job)}; {away}")
    back = reshape(job, "here")
    check("a: and its shape here again", back["rc"] == 0 and shape_of(job) == here and asks_gpu(job), f"{shape_of(job)} was {here}; {back}")

    bare = reshape(job, "driver")
    released = cl("scontrol", "release", job, user="alice")
    parked = held_itself(job)
    log = sh(f"cat /tmp/e2e-placed-{job}.log").out
    note_file = sh(f"cat {folder}/parked.json").out
    waiting = shape_of(job)
    check("b: started without a GPU and with no machine in its record, it holds itself and runs no command",
          bare["rc"] == 0 and released.rc == 0 and bool(parked) and "held until then" in log and "command ran" not in log
          and '"placed": true' in note_file and waiting[0] == "cpu",
          f"job {job} {state(job)} priority={priority(job)} {waiting} parked.json={note_file} log={log!r}")
    here_again = reshape(job, "here")
    ended = place_probe("go", job)
    completed = wait_state(job, "COMPLETED", 150)
    log = sh(f"cat /tmp/e2e-placed-{job}.log").out
    check("b: given its shape here and its pause ended, the same job runs its command on the GPU and completes",
          here_again["rc"] == 0 and completed and re.search(r"command ran on gpu \d", log) is not None and f"[job] {job} leg 1" in log,
          f"job {job} {state(job)} {jobinfo(job).get('Reason')}; {ended.text}; log={log[-300:]!r}")
    clear_queue()

    running = held_job(*PLACE_JOB_FLAGS)
    cl("scontrol", "release", running, user="alice")
    started = wait_state(running, "RUNNING", 60)
    before = shape_of(running)
    refused = reshape(running, "driver", PLACE_MARK)
    check("c: on a running job the change is refused as a whole", bool(started) and refused["rc"] != 0 and shape_of(running) == before
          and state(running) == "RUNNING", f"{refused['said']!r}; {before} then {shape_of(running)}")
    clear_queue()

    first, second = held_job("--mem=50M"), held_job("--mem=50M")
    put_behind = cl("scontrol", "update", f"JobId={second}", f"Dependency=after:{first}", user="alice")
    cl("scontrol", "release", second, user="alice")
    time.sleep(SCHEDULER_PASSES_S)
    held_back = (state(second), jobinfo(second).get("Reason"))
    check("d: Dependency=after:J holds a job although there is room", put_behind.rc == 0 and held_back == ("PENDING", "Dependency"),
          f"{first} held, {second} {held_back} {put_behind.text}")
    cl("scontrol", "release", first, user="alice")
    check("d: until J starts", wait_state(first, "RUNNING", 60) and wait_state(second, "RUNNING", 60), f"{state(first)} {state(second)}")
    clear_queue()
    first, second = held_job("--mem=50M"), held_job("--mem=50M")
    cl("scontrol", "update", f"JobId={second}", f"Dependency=after:{first}", user="alice")
    cl("scontrol", "release", second, user="alice")
    taken = cl("scontrol", "update", f"JobId={second}", "Dependency=", user="alice")
    check("d: Dependency= takes it away", taken.rc == 0 and wait_state(second, "RUNNING", 60) and state(first) == "PENDING",
          f"{second} {state(second)} {jobinfo(second).get('Reason')}; {first} {state(first)}; {taken.text}")
    clear_queue()
    placement_without_gpu()


def placement_without_gpu() -> None:
    """The same for a job without a GPU, whose shape only slurm's mark tells (`record.Placed.is_here`): here, a machine, or none yet."""
    partitions = sh("sinfo -h -o %R").out.split()
    fills = bool(FILL_LISTED.search(node_gres("testnode")))  # `fill_fast_cores`
    # as submit.py asks: a fill job also offered a part-time machine does not ask for the resource, so never both
    part_time = "part_time" in partitions and not fills
    partition = "cpu_fill,part_time" if part_time else "cpu_fill"
    own = (partition, PLACE_CPU_CORES, PLACE_CPU_MB, 0, 0, fills)
    note(f"placement without a GPU: partition list {partition}, fill resource asked for: {fills}")
    flags = (f"--partition={partition}", "--ntasks=1", f"--cpus-per-task={PLACE_CPU_CORES}", f"--mem={PLACE_CPU_MB}M",
             *((f"--exclude={PT}",) if part_time else ()),  # this folder and wrapper are on the first machine only
             *((f"--gres={FILL_GRES_REQUEST}",) if fills else ()))
    folder = place_probe("save", shape=own).out.strip()
    command = "python3 -c \"import os; print('command ran without a gpu:', os.environ.get('SLURM_JOB_GPUS'))\""
    done = hand_in_placed(folder, flags, command, "e2e-placed-cpu")
    job = done.out.strip().split(";")[0]
    pointed = place_probe("point", job, shape=own)

    def shown() -> tuple[tuple[str, str, str, str, str], dict]:
        return shape_of(job), probed("read", job, shape=own)

    here_shown = {"partition": partition, "cpus": PLACE_CPU_CORES, "mem_mb": PLACE_CPU_MB, "outside": "", "nowhere": False}
    driver_shown = {"partition": "cpu", "cpus": 1, "mem_mb": 1024, "outside": PLACE_MARK, "nowhere": False}
    fill_tres = f"gres/{FILL_GRES_REQUEST}" if fills else ""
    here, read = shown()
    check("no GPU a: an ordinary user hands in a waiting job without a GPU for a partition list",
          bool(folder) and done.rc == 0 and pointed.rc == 0 and read == here_shown and here[3] == fill_tres and not asks_gpu(job),
          f"job {job} {here} read={read}; {done.text} {pointed.text}")
    away = reshape(job, "driver", PLACE_MARK, shape=own)
    changed, read = shown()
    check("no GPU a: it takes the driver shape: partition cpu, 1 core, 1G, no TRES, the mark",
          away["rc"] == 0 and changed == ("cpu", "1", "1G", "", f"outside={PLACE_MARK}") and read == driver_shown and not asks_gpu(job),
          f"{changed} read={read}; {away}")
    back = reshape(job, "here", shape=own)
    again, read = shown()
    check("no GPU a: and its own shape back: partition list, cores, memory" + (", fill resource" if fills else ""),
          back["rc"] == 0 and again[:4] == here[:4] and read == here_shown, f"{again} was {here} read={read}; {back}")
    unmarked = [(again[4], read)]

    nowhere = reshape(job, "driver", NOWHERE, shape=own)
    marked, read = shown()
    released = cl("scontrol", "release", job, user="alice")
    parked = held_itself(job)
    log = sh(f"cat /tmp/e2e-placed-cpu-{job}.log").out
    note_file = sh(f"cat {folder}/parked.json").out
    check("no GPU b: started with the mark for no machine, it holds itself and runs no command",
          nowhere["rc"] == 0 and marked[4] == f"outside={NOWHERE}" and read.get("nowhere") is True and read.get("outside") == ""
          and released.rc == 0 and parked and "held until then" in log and "command ran" not in log and '"placed": true' in note_file,
          f"job {job} {state(job)} priority={priority(job)} {marked} read={read} parked.json={note_file} log={log!r}")
    here_again = reshape(job, "here", shape=own)
    again, read = shown()
    unmarked.append((again[4], read))
    check("no GPU d: after `Extra=` slurm shows no mark, after a machine's name and after the dash",
          all(extra == "" and seen.get("outside") == "" and seen.get("nowhere") is False for extra, seen in unmarked), str(unmarked))
    ended = place_probe("go", job, shape=own)
    completed = wait_state(job, "COMPLETED", 150)
    log = sh(f"cat /tmp/e2e-placed-cpu-{job}.log").out
    check("no GPU c: given its own shape back and its pause ended, the same job runs its command here without a GPU, once, and completes",
          here_again["rc"] == 0 and completed and log.count("command ran without a gpu: None") == 1  # the leg line quotes the command, not this
          and f"[job] {job} leg 1" in log, f"job {job} {state(job)} {jobinfo(job).get('Reason')}; {ended.text}; log={log[-300:]!r}")
    clear_queue()


def stage_upgrade() -> None:
    section(f"upgrade: `install.py upgrade-slurm` from the image's slurm to {UPGRADE_TARGET[0]} (last: it replaces slurm)")
    clear_queue()
    old = submit("alice", "before-upgrade", 2)
    check("before: a job completes on the old slurm, so accounting has history to keep",
          bool(old) and wait_state(old, "COMPLETED", 60) and old in sh("sacct -X -n -P -S now-7days -o JobID").out.split(), f"job {old}")
    # a job still waiting is no reason to refuse; it must come through. Held from submission: submitting and then
    # holding let it start in between on 2026-11-11, and the upgrade then rightly refused a running job.
    waiting = cl("sbatch", "--parsable", "--hold", "-J", "waits-through-upgrade", "--mem=200M", "-c", "1",
                 "--wrap", "sleep 2", user="alice").out.strip().split(";")[0]
    before = sh("sinfo -V").text
    put(UPGRADE_SITE, with_slurm_pin(sh(f"cat {SITE}").out, *UPGRADE_TARGET, UPGRADE_STEPS))
    done = sh(f"{INSTALL} upgrade-slurm --site {UPGRADE_SITE}", timeout=UPGRADE_TIMEOUT_S)
    done.rc and print(done.text[-4000:])  # the failing step and apt's own message, which the check below shortens
    check("upgrade-slurm exits 0 after both steps", done.rc == 0, done.text[-330:])
    after = sh("sinfo -V").text
    check("slurm now reports the site file's release", UPGRADE_TARGET[0] in after and before != after, f"{before} -> {after}")
    backups = sh("ls -d /var/backups/gpujobs/slurm-*/slurm_acct_db.sql /var/backups/gpujobs/slurm-*/state_save.tar.gz "
                 "/var/backups/gpujobs/slurm-*/etc_slurm.tar.gz")
    check("the backup folder holds the database dump and both tarballs", backups.rc == 0 and len(backups.out.split()) == BACKUP_FILES, backups.text)
    kept = sh("sacct -X -n -P -S now-7days -o JobID").out.split()
    check("accounting still lists the job from before the upgrade", old in kept, " ".join(kept))
    new = submit("alice", "after-upgrade", 2)
    held = state(waiting) == "PENDING"
    sh(f"scontrol release {waiting}")
    check("a job submitted after the upgrade, and one held through it, run to completion",
          bool(new) and held and wait_state(new, "COMPLETED", 90) and wait_state(waiting, "COMPLETED", 90),
          f"jobs {new} and {waiting} (held through the upgrade: {held})")


# -- stage: pools ----------------------------------------------------------------------------------------------
# Two pools: testnode (the harness's) lends; pt1 is made a pool of its own from the README's words alone. The account lent is
# a stand-in Colab account: a `colab` command and Google's library of our own, whose machine is a second sshd on testnode.

LENDER, BORROWER, OUTSIDER = "carol", "alice", "bob"
ACCOUNT = "standin"
LENT = f"{ACCOUNT}@{LENDER}"
FIRST_POOL = "first"  # what the second pool calls the first
LOAN_CREDIT = 5
STANDIN_TOOL = "/opt/standin/bin/colab"
STANDIN_KEYS = "/var/lib/standin/keys"  # who may log in on the stand-in machine: what the tool's ssh was given
STANDIN_PORT = 2222
STANDIN_SSHD = "/etc/ssh/standin_sshd_config"
STANDIN_SSHD_CONFIG = f"""Port {STANDIN_PORT}
ListenAddress 127.0.0.1
HostKey /etc/ssh/ssh_host_ed25519_key
PidFile /run/standin-sshd.pid
PermitRootLogin prohibit-password
PasswordAuthentication no
UsePAM yes
AuthorizedKeysFile {STANDIN_KEYS}
StrictModes no
SetEnv PATH=/opt/standin/machine:/usr/local/bin:/usr/bin:/bin TBE_RUNTIME_ADDR=127.0.0.1:1
Subsystem sftp internal-sftp
"""
STANDIN_GPU = '#!/bin/sh\ncase "$*" in *name*) echo "Tesla T4" ;; *) echo 0 ;; esac\n'
STANDIN_COMMAND = f"""#!/usr/bin/python3
import os, select, socket, sys
from colab_cli.common import state
args = sys.argv[1:]
if args[0] != "ssh" or "--proxy-mode" not in args:
    sys.exit("the stand-in knows only `ssh --proxy-mode`")
if not state.store.get(args[args.index("-s") + 1]):
    sys.exit("no such session")
# the machine lets in the key it is given, else the caller's own
given = args[args.index("--identity") + 1] if "--identity" in args else os.path.expanduser("~/.ssh/id_ed25519.pub")
with open(given) as key, open("{STANDIN_KEYS}", "a") as keys:
    keys.write(key.read().strip() + "\\n")
machine = socket.create_connection(("127.0.0.1", {STANDIN_PORT}))
open_ends = [0, machine]
while True:
    for end in select.select(open_ends, [], [])[0]:
        piece = os.read(0, 65536) if end == 0 else machine.recv(65536)
        if not piece:
            if end != 0:
                sys.exit(0)
            machine.shutdown(socket.SHUT_WR)
            open_ends.remove(0)
        elif end == 0:
            machine.sendall(piece)
        else:
            while piece:
                piece = piece[os.write(1, piece):]
"""
#: The calls `slurm/outside/colab_tool.py` makes into Google's library; what is open is kept in the calling user's home.
STANDIN_LIBRARY = {
    "__init__.py": "",
    "utils.py": "def get_status_code(error):\n    return getattr(error, 'status', 0)\n",
    "state.py": """
from dataclasses import asdict, dataclass


@dataclass
class SessionState:
    name: str
    token: str
    url: str
    endpoint: str
    token_expires_at: str
    variant: str
    accelerator: str
    machine_shape: str
""",
    "client.py": """
from enum import Enum


class Variant(Enum):
    DEFAULT = "DEFAULT"
    GPU = "GPU"
    TPU = "TPU"


class Accelerator(Enum):
    NONE = "NONE"
    T4 = "T4"


class Shape(Enum):
    STANDARD = "SHAPE_STANDARD"


def resolve_assign_shape(accelerator):
    return Shape.STANDARD


class ColabRequestError(Exception):
    status = 0


class TooManyAssignmentsError(Exception):
    pass


class RuntimeProxyInfo:
    def __init__(self, endpoint):
        self.token, self.url = "token-" + endpoint, "http://127.0.0.1:1"

    def expires_at(self):
        return "2999-01-01T00:00:00+00:00"


class Assignment:
    def __init__(self, endpoint):
        self.endpoint, self.runtime_proxy_info = endpoint, RuntimeProxyInfo(endpoint)
""",
    "common.py": """
import json
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

from colab_cli.client import Assignment
from colab_cli.state import SessionState

KEPT = Path.home() / ".standin-colab.json"


def _read():
    return json.loads(KEPT.read_text()) if KEPT.exists() else {"open": [], "sessions": {}}


def _write(kept):
    KEPT.write_text(json.dumps(kept))


class Client:
    def get_consumption_user_info(self):
        open_now = len(_read()["open"])
        return SimpleNamespace(paid_compute_units_balance=100.0, consumption_rate_hourly=1.3 * open_now, assignments_count=open_now)

    def assign(self, ident, **kind):
        kept, endpoint = _read(), "standin-" + ident.hex[:12]
        if endpoint not in kept["open"]:
            kept["open"].append(endpoint)
            _write(kept)
        return Assignment(endpoint)

    def _get_assignment(self, ident, *kind):
        endpoint = "standin-" + ident.hex[:12]
        return Assignment(endpoint) if endpoint in _read()["open"] else None

    def list_assignments(self):
        return [Assignment(endpoint) for endpoint in _read()["open"]]

    def unassign(self, endpoint):
        kept = _read()
        kept["open"] = [e for e in kept["open"] if e != endpoint]
        _write(kept)


class Store:
    def add(self, session):
        kept = _read()
        kept["sessions"][session.name] = asdict(session)
        _write(kept)

    def get(self, name):
        found = _read()["sessions"].get(name)
        return SessionState(**found) if found else None

    def remove(self, name):
        kept = _read()
        kept["sessions"].pop(name, None)
        _write(kept)

    def list(self):
        return {name: SessionState(**found) for name, found in _read()["sessions"].items()}


state = SimpleNamespace(client=Client(), store=Store())
""",
}
#: polkit lets a user turn on lingering (`lend` does); the container refuses its sandbox, system call filter included.
POLKIT_DROPIN = DROPIN + "SystemCallFilter=\n"
SQUATTER = "import os,socket,time\ns=socket.socket(socket.AF_UNIX)\ns.bind({path!r})\nos.chmod({path!r},0o666)\ns.listen()\ntime.sleep(900)\n"
JOB_SCRIPT = """import os, pathlib
out = pathlib.Path("runs/out")
out.mkdir(parents=True, exist_ok=True)
(out / "done.txt").write_text(f"{os.getcwd()} {os.environ.get('TBE_RUNTIME_ADDR', '')}\\n")
"""
APT = "apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends"


def in_login(user: str, command: str, timeout: int = 300) -> Out:
    """`command` in a real login of `user` on testnode: `systemctl --user` and lingering need one (runuser gives none)."""
    return sh(f"ssh -o BatchMode=yes -o StrictHostKeyChecking=accept-new {user}@localhost {shlex.quote(command)}", timeout=timeout)


def pt_as(user: str, command: str, timeout: int = 300) -> Out:
    """`command` on pt1 in a login shell of `user`."""
    return pt("runuser", "-l", user, "-c", command, timeout=timeout)


def let_in(source: Callable[..., Out], public_key: str, user: str, target: Callable[..., Out] = cl) -> None:
    """Add the public key at `public_key` in the container `source` talks to, to `user`'s authorized keys in the target."""
    key = source("cat", public_key).out
    home = f"/home/{user}/.ssh"
    target("bash", "-c", f"install -d -m 0700 -o {user} -g {user} {home} && cat >> {home}/authorized_keys && "
                         f"chown {user}:{user} {home}/authorized_keys && chmod 0600 {home}/authorized_keys", stdin=key)


def prepare_first_pool() -> None:
    """ssh, rsync and polkit on testnode, root's way into a login of the lender's, and nothing left of an earlier run."""
    done = sh(f"{APT} openssh-server openssh-client rsync curl polkitd", timeout=600)
    check("pools: ssh, rsync and polkit are installed on testnode (apt, needs the network)", done.rc == 0, done.text[-200:])
    put("/etc/systemd/system/polkit.service.d/99-harness-container.conf", POLKIT_DROPIN)
    up = sh("systemctl daemon-reload && systemctl reload dbus && systemctl restart polkit && systemctl enable --now ssh")
    check("pools: polkit and sshd run", up.rc == 0, up.text[-200:])
    sh("install -d -m 0700 /root/.ssh && { test -f /root/.ssh/id_ed25519 || ssh-keygen -q -t ed25519 -N '' -f /root/.ssh/id_ed25519; }")
    let_in(cl, "/root/.ssh/id_ed25519.pub", LENDER)
    in_login(LENDER, "test -f ~/.ssh/id_ed25519 || ssh-keygen -q -t ed25519 -N '' -f ~/.ssh/id_ed25519")
    sh(f"systemctl stop standin-sshd squatter 2>/dev/null; systemctl reset-failed standin-sshd squatter 2>/dev/null; "
       f"rm -rf /home/{LENDER}/.config/gpujobs /home/{LENDER}/.local/state/gpujobs /home/{LENDER}/.standin-colab.json "
       f"/home/{BORROWER}/.config/gpujobs /home/{BORROWER}/.local/state/gpujobs /home/{BORROWER}/pools-proj "
       f"/home/{BORROWER}/gpujobs-sync /content; true")
    in_login(LENDER, "systemctl --user stop gpujobs-lend.socket 'gpujobs-lend@*.service' 2>/dev/null; true")
    sh(f"rm -f /run/gpujobs-lend/{LENDER}; scontrol update NodeName={PT} State=DOWN Reason=pools 2>/dev/null; true")


def put_standin_account() -> None:
    """The `colab` command and the library behind it, for the system's Python."""
    site = cl("python3", "-c", "import site; print(site.getsitepackages()[0])").out.strip()
    for name, text in STANDIN_LIBRARY.items():
        put(f"{site}/colab_cli/{name}", text)
    put(STANDIN_TOOL, STANDIN_COMMAND, "0755")


def start_standin_machine() -> None:
    """The machine the stand-in account lends: an sshd of its own with /content and a card that says it is a T4."""
    put("/opt/standin/machine/nvidia-smi", STANDIN_GPU, "0755")
    put(STANDIN_SSHD, STANDIN_SSHD_CONFIG)
    up = sh(f"install -d /content && install -d -m 0755 $(dirname {STANDIN_KEYS}) && : > {STANDIN_KEYS} && chmod 0666 {STANDIN_KEYS} && "
            f"systemd-run --unit=standin-sshd /usr/sbin/sshd -D -f {STANDIN_SSHD} && sleep 1 && systemctl is-active standin-sshd")
    check("pools: the stand-in machine's sshd runs", up.rc == 0, up.text[-200:])


def add_the_account() -> None:
    added = in_login(LENDER, f"gpujobs-pool add {ACCOUNT} --kind colab --tool {STANDIN_TOOL} --refuse-none --renews-day 0 --yes")
    check(f"{LENDER} adds the stand-in Colab account", added.rc == 0, added.text[-300:])


def squatted_socket_is_refused() -> None:
    """Somebody else listening where the lender's socket belongs, before the lender has one; then the refusal's own remedy."""
    path = f"/run/gpujobs-lend/{LENDER}"
    sh(f"systemd-run --unit=squatter --uid={OUTSIDER} /usr/bin/python3 -c {shlex.quote(SQUATTER.format(path=path))}")
    wait_for(lambda: sh(f"test -S {path}").rc == 0, 10)
    lent = in_login(LENDER, f"gpujobs-pool lend {ACCOUNT} --to {BORROWER} --credit {LOAN_CREDIT}")
    check(f"a socket {OUTSIDER} put at {path}: {LENDER}'s `lend` is refused and names the remedy",
          lent.rc != 0 and "an admin deletes it" in lent.text, lent.text[-400:])
    queued = sh("squeue -h -o %i").out.split()
    sent = sh(f"cd /home/{BORROWER}/pools-proj && gpujobs-submit --site {LENT} {job_options(BORROWER, 'pools-squat')}", user=BORROWER)
    check(f"with that socket there, {BORROWER}'s `--site {LENT}` is refused and nothing is queued",
          sent.rc != 0 and ACCOUNT in sent.text and sh("squeue -h -o %i").out.split() == queued, sent.text[-300:])
    sh(f"systemctl stop squatter; rm -f {path}")
    restarted = in_login(LENDER, "systemctl --user restart gpujobs-lend.socket")
    check("the remedy's restart of the lending socket works", restarted.rc == 0, restarted.text[-300:])


def lend_the_account() -> None:
    lent = in_login(LENDER, f"gpujobs-pool lend {ACCOUNT} --to {BORROWER} --credit {LOAN_CREDIT}")
    check(f"`gpujobs-pool lend {ACCOUNT} --to {BORROWER} --credit {LOAN_CREDIT}`",
          lent.rc == 0 and f"--site {LENT}" in lent.out, lent.text[-300:])
    offered = cl("gpujobs-pool", "list", user=BORROWER)
    check(f"`gpujobs-pool list` shows {BORROWER} the account {LENT}", LENT in offered.out, offered.text[-300:])
    hidden = cl("gpujobs-pool", "list", user=OUTSIDER)
    check(f"{OUTSIDER}, who was lent nothing, does not see it", hidden.rc == 0 and ACCOUNT not in hidden.text, hidden.text[-300:])


def job_options(user: str, name: str) -> str:
    """What follows `gpujobs-submit --site X` for the job both pools send."""
    repo = f"/home/{user}/pools-proj"
    return (f"--project e2e --what 'pools: {name}' --class resume --resume-ok --name {name} --accel T4 --spend 1 "
            f"--repo {repo} --entry train.py --fetch-back runs/out --no-check 'a harness job' -- python3 train.py")


def make_project(run: Callable[..., Out], user: str) -> None:
    repo = f"/home/{user}/pools-proj"
    put(f"{repo}/train.py", JOB_SCRIPT, run=run)
    run("chown", "-R", f"{user}:{user}", repo)


def job_of(done: Out, who: str) -> str:
    found = re.search(r"\[submit\] job (\d+)", done.out)
    check(f"{who} is taken", done.rc == 0 and bool(found), done.text[-400:])
    return found.group(1) if found else ""


def ran_on_the_lent_machine(job: str, repo: str, who: str) -> None:
    """The job ended well and its results say it ran under /content in a session of the stand-in machine."""
    ended = bool(job) and wait_state(job, "COMPLETED", 400)
    result = sh(f"cat {repo}/runs/out/done.txt").out
    log = sh(f"tail -c 600 $(scontrol show job -o {job} | grep -oP 'StdOut=\\K\\S+') 2>/dev/null").out if job else ""
    check(f"{who} runs on the lent machine and its results are fetched back",
          ended and result.startswith("/content/") and "127.0.0.1:1" in result, f"{job} {state(job) if job else ''} {result!r} {log}")


def readme_pool_commands() -> list[str]:
    """The command lines of the README's "Set up your own pool", in order, their trailing comments cut."""
    text = (REPO / "slurm" / "README.md").read_text()
    section_text = text.split("### Set up your own pool", 1)[1].split("\n## ", 1)[0]
    return [line.strip().split("  #", 1)[0].strip() for line in section_text.splitlines() if line.startswith("       ")]


def prepare_second_host() -> None:
    """What an operator has before the README's first line: a machine with ssh and rsync, and nothing of an earlier stage."""
    ptsh("systemctl disable --now slurmctld slurmd 2>/dev/null; rm -rf /etc/systemd/system/slurmd.service.d/10-conf-server.conf /etc/slurm/slurm.conf /etc/gpujobs /opt/gpujobs "
         "/var/spool/slurmctld/* "  # the image ran a controller under another cluster name: a fresh machine has none
         f"/home/{BORROWER}/.config/gpujobs /home/{BORROWER}/.local/state/gpujobs /home/{BORROWER}/pools-proj /root/site.toml; systemctl daemon-reload")
    done = ptsh(f"{APT} openssh-client rsync", timeout=600)
    check("pools: ssh and rsync are installed on pt1", done.rc == 0, done.text[-200:])


def second_pool_from_readme() -> str:
    """Make pt1 a pool by the README's lines alone; returns the job its last line sends. The harness's own substitutes: no sudo (root
    already), `--replace-existing-slurm` (the image set slurm up, not the installer), the [slurm] table of a pinned run, and the ssh
    key the README asks for."""
    commands = readme_pool_commands()
    if not check("the README's own-pool section has its seven command lines", len(commands) == 7, str(commands)):
        return ""
    detect, apply, add_user, reach, add_pool, look, send = [c.replace("sudo ", "").replace("slurm/install/", "/src/slurm/install/")
                                                            for c in commands]
    drafted = ptsh(f"cd /root && {detect} && grep -c -E '^(name|cpus|real_memory_mb) = ' site.toml")
    check("`install.py detect` drafts a site file with the four keys the README names",
          drafted.rc == 0 and int(drafted.out.split()[-1]) >= 4, drafted.text[-300:])
    ptsh("sed -i '0,/^name = /s/^name = .*/name = \"second\"/' /root/site.toml")
    if all(SLURM_PIN):
        ptsh(f"printf \"\\n[slurm]\\nversion = '{SLURM_PIN[0]}'\\nsha256 = '{SLURM_PIN[1]}'\\n\" >> /root/site.toml")
    applied = ptsh(f"cd /root && {apply} --replace-existing-slurm", timeout=1500)
    check("`install.py --site site.toml apply` installs the second pool", applied.rc == 0, applied.text[-400:])
    added = ptsh(f"cd /root && {add_user.replace('USER', BORROWER)}")
    check(f"`user add {BORROWER}` on the second pool", added.rc == 0, added.text[-300:])

    pt_as(BORROWER, "test -f ~/.ssh/id_ed25519 || ssh-keygen -q -t ed25519 -N '' -f ~/.ssh/id_ed25519")
    let_in(pt, f"/home/{BORROWER}/.ssh/id_ed25519.pub", BORROWER)
    pt_as(BORROWER, "ssh-keyscan -T 10 testnode >> ~/.ssh/known_hosts")
    for command, what in ((reach, "the ssh login without a question"), (add_pool, "`gpujobs-pool add --kind slurm`"), (look, "`gpujobs-pool list`")):
        command = command.replace("ME@HOST", f"{BORROWER}@testnode").replace(" other", f" {FIRST_POOL}")
        done = pt_as(BORROWER, command)
        check(f"second pool: {what}", done.rc == 0, f"{command}: {done.text[-300:]}")
    through = pt_as(BORROWER, "gpujobs-pool list --now")
    check(f"the second pool lists the lent account as reached through {FIRST_POOL}", f"--site {FIRST_POOL}/{LENT}" in through.out, through.text[-400:])
    make_project(pt, BORROWER)
    command = send.replace("--site other ...", f"--site {FIRST_POOL}/{LENT} {job_options(BORROWER, 'pools-far')}")
    return job_of(pt_as(BORROWER, f"cd ~/pools-proj && {command}"), f"`gpujobs-submit --site {FIRST_POOL}/{LENT}` from the second pool")


def lenders_files_are_closed() -> None:
    files = sh(f"find /home/{LENDER}/.config/gpujobs /home/{LENDER}/.local/state/gpujobs -type f").out.split()
    opened = [f"{user}: {path}" for user in (BORROWER, OUTSIDER) for path in files if cl("cat", path, user=user).rc == 0]
    settings = any("/.config/" in f and ACCOUNT in f for f in files)
    books = any("/.local/state/" in f and ACCOUNT in f for f in files)
    check(f"{LENDER}'s settings and account book are readable by neither {BORROWER} nor {OUTSIDER}",
          settings and books and not opened, f"files {files}; read by {opened}")


def taken_back_refuses_both() -> None:
    back = in_login(LENDER, f"gpujobs-pool take-back {ACCOUNT} --from {BORROWER}")
    check(f"`gpujobs-pool take-back {ACCOUNT} --from {BORROWER}`", back.rc == 0, back.text[-300:])
    sh(f"rm -rf /home/{BORROWER}/.local/state/gpujobs/borrowed")  # the borrower's answer of up to a minute ago
    queued = sh("squeue -h -o %i").out.split()
    near = sh(f"cd /home/{BORROWER}/pools-proj && gpujobs-submit --site {LENT} {job_options(BORROWER, 'pools-late')}", user=BORROWER)
    check(f"taken back: `--site {LENT}` is refused on the first pool", near.rc != 0 and ACCOUNT in near.text, near.text[-300:])
    far = pt_as(BORROWER, f"cd ~/pools-proj && gpujobs-submit --site {FIRST_POOL}/{LENT} {job_options(BORROWER, 'pools-late-far')}")
    check(f"taken back: `--site {FIRST_POOL}/{LENT}` is refused from the second pool", far.rc != 0 and ACCOUNT in far.text, far.text[-300:])
    check("neither refused job was queued", sh("squeue -h -o %i").out.split() == queued, sh("squeue -h -o '%i %j'").out)


def stage_pools() -> None:
    section("pools: an account lent to one user, used from this pool and from a second one set up by the README")
    clear_queue()
    prepare_first_pool()
    put_standin_account()
    start_standin_machine()
    add_the_account()
    make_project(cl, BORROWER)
    squatted_socket_is_refused()
    lend_the_account()
    near = job_of(sh(f"cd /home/{BORROWER}/pools-proj && gpujobs-submit --site {LENT} {job_options(BORROWER, 'pools-near')}", user=BORROWER),
                  f"{BORROWER}'s `gpujobs-submit --site {LENT}`")
    refused = sh(f"cd /tmp && gpujobs-submit --site {LENT} {job_options(BORROWER, 'pools-bob')}", user=OUTSIDER)
    check(f"`--site {LENT}` is refused for {OUTSIDER}", refused.rc != 0 and ACCOUNT in refused.text, refused.text[-300:])
    prepare_second_host()
    far = second_pool_from_readme()  # set up while the first job runs
    ran_on_the_lent_machine(near, f"/home/{BORROWER}/pools-proj", f"{BORROWER}'s job from the first pool")
    ran_on_the_lent_machine(far, f"/home/{BORROWER}/gpujobs-sync/e2e", f"{BORROWER}'s job from the second pool")
    lenders_files_are_closed()
    taken_back_refuses_both()


STAGES: dict[str, Callable[[], None]] = {
    "install": stage_install,
    "jobs": stage_jobs,
    "urgent": stage_urgent,
    "service": stage_service,
    "failure": stage_failure,
    "recovery": stage_recovery,
    "portal": stage_portal,
    "github": stage_github,
    "proxy": stage_proxy,
    "ssh": stage_ssh,
    "lease": stage_lease,
    "host": stage_host,
    "part_time": stage_part_time,
    "sharing": stage_sharing,
    "gives_way": stage_gives_way,
    "sched_switch": stage_sched_switch,
    "shards_reconfigure": stage_shards_reconfigure,
    "fast_cores": stage_fast_cores,
    "memory_guard": stage_memory_guard,
    "placement": stage_placement,
    "upgrade": stage_upgrade,
    "pools": stage_pools,
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--only", default=",".join(STAGES), help="comma-separated stages (default: all)")
    parser.add_argument("--list", action="store_true", help="list the stages and exit")
    args = parser.parse_args()
    if args.list:
        print("\n".join(STAGES))
        return 0
    chosen = args.only.split(",")
    if unknown := [s for s in chosen if s not in STAGES]:
        parser.error(f"unknown stage(s) {unknown}; stages: {', '.join(STAGES)}")
    took: dict[str, float] = {}
    if SITE != BASE_SITE and not os.environ.get("E2E_SITE"):
        pinned = (HERE / "harness.site.toml").read_text() + f"\n[slurm]\nversion = '{SLURM_PIN[0]}'\nsha256 = '{SLURM_PIN[1]}'\n"
        for run in (cl, pt):
            put(SITE, pinned, run=run)
    for name, stage in STAGES.items():
        if name in chosen:
            started = time.monotonic()
            stage()
            took[name] = time.monotonic() - started
            print(f"== {name} took {took[name]:.0f} s")
    failed = [(n, e) for n, ok, e in RESULTS if not ok]
    print(f"\n{len(RESULTS) - len(failed)} passed, {len(failed)} failed of {len(RESULTS)} checks")
    print("  time per stage: " + ", ".join(f"{n} {t:.0f} s" for n, t in took.items()))
    for text in NOTES:
        print(f"  NOTE: {text}")
    for name, evidence in failed:
        print(f"  FAILED: {name}\n          {' '.join(evidence.split())[:300]}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
