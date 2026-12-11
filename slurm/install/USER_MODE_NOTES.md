# User-space install: working notes (10 Dec 2026)

Brief: add an install for an account without admin rights to `slurm/install/`, reproducing what was proven by hand on a
4-GPU A100 node. Branch `slurm-user-mode` from `slurm-gpu-jobs` (2bffb56). Nothing was applied to a real machine, nothing pushed.

## What was searched and reused

- Renderer and templates: `render.py` (`FileSpec`, `template`, `slurm_values` was split out of `_slurm`), the shared
  `templates/slurm/slurm.conf` and `gres.conf`, the epilog script. The user-only templates are in `templates/slurm/user/`.
- `slurm_build`: `tarball_url`, `_download`, `_sha256`, the `Download` type. Its debs/rpms path is the root install's; the
  user-space build is a container compile (`user_build.py`), so only the URL, download and digest are shared.
- `components/__init__`: `run`/`set_runner` (every external command), `wait_for_accounting`, `accounting_adds` (cluster,
  account, levels, the account's association), `slurm_conf_extra`.
- `install.py`: `write_files` (modes, secret never briefly world-readable), `_stage`/`differing`, `_wrong_mode_or_owner`.
  User-mode `apply` receives `write_files` as an argument, so file writing is not duplicated.
- `site_config`: `_table`, `_enum`, the Site dataclass and `parse`.
- Searched for an existing user-service, podman or quadlet code in `slurm/` and `machine/`: only the lease keeper's user unit
  (`components/lease.py`), which installs a unit under a user's home as root; nothing reusable.

## Decisions and why

1. Mode and layout. `site_config.InstallMode` (system, user) and `[user]`; `layouts.layout_for` is the single place that maps
   the mode to paths, the `systemctl` command, the unit folder, the owner, and the slurm.conf values that differ. The
   slurm.conf template reads them as placeholders; a root install fills them with today's text. Proof: the golden test
   (`test_install_system_golden.py`, digests taken before the first change) and a diff of `install.py render` of the old and the new
   tree for the repo's example site file, the test fixture and the two machine site files: every rendered configuration file is
   identical; only the verbatim source copies of the files this branch edits differ (gpu_jobs.py, job_wrapper.py, resume.py,
   site_config.py, install/render.py).
2. `render.py` imports `layouts` inside a function, because the agent installs a copy of render.py beside nothing else
   (`components/agent.py`, agent.py:89-91 imports it for `part_time_nodes_conf`). A top-level import would break the installed agent.
3. (Brief item 12 confirms it.) The user-mode slurm.conf is the shared template, not a new minimal one: the tools route jobs to the partitions `normal`,
   `steady`, `cpu`, `cpu_fill`, `urgent` by name (`gpu_jobs.partition_for`, submit.py:466), so the proven file's single
   `normal` partition would break CPU jobs and `urgent.py`. Consequence: the rendered file has more than the node ran with
   (partitions, preemption, the epilog, `AccountingStorageEnforce=associations`, `JobCompType`, `KillWait`, `MinJobAge`,
   `ReturnToService=1` where the node had 2, `cred_expire=60` beside `disable_sack`). None of these differ by mode, and none was run on
   the node: `apply --smoke` is the check. The test lists the differences.
4. `AuthInfo=disable_sack,cred_expire=60`: AuthInfo is a comma list (slurm.conf(5)); `cred_expire` is read from it whatever
   the plugin (src/interfaces/cred.c:128).
5. The database password and `slurm.key` are generated at apply into mode-600 files and never rendered; render and check
   show a placeholder. slurm.key is read as raw bytes and must not be readable by others
   (src/plugins/auth/slurm/internal.c:215-228, `_check_key_permissions(.., S_IRWXO)`), so 1024 random bytes at mode 600.
6. No LD_LIBRARY_PATH in units or the shell file: the build links with `-Wl,-rpath,<deps>` and the host check runs `ldd` without
   it. That replaces the hand build's variable. Not yet run on a real node (see Unresolved).
7. Docker as the runtime is refused for the database (quadlet is podman's; a docker bind mount belongs to the container's uid
   999, not proven); the build command itself is runtime-neutral.
8. Two build OS families, each read from its own index (below): AlmaLinux 9 (dnf) and Ubuntu 24.04 (apt). The build script is
   per family (`build_deps.FAMILIES`: repositories, the one name query, the install, the library folder). Any other OS is refused
   naming what was verified.
9. Not in user mode (refused with the remedy): munge, cgroup constraints, `job_swap_percent`, part-time nodes,
   `[health_check]`, `[lease]`, `[self_update]`, `[slurm_release]`, `[metrics]`, `[portal]`; components other than `slurm`.
10. The build image is not removed afterwards (the hand script ran `podman rmi -f almalinux:9`): it is a shared image the
    account may use for other things, and rmi of an image in use fails harmlessly anyway.

## Item 0: the inventory, with sources (slurm 26.05.6 source, read from the tarball)

| What | Where it comes from |
|---|---|
| auth/slurm and cred/slurm are one plugin, built only WITH_JWT | `src/plugins/auth/Makefile.am`; `auxdir/x_ac_jwt.m4`; cred served by `auth_slurm.so`: `src/interfaces/cred.c:143-148` |
| auth/slurm loads serializer/json at init, so json-c is required | `src/plugins/auth/slurm/auth_slurm.c` `init()`: `serializer_required(MIME_TYPE_JSON)`; serializer/json is WITH_JSON_PARSER: `src/plugins/serializer/Makefile.am`, `auxdir/x_ac_json.m4` |
| accounting_storage/mysql needs `mysql_config` or `mariadb_config` | `auxdir/x_ac_databases.m4`; `/usr/bin/mariadb_config` is in `mariadb-connector-c-devel` (AppStream primary.xml file list) |
| the HTTP listener of slurmctld and slurmd needs an HTTP parser plugin | `src/common/http_switch.c` `http_switch_init`; plugins `http_parser/libhttp_parser` (WITH_LIBHTTP_PARSER) and `llhttp_parser`; `slurmd.c:557`, `controller.c:821`. Without one: `error("cannot create http_parser context")` (`src/interfaces/http_parser.c:114`) and no HTTP listener. This is the hand build's non-fatal slurmd message. It disables only the HTTP endpoints (metrics: `MetricsType`, unset here). Decision: add `http-parser-devel` (CRB) and bundle `libhttp_parser.so.2` (AppStream `http-parser`) so the message goes away; `CommunicationParameters=disable_http` turns the dependency off |
| `--with-json`, `--with-jwt`, `--with-libhttp-parser`, `--with-lz4` make a missing library an error; without them configure only warns and drops the feature | `auxdir/x_ac_json.m4`, `x_ac_jwt.m4`, `x_ac_http_parser.m4`, `x_ac_lz4.m4` (`test -z "$with_X"` warns, else `AC_MSG_ERROR`). `--with-mysql_config=/usr/bin` likewise. Macros proving each: HAVE_JSON, HAVE_JWT, HAVE_MYSQL, HAVE_HTTP_PARSER, HAVE_LZ4 (`config.h.in`) |
| `TaskPlugin=task/none`, `MpiDefault=none`, `JobAcctGatherType=none` name no plugin file | `src/common/read_config.c:5276-5279`, `4165`; `src/plugins/task/` has only affinity and cgroup |
| `CgroupPlugin=disabled` loads no cgroup plugin; v2 needs BPF and DBUS | `src/interfaces/cgroup.c:47,803`; `src/plugins/cgroup/Makefile.am` (common, v1, and v2 only WITH_BPF and WITH_DBUS) |
| lz4 only enables `--compress` | `src/common/proc_args.c` (the only user of HAVE_LZ4); kept because the hand build had it |

Ubuntu 24.04 (noble and noble-updates, main and universe, amd64 `Packages.gz`; file names from `Contents-amd64`, 10 Dec 2026):
`gcc` `make` `bzip2` `tar` `perl` `python3` `pkg-config` `libjson-c-dev` (main), `libjwt-dev` (universe; libjwt 1.17, soname
`libjwt.so.2`), `libmariadb-dev` (universe; ships `/usr/bin/mariadb_config`; runtime `libmariadb3` `libmariadb.so.3`),
`libhttp-parser-dev` (main; `libhttp_parser.so.2.9`), `libhwloc-dev` (universe; `libhwloc.so.15`), `libnuma-dev`, `liblz4-dev`.
The container image's own sources must carry universe (24.04's do).

Package names (AlmaLinux 9, x86_64, repository indexes fetched 10 Dec 2026, name and repository): `gcc` AppStream, `make` `bzip2` `tar`
BaseOS, `perl` AppStream, `python3` BaseOS, `json-c-devel` CRB, `libjwt-devel` EPEL 9 (provides libjwt.so.1 through `libjwt`),
`mariadb-connector-c-devel` AppStream, `http-parser-devel` CRB (runtime `http-parser`, AppStream), `lz4-devel` AppStream,
`hwloc-devel` AppStream (runtime `hwloc-libs`, BaseOS, `libhwloc.so.15`), `numactl-devel` AppStream (`numactl-libs`),
`epel-release` extras, `dnf-plugins-core` BaseOS. aarch64 was not checked.

Every check reports all gaps together; the tests drive each with several gaps at once and the bash script of the container is
run under bash with stubbed `dnf`, `tar` and `make` to show the same (missing packages, missing config.h macros, missing bundle
libraries).

Podman: the quadlet generator came with podman 4.4.0 (podman `RELEASE_NOTES.md`, "## 4.4.0": "Introduce Quadlet"); the rootless search
path `~/.config/containers/systemd/` is in `podman-systemd.unit(5)`.

## Tool audit

The table is in `slurm/README.md`, section 10. Evidence: tools call `sbatch`, `squeue`, `sinfo`, `sacct` by name and inherit the
environment (`gpu_jobs.run_slurm`, `submit.py`), so PATH, `SLURM_SACK_SOCKET` and `GPUJOBS_SITE` in the shell file are all
they need. Changed: `job_wrapper.foreign_gpu_processes` / `card_is_free` (a job with no slurm cgroup looks only at the cards of
CUDA_VISIBLE_DEVICES: without device fencing `nvidia-smi` shows every job's processes, so each job found the others on "its" card
and waited), `resume.py --node` (no sudo in user mode). Not changed, stated: cgroup memory and CPU measurement, `--mem auto` peaks,
the agent (levels, idle notices, memory guard), `audit.py`, `memory_guard.py`, the health check: they are cgroup- or root-based and are
not installed in user mode.

## Tests and mutations

`python3 -m pytest tests/slurm/test_install_system_golden.py tests/slurm/test_user_mode_render.py tests/slurm/test_user_build.py
tests/slurm/test_user_mode_apply.py` (run with `uv run --no-project --with pytest python -m pytest ...`, README). Whole
`tests/slurm` (without `test_gpu_lease_keeper.py`, which needs the absent module `localmodels`): 566 passed, 1 failed
(`test_fetch_record.py::test_records_are_saved_privately...`, which fails the same on the unmodified branch: this session's `/tmp` gives
directories the setgid bit).

Mutations, each seen red (the test that caught it in the mutation log of the final commit): processes tracked by cgroup in user
mode; sackd without RuntimeDirectory; wrong socket name; user mode accepted without `[slurm]`; one repository query per package;
libjwt not forced in configure; HTTP parser dropped from the inventory; host check stops at the first file; cache ignores the plan;
preflight stops at the first failure; re-apply refused by its own daemons; accounting records after slurmctld; password regenerated;
smoke stops at its first failure; card check ignores the held cards; resume always sudo; root gets a user-mode draft; munge not
refused; cgroup keys case-sensitive; client environment without the socket; wrong account not refused; user mode gets every
component; the container script reports only the first missing package; reports only the first missing config.h macro; the
golden digests catch a changed byte in a system-mode file (MpiDefault=none to pmi2).

## Brief items 7 to 12 (added 10 Dec ~21:15 to ~21:35 UTC)

Item 7 (listening address): no setting; the limit is in README section 10 and `USER_MODE_INSTALL.md`.
Item 8: `slurm/gpu_container.py` (tests `test_gpu_container.py`). Item 9: `audit.job_of_ancestry`, the podman listing in
`gpu_jobs.job_containers`, `trust_label` in `audit.job_container_reason` (tests `test_user_mode_audit.py`). Items 10 and 11:
`slurm/USER_MODE_INSTALL.md` and `slurm/USER_MODE_USE.md`. Lead's findings: build mount `:z`, `--userns=keep-id` and the rest of
the container options (`Layout.container_slurm_options`), libjson-c bundled, unreadable files are failures in the inventory
(`build_deps.ldd_problems`), the job image inventoried (`install.py check-image`). D681: one site file and `apply --smoke` do
the build, the libraries, the units, the database, the shell file and the smoke check; nothing calls or copies the hand scripts.

### The facts behind item 12 (read from the 26.05.6 source)

- (a) hwloc: `auxdir/x_ac_hwloc.m4` (`--with-hwloc`, HAVE_HWLOC); built in. With `fast_cpus` the node line is the DGX's
  (`SocketsPerBoard=2 CoresPerSocket=48 ThreadsPerCore=1`, each hardware thread a core, the two sockets being the GPUs' NUMA node
  and the other) and slurmd reads the DGX's layout file (`HWLOC_XMLFILE`, `render.core_kinds_xml`) in its user unit. The lead's
  other form (`Sockets=2 CoresPerSocket=24 ThreadsPerCore=2`, hwloc's own view) is not built: the DGX tools (`submit.binding`,
  `jobs_view.free_fast_cores`, `urgent`) count cores as the layout file does, and a node line that differed would make them and
  slurm disagree. Without `fast_cpus` the node line is flat (`SocketsPerBoard=1 CoresPerSocket=<cpus>`).
- (b) `task/affinity`: `src/plugins/task/Makefile.am` builds it always; its sources have no uid test and no cgroup use; binding is
  `sched_setaffinity`, which `sched_setaffinity(2)` allows on one's own processes. Default is automatic binding (slurm.conf(5),
  TaskPluginParam). Used. NOT verified on the node: that slurmd's step really binds (see below).
- (c) memory: slurm's cgroup/v2 plugin makes its own scope `<init cgroup>/system.slice/slurmstepd.scope`
  (`cgroup_v2.c` `_set_int_cg_ns`, lines 441-445) and moves the stepd into it through systemd's dbus (`_init_new_scope_dbus`),
  from `/proc/1/cgroup`'s root: it needs the right to start system units, which the account lacks. `IgnoreSystemd`,
  `CgroupMountpoint` and `CgroupSlice` exist in cgroup.conf and might point it into the account's own `user@UID.service` subtree;
  that is not derivable from the source and NOT tried. Memory stays `DefMemPerNode` and `--mem` as accounting, and the hostguard
  (the wrapper's raise of `oom_score_adj`, user-space; earlyoom itself needs root).
- (d) containers: the epilog is adapted (`user_epilog`), the helper labels every container `slurm-job=<id>`.

### Inventory of the DGX's practices: kept, adapted, impossible

| Practice (file) | In user mode | Right it needs, or how adapted |
|---|---|---|
| partitions normal, steady, cpu, cpu_fill, urgent with pre-emption, requeue, KillWait, MinJobAge, DependencyParameters (`templates/slurm/slurm.conf`) | kept, same template | none |
| `service` partition (`[service]`) | kept | its Unix groups must exist (`AllowGroups`) |
| `part_time` partition and nodes, `--anywhere`, configless | impossible, refused | root: opening and closing someone else's machine |
| DefMemPerNode, accounting enforce associations, `user add`, QOS levels (`components.accounting_adds`) | kept; the account's association is added by `apply` | none (the account is SlurmUser) |
| `install.py user add/admin add/service add` for other Unix users | impossible | root (usermod) and a credential socket other users cannot reach |
| cred_expire / `requeue_delay_s`, jobcomp, AccountingStorageTRES | kept | none |
| auth munge | adapted: auth/slurm + sackd | none |
| cgroup.conf (ConstrainDevices, cores, RAM, swap), proctrack/cgroup, task/cgroup, jobacct cgroup | impossible; replaced by linuxproc, task/affinity, jobacct_gather/linux | cpu, cpuset, devices cgroup controllers (only memory and pids are delegated) and the right to make a system scope |
| GPU jobs on the fast cores, `cores_per_gpu`, enforce-binding (`submit.binding`, D46) | adapted: `fast_cpus` = the GPUs' NUMA node cores, checked against `nvidia-smi topo -m` | none; layout file read through hwloc |
| `cores.py` (core speeds) | kept, used to say whether cores differ | none |
| card sharing (`shards`, `sharing.py`) | kept | none (unproven here) |
| submit.py checks, classes, levels, `--mem auto`, `--size`, turing-first, remote and fetch-back | kept; `--mem auto` has no measured peaks (no job cgroup) and uses the ask | none |
| `levels.py` order of the waiting line | the QOS is set; the ordering is the agent's | the agent (below) |
| agent (`agent.py`: boot re-registration, released-job order, failure notices, idle notices, cpu_fill suspends for the service partition, metrics) | not installed | it runs as SlurmUser, so a user unit could run it; it needs the tools installed at a stable path (it is started from `install_dir`), `systemctl --user` instead of `systemctl show slurmctld` (agent.py:235), and the journal group it reads the OOM guard from. Three changes; NOT built here |
| `job_wrapper.py` footprints, memory and CPU measurement | adapted: GPU memory by `nvidia-smi`, no cgroup counters | none |
| job wrapper card check, hide GPU from a job that holds none | adapted / kept (cooperative) | none |
| `memory_guard.py`, `host_memory.py` (unified-memory nodes) | impossible here | job cgroups; not needed on a node with its own GPU memory |
| hostguard (`hostguard.py`, oom_score_adj of the job) | kept in the wrapper (raising a score is unprivileged); the earlyoom settings are not installed | root for earlyoom |
| `gpu_lease_keeper.py`, `[lease]` | not installed | none needed (a user unit exists), not part of this brief's node |
| job-containers epilog and label | adapted: podman, `XDG_RUNTIME_DIR`, the helper labels | none |
| `status.py` / `audit.py` count of GPU work outside slurm | adapted: ancestry and label | none |
| `node_check.py` health check, metrics, portal | not installed | root services and system paths |
| the DGX gate, `assert_*` preflight legs | not part of this install | none |
| MariaDB with unix_socket login (system) | adapted: a rootless container, password in a mode-600 file | none |

## Still to test on the node (needs a container on a GPU)

None: items 3 and 7, the two left here, were checked on 11 Dec (below, under 'Checked on the node').

## Checked on the node, 10-11 Dec (turing-gpu01, AlmaLinux 9.8, installed from `slurm-user-mode` at 923dfae; no GPU compute)

The first `apply --smoke` (318cfee) built Slurm and passed after one site-file line (`cluster_name = "gpu01"`, below); the commit that fixes the
layout file (item 1) was shipped and applied again, and the smoke passed again. Each smoke job only printed and slept.

1. `task/affinity` binds a job without root, but with the layout file as first written every job was bound to ONE CPU. `taskset -pc $$`
   inside a 4-CPU GPU job printed `current affinity list: 71`; slurmd logged `batch_bind: JobId=21 ... CPU input mask for node:
   0x...F0` then `CPU final HW mask for node: 0x000000800000000000000000`. Cause (`slurmd -C -vvvvvv`, with the layout file's
   environment): `CPU map[0]=>71` to `CPU map[7]=>71`: `render._mask` wrote a cpuset as one long hex number and hwloc reads that wrongly from
   the 65th CPU on (the DGX has 20 CPUs, so never met it). Fixed in 4e40a14 (comma-joined 32-bit words). After it, three jobs
   run together: GPU job with `CUDA_VISIBLE_DEVICES=0` `affinity list: 0-3`, GPU job with `=1` `4-7`, a `cpu` partition job `8-11`; slurm.conf
   `MaxCPUsPerNode=48` caps the `cpu` partition by count only, so its job took cores 8-11, inside the GPUs' 0-23,48-71 (the partition text in slurm.conf
   says the cap is by count). Open: the `Cores=0-47` of gres.conf with `enforce-binding` placing a GPU job on the GPUs' socket was not
   separated from the plain lowest-numbered-core choice (jobs got 0-3 and 4-7 either way); that needs a run with the first cores busy.
2. `scontrol show node`: `CoresPerSocket=48 ... Sockets=2 ... ThreadsPerCore=1`, `CPUTot=96`, `Gres=gpu:nvidia-a100-80gb-pcie:4(S:0)`;
   `grep -ci "low socket" ~/slurm/log/slurmd.log` prints `0`. Registered with the layout file.
4. `podman inspect -f '{{.Created.Unix}}' gpujobs-mariadb` printed `1796945889` while `date +%s` printed `1796946031` (epoch seconds). While jobs ran,
   `ps -eo pid,args | grep slurmstepd` printed `slurmstepd: [29.batch]`, `[30.batch]`, `[28.batch]`.
5. Partly. `cat /sys/fs/cgroup/user.slice/user-1009.slice/user@1009.service/cgroup.controllers` prints `memory pids`; the machine has
   `cpuset cpu io memory hugetlb pids rdma misc`. So only memory and pids are delegated to the account. The trial of `CgroupMountpoint` /
   `IgnoreSystemd` was not run: it means a hand-edited cgroup.conf, which the guide forbids; it needs a site-file setting first.
6. Every package name resolved: the build container printed `BUILD-OK` (`$ROOT/log/build.out`), the same run's log
   also shows EPEL's key import (libjwt-devel came from EPEL). After the install the home folder holds, new since the brief, only `gpujobs-site.toml`,
   `preflight` and the backup; nothing the build wrote is outside `~/slurm`, the unit folders and `~/.bashrc.d/slurm.sh` (the build container's mounts).
7. `scontrol show job -d 28` printed `GRES=gpu:nvidia-a100-80gb-pcie:1(IDX:0)` for the job whose script printed `CUDA_VISIBLE_DEVICES=0`.
   The GPU half, 11 Dec ~00:20 UTC, with item 3: four one-GPU jobs at once (32-35, script `~/farhan/gpumap_check/check.sbatch` on the node,
   `nvidia-smi` queries only, no GPU compute) through `gpu_container.py` (same sha256 as this branch). Job N-32 printed
   `SLURM_JOB_GPUS=N`, `GRES=...:1(IDX:N)` from `scontrol show job -d`, `GRES_DETAIL ['gpu:nvidia-a100-80gb-pcie:1(IDX:N)']` from
   `squeue --json`, the helper's command `podman run ... --device nvidia.com/gpu=N -e CUDA_VISIBLE_DEVICES=0 ...`, and inside the container
   `IN_CVD=0` and one card, `0, <uuid>`, whose uuid equals the host's `nvidia-smi` index N, for N = 0, 1, 2, 3 (e.g. N=2: both
   `GPU-5f81f02a-2310-5ecd-ed94-616d3df08139`). So slurm's index, CDI's `nvidia.com/gpu=N` and nvidia-smi's index N name one card (item 7), and
   the container numbers its one card 0 (item 3). The host's `python3` is 3.9 (no `StrEnum`); the helper ran under the account's
   `~/.local/bin/python3.12`, as `USER_MODE_USE.md`'s `PY` check requires.
8. `podman run --rm --env-merge 'PATH=/x:${PATH}' docker.io/library/almalinux:9 printenv PATH` printed
   `/x:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin`, the image's own PATH without the option being the part after `/x:`.
9. `ls /usr/share/containers/oci/hooks.d/`: no such folder; `/etc/containers/oci/hooks.d/` exists and is empty. No legacy NVIDIA hook,
   so `NVIDIA_VISIBLE_DEVICES=void` is not needed on this node (`nvidia-ctk cdi list` shows `nvidia.com/gpu=0..3` and `all`).
10. Partly. A job started `podman run -d --label slurm-job=$SLURM_JOB_ID docker.io/library/almalinux:9 sleep 300` (no GPU); 12 s later
    `podman ps -a --filter label=slurm-job=31` listed it `Up 8 seconds`; after `scancel 31` and 6 s it listed nothing. The epilog works. Its
    decision log is not readable here: `journalctl --user -t gpujobs-job-containers` prints `No journal files were opened due to insufficient
    permissions` (the account is in neither `adm`, `systemd-journal` nor `wheel`), so `removed container(s)` was not seen.
11. `ls -ldn ~/slurm/mariadb` prints owner `297606` (the account's subuid base 296608 plus 998): a subordinate id, so the uninstall needs
    `podman unshare rm -rf`, as the guide says. The deletion itself was not run.
12. `ss -ltn | grep -E ':(16817|16818|16819|13306) '` prints four lines (13306 on 127.0.0.1, the three others on 0.0.0.0).
13. `apply` over the hand build: `cmp` of `etc/slurm.key` and `etc/db.pass` against the backup made before the install printed nothing (identical),
    and the smoke passed with the reused password and database. BUT slurmctld refused to start on the first try: `fatal: CLUSTER NAME MISMATCH`,
    `~/slurm/state/clustername` holds `gpu01|3707` (name, bar, number) and the site file's default was `turing-gpu01`. Fixed by `cluster_name = "gpu01"` in
    the site file, a refusal before the build (534c47b, 923dfae) and a section in the guide. The `podman pull` inside `apply` did not run (the image
    was local); registry reach: `curl https://registry-1.docker.io/v2/` printed HTTP 401 (the registry answers).
14. `cat /sys/devices/system/cpu/cpu0/topology/thread_siblings_list` prints `0,48` (cpu1 `1,49`, cpu48 `0,48`): N and N+48 are one physical core.
    The abstract cores 0-47 are the machine's 0-23 and 48-71, so a GPU job holding 12 of them can share a physical core's threads with another job's
    (the README limit stands). `lscpu`: 2 threads per core, 24 cores per socket, 2 sockets.
15. `getsubids ACCOUNT` prints `0: ACCOUNT 296608 65536` and `/etc/subuid` has `ACCOUNT:296608:65536` (and `/etc/subgid` the same): both work.

## Unresolved (not verifiable without a real node)

- The container script has not been run against a real AlmaLinux container (no real build was allowed). Its shell logic is run
  under bash with stubs; `dnf -q repoquery --available --qf '%{name}\n' <names>` returning one name per line for names that exist
  in an enabled repository is dnf's documented behaviour but was not run here.
- `-Wl,-rpath` via `LDFLAGS` reaching every plugin link (so `ldd` finds `libjwt` without `LD_LIBRARY_PATH`): configure's own
  rpath handling (`auxdir/slurm.m4` X_AC_RPATH) is on, and the host `ldd` check refuses a build where it did not work.
- The shared partitions, preemption, epilog and `AccountingStorageEnforce=associations` were not part of the hand-proven node
  config (decision 3). Without `fast_cpus` the node line is the root install's flat form (`SocketsPerBoard=1 CoresPerSocket=<cpus>`);
  with it, the DGX's (`SocketsPerBoard=2 CoresPerSocket=48 ThreadsPerCore=1`, item 12 (a)); the node's real socket layout is
  not known here.
- Docker as the runtime; OS families other than the two; aarch64 package names; the agent as a user unit (inventory above).
