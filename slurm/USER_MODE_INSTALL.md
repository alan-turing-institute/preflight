# Installing Slurm on a machine where you have no admin rights

This sets up Slurm for GPU jobs under your own account: no root, no sudo, no package manager. One site file and one
command build it, start it and test it. Daily use is in `USER_MODE_USE.md`.

## RULES

Follow these exactly. Each rule has the command that checks it and the output that means it holds.

1. MUST run every command below as the one account that will run Slurm. NEVER use root or sudo.
   Check: `id -u` prints a number that is not `0`.
2. MUST have "linger" on for that account before the install. It keeps your services running after you log out, and only an
   admin can turn it on (`loginctl enable-linger ACCOUNT`, once). An admin also provides rootless podman, the account's subordinate
   uid and gid ranges and, for GPU containers, the CDI device list: Step 1 checks each.
   Check: `loginctl show-user "$(id -un)" -p Linger` prints `Linger=yes`.
3. MUST change the site file, never the files the install wrote, and run `apply` again. NEVER edit `slurm.conf`, `slurmdbd.conf`
   or a unit file by hand.
   Check: `$INSTALL check` prints `ok       installed files match the rendered ones`.
4. MUST NOT run `apply` while jobs are running: it restarts the daemons, which kills or requeues them. `apply` refuses and says so.
   Check: `squeue -h -t RUNNING` prints nothing.
5. MUST keep `slurm.key`, `db.pass`, `mariadb.env` and `slurmdbd.conf` readable by you only, and NEVER copy them elsewhere. Anyone
   who holds `slurm.key` can act as you in Slurm.
   Check: `stat -c %a "$ROOT"/etc/slurm.key "$ROOT"/etc/db.pass "$ROOT"/etc/mariadb.env "$ROOT"/etc/slurmdbd.conf` prints `600` four times.
6. NEVER change `name` (or `cluster_name`) in the site file after Slurm has run once: slurmctld refuses to start.
   Check: `grep '^ClusterName=' "$ROOT"/etc/slurm.conf` prints `ClusterName=` followed by the `name` of the site file.
7. MUST NOT use ports 16817, 16818, 16819 or 13306 for anything else. They are Slurm's here.
   Check: `ss -ltn | grep -E ':(16817|16818|16819|13306) '` prints four lines after the install and nothing before it.

## Variables (set once, in the shell you run the commands in)

```
REPO=$HOME/preflight                      # the folder this repository is cloned into
SITE=$HOME/gpujobs-site.toml              # your site file (step 3 writes it)
ROOT=$HOME/slurm                          # where Slurm lives (the [user] root of the site file; this is its default)
PY=python3                                # a Python 3.12 or newer (Step 1 checks it, and says what to set if python3 is older)
INSTALL="$PY $REPO/slurm/install/install.py --site $SITE"
```

## What this installs and what listens where

Everything is under `$ROOT`, in your home, plus systemd USER units and one shell file. Nothing outside your home is written.

| What | Listens on | Who can reach it |
|---|---|---|
| slurmctld (the controller) | port 16817, every address of the machine | any machine that can connect; a request is refused without a credential made with your `slurm.key` |
| slurmd (the node daemon) | port 16818, every address | same |
| slurmdbd (accounting) | port 16819, every address | same |
| MariaDB (accounting database, in a container) | port 13306, 127.0.0.1 only | this machine only |
| credential socket (sackd) | a socket under `/run/user/UID/slurm/` | your account only |

Every Slurm command needs a credential made with your key. slurmctld and slurmd also answer plain HTTP without one on their ports
(slurmdbd does not): the endpoint index (`/`), the health probes (`/livez` measured; `/readyz` and `/healthz` per Slurm's source) and
an empty metrics index; only the configuration
endpoint asks for a user. Listening on 127.0.0.1 only would need the host name to resolve there or a firewall rule, both admin
rights, so there is no setting for it.

## Limits you accept

- Slurm cannot fence cores, memory or GPUs without cgroup rights. A job's GPUs are the ones Slurm puts in `CUDA_VISIBLE_DEVICES`;
  nothing stops a process from opening another card. Sharing is cooperative: see rule 2 of `USER_MODE_USE.md`; `status.py` lists
  work outside Slurm and work of a job on a card the job was not given.
- A GPU job's cores are the cores the site file names for its card. If the machine's hardware threads are listed as cores (the
  `fast_cpus` form of the DGX), two GPU jobs can share one physical core's two threads: see "What Slurm does not isolate" in
  `USER_MODE_USE.md`.
- One account runs Slurm and submits to it. Other Unix users cannot reach the credential socket.
- Only AlmaLinux 9 and Ubuntu 24.04 are supported build systems (their package names were read from their repositories). Any other
  system is refused with that reason.

## Step 1. Prerequisites

Run each check. If one does not print what is shown, fix it as written; do not continue.

| Check | Expected | If not |
|---|---|---|
| `id -u` | not `0` | log in as the account that will run Slurm |
| `loginctl show-user "$(id -un)" -p Linger` | `Linger=yes` | ask an admin to run `loginctl enable-linger ACCOUNT`, then log out and in |
| `podman --version` | `podman version 4.4.0` or higher | ask an admin to install rootless podman 4.4 or newer |
| `grep -c "^$(id -un):" /etc/subuid /etc/subgid` | `/etc/subuid:1` and `/etc/subgid:1` (or `getsubids "$(id -un)"` prints a range, where accounts come from a directory service) | ask an admin to give the account 65536 ids that overlap no existing range: `S=$(awk -F: '{e=$2+$3} e>m{m=e} END{print m}' /etc/subuid /etc/subgid)` (the first free id), then `usermod --add-subuids $S-$((S+65535)) --add-subgids $S-$((S+65535)) ACCOUNT`. NEVER a fixed range such as 100000-165535: it is the range the machine's first user already has. The database container runs as a user that needs a range |
| `systemctl --user show-environment >/dev/null && echo ok` | `ok` | log in with a full session (ssh or console), not `su` |
| `nvidia-smi -L` | one `GPU n:` line per card | the GPU driver is missing: ask an admin |
| `$PY -c 'import sys; print(sys.version_info >= (3, 12))'` | `True` | if `python3.12` exists, set `PY=python3.12`. Otherwise install a Python 3.12 in your home, no admin needed: `curl -LsSf https://astral.sh/uv/install.sh \| UV_NO_MODIFY_PATH=1 sh`, then `$HOME/.local/bin/uv python install 3.12`, then `PY=$($HOME/.local/bin/uv python find 3.12)` (it prints a path ending in `python3.12`). Set `INSTALL` again after changing `PY`. On RHEL 9 and its rebuilds `python3` is 3.9, which stops at the first command with a `SyntaxError` |
| `nvidia-ctk cdi list` (only if jobs will start GPU containers) | a line `nvidia.com/gpu=0` per card | ask an admin to run `nvidia-ctk cdi generate --output=/etc/cdi/nvidia.yaml` once |

If `nvidia-smi topo -m` shows the same CPU Affinity for every GPU and that is not every CPU, note it (for example
`0-23,48-71`): step 3 uses it.

## Step 2. Get the code

```
git clone REPOSITORY_URL "$REPO"
```

Use the address your team gives you; the folder must be `$REPO`.

## Step 3. Write the site file

```
$INSTALL detect > "$SITE"
```

Expected: a file that starts with `# Draft site file for HOSTNAME, from detect.py.` and, when you have no root and no passwordless
sudo, contains `mode = "user"`. Then add the release to build, at the end of the file, exactly:

```
cat >> "$SITE" <<'EOF'

[slurm]
version = "26.05.6"
sha256 = "386a0d624fa7c730cf4dfa9171bf6dc66b6816b5683242c5271879999a54a9a7"
EOF
```

The draft names your primary group as `admin_group` (the group allowed to use `urgent.py`). Check: `getent group "$(grep '^admin_group' "$SITE" | cut -d'"' -f2)"` prints a line. If it prints nothing, set `admin_group` in `$SITE` to a group that exists (`id -gn` prints yours).

If you noted a shared CPU Affinity in step 1, add two lines to the `[[nodes]]` table (replace the numbers): `fast_cpus` is the cores
of the GPUs, `cores_per_gpu` is how many CPUs each GPU job may hold:

```
sed -i 's/^real_memory_mb = .*/&\nfast_cpus = "0-23,48-71"\ncores_per_gpu = 12/' "$SITE"
```

If every GPU has a different CPU Affinity, or there is none, skip this. If the machine has one kind of core and one socket, skip it.

If this account already ran a Slurm in `$ROOT` (a hand build, or an earlier install with another site file), keep its name:
`cat "$ROOT"/state/clustername` prints `NAME|NUMBER`. Add `cluster_name = "NAME"` to `$SITE` as a top-level line, above the first
table, beside `name = ...` (not under `[[nodes]]`). `apply` then reuses that Slurm's `etc/slurm.key`, `etc/db.pass` and database, and
its accounting history stays. Without the line `apply` stops before building and names the value to set. Its running daemons need no
stopping, and the build and unit files are replaced in place. `squeue -h` must print nothing first (rule 4).

Show what would be written, without writing:

```
$INSTALL render --out /tmp/gpujobs-render
```

Expected last line: `rendered 12 file(s) under /tmp/gpujobs-render` (13 with `fast_cpus`). If it prints an error beginning
`site file:` instead, it names the field to fix.

## Step 4. Install, start and test: one command

```
$INSTALL apply --smoke
```

A node an admin or a teammate has drained starts no job, so the test below cannot pass on it: `sinfo -h -o '%T %E'` prints `drained`
and the reason. Run `scontrol update nodename=$(hostname -s) state=resume` before `apply --smoke`, and put the node back afterwards with
`scontrol update nodename=$(hostname -s) state=drain reason="THE SAME REASON"`. Nothing else is needed. The test's jobs only print and sleep.

It checks everything first and stops listing EVERY problem at once, before it builds or writes anything. Then it builds Slurm in a
rootless container (several minutes the first time; later runs reuse the build), writes the files, starts the services in order, and
runs a short test: it submits one more one-GPU job than the machine has GPUs and checks that every GPU runs one job, one waits,
each gets its own GPU, and accounting records them.

The first run prints only `note: user mode installs the slurm component only...` for the whole build (about 6 minutes on a 96-CPU
node; `$ROOT/log/make.log` shows it moving). When you work over an ssh connection that may drop, start it detached and read the
file: `nohup $INSTALL apply --smoke > $HOME/apply.log 2>&1 &`, then `cat $HOME/apply.log`. A second run reuses the build and takes about
a minute.

Expected last lines:

```
installed 12 file(s); units started. Add `source /home/ACCOUNT/.bashrc.d/slurm.sh` to your shell startup (a file in ~/.bashrc.d is read by the usual .bashrc).
SMOKE OK
```

(13 files with `fast_cpus`; your home folder in place of `/home/ACCOUNT`.) `SMOKE OK` means: the node registered as idle, every GPU ran one
job while one more waited, the jobs printed as many different `CUDA_VISIBLE_DEVICES` as the machine has GPUs, and accounting
recorded all of them. Each job's output is kept under `$ROOT/log/smoke/`.

## Step 5. Put Slurm on your PATH

If `grep -c bashrc.d ~/.bashrc` prints `0` (the file is not read at login), run:

```
echo 'source $HOME/.bashrc.d/slurm.sh' >> ~/.bashrc
```

If the shell file lives elsewhere (`[user] shell_env_file`), use that path. Then start a new shell, or run `source ~/.bashrc.d/slurm.sh`.
Check: `command -v sbatch` prints a path under `$ROOT`, and `sinfo -h -o '%T'` prints `idle`.

## Step 6. Verify

```
$INSTALL check
```

Expected (two lines):

```
ok       installed files match the rendered ones
ok       every daemon, client and plugin is built and loads on this host
```

If your jobs start containers that call Slurm (`USER_MODE_USE.md`), check each such image once:

```
$INSTALL check-image docker.io/library/ubuntu:24.04
```

Expected: `ok       every slurm file loads inside docker.io/library/ubuntu:24.04`. A line starting `MISSING` names each library or file
that is missing; run `$INSTALL apply` again after fixing the site file.

## Failures: the exact message and what to do

`apply` prints each as `REFUSED: MESSAGE` on the error stream and exits with status 1. Fix every line printed, then run it again.

| Message (starts with) | Remedy |
|---|---|
| `running as root` | log in as the account that will run Slurm |
| `linger is off for ACCOUNT` | an admin runs `loginctl enable-linger ACCOUNT` |
| `/run/user/UID does not exist` | enable linger, then log out and in |
| `systemctl --user cannot reach the account's manager` | log in with a full session, not `su`; or `export XDG_RUNTIME_DIR=/run/user/$(id -u)` |
| `no podman on this machine` | ask an admin to install rootless podman 4.4 or newer |
| `podman X has no quadlet generator` | podman is older than 4.4: ask an admin to upgrade it |
| `port 16817 (slurmctld) is in use by another process` | something else uses it. Set a free port in the site file: `[user]` then `ctld_port = 17817`, run `apply` again. Do the same for `slurmd_port`, `dbd_port`, `db_port` |
| `this machine is 'A' but the site file's node is 'B'` | the first `[[nodes]]` `name` must be this machine's short host name (`hostname -s`) |
| `GPU device /dev/nvidiaN ... does not exist` | the site file lists a GPU this machine does not have: run `$INSTALL detect` again and compare |
| `slurm has N running job(s)` | wait for them to finish, then `apply` |
| `fast_cpus = '...' is not the cores of the GPUs' NUMA node` | use the CPU Affinity that `nvidia-smi topo -m` shows, or remove `fast_cpus` |
| `constrain_devices = true`, `job_swap_percent is set`, `[user] auth = "munge"`, `the site file asks for something user mode does not install` | remove what the message names from the site file: it needs admin rights |
| `the build container's repositories lack package(s): ...` | the build image's repositories do not have those packages: set `[user] build_image` to `docker.io/library/almalinux:9` or `docker.io/library/ubuntu:24.04` |
| `configure found no library for: HAVE_...` | a library the build needs was not found; the lines of `$ROOT/log/configure.log` containing `WARNING` say which |
| `... could not be inspected on this host` | a built file cannot run here (`ldd` could not read it): `ls -l` the file named; if it is missing or empty, remove `$ROOT/26.05.6/.gpujobs-build.json` (it exists once a build passed) and run `apply` again to rebuild |
| `... needs libX, which this host does not have` | add the library file to `bundle_libraries` in the site file's `[user]` table (add the table if there is none), for example `bundle_libraries = ["libX.so.[0-9]*"]` (a file name or glob in the build container's library folder), and run `apply`: it is copied beside Slurm |
| `ACCOUNT has no subordinate subuid or subgid range` | an admin gives the account 65536 free ids with the two commands of Step 1 (first free id from `/etc/subuid` and `/etc/subgid`, then `usermod`) |
| `admin_group = 'G' is not a group on this machine` | set `admin_group` in the site file to a group that exists (`id -gn`) |
| `FAILED (N): podman pull ...` | the machine cannot reach the image registry for the database image: check `podman pull docker.io/library/mariadb:11` by hand, or set `[user] db_image` to a reachable copy, then run `apply` again |
| `... holds a slurm that ran as cluster 'NAME', but the site file's cluster is 'OTHER'` | an earlier Slurm of this account used NAME: add `cluster_name = "NAME"` at the top of the site file (Step 3), or set `[user] root` elsewhere for a new Slurm |
| `SMOKE FAIL: the node is not idle ... after slurmd started` | the node is drained (`sinfo -h -o '%T %E'` prints `drained` and why): resume it for the test and drain it again after (Step 4). Otherwise slurmd has not registered with slurmctld: read `$ROOT/log/slurmd.log` and `$ROOT/log/slurmctld.log` |
| `fatal: CLUSTER NAME MISMATCH` in `$ROOT/log/slurmctld.log` | the site file's cluster name differs from `$ROOT/state/clustername` (the part before the `\|`). Set `cluster_name` as in Step 3 and run `apply` again |
| `SMOKE FAIL: the N one-GPU jobs saw M different CUDA_VISIBLE_DEVICES` | two jobs that ran together were given the same card: the `[[nodes.gpus]]` list of the site file does not match the machine (`nvidia-smi -L` lists the real cards; `$INSTALL detect` drafts the list). Fix the site file, run `apply` again, and tell the installation's owner if it repeats |
| `MISSING  .../26.05.6 (slurm is not built` (from `check`) | run `$INSTALL apply` |
| `DIFFERS  .../slurm.key (mode 0644, want 0600)` or `db.pass (...)` (from `check`) | `chmod 600 "$ROOT"/etc/slurm.key "$ROOT"/etc/db.pass`; if the key was readable by others, tell the installation's owner: it must be replaced (with no job running, delete `$ROOT/etc/slurm.key` and run `apply`, which makes a new one) |
| `no package list is verified for OS` | the build image is another system: use one of the two named above |

Failures you can meet later, in a job or a container:

| Message | Meaning and remedy |
|---|---|
| `Invalid user for SlurmUser ACCOUNT` (inside a container) | the container does not know your user name. Start it with `gpu_container.py --slurm` (`USER_MODE_USE.md`), never by hand |
| `serializer_required: could not find plugin for application/json` | the container image has no `libjson-c`. `$INSTALL check-image IMAGE` shows it; start the container with `gpu_container.py --slurm`, which sets `LD_LIBRARY_PATH` to the folder holding the copy |
| a container cannot connect to the credential socket (`Permission denied`, SELinux enforcing) | start it with `gpu_container.py --slurm`: it turns SELinux separation off for that container, which a socket of an unconfined service needs |
| `Permission denied` when a container runs a Slurm binary | a private SELinux label (`:Z`) is on the Slurm folder. Run `chcon -R -l s0 "$ROOT/26.05.6" "$ROOT/deps" "$ROOT/etc"`; a build made by this installer uses the shared label `:z` |
| `cannot create http_parser context` in `$ROOT/log/slurmd.log` | the build has no HTTP parser: run `$INSTALL apply` (the build now includes it) |

## Upgrade to a newer Slurm release

Change `[slurm] version` and `sha256` in the site file to the new release, then run:

```
$INSTALL upgrade-slurm
```

(`--backup-dir D` puts the backup under D instead of `$ROOT/backup`.) Jobs that WAIT are kept; the command refuses, naming them, while
a job RUNS, so wait for it or let it finish first. In this order it: refuses a release that is not newer than the running one or is more
than 18 months newer (SchedMD supports upgrades only inside that window; the message names the release to go through first, and you
run the command once for each); builds the new release beside the old under `$ROOT/<version>` (the old one stays); closes the
partitions and drains every open node, so that no waiting job starts before it is checked; stops `slurmd` and `slurmctld`; backs up
under `$ROOT/backup/slurm-DATE/` a dump of the accounting database, the state folder, the settings and the unit files, and reads each back (a backup that cannot be read stops the upgrade with nothing changed);
stops `slurmdbd`; switches the units to the new release; runs the new `slurmdbd` in the foreground until it has converted the
database; starts `slurmdbd`, `slurmctld` and `slurmd`; reopens the partitions; checks that every job that waited before still waits
with the same id, priority, dependencies and held state; and opens the nodes it drained. A node somebody else drained stays drained.

If any step after the switch fails it puts the backup back (database, state folder, settings, units), starts the old release and says
`UPGRADE FAILED ... Going back` then `RESTORED`; the exit status is 2. A failure before the switch (a build that fails, a job that
started, a backup that cannot be read) starts everything again as it was and exits 1. Exit 3 means the database is still converting:
leave it running, the message names the log and the commands that finish the upgrade. The old release's folder under `$ROOT` is never
deleted by the command: a shell that was open during the upgrade goes on using the old release's commands, which work with the new
controller, until you start a new shell. `$INSTALL upgrade-slurm` also exits 1 when somebody submits or cancels a job in the moment it
closes the partitions; run it again.

## Stop, restart and remove

Stop everything (keeps all files and the accounting history):

```
systemctl --user stop slurmd slurmctld slurmdbd sackd gpujobs-mariadb
```

Start again, in this order: `systemctl --user start gpujobs-mariadb sackd slurmdbd slurmctld slurmd`.
Check: `systemctl --user is-active gpujobs-mariadb sackd slurmdbd slurmctld slurmd` prints `active` five times.

Remove everything (this deletes the accounting history and every job record). The database runs as user 999 inside rootless
podman, so its folder belongs to a subordinate user number that the account cannot delete directly (`ls -ln "$ROOT/mariadb"` shows
it); `podman unshare` deletes it from inside the mapping.

```
systemctl --user disable --now slurmd slurmctld slurmdbd sackd gpujobs-mariadb
rm -f ~/.config/systemd/user/{sackd,slurmdbd,slurmctld,slurmd}.service ~/.config/containers/systemd/gpujobs-mariadb.container
systemctl --user daemon-reload
podman unshare rm -rf "$ROOT/mariadb"
rm -rf "$ROOT"
rm -f ~/.bashrc.d/slurm.sh
podman rmi docker.io/library/mariadb:11 docker.io/library/almalinux:9
```

Check: `test -e "$ROOT" || echo gone` prints `gone`. If it still prints nothing and `ls -ln "$ROOT"` shows a folder you cannot enter,
run `podman unshare rm -rf "$ROOT"` once more. Remove the `source` line you added to `~/.bashrc` in step 5, if any. Ask an admin to turn linger off only if nobody else needs it.

## NEVER

- NEVER use root or sudo for any step.
- NEVER edit `slurm.conf`, `slurmdbd.conf`, `gres.conf` or a unit file by hand; change the site file and run `apply`.
- NEVER restart the daemons to get a job to run; a job that does not start is waiting for a reason (`USER_MODE_USE.md`).
- NEVER run `apply` while jobs are running.
- NEVER delete `slurm.key`, `db.pass` or `$ROOT/mariadb` while Slurm is in use; the key identifies you, the folder is the accounting history.
- NEVER start GPU work outside Slurm on a machine others share.
