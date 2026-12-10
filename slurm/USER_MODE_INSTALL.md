# Installing Slurm on a machine where you have no admin rights

This sets up Slurm for GPU jobs under your own account: no root, no sudo, no package manager. One site file and one
command build it, start it and test it. Daily use is in `USER_MODE_USE.md`.

## RULES

Follow these exactly. Each rule has the command that checks it and the output that means it holds.

1. MUST run every command below as the one account that will run Slurm. NEVER use root or sudo.
   Check: `id -u` prints a number that is not `0`.
2. MUST have "linger" on for that account before the install. It keeps your services running after you log out, and only an
   admin can turn it on (`loginctl enable-linger ACCOUNT`, once). It is the only thing an admin does.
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
INSTALL="python3 $REPO/slurm/install/install.py --site $SITE"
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

Every request needs your key. Listening on 127.0.0.1 only would need the host name to resolve there or a firewall rule, both
admin rights, so there is no setting for it.

## Limits you accept

- Slurm cannot fence cores, memory or GPUs without cgroup rights. A job's GPUs are the ones Slurm puts in `CUDA_VISIBLE_DEVICES`;
  nothing stops a process from opening another card. Sharing is cooperative: see rule 2 of `USER_MODE_USE.md`.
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
| `systemctl --user show-environment >/dev/null && echo ok` | `ok` | log in with a full session (ssh or console), not `su` |
| `nvidia-smi -L` | one `GPU n:` line per card | the GPU driver is missing: ask an admin |
| `command -v python3` | a path | ask an admin to install python3 |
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

If you noted a shared CPU Affinity in step 1, add two lines to the `[[nodes]]` table (replace the numbers): `fast_cpus` is the cores
of the GPUs, `cores_per_gpu` is how many CPUs each GPU job may hold:

```
sed -i 's/^real_memory_mb = .*/&\nfast_cpus = "0-23,48-71"\ncores_per_gpu = 12/' "$SITE"
```

If every GPU has a different CPU Affinity, or there is none, skip this. If the machine has one kind of core and one socket, skip it.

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

It checks everything first and stops listing EVERY problem at once, before it builds or writes anything. Then it builds Slurm in a
rootless container (several minutes the first time; later runs reuse the build), writes the files, starts the services in order, and
runs a short test: it submits one more one-GPU job than the machine has GPUs and checks that every GPU runs one job, one waits,
each gets its own GPU, and accounting records them.

Expected last lines:

```
installed 13 file(s); units started. Add `source /home/ACCOUNT/.bashrc.d/slurm.sh` to your shell startup (a file in ~/.bashrc.d is read by the usual .bashrc).
SMOKE OK
```

(14 files with `fast_cpus`; your home folder in place of `/home/ACCOUNT`.)

## Step 5. Put Slurm on your PATH

If `grep -q bashrc.d ~/.bashrc` prints nothing (the file is not read at login), run:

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
| `... could not be inspected on this host` or `... needs libX, which this host does not have` | a built file cannot run here; the build is reused unless the site file changed, so remove `$ROOT/26.05.6/.gpujobs-build.json` and run `apply` again |
| `no package list is verified for OS` | the build image is another system: use one of the two named above |

Failures you can meet later, in a job or a container:

| Message | Meaning and remedy |
|---|---|
| `Invalid user for SlurmUser ACCOUNT` (inside a container) | the container does not know your user name. Start it with `gpu_container.py --slurm` (`USER_MODE_USE.md`), never by hand |
| `serializer_required: could not find plugin for application/json` | the container image has no `libjson-c`. `$INSTALL check-image IMAGE` shows it; start the container with `gpu_container.py --slurm`, which sets `LD_LIBRARY_PATH` to the folder holding the copy |
| a container cannot connect to the credential socket (`Permission denied`, SELinux enforcing) | start it with `gpu_container.py --slurm`: it turns SELinux separation off for that container, which a socket of an unconfined service needs |
| `Permission denied` when a container runs a Slurm binary | a private SELinux label (`:Z`) is on the Slurm folder. Run `chcon -R -l s0 "$ROOT/26.05.6" "$ROOT/deps" "$ROOT/etc"`; a build made by this installer uses the shared label `:z` |
| `cannot create http_parser context` in `$ROOT/log/slurmd.log` | the build has no HTTP parser: run `$INSTALL apply` (the build now includes it) |

## Stop, restart and remove

Stop everything (keeps all files and the accounting history):

```
systemctl --user stop slurmd slurmctld slurmdbd sackd gpujobs-mariadb
```

Start again, in this order: `systemctl --user start gpujobs-mariadb sackd slurmdbd slurmctld slurmd`.
Check: `systemctl --user is-active gpujobs-mariadb sackd slurmdbd slurmctld slurmd` prints `active` five times.

Remove everything (this deletes the accounting history and every job record):

```
systemctl --user disable --now slurmd slurmctld slurmdbd sackd gpujobs-mariadb
rm -f ~/.config/systemd/user/{sackd,slurmdbd,slurmctld,slurmd}.service ~/.config/containers/systemd/gpujobs-mariadb.container
systemctl --user daemon-reload
rm -rf "$ROOT"
rm -f ~/.bashrc.d/slurm.sh
podman rmi docker.io/library/mariadb:11 docker.io/library/almalinux:9
```

Remove the `source` line you added to `~/.bashrc` in step 5, if any. Ask an admin to turn linger off only if nobody else needs it.

## NEVER

- NEVER use root or sudo for any step.
- NEVER edit `slurm.conf`, `slurmdbd.conf`, `gres.conf` or a unit file by hand; change the site file and run `apply`.
- NEVER restart the daemons to get a job to run; a job that does not start is waiting for a reason (`USER_MODE_USE.md`).
- NEVER run `apply` while jobs are running.
- NEVER delete `slurm.key`, `db.pass` or `$ROOT/mariadb` while Slurm is in use; the key identifies you, the folder is the accounting history.
- NEVER start GPU work outside Slurm on a machine others share.
