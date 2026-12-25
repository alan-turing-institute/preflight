# Using the GPUs through Slurm on a machine without admin rights

For everyone who runs jobs on a machine set up with `USER_MODE_INSTALL.md`: submit a GPU job, watch the queue, find the output,
start a container. The machine's GPUs are shared by agreement, so the one rule below matters.

## RULES

Follow these exactly. Each rule has the command that checks it and the output that means it holds. `REPO` and `PROJECT` are set under
"Variables" below.

One account runs Slurm and submits every job, so `squeue -u` lists everyone's jobs. A job is yours when its name starts with your
`PROJECT` and a colon (`submit.py` names every job `PROJECT:LABEL:NAME`). Rules 1 and 4 use that.

1. MUST submit every job, GPU or CPU, with `submit.py`. Check: after your submission
   `squeue -h -o '%i %j' | awk -v p="$PROJECT:" 'index($2,p)==1 {print $1}'` prints its job id.
2. NEVER start GPU work outside Slurm: not in a terminal, not with `nohup`, not in a container you start by hand, not under `tmux`.
   Nothing stops it: Slurm cannot fence the cards here, so the other people's jobs are protected only by everyone doing this.
   A process outside Slurm takes a card a waiting job was promised and can make a running job fail for lack of memory.
   Check: `"$PY" "$REPO/slurm/status.py"` prints the line `[audit] no GPU work outside slurm and the lease protocol` (more `[audit]`
   lines can follow it). A line `[audit]   pid N, ...` below `GPU work outside slurm` names a process that breaks this rule: no job owns
   it, or it belongs to a job but computes on a card that job was not given (`process of job J on card GPU-..., which job J does not
   hold`, from the card numbers Slurm lists for the job and the card uuids in the site file). A job for which Slurm lists no card is not
   compared, so a clean line does not prove every process is on its own card.
3. MUST start every container a job needs with `gpu_container.py`. NEVER pass `--device nvidia.com/gpu=...`, `--gpus` or
   `NVIDIA_VISIBLE_DEVICES` yourself: the helper gives the container exactly the GPUs Slurm gave your job, and refuses anything else.
   NEVER pass `--privileged`, mount `/dev` (`/dev/shm` is allowed) or label a container `slurm-job=...`: each shows the container cards
   the job does not hold, and the helper refuses them.
   Check: `grep -c -E '(podman|docker) run' YOUR_SCRIPT` prints `0` for every script of yours: every container starts through the
   helper (`gpu_container.py -- ...`), which refuses the flags above itself, so no script holds a `podman run` or `docker run` line.
4. MUST NOT cancel, hold, requeue or modify a job that is not yours.
   Check: `squeue -h -o '%i %j' | awk -v p="$PROJECT:" 'index($2,p)==1 {print $1}'` lists the job ids you may touch; touch only those.
5. NEVER edit `slurm.conf`, restart a Slurm daemon, or change a node's drain state to get a job running. A job that does not start is
   waiting for a reason (see "A job waits"); the owner of the installation is the only one who changes the cluster.
6. MUST say `--class resume` only for a command that continues from its latest checkpoint when run again, and then MUST add
   `--resume-ok`. Otherwise MUST say `--class restart`. A `resume` job may be stopped and requeued for other work; a `restart` job never is.
7. MUST ask for the memory and GPUs the job needs, no more: `--mem` and `--gpu` or `--gpus N`. Memory is not capped here, so a job that
   uses more than it asked for can take another job's memory.

## Variables (set once)

```
REPO=$HOME/preflight          # the folder the repository is cloned into
PROJECT=myproject             # your project's short name: letters, digits, dashes
PY=python3                    # a Python 3.12 or newer: the same PY as the install guide's Step 1
```

Check: `$PY -c 'import sys; print(sys.version_info >= (3, 12))'` prints `True`. If it prints `False` or fails, set `PY` as Step 1
of `USER_MODE_INSTALL.md` says (`python3.12`, or the path `$HOME/.local/bin/uv python find 3.12` prints).

Slurm's commands must be on your PATH. Check: `command -v sbatch` prints a path. If it prints nothing, run
`source ~/.bashrc.d/slurm.sh` (the shell file the installer wrote; ask the installer's owner for the path if it was moved).

## Submit a job

A GPU job with one GPU (replace the command after `--`):

```
"$PY" "$REPO/slurm/submit.py" --project "$PROJECT" --what 'print the GPUs the job holds' --class restart \
    --gpu --mem 8G --name demo --no-check 'demo job' -- nvidia-smi -L
```

Expected: a few lines starting `[submit]`, ending with a line that starts `[submit] job N (`. `N` is the job id. The line also ends with
`log PATH`: that file receives the job's output.

If the job uses more than one GPU, use `--gpus N` instead of `--gpu`. If it uses no GPU, leave both out and add `--cpus N`.
If the job can continue from a checkpoint, use `--class resume --resume-ok`; otherwise `--class restart`.
`--no-check REASON` says why no quick pre-queue check exists; if one does, use `--check 'COMMAND'` (a command that tries the job's steps on its inputs in seconds, without a GPU).

To see what would be submitted without queuing it, add `--dry-run`.

## Watch the queue

```
"$PY" "$REPO/slurm/status.py"
```

One line per job: `[status] N STATE USER LEVEL 1 GPU NAME on NODE | memory | what` (`USER` is the shared account, not a person; the
`NAME` starts with the project), then the card line. There is ONE `[card]` line for the whole machine: `[card] FREE` means no job and
no process holds any card; `[card] HELD by slurm job N` means at least one card is held, and names who. On a machine with several
cards, `[card] HELD` does not mean every card is busy: `scontrol show job -d N` shows the cards of job N as `GRES=gpu:1(IDX:2)` (card 2).

Your jobs only: `squeue -h -o '%i %T %j' | awk -v p="$PROJECT:" 'index($3,p)==1'`. Wait for one job and its chain:
`"$PY" "$REPO/slurm/wait.py" N` (exit status 0 when every job completed).

## Find the output

The log named on the `[submit] job N` line. Read it with `tail -f PATH` while the job runs. A job's final state and what it used:
`sacct -j N -o JobID,JobName,State,Elapsed,AllocTRES%40` (a finished job shows `COMPLETED` and `gres/gpu=1`).

## A job waits

If a job of yours (rule 4's check) shows `PD` (pending), read the reason in the `status.py` line for the job (the text after `|`), or in
`squeue -j N -o '%r'`. Then:

- if the reason is `Resources` or `Priority`: the GPUs or cores are in use; wait. Do not change anything.
- if it is `Dependency`: the job you chained it after has not finished; wait for it.
- if it is `Invalid account` or anything else: tell the owner of the installation; do not resubmit in a loop.

## Containers

Start a job's container only through the helper, from inside the job (the command after `--` in `submit.py` is the job):

```
"$PY" "$REPO/slurm/submit.py" --project "$PROJECT" --what 'run a container on the held GPU' --class restart \
    --gpu --mem 16G --name box --no-check 'demo job' -- \
    "$PY" "$REPO/slurm/gpu_container.py" -- -v "$HOME/data:/data" docker.io/pytorch/pytorch:2.10.0-cuda12.6-cudnn9-runtime python -c 'import torch; print(torch.cuda.device_count())'
```

What the helper does: it reads the GPUs Slurm gave the job, gives the container those cards and no others, labels it `slurm-job=N`
(Slurm's end-of-job script stops a labelled container when its job ends), and puts everything after the first `--` on the `podman run`
line unchanged. Expected output of the example: a line with the number of GPUs the job holds, for one GPU `1`.

Choose the options by condition:

- if the container calls Slurm commands (`squeue`, `sbatch`, `scontrol`): add `--slurm` before the `--`;
- if several tasks of the job talk through NCCL: add `--share-host`;
- if the container needs no GPU: add `--no-gpu`;
- to see the command without running it: add `--dry-run`.

`gpu_container.py --slurm` needs rootless podman. A container with a GPU needs the machine's CDI list to name the cards: check `nvidia-ctk cdi list` prints a line `nvidia.com/gpu=0` for each card; if not, ask an admin to run `nvidia-ctk cdi generate --output=/etc/cdi/nvidia.yaml` once.

## What Slurm does not isolate here

- Cards: a job can open a card it was not given (rules 2 and 3). `status.py` reports it afterwards; it does not stop it.
- Memory: asked for, accounted, not capped (rule 7).
- Cores of the GPUs: a GPU job holds the cores the site file names for its card (`cores_per_gpu` of them). The site file may list every
  hardware thread of those cores as a core. If `cat /sys/devices/system/cpu/cpu0/topology/thread_siblings_list` prints two numbers
  (for example `0,48`), those two threads are one physical core, and likewise for every core; then two GPU
  jobs can run on the two threads of one physical core when every card is busy, and each is then slower than alone.

## Failures: the exact message and what to do

| Message | Meaning and remedy |
|---|---|
| `[gpu_container] REFUSED: this is not a slurm job (SLURM_JOB_ID is not set): never start GPU work outside slurm; submit it with submit.py` | you ran the helper in a terminal. Put it after `--` in a `submit.py` command |
| `REFUSED: --device nvidia.com/gpu=0: this job holds no GPU, so its container may use none (submit it with --gpus)` | the job was submitted without `--gpu` or `--gpus N`. Resubmit with one of them and remove the device option |
| `REFUSED: ... differs from the job's GPUs 1,3: leave GPU options out, this helper hands the container exactly the GPUs slurm gave the job` | you passed a device list. Remove it from the container options |
| `REFUSED: calling slurm from a container is proven with rootless podman only` | `--slurm` is not available with docker. Use podman |
| `REFUSED: --privileged: a privileged container sees every card, ...` | remove `--privileged`; the helper hands the container the job's cards without it |
| `REFUSED: a mount of /dev...: the host's device folder holds every card` | remove the `/dev` mount (`--ipc host` or `--shm-size` gives shared memory; mounting `/dev/shm` itself is allowed) |
| `REFUSED: --device /dev/nvidia...: a GPU device node is not handed over by hand` | remove it; the helper gives the cards through CDI |
| `REFUSED: a slurm-job label of your own: ...` | remove your `--label slurm-job=...`; the helper labels the container with this job |
| `REFUSED: --slurm is for a user-mode install ...` | you ran the helper from a machine whose tools are installed for a root install: use that machine's own container practice |
| `Invalid user for SlurmUser ACCOUNT` | a container that calls Slurm was started without the helper. Use `gpu_container.py --slurm` |
| `serializer_required: could not find plugin for application/json` | the image lacks `libjson-c`; start it with `--slurm`. If it still appears, tell the installation's owner: they run `install.py check-image IMAGE` |
| Slurm commands in a container fail to reach the credential socket | start it with `--slurm` (it turns SELinux separation off for that container, which the socket needs) |
| `[job] no slurm cgroup for this job: its memory is not measured and nothing fences its GPUs` | normal here. It is printed at the start of every job; it says Slurm does not fence the cards (rule 2) |
| `[job] REFUSED after N s: the card is not free: compute process(es) outside this job: pid P on U` | a process outside this job is using a card the job holds. Do not kill it. `ps -o args= -p P` shows what it is, and `scontrol listpids` lists the process ids of every job on this node: if P is in a job's list, that job (its name starts with its project) is on the wrong card, so tell its project; if P is in no list, someone started it outside Slurm (rule 2): tell the team. Then resubmit |
| `[submit] ...` ending in a refusal that starts `--cpus N: a job without GPUs may use at most` | lower `--cpus`; the other cores are held for GPU jobs |
| `no site file at ...` | `GPUJOBS_SITE` is not set: `source ~/.bashrc.d/slurm.sh` |

## NEVER

- NEVER start GPU work outside Slurm.
- NEVER pass GPU device options, `--privileged`, a `/dev` mount or a `slurm-job` label to a container yourself; use `gpu_container.py`.
- NEVER cancel or change another person's job.
- NEVER edit `slurm.conf`, restart a daemon or change a node's drain state to get a job running.
- NEVER ask for more memory or GPUs than the job needs, and NEVER use more than you asked for.
- NEVER mark a job `--class resume` unless running it again continues from its checkpoint.
