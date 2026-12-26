# Running jobs on a shared GPU machine: a guide for new users and their coding agents

This guide is for someone who has just been given an account on a machine run with these tools. It covers what to do
on the first day, how to submit, watch and control jobs, the jobs web page, and the rules a coding agent working for
you must follow. Your administrator gives you a separate access sheet with the details specific to your site: the
machine's name, how to reach it (ssh, VPN), where shared files live, and whether the jobs page is offered.

The full reference is `slurm/README.md` in this repository, section 7 ("Daily use"); this guide points to it where
more detail exists.

## 1. The one rule

**All computing goes through `gpujobs-submit`.** Never start GPU work, or anything that runs for more than a few
minutes or holds more than a few GB of memory, directly in your shell.

The machine is shared, and its scheduler (slurm) gives each job the GPU, cores and memory it asked for, no more. Work
started outside slurm takes resources slurm believes are free, so it slows or kills other people's jobs. On machines
whose GPU shares the system memory (unified memory, as on NVIDIA's Grace Blackwell boxes), GPU memory *is* system memory: a
process outside slurm that fills it can bring the whole machine down for everyone. Work outside slurm is reported to
the administrators (`gpujobs-audit`).

Editing code, reading files, installing packages and short checks (seconds, no GPU) are fine in your shell.

## 2. First login

Run these once and keep the output if anything fails; your administrator can run `install.py user check YOURNAME`
to see the same from their side.

    gpujobs-status          # the queue, who holds the GPU, and why jobs wait; must run without an error
    squeue -u $USER         # slurm answers (empty is fine)
    uname -m                # the processor architecture: aarch64 (ARM) or x86_64
    nvidia-smi              # the GPU and the CUDA version its driver supports

**Python.** Make your own environment in your home folder or project folder. A system-wide `uv` may not be usable by
every account; install your own if `uv --version` fails:

    curl -LsSf https://astral.sh/uv/install.sh | sh     # puts uv in ~/.local/bin

On an `aarch64` machine, install packages built for ARM and for the CUDA version `nvidia-smi` reports (for PyTorch,
the matching CUDA wheel index). Check the GPU is usable **inside a job**, not in your shell (section 3, example 1).

**Where things live.**

| What | Where |
| --- | --- |
| Your code and environments | your home folder, or the shared project folder on your access sheet |
| Job logs | `/var/lib/gpujobs/logs/` unless you pass `--log PATH`; `gpujobs-submit` prints the path |
| The job tools | `gpujobs-*` commands on your `PATH` (`/usr/local/bin`) |

## 3. Submitting a job

Every submission names a project, says what the job is, says whether re-running it continues or starts over, says
how it was checked, and gives the command after `--`:

    gpujobs-submit --project myproj --what 'train the baseline' --class restart --gpu --name baseline \
        --check 'python train.py --dry-run' -- python train.py

| Option | Meaning |
| --- | --- |
| `--project NAME` | your project's short name (no `:`); used for grouping and usage per project |
| `--what 'TEXT'` | one line: what the job is; shown on the jobs page |
| `--class resume` | running the command again **continues** from its last checkpoint. The job may be stopped and requeued to make room for urgent or GPU work, and restarts later by itself. It must come with `--resume-ok`, your statement that the command really resumes. On a machine whose cores differ in speed (where the site turns `fill_fast_cores` on), a CPU-only `resume` job takes the fast cores first while they are free, and a GPU job that needs them requeues it: saving a checkpoint when the job gets SIGTERM (it has 2 minutes) means nothing is lost. |
| `--class restart` | running it again starts over. The job is never pre-empted; use it for work without checkpoints. |
| `--gpu` / `--gpus N` | ask for one GPU / N GPUs; leave out for a CPU-only job |
| `--name NAME` | the same name on every run of the same kind of job: memory is then sized from its earlier runs |
| `--mem 24G` | memory for the job (section 4) |
| `--cpus N` | cores; a GPU job gets the site's cores per GPU by default, a CPU job 4 |
| `--check 'CMD'` | a fast command (seconds, at most 4 minutes, no GPU) that tries the job's steps on its real inputs; it runs before anything is queued, and a failure refuses the job |
| `--no-check 'REASON'` | instead of `--check`, when no smaller trial exists; the reason is kept with the job |
| `--after JOBID` | start only after that job has finished successfully |
| `--level low\|normal\|high` | where it waits among the others (default `normal`); where the site turns pausing on, a waiting CPU job also pauses running CPU jobs of a lower level (section 4) |
| `--workdir DIR` | the folder the job runs in (default: where you submit from) |
| `--log PATH` | where its log goes |
| `--dry-run` | print the batch script and change nothing; add `--run-check` to run the check too |

One of `--check` or `--no-check` is required. A job with one GPU that would have to wait may be refused until it says where its results go (`--fetch-back DIR`, section 5,
"A job for the best machine that is free") or why it must run here (`--local-reason 'why'`). `gpujobs-submit` prints the job number and its log:

    [submit] job 4012 (steady: ...); log /var/lib/gpujobs/logs/baseline-20261211-153000.log

**Example 1, first job: see the GPU from inside slurm.**

    gpujobs-submit --project myproj --what 'first GPU test' --class restart --gpu --name gpu-hello --mem 4G \
        --no-check 'the job is itself the test' --local-reason 'it looks at this machine' -- nvidia-smi -L
    gpujobs-wait <job number>       # returns when it has finished, with its final state and usage
    cat <the log path it printed>

**Example 2, a CPU-only job.**

    gpujobs-submit --project myproj --what 'prepare the data' --class restart --cpus 4 --mem 8G --name prep \
        --check 'python prep.py --limit 10' -- python prep.py

**Example 3, a long training run that checkpoints.**

    gpujobs-submit --project myproj --what 'train, 200 epochs' --class resume --resume-ok --gpu --name train-big \
        --mem 40G --check 'python train.py --epochs 1 --limit 2 --device cpu' -- python train.py --resume-from-latest

## 4. Memory, cores and why a job waits

- **Memory is a hard cap.** A job gets exactly `--mem`; there is no swap. A job that passes it is killed with
  `OUT_OF_MEMORY`. On a unified-memory machine `--mem` must cover the GPU's memory too (model, activations, CUDA
  context), not only the Python process.
- **Without `--mem`**, a job with a `--name` that has run cleanly before asks for its highest recent peak plus 10
  percent. **A GPU job with no history asks for the whole machine**, so it waits until nothing else runs. Give the
  first run of a new job an explicit `--mem`; after that, leave it out or follow the advice in the log.
- **Every log ends with what the run used** and a suggestion for next time:

      [job] used: memory peak 9.4 GB of 42.9 GB asked (22%), ...; cores 1.7 on average of 8 held (21%); on CPUs 0-7
      [job] for the same work next time: --mem 10G --cpus 3

  Ask for what the job needs: an over-ask keeps other people's jobs waiting.
- **Why is my job waiting?** `gpujobs-status` (and the jobs page) explains each waiting job: free memory and cores,
  what it lacks, and which running jobs hold it. No tool estimates a start time; jobs have no time limit.
- **Levels, pausing and priority users.** A job's level (`--level`, default `normal`) orders the waiting line. Where
  the site turns pausing on (its site file's `pause_lower_levels`), a waiting CPU-only job also takes the cores it needs
  from running CPU-only jobs of a lower level: the scheduler's agent pauses them (they keep their memory and lose no
  work) and resumes them when the waiting job has finished, choosing fast cores first on a machine whose cores differ.
  If memory rather than cores is short, it requeues a lower-level job that continues from its checkpoint instead
  (never a `restart` job). Urgent and service jobs are never paused, and a job never pauses one of its own level.
  A site may name priority users (`priority_users`), whose jobs count as at least the level it gives them, whatever
  they asked for. So a full machine is not always taken: `gpujobs-status` and the jobs page mark the running jobs that
  pause for higher-level work. **On the GPU** only a running job of level `low` and class `resume` makes way: it goes back
  in the line when that lets a waiting `normal` or `high` job start, continues from its checkpoint later, and is then left
  alone until it has run an hour. Submit GPU work at `low` when it may wait for others'; all other GPU jobs run to their end.
- To shrink a **waiting** job's memory without resubmitting: `scontrol update jobid=J MinMemoryNode=12288`
  (megabytes). Details in the README, section 7.

## 5. Watching and controlling your jobs

    gpujobs-status                       # everything running and waiting, and the GPU's state
    gpujobs-usage                        # hours used in the last 30 days, by person, machine and project
    squeue -u $USER                      # your jobs, slurm's own view
    gpujobs-wait J                       # block until J and everything chained after it has finished
    sacct -j J -o JobID,State,ExitCode,Elapsed,MaxRSS   # a finished job's record
    gpujobs-pause --dry-run J            # what pausing would lose; then, with what ends the pause:
    gpujobs-pause J --until-done 'myproj:sweep-*'   # starts again by itself once that work is done; or --until-time +2h
    gpujobs-resume J                     # resume a paused job now
    gpujobs-kill J --reason 'wrong config'   # cancel for good

You can act only on your own jobs. A `resume` job you see go back to `PENDING` was requeued to make room; it
restarts by itself from its checkpoint. Urgent work (administrators only) may requeue `resume` jobs.

### A job for the best machine that is free

A job with one GPU that names its results folder and no `--site` starts on the fastest machine of yours that can take it,
this one or another, and may move while it runs (a job without a GPU: below):

    gpujobs-submit --project myproj --what 'train the model' --class resume --resume-ok --name train1 --gpu --mem 24G \
        --repo ~/myproj --entry train.py --data data/small --fetch-back runs/train1 \
        --check 'python train.py --dry-run' -- python train.py

`--repo` and `--entry` may be left out when you stand in the project's git folder and the command starts Python. Folders outside the
project work too: name each one the job writes with `--fetch-back` and each one it only reads with `--data`, and settings files with
`--also`; the paths in your command are changed for the machine it runs on. A job that must run here says why with `--local-reason 'why'`.

It stays one job here, with one number and one log, and its results come home to `runs/train1` all the time. Write
checkpoints into that folder: a `resume` job moves to a faster machine when that saves time, and goes on from them. A
`restart` job never moves. A file there that somebody else changed meanwhile is not replaced: the job's own goes to `.from-there` in that folder. Its page says where it is and why.

A job without `--gpu` takes `--fetch-back` too. It starts here whenever there is room, and goes to another slurm of yours only
while it would wait here and that one has room with no job waiting. It never moves once it has begun, and never goes to a
service that lends machines, so the options below do not apply to it.

A machine that costs credit is used only when you give `--spend N`, the most the job may use there. (One exception: an account whose entry says that unused credit is lost soon,
`use_up_days`. In those days a job uses it unasked, and stops when it renews.) `--paid` then says when:

- not given: a cheap kind, after the job has waited an hour.
- `--paid now`: at once when no machine without a price is free; say what waits for the result with `--paid-why 'TEXT'`.
- `--paid no`: never.

If your jobs could use much of what is left, you are asked first; `gpujobs-submit` says how to answer
(`gpujobs-pool paid JOB now|default|no`, `now` with `--why 'TEXT'`). The README, section 7, has every option.

### Using a machine a service lends (Google Colab, Kaggle)

Where the site offers one, `--site colab` sends a job to a machine of your own Colab account and brings its results home. You
set it up once with your own account (README, section 7, "Setting up Colab", "Setting up Kaggle" and "A first job on a new machine"); it serves your jobs only.

    gpujobs-credit                       # what is left in your account, and what each kind of machine costs
    gpujobs-submit --project myproj --what 'train on a T4' --class resume --resume-ok --name train1 \
        --site colab --accel T4 --spend 5 --repo ~/myproj --entry train.py --fetch-back runs/train1 \
        --check 'python train.py --dry-run' -- python train.py

`--spend` is the most the job may use, in Colab's own units; the job is stopped when it is used up. Only the folder named by
`--fetch-back` comes home, so write every result and checkpoint there. Your code and data leave the machine for the
service: ask whoever owns them first.

`--site kaggle --accel NvidiaTeslaT4` does the same with the free GPU hours Kaggle gives your account each week; there `--spend` is in
hours, and the results come home only when the run has ended.

Packages there come from your `uv.lock` (README, section 7).

### Adding a machine of your own

You can add another slurm machine you have an ssh login for, or your own Colab or Kaggle account, without asking an admin. It serves your
jobs only.

    gpujobs-pool add lab --kind slurm --host lab-login     # asks for what is missing, tries the machine, then asks before it saves
    gpujobs-pool list                                      # every machine you may use, and how busy each is
    gpujobs-pool remove lab                                # no new jobs; it goes once its last job has ended

A laptop that accepts no logins, such as a MacBook, can take your jobs too. Run this on it, `HOST` being how ssh there reaches this machine:

    ssh HOST gpujobs-pool worker | python3 - install --host HOST --name mymac

It works on mains power only, one job at a time, and a closed lid only pauses a job. `python3 ~/.gpujobs/worker.py off` there stops it.

Then send a job there with `--site lab`. `gpujobs-pool test lab` says what is missing when that does not work. The tools also read what
the machine is made of and time it with a job of about a minute; the page "Specifications" shows both.

To let a colleague use your Colab account, or a machine of yours that is part of this pool part of the time:

    gpujobs-pool lend mycolab --to alice --credit 20/month     # they send jobs with --site mycolab@YOU; your sign-in stays yours
    gpujobs-pool who                                           # what is lent, and what is left
    gpujobs-pool take-back mycolab --from alice

What others lend you stands in `gpujobs-pool list`. Whoever lends you an account can read what your jobs send there. The README, section 7, has
the limits and what cannot be lent.

## 6. The jobs page

Your access sheet gives the page's address and how you reach it. Usually it is a web address on the site's private
network (for example over Tailscale), with a sign-in page:

- **GitHub:** where the page shows "Sign in with GitHub", use that with the GitHub account your administrator registered;
  you need no password. Otherwise, or if you were given a password:
- **Email address:** your account name at the site, as your administrator gives it (for example `alice@site.local`;
  it is not your real email address).
- **Password:** handed to you privately by your administrator. Ask them to change it if it is ever shown to
  anyone else.

One sign-in lasts for many days on the same browser, through restarts. The page shows every unfinished job, and
pause, resume and kill buttons on your own jobs only. Views: Queue, History, Use, Machines (every machine you may
use: whether it is free, what it is, what it costs and how to send a job there), and a page per job with its command, log
(with an errors-only filter), usage and events.

Some sites offer the page over ssh instead, with no sign-in page: add to your **own computer's** `~/.ssh/config`, in
the machine's `Host` block, `LocalForward 18080 /run/gpujobs-portal.sock`, and, while an `ssh` session to the machine
is open, open http://localhost:18080. Your access sheet says which applies.

## 7. Rules for your coding agent

Paste this block into your project's agent instructions (`CLAUDE.md`, `AGENTS.md` or similar):

```text
## Running work on the shared GPU machine
- Every GPU job, and any process expected to run longer than a few minutes or hold more than a few GB of memory, is
  submitted with `gpujobs-submit`; never run it directly in the shell, never in the background with `&` or `nohup`.
- Each submission states `--project`, `--what`, `--class resume|restart`, `--name` (same name for the same kind of job)
  and either `--check '<fast dry run of the real pipeline, no GPU, under 4 min>'` or `--no-check '<reason>'`.
- A new job's first run sets `--mem` explicitly (GPU memory counts on unified-memory machines); later runs follow the
  `[job] for the same work next time:` line at the end of the previous log.
- Use `--class resume --resume-ok` only when re-running the command continues from a checkpoint.
- Wait for a job with `gpujobs-wait <id>`, then read its log; do not poll `squeue` in a tight loop.
- A waiting job: read `gpujobs-status` for the reason; never resubmit a duplicate to "get it going".
- Act only on this user's own jobs. Never pause, kill or requeue anyone else's.
- Send work to a service such as Colab or Kaggle (`--site colab`, `--site kaggle`) only when the user asked for that job to go there: code and data leave
  this machine, and it uses the user's own credit.
- A refusal from `gpujobs-submit` names its remedy: apply it; do not look for a way round it.
```

## 8. When something goes wrong

| You see | What it means | What to do |
| --- | --- | --- |
| `REFUSED ...` from `gpujobs-submit` | the submission broke a rule (missing `--check`, a failed check, a bad option) | the message names the fix |
| `OUT_OF_MEMORY` in `sacct`, or `[job] ... killed` in the log | the job passed its `--mem` | resubmit with the `--mem` the log's last line suggests |
| the job is `PENDING` for a long time | not enough free memory, cores or GPU for what it asked | `gpujobs-status` names what it lacks and who holds it; ask for less if the ask was generous |
| `PENDING` again after running | a `resume` job requeued for urgent or GPU work | nothing: it continues from its checkpoint |
| the job is refused for "part-time" machines | your account is not on the lent machines | leave out `--anywhere`; your jobs run on the main machine |
| `gpujobs-status` or `squeue` fails with a connection or permission error | your account is not fully set up | send the output to your administrator |

## 9. What you cannot do, by design

- Submit urgent work, or act on other people's jobs: administrators only.
- Use another site's machines (`--site`) unless your administrator set that up for you. A service such as Colab also needs your own account there (section 5).
- Run on lent part-time machines unless your administrator added you to them (you need an account there too).
