# GPU jobs through slurm

## 1. What this is

This directory turns a Linux machine with NVIDIA GPUs into a small slurm cluster with a job layer on top. Slurm
is the scheduler: it queues work, starts it when the GPU is free, and stops it again. On top of slurm the layer
adds:

- **Pause and resume.** A job that can continue from its latest checkpoint is paused by putting it back in the
  queue held, and resumed by releasing it. Every pause says what ends it, and the agent then releases the job by itself
  (section 7, "Pausing a job"). A job that cannot continue (a "steady" job) says so before it is paused.
- **Levels for waiting jobs.** Each job waits at a level, `low`, `normal` (the default) or `high`, open to everyone;
  within a level, the earlier job goes first, and keeps its place after a pause, a pre-emption or a slurm restart.
  A level orders the waiting line, and on a site with `pause_lower_levels` (section 4) a waiting CPU job also gets room
  from running CPU jobs of a lower level, which are paused, and a waiting GPU job sends low-level GPU jobs back in the line
  (section 4, "The pause rule"). Otherwise it never stops a
  running job (section 7).
- **Urgent work.** An administrator can run an urgent job now. Jobs in its way are paused, and background services
  that share the GPU through the lease (see section 5) step aside.
- **A web page** (Open OnDemand, our own page inside it) listing every GPU job with its waiting reason, log,
  efficiency, history and GPU-hours per project, with pause, resume and kill buttons.
- **Per-job metrics** (Princeton Jobstats, with Prometheus and Grafana): CPU, memory and GPU use over time.

- **One pool of all your machines.** A job can run on another slurm, on your own Colab or Kaggle account, on a laptop or on a cluster
  somebody else runs, and starts by itself on the best one that is free (section 7).

It is for any Linux machine with NVIDIA GPUs, used by one person or by several, and for one without a GPU that only queues work for
other machines (section 3, "Set up your own pool"). Everything that differs between
machines is a field in one site file (section 4); nothing is hard-coded to a machine name.

The pieces are installed by one program, `slurm/install/install.py`, in eight components: `slurm`, `tools`, `agent`,
`lease`, `fetch`, `outside`, `metrics`, `portal` (section 5).

## Quick start

**If you only submit jobs** (the machine is already set up): the tools are on your path as `gpujobs-*`. Section 7 has
every option; this is the short version.

    # run a command on the GPU. --class resume: running it again continues from its checkpoint; restart: it starts over.
    # --check: a command of seconds that tries the job's steps, run before anything is queued; or --no-check 'why there is none'
    gpujobs-submit --project myproj --what 'train the model' --class resume --resume-ok --gpu --mem 24G --name train1 \
        --check 'python train.py --dry-run' -- python train.py
    gpujobs-submit ... --dry-run -- python train.py     # print the batch script and submit nothing
    gpujobs-status                                      # the queue, who holds the GPU, and why jobs wait
    gpujobs-pause 123 --until-done myproj:train1                     # your own jobs only; it starts again by itself
    gpujobs-resume 123 ;  gpujobs-kill 123
    gpujobs-submit ... --level high -- ...              # wait ahead of normal jobs (levels: low, normal, high)

Two refusals that a first job may meet, each of which names its remedy. Where the site asks for a check, a job that has neither `--check` nor `--no-check`
is refused. And a job may be asked to say where its results go (`--fetch-back DIR`: it then starts on the best machine that is
free) or that it stays here (`--only here`). A small job to copy, for this machine or any other: section 7, "A first job on a new machine".

What else the same command can do, each set out in section 7:

| You want | Add to `gpujobs-submit` |
|---|---|
| Several copies of one job to share a card (the site must enable `shards`) | measure once with `gpujobs-sharing measure`, then submit as usual; `--max-jobs N` sets the number |
| A CPU-only job to run on a spare machine as well (a "part-time" machine, if the site lists one) | nothing for a `resume` job the machine can run; `--anywhere` if you vouch for it. For another slurm of yours too: `--fetch-back DIR` |
| A small CPU stand-in for a background service | `--service` |
| A job on another site's slurm | `--site NAME` (the site file's `[remote.NAME]`); `--fetch-back DIR` brings a folder of it home when it ends. A GPU job that would wait here is refused while the site's `idle_alternative` is idle (`--only here` keeps it here) |
| A job on a machine a service lends, such as Google Colab or Kaggle | `--site NAME --accel KIND --spend N --fetch-back DIR` (the site file's `[outside.NAME]`); `gpujobs-credit` shows what is left |
| Every machine you may use: free or not, what it is, what it costs | the jobs page, "Machines", or `gpujobs-pool list` (section 7, "The Machines page") |
| What a machine is made of, and how fast it trains | the jobs page, "Specifications"; `gpujobs-pool measure NAME` times it again (section 7, "The Specifications page") |
| Jobs on a machine or an account of your own | `gpujobs-pool add` once, then `--site NAME` as above (section 7, "Your own machines"; for a service, "Setting up Colab" or "Setting up Kaggle") |
| Urgent work (administrators only) | use `gpujobs-urgent` instead |

**If you want a pool of your own**, with your own machines and accounts: section 3, "Set up your own pool".

**If you are setting up a machine:** `sudo python3 slurm/install/install.py detect > site.toml`, edit it against the commented
example `slurm/site.example.toml` (every field is explained in section 4; unknown keys are an error), then `render`,
`check`, `apply` (section 3). The example shows each table: one `[[nodes]]` entry per machine with its `[[nodes.gpus]]`
(add `shards` there to let jobs share a card), an optional part-time machine, `[lease]`, `[metrics]` and `[portal]`.
Add each user with `install.py ... user add USER`, and administrators with `admin add USER` (section 6).

## 2. Requirements

- **Operating system: Ubuntu 24.04.** What was tested: Ubuntu 24.04 on aarch64 (64-bit Arm), for the unit tests
  and for the container test cluster in `tests/integration/`. Anything else (other Ubuntu or Debian releases,
  x86_64 machines, real multi-node clusters) is untested. The metrics component has download entries for both
  x86_64 and aarch64, but only aarch64 was exercised.
- **What `apply` and `check` say about the machine.** They refuse, before anything is touched, when the build cannot
  work: no `apt-get`, or apt offering no `slurm-wlm` or one older than 23.11 (Ubuntu 22.04 offers 21.08). They warn
  and go ahead where it is only untested: an operating system other than Ubuntu 24.04, an architecture other than
  aarch64, a site file listing more than one node.
- **Slurm 23.11 or newer, from the distribution packages, or built from a SchedMD release.** Ubuntu 24.04 ships
  23.11.4. The installer installs `slurm-wlm`, `slurmdbd`, `mariadb-server` and `munge`; with the site file's
  `[slurm]` table it builds and installs that release instead of the first two (section 4). That Ubuntu build has no NVML plugin (NVML is NVIDIA's
  management library), so GPUs are declared by device file in `gres.conf`, and slurm itself records no per-GPU
  use; the metrics component fills that gap.
- **A machine whose slurm this installer sets up.** The `slurm` component always installs and configures slurm
  itself. On a machine that already runs a slurm someone else set up (its `/etc/slurm/slurm.conf` lacks this
  installer's "Rendered from the site file" line), `apply` refuses rather than replace their settings; taking it
  over needs `apply --replace-existing-slurm`, after backing up `/etc/slurm`. Installing only this layer on top of
  someone else's slurm is not supported. To send jobs from here to a cluster that others run, nothing is installed
  there: section 7, "Running a job on somebody else's cluster".
- **An NVIDIA driver** that provides `nvidia-smi` (hardware detection uses it), on a machine whose GPUs jobs are to use.
- **Internet access during the install.** Packages come from apt. The metrics and portal components also add
  Grafana's and Open OnDemand's apt repositories and download exporters and Jobstats files from GitHub. Every
  download is pinned to a version or commit and checked against a recorded sha256 sum before use.
- **sudo.** `apply` writes under `/etc`, installs packages, and starts services, so it must run as root. `check`
  needs root as well once the site has any root-only file (section 8). `render` and `detect` do not need root
  unless the portal is on (section 8).

## 3. Install walk-through

All commands run from a checkout of this repository:

    sudo apt-get install -y git curl
    git clone https://github.com/alan-turing-institute/preflight.git && cd preflight

`--site PATH` names the site file; it defaults to
`/etc/gpujobs/site.toml`, or to the path in `$GPUJOBS_SITE`. The examples keep the draft in the current directory
and pass `--site` each time.

1. **Draft a site file** from what the machine reports (host name, CPUs, memory, GPUs, whether GPU memory is
   shared with the host):

       sudo python3 slurm/install/install.py detect > site.toml

   `detect` only reads; it writes the file to standard output. Run it with `sudo`: without, and where `sudo` would ask for a
   password, it takes you for an account that has no admin rights and drafts the smaller installation of section 10
   (`mode = "user"`). The draft sets `real_memory_mb` to the machine's memory minus 12288 MB, or minus a quarter of it on a machine with less
   than 48 GB (change that with `sudo python3 slurm/install/detect.py --reserve-mb N > site.toml`), and leaves metrics and the portal off.

2. **Edit it.** Section 4 lists every field. `slurm/site.example.toml` is a commented example. An unknown key
   anywhere is an error, so a typo cannot silently fall back to a default.

3. **Review what would be installed**, without touching the system:

       python3 slurm/install/install.py --site site.toml render --out /tmp/gpujobs-rendered

   It writes every file the enabled components would install under that directory, with their modes. Read them.

4. **Check the machine against the site file** (exit status 1 and a `DIFFERS` line per file when the installed
   files do not match; with nothing installed yet, expect every file to differ):

       sudo python3 slurm/install/install.py --site site.toml check

5. **Install**:

       sudo python3 slurm/install/install.py --site site.toml apply

   Components run in a fixed order: `slurm`, `tools`, `agent`, `lease`, `fetch`, `outside`, `metrics`, `portal` (only those the site
   file enables). First every component's refusals are collected and printed as `REFUSED:`; if there is any, nothing
   is changed. Then apt sources, packages, files, and the post-install steps (service restarts) run. The `slurm`
   component also gives slurm's accounting the cluster (`cluster_name`) and the site's `account`, between restarting
   `slurmdbd` and starting `slurmctld`; records that already exist are left alone. **`apply`
   refuses while a slurm job is running** (or completing or suspended), or when `squeue` fails, because restarting the
   slurm daemons would requeue or kill it; jobs that are only waiting are kept in slurmctld's saved state and do not
   count. Wait for the running jobs to end (`pause.py` sends a `resume` job back to its checkpoint), or install only other components with
   `apply --component NAME` (repeat the option for several; the choices are `slurm`, `tools`, `agent`, `lease`,
   `fetch`, `outside`, `metrics`, `portal`). The slurm refusal belongs to the `slurm` component, so `--component portal` does not
   trigger it. On a site with part-time machines the `slurm` component ends with `scontrol reconfigure`: their slurmd
   takes the settings from the controller at its own start, and a controller restart alone does not make it fetch them
   again. It first waits up to a minute for them to register with the restarted controller; one still not answering
   is named, and keeps its old settings until its slurmd restarts or `scontrol reconfigure` is run once it answers. A
   failed reconfigure is a warning, not a stop. A settings file copied into `/etc/slurm` by hand needs the same
   `scontrol reconfigure`.

   `apply` also copies the site file to `/etc/gpujobs/site.toml`; the agent and the tools read that copy. After
   editing the site file, run `apply` again.

6. **Let each user submit.** The generated `slurm.conf` sets `AccountingStorageEnforce=associations`, so slurm
   accepts a job only from a user its accounting database knows. For each user:

       sudo python3 slurm/install/install.py --site site.toml user add USER

   This adds USER to the site's `account` on the cluster (and the cluster and account themselves, if missing); a
   user already there is left alone, and a user slurm already knows from another account keeps that default account.
   `user remove USER` takes the user out of that account. `user check USER` then changes nothing and prints one
   `PASS` or `FAIL what -- remedy` line per check (the account exists, slurm knows the user, the tools and the state
   folders work as that user), exiting 1 on any `FAIL`.

7. **Make someone an administrator** (section 6):

       sudo python3 slurm/install/install.py --site site.toml admin add USER

   This adds the user to slurm's accounting as in step 6 if they are not there yet, adds them to the site's
   `admin_group` and sets their slurm administrator level to Operator. `admin remove USER` takes the group and the
   level away; the user can still submit.

   When the site file sets `part_time_group` (section 8, "Part-time machines"), a user who may run on the part-time
   machines is added to that group as well:

       sudo python3 slurm/install/install.py --site site.toml part-time-user add USER

   `part-time-user remove USER` takes the group away. Both are refused while the site file has no `part_time_group`.

   When the jobs page keeps its own accounts (`portal.auth = "dex-local"`), each person who may sign in gets one:

       sudo python3 slurm/install/install.py --site site.toml portal-user add USER

   This makes a password, prints it once, and stores only its bcrypt hash in the `users_file`; `--stdin` takes a
   password from standard input instead and never prints it, and `--password-file PATH` writes the made password to
   PATH (0600, owned by the user who ran sudo; its folder must exist) instead of printing it, for scripts. Running
   `add` again for a listed user sets a new password and keeps the same identity. `portal-user remove USER` takes
   the account away, also after the Unix account is gone (an unlisted name and the last account are refused: Dex
   would fall back to its default account); `portal-user list` names who may sign in. The page reads the file at the
   next `apply --component portal`. `add` needs the Unix account first: the page runs as it.

   On a site that offers GitHub (`github_client_id`, section 4), a person needs no password:

       sudo python3 slurm/install/install.py --site site.toml portal-user add USER --github GITHUB_NAME
       sudo python3 slurm/install/install.py --site site.toml apply --component portal

   This looks the name up at GitHub and stores the account's permanent number, so a renamed account stays the same person
   and nobody else can take its place. Someone who has a password keeps it and may use either; `add USER` without
   `--github` gives a GitHub-only person a password too.

8. **A machine that ran the earlier, per-user version** of these tools keeps its job records in an older state
   directory. Copy the job records, footprints and events into the new one (existing files are left alone):

       sudo python3 slurm/install/install.py --site site.toml migrate-state --from /home/OLDUSER/.local/state/slurm-gpu

   (`~/.local/state/slurm-gpu` is where the earlier version kept them.)

### Set up your own pool

A pool of your own is another installation of these tools, run by you and apart from everybody else's: its own queue, users and
records. It needs one machine that is always on and queues the work. That machine needs no GPU and no NVIDIA driver (where it has a GPU,
jobs can use it too); the rest of section 2 holds for it. The machines that do the work are added afterwards, by each user for themselves.

**You need admin rights (`sudo`) on that one machine.** An installation without them (section 10) queues work for that machine's own
GPUs and can send a job to another slurm with `--site`, but it cannot use Colab, Kaggle, a laptop or somebody else's cluster, and no job
there chooses its machine by itself. On the machines and accounts that you add, no admin rights are needed.

1. **Draft the site file** on that machine, in a checkout of this repository (`sudo`, or the draft is for an installation without admin rights):

       sudo apt-get install -y git curl
       git clone https://github.com/alan-turing-institute/preflight.git && cd preflight
       sudo python3 slurm/install/install.py detect > site.toml

2. **Look at the keys that must be set.** They are `name` at the top and, under `[[nodes]]`, `name`, `cpus` and
   `real_memory_mb`; `detect` has filled in all four (`slurm/site.example.toml` explains them, and every other key has a
   default). A job on an outside machine, such as a Colab account, is driven from here and takes 1 core and 1 GB of this
   machine while it runs (elsewhere than at Colab only as it starts and ends), so these figures also limit how many such jobs run at once.

   **Take a newer slurm than Ubuntu's**, before the first installation: a job that chooses its machine by itself needs slurm 26.11, and Ubuntu
   24.04 has 23.11, with which a job that is to run elsewhere must name the machine (`--site`). These lines make step 3 build SchedMD's release
   and install that (the figures are those of 26.11.1, the release this was last run with; section 4, "`[slurm]`"):

       printf '%s\n' '' '[slurm]' 'version = "26.11.1"' \
           'sha256 = "1f08e84898d7dc37885f029571a7ff0e576e7724dee2d8ca2a41c9dc3ed597b4"' >> site.toml

3. **Install**, and let each person submit (yourself too):

       sudo python3 slurm/install/install.py --site site.toml apply
       sudo python3 slurm/install/install.py --site site.toml user add USER
       sudo loginctl enable-linger USER      # the user's timers run without a login: they give machines back that no job looks after
       gpujobs-status                        # as USER: must answer without an error

   The walk-through above says what `apply` changes, how to look first (`render`, `check`) and how to make an administrator.

4. **Add the machines and accounts.** Each user does this once for each of theirs, without root. Where to read on, all in section 7:

   | To add | Read |
   |---|---|
   | a Google Colab account | "Setting up Colab" |
   | a Kaggle account | "Setting up Kaggle" |
   | a laptop or desktop that nobody can log in to from here, a Mac too | "A machine that accepts no logins" |
   | a cluster that somebody else runs | "Running a job on somebody else's cluster" |
   | a cluster or server you can only log in to, where these tools are installed | "Another slurm" in "Your own machines" |

   A machine *of your own* with a GPU, on which you have admin rights, gets an installation of its own (steps 1 to 3 on it). It, and any pool like this one on which you
   have a login of your own, is then added here as another slurm:

       ssh -o BatchMode=yes ME@HOST true     # must work without a question: set up an ssh key first
       gpujobs-pool add other --kind slurm --host ME@HOST --shared-account no --yes

   `ME@HOST` is your login on the machine where that pool queues (an alias of `~/.ssh/config` also does). The tools must
   be installed there and `user add ME` run there, as in step 3.

5. **Look, then send a job** to each: `gpujobs-pool list` names them, and "A first job on a new machine" (section 7) has a small job to copy, with what to add for
   each kind of machine. All commands are typed on the machine that queues. Where the other pool has lent you an account,
   `gpujobs-pool list` there names it `ACCOUNT@OWNER`, and `--site other/ACCOUNT@OWNER` from your pool sends a job to it.

## 4. The site file

TOML. Tables: the top level, `[[nodes]]` with `[[nodes.gpus]]`, `[lease]` with `[lease.services]`, `[service]`, `[outside.NAME]`, `[storage.NAME]`, `[slurm]`, `[metrics]`,
`[portal]` with `[portal.auth_settings]`. "required" means there is no default. The source of truth is
`slurm/site_config.py`.

### Top level

| Field | Default | Meaning |
|---|---|---|
| `name` | required | Short name of the site. Also the default for `cluster_name`. |
| `cluster_name` | the value of `name` | Slurm's `ClusterName`; Open OnDemand names its cluster file after it and Jobstats labels its series with it. Never change it on a running cluster: `slurmctld` refuses to start when it differs from the one in its saved state. |
| `account` | `gpujobs` | The slurm account the installer creates and `user add` puts users in. |
| `state_dir` | `/var/lib/gpujobs` | Where the job layer keeps its records and events (section 8). |
| `install_dir` | `/opt/gpujobs` | Where the tools are installed (`install_dir/slurm/`). |
| `admin_group` | `gpujobs-admin` | Unix group of administrators. Also the group allowed to submit to the `urgent` partition. |
| `unified_memory` | `false` | True when the GPU shares system memory with the host (`nvidia-smi` reports total memory as `[N/A]`). `detect` sets it. On such a site the Jobstats dashboard's GPU memory panel plots the agent's per-job series, because the GPU exporter has none to report. |
| `hostguard` | `false` | The job wrapper marks every job as the preferred out-of-memory victim (`oom_score_adj` 800, through the host memory guard in `hostguard/hostguard.py`), so a memory shortage ends a job rather than a login session, and loads the same guard in every Python a GPU job starts, so torch is refused memory the host cannot spare (see "Memory on unified-memory nodes"). The `tools` component installs the guard when this is on. |
| `dgx_gate` | `false` | Require the DGX submission gate for jobs submitted with `--entry` (other jobs are not gated). The `tools` component installs the gate (`dgx/`) and the host memory guard it checks when this is on. |
| `notify_command` | `[]` | Command (list of arguments, no shell, 30 s limit) the agent runs once per notice, with the notice in its environment. Every notice: `GPUJOBS_EVENT` (`failed`: a job ended FAILED, OUT_OF_MEMORY, TIMEOUT or NODE_FAIL; `idle`: a waste finding; `over_ask`: a running job holds at least 1 GB more memory, host plus card, than it asked for, once per run, unified-memory nodes only; `memory_stop`: the memory guard stopped a job, see "Memory on unified-memory nodes"; `fetch_failed`, `fetch_blocked`, `fetch_expired`, `fetch_then_failed`: a remote job's fetch-back, sent by `fetch_back.py` as the user, see "Bringing a remote job's folders home"), `GPUJOBS_JOB` (the job the notice is about), its `GPUJOBS_NAME`, `GPUJOBS_PROJECT` (the name's first `:` field) and `GPUJOBS_USER`, and `GPUJOBS_MESSAGE`, one plain sentence ready to send. A failure adds `GPUJOBS_STATE`; a memory stop adds `GPUJOBS_ENDED` (`by_wrapper`, `by_scancel` or `not_ended`). An idle finding is sent to both sides, at most once an hour per pair: `GPUJOBS_ROLE` is `waiting` (the job that waits) or `holding` (a running job holding what it lacks), and `GPUJOBS_OTHER_JOB` and `GPUJOBS_OTHER_PROJECT` name the other side. Names are whatever their submitter typed, with control characters shown as `?`: quote them wherever they go into a shell command or a mail header. Empty means no notification. `slurm/notify_mail.py` is a working example that mails each notice to the job's user through `sendmail` (`["/usr/bin/python3", "/opt/gpujobs/slurm/notify_mail.py", "--domain", "example.org"]`); any other channel is a script reading the same variables. |
| `job_swap_percent` | absent | The swap a job may use, in percent of its `--mem` (cgroup.conf `ConstrainSwapSpace=yes`, `AllowedSwapSpace`). `0` makes `--mem` a hard cap: a job that needs more is killed for memory, and its next `--mem auto` ask is raised (section 7). Absent: slurm's default, no swap limit, so a job at its cap goes on in swap, slowly, and its swap counts toward its peak. Applied by `scontrol reconfigure`; jobs already running keep their limits. |
| `sharing_memory_fraction` | absent | Only for sites that share a card (`shards`, below). A number above 0 and at most 1: the share of a node's jobs memory that the jobs sharing a card may fill together, counted at their measured peaks. It tightens two gates alike: `sharing.py measure` drops any level whose peak memory in use passes it (of the box's total memory), and `submit.py` caps the copies by it (of the node's jobs memory). Absent: they may fill all of it. |
| `cpus_from_history` | `recommend` | Cores for a CPU-only job given `--name` and no `--cpus` (section 7). `off`: nothing. `recommend`: `submit` prints the cores the job's 3 newest completed runs (`[tuning] history_runs`) of the same `project:class:name` justify and asks as before. `enforce`: it asks for them. The figure is their highest average cores in use (core time over wall time, from `sacct`) times 1.25 (`[tuning] cores_margin`), rounded up, from 1 to the cores the job may have. |
| `memory_from_size` | `recommend` | Memory for a job given `--size COUNT UNIT` and no `--mem` (section 7, "Memory from a declared size"). `off`: nothing. `recommend`: `submit` prints the memory the project's earlier runs of that unit justify and asks as before. `enforce`: it asks for the larger of that figure and the name's own measured one, except a figure as large as the whole box, which is printed and never applied. |
| `sharing_from_history` | `recommend` | Only for cards with `shards`: the share of the card a job with one GPU asks for, from how busy its program kept the card in earlier runs (section 7, "Sharing the card by busy time"). `off`: nothing. `recommend`: `submit` prints it and asks for the whole card. `enforce`: it asks for the share. Install the new tools before adding it. |
| `say_where` | `off` | A job that could run on another machine of its user names its results folder, or says that it stays (`--only here`; section 7, "The best machine by default"). What becomes of one that says neither: `off`: nothing. `recommend`: it is told so and queued. `waiting`: refused when it has a GPU and would wait here, else told so. `enforce`: refused. Install the new tools before adding it. |
| `idle_alternative` | `""` | The name of a `[remote.NAME]` table that takes jobs (it has a `submit_command`), or `""` for none. Turing first (section 7, "Sending a job to another site"): a GPU job submitted here that cannot start now on this box is refused while that site is idle. Each `[remote.NAME]` also takes `status_timeout_s` (default 30, above 0): how long that read of its queue may take before the site counts as unreachable. |
| `require_check` | `recommend` | A submission that states neither `--check` nor `--no-check` (section 7, "Checks before queuing"). `off`: accepted silently. `recommend`: accepted with a warning. `enforce`: refused, with the two flags named. |
| `tuning` | all defaults | Optional table of the numbers a site may tune: sizing margins and history (`auto_margin`, `unclean_margin`, `oom_bump_ratio`, `oom_min_bump_mb`, `cores_margin`, `history_runs`, `unclean_min_s`, `size_extrapolation_limit`, `cores_over_ask`), the longest an environment may take to build elsewhere (`environment_timeout_s`), check limits (`check_timeout_s`, `check_reuse_s`, `check_heavy_gb`) and the agent's pace and memory (`idle_every_s`, `idle_notice_every_s`, `copy_every_s`, `outside_keep_days`, `ended_kept`, and the memory guard's `memory_guard_min_excess_gb`) the fetch-back timer's `fetch_every_s` and `fetch_then_timeout_s`, how often other sites are read (`sites_every_s`, and `sites_metered_every_s` over a link with `link_max_mb`; what its machine is made of only every `facts_every_s`) and how many days a job sent to one is shown (`logs_a_reading`, `sent_days`), how often what is left on an account is asked (`credit_every_s`) and written down (`balance_record_s`) and over how many days its use is counted (`credit_use_days`), after how many times that pace a reading counts as old (`stale_after`), how many days before its `ends` date a machine is marked (`ends_warn_days`), when a run's busy share of the card is known (`busy_after_s`, `busy_skip_s`), the pause rule's search bound `room_search_sets`, how long a low GPU job that was put back is then left alone (`moved_again_after_s`), how long the answer of a job that was asked back for `--only here` counts (`stay_answer_s`), how long a CPU job may be paused for jobs that begin work elsewhere (`brief_pause_s`), after how long without a core it is paused for them (`core_wait_s`), how many jobs have their work elsewhere looked after without a core at once (`drivers_without_core`), for a job that may move between machines what a move takes (`move_cost_s`, used until the job has made such a copy and set-up itself) and when its owner is asked about credit (`credit_ask_share`, `credit_ask_days`, `credit_rate_days`), and `pause_settle_s`, how long a hand pause's work must be out of the queue to count as done (section 7, "Pausing a job"). Each default and meaning is in `site.example.toml`; a value must be above 0. The tools read it when they start: the agent after `apply --component agent`. Install the new tools on every node (part-time ones too) before adding the table: an older copy refuses a key it does not know. |
| `part_time_group` | `""` | Unix group allowed to use the part-time machines (`AllowGroups=` on the `part_time` partition, with the admin group). `""`: every user may. Needs a `part_time` node. A user outside it keeps their jobs on the full machines (section 8, "Part-time machines"). `install.py part-time-user add USER` adds one; `apply` creates the group on the controller. |
| `pause_lower_levels` | `false` | The pause rule (below): a waiting CPU job of a higher level gets room from running CPU jobs of a lower level, which the agent pauses (or, for memory, requeues), and a waiting GPU job from running GPU jobs of the lowest level, which it requeues. Must be `true` or `false`; `true` only with one full (not `part_time`) node. |
| `fill_fast_cores` | `false` | `cpu_fill` jobs (`resume` jobs without GPUs) take the GPU node's fast cores first while they are free, slow ones when not, never waiting for them; a GPU job that needs those cores requeues them as before. Needs `fast_cpus` on a node (section 8, "A GPU job holds a fast core"). Must be `true` or `false`. |
| `priority_users` | `{}` | Table `[priority_users]`, `unix_user = "level"`: the lowest level (`low`, `normal` or `high`) that user's jobs count at for placing, for the pause rule and for resuming. A job counts at the higher of its own level and its user's. Delete the line to remove the exception. The key is a Unix login name (lower case letters, digits, `_` and `-`, at most 32 characters; the account is not checked), the value one of the three levels. |
| `refuse_jobs` | none | `[[refuse_jobs]]` tables: kinds of job this site does not queue. `submit` (with `--site` too) and `urgent` refuse a job of one of `projects` whose `--name` or `--what` matches `pattern`, and show `message`. `pattern` is a regular expression, upper and lower case alike. The optional `allow` is another: a `--what` that matches it is queued all the same, and a line says so. A rule sees only the job's own words, so the same job described differently passes. Install the new tools before adding a table: an older copy refuses a key it does not know. |
| `outside` | absent | `[outside.NAME]` tables: machines outside every slurm that `submit --site NAME` can use (section 7, "Running a job on an outside machine"). `kind` (`colab`, `kaggle`, `pull`, or `cluster`, a slurm somebody else runs, whose `[outside.NAME.cluster]` table is in `site.example.toml`; its `max_open` is 10, its `poll_every_s` 120, and `spend_required` holds only with a budget), `max_open` (machines the jobs of one user may have open at once, 1: each user has an account of their own), `renews_day` (0: the day of the month its credit renews; 31 is the last day of any month; with an `owner` in the table it is their plan's day, and for everybody else, who uses the table with an account of their own, it and `use_up_days` count as 0), `use_up_days` (0: so many days before it, jobs use what is left as if it cost nothing, where it would be lost; section 7), `session_max_h` (12), `spend_required` (true: a job says the most it may use), `cheap` (none: the kinds that cost credit and that a job may use without naming them; each is one of this table's accelerators), `paid_after_s` (3600: how long such a job waits before it may), `sync_every_s` (300), `retry_no_machine_s` (1800), `retry_no_credit_s` (21600), `projects_refused` (projects whose code and data may not go there), `repos_refused` (required, `[]` for none: texts matched against the git remotes and real path of `--repo` and the real path of each `--data` folder, so that a project under another name is refused too), `poll_every_s` (30), `max_lost` (3), `unwatched_s` (900: how long a machine may go without a running driver before the leak guard gives it back), `uncollected_s` (3600: how long a machine whose job has ended waits for its results to be collected before it ends itself), `idle_stop_s` (900: how long a job may leave its GPU unused before it is stopped; 0: never), `keep_work_days` (30: how long an ended job's frozen code stays here), `tool` and `env_file` (the service's command line and its settings, each user's own). The keys of who may use it: "Who may use a machine" below. `[[outside.NAME.accelerators]]` tables say which kinds of machine to offer; without one, those measured for its `kind` (`slurm/outside/catalogue.toml`). Each: `name`, `runs` (the hardware a job's code must run on: `cuda`, `mps`, `xpu`, `tpu` or `cpu`), `cores`, `ram_gb`, and optionally `memory_gb`, `count` (1: how many GPUs of that memory a machine has), `rate` (units an hour; required with `spend_required`, since `--spend` is counted by it) and `check` (a shell line that must succeed there before the job starts; not for a cluster, whose kinds may have `options`, words for `sbatch`). A new table or another value counts at once: slurm's own settings do not change. A user may add one of their own (section 7, "Your own machines"). |
| `gpu_check_hint` | absent | Table with `pattern` (a regular expression, upper and lower case alike) and `message`. A GPU job whose `--check` command does not match `pattern`, or that has none, is shown `message` as a note by `submit` and `urgent`; it is queued all the same. For a site with its own test that GPU jobs should pass, such as one of a model's settings. Not shown for a `--site` job. |
| `reading` | absent | Table: a long job is read by somebody else before it is queued (section 7, "What is a job for"). `policy` (required), `command`, `over_minutes` (60), `wait_minutes` (20), `keep_days` (7), `stop_share` (0.25), `projects`, `users`, `leave_out`. |
| `short_jobs` | absent | Table: a short job that would wait goes in as urgent work or says why it can wait (section 7, "A short job does not wait"). `policy` (required), `under_minutes` (15), `limit_minutes` (30, the time limit in the urgent command), `leave_out`. |
| `mode` | `system` | `system`: the root install this README describes. `user`: slurm for an account without admin rights, built and run under that account's own folders (section 10). Needs `[slurm]`, exactly one node and `[user]` settings left at their defaults or set; in user mode `constrain_devices` defaults to `false`. |
| `user` | all defaults | Table, used only with `mode = "user"` (section 10). |
| `nodes` | required | One `[[nodes]]` table per compute node; at least one. |
| `lease` | absent | Optional table; leave it out when no other service shares the GPU through the lease. Without it the `lease` component is not installed. |
| `metrics` | all defaults below | Table. |
| `portal` | all defaults below | Table. |

### The pause rule (`pause_lower_levels`)

Off by default. With it on, the agent (step 3b) helps a waiting CPU job (`cpu` or `cpu_fill`, no GPU or shards, waiting
for `Resources`, its memory known and within the node's) of a level above some running CPU job: highest level first,
then the older job, one job per agent step. A job counts at its effective level: its own, or its user's `priority_users`
floor if higher. Nothing is done for a job of the lowest level, nor for an equal level.

- **Pause.** It pauses (`scontrol suspend`: the cores go back to slurm, the memory stays held, nothing is lost) running
  `cpu` and `cpu_fill` jobs of a strictly lower level: the fewest jobs whose cores cover the shortfall (and, for a job
  that may run in `cpu`, the `cpu` partition's cap), among them the most fast cores (D46, counted up to the helped job's
  cores), then the fewest cores freed, then the newest. GPU, urgent, service, steady and part-time jobs are never paused.
- **Requeue for memory.** Pausing frees no memory. When memory is short it requeues the fewest running `cpu_fill` jobs of
  the `resume` class and a lower level that cover it (they continue from their checkpoint), held as they go back
  (`scontrol requeuehold`) and released with the other holds; a `restart` job (`cpu`) is never requeued, and nothing is
  done when no set covers the shortfall. The job says so in the agent's log: `not helped:` with the cause. Jobs that each
  asked their own memory are searched largest first, at most `[tuning] room_search_sets` sets of one size.
- **Holds.** Before anything changes, every waiting CPU-only job of a level below the helped one (every one, for a
  service job) is held, one at a time, so none takes the freed cores; a job below that level is held, never helped, in
  the meantime. Once the helped job runs, a job paused for it keeps held only the jobs below its own level (so none of
  them takes its cores before it resumes), and every other job may use the cores still free; a job paused for a service
  job keeps every level held, as before. Holds are worked out afresh every step and released once nothing waits above
  those jobs; the page says
  why a job is held (a `gave_way` event). Every hold, suspend and requeue is recorded before it is made, and kept when the
  call fails (a timed-out call may have worked): the next step goes by what slurm shows. A paused job that slurm's own
  pre-emption requeues comes back held (priority 0) and joins these holds.
- **One thing at a time.** Nothing new is planned, and nothing resumed, while a helped job still waits for slurm to
  start it or a job on the node is completing (a requeued job keeps its cores and memory while it saves, up to
  KillWait): planning on would pause or requeue more jobs for the same need. The 60 s wait before a helped job's room
  goes back counts from the end of such a completing job. Jobs the memory guard is stopping are never paused or
  requeued.
- **Resume.** A paused job resumes when its own cores are free, highest level first, then the oldest, and a `cpu` job
  only within the `cpu` partition's cap (slurm checks neither on a resume); not while a helped job waits for slurm to
  start it (it is given back after 60 s, as for a service job).
- **Seen.** Each pause, requeue, hold, release and resume is an `[agent]` line, and the job paused, requeued, held or
  resumed gets a `gave_way` event (the job's timeline, `gpujobs-wait`), whose sentence names no level (every user sees it,
  and a priority user's floor is not shown). The page and `status.py` mark running jobs that may give way by the level
  they asked for, for the same reason. Under the page's queue one line says what a level does; it opens to the rule in
  plain words.

**On the GPU** a running job cannot be paused (it would keep the GPU), so it is put back in the line, and only a job of the
lowest level is:

- When the first job in line for the GPU is of a higher level and waits for `Resources`, the agent requeues running
  `normal`-partition jobs of level `low` and class `resume` (they continue from their checkpoint), and only when that lets
  the waiting job start: the fewest jobs, then those that ran the shortest. Cores and memory are judged with it; `cpu_fill`
  jobs do not count as in the way, since slurm requeues those by itself.
- Jobs of the other levels are never moved for one another. A job that needs the whole GPU waits for the running ones to
  end, while later jobs that would not fit beside it wait behind it (section 7, "Sharing the card by busy time").
- A job put back stays held until the one it made way for has started (or its room is given up, as above). It is then left
  alone until its next run has lasted `[tuning] moved_again_after_s` (an hour), so that a stream of higher jobs cannot keep
  it from getting anywhere.
- While an urgent job waits, nothing is moved this way: slurm makes its room.

Accepted costs: (a) cores freed beyond the helped job's need stay idle while it runs, since the paused job needs its
own cores back, and fast-first can leave more idle than smallest-first; (b) a waiting GPU job is never held, so it can
take a paused job's fast cores and the paused job then waits for it; (c) a helped job in `cpu_fill` on fast cores can
still be requeued by a GPU job of any level (partition tiers ignore levels).

### Who may use a machine

Every `[[nodes]]`, `[remote.NAME]` and `[outside.NAME]` table takes the same four optional keys. They are a rule for jobs sent
through these tools, not a lock on the machine: what slurm or an account there allows is theirs to say.

| Field | Default | Meaning |
|---|---|---|
| `title` | `""` | What the pages call the machine (`Team A100 server`). Commands always use its name. Empty: the name. |
| `owner` | `""` | The Unix user whose machine or account it is, named to whoever is refused. The owner may always use it. |
| `users` | `[]` | Who may use it beside the owner. Empty: everyone. |
| `projects` | `[]` | Whose jobs it takes: a project's name (`--project`), or a folder, which is an entry with a `/` or a leading `~` (the submitter's home). A folder takes every job whose `--repo`, else `--workdir`, really lies in it; a git worktree kept elsewhere counts as its main checkout. Empty: every project. A `[remote.NAME]` with `guests = true` also takes, as a guest, a job without a GPU of another project (section 7, "Without a GPU"). |
| `ends` | absent | A date (`2027-01-31`, without quotes): the day the machine goes. It is shown with the machine and blocks nothing. |

A job for another site or a service is refused by these keys. For the nodes of this site, the ones that do not take the job are
left out, a line each, and the job is refused only when none is left.

### `[remote.NAME]`

Another slurm that takes jobs from here (section 7, "Sending a job to another site"). `host` (as ssh reaches it) and `root` (the
folder there for code and results) are required; the fetch-back keys are in `site.example.toml`.

| Field | Default | Meaning |
|---|---|---|
| `submit_command`, `status_command` | `gpujobs-submit`, `gpujobs-status` | These tools' commands there, as shell text, so `~/bin/python3.12 ~/tools/slurm/submit.py` works. An empty `submit_command`: results are only fetched from there. |
| `setup` | `""` | A shell line run there before each command, for tools that are not on every shell's path (`source ~/slurm.sh`). What it prints and how it ends do not count. |
| `data_root` | `""` | Absolute folder there for `--data` folders from outside the repository. |
| `status_timeout_s` | `30` | How long a read of its queue may take. |
| `link_max_mb` | `0` | The most one copy may send there (the code, all data folders together, the earlier results), or one fetched folder bring home, over a link that costs by the megabyte; 0: no limit. It is measured before anything is copied. |
| `shared_account` | `false` | Whether several people log in there as one user. Then only the jobs sent from here, those of `my_projects` and those in `my_folders` are shown as ours. |
| `my_projects` | `[]` | On such an account: the projects whose jobs are ours, whoever sent them. |
| `my_folders` | `[]` | On such an account: folders there (absolute paths); a job that runs in or below one is ours, also when it was sent on the machine itself. |
| `storage` | `""` | The name of a `[storage.NAME]`. A job placed there then sends its data and earlier results, and brings its results home, through that storage, in a folder of its own run; only the code is copied over `host`, within `link_max_mb`. `data_root` is not needed. |
| `takes_reading` | `false` | Its `submit.py` knows `--expect` and `--reading` (section 7, "What is a job for"), so they are sent with a job. |
| `guests` | `false` | Take a job without a GPU of a project that `projects` does not name, for a user `users` admits, and leave nothing of it there afterwards. Needs `storage` and `projects`. |

### `[storage.NAME]`

Object storage that speaks the S3 protocol, for a `[remote.NAME]` that names it. A file crosses it in pieces, each read or written
with a signed link, so the other side holds no key. Nothing is sent past the limits below, which are counted on this side per
calendar month; set them inside the free allowance of the service. Give it a bucket of its own: the service is told to delete
everything in it after `keep_days`.

| Field | Default | Meaning |
|---|---|---|
| `endpoint`, `bucket`, `key_file` | required | The service's https address without a path, the bucket, and a file only you can read with lines `NAME=VALUE`: `ACCESS_KEY_ID` and `SECRET_ACCESS_KEY`, or `CLOUDFLARE_R2_TOKEN`. |
| `region` | `auto` | The region the requests are signed for. |
| `hold_max_gb` | `9` | The most held at once, all buckets of the account counted. |
| `writes_max`, `reads_max` | `100000`, `1000000` | Calls that write or list, and calls that read, in a calendar month. |
| `keep_days` | `1` | When the service deletes what is left. |
| `piece_max_gb` | `1` | The size of a piece. |
| `link_s` | `3600` | How long a signed link for one piece is valid. |

`gpujobs-credit` and the Machines page show one line for each storage: what is held and what is used of the month's limits.
The guard deletes pieces a broken run left there once their links have long run out, and says which.

**A way in through the storage.** A machine that for now can only be handed commands (a relay past its monthly limit, a job that
polls for work) can still be reached by ssh and rsync: `outside/storage_pipe.py` carries the connection through the storage. In
`~/.ssh/config`, for that host:

```
ProxyCommand python3 /opt/gpujobs/slurm/outside/storage_pipe.py STORAGE 22 COMMAND...
ServerAliveInterval 30
```

`COMMAND` gets one shell line as its last word, and input, and must run it there. That machine needs Python 3.9 and https. A first
login takes about 8 seconds, a call that shares its connection one to two. An open connection makes up to about one read a second,
booked for both ends within the limits above. A script that tries the direct way first may be the `ProxyCommand` instead.

### `[[nodes]]`

| Field | Default | Meaning |
|---|---|---|
| `name` | required | Slurm `NodeName`. The first node is also slurm's controller host (`SlurmctldHost`). |
| `cpus` | required | CPUs slurm may hand out. |
| `real_memory_mb` | required | Memory in MB slurm may hand out (the machine's memory minus what the host keeps back). |
| `gpus` | `[]` | `[[nodes.gpus]]` tables, one per GPU on this node. |
| `jobs_memory_gb` | absent | Memory jobs may be given on this node, in decimal GB, below `real_memory_mb`; slurm keeps the rest for work outside its jobs (`MemSpecLimit`). Any node may set it. On a part-time machine it is what its owner lends. On a full node, measure it: after a week or more of the agent running on a unified-memory node, `python3 slurm/status.py --reserve` on that node prints the figure, its memory less the 99th percentile of what it used outside jobs (one-minute samples, kept 14 days) less its health check's close level. Absent: no reserve, so jobs may be given all of `real_memory_mb`. |
| `cores_per_gpu` | absent | Cores held for GPU jobs, per GPU. A GPU job gets this many per GPU by default, and CPU-only jobs (partition `cpu`) are capped by `MaxCPUsPerNode` at the node's cores less those held, so a free GPU never waits for cores taken by CPU jobs (slurm.conf(5)'s own use of `MaxCPUsPerNode`; slurm 23.11 has no `RestrictedCoresPerGPU`). Set it from a measurement: the fewest cores at which your GPU jobs stop getting faster. With several nodes the cap is the tightest node's and applies to every node, CPU-only ones included. At least 1, and must leave CPU-only jobs a core. Absent: nothing is held, and a GPU job's default is its GPUs' share of the node's cores (all of them on a one-GPU node), so any CPU job running holds a GPU job back. `submit.py` refuses a CPU-only job asking for more than the cap, which would otherwise wait forever. |

### `[[nodes.gpus]]`

| Field | Default | Meaning |
|---|---|---|
| `index` | required | GPU index. |
| `uuid` | required | From `nvidia-smi --query-gpu=uuid --format=csv,noheader`. |
| `device` | required | Device file for `gres.conf`, for example `/dev/nvidia0`. |
| `type` | required | Gres type name. The node's `Gres=gpu:TYPE:COUNT` uses the type of its first GPU and the number of its GPUs. |
| `shards` | absent | Let several jobs share this card at once (slurm's `gres/shard`). `"cores"` cuts the card into one shard per core the node holds for a card (`cores_per_gpu`, which it then requires), so a job's shards and cores match one to one; a whole number from 1 to 1024 is also accepted. Absent or 0: the card is one token, one job at a time, as before. Adding shards to a running cluster needs slurm restarted or reconfigured; never reduce them while shard jobs run. See "Sharing a card" in section 7. |

### `[lease]` (optional)

| Field | Default | Meaning |
|---|---|---|
| `lease_dir` | required | Directory of lease files. |
| `keeper_user` | required | User the lease keeper runs as. |
| `python` | required | Interpreter that can import `localmodels.lease` (`GpuLeaseClient`). `apply` refuses when it cannot. |
| `services` | `{}` | `[lease.services]`: `name = "how and how fast it yields"`. Shown in the plan `urgent.py` prints. |

### `[service]` (optional)

A `service` partition for the small CPU stand-ins of background services: work a person is waiting on that must start
now while slurm holds the GPU (`submit.py --service --mem M`). When one waits for cores (and fits in memory), the agent
suspends `cpu` jobs for it (`scontrol suspend`: slurm takes back their cores, keeps their memory, and starts the service
job at once; the jobs lose no work), newest first and only those its owner agreed to (`--suspend J,J`, or none with
`--no-suspend`), after holding every waiting `cpu` job so none takes the freed cores; GPU and urgent jobs are never held or suspended.
It resumes a job only when that job's own cores are free (slurm puts it back on them unchecked), so one whose cores a
GPU job took meanwhile waits for that job; then it releases its holds. A service job that has not started 60 s after
room was made gives it back, and is helped again 5 minutes later.
`submit.py --service --dry-run` prints which jobs it would suspend (`[submit] service room: {json}`), so a service can ask
its user first. It is not lease demand, so the services keep the card. When memory is short it waits: suspending frees
no memory. Only the partition line is added to slurm.conf (`scontrol reconfigure` applies it with jobs running).
Slurm's own suspending pre-emption is not used: it needs gang scheduling, whose second pre-emption pass killed a job
slurm had just requeued for urgent work (harness, 2026-10-23; slurm 23.11.4). One node only: `apply` refuses the table
on a site of several.

| Field | Default | Meaning |
|---|---|---|
| `cores` | required | Cores the partition may use per node (`MaxCPUsPerNode`), 1 up to the cores CPU-only jobs may use. |
| `group` | `gpujobs-service` | Unix group allowed to submit (`AllowGroups=`, with the admin group). `install.py service add USER` adds one. |

### `[maintenance]` (optional)

For a site whose machine is restarted for updates by a slot of its own (a weekly window run outside these tools). The
jobs page shows the site's admins a banner of the updates that wait, with **Restart now** and **Skip this week**.
Nothing here restarts anything: the buttons only leave a request for the slot, which decides and logs its verdict.

| Field | Default | Meaning |
|---|---|---|
| `status_file` | required | Absolute path of the slot's status, JSON: `{"updated": epoch, "state": "none" \| "planned" \| "skipped" \| "running" \| "failed" \| "done", "planned_at": epoch or null, "waiting": [{"kind": "...", "summary": "one plain line"}], "detail": "one plain line"}`. A missing, malformed or more than an hour old file shows "status unavailable", never "nothing waits". |
| `request_dir` | required | Absolute path where a button leaves `{"action": "restart_now" \| "skip_week", "at": epoch}` as `<user>-<ns>-<action>.json`, owned by the admin who pressed it. Only admins who can write this folder see the buttons; the slot checks the owner itself. |

### `[slurm_release]` (optional)

Watch SchedMD's releases and prove a newer one in the test cluster (`tests/integration`) before a maintenance window
installs it; absent: no watch. Needs `[slurm]`. `slurm/slurm_release.py` has four commands:

- `check`, nightly as `test_user`: reads SchedMD's GitHub release list (stable releases with a sha256 digest only), picks
  the target and, when it has no record and no test in the queue, submits its test through `submit.py` as a `resume`
  job asking the test cluster's own cores and memory (summed from `compose.yml`, since its containers run outside the
  job's cgroup). A fetch that fails changes nothing; a test that could not run is tried again on later nights, 3 times
  at most for one release; a failed test is not retried (delete its record to ask for a retry).
- `test`, the job itself (about 50 minutes, once per release): every stage on the new release, then `install,upgrade`
  from the site's pin with `UPGRADE_TO`; the cluster is always taken down, and test images of other releases are
  removed. It writes `<records>/<version>.json` and the log beside it.
- `status --json`, anyone, no network: `waiting` is true only for the newest release whose test passed from the
  release running now and that leaves no node's slurmd three or more series older (SchedMD accepts slurmd up to
  three major releases older; one is kept as margin, and a node that does not say its version blocks it); `ready` then holds the `version` and `sha256` to pass to `apply`.
- `sudo slurm_release.py apply --site SITE --version V --sha256 S`, the window, once running jobs have ended: only with
  a record of a passing test of V from the running release with that sha256, written by `test_user` (an admin) into a
  folder nobody else can write. It pins the site file's `[slurm]` table to V (a backup beside it, the rest of the file
  unchanged), runs `install.py upgrade-slurm` and returns its exit status: 0 done, 1 refused (nothing changed, the site
  file put back), 2 failed after a package changed (do not restart; its restore commands were printed), 3 the accounting
  conversion still runs (leave it running).

| Field | Default | Meaning |
|---|---|---|
| `checkout` | required | Absolute path of a checkout of these tools with `tests/integration`; the test runs from it. |
| `records` | required | Absolute path of the test results, owned by `test_user` or root and writable by nobody else. |
| `test_user` | required | Who runs `check` and the test; must be an admin, since `apply` trusts only their records. |
| `follow` | `series` | `patch`: newer releases of the running series only. `series`: also the next series, once it has its first maintenance release (`x.y.1`); one series at a time. |
| `project` | `gpujobs` | The project the test job is submitted under. |

### `[slurm]` (optional)

Build and install a SchedMD slurm release instead of the distribution's. Absent: the distribution's packages, as
before. Both fields or neither.

| Field | Default | Meaning |
|---|---|---|
| `version` | required with `sha256` | The release, e.g. `26.05.5`. |
| `sha256` | required with `version` | The digest of its tarball (`slurm-VERSION.tar.bz2` from SchedMD's GitHub release); the build refuses a download that differs. |
| `steps` | `[]` | Releases `install.py upgrade-slurm` installs first, each as `"<version>:<sha256>"`, in strictly ascending order and each older than `version`, which is the last release. |

`apply` then runs `slurm/install/slurm_build.py` (debs on Debian-like systems, rpms on Fedora or RHEL-like ones, built
once and kept under `/var/cache/gpujobs/slurm`; a build counts as finished only when it left its completion marker, so
an interrupted one is built again). It installs only SchedMD's `slurm-smd`, `slurm-smd-client`, `slurm-smd-slurmctld`,
`slurm-smd-slurmd` and `slurm-smd-slurmdbd` (rpms: `slurm`, `slurm-perlapi`, `slurm-slurmctld`, `slurm-slurmd`,
`slurm-slurmdbd`), with `apt-get install` or `dnf install`, after removing the distribution's slurm packages
(`slurm-wlm`, `slurmctld`, `slurmd`, `slurmdbd`, `slurm-client`) when they are installed; the refusal for a queue with
jobs applies first. `munge` and `mariadb-server` still come from the distribution. The apt version check is skipped,
and a machine without `apt-get` may use `dnf`. The packages' own scripts start their daemons when installed, so every
install and removal here runs under a temporary `/usr/sbin/policy-rc.d` that forbids it (an existing one is put back
afterwards), or, on `dnf` systems, with `slurmdbd`, `slurmctld` and `slurmd` masked until it is over.

Builds are kept per system release (`/var/cache/gpujobs/slurm/VERSION/rpm-fedora45-x86_64`): a build links the libraries
of the release it was made on. After the install the packages are **locked** (`apt-mark hold`, or `dnf versionlock`,
which also holds through a release upgrade), and the lock is lifted only around the installer's own installs, so a
routine update or an operating-system upgrade cannot put the distribution's slurm in their place (SchedMD's upgrade
guide says the same; measured 2026-11-08: a Fedora 44 to 45 upgrade put Fedora's slurm of the same version, built with
hwloc, in place of ours and the node was marked invalid). On `dnf` systems the install is followed by `dnf reinstall`,
because a build made there has the same name, version and release as the distribution's package, which `dnf install`
then leaves in place. **After an operating-system upgrade** run `apply` again: it builds for the new release and
installs that build (the lock may instead make the upgrade report that the old build's libraries are missing; then lift
it with `dnf versionlock delete slurm\*` or `apt-mark unhold 'slurm-smd*'`, upgrade, and run `apply`). An `apply` that
fails between lifting and restoring the lock leaves it off until the next `apply` that succeeds.

**Upgrading.** `apply` never changes the slurm release: it refuses when slurm is installed and its version differs from
`version`. A release is installed with `sudo install.py upgrade-slurm`, which takes it from the running one to `version`
through `steps` (slurm supports upgrades within a compatibility window: 23.11 to 25.05 is inside it, 23.11 to 26.05 is
not), and only with the queue empty: the first start of a newer `slurmdbd` converts the accounting database, which can
take tens of minutes, and a downgrade is not supported once a newer daemon has started.

`upgrade-slurm` refuses unless the queue is empty and the running version (`sinfo -V`) is older than `version`. It builds
every release first, so a build or download that fails leaves slurm untouched. It then sets every partition to
`State=INACTIVE` (so nothing more can be queued), checks the queue again, stops `slurmctld` and `slurmd`, and backs up to
`/var/backups/gpujobs/slurm-DATE/` (`mariadb-dump` of `slurm_acct_db`, tars of `StateSaveLocation` and `/etc/slurm`; each
file's size is printed in MB); only then does it stop `slurmdbd`. For each of `steps` and finally `version` it installs that
release's packages, runs `slurmdbd -D` as the slurm user until it answers (up to an hour; it fails if the process exits
first, and refuses to start if the `slurmdbd` service is running), stops it, starts `slurmdbd`, `slurmctld` and `slurmd`,
and checks that `sinfo` answers and `sacct` still lists the same jobs as before, for one seven-day window fixed at the
start. At the end it sets the partitions back to the states they had and runs `apply`.

A failure before any package changed (a job that slipped in, a failed backup) starts slurm again and reopens the
partitions. A later failure stops everything and prints the commands that restore the backup and the previous packages
(under the same no-daemon guard, with the daemons stopped again before the files come back, then `systemctl restart`, then
the partitions' states). If the foreground `slurmdbd` is still converting when the wait ends, it is left running (nobody
signals a converting database server); the command prints its process id and the log it writes, `slurmdbd-conversion.log`
beside the backup, and stops there without a restore.

**User mode** (`mode = "user"`): `install.py upgrade-slurm` runs as the account, with no sudo and no packages. It keeps the jobs that
wait (it refuses while one runs), builds the release under its own prefix beside the old one, backs up under `<root>/backup` (`--backup-dir`
changes it), and on a failure after the switch restores the backup and starts the old release. `steps` is not used: a release more
than 18 months ahead is refused, naming the release to go through first. See `USER_MODE_INSTALL.md`, "Upgrade to a newer Slurm release".

### `[metrics]`

| Field | Default | Meaning |
|---|---|---|
| `mode` | `off` | `local` installs Prometheus and Grafana on this machine; `external` uses the URLs below; `off` installs no metrics. |
| `prometheus_url` | `""` | Used when `mode = "external"` (required then). |
| `grafana_url` | `""` | Used when `mode = "external"` (required then). When set, also where the portal's cluster file points Grafana (see section 8). |
| `grafana_port` | `3000` | Port of the local Grafana. Refused if it equals one of the stack's own ports (9101, 9306, 9445, 9090). |
| `retention_days` | `365` | How long Prometheus keeps samples; at least 1. |
| `allow_from` | `[]` | IP networks that may reach Grafana and the three exporters (`["100.64.0.0/10"]` for a Tailscale network); the machine itself always may. Empty: any network. Every other packet of those services is dropped by systemd (`IPAddressDeny=any` plus `IPAddressAllow=`). |

### `[portal]`

| Field | Default | Meaning |
|---|---|---|
| `mode` | `off` | `install` sets up Open OnDemand here; `existing` writes only the cluster file and links our page into a portal that is already there; `off` installs nothing. |
| `auth` | `dex-local` | Login method: `oidc`, `dex-ldap`, `dex-local`, `proxy` or `ssh` (no sign-in page; below). |
| `server_name` | `""` | Host name or IP address the portal answers to. Required when `mode = "install"`. |
| `tls_cert` | `""` | Path to the certificate. Empty (with `tls_key` empty) makes the installer generate a self-signed pair. Set both or neither. |
| `tls_key` | `""` | Path to its key. |
| `session_days` | `0` | How long one sign-in lasts. `0` keeps Open OnDemand's own 8-hour browser session; a number of days keeps the session in an encrypted cookie (`client-cookie:persistent`, encrypted with the cookie passphrase) that survives browser restarts and reboots, so a person signs in once per browser for that long. |
| `allow_from` | `[]` | IP networks that may reach the portal (Apache and Dex); empty: any network. systemd drops every other packet in both directions, so include the portal's own address (Apache fetches the login metadata from `server_name`, which behind a proxy can resolve to the proxy) and, with `dex-ldap`, the LDAP server's. `apply` refuses a sign-in mode whose provider resolves only to addresses outside this list. |
| `auth_settings` | `{}` | `[portal.auth_settings]`: string keys and values for the chosen `auth`, below. Any key not listed for the mode is refused. |

Every `*_file` setting names a **root-only file** (mode 0600, no group or other access); secrets never go in the
site file itself. The default home for these files is `/etc/gpujobs/portal/`.

`[portal.auth_settings]` for **`oidc`** (login through an OpenID Connect provider):

| Key | Required | Default | Meaning |
|---|---|---|---|
| `issuer` | yes | | The provider's `https://` URL. |
| `client_id` | yes | | Client id registered with the provider. |
| `client_secret_file` | yes | | Root-only file holding the client secret. |
| `remote_user_claim` | no | `preferred_username` | Claim that becomes the Linux user name. |
| `scope` | no | `openid profile email` | Requested scopes. |
| `user_map_match` | no | none (user name taken unchanged) | Lua pattern mapping the claim to the Linux user, for example when the claim is an email. |
| `crypto_passphrase_file` | no | `/etc/gpujobs/portal/crypto_passphrase` | Root-only file with the cookie passphrase (16 or more characters, no spaces). |

For **`dex-ldap`** (Open OnDemand's bundled Dex in front of an LDAP directory):

| Key | Required | Default | Meaning |
|---|---|---|---|
| `host` | yes | | `host:port` of the LDAP server (use the LDAPS port). |
| `user_base_dn` | yes | | Base DN under which users are searched. |
| `bind_dn` | no | anonymous | DN used to search; then `bind_pw_file` is required. |
| `bind_pw_file` | with `bind_dn` | | Root-only file with the bind password. |
| `user_filter` | no | `(objectClass=posixAccount)` | Search filter. |
| `username_attr` | no | `uid` | Attribute that is the Linux user name. |
| `email_attr` | no | `mail` | Email attribute. |
| `root_ca` | no | none | Absolute path of the CA certificate that signed the LDAP server's certificate. |
| `start_tls` | no | `false` | `true` to upgrade a plain connection with StartTLS. |
| `crypto_passphrase_file` | no | `/etc/gpujobs/portal/crypto_passphrase` | As above. |

For **`dex-local`** (accounts held by Dex itself):

| Key | Required | Default | Meaning |
|---|---|---|---|
| `users_file` | yes | | Root-only JSON file: a non-empty list of `{"username", "email", "hash", "userID"}` objects, with `"github_login"` and `"github_id"` added for a GitHub account, or in place of `hash` and `userID` (`portal-user` writes them). `hash` is a bcrypt hash (never a password), `userID` a UUID, and the part of `email` before `@` is the Linux user. Dex's built-in default account (`ood@localhost`) is refused. |
| `crypto_passphrase_file` | no | `/etc/gpujobs/portal/crypto_passphrase` | As above. Create it with `openssl rand -hex 32 \| sudo install -m 0600 /dev/stdin /etc/gpujobs/portal/crypto_passphrase`. |
| `github_client_id` | no | none | Offers GitHub sign-in beside the passwords: the Client ID of an OAuth App (GitHub, Settings, Developer settings) whose callback URL is `https://SERVER_NAME/dex/callback`. |
| `github_client_secret_file` | with `github_client_id` | | Root-only file holding that app's client secret. |
| `github_host` | no | github.com | `host` or `host:port` of a GitHub Enterprise server. Account numbers belong to one server: after changing this, run `portal-user add USER --github NAME` again for everyone. |
| `github_root_ca` | no | none | Absolute path of the CA certificate that signed that server's certificate. |

How GitHub sign-in works: the password form stays the first page and gets a "Sign in with GitHub" button. Apache takes
Dex's `sub` claim, which names the connector and the account's permanent number, and an exact
match in `/etc/gpujobs/portal_users.map`, rendered from the users file, names the Linux user. An account that is
not listed gets a page saying so and nothing else, even when its GitHub name is a Linux user's. A person who signed in
with a password and has a GitHub account listed sees one line on the jobs page offering it, until they have used it once.
That line and "Sign out" at the top of every page (shown where people sign in on a page) both end the session at
`/logout`, Open OnDemand's own address, and lead back to the sign-in page.
Sessions opened before GitHub was added go on. If GitHub is taken away again, a session opened while it was offered gets
the "not registered" page, whose link signs the person out so that they can use their password.

For **`proxy`** (no sign-in: a reverse proxy you trust vouches for every request). Needs `allow_from` set to the proxy's address:

| Key | Required | Default | Meaning |
|---|---|---|---|
| `user` | yes | | The Linux user every request is served as. |
| `key_file` | yes | | Root-only file with the key (16 or more characters, no spaces), the value of the `X-Frontdoor-Key` header the proxy adds to every request. Create it with `openssl rand -hex 32 \| sudo install -m 0600 /dev/stdin /etc/gpujobs/portal/proxy_key`. A request without the right key is refused with 403 and the header is removed before the apps see it. Only the key's SHA-1 digest is written to Apache's configuration. |

The installer stops and disables `ondemand-dex` in this mode if it is running (a machine switched from a Dex login).

For **`ssh`** (no sign-in page: each person reaches the portal through their own ssh forward, and the account that opens
the connection is who they are). For a machine people already reach with ssh and nothing else, such as one behind a
firewall that admits only ssh. Needs `allow_from = ["127.0.0.0/8"]` and no `tls_cert`/`tls_key`: Apache answers only the
relay on the machine itself, over plain http, and each ssh connection is the encryption.

| Key | Required | Default | Meaning |
|---|---|---|---|
| `key_file` | yes | | Root-only file with the key (16 or more characters, no spaces) the relay adds to every request. Create it with `openssl rand -hex 32 \| sudo install -m 0600 /dev/stdin /etc/gpujobs/portal/relay_key`. Only its SHA-1 digest is written to Apache's configuration. |

How it works: the `portal` component installs `gpujobs-portal-relay.socket`, a Unix socket at `/run/gpujobs-portal.sock`
that anyone on the machine may open, and the relay behind it (`slurm/portal_relay.py`, its own unprivileged user, the key
handed over by systemd). sshd opens the socket as the person whose session forwards to it, so the kernel names their
account for each connection. The relay takes that name, never one the request carries, refuses root, passes exactly one
request per connection to Apache with the name and the key, and Apache serves the request as that user only when the key
matches. Each person adds to their own `~/.ssh/config`, in the block for this machine:

    LocalForward 18080 /run/gpujobs-portal.sock
    LocalForward 13000 localhost:3000

and, while `ssh <machine>` is open, uses http://localhost:18080 (the jobs page) and http://localhost:13000 (Grafana). Set `server_name = "localhost"`
and `metrics.grafana_url` to the forwarded Grafana address (`"http://localhost:13000"`), so the page's links work.
Pick local ports nothing else on people's own machines uses; any port works for the portal itself.

## 5. What each component installs

**`slurm`** (always on). Packages `slurm-wlm`, `slurmdbd`, `mariadb-server`, `munge`. Files:
`/etc/slurm/slurm.conf`, `cgroup.conf`, `gres.conf`, `/etc/slurm/slurmdbd.conf` (0600, owned by `slurm`),
`/etc/mysql/mariadb.conf.d/90-slurm.cnf`, a `10-restart-protect.conf` drop-in for the `slurmctld`, `slurmd`,
`munge` and `slurmdbd` services (restart on failure, kept away from the kernel's out-of-memory killer), and `20-after-accounting.conf`
for `slurmctld` (it starts once `slurmdbd` answers, or after a minute: started without it, slurm 26.11.1 drops node and GPU from the
records of jobs that had ended). Four
partitions: `normal` (default; pre-emptable, resumes from its checkpoint), `steady` (never pre-empted), `cpu`
(every job without GPUs, either class, which `submit.py` sends there; capped by `cores_per_gpu`, as one partition
because slurm counts `MaxCPUsPerNode` per partition; never pre-empted by slurm, so `urgent.py` requeues a
resume-class one in its way itself) and `urgent` (higher tier, `AllowGroups=` the admin group; pre-empts `normal`),
plus `service` when the site file has `[service]` (the agent suspends `cpu` jobs to make room for it). Priority is `priority/basic`; the agent sets each waiting job's priority from its level. The
levels `low`, `normal` and `high` are created as slurm QOS (no access lists: every level is open to everyone).
Services restarted:
`mariadb`, `munge`, `slurmdbd`, then `slurmctld`, `slurmd`, then `scontrol reconfigure` on a site with part-time machines. Slurm's own ports (6817, 6818, 6819) are slurm's
defaults, not set by this installer.

**`tools`** (always on). Copies the `*.py` files directly under `slurm/` and `slurm/outside/`, and everything under `slurm/ood_app/`,
to `install_dir/slurm/` (plus `hostguard/hostguard.py` to `install_dir/hostguard/` when `hostguard` or `dgx_gate` is
on, and `dgx/assert_code_parity.py`, by which `--site` finds the code a job needs, to `install_dir/dgx/`, with the rest of `dgx/` when `dgx_gate` is on), and installs one small shim per tool in `/usr/local/bin`: `gpujobs-submit`,
`gpujobs-status`, `gpujobs-pause`, `gpujobs-resume`, `gpujobs-kill`, `gpujobs-urgent`, `gpujobs-wait`,
`gpujobs-footprint`, `gpujobs-audit`, `gpujobs-sharing`, `gpujobs-fetch-back`, `gpujobs-credit`, `gpujobs-pool`,
`gpujobs-usage`. Each runs the tool with `/usr/bin/python3`. Package `git`: `gpujobs-submit --site` asks it which code may leave the machine.

**`agent`** (always on). A system service `gpujobs-agent.service` run as slurm's `SlurmUser` (`slurm`), plus the
site file copy `/etc/gpujobs/site.toml`, the group `admin_group`, and the state directories (section 8). Every
5 seconds it does: boot re-registration, giving each waiting job its place (level, then job id), releasing held jobs after
urgent work, failure notices (slurm's accounting is asked at most every 30 s), and a heartbeat (`agent/agent.json`). Enabled and started by `apply`.
Every 10 minutes it also looks for jobs waiting beside hardware they could use: the GPU unreserved while a job that
wants it waits for memory or cores, or cores free while a CPU-only job waits only for the `cpu` partition's core cap,
both judged on the machines the job may run on. Spare memory while every core is busy is not reported, since moving a
job would only change who uses the cores. Each finding names the running jobs holding what the waiting job lacks; the
jobs page and `status.py` show them one line per cause. Each new pair (waiting job, holding job) is recorded once as
an `idle` event on both jobs: the job's page shows it in its timeline and `gpujobs-wait` prints it to whoever waits on
either job, so nobody has to be messaged. A site that also wants notices pushed sets `notify_command` (told once an
hour per pair).

**`fetch`** (on every site: a user may add another slurm of their own). `gpujobs-fetch.service` and `gpujobs-fetch.timer`,
systemd **user** units in `/etc/systemd/user/`, running `fetch_back.py run` every `[tuning] fetch_every_s` seconds for
each user who enabled it (`gpujobs-fetch-back enable`); package `rsync`.

**`outside`** (on every site: a user may add an account of their own). `gpujobs-outside.service` and `gpujobs-outside.timer`,
systemd **user** units in `/etc/systemd/user/`, running `credit.py guard` (section 7, "The leak guard") at a third of the
shortest `unwatched_s`, for each user who sends jobs there: their first submission starts the timer. Package `rsync`. With
`[outside.*]` tables, a slurm that runs with `SchedulerParameters=extra_constraints` is refused. Also `gpujobs-lend.socket` and
`gpujobs-lend@.service`, user units that `gpujobs-pool lend` switches on for a user who lends an account (section 7), and the folder of
those sockets, `/run/gpujobs-lend` (`/etc/tmpfiles.d/gpujobs-lend.conf`).

**`lease`** (only when `[lease]` is present). `slurm-gpu-lease-keeper.service`, a systemd **user** unit of
`keeper_user`, written to `/etc/systemd/user/` and enabled through that user's manager (nothing is written in the
user's home). It needs that user's systemd instance running
(login session or `loginctl enable-linger`). One long-lived process holds the cross-project GPU lease for slurm
as a whole. The component also makes `state_dir/keeper/`, owned by `keeper_user`, where the keeper rewrites its
state every 5 s; `submit` and `urgent` refuse while that heartbeat is more than 60 s old.

**`metrics`** (when `metrics.mode` is not `off`). Packages: `ca-certificates`, `curl`, `python3-requests`,
`python3-blessed`; with `mode = "local"` also `prometheus` and `grafana` (from Grafana's apt repository); with
GPUs on aarch64 also `golang-go` and `gcc`, because upstream publishes no aarch64 GPU exporter and it is built
from the pinned source. Downloaded and checksummed: Jobstats `v1.1.0` files, node exporter `1.12.1`, cgroup
exporter `v0.3.4`, GPU exporter `v0.2.4`, and the Open OnDemand helper app. Services: `gpujobs-node-exporter`
(port 9101), `gpujobs-cgroup-exporter` (9306), `gpujobs-gpu-exporter` (9445, only with GPUs); with
`mode = "local"` also `prometheus` (127.0.0.1:9090) and `grafana-server` (port `grafana_port`, with anonymous
read-only access and embedding turned on when the portal is on; the first admin password is generated into
`/etc/grafana/gpujobs.env`, mode 0600). Files include `/usr/local/jobstats/` (the `jobstats` command, linked at
`/usr/local/bin/jobstats`), slurm prolog and epilog scripts under `/etc/slurm/prolog.d/` and `epilog.d/`
(GPUs only), `/usr/local/sbin/slurmctldepilog.sh`, and lines added to `slurm.conf` for them. Per-job GPU memory
is measured by the agent and written as node-exporter textfiles in `state_dir/metrics/`. With the portal on, the
helper app is installed at `/var/www/ood/apps/sys/jobstats`.

The three exporters listen on all interfaces without authentication, because Prometheus scrapes them by node name (on a site with several nodes, over the network). They expose job ids, user names, projects and per-job use, and Grafana shows them without a login when the portal is on. Set `metrics.allow_from` to the networks that should reach them (on several nodes, include the Prometheus host); with it empty, any network that reaches the machine does.

**`portal`** (when `portal.mode` is `install` or `existing`). With `install`: Open OnDemand 4.2 and its NodeSource
and OnDemand apt repositories, `python-is-python3`, plus `ondemand-dex` (Dex modes), `libapache2-mod-auth-openidc`
(`oidc`) and `openssl` (self-signed certificate); the Apache modules `ssl` and `auth_openidc`; `/etc/ood/config/ood_portal.yml`
(0600, holds secrets); the cluster file `/etc/ood/config/clusters.d/CLUSTER_NAME.yml`; in Dex modes, the unit override
`/etc/systemd/system/ondemand-dex.service` and Apache drop-in `/etc/systemd/system/apache2.service.d/zz-gpujobs-dex.conf`;
with `dex-local`, `/var/www/ood/public/gpujobs-not-registered.html`; with GitHub sign-in, `/etc/gpujobs/portal_users.map`,
`/etc/gpujobs/portal_users.awk` and `/etc/gpujobs/sign_in_page.sed`;
when `portal.allow_from` is set, `/etc/systemd/system/{apache2,ondemand-dex}.service.d/10-gpujobs.conf`; services `ondemand-dex`
(Dex modes) and `apache2`. The portal's web ports are Open OnDemand's own; this
installer does not set them. A self-signed pair is created at `/etc/ood/ssl/portal.{crt,key}`
(valid 365 days; an existing pair is kept) and trusted by the host. With `existing`, only the cluster file is
written. In both modes our page is linked at `/var/www/ood/apps/sys/gpujobs`.

## 6. Users and admins

- **Is a new user ready?** `sudo install.py user check USER` runs the tools as that user and says what is missing
  (section 3, step 6).
- **Owners** pause, resume and kill their own jobs.
- **Admins** act on anyone's jobs, and **only admins may submit urgent work** (`urgent.py` refuses everyone
  else and prints how to be added). An admin is a member of `admin_group` (as a listed member or as that
  primary group) and has slurm's administrator level Operator; `install.py admin add USER` sets both.
- The rules are slurm's: the tools run `scontrol` and `scancel` as the user and print slurm's own refusal. The
  `urgent` partition also limits who may submit to it by group.
- **Signing in to the page** with `dex-local`: one account per person, `install.py portal-user add USER` (section 3,
  step 7), by password or, where the site offers it, by GitHub account (`--github NAME`). Removing an account stops new
  sign-ins. A session already open lasts until `session_days` runs out, unless the Unix account is removed or the cookie
  passphrase is changed (which signs everyone out); on a site with GitHub sign-in it ends at the next `apply`, because
  every request is looked up in the list.
- **Part-time machines** can be limited to a group: with `part_time_group` in the site file, only its members and
  the admins run there (`install.py part-time-user add|remove USER`); everyone else's jobs stay on the full machines.

**The web page.** Open OnDemand logs the person in and runs our page as that person, so the page shows every
unfinished GPU job to everybody, and shows the pause, resume and kill buttons only on jobs the viewer owns, or
on any job for an admin ("Signed in as NAME (admin)"). The buttons call the same tools as the command line, so
slurm still decides. The page has these views: Queue (every machine you may use with what runs on it, then the unfinished jobs: job, user,
project, class, name, description, state and machine, level, plain-language waiting reason, elapsed, GPUs, memory), History (of the jobs that ended: how
many failed, completed and were cancelled at each machine, why, which of the failed have not completed since, and the newest under each
machine; filter by date, machine, user, project, result and reason; the last day named counts whole), Use (GPU-hours and core-hours by project, person and machine and per day, on this
cluster, other clusters and your own accounts: always the hours inside the period), Machines, Specifications, and a job page (record, link to Jobstats when metrics are on, actions,
command and batch script, dependency chain, efficiency, events, and a log viewer with a text filter and an errors-only filter).
Page-changing requests must carry an `Origin` header that matches `Host`.

## 7. Daily use

The commands below are the shims installed in `/usr/local/bin`; from a checkout use `python3 slurm/NAME.py`.

    # submit: the job's command follows --; --class says whether re-running continues (resume) or redoes (restart);
    # --cpus N asks for N cores (a job without GPUs: at most the cap, cores_per_gpu); no ':' in --project
    gpujobs-submit --project myproj --what 'train the model' --class resume --resume-ok --gpu --name train1 --check 'python train.py --dry-run' -- python train.py

    # the level: where it waits among the others (low, normal by default, high; open to everyone); it never stops a
    # running job, only urgent work does. Change a waiting job's level later with slurm itself:
    gpujobs-submit --project myproj --what 'quick check' --class restart --gpu --level high --no-check 'it is one' -- python check.py
    scontrol update jobid=123 qos=low

    # shrink a WAITING job's memory request without cancelling it (megabytes: a "G" suffix is refused). Only while
    # it waits, and only downwards for a normal user; gpujobs-status and the jobs page read the new value. Size it
    # from the job's own last run (sacct -j <earlier id> -o MaxRSS), not a guess.
    scontrol update jobid=123 MinMemoryNode=12288
    # cores: NumCPUs alone is not enough -- slurm keeps waiting for the per-task count (CPUs/Task, MinCPUsNode)
    # (2026-10-31, job 1551). Change all three, then check with: scontrol show job 123 | grep -E 'CPUs/Task|MinCPUsNode'
    scontrol update jobid=123 NumCPUs=4 MinCPUsNode=4 CPUsPerTask=4

    # see the queue, who holds the GPU and why jobs wait
    gpujobs-status

    # pause (preview the loss first with --dry-run); a steady job needs --lose-progress
    gpujobs-pause --dry-run 123
    gpujobs-pause 123 --until-done 'other:sweep-*' --reason 'the sweep needs the card'   # see "Pausing a job" below
    gpujobs-pause 123 --until-time +2h

    # resume a paused job now, whatever its pause waits for; after an unexpected reboot, return the node to service (uses sudo)
    gpujobs-resume 123
    gpujobs-resume --node

    # cancel for good
    gpujobs-kill 123 --reason 'wrong config'

    # urgent work, admins only: prints the plan, pre-empts what can be paused, then submits
    gpujobs-urgent --project myproj --what 'demo run' --time 2:00:00 --dry-run -- python demo.py

    # wait until a job and everything chained after it has finished
    gpujobs-wait 123

#### Pausing a job

A pause names what ends it, and the agent releases the job then, in its place in the queue, with no session left to
remember it. A pause that names no end is refused.

- `--until-done WORK`: once that work is done. WORK is a project (`myproj`) or `project:name` (`'myproj:sweep-*'`; `*` and
  `?` work, the class is left out). Repeat it for more work; all of it must be done. A job number in the queue is read as its
  `project:name`, because a run that fails is usually sent again under a new number. So work counts as done once none of it
  has been in the queue for `[tuning] pause_settle_s` (default 120 s; `--settle 5m` for one pause). A job of that work that
  is itself held does not count, so two jobs paused for each other cannot wait for ever. When nothing in the queue matches,
  the command says so, and the job starts again after that same time: a mistyped name never leaves it paused.
- `--until-time WHEN`: `+90m`, `+2h`, `14:30` or `'2026-12-21 09:00'`, on the machine's clock. With `--until-done` too, the
  first to come ends the pause.
- `--open-ended --reason '...'`: for a wait no job and no time can name, such as a decision. Only `gpujobs-resume` ends it;
  the reason is recorded and shown beside the job.

`gpujobs-status` and the jobs page say what each paused job waits for. Pausing it again changes its end. The record of the
end is written before the job is paused, and the command refuses (except with `--open-ended`) when the agent that would
end the pause is not running. The page's Pause button asks the same question.

The urgent plan counts free cores and memory only on nodes in the `urgent` partition that can start a job (not down, drained or
failed), so a lent machine that is off adds no room. When it pre-empts a `normal` job it also prints one `KNOCK-ON` line: the requeued `normal` job restarts above `cpu_fill` and may
pre-empt `cpu_fill` jobs for their cores, including ones that start meanwhile; the line names the `cpu_fill` jobs running now that the plan does not touch.

Other options: `submit --mem 24G`, `--after JOBID` to chain, `--gpus N`, `--dry-run` to print the batch script.
`gpujobs-footprint NAME` prints the peak memory a job is sized from. `gpujobs-status` and `gpujobs-audit` take no options and run at once. `gpujobs-audit` reports GPU work running outside slurm and the lease.

Sizing from a job's own history. Give a job `--name` and the same name on every run; the job wrapper measures each run.

- Memory, without `--mem`: the highest peak (card plus host side) of the name's 3 newest clean runs (exit 0, no signal),
  plus 10 percent, rounded up to a whole slurm `G` (1.07 GB), the way Kubernetes' Vertical Pod Autoscaler sizes from history rather
  than from the newest sample. With no clean run, the largest peak of its crashed or pre-empted runs that ran 10 minutes
  or more, plus 25 percent; with no run at all, the whole box for a GPU job and slurm's default for a CPU job.
- After a run was killed for memory (slurm's `OUT_OF_MEMORY`, or the host's OOM guard) and no clean run has ended
  since, the next ask is at least 1.2 times what that run was given and at least 105 MB more (the autoscaler's rule), never
  below the history's ask nor, after a memory guard stop, below what the run used (memory plus card) plus 10 percent, and the whole box when that is more than any node gives jobs. `submit` prints
  `[submit] memory: run J of 'NAME' was killed by ... ; asking NG`.
- A hand-set `--mem` below the history's peak, or `--mem 0` for a measured job, warns; it is never refused.
- Cores, for a CPU-only job without `--cpus`: `[submit] cores: measured A avg over N completed runs; would ask K (asking D now)`,
  from `sacct` (site field `cpus_from_history`, section 4). Under `recommend` (the default) the job still asks for D;
  under `enforce` it asks for K. A hand-set `--cpus` more than twice K warns. The figure is kept in the job's record
  (`cores_from_history`) so proposals can be compared with what the jobs then used. GPU jobs keep the cores held for the card.

What a run used. At the end of every run (each leg of a requeued job) the job's log gets two lines after the exit line,
and `gpujobs-wait` repeats the last run's under each job's final state:

    [job] used: memory peak 9.4 GB of 42.9 GB asked (22%), waited on memory 0.3% of the run (all work 0.1%); cores 1.7 on average of 8 held (21%)
    [job] for the same work next time: --mem 10G --cpus 3

Memory asked is the job's cgroup cap (its `--mem`); the peak is what the job held that the host could not take back
(page cache it could drop left out, as the memory guard counts it) plus, where the card shares system memory
(`unified_memory`), the card's, so it can pass 100% there. The waits are the kernel's pressure stall figures for the
job's cgroup (`memory.pressure`): the share of the run in which some of its work, or all of it at once, waited for
memory, from reclaim or from re-reading pages evicted while in use; ", reaching its cap" says its memory reached its
`--mem` at least once. A cap reached with almost no waiting is a file read once through the page cache, which costs
nothing; much waiting at the cap is a run its `--mem` slows, which the peak alone cannot show because page cache is
left out of it. Nothing is printed for them on a kernel without pressure stall information. They are recorded in the
leg's `usage` (`mem_wait_some`, `mem_wait_full`, `mem_cap_hits`) and do not change the advice yet. A job's docker
containers run outside its cgroup, so their waits are not in these figures.
Cores held are slurm's cpuset; the average is the cgroup's core
time over the run's wall time. The advice is this run's peak plus 10 percent and its average times 1.25 (`[tuning]` `auto_margin`, `cores_margin`) (within the cores
the job may have); after a memory kill (the job's cap killed a process, or the host's OOM guard killed it) it is the larger of
1.2 times what the run was given and its peak plus 10 percent (the rule `submit --mem auto` applies); `--mem 0` (the whole box) when that is more than any node gives jobs. GPU jobs get no
`--cpus` advice. The report is per job, never per user, and changes nothing by itself: the project decides its next
request. A figure that cannot be read shows as unknown.

### What was used, and by whom

`gpujobs-usage` counts GPU hours, core hours and credit by person, machine and project (`--by kind` for the kind of GPU) over
this slurm, your own accounts at services (a job lent your account counts as the borrower's) and your jobs on other slurms,
which stay counted when a machine is gone. It counts hours held, not hours busy; `--until` is the first day left out. Other
people's own accounts are private to them and are not in it. The jobs page shows the same by person and machine, under Use.

    gpujobs-usage --since 2026-03-01 --until 2026-04-01 --by person --by machine   # --csv for a spreadsheet

### Why a job waits

`gpujobs-status`, the job page, `gpujobs-submit` and `gpujobs-urgent` explain a job's room node by node. Free room is
never summed across nodes, since a job runs on one node. Each node the job may start on (a node of one of its
partitions that is not down, draining or barred with `--exclude`) gets one line: free memory out of the memory slurm
hands to jobs there, free cores out of the node's cores, and what the job lacks. A job can lack memory, cores, fast
cores (a GPU job bound to them), cores under its partition's cap (`cpu` and `service` have one), GPUs or shards. A
card is lent either whole or as shards, never both at once. The line then names the running jobs that hold most of
the missing resource, at most three, each with its project, class and running time, and says who can move it:

    [submit] room: n1: 10.5 GB of 31.5 GB and 18 of 20 cores free; it lacks 15.3 GB memory, held by #11 myproj 21.0 GB (restart, running 2 h 5 min, only its owner or an admin can move it)

"slurm pre-empts it for this job" marks a holder whose partition requeues its jobs and ranks below the waiting job's
partition (both read live from `scontrol show partition`). Slurm then makes the room itself. A queued job whose
figures show room gets the sentence "the figures show room on n1, yet slurm has not started it". Such a job waits for
a limit these figures leave out, such as a reservation or a QOS limit. A job without `--mem` asks for slurm's default
memory, which the line names and does not count. No line estimates a start time. `submit` prints its lines as
information. `urgent` prints the same lines and decides from them whether any node lacks memory or cores.

### Memory from a declared size

A project whose steps grow with a count it knows (detectors, files, epochs) states that count with
`--size COUNT UNIT`, for example `--size 30 detectors`. COUNT is a positive number and UNIT one word, compared without
case. Runs count as comparable when they share the project, the unit, and whether they use a card. The project makes
that declaration, and nothing is inferred from job names, so a project gives each kind of step its own unit. The
figure comes from this user's clean runs of that project and unit:

- Some earlier run had a count at or above the new one. The figure is the highest peak among the runs up to the
  smallest such count (each count judged by its 3 newest runs), so a larger count never asks below a smaller one.
- Every earlier count is smaller, and the new count is at most twice the largest. The peak of the largest count is
  scaled in proportion to the new count, and never asks below any measured peak. Proportional scaling is an upper
  bound for memory that grows at most linearly with the count, and no further than twice the measured range is
  assumed.
- The new count is more than twice the largest measured one. No figure is given, and the job asks as before.

The figure gets the same 10 percent margin and rounding as `--mem auto`. The newest run of the unit killed for
memory at this count or a smaller one, with no clean run of the unit since, raises it as a memory kill raises
`--mem auto` (section 7): a run that ran out of memory at a smaller count shows that a larger count needs more. The site
field `memory_from_size` (section 4) decides what happens next:

    [submit] memory from size: would ask 26G (30 detectors, scaled from myproj 'detectors' runs: 25 -> 21.1 GB peak)

Under `recommend` the line ends there and the job asks as before. Under `enforce` the job asks for the larger of this
figure and its name's own measured figure, unless the figure is the whole box, which is printed and never applied. A
hand-set `--mem` is used as given and warns when below the measured peak. The job's record keeps the count, the unit,
the policy, the figure, and whether the figure was applied.

### Checks before queuing

A fault that a job meets in its first minute costs the whole queue wait when it surfaces only once the job starts.
Every submission therefore states how it was checked before it was queued:

    gpujobs-submit ... --check 'python train.py --dry-run' -- python train.py
    gpujobs-submit ... --no-check 'the job is itself a measurement; there is nothing smaller to try'

`--check` runs its command on this machine before anything is queued. The command runs in the job's `--workdir` with
no input, with the GPU hidden (`CUDA_VISIBLE_DEVICES` and `HIP_VISIBLE_DEVICES` empty), and with `GPUJOBS_CHECK=1`
set. A submission made from inside a check is refused. The command is split like a shell line but runs without a
shell, so a check that needs pipes is a script. A non-zero exit refuses the job, and nothing is queued. The check
gets at most 240 s. After that limit its whole process group gets SIGTERM, then SIGKILL 5 s later, and the job is
refused. The check is the first process the kernel's memory killer takes, and it dies with `submit`. The job's
record and page keep the command, its exit, its time and the peak memory of its largest process. A check whose
peak passes 8 GB warns, since work that size belongs in slurm.

A good check is the pipeline's own dry run or stub run on the real inputs: it loads the configuration and the data,
builds the model, and takes a step or two on the CPU, in seconds and under 4 minutes. A script that calls
`submit` with a check allows it at least 300 s. When no check is possible, `--no-check` gives the reason, which
the record and page keep. A sweep submits the same check many times: a pass of the same command from the same
folder by the same user counts for 10 minutes. Parallel submissions of one check run it once, and the rest reuse
its pass. `gpujobs-urgent` takes the same two flags. A submission to another slurm (`--site`) runs its check on that site, after the
code and data are copied and before the job is queued there (so it sees what the job will see: the check is run as
`env NAME=<data_root> CMD` under `--data-env`); that site's `submit.py` needs `--check` (commit 6950607 or later,
7d2c902 for its signal handling), and a site without it is refused before anything is copied.

A dry run (`--dry-run`) only prints the check (`would run ... before queuing`). `--run-check`, valid only with
`--dry-run` (and in `submit` not with another slurm as `--site`, whose check runs after the sync), runs it as a real submission does: the same
limit, folder, hidden GPU and pass cache, so the real submission right after reuses the pass, and a failing check is
refused the same way. `submit` then runs the code gate too (`dgx_gate`, for a job with `--entry`), so a dry run with `--run-check` meets every
refusal that a real submission would. A caller that submits a chain of jobs dry-runs every job with `--run-check` first, so one job's
failing check is found before any earlier job is queued.

The site field `require_check` (section 4) decides what happens when a submission states neither flag: nothing
(`off`), a warning (`recommend`), or a refusal naming both flags (`enforce`).

### What is a job for

With `[reading]` in the site file, a job over `over_minutes` is read by somebody else before it is queued. The launcher starts
the site's reader itself, with the job's purpose, command, folder and files, and keeps its answer: for each part of the job,
its share of the time, what it could change, and whether it can still get there (KEEP, CUT or ASK). Parts that are not kept and
take `stop_share` of the time together refuse the job, and the refusal names each one with its number. A smaller share is said
and the job goes. A reader that gives no answer refuses the job too.

- **How long it takes** comes from the longest finished run of the same project and name and from `--expect 40m` (for
  `gpujobs-urgent` else its `--time`), whichever is longer. A job of unknown length is read. A job let through as short
  gets no time limit (with one, slurm keeps the whole node for the first GPU job in line): one that then runs long is read next time.
- **Before the reader starts**, a missing `--check` or `--resume-ok` is refused, so that no job waits for the reader and is refused
  for that afterwards.
- **After a refusal**, leave the part out, or write what is missing into `--what` or the sheet, and submit again. The same job
  is not read twice within `keep_days`; a changed purpose, command or script is read anew. If the reader is wrong, ask the
  owner of the project.
- **A sheet is read once.** Jobs whose purpose names `sheet: PATH` share one reading of the whole sheet.
- **Another site.** A job sent with `--site` is read here, and the reading goes with it when that site has `takes_reading`. A site whose
  `[reading]` has no `command` takes only such jobs, and short ones.
- `leave_out` names servers, backups and scheduled upkeep as `project:name`, shell patterns allowed; `--service` jobs are left
  out as well.

Every decision is a line in `~/.cache/gpujobs/readings.log`, and the readings are beside it. The reader is any program that takes the job
as JSON on its input and prints `{"parts": [{"part", "share_of_time", "verdict", "reason", "missing"}], "in_one_sentence"}`.

### A short job does not wait

With `[short_jobs]` in the site file, `submit` looks at a job of at most `under_minutes` (its longest finished run of the same
project and name, or `--expect`, whichever is longer) that would wait in the line. It refuses it with the ready `gpujobs-urgent`
command that runs it now. Where a running job that cannot be paused is in the way, urgent work would stop too, so it asks for
`--level high` instead.

- **Nothing waits for its result?** `--can-wait 'why'` queues it as it is, and the reason stays in the job's record.
- **Not asked:** a job with `--after`, `--site`, `--service` or `--anywhere`, one that runs on another machine or waits for one, one whose
  time is not known, and a user who may not submit urgent work.
- `leave_out` names, as `project:name` with shell patterns, what a program hands in by itself: nobody is there to answer.

Every decision is a line in `~/.cache/gpujobs/short_jobs.log`.

### Chains

`--after JOBID` starts a job once that job has finished successfully. When the job would become step 3 or later of a chain of
steps with the same project, class, GPUs and shards, `submit` warns:

    [submit] warning: this is step 3 of a chain of same-shape jobs (#10 -> #11 -> this): each step waits in the queue again and is sized alone; ...

Each step of a chain waits in the queue again and is sized alone. One job that runs the steps in order usually holds
its memory once and fails in one place. The warning is information only. A GPU step followed by CPU steps changes
shape and never warns.

### Sharing the card by busy time

Jobs that share a card through slurm's `shard` take turns on it. What decides whether two fit is therefore how much of the time each
keeps the card busy. Every run with one GPU measures that while it has the card to itself (nvidia-smi's `utilization.gpu`, its first two
minutes left out), and keeps it in its record. On a site with `sharing_from_history = "enforce"` and `unified_memory` (there `--mem` covers the GPU's memory too;
slurm watches none of a card's own):

- A job asks for the share its **program** kept busy, the highest of its last 3 runs: 45% busy is 6 of 12 parts. The program is the module
  after `-m` with its subcommand, or the script's file name; only runs of the same project count. Jobs share the card while the parts add
  up to it and their `--mem` and cores fit. Without `--cpus` a job gets the same share of the fast cores.
- A program with no earlier run has the whole card. After 20 minutes its figure is known, and this user's waiting jobs of the same program
  then ask for their share; when a later run turns out busier, they ask for more again.
- `--max-jobs 1` asks for the card alone: for a job that times itself. A job that asks for all the memory (`--mem 0`, or no known
  footprint) has the card alone too.
- A small job does not slip past the job before it: it starts early only when that one still fits beside it. The agent makes it wait
  (`Dependency=after:JOB`), since slurm's backfill, with no time limits, would let small jobs pass again and again.

`gpujobs-submit` prints the share and why (`[submit] card: ...`).

### Sharing a card

By default a card is one token: one job at a time. A site that gives a card `shards` (section 4) lets several copies of one
job run on it together, each asking for a few shards (`--gres=shard:N`) and its share of the cores held for the card. Slurm
does not limit memory by shard, and on a card that shares system memory it cannot see the card's memory, so the bound that
holds is the sum of the jobs' declared `--mem`, which slurm's accounting enforces.

Measure first, once per named job. The probe is a short finite command that does the same work every time and exits 0
(a few epochs of the real job):

    gpujobs-sharing measure --project myproj --name train1 -- python train.py --epochs 3
    gpujobs-sharing show train1

`measure` queues one job that holds the whole card. It runs the probe alone twice (the gap between the two runs is the noise),
then 2, 3, 4 copies at once, each pinned to its own cores, and records the table. The level it records is the smallest number
of copies whose throughput is within the noise of the best, or 1 (no sharing) when none beats one job alone by more than the
noise; a level where a copy failed, or where the box's memory in use passed `sharing_memory_fraction` of its total, is not a
candidate. The record is kept with the job's other records and is ignored if the card type, the node's memory or the shard
count has changed since.

After that, `gpujobs-submit ... --gpu --name train1` shares by itself and prints what it decided, for example
`level 4 (measured 4; memory allows 15; cores allow any) -> --gres=shard:3 of 12, 3 cores`. The level is the smallest of the
measured level; the node's jobs memory (times `sharing_memory_fraction`) over the job's measured peak (section 7) plus 10 percent;
and the cores held for the card over `--cpus`. The job then asks for `ceil(shards per card / level)` shards and that share
of the cores. `--max-jobs N` replaces the measured level (memory and cores still bound it, and the line says so when you
are given fewer); `--max-jobs 1` forces a whole card. A job with no measurement, no `--name`, or `--gpus` above 1 asks for the whole card as
before. When the job's measured peak is above the one at measurement time, `submit` warns: measure again.

Rules that hold at every site that shares a card. Another user's job shares your card only when both asked for shards: a plain
`--gpu` job always gets a whole card alone. `gpujobs-urgent --gpu` counts every running shard job as in the way, like a
whole-card job. A shard job starts unless a compute process that belongs to neither a slurm job nor the lease protocol is on
the card (`gpujobs-audit` lists such processes). `gpujobs-status` shows `N shards` where a whole-card job shows `1 GPU`.

### Sending a job to another site

A site file may name other sites it sends jobs to (`[remote.NAME]`: `host`, `root`; see `site.example.toml`).
`submit.py --site NAME --repo R --entry E [--search DIR] [--data DIR] <the usual options> -- command` then:
builds the import closure of `E` with `dgx/assert_code_parity.py` (an import in the repo that sits on no search root is
a refusal); copies the closure and each `--data` folder (inside `R`) to `root/<project>/` there with `rsync --checksum`,
so what is already there is skipped; reads the closure's checksums back and refuses if they differ; runs
`remote_import_check.py` there with the job's Python ("The packages a job needs there"; without an environment, the command's first
word when it is a Python, else `--remote-python PATH`, relative to `--workdir`) and refuses if Python would load a name of the closure from outside the
synced folder (a package copied without its `__init__.py` is replaced by a regular package of the same name on the path,
such as a venv's editable install of another checkout; the closure includes every parent package's `__init__.py`); and
runs that site's own `gpujobs-submit` over ssh from the same relative folder. Nothing is queued unless every step passed.
All of it, and a submission that follows within a minute, goes through one shared ssh connection.
A `--data` folder holding a symlink that would dangle there (absolute, or leaving its folder) is refused: only the link
is copied, never its target, and copying the target in would copy it once per link and put it where the project never
looks for it. Name the target's folder with `--data` instead.
A `--data` folder outside `R` (datasets kept elsewhere) needs `data_root` (absolute) in the `[remote.NAME]` table: it is
synced by the same checksum rule to `data_root/<name>` there, where `<name>` is its path relative to `--data-base DIR`
(so `DIR/gpe/x` lands at `data_root/gpe/x`; without `--data-base`, its own folder name), and a folder already there
byte for byte is only read, not sent. `--data-env NAME` runs the command as `env NAME=<data_root> command`, so a job
that reads its datasets from an environment variable finds them.
**Turing first.** With `idle_alternative = "NAME"` in the site file, a GPU submission here (`--gpu` or `--gpus`, no `--site`,
no `--after`: a dependency does not cross boxes) that cannot start now on this box is refused while `NAME` is idle: "cannot start now" is what the `[submit] room:` lines
show (no node of the job's partitions has what it needs free); "idle" is `status.py --site NAME`'s own output, its node
`idle` and its card `FREE` with no GPU job waiting for it, read within that remote's `status_timeout_s`. The refusal prints
the job's own arguments with `--site NAME` put first and says what to add (`--repo` and `--entry`, `--data` for the data
folders the job reads, `--remote-python` when the command is not a Python). `--only here` queues the job here. A remote that does not answer, or whose output is not understood, lets the job through
(fail open) and the line says so. Every decision, `--dry-run` included, prints one `[submit] turing-first: ...` line:
refused; allowed (starts now here, room figures unavailable, it stays, remote not idle, remote unreadable); or
not applicable (CPU-only job, `--site` given, `--after` a job here, no `idle_alternative`). Nothing is moved by itself.
`--service`, `--anywhere`, `--suspend` and `--log` belong to the owning site and are refused. `--after` takes ids on
the other site. The queue is that site's own: `status.py --site NAME` prints it, and its tools act on the job.

**Our jobs there.** Each job sent is noted here (`~/.local/state/gpujobs/sent/NAME.jsonl`), and the jobs page has a card, "Our jobs on
other machines", with how busy each site is and our jobs there. A site is read with one ssh call, at most every `sites_every_s`
(2 minutes; 10 for a site with `link_max_mb`) and only while somebody looks. The page never waits for a site: it shows the last
reading, and since when there has been no answer. On an account that several people share, a job is ours when its number, name
and host are those noted, or its project is in `my_projects`, or it runs in one of `my_folders`; the others are counted, never named. When the connection breaks
while a job is being queued, `submit.py` says so, and the next reading looks for that job by its name and time; one it does not
find stays unknown, and on a shared account it does not look, since the job could be somebody else's.
Of one of ours that failed, the same call brings the end of its log, once, so that History says why. There is nothing to set: slurm there
says where the log is. It is kept in `~/.local/state/gpujobs/logs/NAME/`, at most `logs_a_reading` (20) jobs a reading.

### Bringing a remote job's folders home

`submit.py --site NAME ... --fetch-back PATH [--fetch-to DIR]` (both repeatable, paired in order) records, after the job
is queued there, that the folder `root/<project>/PATH` there comes back to `R/PATH` here (or to `DIR`, absolute, for
heavy folders kept outside the repository) when the job ends. `PATH` must be inside `R` and need not exist here yet. A
job queued there another way (a chain's last job, a cluster without these tools) gets the same record with
`gpujobs-fetch-back add --site NAME --job ID[,ID] --from DIR --to DIR [--from ... --to ...]`; `--from` is absolute or
relative to the login home there. The record is the user's own (`~/.local/state/gpujobs/fetch/NAME/`, readable by them
only); nothing is copied to the shared state folder or shown on the jobs page (D52).

Options (on both): `--fetch-on completed` (default: only when every listed job ended COMPLETED, so a folder that
arrives still means success) or `finished` (whatever they ended as); `--fetch-include P` and `--fetch-exclude P`,
rsync patterns applied in the order given after the site's `fetch_exclude` (e.g. `--fetch-exclude 'snapshot-*.ckpt'`);
`--fetch-existing update` (default: a file newer here is kept), `keep` (nothing here is touched) or `replace`;
`--fetch-max-size SIZE`; `--fetch-keep-free GB` and `--fetch-wait DAYS` (defaults from the site file);
`--fetch-then CMD`, run once from `R` (no shell) after a successful fetch, its exit code kept and a failure told; it
is stopped after `[tuning] fetch_then_timeout_s` (1 hour).

`gpujobs-fetch-back run` does the work and is what the user's timer runs. The first submission with `--fetch-back` starts that timer, and says so when it cannot
(`gpujobs-fetch-back enable` does the same; without user systemd, run it from cron). It runs while you are not signed in only after `loginctl enable-linger`. Each run takes a lock per remote host, asks that
site's `sacct` once for every waiting job over one ssh connection, and pulls the folders of the jobs that ended as
asked with `rsync -rltE` from that site: nothing there is changed or removed, nothing here is deleted, an interrupted
file waits in `.gpujobs-partial` and never appears under its own name, links pointing out of the folder are not made,
and a folder is pulled only when its size (from a dry run in the C locale) leaves `fetch_keep_free_gb` free; no size,
no copy. A dropped connection or a failed copy is retried after `fetch_retry_s`, the pause growing while it keeps
failing; a folder that cannot be pulled for good (missing there, or files vanishing twice) is not tried again; a job
unknown to the accounting there for `fetch_lost_after_s` is `lost`; a record not fetched by its deadline is `expired`,
whatever it was waiting on; a job of another account, or one run outside `root/<project>` there, is refused; one record
that cannot be processed fails alone, the others go on. `--from` must name a folder, not the login home or `/`. An
expired login (ssh's error contains `auth_expired_text`) blocks the record with `renew_hint` until it is renewed; the
tools never renew it. `gpujobs-fetch-back status` lists the records (waiting, fetching, blocked, done, skipped,
failed, expired, lost) with what was pulled and why one stopped; `run --force ID` fetches a skipped job anyway
(`--then-again` reruns its command); `status --prune DAYS` deletes old final records; `wait ID` runs until the record
is final and exits 0 only when its folders arrived. `status.py --site NAME` ends with this user's counts. Failures,
blocks and expiries go through `notify_command` once each; a fetch that worked is not pushed.

Limits: the check of the job's end needs a shell there for `sacct`, so a key restricted to `rrsync -ro` cannot be used.
A `[remote.NAME]` whose `submit_command` is `""` is a remote this site only fetches from: `submit.py --site` refuses it.

### A job for the best machine that is free

A job with one GPU or none that names its results folder and no `--site` starts on the best machine that can take it, this
one or another of yours. It stays one job here, with one number and one log. This needs slurm 26.11 or newer here (23.11 keeps
the GPU of a job that is to run elsewhere); with an older one, name the machine with `--site`.

    gpujobs-submit --project myproj --what 'train the model' --class resume --resume-ok --name train1 --gpu --mem 24G \
        --repo ~/myproj --entry train.py --data data/small --fetch-back runs/train1 --spend 5 \
        --check 'python train.py --dry-run' -- python train.py

Your code is frozen when the job is queued, and each other machine gets that copy and the data. The results come home to the
`--fetch-back` folder all the time.

| What is sent | How it is named |
|---|---|
| the code | `--repo` (default: the git checkout of `--workdir`) and `--entry` (default: the script or `-m` module in the command), with all it imports |
| settings and other files of the repository | `--also PATH`, a file or a folder (of a folder, what git tracks); a Python file takes its package and all it imports along; a tracked file the command names goes by itself. A folder of settings that only the program's code names, such as Hydra's `conf`, is not found by itself: name it here |
| data | `--data DIR`, inside the repository or not. With `--data-base` or `--data-env` it goes to the machine's own data folder, as for another site |
| earlier results | the `--fetch-back` folder itself, with what is in it, for a `restart` job too. It may be a folder or one file, and lie outside the repository, but not be your home folder, a hidden folder in it, a folder programs start from (a Python environment, `.git`), or one with source files: another machine writes into it. No `--data` or other `--fetch-back` folder may lie in it, nor it in one. One that holds a link which leads nowhere there, or a checkout below it, keeps the job here. A file the job itself brought home and has deleted at its machine since stays here and goes to no further machine, once a newer one of the same name but for its numbers is home; the log says how much. Results of 1 GB or more are refused, with the figures, when another copy as good as the last would not finish them |

**A results folder that others write into too** is safe to name. A file that somebody changed here while the job ran elsewhere is not replaced: the
job's own version goes to `RESULTS/.from-there/NAME-OF-THE-RUN/`, and the log says which files. So does a file whose way leads through a link, into a checkout or
into a Python environment. Two jobs that add rows to one table at the same time therefore leave two tables: give each job a file of its own. Links the
job makes there do not come home, nor anything in a `.git`. When the job ends, its log also names files it wrote outside its result folders, for they are lost with the machine.

Names after `--data` and `--fetch-back` are read from the top of `--repo`, those in the command from `--workdir`; where the two would mean different folders the
job is refused, and the whole path settles it. A folder may be named by any path that leads to it, through a link too.

A folder outside the repository keeps its whole path there, below `.from-here` in the project, and the paths in the command
and in `--check` are changed to match: with `--fetch-back /big/results/mine --data /big/results/other`, a command that says
`RESULTS=/big/results` finds both. `~/`, `$HOME/` and `../` are read as they are here, and a folder the repository holds as a link keeps its name. Paths inside your settings files are not changed; `gpujobs-submit` lists those another machine will not have. One
that begins with `~/` is found with `--data ~/THAT/FOLDER`: `~` then means your home folder here for that job, and a line says so (`--same-home` asks for it, `--no-same-home` keeps the home there); give an absolute one on the command line. A command that names a path of
this machine which is not sent, a file of the repository that git does not track too, leaves the other machines out, and the table says which path.

| Option | Meaning |
|---|---|
| `--paid default\|now\|no` | may it use a machine that costs credit (table below) |
| `--paid-why TEXT` | needed with `--paid now`, or with a dear kind named by `--accel`: what waits for the result, or the owner's answer as `"owner: '...'"` |
| `--accel KIND[,KIND]` | adds these kinds: a dear one is used only when it is named here |
| `--spend N`, `--spend NAME=N` | the most it may use at a machine that costs credit, in that service's unit; without it such a machine is left out, except where the credit costs nothing or is to be used up (below). A `restart` job always needs one there, small enough to end before the service ends the machine: the table that `gpujobs-submit` prints says how much |
| `--only MACHINE[,MACHINE]` | run only on these: `here`, a name such as `turing`, or one kind of a service's machines such as `colab@A100`. It waits for them and is never moved off them: for runs that are compared with each other on equal hardware |
| `--same-as JOB` | run only on machines with the same type of GPU (without `--gpu`: of processor) as that earlier job ran on |
| `--network large\|small` | which timed network the job is most like (default `large`, one that keeps the GPU busy); it ranks the machines |
| `--card-gb GB` | the GPU memory it needs (default: as measured in earlier runs under `--name`, else all of `--mem`) |
| `--runs KIND[,KIND]` | what its code can run on (default `cuda`): `cuda` is an NVIDIA GPU, `mps` an Apple one, `xpu` an Intel one, `tpu` Google's (none of our tools has run a job on one yet, and PyTorch's old way to them has ended). These name hardware, not frameworks. The code must choose the device itself. Runs that are compared with each other stay on one kind. A job that waits while such a GPU of yours is free, and does not say what it runs on, is told so in one line |
| `--wait-first TIME` | wait up to this long, such as `2h`, for the fastest machine that can take it before it goes to another |
| `--setup 'CMD'`, `--remote-python NAME=PATH` | a shell line for each fresh machine; the Python on `NAME` (`~/...`: home folder there; no `$VARIABLE`). Either replaces the environment from `uv.lock` |

It is refused with two GPUs or more, and with `--service`, `--anywhere`, `--node`, `--size`, `--max-jobs` above 1,
`--fetch-to` or the other `--fetch-*` options.

**Without a GPU.** A job without `--gpu` starts here whenever there is room. While it would wait here it goes to another machine of yours that
costs nothing: another slurm that has the cores and the memory free and where no job waits for cores or memory (it is handed in there at the
lowest level), or a machine whose table has a kind with `runs = "cpu"`, such as a laptop that fetches its jobs itself; its files are sent, no shared
disk is needed. No core has to be free here for that. It never moves once it has begun. A service that costs
credit is not used for it, so `--paid`, `--paid-why`, `--spend`, `--accel`, `--card-gb`, `--runs` and `--network`
are refused, and `--setup` is too where only slurms that take no guests could run it. `--data`, `--also`, `--same-home`, `--after`, `--wait-first` and `--check` work as for a job with a GPU.

**Guests.** A `resume` job without a GPU, of a project that a `[remote.NAME]` with `guests = true` does not name, may run there as a
guest. Its data and earlier results cross through the storage into a folder made for that run, with its caches, temporary files,
container storage and that slurm's output kept inside it; `--setup` and the checks run there too. Its results come home when it
has ended, not while it runs. Then the job's containers, the folder, the job's script in that site's `scripts` folder and every
piece in the storage are deleted, and the job's log says what was deleted and what is left (slurm's own record of the job). A
clean-up that fails says what is left and where, and the guard tries again. Nothing is shared between runs, so each run sends its
data again. A job with a GPU is never a guest.

**Where it goes.** For a job with a GPU, the machines are ranked by the speed measured on each (the Specifications page); no run time is ever
estimated. A job starts at once on the fastest one that is free, one without a price before one with. Jobs that are waiting
come first. A job that only one machine can take keeps its turn there: no job behind it in the line starts in its place.

**Moving.** A `resume` job with a GPU that is running moves to a faster machine that is free and that no waiting job can use, when the
time it has run where it is, run again there, would save more than the move costs: the copy and set-up, and the work
since its last checkpoint. It goes on from the results that came home, so write checkpoints into that folder. A job on a
machine that costs credit goes home once the machine without a price is free and it has run longer than the move costs.
A `restart` job never moves. Within an account that may have one machine at once (`max_open = 1`) a job keeps the machine it has. A run at work at Kaggle never moves; one still in Kaggle's own queue comes back when this
machine has room, and once, after 5 minutes (`sync_every_s`), in any case: no job is placed on that kind for half an hour then. Sent there again, it waits.

A placed `resume` job leaves a machine that has not answered for an hour; where none of its results have come home yet, once the silence is as long as the work that is
lost. The leak guard ends the run there when the machine answers again. Any other job stays, and asks less and less often, every 6 hours at the longest.

**Credit.**

| `--paid` | when a machine that costs credit is used |
|---|---|
| not given | a cheap kind (`cheap` in the site file), after the job has waited an hour (`paid_after_s`), and never the account's last free place, where it has more than one |
| `now` | at once when no machine without a price is free, and the job stays there |
| `no` | never; set while a `resume` job works on such a machine, it brings the job back to the line |

The kinds an account of your own may give in this way stand in its `cheap` line: "Setting up Colab". A dear kind is used only when `--accel` names it. A machine whose credit fills up again by itself counts as without a
price. The job's owner is asked first when the project's queued jobs could use over a tenth of what is left
(`credit_ask_share`), or when at the rate of the last 7 days (`credit_rate_days`) it would be gone within 30
(`credit_ask_days`). Until the answer the job uses none; `gpujobs-submit` and the job's page say so. Answer for one job or for a whole project:

    gpujobs-pool paid JOB|PROJECT now|no|default      # now needs --why TEXT

**Credit that is lost when it renews, or on a day of its own** (`use_up_days = N` beside `renews_day`, or beside `lapses_on = 2027-01-31`, the day
the credit there now is lost, which Machines and `gpujobs-credit` show; `gpujobs-pool add` takes it as `--set lapses_on=2027-01-31`). In the last N days before either day all kinds of the service count as
costing nothing: the fastest free one is taken at once, before a slower machine here, without `--accel`, `--spend` or a wait, up to all the account's
places, and nobody is asked; `--paid no` does not hold a job back then. A job without `--spend` is stopped there as that day begins, with its results home, and goes back to the
line: it never uses the new credit. A `restart` job still needs a `--spend` that ends before the service's own limit. On that day the rules above hold again.

**Urgent work.** `gpujobs-urgent --gpu --fetch-back RESULTS` (with `--repo`, `--entry` and, for a machine that costs credit, `--spend`)
that cannot start here is handed in as such a job with `--paid now`, instead of being refused. It is a `restart` job there.

**Another slurm with a rule of its own** (`say_where`, `idle_alternative`) is told that its user chose it, so it does not refuse the job when it has to wait there.

**What `gpujobs-submit` prints** is one line for each machine, `->` on the chosen one: its name, its speed as times as fast
as this machine (`not timed`), its price an hour (`no cost`), and `free` or why it cannot have the job now. `--dry-run`
prints it and queues nothing. The job's log gets a `[place]` line for every change, and its page says where it is and why.

### Many independent pieces of work

One job of 8 cores that walks through many single-core pieces (fits, seeds, splits) waits until 8 cores are free, keeps them all until its last
piece is done, and cannot use a ninth. Hand in one small `resume` job for each piece instead: one core, a result file of its own, one
`--project` for all and names such as `fit-001`. Each starts as soon as one core is free anywhere it may run, and a job that needs one piece waits for that
piece alone (`--after`). Pieces of a few seconds go together, a few minutes of work to a job.

With many more pieces than this machine has cores, hand in the rest as jobs of 4 to 8 cores with `--fetch-back`, each running that many pieces
beside each other: no core has to be free here to send such a job to another machine of yours.

### The best machine by default

With `say_where = "enforce"` in the site file, every job, with a GPU or without, urgent or not, says one of two things: where its results go
(`--fetch-back`), and then it starts on the best machine that is free, or that it stays on this machine (`--only here`). No reason is
asked. One that says neither is refused before anything else is tried, with the folders its own command names
outside the repository. Data and earlier results that lie on this machine go along with `--data`. `recommend` prints the same as a
warning and queues the job here. `waiting` lies between: it refuses a job with one GPU that would wait here and has neither `--after` nor `--max-jobs` above 1, and warns
every other; a site can use it until its scripts say where their jobs may run. Not asked: a job that names its machine (`--site`, `--node`),
one with `--service` or `--anywhere`, one with more than one GPU, and a user who has no other machine for that project.

A job with `--only here` is asked back once when that costs it time: it would wait here, another machine of yours that costs nothing could start it now,
and it takes over 15 minutes (`under_minutes` of `[short_jobs]`) or nobody knows how long. The first try, a dry run too, is refused and says which
machine is free. Leave the option out and name the folders, or hand the job in once more within an hour (`stay_answer_s`) to keep it here. The
"Use" page then counts, for each project, the hours that such jobs waited. Not asked: a job after another one, one with `--node` or `--service`, and one that a program hands in
(`leave_out` of `[short_jobs]`).

A run that is compared with an earlier job says `--same-as JOB` beside its folders: it then goes to any machine with the same type of GPU, or
without `--gpu` of processor, as that job ran on.

A script that hands in jobs gives each one `--fetch-back` or `--only here` in its own command line. `--local-reason 'why'` is the old spelling of
`--only here`; its text is not read.

### Running a job on somebody else's cluster (a university's, a national one)

A slurm cluster that others run needs nothing of ours installed: `ssh`, `rsync` and `python3` on its login machine are enough. Add it once, as yourself:

    gpujobs-pool add hpc --kind cluster --host hpc-login --root /scratch/proj/me/gpujobs --account proj \
        --budget 500 --since 2026-10-01 --renew-hint 'renew-login' --refuse-none

`--budget` is what your allocation holds and `--since` the day it began (leave both out where nothing is counted), `--account` what the centre charges your jobs to.
`--renew-hint` is the command that renews a login that expires; leave it out where none does. `--host` is a name that `ssh` reaches without a question (`ssh -o BatchMode=yes hpc-login true`). `--root` is an absolute folder on its large
disk. `add` asks that slurm which GPUs it has, takes one GPU with its share of a node's cores and memory as one kind of machine, and has
`sbatch --test-only` say whether such a job would be taken, which queues nothing. It shows the table before it saves it; correct it in the file
where the centre's own rules differ, and add `memory_gb`, the GPU's own memory, which slurm does not tell. Try it with "A first job on a new machine". Then:

    gpujobs-submit --project myproj --what 'train there' --class resume --resume-ok --name train1 \
        --site hpc --accel h200 --spend 5 --repo ~/myproj --entry train.py --data data/small \
        --fetch-back runs/train1 --check 'python train.py --dry-run' -- python train.py

It is a job for an outside machine like those of the next section, whose options and rules hold, with these differences:

- **Its queue.** The job is one batch job there and may wait for days. The job here keeps no core meanwhile, as below ("It keeps no core here").
  All your jobs together ask that queue once a minute at most, and once more when a job is handed in or stopped.
- **Its time limit.** Each batch job asks for what is left of `--spend`, or for the longest it may (`session_max_h`). A `resume` job that is
  not done by then is handed in again and goes on from its results; a `restart` job fails.
- **The budget** is yours to say: `--budget`, in node hours or GPU hours (`--unit`), and the day it began. What slurm there has counted since for that account,
  other people's jobs included where it shows them, is taken from it. Where the centre has a command that prints what is left, name it with `left_command`. With no budget no `--spend` is asked for.
- **Only by name.** No job goes there by itself: it names the cluster with `--site`, or the kind with `--accel`. To let jobs choose it, list the kind under `cheap`.
- **A login that expires.** The jobs wait and name the command that renews it (`renew_hint`). A refused login is tried again after ten minutes, one try
  for all jobs, since centres shut out a login that goes on failing; `gpujobs-pool test hpc` tries at once. A run there goes on meanwhile.
- **PyTorch for its GPUs** is the newest CUDA build of the project's when the login machine has no GPU to ask; `--setup` where its machines have an older driver.
- **On the login machine** run only the copy, the building of the environment (or `--setup`) and a check that the imports are found. A `--check` that must run there runs at the start of the job.
- An unused GPU is not noticed there (`idle_stop_s` does nothing).

### Running a job on an outside machine (Colab, Kaggle, a laptop that accepts no logins)

A site file may also name machines that belong to no slurm: a service that lends them, such as Google Colab
(`[outside.NAME]`, section 4). A job for one is an ordinary job of this queue. It asks for 1 core and 1 GB here and drives the
machine there: it opens one, sends the code and data, starts the command, brings the results and the log home while it runs,
and gives the machine back. So `gpujobs-status`, `gpujobs-wait`, `--after`, pausing and the jobs page work as for any job;
it is listed as `NAME@SITE`, `train1@colab` below.

    gpujobs-credit                       # what is left at each outside machine, what a machine costs, and who used it
    gpujobs-submit --project myproj --what 'train on a T4' --class resume --resume-ok --name train1 \
        --site colab --accel T4 --spend 5 --repo ~/myproj --entry train.py --data data/small \
        --fetch-back runs/train1 --check 'python train.py --dry-run' -- python train.py

| Option | Meaning |
|---|---|
| `--accel A[,B]` | the kinds of machine the job may use, the preferred first (`gpujobs-credit` lists them) |
| `--spend N` | the most the job may use, in the service's own unit. A limit, not an estimate: the command is stopped there when it is used up, even while this machine is off |
| `--repo`, `--entry`, `--search` | the project and its entry script. The script's import closure is copied when the job is queued, so later edits do not reach it |
| `--data DIR`, `--data-base`, `--data-env` | data folders, as for another site (above); read when a machine opens, not when the job is queued |
| `--setup 'CMD'` | a shell line run once on each fresh machine, in the project folder, before the command. Switches off "The packages a job needs there" |
| `--fetch-back DIR` | required: the folder, inside `--repo`, the job writes its results to. It comes home every few minutes (every half hour where the run goes on by itself, below) and at the end, always as whole files: one the job is writing at that moment waits for the next time, and one it keeps open, such as a log it adds to, until nothing was added for two minutes or the job ends (`--fetch-to` puts it elsewhere). It may not hold source files. What is in the folder is also sent there, so that the job finds what it would find here; what the command does not write there never comes back |

What happens to the job:

- **It waits without holding a core.** No machine free, no place in the account or too little credit: the job goes back to
  the queue, held, and the agent releases it at the time its log and page name.
- **It needs no core here to begin**, everywhere but at Colab. While all cores here are taken, a small service of the job's user
  (`gpujobs-drive-JOB`) sends the work there within a minute, and the job stays held. Only its end, a few seconds, takes a core.
- **It keeps no core here while the run goes on by itself**, that is everywhere but at Colab, whose machine costs credit until it is closed. The job
  watches the start for `sync_every_s` (5 minutes), then holds itself and looks again every `retry_no_machine_s` (half an hour). Each look brings the
  new results and log lines home, at Kaggle the log alone. The leak guard looks every 5 minutes, and lets the job go on as soon as the run has
  ended; when no core is free here for 15 minutes after that, the guard brings the results home itself. `gpujobs-status` and the jobs page say
  that the run works and since when. `gpujobs-resume JOB` makes it look now.
- **A machine that is lost.** A `resume` job opens another and goes on from the results that came home; after
  `max_lost` machines it fails. A `restart` job fails at once and is never run again by itself.
- **Paused or killed**, it stops the command, brings the last results home and gives the machine back. It gets two
  minutes for that: results that take longer to copy than about a minute stay behind, but a paused job's
  machine is then kept until the job goes on or the leak guard comes by, and each tries once more. While the job holds itself, the leak guard
  does the same within 5 minutes.
- **Results that cannot be copied here**, because the disk is full for example, are tried again until ten minutes after the
  job's time or `--spend` is over. The log names the reason.
- **After a restart of this machine** the job finds its machine there, still working.
- **The job's exit code** is the command's own. The driver's own endings are 20 (`--spend` used up), 21 (machine lost),
  22 (the service or the machine cannot run it), 23 (slurm would not hold it), 24 (the command ended, but its results
  could not be copied here) and 25 (it left the GPU unused).

The check (`--check`) runs here, before the job is queued, so `--dry-run --run-check` works too. `--gpu`, `--mem`, `--cpus`,
`--size` and `--max-jobs` are refused: the machine there fixes them. A project, repository or data folder the site file
lists under `projects_refused` or `repos_refused` is refused.

**Credit.** What is left is asked from the service at each submission and before each machine is opened, never typed in.
A job is refused when `--spend` is more than what is left after the shares promised to jobs already queued. The account
book, `~/.local/state/gpujobs/outside/NAME.jsonl`, says which job and project used what. `gpujobs-credit` also counts
machines opened elsewhere, such as in a browser.

**The bigger GPUs of Colab** are lent through Google's public API, which needs a Google Cloud project of the same account ("Setting up
Colab", step 2). A kind that Google does not offer the account is refused when the job is sent.

**The leak guard.** A driver killed too soon cannot give its machine back. A timer of the user's own (`gpujobs-outside.timer`,
started by the first submission) gives back every machine whose job has had no running driver for `unwatched_s` (15 minutes),
and brings its last results home: into `DIR` while the job is still in the queue, else into `DIR.recovered-JOB` beside it. A `resume` job then goes on from
them on another machine; a `restart` job fails; one whose command had ended keeps its exit code. It never touches a machine this layer did not open.
It also deletes the frozen code of jobs that ended over `keep_work_days` (30) days ago. The timer needs the user's systemd to
run without a login: `loginctl enable-linger USER`.

**With this machine off or cut off**, nobody here can give a machine back, so it does that itself: a quarter of an hour after its
job's time is over, or once nothing runs there and nobody has collected the results for `uncollected_s` (1 hour). Results not
collected by then are lost with it. A copy that is still moving holds it for up to an hour more. A machine that could not end
itself gets no work.

**An unused GPU.** A job that has not used its GPU for `idle_stop_s` (15 minutes) is stopped, its results come home, its machine is
given back, and it ends with exit code 25. So a job that works on the processor alone for longer than that is stopped too, and no
option of the job changes it: prepare data here, not there.

**What is not covered.** Results are plain files only: links are not brought home.

**How long Colab lets a job run.** Google's FAQ says at most 12 hours in general, up to 24 with Pro+, less at busy times, and that
idle limits apply only once nothing runs there. In a test on 24 December 2026 a detached job on a machine without a GPU, looked
at every five minutes, ran for 100 minutes undisturbed; nothing longer was tested. `session_max_h` is the limit this layer plans by.

**Setting up Colab**, once per user, with that user's own account. The commands are typed on the machine that has these tools.

1. **Google's command line, and the sign-in.** It is installed with `uv`; where `uv --version` fails, `curl -LsSf https://astral.sh/uv/install.sh | sh` first, and
   open a new shell.

       uv tool install google-colab-cli --with keyrings.alt     # at least 0.8.1
       mkdir -m 700 -p ~/.config/colab-pool
       printf '%s\n' "PYTHON_KEYRING_BACKEND=keyrings.alt.file.PlaintextKeyring" "XDG_DATA_HOME=$HOME/.config/colab-pool" \
           > ~/.config/colab-pool/env                           # the `env_file` below; done again, it drops the line of step 2
       env $(cat ~/.config/colab-pool/env) colab usage          # sign in: open the page it prints, paste the code it gives
       ls ~/.ssh/id_ed25519 || ssh-keygen -t ed25519 -N '' -f ~/.ssh/id_ed25519

   The last line makes the key of the tunnel to a machine, where you have none. It is `~/.ssh/id_ed25519` (or `id_ecdsa`) and must open without a
   passphrase: a job has no ssh agent.
2. **A Google Cloud project of your own, for the GPUs.** Through it Google's public API lends you its GPUs and says why when it does not; without it Colab mostly gives a
   T4 or no GPU. It asked for no card and no billing on 24 December 2026 (leave the offer of a free trial alone). In a browser signed in to the
   *same Google account*:

   - open <https://console.cloud.google.com/projectcreate>, type a name such as `colab-pool`, click **Create**;
   - open <https://console.cloud.google.com/apis/library>, choose that project at the top, search for `colaboratory.googleapis.com`, open what it finds and click **Enable**;
   - open <https://console.cloud.google.com/welcome>, choose the project again, and copy its **project ID**. It is not always the name: Google may add a number.

   Then, with that ID in place of `ID`:

       printf '%s\n' "GPUJOBS_COLAB_PROJECT=ID" >> ~/.config/colab-pool/env

   For the first minutes Google may still refuse with "403" or "USER_PROJECT_DENIED": wait five minutes and try again.
3. **Tell the tools of the account.** Look at `gpujobs-pool list` first. A line that begins with `colab` and ends with "each with their own account" means that the site
   file has Colab for everybody, each with their own sign-in: nothing need be added, and wherever this guide says `mycolab` you write `colab`. (Its settings file
   is the `env_file` of `[outside.colab]` in `/etc/gpujobs/site.toml`; where that is another path than the one of step 1, put the same lines there.) Jobs then use your credit only
   with `--spend`. Otherwise, or to have your own renewal day known (`--use-up-days` below), add an entry of your own:

       gpujobs-pool add mycolab --kind colab --env-file ~/.config/colab-pool/env --max-open 1 \
           --renews-day 30 --use-up-days 7 --set 'cheap=["T4", "L4"]' --refuse-none

   | Option | What to say |
   |---|---|
   | `--max-open 1` | how many machines at once. Google gave the account measured here one GPU machine at a time, and refused a second beside it four times (December 2026) |
   | `--renews-day 30` | the day of the month your plan renews; leave it out when you do not know, or have no plan |
   | `--use-up-days 7` | so many days before that day, jobs use what is left as if it cost nothing. Only where unused credit is lost then; leave it out where it stays |
   | `--set 'cheap=["T4", "L4"]'` | the kinds that a job which chooses its machine by itself may use without naming them, once it has waited an hour and with `--spend`. **Without this line no such job ever uses the account** unless it names the kind with `--accel`, or the credit is about to be lost |
   | `--refuse-none` | any code may go there. Else `--refuse-repo TEXT`: code or data whose git remote or path holds that text never goes |

   It tries the account, prints a line for each kind of GPU, shows the entry and asks whether to save it. The other keys, and how to change or remove an entry: "Your own machines".
4. **Look, and switch the guard on:**

       gpujobs-credit mycolab                                   # must print the balance
       gpujobs-credit enable                                    # the guard that gives back a machine no job looks after
       loginctl enable-linger                                   # so that it runs while you are not signed in

The lines of `env_file` are taken as they stand (no `$NAME` in them) and can be seen in the list of processes, so no key goes in
it. When the sign-in runs out, a waiting job goes on waiting and names the command that renews it.

Then send it "A first job on a new machine" (below, after "Your own machines"): it uses a small part of one unit. A job that is to choose its machine by itself leaves `--site` out:
"A job for the best machine that is free".

**Kaggle** gives each account hours for nothing, renewed each week: 30 on a GPU and 20 on a TPU (24 December 2026), and runs on the
processor alone without a limit. The options and the rules above hold, with `--spend` in hours, but a job there is one run that Kaggle
takes whole:

    gpujobs-submit --project myproj --what 'train on two T4' --class resume --resume-ok --name train2 \
        --site kaggle --accel NvidiaTeslaT4 --spend 3 --repo ~/myproj --entry train.py --data data/small \
        --fetch-back runs/train2 --check 'python train.py --dry-run' -- python train.py

- **What goes there:** one private dataset with the code, the data and, for a `resume` job, the results so far, and one private run,
  both named `gj-JOB-N`. Both are deleted when the job has its results. Nothing else in the account is touched.
- **Results come home only when the run has ended**, the log all the time. The command is stopped a little before Kaggle would end the
  run, so what it wrote until then is saved; a `resume` job goes on from there in a new run. All results together may take 20 GB.
  When Kaggle cuts a run off, its files are lost and the log names Kaggle's reason: that counts as a lost machine. A run that somebody
  stops at its page on Kaggle ends the job with exit code 22.
- **A run may wait in Kaggle's own queue.** That uses no hours, none of the job's time and no core here. On 24 December 2026 two GPU runs waited about 4 minutes;
  users report waits of many hours that month. A job sent there by name (`--site`) waits it out; a placed one comes back once after 5 minutes.
- **A paused job's run goes on**, since stopping it would lose all it did; the job finds it when it goes on. **Killing the job deletes
  the run** with everything on it. Kaggle offers no other way to stop one.
- **Results that cannot be copied here** stay at Kaggle, where they cost nothing: the job ends with exit code 24, and the leak guard goes
  on trying for `keep_work_days` and puts them into `DIR.recovered-JOB`.
- **At most 2 GPU runs at once**, those that wait counted. One more makes the job wait and ask again.
- `NvidiaTeslaT4` is a machine with two T4. It leaves the second idle unless the command uses both.
- The kinds of hours are counted apart, so each needs an `[outside.NAME]` table of its own with `kind = "kaggle"`. Without accelerators a
  table offers the GPU. For runs on the processor alone name one accelerator `CPU` with `runs = "cpu"`, and set `spend_required = false`. For
  a TPU name `TpuV5E8` with `runs = "tpu"` and `session_max_h = 9`; no job of these tools has run on one yet (a hand-sent JAX test saw its 8 chips on 25 December 2026, after 30 hours in the queue), and users report 11 to 24 hours
  in its queue.

**Setting up Kaggle**, once per user, with that user's own account, whose phone number Kaggle must have verified (kaggle.com, "Settings") for GPUs and for internet access.
`uv` as for Colab, step 1:

    uv tool install kaggle                                   # Kaggle's own command line; at least 2.2.6
    kaggle auth login                                        # sign in
    gpujobs-pool list                                        # a `kaggle` "each with their own account"? Then leave out the next line, and write `kaggle` for `mykaggle`
    gpujobs-pool add mykaggle --kind kaggle --max-open 2 --refuse-none
    gpujobs-credit mykaggle                                  # must print the hours left
    gpujobs-credit enable                                    # the guard, once per user, as for Colab
    loginctl enable-linger

Then send it "A first job on a new machine". Its hours come back every week, so they count as costing nothing: `resume` jobs that choose their machine by themselves use them without `cheap` and without `--spend`.
A `restart` job needs a `--spend` below 12, since Kaggle ends a run after 12 hours and such a job would start from nothing.

**A machine that accepts no logins** (`kind = "pull"`), such as a laptop whose firewall lets nobody in, fetches its jobs itself. A small
program on it, its worker, calls this machine over ssh every half minute (every 10 s while it has a job), takes one job at a time, and
sends the log and the results back.

First, that machine must be able to log in *here* without a question. On this machine, once: `sudo apt-get install -y openssh-server`. On the other one, in its terminal, with
`ME@HOST` your account and this machine's name or address as seen from there (at home its address in the home network; from elsewhere it needs a private network
such as Tailscale):

    ls ~/.ssh/id_ed25519 || ssh-keygen -t ed25519 -f ~/.ssh/id_ed25519
    ssh-copy-id ME@HOST
    ssh ME@HOST true                                         # must end without asking for a password

Then one command, typed on that machine too, adds it:

    ssh HOST gpujobs-pool worker | python3 - install --host HOST --name mymac --title "My Mac"

`HOST` is how ssh there reaches this machine, `ME@HOST` as above. The command makes a key that can do nothing here but serve this worker (a `restrict,command=`
line in `~/.ssh/authorized_keys`), adds the machine as that user's own ("Your own machines" below) with its processor, cores and memory,
and starts the worker: under launchd on macOS, under your own systemd on Linux (`loginctl enable-linger` keeps it going while you are
not signed in), by hand elsewhere. It needs Python 3.9 or newer there and no root (on a Mac without Python, `python3` offers to install it). Then, back on the machine that
has these tools, send it "A first job on a new machine", and after that your own work:

    gpujobs-submit --site mymac --accel M2Pro --what 'train on the Mac' --repo ~/myproj --entry train.py \
        --fetch-back results --class resume --resume-ok --no-check 'why' --project myproj -- python train.py

- `gpujobs-pool list --now` names the kind for `--accel` and says whether the machine is ready. The code must support what it has: `mps` on an Apple GPU, `xpu` on an Intel one.
- **A closed lid loses nothing.** The run sleeps with the machine and goes on when it wakes, and its time limit stands still
  meanwhile. (`--spend`, in hours and optional here, counts by the clock on the wall.) After 3 minutes without a call the job here holds itself and looks again every `retry_no_machine_s`, so it keeps no
  core. After a restart of the machine a `resume` job goes on from the results that had come home.
- **On battery** the run stands still and no new one is taken; `--on-battery` at the installation changes that. While a job runs on mains, a
  Mac does not go to sleep by itself. Jobs run under `nice` (`--nice`, 10).
- `python3 ~/.gpujobs/worker.py off` there stops it taking jobs and lets the one at work stand still; `on` undoes that; `status` and
  `uninstall` do what they say. `gpujobs-pool remove mymac` here takes the machine out, with its key.
- Results come here every `sync_every_s`, and into the job's folder at its next look (`retry_no_machine_s`, which `worker install` sets to 10 minutes): files unchanged for a minute, and newer ones no program has open for writing.
- The worker renews itself from the tools installed here.
- A job that leaves the GPU unused for `idle_stop_s` (15 minutes) is stopped, as at the services: code that does not know the GPU would run on the
  processor there without a word. Where the machine does not tell how much a job used its GPU, the job's log says so and nothing is stopped.
- Its processor takes jobs without a GPU: the installation adds a second kind, `cores`, with two fifths of its cores and memory. Edit both in the machine's table
  (`~/.config/gpujobs/machines/NAME.toml`), or delete the kind to lend the GPU alone. It takes one job at a time, whichever kind it is.

#### The packages a job needs there

On another machine, a repository with a `uv.lock` gets that whole environment built in the job's folder, and the command and `--check` run with its Python.
Nothing installed there is used, nor its user's settings of `uv`. It takes about a minute the first time (74 s for 6.7 GB at a Colab T4), then seconds; at most `[tuning] environment_timeout_s` (600).

- Extras and groups holding a package the code imports are added. Of PyTorch extras (indexes ending `cu132`, `cu126`, `xpu`, `cpu`) the fitting one is taken: on NVIDIA
  the newest CUDA build of the driver's major version or older, on an Intel GPU `xpu`, else `cpu`.
- A machine for which a package has no build is left out, and the package named. So is one the code imports, installed here but not locked (`uv add NAME`).
- Without `uv.lock`, standard-library code runs with the machine's `python3`; other code is refused there (`uv lock`).
- PyTorch may need a C compiler while it runs, compiled or not (2.14 gives some ordinary operations to Triton). A Linux machine with none gets `gcc` (1 GB in `~/.cache`,
  seconds, once), which `CC` and `CXX` then name in that environment; those the job names itself stay.
- `--setup` or `--remote-python` switches this off. For the machine's own packages: `--remote-python python3` with `--site`, `NAME=python3` without.

#### How many files a job may have open

A job's soft limit on open files goes up to the machine's hard one (`ulimit -Hn`), to 524288 at most, before it starts: here and on every other machine, `--check` included.
Many systems start a program with 1024 and macOS with 256; PyTorch keeps a file open for each tensor that crosses between processes, and fails there with
"Too many open files" or "received 0 items of ancdata". A job here says so in its log when its limit was raised.

### The Machines page

The jobs page lists every machine the signed-in person may use: those of this slurm, the other slurm sites and their accounts at a
service. A machine is one line, under the heading that says whether a job could start there now (available, in use, not available,
opens when a job asks), the fastest first; pressing the line opens the rest. A service with several kinds of machine is one line that
opens into them, open from the start in a wide window. What the owner adds to a machine's title in brackets is shown when its line is
opened. For each machine the page tells whether it is free, who holds its GPUs (our jobs by name, others only counted), its GPU, cores and
memory, its speed, who may use it, the day it goes away (`ends`) and the command that sends a job there; for an account also what
is left, which queued and running jobs use its credit, with what each has used and why it is there, how long what is left lasts at the rate of the last `credit_rate_days`, what each kind of machine costs an hour and how long the credit that is not promised to queued jobs would last, and the day it renews: as the service says, else from
`renews_day` in its table, which `gpujobs-pool add` asks for; "not known" when neither says, with the day the balance last went up; and the day what is left is lost (`lapses_on`), where that is told. The last rise comes from
`~/.local/state/gpujobs/outside/NAME/balances.jsonl`, where the guard's timer writes the balance of an account that has been
used once an hour: a rise is a renewal or a purchase, a fall with no machine open is credit that lapsed. A
machine that is not open to somebody is not shown to them: the `users` of its table count, and `part_time_group` for a part-time
machine. `gpujobs-pool list` and `gpujobs-credit` print the same figures.

- "Free" is what no job has reserved, as slurm counts it. A GPU whose shards are out, or that a program outside slurm uses, is not free.
- The page never waits for another machine or a service. It shows the last answer with its time and starts a new asking in the
  background: every `sites_every_s` for a site, `credit_every_s` for an account, and only while somebody looks. Without an
  answer the last known figures stay, in grey, with their age and what to do.
- Speeds are those of the Specifications page, the first machine of this slurm that was timed counting as 1. A GPU that was not
  timed says so.

### The Specifications page

What each machine of the Machines page is made of (cores and their clock, memory, GPU) and how fast it is: one line a machine, ranked by
the measure chosen at the top (large networks, small networks, without a GPU, GPU memory), with the parts, times, versions and kinds of core behind a press on the line. Nobody types any of it. The facts are read from the machine: in the call that reads another
slurm's queue, every `facts_every_s`, and by the measuring job elsewhere. The speeds come from that job, `slurm/measure.py`, which
takes about a minute, holds one GPU and 8 cores, and reports the best of 5 rounds of each figure:

- a training step of 240 small networks (2 layers of 64 nodes, 256 rows each) and of 12 large ones (4 layers of 512 nodes, 4,096 rows
  each), each set trained together on the GPU, in PyTorch, float32, not compiled;
- the small set shared out over 8 processor cores (fewer where a job gets fewer, and the page says so), and one core of each kind alone;
- what the GPU, and the cores, read and write in memory a second.

A machine is timed when it has no figures, and again when its GPU, its GPU driver or its PyTorch is no longer the one that was
timed: by `install.py apply`, by `gpujobs-pool add`, and when somebody who may do it looks at the page. The job waits in line like any
other, at the normal level. A machine with the same GPU and processor as one that was timed shows those figures and says whose they are.
A machine that costs credit is timed only when asked: `gpujobs-pool measure NAME --accel KIND`, for at most a quarter of an hour of that
kind's price. A job that ended without a result is not sent again by itself; the page names the command. For a part-time machine a new
driver or PyTorch is not noticed by itself: `gpujobs-pool measure NAME`.

The job needs a Python with PyTorch on the machine: `torch_python` in its table, else its `python3`. `gpujobs-pool add` looks for one in
the usual places. Without one the page shows what the machine is made of and the speed of its memory, and says what is missing. Results are kept in
`/var/lib/gpujobs/measured/` for the machines of the site file, where only admins may write, and in `~/.local/state/gpujobs/measured/`
for one of your own. Only an admin can time a machine of the site file, since everybody reads the result.

Beside our own figures the page shows what others have published of a GPU: the maker's maximum memory speed, and the text a second that
Llama 2 7B writes in llama.cpp. They stand in `slurm/published.toml`, by the GPU's name and each with its source; a GPU that is not
there shows nothing.

`submit.py --node NAME` keeps a job to one machine of this slurm; the timing uses it.

### Your own machines (`gpujobs-pool`)

Any user can add a machine or an account of their own, without root and without a restart: another slurm they reach over ssh,
their own Colab or Kaggle account, or a machine that accepts no logins and fetches its jobs (it adds itself, see above). It serves their jobs only.

    gpujobs-pool list                     # every machine you may use, how busy it is, and whose entry it is; --now reads afresh
    gpujobs-pool add lab --kind slurm --host lab-login --shared-account no   # with --project ~/myproj it takes jobs of that project only
    gpujobs-pool add mycolab --kind colab --env-file ~/.config/colab-pool/env --max-open 1 --set 'cheap=["T4", "L4"]' --refuse-none   # first "Setting up Colab"
    gpujobs-pool add mykaggle --kind kaggle --max-open 2 --refuse-none   # first "Setting up Kaggle"
    gpujobs-pool add hpc --kind cluster --host hpc-login --root /scratch/proj/me/gpujobs --account proj --refuse-none   # a slurm somebody else runs
    gpujobs-pool test lab                 # is everything there that a job needs?
    gpujobs-pool measure lab              # time it again for the Specifications page; `add` does it once by itself
    gpujobs-pool remove lab               # no new job from now on; it goes once its last job has ended

`add` builds the table the site file would hold, checks it in the same way, tries the machine and shows both before it saves. On
a terminal it asks for what is missing; a script gives every option and `--yes`. The common keys have options (`gpujobs-pool add
--help`); `--set KEY=VALUE` gives any other, the value as TOML writes it. The entry is a file of yours,
`~/.config/gpujobs/machines/NAME.toml`, and may be edited; one that somebody else owns or may write is not read. While a file
cannot be read, jobs already sent there wait, and the leak guard names the machines it cannot judge. Do not put another account in
a file while a job or a machine of the first one is there: nobody would look after that machine any more. Add a second entry instead.

**Another slurm** (`--kind slurm`) must have these tools, and you a login there that needs no question (`ssh -o BatchMode=yes HOST true`) and may submit there (`user add`,
section 3, step 6).

Where the tools were installed without admin rights (section 10), **only the one account that runs that slurm can submit**: `--host` must log in as that account, and a login of your own
on the same machine cannot send jobs. Ask whoever installed it to let your ssh key in to that account. Its commands are on no path either, so ask also for three things and say
them here: the shell file of the installation, its Python (3.12 or newer) and its checkout, the last two by their full paths:

    gpujobs-pool add lab --kind slurm --host lab-login --shared-account yes --my-folder /scratch/me --setup 'source ~/.bashrc.d/slurm.sh' \
        --submit-command '~/.local/bin/python3.12 ~/preflight/slurm/submit.py' --status-command '~/.local/bin/python3.12 ~/preflight/slurm/status.py'

`--shared-account yes` is for a login that several people use, as that one is: only the jobs you sent, and those that run in your folders there (`--my-folder`), are then shown as yours.

`remove` keeps the file while something needs it: a job there, a machine that may be open, or results still to come home. It
then goes by itself: the timers of the leak guard and the fetch-back look, and so does every `gpujobs-pool` command. `--stop`
cancels the jobs you sent there, after showing them. `--forget` drops the entry at once and names what is given up, for a site
that is gone for good; it is refused while a machine that costs credit may be open. The use so far stays in the account book. A
machine of the site file is an admin's to change.

### A first job on a new machine

The same small job for every kind of machine: it writes down which computer it ran on, and that file comes home. It needs no packages and is over in seconds, once it has started. Type it
on the machine that has these tools, not on the one that is to do the work.

    mkdir -p ~/hello/out && cd ~/hello && git init -q
    printf '%s\n' 'import pathlib, platform, shutil' 'pathlib.Path("out").mkdir(exist_ok=True)' \
        'gpu = "an NVIDIA GPU" if shutil.which("nvidia-smi") else "no NVIDIA GPU"' \
        'pathlib.Path("out/where.txt").write_text(f"{platform.node()}, {platform.machine()}, {gpu}\n")' > hello.py
    gpujobs-submit --project hello --what 'a first job' --class restart --name hello  WHERE  \
        --repo ~/hello --entry hello.py --fetch-back out --no-check 'a first try' -- python3 hello.py

In place of `WHERE`, with the name that `gpujobs-pool list` shows for the machine:

| The machine | `WHERE` | Wait for it, `JOB` being the number that is printed last |
|---|---|---|
| Colab | `--site mycolab --accel T4 --spend 1` | `gpujobs-wait JOB` |
| Kaggle | `--site mykaggle --accel NvidiaTeslaT4 --spend 1` | `gpujobs-wait JOB` |
| a laptop that fetches its jobs | `--site mymac --accel KIND` (the list names the kind, `M2Pro` for one) | `gpujobs-wait JOB` |
| somebody else's cluster | `--site hpc --accel KIND`, and `--spend 1` where you gave a budget | `gpujobs-wait JOB` |
| another slurm that has these tools | `--site lab --gpu --mem 4G` | `gpujobs-fetch-back wait JOB` (the number is that slurm's) |
| whichever is best and free | `--gpu --mem 4G --spend 1` | `gpujobs-wait JOB` |

Then `cat ~/hello/out/where.txt`. Where Colab is your only machine with a GPU, the last row waits an hour before it uses the credit; `--paid now --paid-why 'a first try'` starts it at once. With `--dry-run` before the `--` it shows what would be done and queues nothing.

For your own work, packages come from its `uv.lock`, and code for an Apple or Intel GPU must choose that device itself.

### Lending a machine or an account

Let somebody else with an account on this machine use your Colab account or your part-time machine, within limits you set:

    gpujobs-pool lend mycolab --to alice --credit 20/month --at-once 1 --until 2027-03-31
    gpujobs-pool who                          # what is lent, by you and to you, the limits, what is used and what is left
    gpujobs-pool take-back mycolab --from alice    # nothing new from this moment; what runs may finish
    gpujobs-pool take-back mycolab --from alice --stop    # also closes their open machines now; what is on those is lost

| Limit | Meaning |
|---|---|
| `--credit N`, `N/week`, `N/month` | the most credit, in the account's own unit: in all, from Monday, or from the 1st |
| `--hours N`, `N/week`, `N/month` | the most hours of machine time |
| `--at-once N` | machines or jobs at the same time |
| `--until DATE` | the last day |
| `--project P` | only jobs of this project, by its name (repeatable) |

`lend` again changes the limits; what was used stays counted. They then send a job with `--site mycolab@bob` (`bob` lent it).

| What | Can it be lent |
|---|---|
| a Colab account | yes. Their jobs open machines on your account, through a service that runs as you (`lending.py`). Your sign-in never leaves you: they get a way into the one machine opened for their job, and none into the others. The service judges every opening again: the loan, the job, the places and the credit left. Every request is a line in your journal: `journalctl --user -u 'gpujobs-lend@*'` |
| a part-time machine | yes, by its owner, or by an admin where it has none. Slurm keeps who may run there (`part_time_group`) and sees a change within 10 minutes; they need an account there with the same user id. The limits are kept by `gpujobs-submit` |
| a full machine | it is open to everybody with an account at this slurm: section 6 |
| a Kaggle account | no. A run there holds a token of the account: the other person's code could read your private data with it and start runs in your name |
| a machine that fetches its jobs | no. A job there runs as you, on your own computer |
| another slurm | no. They go there with their own login; `lend` prints the `gpujobs-pool add` line for them |

What somebody lends you is an offer until you use it: `gpujobs-pool list` shows it, and no job goes there by itself before you have named it once in a
`--site`. What an admin lends is in your pool at once. Whoever lends you an account can read what your jobs send there.
Your own jobs go first: a borrower's job waits while yours wait for a place. The leak guard gives back a borrower's machine
that no job of theirs looks after for half an hour, and one that has used its part. `gpujobs-pool remove` ends the loans of that machine first.

**Through another pool.** Somebody whose own pool has this one as `[remote.NAME]` sees below it, in their `gpujobs-pool list`, the accounts they may use here, and
sends a job on with `--site NAME/mycolab@bob` and the options of an outside machine (`--accel`, `--spend`, `--fetch-back`). It is checked here again, as their user here.

**Admins** see on the Machines page the name, the kind and the owner of the machines people have added for themselves, nothing else of them.

## 8. Operations and caveats

- **`render` and `check` need root once portal secrets exist.** They read the portal's root-only files (client
  secret, bind password, users file, cookie passphrase), and `check` also reads `slurmdbd.conf` (0600, owned by
  `slurm`). Without root, `check` of an installed system stops with "run the check with sudo" (exit status 2).
  With the portal in `install` mode, both commands also print one warning that the files needing the portal's
  secrets (`/etc/ood/config/ood_portal.yml`) are left out, so the output is incomplete. Run both with `sudo` for a
  site with the portal on.
- **`ondemand-dex` package upgrades and Apache reloads keep `dex-local` sign-in working.** Open OnDemand's
  `ondemand` package runs `update_ood_portal --rpm` (without `--insecure`) on every Apache start and reload, and
  `ondemand-dex.postinst` runs the same on package upgrade, which would otherwise turn off Dex's local password
  database; upstream `ondemand-dex.service` also orders itself `After=multi-user.target` with no `Restart=` policy.
  Our `/etc/systemd/system/ondemand-dex.service` override and `/etc/systemd/system/apache2.service.d/zz-gpujobs-dex.conf`
  drop-in remove the late-boot wait, add `Restart=on-failure`, couple Apache to Dex, and pass `--insecure` for
  `dex-local` so `/etc/ood/dex/config.yaml` is preserved and self-repaired before Dex starts.
- **Dex listens on this machine only.** The unit override also pins its metrics port, which Open OnDemand puts on every
  address, to loopback. With GitHub sign-in Dex must reach the public internet, so its `allow_from` filter becomes one
  that closes private networks in both directions, except this machine's name servers and a `github_host` on them.
- **The GitHub button is an edit of Open OnDemand's own `password.html`**, made on a copy under `/run/gpujobs-dex` at each
  Dex start. If an upgrade rewrites that page the button can disappear; passwords go on working. The container test's
  `github` stage shows it (tests/integration).
- **A self-signed certificate turns off strict transport security.** With `tls_cert` and `tls_key` empty the
  rendered `ood_portal.yml` sets `security_strict_transport: false`; with your own certificate it is `true`.
  Browsers warn about a self-signed certificate; give the portal a real one for regular use.
- **Grafana over plain HTTP does not show inside the HTTPS portal.** When `metrics.grafana_url` is empty the
  portal's cluster file points at `http://SERVER_NAME:grafana_port`, and a browser blocks that as mixed content
  inside the HTTPS portal. Set `metrics.grafana_url` to an HTTPS address of a Grafana that serves TLS (for
  example behind a TLS proxy) for the embedded panels to work.
- **Shared folders keep predictable names.** Scripts are `scripts/NAME-STAMP.sbatch` and logs `logs/NAME-STAMP.log`.
  A batch script is always a file the submitter creates: when the name is taken (the same name twice in one second,
  or a file or link someone left), it becomes `NAME-STAMP-2.sbatch`, `-3`, and so on, and is never written into or
  through. `apply` refuses, and `check` reports, a kernel with `fs.protected_regular`, `fs.protected_symlinks` or
  `fs.protected_hardlinks` at 0: those settings stop a log, record or request left under someone else's name from
  being written through (Ubuntu turns all three on).
- **A job's docker containers** are counted with it, signalled with it and removed when it ends: see "A job's docker
  containers" below.
- **Reboot recovery.** The agent's boot step runs once per boot (it compares `agent/boot_id` with the kernel's
  boot id): 30 seconds after `slurmctld` started, it runs `scontrol update nodename=N state=undrain` for every
  node that was not drained on purpose, so slurm registers the nodes again and purges the jobs they lost
  (otherwise that takes about 32 minutes). Jobs the agent saw held keep their place: when one is released at
  a lower priority, the recorded priority is put back, once (an admin who releases a job and lowers its priority
  at once must lower it again after the agent's next look). Separately, `slurm.conf` sets `ReturnToService=1`, so a
  node that went DOWN after an unexpected reboot stays DOWN until a person runs `gpujobs-resume --node`, so a
  job that wedged the machine is not restarted into the same wedge.
- **Where state lives.** `state_dir` (default `/var/lib/gpujobs`), root-owned, mode 0755. Inside:

  | Directory | Mode | Owner | Holds |
  |---|---|---|---|
  | `jobs/` | 1777 | root | one sidecar record per job |
  | `events/` | 1777 | root | pause, resume, kill and failure events, one file each (0644) |
  | `footprints/` | 1777 | root | measured memory use per run |
  | `metrics/` | 0755 | the slurm user | node-exporter textfiles for running jobs, written by the agent alone |
  | `logs/` | 1777 | root | each job's log, when `submit` is not given `--log` |
  | `scripts/` | 1777 | root | each job's batch script |
  | `manifests/` | 1777 | root | the DGX gate's code manifest per job (the directory is always created; used only with `dgx_gate`) |
  | `requests/` | 1777 | the slurm user | requests to the agent: what an admin asks (the agent ignores a non-admin's), and what ends each pause (`pause-*`, its job owner's or an admin's) |
  | `agent/` | 0755 | the slurm user | the agent's heartbeat and what it has learnt |
  | `keeper/` | 0755 | `keeper_user` | the lease keeper's state and heartbeat (only with `[lease]`) |

  The sticky bit (the leading 1) lets everyone write but lets only a file's owner delete it.
- **Changing the site file** means running `apply` again; the services read the copy in `/etc/gpujobs/`.

- **Without a site file** (none at `/etc/gpujobs/site.toml`, or `$GPUJOBS_SITE` naming a missing or broken one) the
  tools refuse, naming the file and what is wrong with it; there is no built-in fallback. `$SLURM_GPU_STATE_DIR`
  and `$GPU_LEASE_DIR` override the site file's two directories (the unit tests use them).

### Memory on unified-memory nodes

On a node whose GPU shares the host's memory (`unified_memory = true`), a job's card memory comes out of the same pool
as everything else, but slurm's memory limit counts only the host side: a job can pass its ask with card memory and
starve the machine. Three pieces keep the machine responsive:

- **A measured reserve.** `jobs_memory_gb` holds back the memory the machine needs outside its jobs (slurm's
  `MemSpecLimit`). Measure it with `status.py --reserve` (see the `[[nodes]]` table); a typed guess errs one way or
  the other.
- **The torch cap** (`hostguard = true`). The first time a process of a GPU job uses the card, torch is capped at the
  memory the host can spare then, less 12 GiB for the host. A larger request fails at once with torch's own
  out-of-memory error, before it reaches the driver. This is the piece that stops a single huge request: on 2026-12-23
  one call needed about 281 GB, the driver emptied the host in under 30 s and stopped answering, and by then no guard
  that reacts could save the machine. The wrapper puts `hostguard/` on the job's `PYTHONPATH`, whatever virtualenv the
  job uses. Not covered:
  - programs that do not use torch, and plain `sbatch` jobs, which have no wrapper: they have only the memory guard;
  - a command that sets a `PYTHONPATH` of its own, or runs Python with `-I` or `-E`, in a virtualenv without
    `hostguard.pth`. `hostguard/install_pth.py VENV` writes that file; a recreated virtualenv needs it again;
  - a job's docker containers: the memory guard does not count them either (see "A job's docker containers").
- **The memory guard.** It runs in the agent and watches the agent's own node; the installer refuses a unified-memory
  site with a GPU node elsewhere, which it could not watch. Every second it reads the node's free memory. Below the
  node's close level (the health check's: `close_below_gb`, 16 GB on a full node by default, or the node's `Extra`)
  it stops the running job furthest over its ask, counting the memory its cgroup holds (page cache left out, shared
  memory counted) plus the card memory of its own processes, if that is at least 1 GB over. One job at a time: the
  next waits 10 s for the memory to come back. When `nvidia-smi` does not answer within 1 s (a driver short of memory
  stops answering), the one GPU job is charged with what the driver took since the last good reading, which is memory
  in use that `/proc/meminfo` puts under no heading, and the notice says "about". When no job is over its ask it does
  nothing, and the health check and earlyoom act as before. Every decision is in the agent's log
  (`journalctl -u gpujobs-agent | grep "memory guard"`).
- **How a stop ends a job.** The guard writes a stop request for that run in the agent's own folder. The job's
  wrapper (every job `submit.py` and `urgent.py` make) acknowledges it in the job's record and kills the command: a
  `resume` job is requeued from its checkpoint, any other job fails, exit status 5, as for an earlyoom kill. A job
  with no wrapper (plain `sbatch`), or one whose wrapper has not acknowledged within 2 s, gets `scancel --signal=KILL`;
  so does one still running 15 s after acknowledging. Each outcome is a `memory_stop` event on the job, shown on the
  job's page and by `gpujobs-wait`, and sent through `notify_command`.
- **The next run.** After a stop, `submit.py --mem auto` asks for at least what the stopped run used (memory plus
  card) plus 10 percent. No job's size is changed for it.
- **Unchanged:** sites whose GPUs have their own memory, earlyoom's settings, and the health check's push-back of
  `resume` jobs. A job's container (Docker) runs outside its cgroup and is not counted for a stop.

### A job's docker containers

A container started from a job with the label `slurm-job=$SLURM_JOB_ID` (for example `docker run --label
slurm-job=$SLURM_JOB_ID ...`) belongs to that job's current run. The Docker daemon, not the job, owns the container, so
its processes are outside the job's cgroup and slurm's own kill never reaches them; the label is how this layer finds
them. The key `slurm-job` is reserved for this use on a site that installs this layer: the end-of-job script removes,
as root, every container carrying it with the number of a job that ended. A container belongs to a run when its label
is the job's id and it was made at or after that run started, so one left by an earlier run of the same id (after a
requeue) is never counted as the new run's.

- **Counted.** The wrapper adds the memory of the run's containers (their own cgroups) to the job's memory peak, and
  their processes' card memory to its GPU memory, so `--mem auto` and the end-of-run report include them: `[job] used:
  memory peak 4.2 GB (containers 3.7 GB) of 8.6 GB asked`. The jobs page counts them too, and the memory each node
  records as used outside its jobs (`status.py --reserve`) leaves them out, since the job's ask already covers them.
  A container that lives less than one sample (5 s) can be missed.
- **Excused while the job runs.** The audit (`status.py`, `urgent.py`, a shard job's card check) does not list GPU
  work in such a container while its job runs on this node holding a GPU or shards. Otherwise it is listed with the
  reason (`container of job 7, which is not running`). A container of a CPU job using the GPU is listed: that is GPU
  work slurm did not give out. On a node with several GPUs nothing is excused, because Docker is not held to the GPU
  slurm gave the job and which card the container uses is not checked.
- **Signalled.** When slurm ends the job (its end, a pre-emption, a requeue, `scancel`), the wrapper passes slurm's
  SIGTERM to the run's running containers (`[job] passed SIGTERM to container ID`), writes the leg's records, and then
  waits while they still run (`[job] waiting for container ID to stop`, then `[job] container ID stopped`). A detached
  container (`docker run -d`) thus gets the job's KillWait (120 s) to save its work. Its main process must handle
  SIGTERM: a shell running as a container's first process ignores it unless it sets a handler (`trap 'exit 0' TERM`,
  or `docker run --init`). The wait follows any SIGTERM, so a `scancel --signal=TERM` that ends your command but not the
  job leaves the job waiting until its containers stop (stop them, or `scancel` the job). Docker is asked once before
  the command starts and then at each sample; if it does not answer, the run says so once in its log and asks it no
  more, so a hung daemon cannot slow the memory guard's stop.
- **Removed when the job ends.** Slurm's end-of-job script (`Epilog=gpujobs_containers.sh`, the first `Epilog=`
  line, run by slurmd as root on every node of the job) runs `docker rm -f` on every container labelled with the job,
  whatever its state, when the job's allocation is released, so the card is free when the next job (an urgent one
  after a pre-emption, say) starts. It has no path in `slurm.conf`, so slurm sends it to configless (part-time) nodes
  too, at slurmd start and at every `scontrol reconfigure`. It always exits 0 (a failing end-of-job script would
  drain the node), gives docker at most 10 s to list and 30 s to remove, and logs every decision: `journalctl -t
  gpujobs-job-containers`.
- **Reopen and bar counts.** `[health_check]` `reopen_after` (default 3) is how many passing checks in a row reopen a node the check closed, and `pushes_before_exclude` (default 2) how many times a job is pushed off a node before it is barred from it (when its partition has another node); both are rendered into each node's `node_check.json`.
- **Swept, and visible.** On a site with `[health_check]`, the health check (root, every node, every `interval_s`, 30 s by default) writes the
  map `/run/gpujobs/containers.json` of the node's labelled containers, which the agent and users outside the
  `docker` group read in place of docker, and removes a container whose job is in no unfinished job and that is more
  than 2 minutes old: what the end-of-job script missed (docker did not answer, a container with a restart policy
  after a reboot, one made after the script listed). Its log line says what it removed and what it kept.
  `status.py` lists every labelled container that no current run on this node owns, so one listed for minutes is one
  neither could remove.
- **Not covered.** A suspended job's containers keep running (only `cpu` jobs are suspended, for a service's stand-in);
  a container without the label, or with another job's number, is not the job's; the memory guard of unified-memory
  nodes does not count containers for a stop (a label is set by the job's user and could be forged); a site without
  `[health_check]` has no sweep and no map, so there readers outside the `docker` group (the agent included) see no
  containers, and only the end-of-job script removes them. Membership of the `docker` group amounts to root on the
  host: give it only to people you would give root.
- **Rootless Podman** is slurm's own route for containers inside a job (slurm's Containers Guide, "Integration with
  Podman using Slurm cgroup"): with `cgroupns = "host"` and `cgroup_manager = "cgroupfs"` the container's processes
  stay in the job's cgroup, so slurm counts, limits, signals and kills them like any other process of the job, and
  none of the above is needed. It is not yet checked on this layer's sites with a GPU.

### Part-time machines

A part-time machine is somebody's own computer (a laptop, a workstation) that lends its spare capacity to the
cluster as an extra compute node. List it in the site file as a `[[nodes]]` entry with `part_time = true` and an
`address` (section 4); it never runs the controller, the database or the web page.

**Read this before joining a machine.** The cluster knows who is who through one shared secret, the munge key. A
machine that holds the key can claim to be any user of the whole cluster, the admins included, and the controller can
run jobs on the machine as any cluster user. So root on a part-time machine has the cluster's power over everyone,
and the cluster's admins have root-like reach into that machine. Join only a machine whose root you trust the cluster
with, and if you are a colleague asked to join a shared site, know that joining gives whoever is root on your
machine cluster-wide power. For that reason `apply --part-time` does nothing until you pass `--i-accept-cluster-trust`.

The site file must have a `[slurm]` table: a part-time machine always runs the pinned slurm build, never the
distribution's. The user ids of every cluster user must be the same on the machine and on the controller (jobs run
as that uid), so check this first, or the controller refuses in step 2.

1. On the part-time machine, as root, with the controller's `slurm` ids (`getent passwd slurm` there) and address:

       sudo install.py apply --part-time NODE --controller CONTROLLER_ADDRESS \
           --slurm-uid UID --slurm-gid GID --i-accept-cluster-trust

   This creates `slurm` with the controller's ids (and stops if a different `slurm` already exists), installs `munge`
   and the pinned slurm build, installs the tools (`/opt/gpujobs`, with the health check), adds `--conf-server` to the
   package's own `slurmd` service so the machine takes its settings from the controller, opens port 6818 to the
   controller's address only when firewalld is running, and enables `munge` and `slurmd`. It also writes the site file
   to `/etc/gpujobs/site.toml` and makes the state directories (a job's wrapper there reads the one and writes its
   records into the other), gives `slurm` a home (`/var/lib/slurm`, with `.ssh`) and the login shell `/bin/sh` (sshd runs
   a key's forced command through the shell, and `nologin` would refuse it), and installs `rsync` (`rrsync` to
   `/usr/local/bin` when the distribution ships it only as documentation).
2. On the controller, as root, run by an admin through `sudo`:

       sudo install.py part-time add NODE

   This compares the uid of every cluster user (accounting users, the admin group, `slurm`) here and on the machine
   over ssh, and refuses with every difference listed. When they match it copies the munge key over ssh (never
   printed) and restarts munge and slurmd there. It uses your own ssh login, so you need an ssh login and `sudo` on
   the machine. Unless the site file says `shared_state = true`, it also makes an ssh key for `slurm` on the controller
   (`STATE_DIR/agent/ssh/id_ed25519`) and lets it into the machine's `slurm` account for one thing only: a read-only
   `rrsync` of the state directory.
3. Add the node to the controller's site file if it is not there, and `sudo install.py apply` on the controller.

**A hybrid CPU (Intel Core Ultra and similar).** Slurm cannot describe performance cores of two threads beside efficiency cores of one: `slurmd -C`
on such a laptop says `CPUs=22 ... CoresPerSocket=16 ThreadsPerCore=1` (and, built with hwloc, only 12 CPUs, so the controller drains the node "Low CPUs").
Build without hwloc (the rpm build does), give the node `cores_per_socket` as `slurmd -C` prints it, and measure what `keep_cpus` names: slurm's CpuSpecList is
in its own abstract ids, in an order that is not the operating system's. Reserve each id alone (`CpuSpecList=k` on a copy of the node's conf, `slurmd -D -v`)
and read the log's "Reserved machine CPU IDs"; then run a job given all its CPUs and check `cpuset.cpus.effective` is the cores you meant to lend.

**Fast and slow cores.** On a host whose cores differ (Arm big.LITTLE, Intel performance and efficiency cores) the same job runs several times
slower on some cores: measured on an Arm host, one thread of a small torch fit took 6 to 8 s on a 3.9 GHz Cortex-X925 core and 27 to 43 s on a
2.8 GHz Cortex-A725 core. Slurm hands out the lowest free cores and cannot be told to prefer a kind by a request alone: a node feature belongs to the whole node, and a
counted resource tied to sockets did not keep a request on the right cores in slurm 26.05.5 (`design notes`,
section 10); binding the GPU to a socket of fast cores does (below). The tools also report the fact. `python3 slurm/cores.py` prints the cores of each top speed (from cpufreq's
`cpuinfo_max_freq`, which separates the kinds; `cpu_capacity` does not), `slurm/install/detect.py` puts the same lines in its draft site file, and
on such a host every run's record (`jobs/<id>.json`, in each leg) has `cores`: the cores that leg was allowed and how many ran at each top speed, e.g.
`{"cpus": "0-3,8-11", "cores_by_max_mhz": {"2808": 6, "3900": 2}}`. A host whose cores are alike records nothing.

**A GPU job holds a fast core.** A GPU job's host threads (launching kernels, feeding data) decide how busy the card is. Measured 2026-11-04 on
this host (10 slow, 10 fast cores): an LSTM job on 4 slow cores kept the GPU about 45% busy; the same job on 12 cores (two of them fast) kept it 86
to 92% busy. Two ways to make sure of it, chosen by the site file:

- **With `fast_cpus` on the GPU node (D46, the proper way).** Slurm takes a node's core layout from hwloc, and hwloc can read it from a file. The
  installer writes `/etc/slurm/core_kinds.xml`, one package per core kind (slow first when the slow kind holds CPU 0), and a slurmd drop-in
  (`slurmd.service.d/20-core-kinds.conf`) that points slurmd there (`HWLOC_XMLFILE`). Slurm then sees two real sockets, the node line says
  `SocketsPerBoard=2`, and `gres.conf` binds the GPU and its shards to the fast socket (`Cores=`, slurm's own GPU-to-socket affinity), with
  `AutoDetect=off` (NVML's detection fails under a layout file; every GPU is listed by hand anyway). A GPU or shard job whose cores fit in the
  fast socket is submitted with `--ntasks=1 --gres-flags=enforce-binding`: it gets exactly its cores, all fast, and waits for them (or pre-empts
  a `cpu_fill` job holding them) rather than run on slow ones. `--ntasks=1` matters: without it slurm 26.05.5 gave a 2-core job the whole socket.
  A GPU job asking more cores than the fast socket has is not bound strictly; slurm gives it the fast cores first. Nor is a shard job when
  the cores held for the card (which the copies sharing it hold together) exceed the fast ones: bound one by one, the last copy would wait.
  CPU jobs, placed lowest core first, fill the slow socket first. A bound GPU job can still wait for a `cpu` or `service` job that started
  on fast cores while the slow ones were full, since slurm never pre-empts those: accepted, as such `cpu` jobs ran 3.6 minutes at the
  median and 36 at the 90th percentile (14 days, this box), while a GPU job left on slow cores is slow for its whole run. `--cpus` is used
  as given, and a named GPU job is offered its cores from its own runs (`cpus_from_history`), from the wrapper's report of each run,
  which times the command alone: slurm's elapsed time also holds the wait for the card. The installer refuses `fast_cpus` that are not
  all faster than the node's other cores, that are set on another machine's node, or with a slurmd built without hwloc (which ignores
  the layout file); `install.py check` exits 1 on any refusal. The layout file carries no comment: hwloc's own reader, used where
  libhwloc-plugins is not installed, refuses one, and slurmd then stops. Turning `fast_cpus` on or off renumbers slurm's cores under running jobs, so apply it with no job running on the node
  (the installer's apply refuses otherwise). `slurmd -C` run by hand still prints the real one-socket layout: only the slurmd service reads the file.

  **Fill jobs on the fast cores (`fill_fast_cores`).** Without it CPU jobs take the slow cores first even when the card is idle and the fast
  ones sit free. With it, a `cpu_fill` job asks for slurm's stock `nic` resource (`--gres=nic:1`), which `gres.conf` binds to the fast
  socket through placeholder device files (`/dev/gpujobs_fill<N>`, one per slot: a character major the kernel keeps for local use that no
  driver here holds, mode 0600, made at boot by `/etc/tmpfiles.d/gpujobs-fill.conf`; slurm binds a resource to cores only when it has
  device files, and checks no more of them than that they exist). The binding is soft: a fill job gets fast cores while enough are free and
  slow ones when not, and never waits for them (container proof, slurm 26.05.6). Slots: one per core per job level (60 here). A job the
  pause rule suspends keeps its slot (slurm suspends cores only), so the slots cover every core paused once at each lower level; deeper
  stacking would make a fill job wait for a slot, never lose work. (`no_consume` did not lift the count for this resource: tried, a second
  fill job waited.) A GPU job bound to the
  fast cores takes them back by requeueing only the fill jobs on them (`PreemptParameters=reorder_count`, rendered as the cores jobs can
  hold, so slurm keeps trimming its list of victims until no needless one is left; with slurm's default of 1 it also requeued jobs on slow
  cores). Not asked for: `cpu` (restart) jobs, which slurm can never move, so they keep slow cores first and stay out of a GPU job's way;
  and fill jobs also offered the part-time machines (`cpu_fill,part_time`, 10 of 240 fill jobs here in the 14 days to 17 Dec 2026), as
  those machines do not carry the resource (gres.conf(5): a resource with device files must have them on every node that declares it).
  Only on a site of one full node with `fast_cpus`. Slurm's accounting never sees the resource, and the tools ignore it. Its plugin
  (slurm's `gres_nic.c`) may set `SLURM_JOB_NICS` and `OMPI_MCA_btl_openib_if_include=mlx4_0` in a fill job's environment; the latter
  names an InfiniBand device that does not exist, which matters only to a job using Open MPI's openib transport. **Turning it on** with jobs running: install the rendered
  `gres.conf`, `slurm.conf` and tmpfiles file, run `systemd-tmpfiles --create --boot /etc/tmpfiles.d/gpujobs-fill.conf`, then `scontrol
  reconfigure` (no restart: container check F8b), and only then the tools component, so no job asks before slurm knows the resource.
  **Turning it off:** first the tools component without it (new jobs stop asking), then wait until no running or waiting job asks for
  it (`squeue -h -o '%i %b' | grep nic`), then the slurm component; slurm aborts a running job whose resource disappears (gres.conf(5)).
- **Without it, on a host whose cores differ (D33).** Slurm may give a job only slow cores, but a job holding more cores than the host has slow ones
  always has a fast one, and Linux moves the busy threads onto it. So `submit.py` and `urgent.py` raise a whole-card GPU job below `slow cores + 1`
  to that number and warn; the number comes from `slurm/cores.py` on the host (11 here, 0 where cores are alike). Not applied to a shard job, a
  CPU-only job, or when the detected cores are not the GPU node's own.

**Where a part-time job's records go.** The job wrapper runs on the machine, so a job's record (`jobs/<id>.json`, with
its legs and peaks), its events (a pushed-back job's `push_back`) and its log are written to the machine's own state
directory. Every minute the controller's agent copies each machine's state directory to
`STATE_DIR/remote/<node>/` (`rsync`, over ssh, read-only) and the page and tools read those copies too; the part-time card
shows when it last worked. A copied file counts only for a job that slurm's accounting says ran on that machine, and
belongs to the user accounting names for it (copies lose their owner). If the machines mount the controller's `state_dir`
(one shared filesystem), set `shared_state = true` and nothing is copied. `node_python` (default `/usr/bin/python3`) is
the interpreter a part-time job's wrapper runs with there, never the submitter's own.

**Who may use them.** A job runs on a part-time machine as its submitter, so that user must exist there with the same
user id as on the controller. A site where only some users do sets `part_time_group` (section 4): the `part_time`
partition then takes only that group and the admins, and a job of anyone else is placed on the full machines, with
one line saying so.

**What goes to a part-time machine (D25).** A CPU-only `resume` job (no GPUs, not `--service`, not `urgent.py`) is submitted
to `cpu_fill,part_time` when a part-time node passes the checks at submission, so the scheduler uses an idle part-time
machine instead of leaving the job waiting for the main node. Slurm cannot tell whether a job is portable, so
`submit.py` asks the node itself (one ssh, `slurm/portability.py`). In order, the first failure leaves that node out:

1. size: `--cpus` and `--mem` must fit what the node lends (cores: its `cores_per_socket` or `cpus` less the ids in
   `keep_cpus`; memory: `jobs_memory_gb`);
2. the node answers over ssh (as the submitting user, `BatchMode`, 5 s);
3. the working folder is on storage both machines see. Shared means that on both machines the path's mount is a network
   filesystem (nfs, cifs) holding the same export path and the same file (inode); the server's name is ignored, since one NAS has different addresses on different machines. So a checkpoint written there survives a push-back to the main node.
   `/mnt/shared` itself is each machine's own disk; only the NAS shares mounted under it count, and only if both machines
   mount that one. Each decision is judged by the mount, never by a declared folder prefix;
4. the program (`command[0]`) exists on the node and is built for the node's architecture, and is a system file
   (`/usr`, `/bin`, `/sbin`, `/lib`, `/lib64`) or on shared storage. A project `.venv` or anything under a home folder
   is on one machine's own disk and is left out;
5. every other path in the command (absolute, or existing relative to the working folder; `--opt=PATH` too) and `--repo`
   is shared or a system file, and exists on the node;
6. the node's copy of the job tools (the folder `job_wrapper.py` runs from) has the same `*.py` files as this machine's.
   A node with older tools is left out until the tools are reinstalled there.

To make a project's job eligible: run it with a system tool (or one on a shared NAS folder built for both architectures)
and put its working folder on a NAS share both machines mount. Every decision is printed (`[submit] part_time NODE:
included` or `excluded: why`, with `--dry-run` too) and stored in the job's record under `part_time`; a node left out is
named in the job's `--exclude`. `--no-anywhere` keeps one job off the part-time machines. `--anywhere` is the
submitter's word that the job is fit for them: it skips checks 2 to 5 (not the size check, and it is refused if no node
can take the job). A node with `default_jobs = false` in the site file takes only such jobs, so a colleague's machine
joining a shared site is never used unasked.

When the job starts on the part-time machine its wrapper checks paths, architecture and shared sources again (the
machine may have changed during the wait). If one no longer holds it prints why, requeues the job and leaves a
`launch_refused` event in the machine's state folder; `node_check.py` (root, every 30 s) then sets the job's
`ExcNodeList` to include the node once the job waits again (a running job cannot change its own list), only for an event
written by the job's own user. Three refusals in a row fail the job (exit code 6) rather than loop.

#### Part-time machines update themselves

With `[self_update]` in the site file (`site.example.toml`), `apply --part-time` also installs
`gpujobs-self-update.timer` there. At boot and every `every_s` seconds (default 1800, Puppet's run interval) it asks the
repository for the branch's newest commit (`git ls-remote`, a few kilobytes); only when that differs from the commit it
last installed does it fetch it into a root-only folder (`/var/lib/gpujobs-self-update`) and run that commit's own
`install.py apply --component tools`. A failed fetch or install leaves the last good tools in place and is tried again
at the next check. Each check is one `[self-update]` line: `journalctl -u gpujobs-self-update`. What root installs is
only what is on the branch, so nothing a local user writes can make root run it; the trust is the branch's push rights.
Changes that restart slurm (a release, the node's layout) still need `apply --part-time` there by hand. Removing the
table and running `apply --part-time` again removes the timer.

## 9. Uninstall

There is no uninstall command. Removal is manual and not tested. Stop and disable the services you installed
(`gpujobs-agent`, the lease keeper user unit, `gpujobs-node-exporter`, `gpujobs-cgroup-exporter`,
`gpujobs-gpu-exporter`, `prometheus`, `grafana-server`, `ondemand-dex`, `apache2`, then slurm's daemons), delete the
files listed in section 5, remove the packages with `apt-get remove`, remove the `/usr/local/bin/gpujobs-*`
shims, the symlink `/var/www/ood/apps/sys/gpujobs`, the group `admin_group`, and (only if you no longer want the job
records and the slurm accounting history) `state_dir` and the `slurm_acct_db` database. Run
`python3 slurm/install/install.py --site site.toml render --out DIR` to list the files this site file installs.

## 10. Installing without admin rights (`mode = "user"`)

An account that has no admin rights can still run this job layer's slurm (with admin rights, take section 3: this installation cannot use Colab, Kaggle,
a laptop or somebody else's cluster, and none of its jobs chooses its machine by itself): `mode = "user"` builds slurm from
SchedMD's tarball in a rootless container, runs its daemons as systemd user units of that account, and keeps the accounting
database in a rootless MariaDB container. Everything lives under one folder (`[user] root`, default `~/slurm`).

**What is proven where.** Proven by hand on one 4-GPU A100 node on 10 Dec 2026: the same settings and units ran four one-GPU jobs
at once with a fifth waiting, each in its own `CUDA_VISIBLE_DEVICES` (0 to 3), all five COMPLETED, `sacct` recording `gres/gpu`.
`tests/slurm/test_user_mode_render.py` renders the settings and units for that node's site file and compares them with the
files from the node (`tests/slurm/fixtures/user_mode/node_reference/`); the differences are stated in the test. The install code
itself (`install.py apply`) is tested with a fake runner; its first run on a real node is the check of the rest
(`apply --smoke`).

**Steps.**

1. `python3 slurm/install/install.py detect > site.toml` drafts `mode = "user"` when the account is not root and `sudo -n true`
   fails. Add `[slurm]` (the release and its tarball's sha256), the `[[nodes.gpus]]` types, and any `[user]` change.
2. `python3 slurm/install/install.py --site site.toml render --out /tmp/gpujobs-render` lists what would be written.
3. `python3 slurm/install/install.py --site site.toml apply --smoke` as that account. It refuses, listing every failure at once,
   before it builds or writes anything (below). Then add `source <shell_env_file>` to the shell's startup file: it puts slurm's
   `bin` on `PATH` and sets `SLURM_SACK_SOCKET` and `GPUJOBS_SITE`, which is all `submit.py`, `status.py` and `wait.py` need to
   find this slurm (they call `sbatch`, `squeue`, `sinfo` and `sacct` by name).
4. `install.py check` compares the installed files with the rendered ones.

**What the install checks, all at once.** (a) Before building, the packages every plugin and library the settings name need,
read from the settings (`slurm/install/build_deps.py`: auth/slurm needs libjwt and json-c, the accounting plugin the MariaDB
client, the daemons' HTTP listener an HTTP parser, slurmd's topology hwloc), are resolved in one query of the build container's repositories after EPEL and
CRB are switched on (AlmaLinux) or the package index is updated (Ubuntu); every missing package is listed together. Only AlmaLinux 9
and Ubuntu 24.04 are verified (names read from each one's own package index on 10 Dec 2026); another OS is refused naming that. (b) After building, every daemon, client and plugin the settings name must
exist and load on the host with `ldd` and no `LD_LIBRARY_PATH` (the libraries the host lacks are copied to `<root>/deps` and
linked by rpath); every missing plugin and library is listed together. configure is told `--with-<library>` for each, so it fails
instead of dropping a feature, and `config.h` is checked for all of them before the long compile. (c) Before any daemon starts,
the account must be non-root; linger on (`loginctl enable-linger <user>`, an admin runs it once); a subordinate uid and gid range in `/etc/subuid` and `/etc/subgid` (or `getsubids`) for rootless podman; `admin_group` a group that exists; the systemd user manager
reachable; podman 4.4 or newer (the quadlet generator); the four ports free (a re-apply meets its own daemons and is not refused);
the folders creatable; the cgroup controllers the settings use delegated (none are used); the GPU device files present; this
machine the site's node; no job running.

**Settings that need root or cgroups are refused, never ignored:** `[user] auth = "munge"`, `constrain_devices = true`,
`job_swap_percent`, part-time nodes, `[health_check]`, `[lease]`, `[self_update]`, `[slurm_release]`, `[metrics]`,
`[portal]`, `[outside.*]`, `[storage.*]`, `say_where`, and `container_runtime = "docker"` (the database is a podman quadlet unit; docker's bind mount is not proven).
Only the `slurm` component is installed; `--component tools` and the others are refused (the tools run from a checkout).

**What is not enforced.** No cgroups are delegated except memory and pids, so `CgroupPlugin=disabled`, processes are tracked by
`proctrack/linuxproc`, and cores are bound with `task/affinity` (sched_setaffinity on the account's own processes needs no
privilege): a job's GPUs are given by `CUDA_VISIBLE_DEVICES` and a job can still open another card's device file (cooperative).
Slurm's cgroup/v2 plugin cannot be used: it creates its own scope `system.slice/slurmstepd.scope` through systemd's system bus
(`src/plugins/cgroup/v2/cgroup_v2.c`, `_init_new_scope_dbus`), which needs the right to start system units. Job memory is therefore
accounted (`DefMemPerNode`, `--mem`) and not capped.

**The daemons listen on every address** (ports 16817 to 16819 by default). `CommunicationParameters=NoCtldInAddrAny,NoInAddrAny`
binds to what `gethostname()` resolves to, measured on the first node to be the one LAN address (slurmdbd stayed on every address),
and `SlurmctldHost=host(127.0.0.1)` made clients dial an address nothing listened on; listening on 127.0.0.1 only needs the host
name to resolve there or a firewall rule, both admin rights, so there is no setting for it. Every Slurm command needs a credential
made with the account's `slurm.key`; slurmctld and slurmd also answer unauthenticated HTTP on their ports (slurmdbd has no HTTP
handler). Measured on slurmctld, 26.05: `/` the endpoint index, `/livez` answers 204, `/metrics/jobs` is empty; per the source
(`src/slurmctld/http.c`), `/readyz` and `/healthz` answer 204 while slurmctld serves requests. Only the configuration endpoint asks
for a user.

**Cores of the GPUs.** `fast_cpus` names the cores a GPU job is bound to, as on the DGX; on a node whose cores are all one kind
(`cores.py` shows it) they are the cores of the GPUs' NUMA node, which the install checks against `nvidia-smi topo -m`. slurmd reads the
DGX's layout file through hwloc, so those cores are one socket and `gres.conf` binds the cards to it. The layout file lists each
hardware thread as a core (the DGX tools count cores that way, so the node line is `SocketsPerBoard=2 CoresPerSocket=48
ThreadsPerCore=1` and not the `Sockets=2 CoresPerSocket=24 ThreadsPerCore=2` of hwloc's own view). The consequence: with
`cores_per_gpu = 12` on four cards, the jobs of cards 3 and 4 get the hardware-thread siblings of the cores of the jobs of cards 1 and
2, when thread N and N+48 are one physical core (`/sys/devices/system/cpu/cpu0/topology/thread_siblings_list`), so two GPU jobs can
share a physical core when every card is busy. Ordering the layout file's cores as sibling pairs would avoid it; it changes the root
install's layout file too and was left for a decision.

**Containers.** `gpu_container.py` is the one way a job starts a container: exactly the job's GPUs, the label `slurm-job=<id>` that the
epilog stops the container by (a rootless podman container runs under conmon, outside the job's process tree), and `--slurm` for a
container that calls Slurm. The helper refuses `--privileged`, a `/dev` mount (except `/dev/shm`), a `--device /dev/nvidia*` and a
`slurm-job` label of the caller's own, since each shows the container cards the job does not hold. `install.py check-image IMAGE`
inventories a job image. `status.py` and `audit.py` tell a job's process by its `slurmstepd` ancestor and a container by its label,
so GPU work started outside Slurm is listed (`[audit]` lines), and compare the cards each such process computes on with the cards
Slurm gave its job (`gres_detail` of `squeue --json`, mapped to uuids through the site file's node): a job on a card it does not
hold is listed too. A job for which Slurm lists no card, or a node whose uuids the site file lacks, is not compared.
Two guides for colleagues: `USER_MODE_INSTALL.md` and `USER_MODE_USE.md`. A job's `--mem` and cores are accounted but not capped. One account runs slurm and submits: credentials
are served by `sackd` on a socket under `/run/user/<uid>`, which no other user can reach.

**What in `slurm/` assumes root, munge or cgroup fencing, and what user mode does about each.**

| Where | Assumption | In user mode |
|---|---|---|
| `install/install.py` apply and check, `components/*` | root, apt or dnf, system units, `/etc` | a separate path (`cmd_apply_user`): no sudo, no apt or dnf, user units; the other components are refused |
| `job_wrapper.py` `card_is_free` / `foreign_gpu_processes` | `nvidia-smi` inside the job shows only its cards (cgroup device fencing) | changed: with no slurm cgroup the check looks only at the GPUs of `CUDA_VISIBLE_DEVICES`; the job's log says so |
| `job_wrapper.py` `job_cgroup`, memory and CPU measurement, `--mem auto` history | the job's cgroup (`memory.peak`, `cpu.stat`, `memory.events`) | not measured; fields are empty and the log says so, so `--mem auto` has no peaks to size from and uses the ask |
| `audit.unregistered`, `status.py` count of GPU work outside slurm | a job's process is told by its cgroup path | changed: also by its `slurmstepd` ancestor, and a podman container by its `slurm-job` label (`gpu_jobs.job_containers` asks podman in user mode); then the card of each is compared with the job's cards |
| `hide_gpu_unless_held` (a job that holds no GPU sees none) | environment only | works; cooperative, not enforced |
| `gpu_jobs.job_cgroup`, `memory_guard.py`, `agent.py` (levels, idle notices, outside-slurm GPU work, memory guard) | job cgroups, a root service | not installed (agent component needs root); levels are not applied, no idle or memory-guard notices (`audit.py` itself runs from the checkout, previous row) |
| `resume.py --node` | `sudo scontrol` | changed: no sudo when the site is user mode (the account is slurm's own user) |
| `node_check.py` (`[health_check]`), `lease`, `fetch`, `metrics`, `portal`, `part_time` | root services, system paths | refused in the site file |
| `gpujobs_containers.sh` epilog | runs as root, removes a job's docker containers | adapted: runs as the account with podman and `XDG_RUNTIME_DIR` set, stops the containers labelled `slurm-job=<id>`, exits 0 either way; its comments and slurm.conf's say so |
| `urgent.py`, `submit.py --service` | Unix group membership (`admin_group`, the service group) | unchanged; the draft sets `admin_group` to the account's own group, and `apply` refuses an `admin_group` that is not a group on the machine |
| `placement/placer.py`, `credit.py guard` (`--fetch-back` without `--site`, `[outside.*]`, `[storage.*]`) | user timers whose units root installs | `submit.py` refuses `--fetch-back` without `--site`, and the tables are refused in the site file; `--site` with a `[remote.NAME]` works |
| `job_wrapper.py`, the card's busy share (`sharing_from_history`) | `nvidia-smi` inside the job shows only its card | learnt only while no other work is on any card, so mostly not at all: such a job asks for the whole card |
| `job_wrapper.py` `pass_term` (a pause or time-out told to the job's containers) | docker | changed: told through the account's own runtime |
| `slurmctld` starts once accounting answers | a drop-in for the system unit | the same wait, on `[user] dbd_port`, in the user unit |
| `state_dir` | `/var/lib/gpujobs`, root-owned | set it under the account's folder (the draft does) |

**Uninstall** (not tested): `systemctl --user disable --now slurmd slurmctld slurmdbd sackd gpujobs-mariadb`, remove the unit
files and the quadlet file, `podman unshare rm -rf <root>/mariadb` (the database folder belongs to a subordinate user number: the
account cannot delete it directly), `rm -r <root>` (this removes the accounting history), remove the shell file, and `podman rmi` the images.
