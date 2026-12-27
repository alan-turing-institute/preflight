"""sites_view.py: whose jobs those at another slurm are, what a reading without a whole answer leaves, and that nobody waits for one."""

from __future__ import annotations

import dataclasses
import json
import os
import subprocess
from pathlib import Path
from types import SimpleNamespace

import gpu_jobs
import pytest
import site_config
import sites_view
from conftest import a_reading
from outside.provider import Credit, Unreadable
from sites_view import Reading, Sent, View

THERE = site_config.Remote("box", "sync")
SHARED = dataclasses.replace(THERE, shared_account=True, my_projects=("team",))
NODES = ("NodeName=n1 CPUEfctv=32 CPUAlloc=8 RealMemory=1000 AllocMem=1 State=MIXED Partitions=p CfgTRES=gres/gpu=4 AllocTRES=gres/gpu=3\n"
         "NodeName=n2 CPUEfctv=32 CPUAlloc=0 RealMemory=1000 AllocMem=0 State=IDLE+DRAIN Partitions=p CfgTRES=gres/gpu=4 AllocTRES=\n")


def queued(number: int, name: str, state: str = "RUNNING", user: str = "login", gpus: int = 1, submitted: int = 1000) -> dict:
    return {"job_id": number, "name": name, "job_state": [state], "user_name": user, "partition": "p", "tres_per_node": f"gres/gpu:{gpus}",
            "submit_time": {"set": True, "number": submitted}}


class There:
    """Runs the reading's own shell line here, with stand-ins for slurm's commands."""

    def __init__(self, folder: Path) -> None:
        self.folder, self.jobs, self.ended, self.asked = folder / "bin", [], "", []
        self.folder.mkdir()
        self.tool("scontrol", f"cat <<'X'\n{NODES}X")
        self.tool("id", "echo login")
        self.tool("nvidia-smi", "for i in 1 2 3 4 5 6 7 8; do echo 'NVIDIA X, 81920'; done")
        # how each run ended, the state of a job alone, and where its output went (`path-JOB`; none there: an old slurm, which refuses the question)
        self.tool("sacct", f"""case "$*" in
*StdOut*) for job; do [ -f {folder}/path-"$job" ] && cat {folder}/path-"$job" && exit; done; echo 'Invalid field requested: "StdOut"' >&2; exit 1;;
*End,JobName*) awk -F '|' -v job="$5" '$1 == job {{ print $4 "|" $8 }}' {folder}/ended;;
*-D*) echo "$@" >>{folder}/sacct; cat {folder}/ended;;
*) awk -F '|' -v asked=",$5," 'index(asked, "," $1 ",") {{ print $1 "|" $2 }}' {folder}/ended;;
esac""")
        self.home = folder

    def tool(self, name: str, body: str) -> None:
        (self.folder / name).write_text(f"#!/bin/sh\n{body}\n")
        (self.folder / name).chmod(0o755)

    def __call__(self, argv: list[str], **kw: object) -> subprocess.CompletedProcess:
        (self.home / "queue.json").write_text(json.dumps({"jobs": self.jobs}))
        (self.home / "ended").write_text(self.ended)
        if not (self.folder / "squeue").exists():
            self.tool("squeue", f"cat {self.home}/queue.json")
        self.asked.append(argv[-1])
        return subprocess.run(["sh", "-c", argv[-1]], capture_output=True, check=False, env={**os.environ, "PATH": f"{self.folder}:{os.environ['PATH']}"})


@pytest.fixture
def there(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> There:
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    return There(tmp_path)


def sent(job: str, name: str, at: float = 1000.0, host: str = "box", until: float = 0.0) -> None:
    sites_view.note("far", Sent(job, host, name, f"why {name}", 1, at, until))


def read(there: There, remote: site_config.Remote = THERE, before: Reading | None = None, now: float = 2000.0) -> Reading:
    return sites_view.read("far", remote, before, site_config.Tuning(sent_days=14), now=now, run=there)


def test_on_a_shared_account_only_what_we_sent_or_named_is_ours(there: There) -> None:
    there.jobs = [queued(1, "p:resume:a"), queued(2, "p:resume:her-own"), queued(3, "team:resume:x", "PENDING"), queued(4, "p:resume:c", "PENDING"),
                  queued(5, "team:resume:y", user="other", gpus=2)]
    sent("1", "p:resume:a")
    sent("2", "p:resume:b")  # the number came round again: that job is somebody else's
    sent("4", "p:resume:c", host="another-box")  # the name meant another machine then
    seen = read(there, SHARED)
    assert {job.job for job in seen.jobs if not job.over} == {"1", "3"} and seen.jobs[0].what == "why p:resume:a"
    sent("3", "team:resume:earlier")  # its number is now that of another job of ours: both are told apart
    assert {(job.name, job.over) for job in read(there, SHARED).jobs if job.job == "3"} == {("team:resume:x", False), ("team:resume:earlier", True)}
    assert (seen.gpus, seen.gpus_free, seen.gpus_ours, seen.gpus_others, seen.waiting_others, seen.closed) == (4, 1, 1, 2, 1, ("n2",))
    assert "her-own" not in json.dumps(dataclasses.asdict(seen))  # counted, never named
    assert {job.job for job in read(there).jobs if not job.over} == {"1", "2", "3", "4"}  # an account of our own: all of its jobs


def test_a_job_that_runs_in_our_folder_there_is_ours_to_its_end_however_it_was_sent(there: There) -> None:
    mine = dataclasses.replace(SHARED, my_folders=("/scratch/me",))
    at = lambda number, name, folder, **more: queued(number, name, **more) | {"current_working_directory": folder, "comment": f"why {name}"}
    there.jobs = [at(1, "p:resume:a", "/scratch/me/study"), at(2, "p:resume:b", "/scratch/me"), at(3, "p:resume:hers", "/scratch/me-too/x"),
                  at(4, "p:resume:other", "/scratch/me", user="other")]
    first = read(there, mine)
    assert [(job.job, job.what) for job in first.jobs] == [("1", "why p:resume:a"), ("2", "why p:resume:b")] and first.gpus_ours == 2
    assert len(read(there, mine).jobs) == len(sites_view.sent("far", "box")) == len(first.jobs)  # noted once, not at each reading
    there.jobs, there.ended = there.jobs[1:], "1|COMPLETED|1100|1200|4|100|0:0|p:resume:a\n"
    assert {job.job: job.state for job in read(there, mine, before=first).jobs} == {"1": "COMPLETED", "2": "RUNNING"}


def test_the_end_of_a_failed_jobs_log_comes_once_from_any_slurm_that_says_where_it_is(there: There, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def log(job: str, text: str) -> str:
        (tmp_path / f"it's {job}.log").write_text(text)
        return f"{tmp_path}/it's {job}.log\n"

    ends = {"1": "COMPLETED", "2": "FAILED", "3": "OUT_OF_MEMORY", "4": "FAILED", "5": "CANCELLED by 5", "6": "FAILED", "7": "FAILED"}
    for job in ends:
        sent(job, f"p:resume:{job}")
        (tmp_path / f"path-{job}").write_text(log(job, f"of {job}\n\nValueError: it's {job}\n"))
    log("2", "x" * sites_view.jobs_view.LOG_END_BYTES + "\nValueError: long\n")
    (tmp_path / "path-4").unlink()  # an old slurm: only its controller knows
    there.tool("scontrol", f"[ \"$2\" = nodes ] && cat <<'X' && exit\n{NODES}X\n[ \"$3\" = 4 ] && printf '   StdErr=\\n   StdOut=%s\\n' \"{tmp_path}/it's 4.log\"")
    (tmp_path / "path-6").write_text(f"{tmp_path}/deleted.log\n")
    there.ended = "".join(f"{job}|{state}|1100|1200|4|100|1:0|p:resume:{job}\n" for job, state in ends.items()).replace("p:resume:7", "somebody:else:s")
    seen = read(there, SHARED)
    jobs = {job.job: job for job in seen.jobs}
    told = {job: sites_view.failed_log("far", jobs[job]) for job in ends}
    assert told["2"].endswith("x\nValueError: long") and len(told["2"]) < sites_view.jobs_view.LOG_END_BYTES and jobs["2"].exit_code == "1:0"
    assert told | {"2": ""} == {"1": None, "2": "", "3": "of 3\n\nValueError: it's 3", "4": "of 4\n\nValueError: it's 4", "5": None, "6": sites_view.jobs_view.NO_LOG, "7": None}
    kept = list((sites_view.fetch_record.user_state_home() / sites_view.LOGS / "far").iterdir())
    assert len(kept) == 4 and all(path.stat().st_mode & 0o077 == 0 for path in kept)  # nobody else's, and private
    read(there, SHARED, before=seen)
    assert (tmp_path / "sacct").read_text().splitlines()[-1].startswith("-X -D -n -P -j 7 ")  # not asked for again, also where there was none
    # the number is somebody else's by now, and no log of ours had come
    path = sites_view._log_path("far", jobs["2"])
    path.unlink()
    there.ended = there.ended.replace("2|FAILED|1100|1200|4|100|1:0|p:resume:2", "2|FAILED|1300|1400|4|100|1:0|hers:resume:2")
    assert "2" in {job.job for job in read(there, SHARED, before=seen).jobs} and sites_view.failed_log("far", jobs["2"]) == sites_view.jobs_view.NO_LOG
    # a file on a disk that hangs: asked for again, and no other waits for it
    there.ended = there.ended.replace("1300|1400|4|100|1:0|hers:resume:2", "1100|1200|4|100|1:0|p:resume:2")
    for kept_one in kept:
        kept_one.unlink(missing_ok=True)
    there.tool("tail", "case \"$*\" in *\"it's 4.log\") sleep 9;; esac; exec /usr/bin/tail \"$@\"")
    monkeypatch.setattr(sites_view, "LOG_WAIT_S", 0.3)
    read(there, SHARED, before=seen)
    assert [sites_view.failed_log("far", jobs[job]) for job in ("4", "3")] == [None, told["3"]]
    (tmp_path / "bin" / "tail").unlink()
    # one cut off by the time limit is not kept; the others wait for no other reading
    for path in kept:
        path.unlink(missing_ok=True)
    there.tool("timeout", "shift; case \"$*\" in *'end_of()'*) \"$@\" | head -c 230;; *) \"$@\";; esac")
    cut = read(there, SHARED, before=seen)
    assert {job.job: job.state for job in cut.jobs} == {job.job: job.state for job in seen.jobs}
    assert [sites_view.failed_log("far", jobs[job]) for job in ("6", "4")] == [sites_view.jobs_view.NO_LOG, None]
    (tmp_path / "bin" / "timeout").unlink()
    read(there, SHARED, before=cut)  # the next one brings it
    assert sites_view.failed_log("far", jobs["4"]) == told["4"]


def test_only_a_job_that_lacks_nothing_but_cores_or_memory_stands_before_ours(there: There, monkeypatch: pytest.MonkeyPatch) -> None:
    def waits(number: int, reason: str, gpus: int = 0) -> dict:
        return queued(number, "p:resume:x", "PENDING", "other", gpus) | {"state_reason": reason, "tres_per_node": f"gres/gpu:{gpus}" if gpus else ""}

    there.jobs = [waits(1, "Resources", gpus=1), waits(2, "Dependency"), waits(3, "JobHeldUser")]
    assert (read(there).waiting_others, read(there).waiting_cores) == (2, 0)  # for a GPU, for another job, for a person
    there.jobs += [waits(4, "Resources"), waits(5, "Priority")]
    seen = read(there, SHARED)
    assert (seen.waiting_others, seen.waiting_cores) == (4, 2)
    ours = sites_view.Job("9", "p:resume:y", "PENDING", "Priority")
    for reading, gpu, said in ((seen, False, "2 jobs already"), (dataclasses.replace(seen, waiting_cores=0), False, ""), (dataclasses.replace(seen, waiting_cores=0, jobs=(ours,)), False, "1 job already"),
                               (dataclasses.replace(seen, waiting_cores=0), True, "4 jobs already")):
        monkeypatch.setattr(sites_view, "saved", lambda *_a, reading=reading: View(dataclasses.replace(reading, at=sites_view.time.time())))
        assert sites_view.busy("far", THERE, gpu=gpu).startswith(said) and bool(said) == bool(sites_view.busy("far", THERE, gpu=gpu))


def test_how_a_job_ended_is_asked_once_and_only_about_our_own(there: There, tmp_path: Path) -> None:
    read(there)
    assert "sacct" not in there.asked[-1]  # nothing was sent: `sacct -j ''` is never run
    for number, name in (("7", "p:resume:a"), ("8", "p:resume:b"), ("9", "p:resume:c")):
        sent(number, name)
    # a requeued job: a line for each time it ran
    there.ended = "7|REQUEUED|1100|1200|4|100|0:0|p:resume:a\n7|CANCELLED by 5|1400|1500|4|60|0:15|p:resume:a\n8|COMPLETED|1500|1600|1|100|0:0|somebody:else:s\n"
    first = read(there)
    assert {job.job: job.state for job in first.jobs} == {"7": "CANCELLED", "8": sites_view.GONE, "9": sites_view.GONE}
    assert [(job.started, job.ended) for job in first.jobs if job.job == "7"] == [(1400.0, 1500.0)]
    assert [(job.cpus, job.elapsed_s) for job in first.jobs if job.job == "7"] == [(4, 160.0)]
    sites_view._keep_used("far", first)
    sites_view._keep_used("far", first)  # read again: written once
    assert [(job.name, job.started, job.cpus, job.elapsed_s) for job in sites_view.used("far")] == [("p:resume:a", 1400.0, 4, 160.0)]
    path = sites_view.fetch_record.user_state_home() / sites_view.USED / "far.jsonl"
    line = json.loads(path.read_text())
    path.write_text(json.dumps({key: line[key] for key in line if key not in {"state", "what", "submitted"}}) + "\n")  # as kept before 27 December 2026
    assert [job.state for job in sites_view.ended("far", None)] == [sites_view.GONE]
    sites_view._keep_used("far", first)  # read once more: now it says how, and is still one job
    assert [(job.job, job.state) for job in sites_view.ended("far", None)] == [("7", "CANCELLED")] and len(sites_view.used("far")) == 1
    assert sites_view._ended("7|CANCELLED by 5|None|1500|0|0|0:0|p:resume:a", {"7": Sent("7", "box", "p:resume:a", "", 1, 1000.0)})["7"].started == 0  # never started
    second = read(there, before=first)
    assert (tmp_path / "sacct").read_text().splitlines()[-1].startswith("-X -D -n -P -j 8,9 ") and second.jobs == first.jobs
    there.jobs = [queued(8, "p:resume:b")]
    late = read(there, SHARED, before=second, now=1000.0 + 15 * sites_view.DAY_S)
    assert [(job.job, job.over) for job in late.jobs] == [("8", False)]  # what has ended is not shown for ever, what still runs is ours at any age


def test_what_a_site_has_and_has_free_and_what_it_is_made_of_asked_once_a_day(there: There) -> None:
    there.tool("uname", "echo n1.site.example")
    there.tool("lscpu", '[ $# = 0 ] && echo "Model name: Chip 9 @ 2.50GHz" || printf "0,0,0,\\n1,0,0,\\n"')
    there.tool("python3", "echo 2.15.0")
    first = read(there)
    assert (first.cpus, first.cpus_free, first.mem_mb, first.mem_free_mb, first.all_closed) == (32, 24, 1000, 999, False)  # a closed node counts for nothing
    assert [round(card.memory_gb, 1) for card in first.cards] == [85.9] * 8 and "nvidia-smi" in there.asked[-1]
    assert (first.facts.cores[0].name, first.facts.cores[0].threads, first.facts.cores[0].ghz, first.torch_package) == ("Chip 9", 2, 2.5, "2.15.0")
    again = read(there, before=first)
    assert (again.cards, again.facts, again.facts_at) == (first.cards, first.facts, 2000.0) and "nvidia-smi" not in there.asked[-1]
    there.tool("uname", "echo login")  # a login machine that runs no jobs speaks only for itself
    there.tool("python3", "echo no torch >&2; exit 1")
    late = read(there, before=first, now=2000.0 + site_config.Tuning().facts_every_s)
    assert (late.facts, late.torch_package, late.facts_at) == (None, "", 2000.0 + site_config.Tuning().facts_every_s)
    there.tool("nvidia-smi", "echo 'NVIDIA Y, [N/A]'")  # the login machine's own, not those of the nodes
    there.tool("uname", "echo n1")
    assert read(there).facts.cards == ()  # nor may they stand for the site's in what it is made of
    assert read(there).cards == () and gpu_jobs.parse_cards("NVIDIA Y, [N/A]\n") == (gpu_jobs.Card("NVIDIA Y", None),)
    there.tool("scontrol", "echo 'NodeName=n1 CPUEfctv=8 RealMemory=9 State=MIXED CfgTRES=gres/gpu=2,gres/shard=8 AllocTRES=gres/shard=1'")
    assert read(there).gpus_free == 1  # a card that is shared out is no free card
    there.tool("scontrol", "echo 'NodeName=n1 CPUEfctv=8 RealMemory=9 State=DOWN CfgTRES=gres/gpu=2 AllocTRES='")
    down = read(there)
    assert (down.gpus, down.gpus_free, down.gpus_others, down.cpus, down.cpus_free, down.mem_free_mb, down.all_closed) == (2, 0, 0, 8, 0, 0, True)


@pytest.mark.parametrize(("request_", "mine", "nodes", "ours", "others"), [
    ({"tres_per_node": "gres/shard:4"}, True, "CfgTRES=gres/gpu=1,gres/shard=12 AllocTRES=gres/shard=4", 1, 0),
    ({"tres_per_node": "gres/shard:4"}, False, "CfgTRES=gres/gpu=1,gres/shard=12 AllocTRES=gres/shard=4", 0, 1),
    ({"tres_per_node": "gres/gpu:4", "tres_alloc_str": "cpu=8,gres/gpu=8,gres/gpu:a100=8"}, True, "CfgTRES=gres/gpu=8 AllocTRES=gres/gpu=8", 8, 0),  # on two nodes
    ({"tres_per_node": "", "tres_alloc_str": "cpu=8,gres/gpu=4"}, True, "CfgTRES=gres/gpu=4 AllocTRES=gres/gpu=4", 4, 0),  # `--gpus=4`
    ({"tres_per_node": "", "tres_alloc_str": "cpu=8,gres/gpu=4"}, False, "CfgTRES=gres/gpu=4 AllocTRES=gres/gpu=4", 0, 4),
])
def test_whoever_holds_a_gpu_there_is_counted_however_it_was_asked_for(there: There, request_: dict, mine: bool, nodes: str, ours: int, others: int) -> None:
    there.jobs = [{**queued(1, "p:resume:a", user="login" if mine else "her"), **request_}]
    there.tool("scontrol", f"echo 'NodeName=n1 CPUEfctv=8 RealMemory=9 State=MIXED {nodes}'")
    seen = read(there)
    assert (seen.gpus_free, seen.gpus_ours, seen.gpus_others) == (0, ours, others) and f"({ours} in use by us, {others} by others)" in sites_view.describe(View(seen))
    assert [bool(job.gpus or job.shards) for job in seen.jobs] == [True] * mine


def test_the_accounts_one_may_use_through_a_site_are_told_unless_its_tools_are_too_old(there: There) -> None:
    own = dataclasses.replace(THERE, shared_account=False, submit_command="gpujobs-submit")
    there.tool("gpujobs-pool", "exit 2")
    assert read(there, own).accounts == ()
    there.tool("gpujobs-pool", "echo 'colab@carol: colab, T4'")
    assert read(there, own).accounts == ("colab@carol: colab, T4",)
    assert read(there, dataclasses.replace(own, shared_account=True)).accounts == ()  # what is lent to a login many share is nobody's here


def test_a_job_whose_number_was_never_told_is_found_by_name_and_time(there: There) -> None:
    sent("", "p:resume:a", at=1000.0, until=1030.0)
    sent("4", "p:resume:a", at=1005.0)  # another of the same name, whose number was told
    there.jobs = [queued(1, "p:resume:a", submitted=100), queued(3, "p:resume:a", submitted=1500), queued(4, "p:resume:a", submitted=1005),
                  queued(2, "p:resume:a", submitted=1010)]
    assert [job.job for job in read(there, SHARED).jobs] == ["4"] and len(sites_view.sent("far", "box")) == len(("lost", "told"))  # it may be a colleague's
    assert {job.job: job.what for job in read(there).jobs}["2"] == "why p:resume:a"
    assert {job.job: job.what for job in read(there).jobs} == {"1": "", "3": "", "4": "why p:resume:a", "2": "why p:resume:a"} and [e.job for e in sites_view.sent("far", "box")] == ["", "4", "2"]  # noted once


@pytest.mark.parametrize(("tool", "body", "why"), [
    ("squeue", "echo slurm is down >&2; exit 1", "its queue could not be read (exit 1): slurm is down"),
    ("squeue", "echo '{}'", "its queue is not readable"),
    ("scontrol", "exit 3", "its nodes could not be read (exit 3)"),
    ("gzip", "head -c 40 | /bin/gzip -c", "not whole"),
])
def test_a_part_that_failed_is_a_failed_read_and_never_an_empty_queue(there: There, tool: str, body: str, why: str) -> None:
    there.tool(tool, body)
    with pytest.raises(sites_view.NoAnswer) as failed:
        read(there)
    assert why in str(failed.value)


def test_a_failed_read_keeps_the_last_good_one_and_since_when(there: There, monkeypatch: pytest.MonkeyPatch) -> None:
    hung = dataclasses.replace(THERE, host="hung")
    fetch_only, metered = dataclasses.replace(THERE, submit_command=""), dataclasses.replace(THERE, link_max_mb=5.0)
    site = dataclasses.replace(site_config.load(), remotes={"far": THERE, "hung": hung, "fetch": fetch_only, "metered": metered})
    now = [1000.0]

    def run(argv: list[str], **kw: object) -> object:
        if "hung" in argv:
            raise subprocess.TimeoutExpired(argv, 30)
        return there(argv, **kw)

    def refresh(*names: str) -> dict[str, View]:
        return sites_view.refresh(site, names, clock=lambda: now[0], run=run)

    there.jobs = [queued(1, "p:resume:a")]
    first = refresh()
    assert set(first) == {"far", "hung", "metered"} and first["far"].good.jobs and not first["hung"].good
    now[0] += site.tuning.sites_every_s
    assert set(refresh()) == {"far", "hung"}  # the metered one less often
    there.tool("squeue", "exit 1")
    now[0] += site.tuning.sites_every_s
    far = refresh()["far"]
    now[0] += site.tuning.sites_every_s
    again = refresh()["far"]
    assert far.good == again.good and far.good.jobs and again.failure.since == far.failure.since < again.failure.at
    assert "no answer since" in sites_view.describe(again) and "our jobs: 1 running" in sites_view.describe(again)
    assert "within 30 s" in sites_view.describe(sites_view.saved("hung", "hung")) and sites_view.describe(View()) == "not read yet"
    assert sites_view.saved("far", "a-new-host") == View()  # the name was given to another machine
    assert refresh() == {}  # nothing is due
    assert set(refresh("far")) == {"far"}


def test_what_is_left_on_an_account_is_kept_like_a_reading_and_asked_only_for_those_who_look(there: There, monkeypatch: pytest.MonkeyPatch) -> None:
    lent = site_config.Outside(site_config.OutsideKind.COLAB, (), tool="t")
    hers = dataclasses.replace(THERE, access=site_config.Access(owner="her", users=("her",)))
    site = dataclasses.replace(site_config.load(), remotes={"far": THERE, "hers": hers}, outside={"gpu": lent})
    answer: list[object] = [Credit(7.5, "units", 1)]

    class Service:
        def credit(self) -> object:
            if isinstance(answer[0], Exception):
                raise answer[0]
            return answer[0]

    monkeypatch.setattr(sites_view.lenders, "lender", lambda *_: Service())
    now = [1000.0]
    ask = lambda **kw: sites_view.refresh(site, clock=lambda: now[0], run=there, **kw)  # noqa: E731
    assert set(ask()) == {"far"} and set(ask(accounts=True)) == {"gpu"}  # one not open to this user is never asked
    kept = sites_view.saved("gpu", sites_view.identity(lent))
    assert kept.good == sites_view.Balance(1000.0, answer[0]) and "7.50 units left" in sites_view.describe(kept)
    assert sites_view.saved("gpu", sites_view.identity(dataclasses.replace(lent, env_file="another"))) == View()  # another account
    now[0] += site.tuning.credit_every_s - 1
    assert "gpu" not in ask(accounts=True)
    now[0] += 1
    answer[0] = Unreadable("the sign-in ran out")
    late = ask(accounts=True)["gpu"]
    assert late.good == kept.good and "the sign-in ran out" in late.failure.why
    now[0] += site.tuning.credit_every_s
    answer[0] = ValueError("not foreseen")  # nobody sees the process: it is kept like any other failure, and not asked again at once
    assert "ValueError: not foreseen" in ask(accounts=True)["gpu"].failure.why and "gpu" not in ask(accounts=True)


@pytest.mark.parametrize("damage", [{"at": "noon"}, {"cpus_free": None}, {"jobs": [{"job": 5, "name": "n", "state": "RUNNING"}]}, {"cards": [{"name": "x", "memory_gb": "y"}]}])
def test_a_damaged_reading_is_read_afresh_and_stops_no_page(there: There, damage: dict) -> None:
    sites_view._save("far", "box", View(a_reading(at=5.0)))
    assert sites_view.saved("far", "box").good.at == 5.0  # type: ignore[union-attr]
    path = sites_view._folder() / "far.json"
    raw = json.loads(path.read_text())
    path.write_text(json.dumps({**raw, "good": {**raw["good"], **damage}}))
    assert sites_view.saved("far", "box") == View()


def test_a_refresh_nobody_waits_for_starts_once(there: There, monkeypatch: pytest.MonkeyPatch) -> None:
    site = dataclasses.replace(site_config.load(), remotes={"far": THERE})
    started, asked, answers = [], [], [0, 1, OSError("no systemd")]

    def systemd(argv: list[str], **kw: object) -> SimpleNamespace:
        asked.append(argv)
        answer = answers.pop(0) if answers else 1
        if isinstance(answer, Exception):
            raise answer
        return SimpleNamespace(returncode=answer)

    monkeypatch.setattr(sites_view, "subprocess", SimpleNamespace(DEVNULL=subprocess.DEVNULL, TimeoutExpired=subprocess.TimeoutExpired,
                                                                  run=systemd, Popen=lambda argv, **kw: started.append((argv, kw))))
    # the user's own systemd starts it, outside whatever holds the page's service in; where that does not take it, it is started here
    assert sites_view.start_refresh(site, "py") and not started
    assert asked[0][:2] == ["systemd-run", "--user"] and asked[0][asked[0].index("--") + 1 :][::2] == ["py", "refresh"]
    assert sites_view.start_refresh(site, "py") and started[0][0][::2] == ["py", "refresh"] and started[0][1]["start_new_session"]
    assert sites_view.start_refresh(site, "py", accounts=True) and started.pop()[0][-1] == sites_view.ACCOUNTS  # no systemd at all
    with sites_view._alone(wait=False):
        assert not sites_view.start_refresh(site)  # one runs
        assert sites_view.refresh(site) == {}
    monkeypatch.setattr(sites_view, "subprocess", subprocess)
    sites_view.refresh(site, run=there)
    monkeypatch.setattr(sites_view.time, "time", lambda: sites_view.saved("far", "box").at + 1)
    assert not sites_view.start_refresh(site) and len(started) == 1
    assert gpu_jobs.read_json(sites_view._folder() / "far.json")["host"] == "box"
