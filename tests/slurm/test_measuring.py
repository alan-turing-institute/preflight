"""specs.py, measure.py and measuring.py: what a machine says of itself is read right, its figures are never taken from another kind of
machine, and nothing that costs credit is timed without being asked."""

from __future__ import annotations

import dataclasses
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import fetch_record
import gpu_jobs
import machines
import measure
import measuring
import pool
import pytest
import site_config
import sites_view
import specs
import submit
from access import TOOLS_PROJECT, Access
from conftest import SLURM, a_reading, a_record
from gpu_jobs import Card

NOW = 1.7e9
TOLD = json.loads((Path(__file__).parent / "fixtures" / "machine_facts.json").read_text())
GPU_NODE = dataclasses.replace(site_config.load().nodes[0], name="big")
LENT = dataclasses.replace(GPU_NODE, name="pc", gpus=(), part_time=True, cpus=22, cores_per_socket=16, keep_cpus="8-15", cores_per_gpu=None)
FAR = site_config.Remote("far-host", "sync", access=Access(owner="me", torch_python="~/env/bin/python"))
COLAB = site_config.Outside(site_config.OutsideKind.COLAB, (site_config.Accelerator("T4", site_config.Runs.CUDA, 2, 12.0, rate=1.32),))


@pytest.fixture
def mine(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> machines.Mine:
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    monkeypatch.setattr(gpu_jobs, "STATE_DIR", tmp_path / "shared")
    monkeypatch.setattr(gpu_jobs, "current_user", lambda: "me")
    monkeypatch.setattr(gpu_jobs, "read_queue", list)
    monkeypatch.setattr(site_config, "is_admin", lambda _site, user: user == "me")
    return machines.Mine(dataclasses.replace(site_config.load(), nodes=(GPU_NODE, LENT), remotes={"far": FAR}, outside={"lent": COLAB}))


def a_result(at: float = NOW, **more: object) -> dict[str, object]:
    """What `measure.py` prints."""
    return {"schema": measure.SCHEMA, "at": at, "facts": TOLD["arm_two_kinds"], "copy": {"cores": 8, "gb_s": 90.0}, "torch": "2.15.0+cu132",
            "torch_package": "2.15.0", "gpu": {"name": "NVIDIA GB10", "small_ms": 2.1, "large_ms": 49.9, "gb_s": 200.0, "spread": 1.1},
            "cpu": {"cores": 8, "small_ms": 17.0, "one_core_ms": {"3900": 40.0, "2808": 63.0}, "spread": 1.3}, **more}


def target(mine: machines.Mine, key: str) -> measuring.Target:
    return next(one for one in measuring.targets(mine, "me") if one.key == key)


# -- what a machine says of itself --------------------------------------------------------------------------------------


def test_the_facts_of_three_real_machines() -> None:
    kinds = {name: [(kind.number, kind.threads, kind.name, kind.ghz, kind.base) for kind in specs.facts(raw).cores] for name, raw in TOLD.items()}
    assert kinds == {
        "arm_two_kinds": [(10, 10, "Cortex-X925", 3.9, False), (10, 10, "Cortex-A725", 2.808, False)],
        "intel_hybrid_laptop": [(6, 12, "Intel Core Ultra 9 185H", 2.3, False), (8, 8, "Intel Core Ultra 9 185H", 1.8, False), (2, 2, "Intel Core Ultra 9 185H", 1.0, False)],
        "xeon_virtual_a100": [(48, 96, "Intel Xeon Gold 6342", 2.8, True)]}  # a virtual machine tells no top speed
    assert specs.record("x", "x", a_result()).cores.one_core_ms == {"3900": 320.0, "2808": 504.0}  # a core is timed on its share, an eighth of the work
    arm, laptop, xeon = (specs.facts(raw) for raw in TOLD.values())
    assert [round(one.memory_gb) for one in (arm, laptop, xeon)] == [131, 33, 270]
    assert (arm.cards[0].memory_gb, len(xeon.cards), round(xeon.cards[0].memory_gb or 0), xeon.cards[0].driver) == (None, 4, 86, "620.70.10")
    assert (laptop.other_gpu, arm.other_gpu, xeon.other_gpu) == ("Intel Arc Graphics", "", "")
    assert [one.system for one in (arm, laptop, xeon)] == ["aarch64-linux", "x86_64-linux", "x86_64-linux"]
    assert specs.facts({"devices": "01:00.0 VGA compatible controller: ASPEED Technology, Inc. ASPEED Graphics Family (rev 41)"}) == specs.Facts()


def test_the_cores_timed_are_the_fastest_and_no_two_threads_of_one() -> None:
    laptop = measure.cores_table(TOLD["intel_hybrid_laptop"]["cores"])
    assert [laptop[cpu][2] for cpu in measure.chosen(range(22), laptop)] == [2300] * 6 + [1800] * 2
    assert set(measure.chosen({0, 1, 12, 13}, laptop)) == {0, 1, 12, 13}  # where a job holds fewer, all of them
    assert set(measure.one_of_each(range(22), laptop)) == {2300, 1800, 1000}
    assert measure.chosen({3, 5}, {}) == [3, 5]  # `lscpu` told nothing
    assert measure.kinds([5100, 5000, 4800, 3600, 3500, 0]) == {5100: 5100, 5000: 5100, 4800: 5100, 3600: 3600, 3500: 3600, 0: 0}  # each core its own limit


def test_without_a_pytorch_a_machine_still_tells_what_it_is(tmp_path: Path) -> None:
    done = subprocess.run([sys.executable, str(SLURM / "measure.py"), "--gpu", "--torch-python", str(tmp_path / "none"), "--out", str(tmp_path / "out")],
                          capture_output=True, text=True, check=True)
    raw = specs.result_in(f"some line\n{done.stdout}")
    assert raw == json.loads((tmp_path / "out" / measure.RESULT).read_text())
    found = specs.record("box", "box", raw)
    assert found.facts.cores and found.copy_gb_s > 0 and (found.gpu, found.cores) == (None, None) and "no PyTorch in" in found.problem


@pytest.mark.parametrize("damage", [{"schema": 0}, {"at": None}, {"at": 1e12}, {"facts": {"cores": "0,0,0,1e999"}}, {"copy": {"cores": 8, "gb_s": float("nan")}}, {"gpu": {"name": "x", "small_ms": -1, "large_ms": 1, "gb_s": 1}},
                                    {"facts": 3}, {"cpu": {"cores": 8}}])
def test_a_damaged_result_is_no_record(mine: machines.Mine, damage: dict) -> None:
    with pytest.raises(specs.DAMAGED):
        specs.save(specs.shared(), "big", "big", a_result(**damage))
    gpu_jobs.write_json(specs.shared() / "big.json", a_result(machine="big", identity="big", **damage))
    assert specs.load() == ()


# -- whose figures ------------------------------------------------------------------------------------------------------


def test_figures_come_from_the_machine_itself_or_from_one_with_the_same_part() -> None:
    own, other = a_record("own"), a_record("other", card=Card("NVIDIA X2", 16.0), at=2e9)
    assert (found := specs.figures((other, own), "own", "own")).gpu is own and found.cores is own
    twin = specs.figures((other, own), "new", "new", dataclasses.replace(own.facts, cards=(Card("NVIDIA X1", 16.0, "another driver"),)))
    assert (twin.own, twin.gpu, twin.cores) == (None, own, other)  # the same processor: the newest one's
    larger = dataclasses.replace(own.facts, cards=(Card("NVIDIA X1", 32.0),), cores=own.facts.cores[:1])
    assert (specs.figures((other, own), "new", "new", larger).gpu, specs.figures((other, own), "new", "new", larger).cores) == (None, None)
    assert specs.figures((own,), "own", "another host").own is None  # the name was given to another machine
    exchanged = specs.figures((other, own), "own", "own", dataclasses.replace(own.facts, cards=(Card("NVIDIA X2", 16.0),)))
    assert (exchanged.own, exchanged.gpu, exchanged.cores) == (own, other, own)  # the old GPU's times are not the new one's
    assert specs.figures((own,), "new", "new").gpu is None and specs.figures((own,), "own", "own", gpus=False).gpu is None


def test_a_machine_is_due_when_it_has_no_figures_or_changed() -> None:
    own = a_record("own", seen={"GPU": "X1", "GPU driver": "1", "PyTorch": "2.15"})
    why = lambda records, seen=None, facts=own.facts, gpus=True: measuring.why_due(specs.figures(records, "own", "own", facts, gpus=gpus), seen or {}, gpus=gpus)  # noqa: E731
    assert why(()) == "it has not been timed yet" and why((own,)) == "" and why((own,), {"GPU": "X1", "GPU driver": "1", "PyTorch": ""}) == ""  # no answer is no change
    assert why((own,), {"GPU": "X1", "GPU driver": "2"}) == "its GPU driver is 2 now" and why((own,), {"GPU": "X1", "PyTorch": "2.16"}) == "its PyTorch is 2.16 now"
    assert why((a_record("twin"),)) == ""  # one like it was timed
    assert why((a_record("twin", gpu=None),)) and not why((a_record("twin", gpu=None),), gpus=False)


def test_what_a_job_sees_of_a_machine_never_has_it_timed_again(mine: machines.Mine) -> None:
    """A job is given one GPU of four and another Python than the login machine's: compared with those, every result would ask for the next."""
    four = dataclasses.replace(a_record("x").facts, cards=(Card("NVIDIA X1", 16.0, "1"),) * 4)
    view = a_reading(at=NOW, host="far-host", gpus=4, facts=four, cards=four.cards, torch_package="2.15.0")
    only = dataclasses.replace(mine, site=dataclasses.replace(mine.site, nodes=()))

    def settle(at: float, driver: str = "1") -> list[str]:
        cards = tuple(dataclasses.replace(card, driver=driver) for card in four.cards)
        sites_view._save("far", "far-host", sites_view.View(dataclasses.replace(view, at=at, cards=cards, facts=dataclasses.replace(four, cards=cards))))
        lines = list(measuring.settle(only, at, run=queued("7")))
        if going := measuring.under_way().get("far"):
            Path(going.folder).mkdir(exist_ok=True)
            (Path(going.folder) / measure.RESULT).write_text(json.dumps(a_result(at=at, torch_package="", run=going.run)))
        return lines

    now = measuring.time.time()
    assert [settle(now + n) for n in range(4)] == [["far: it has not been timed yet; queued as job 7"], ["far: timed"], [], []]
    assert settle(now + 5, driver="2") == ["far: its GPU driver is 2 now; queued as job 7"] and settle(now + 6, driver="2") == ["far: timed"] and not settle(now + 7, driver="2")


def test_only_what_costs_nothing_and_is_ones_own_to_time_is_timed_unasked(mine: machines.Mine, monkeypatch: pytest.MonkeyPatch) -> None:
    sites_view._save("far", "far-host", sites_view.View(a_reading(host="far-host")))
    due = lambda who="me", mine=mine: {one.key for one, _ in measuring.due(mine, who)}  # noqa: E731
    assert due() == {"big", "pc", "far"}  # and never `colab@T4`, which costs credit
    assert due("you") == set()  # no admin: the machines of the site file are not theirs to speak for
    own = dataclasses.replace(FAR, access=Access(owner="you", users=("you",), file="/x"))
    assert due("you", dataclasses.replace(mine, site=dataclasses.replace(mine.site, remotes={"far": own}))) == {"far"}
    measuring._keep(measuring.UnderWay("big", "big", "", "7", NOW))
    measuring._keep(measuring.UnderWay("pc", "pc", "", "", NOW, failed="it could not be queued"))
    sites_view._save("far", "far-host", sites_view.View(a_reading(host="far-host"), sites_view.Failure(1, 2, "no route")))
    assert due() == set()
    measuring._forget(measuring.under_way()["pc"])
    assert due() == {"pc"}
    monkeypatch.setattr(gpu_jobs, "read_queue", lambda: [gpu_jobs.QueuedJob("9", "p", "PENDING", "Resources", "gpujobs:resume:measure-pc", user="another-admin")])
    assert due() == set()  # somebody else has it timed already
    tpu = dataclasses.replace(COLAB, accelerators=(dataclasses.replace(COLAB.accelerators[0], runs=site_config.Runs.XLA),))
    assert [measuring.has_gpu(measuring.Target("lent", there, "T4")) for there in (COLAB, tpu)] == [True, False]


# -- the job ------------------------------------------------------------------------------------------------------------


def test_the_job_goes_the_way_of_its_kind_of_machine_and_submit_takes_it(mine: machines.Mine, tmp_path: Path) -> None:
    sites_view._save("far", "far-host", sites_view.View(a_reading(host="far-host", gpus=4)))
    words = {key: measuring._words(target(mine, key), mine.site, "normal", tmp_path / "home") for key in ("big", "pc", "far", "colab@T4")}
    asked = {key: submit.parser().parse_args(one) for key, one in words.items()}
    assert [(one.gpu, one.cpus, one.node, one.anywhere, one.site, one.accel, *one.spend) for one in asked.values()] == [
        (True, None, "big", False, None, None), (False, 8, "pc", True, None, None), (True, None, None, False, "far", None),
        (False, None, None, False, "lent", "T4", "0.33")]
    assert all(one.project == TOOLS_PROJECT and one.no_check and one.resume_ok for one in asked.values())
    assert asked["far"].command[1:] == ["python3", "slurm/measure.py", "--out", "measured", "--run", "home", "--gpu", "--torch-python", "~/env/bin/python"]
    assert asked["big"].local_reason and not asked["far"].local_reason  # a site that sends GPU jobs elsewhere while that is idle must not send this one
    assert asked["far"].fetch_to == [str(tmp_path / "home")] and "--gpu" not in asked["pc"].command


def queued(output: str, code: int = 0):  # noqa: ANN201 - a stand-in for `subprocess.run`
    return lambda *_a, **_k: SimpleNamespace(returncode=code, stdout=output, stderr="[submit] REFUSED: no room\n" if code else "")


def test_a_result_is_brought_in_from_the_log_or_from_the_folder(mine: machines.Mine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    log = tmp_path / "job.log"
    monkeypatch.setattr(gpu_jobs, "read_sidecar", lambda job, _user: {"log": str(log)} if job == "7" else None)
    here = measuring.start(target(mine, "big"), mine.site, NOW, run=queued("[submit] a line\n7\n"))
    there = measuring.start(target(mine, "colab@T4"), mine.site, NOW, run=queued("8"))
    assert list(measuring.collect(mine, NOW)) == [] and set(measuring.under_way()) == {"big", "colab@T4"}
    log.write_text(f"starting\n{measure.MARK}{json.dumps(a_result(run=here.run))}\n[job] exit 0\n")
    Path(there.folder).mkdir()
    result = Path(there.folder) / measure.RESULT
    result.write_text(json.dumps(a_result(run="colab@T4-1")))  # left in the folder there by an earlier timing
    assert list(measuring.collect(mine, NOW + 60)) == ["big: timed"] and here.folder == ""
    result.write_text(json.dumps(a_result(at=NOW - 9000, run=there.run, problem="the PyTorch there cannot use the GPU")))  # a clock there that is slow is no fault
    assert list(measuring.collect(mine, NOW + 60)) == ["colab@T4: timed, but the PyTorch there cannot use the GPU"]
    assert {one.machine for one in specs.load()} == {"big", "colab@T4"} and not measuring.under_way() and not Path(there.folder).exists()
    assert {path.name for path in specs.shared().iterdir()} == {"big.json", "colab@T4.json"}
    own = dataclasses.replace(FAR, access=Access(owner="me", file="/x"))
    private = dataclasses.replace(mine, site=dataclasses.replace(mine.site, remotes={"own": own}))
    Path((mine_only := measuring.start(target(private, "own"), private.site, NOW, run=queued("9"))).folder).mkdir()
    (Path(mine_only.folder) / measure.RESULT).write_text(json.dumps(a_result(at=NOW + 1, run=mine_only.run)))
    assert list(measuring.collect(private, NOW)) == ["own: timed"] and [path.name for path in specs.private().iterdir()] == ["own.json"]
    assert specs.private().stat().st_mode & 0o777 == fetch_record.PRIVATE_DIR
    assert "own.json" not in {path.name for path in specs.shared().iterdir()}  # nobody else is to see it
    assert specs.load()[0].machine == "own"  # the newest first
    assert "own" not in {one.key for one in measuring.targets(dataclasses.replace(private, leaving=frozenset({"own"})), "me")}


def test_a_job_that_brings_nothing_is_said_so_and_not_sent_again(mine: machines.Mine, monkeypatch: pytest.MonkeyPatch) -> None:
    going = measuring.start(target(mine, "big"), mine.site, NOW, run=queued("7"))
    monkeypatch.setattr(measuring.jobs_view, "finished_job", lambda _: SimpleNamespace(state="OUT_OF_MEMORY"))
    assert "on the way" in measuring.said(going, GPU_NODE, []) and list(measuring.collect(mine, NOW + 5)) == []
    assert list(measuring.collect(mine, NOW + 5 + measuring.TRAVEL_S)) == [] and list(measuring.collect(mine, NOW + 6 + measuring.TRAVEL_S)) == ["big: job 7 ended without a result"]
    failed = measuring.under_way()["big"]
    assert "ended out of memory without a result. `gpujobs-pool measure big` tries again" in measuring.said(failed, GPU_NODE, [])
    assert "big" not in {one.key for one, _ in measuring.due(mine, "me")}
    running = gpu_jobs.QueuedJob("9", "p", "RUNNING", "None", "x")
    assert measuring.said(dataclasses.replace(failed, failed="", job="9"), GPU_NODE, [running]) == "being timed now by job 9"
    away = dataclasses.replace(failed, machine="far", failed="", job="9")
    sites_view._save("far", "far-host", sites_view.View(a_reading(at=NOW + 1, host="far-host")))  # a site without accounting: it just is not there any more
    assert measuring._state(away, FAR, []) == ("", True) and measuring._state(dataclasses.replace(away, at=NOW + 2), FAR, []) == ("", False)
    assert measuring.said(dataclasses.replace(failed, failed="", job="9"), GPU_NODE, None) == "waits in the queue to be timed (job 9)"
    assert measuring.said(dataclasses.replace(failed, failed="", job="9"), GPU_NODE, None, again=True) == "waits in the queue to be timed again (job 9)"


def test_settling_queues_what_is_due_once_and_notes_what_could_not_be_queued(mine: machines.Mine) -> None:
    assert [line.partition(";")[0] for line in measuring.settle(mine, NOW, run=queued("5"))] == ["big: it has not been timed yet", "pc: it has not been timed yet"]
    assert list(measuring.settle(mine, NOW, run=queued("6"))) == []
    for path in measuring._folder().glob("*.json"):
        path.unlink()
    assert all("could not be queued: [submit] REFUSED: no room" in line for line in measuring.settle(mine, NOW, run=queued("", 1)))
    assert list(measuring.settle(mine, NOW, run=queued("6"))) == []  # not at every look


def test_a_page_starts_a_settling_now_and_then(mine: machines.Mine, monkeypatch: pytest.MonkeyPatch) -> None:
    started: list[list[str]] = []
    monkeypatch.setattr(measuring.subprocess, "Popen", lambda argv, **_: started.append(argv))
    now = measuring.time.time()
    assert [measuring.start_settle(now), measuring.start_settle(now + 1)] == [True, False] and len(started) == 1
    assert not measuring.start_settle(now + measuring.LOOK_SOON_S + 5)
    measuring._keep(measuring.UnderWay("big", "big", "", "7", now))
    assert measuring.start_settle(now + measuring.LOOK_SOON_S + 5)  # sooner while a result is awaited


# -- the commands -------------------------------------------------------------------------------------------------------


@pytest.fixture
def site(mine: machines.Mine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, str]]:
    """`gpujobs-pool` with this site; the timings it queues, as (machine, level)."""
    asked: list[tuple[str, str]] = []

    def start(one: measuring.Target, _site: object, now: float, *, level: str, **_: object) -> measuring.UnderWay:
        asked.append((one.key, str(level)))
        measuring._keep(entry := measuring.UnderWay(one.key, one.name, one.accelerator, "7", now))
        return entry

    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setattr(gpu_jobs, "load_site", lambda: mine.site)
    monkeypatch.setattr(measuring, "start", start)
    monkeypatch.setattr(sites_view, "read", lambda _n, there, *_a, now, **_k: a_reading(at=now, host=there.host, facts=a_record("x").facts))
    monkeypatch.setattr(pool, "test", lambda *_a, **_k: True)
    return asked


def test_the_command_times_a_machine_and_refuses_what_is_not_ones_own(site: list, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    assert pool.main(["measure", "big", "--level", "high"]) == 0 and pool.main(["measure", "lent", "--accel", "T4"]) == 0
    assert site == [("big", "high"), ("colab@T4", "normal")] and "at most 0.33 of the account's credit" in capsys.readouterr().out
    monkeypatch.setattr(gpu_jobs, "read_queue", lambda: None)
    assert pool.main(["measure", "big"]) == 0 and len(site) == 2 and "waits in the queue to be timed (job 7)" in capsys.readouterr().out  # one at a time
    for words, why in ((["lent"], "--accel is missing"), (["lent", "--accel", "H100"], "has no H100"), (["nobody"], "no machine called nobody")):
        assert pool.main(["measure", *words]) == 1 and why in capsys.readouterr().err
    monkeypatch.setattr(site_config, "is_admin", lambda *_: False)
    assert pool.main(["measure", "big"]) == 1 and "an admin measures it" in capsys.readouterr().err and len(site) == 2


def test_a_new_machine_is_timed_by_itself_unless_one_like_it_was(site: list, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch) -> None:
    there = SimpleNamespace(stdout="2.9.1 python3\n2.15.0+cu132 /home/me/x/.venv/bin/python\n2.15.0 /home/me/y/.venv/bin/python\n")
    find = pool.find_torch
    monkeypatch.setattr(pool, "find_torch", lambda found, _run: find(found, lambda *_a, **_k: there))
    add = lambda name: pool.main(["add", name, "--kind", "slurm", "--host", name, "--root", "sync", "--shared-account", "no", "--yes"])  # noqa: E731
    assert add("one") == 0 and site == [("one", "normal")]
    assert machines.mine(gpu_jobs.load_site()).site.remotes["one"].access.torch_python == "/home/me/x/.venv/bin/python"  # the newest, not `python3`'s
    there.stdout = "2.15.0 python3\n2.15.0+cu132 /home/me/x/.venv/bin/python\n"
    assert pool.find_torch(FAR, None) == ""  # `python3` has the newest itself: nothing to name
    monkeypatch.setattr(specs, "load", lambda *_: (a_record("big"),))
    capsys.readouterr()
    assert add("two") == 0 and len(site) == 1 and "big has the same processor and GPU and was timed" in capsys.readouterr().out
    monkeypatch.setattr(specs, "load", lambda *_: (a_record("hidden"),))
    assert add("three") == 0 and "another machine has the same" in capsys.readouterr().out  # one this user may not use is not named
    for problem, again in (("", 1), ("no PyTorch there", 2)):  # added again: its figures were kept
        monkeypatch.setattr(specs, "load", lambda *_, why=problem: (a_record("four", identity="four", problem=why, gpu=None, cores=None),))
        machines.path_of("four").unlink(missing_ok=True)
        assert add("four") == 0 and len(site) == again
    assert pool.main(["add", "gpu", "--kind", "colab", "--refuse-none", "--tool", "x", "--yes"]) == 0
    assert len(site) == 2 and "gpujobs-pool measure gpu --accel T4" in capsys.readouterr().out  # that costs credit: it waits to be told


def test_a_job_can_be_kept_to_one_machine_and_the_tools_own_errand_is_no_project(mine: machines.Mine, tmp_path: Path) -> None:
    assert submit.others_than("pc", mine.site) == {"big"}
    here = site_config.load()  # one full machine and a lent one
    words = ["--project", "p", "--what", "w", "--class", "resume", "--resume-ok", "--no-check", "x", "--dry-run", "--cpus", "1", "--mem", "1G", "--workdir", str(tmp_path)]
    assert f"--exclude={here.part_time_nodes[0].name}" in submit.submit([*words, "--node", here.full_nodes[0].name, "--", "true"])
    with pytest.raises(submit.Refused, match="does not take this job"):
        submit.submit([*words, "--no-anywhere", "--node", here.part_time_nodes[0].name, "--", "true"])
    with pytest.raises(submit.Refused, match="this slurm has big, pc"):
        submit.others_than("far", mine.site)
    limited = dataclasses.replace(mine.site, remotes={"far": dataclasses.replace(FAR, access=Access(owner="me", projects=("x",)))})
    asked = SimpleNamespace(project=TOOLS_PROJECT, site="far", repo=None, workdir=SLURM.parent, command=["python3", "slurm/measure.py"])
    assert submit.refuse_by_access(asked, limited) == frozenset()
    for asked.project, asked.command in (("y", asked.command), (TOOLS_PROJECT, ["python3", "train.py"])):  # the project's name alone opens nothing
        with pytest.raises(submit.Refused, match="takes only jobs of x"):
            submit.refuse_by_access(asked, limited)


def test_a_mac_tells_its_chip_its_cores_and_its_memory() -> None:
    said = "machdep.cpu.brand_string: Apple M2 Pro\nhw.memsize: 34359738368\nhw.perflevel0.physicalcpu: 6\nhw.perflevel1.physicalcpu: 4\n"
    found = specs.facts({"mac": said, "mac_gpu": "      Chipset Model: Apple M2 Pro\n      Total Number of Cores: 16\n", "cores": ""})
    assert [(kind.number, kind.name, kind.ghz) for kind in found.cores] == [(6, "Apple M2 Pro performance", None), (4, "Apple M2 Pro efficiency", None)]
    assert round(found.memory_gb, 1) == 34.4 and found.other_gpu == "Apple M2 Pro GPU (16 cores)"
    intel = specs.facts({"mac": "machdep.cpu.brand_string: Intel(R) Core(TM) i7-9750H CPU @ 2.60GHz\n"})
    assert (found.system, intel.system) == ("aarch64-darwin", "x86_64-darwin")
