"""Property-based tests (Hypothesis) of what users and slurm control: queue parsing, the web app's request guards and
escaping, the log filters, and the site file's refusal of unknown keys.

Hypothesis is a test-only dependency (slurm/ stays stdlib-only), so this file is skipped without it:
    uv run --no-project --with pytest --with hypothesis pytest -q -p no:cacheprovider tests/slurm/test_properties.py
"""

from __future__ import annotations

import itertools
import os
import tempfile
from pathlib import Path

import pytest

# Hypothesis keeps a cache directory; never in the repository.
os.environ.setdefault("HYPOTHESIS_STORAGE_DIRECTORY", str(Path(tempfile.gettempdir()) / "gpujobs-hypothesis"))
pytest.importorskip("hypothesis")
from hypothesis import given, settings
from hypothesis import strategies as st

# No example database: it would land in the working directory and replay old failures.
settings.register_profile("repo", database=None)
settings.load_profile("repo")

import gpu_jobs  # noqa: E402 - after the Hypothesis setup above
import levels  # noqa: E402 - after the Hypothesis setup above
import site_config  # noqa: E402 - after the Hypothesis setup above
from test_ood_app import Fake, call  # noqa: E402 - after the Hypothesis setup above

@settings(max_examples=300)
@given(job_id=st.text(st.characters(blacklist_categories=("Cs",), blacklist_characters="/?#"), min_size=1, max_size=12))
def test_only_ascii_digit_ids_reach_a_tool(job_id: str) -> None:
    fake = Fake()
    call(fake, f"/api/job/{job_id}/kill", "POST", {})
    call(fake, f"/api/job/{job_id}/pause-preview")
    for argv in fake.ran:
        assert argv[2].isascii() and argv[2].isdigit(), argv


# -- the pause rule's choice (D59, plan Decision 5), against every set of running jobs -----------------------------

ROOM_NODE = site_config.Node("n1", 8, 1000, (), fast_cpus="4-7")  # cores 0-3 slow (socket 0), 4-7 fast (socket 1)


@st.composite
def lower_jobs(draw: st.DrawFn) -> list[gpu_jobs.QueuedJob]:
    """Low-level CPU jobs holding distinct cores of `ROOM_NODE`, in either CPU partition, ids in any order."""
    order, sizes = draw(st.permutations(range(8))), draw(st.lists(st.integers(1, 4), min_size=1, max_size=8))
    sizes = [size for at, size in enumerate(sizes) if sum(sizes[:at + 1]) <= 8]
    ids = draw(st.permutations(range(10, 10 + len(sizes))))
    jobs, at = [], 0
    for job_id, size in zip(ids, sizes, strict=True):
        cores = frozenset(f"n1:{c // 4}:{c}" for c in order[at:at + size])
        jobs.append(gpu_jobs.QueuedJob(str(job_id), draw(st.sampled_from(["cpu", "cpu_fill"])), "RUNNING", "None",
                                       f"p:resume:{job_id}", user="bob", priority=1, cpus=size, level=levels.Level.LOW,
                                       mem_mb=10, cores=cores, node="n1"))
        at += size
    return jobs


@settings(max_examples=300, deadline=None)
@given(running=lower_jobs(), need=st.integers(1, 8), partition=st.sampled_from(["cpu", "cpu_fill"]),
       cap=st.none() | st.integers(0, 8))
def test_the_pause_rule_picks_the_set_the_rule_names(running: list, need: int, partition: str, cap: int | None) -> None:
    """Of every set of lower jobs that frees the cores (and the `cpu` cap's room) the job lacks: the fewest jobs, then
    the most fast cores up to what it can use, then the fewest cores, then the newest jobs."""
    wait = gpu_jobs.QueuedJob("99", partition, "PENDING", "Resources", "p:resume:99", user="alice", priority=1, cpus=need,
                              level=levels.Level.NORMAL, mem_mb=10)
    room = gpu_jobs.plan_room([*running, wait], set(), gpu_jobs.RoomRules(ROOM_NODE, pause_lower=True, cpu_cap=cap))
    core_short = max(0, need - (8 - sum(j.cpus for j in running)))
    in_cpu = sum(j.cpus for j in running if j.partition == "cpu")
    cap_short = max(0, need - (cap - in_cpu)) if cap is not None and partition == "cpu" else 0

    def covers(jobs: tuple) -> bool:
        return sum(j.cpus for j in jobs) >= core_short and sum(j.cpus for j in jobs if j.partition == "cpu") >= cap_short

    def fast(jobs: tuple) -> int:
        return min(sum(gpu_jobs.fast_cores_held(j, ROOM_NODE) for j in jobs), need)

    every = [c for count in range(1, len(running) + 1) for c in itertools.combinations(running, count) if covers(c)]
    if not core_short and not cap_short:
        assert (room.fits, room.suspend) == ("99", ())
    elif not every:
        assert room.suspend == () and room.unhelped
    else:
        best = min(every, key=lambda c: (len(c), -fast(c), sum(j.cpus for j in c), sorted(-int(j.job_id) for j in c)))
        assert set(room.suspend) == {j.job_id for j in best}
