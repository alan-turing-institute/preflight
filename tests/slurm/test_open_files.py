"""The limit on open files of a job is raised wherever it runs, and by the shell line exactly as by Python."""

from __future__ import annotations

import dataclasses
import resource
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

import job_wrapper
import open_files
import pytest
from outside import packed
from outside.provider import Work

SAY = "import resource; print(*resource.getrlimit(resource.RLIMIT_NOFILE))"
BY_PYTHON = "import sys; sys.path.insert(0, sys.argv[1]); import open_files; open_files.MOST = int(sys.argv[2]); open_files.raise_limit(); " + SAY
LOW, HARD = 256, 5000


def under(soft: int, hard: int = HARD) -> Callable[[], None]:
    return lambda: resource.setrlimit(resource.RLIMIT_NOFILE, (soft, hard))


@pytest.mark.parametrize("way", ["dash", "bash", "python"])
@pytest.mark.parametrize(("soft", "most", "then"), [(LOW, open_files.MOST, HARD), (LOW, 2000, 2000), (3000, 2000, 3000)], ids=["to the hard one", "not above the most", "never lowered"])
def test_the_limit_goes_up_to_the_hard_one(way: str, soft: int, most: int, then: int) -> None:
    by_shell = [way, *(word.replace(str(open_files.MOST), str(most)) for word in open_files.UNDER[1:]), sys.executable, "-c", SAY]
    argv = [sys.executable, "-c", BY_PYTHON, str(Path(open_files.__file__).parent), str(most)] if way == "python" else by_shell
    said = subprocess.run(argv, preexec_fn=under(soft), capture_output=True, text=True, check=True)
    assert (said.stdout.split(), said.stderr) == ([str(then), str(HARD)], "")


def test_a_system_that_refuses_the_higher_limit_gets_the_sure_one() -> None:
    mac = 'now=256; ulimit() { case "$1 $2" in "-Hn ") echo unlimited;; "-Sn ") echo $now;; *) [ "$2" -le 122880 ] && now=$2;; esac; }; '
    assert subprocess.run(["sh", "-c", f"{mac}{open_files.LINE}echo $now"], capture_output=True, text=True, check=True).stdout.split() == [str(open_files.SURE)]


def test_every_way_to_start_a_job_raises_it(tmp_path: Path) -> None:
    say = (sys.executable, "-c", SAY)
    work = Work(id="n-1", project="p", site="c", command=say, accelerators=("T4",), code=tmp_path, files=(), roots=(), names=(), python=(sys.executable,), repo=tmp_path,
                workdir=".", check=f"{sys.executable} -c '{SAY}'")
    there = work.at("/p", "/d")  # what every machine reached by ssh runs
    plan = packed.plan_of(work, check="", limit_s=60)  # Kaggle, and a machine that fetches its jobs
    here = [sys.executable, job_wrapper.__file__, "--sample", "0.2", "--", *say]
    for argv in (there.command, ["sh", "-c", there.check], plan["command"], ["sh", "-c", plan["steps"][-1][1]], here):
        said = subprocess.run(argv, preexec_fn=under(LOW), capture_output=True, text=True, check=True)
        assert f"{HARD} {HARD}" in said.stdout.splitlines()
    assert dataclasses.replace(work, check="").at("/p", "/d").check == ""  # no check: no step for one
