"""outside/warden.py: when a lent machine ends itself, and when it stops a command that leaves its accelerator unused."""

from __future__ import annotations

import os
import shutil
import subprocess
import time
from collections.abc import Callable
from pathlib import Path

import pytest
from outside.warden import Warden, copies

HERE = os.getpid()  # a process that lives, for the command's


@pytest.fixture
def there(tmp_path: Path) -> Callable[..., Warden]:
    """A machine whose clock is `there.now`; `touch` marks a file as changed at a time."""
    def make(**given: object) -> Warden:
        made = Warden(tmp_path, ends_at=10_000.0, copy_s=2000.0, start_s=5000.0, unseen_s=3600.0, idle_s=900.0, use="use", give_back="go", clock=lambda: make.now,
                      shell=lambda line: make.asked.append(line) or make.says[line], stop=make.stopped.append, copies=lambda: make.copies(make.now))
        for name, value in given.items():
            setattr(made, name, value)
        return made

    def touch(name: str, at: float, text: str = "") -> None:
        (tmp_path / name).write_text(text)
        os.utime(tmp_path / name, (at, at))

    make.now, make.asked, make.says, make.stopped, make.touch, make.copies = 0.0, [], {"use": "0\n", "go": ""}, [], touch, lambda _: {}
    touch("started", 0.0)
    return make


def gone_at(there: Callable[..., Warden], warden: Warden, until: float) -> float | None:
    while there.now < until:
        there.now += 20
        if warden.look():
            return there.now
    return None


def test_it_ends_itself_when_its_time_is_over_or_nobody_comes_for_the_results(there: Callable[..., Warden]) -> None:
    there.touch("pid", 0.0, str(HERE))
    assert gone_at(there, there(idle_s=0.0), 20_000) == 10_000  # a command still at work has all of its time, seen or not
    there.now = 1000.0
    there.touch("exit", 1000.0, "0")
    assert gone_at(there, there(), 9_000) == 4600  # ended, and nobody came
    there.now = 1000.0
    there.touch("seen", 3000.0)
    assert gone_at(there, there(), 9_000) == 6600  # the driver's last look counts
    there.says["go"] = None
    assert gone_at(there, there(), 12_000) is None and there.asked.count("go") > 100  # refused: asked again and again


def test_before_the_command_starts_it_waits_for_as_long_as_a_set_up_may_take(there: Callable[..., Warden]) -> None:
    assert gone_at(there, there(), 9_000) == 5000


def test_a_command_that_died_without_its_code_does_not_keep_it_open(there: Callable[..., Warden], tmp_path: Path) -> None:
    there.touch("pid", 0.0, str(HERE))
    warden = there(idle_s=0.0)
    assert gone_at(there, warden, 6000) is None
    (tmp_path / "pid").write_text("999999999")  # no such process
    assert gone_at(there, warden, 9_990) == 9600  # an hour from when it was last seen at work


@pytest.mark.parametrize(("stops_at", "gone"), [(4000.0, 9000), (9_990.0, 10_120), (10_500.0, 10_620), (20_000.0, 12_000)])
def test_only_a_copy_that_moves_holds_it_and_not_for_ever(there: Callable[..., Warden], stops_at: float, gone: int) -> None:
    there.copies = lambda now: {"5": str(min(now, stops_at))}  # it hangs from then on, its other end gone
    assert gone_at(there, there(), 20_000) == gone


def test_the_copies_of_this_machine_are_seen_to_move(tmp_path: Path) -> None:
    (tmp_path / "big").write_bytes(os.urandom(2_000_000))
    copy = subprocess.Popen([shutil.which("rsync") or "rsync", "--bwlimit=500", str(tmp_path / "big"), str(tmp_path / "there")])
    try:
        until = time.monotonic() + 5
        while (str(copy.pid) not in (first := copies()) or copies()[str(copy.pid)] == first[str(copy.pid)]) and time.monotonic() < until:
            time.sleep(0.05)
        assert time.monotonic() < until
    finally:
        copy.kill()
        copy.wait()


def test_only_an_accelerator_that_is_never_used_for_the_whole_time_stops_the_command(there: Callable[..., Warden], tmp_path: Path) -> None:
    there.touch("pid", 0.0, str(HERE))
    warden = there()
    for says, stopped in (("0\n40\n", []), (None, []), ("[N/A]\n", []), ("", []), ("0\n0\n", [HERE])):  # two cards; no answer is no proof
        there.says["use"] = says
        gone_at(there, warden, there.now + 1000)
        assert there.stopped == stopped, says
    assert (tmp_path / "idle").exists()
    gone_at(there, warden, there.now + 1000)
    assert there.stopped == [HERE]  # told once: it may be saving
    there.stopped.clear()
    (tmp_path / "idle").unlink()
    gone_at(there, there(idle_s=0.0), there.now + 2000)
    assert there.stopped == []
