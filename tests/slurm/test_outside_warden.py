"""outside/warden.py: when a lent machine ends itself, and when it stops a command that leaves its accelerator unused."""

from __future__ import annotations

import os
from collections.abc import Callable
from pathlib import Path

import pytest
from outside.warden import Warden


@pytest.fixture
def there(tmp_path: Path) -> Callable[..., Warden]:
    """A machine whose clock is `there.now`; `touch` marks a file as changed at a time."""
    def make(**given: object) -> Warden:
        made = Warden(tmp_path, ends_at=10_000.0, unseen_s=3600.0, idle_s=900.0, use="use", give_back="go", clock=lambda: make.now,
                      shell=lambda line: make.asked.append(line) or make.says[line], stop=make.stopped.append)
        for name, value in given.items():
            setattr(made, name, value)
        return made

    def touch(name: str, at: float, text: str = "") -> None:
        (tmp_path / name).write_text(text)
        os.utime(tmp_path / name, (at, at))

    make.now, make.asked, make.says, make.stopped, make.touch = 0.0, [], {"use": "0\n", "go": ""}, [], touch
    touch("started", 0.0)
    return make


def gone_at(there: Callable[..., Warden], warden: Warden, until: float) -> float | None:
    while there.now < until:
        there.now += 20
        if warden.look():
            return there.now
    return None


def test_it_ends_itself_when_its_time_is_over_or_nobody_comes_for_the_results(there: Callable[..., Warden]) -> None:
    there.touch("pid", 0.0, "7")
    assert gone_at(there, there(idle_s=0.0), 20_000) == 10_000  # a command still at work has all of its time, seen or not
    there.now = 1000.0
    there.touch("exit", 1000.0, "0")
    assert gone_at(there, there(), 9_000) == 4600  # ended, and nobody came
    there.now = 1000.0
    there.touch("seen", 3000.0)
    assert gone_at(there, there(), 9_000) == 6600  # the driver's last look counts
    there.says["go"] = None
    assert gone_at(there, there(), 12_000) is None and there.asked.count("go") > 100  # refused: asked again and again


def test_files_that_stop_coming_do_not_keep_it_open(there: Callable[..., Warden]) -> None:
    assert gone_at(there, there(), 9_000) == 3600


def test_only_an_accelerator_that_is_never_used_for_the_whole_time_stops_the_command(there: Callable[..., Warden], tmp_path: Path) -> None:
    there.touch("pid", 0.0, "7")
    warden = there()
    for says, stopped in (("0\n40\n", []), (None, []), ("[N/A]\n", []), ("", []), ("0\n0\n", [7])):  # two cards; no answer is no proof
        there.says["use"] = says
        gone_at(there, warden, there.now + 1000)
        assert there.stopped == stopped, says
    assert (tmp_path / "idle").exists()
    gone_at(there, warden, there.now + 1000)
    assert there.stopped == [7]  # told once: it may be saving
    there.stopped.clear()
    (tmp_path / "idle").unlink()
    gone_at(there, there(idle_s=0.0), there.now + 2000)
    assert there.stopped == []
