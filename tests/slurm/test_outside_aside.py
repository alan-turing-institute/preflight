"""outside/aside.py: of a file that is rewritten all the time, only whole copies are made."""

from __future__ import annotations

import os
import shutil
import threading
import time
from collections import namedtuple
from pathlib import Path
from typing import BinaryIO

import pytest
from outside import aside

HALF = 50_000


@pytest.mark.parametrize("renamed", [False, True])
def test_a_file_rewritten_all_the_time_is_copied_whole_or_not_at_all(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, renamed: bool) -> None:
    (tmp_path / "out" / "d").mkdir(parents=True)
    monkeypatch.chdir(tmp_path / "out")
    monkeypatch.setattr(aside, "PROCESSES", str(os.getpid()))  # a look at all of a busy machine's takes longer than the pauses here
    done, name = threading.Event(), "./d/state"

    def write() -> None:
        turn = 0
        while not done.is_set():
            turn = (turn + 1) % 200
            with open(f"{name}.new" if renamed else name, "wb") as file:
                for _ in range(2):
                    file.write(bytes([turn]) * HALF)
                    file.flush()
                    time.sleep(0.02)
            if renamed:
                os.replace(f"{name}.new", name)
            time.sleep(0.04)

    writer = threading.Thread(target=write)
    writer.start()
    try:
        time.sleep(0.1)
        taken = []
        until = time.monotonic() + 10
        while len(taken) < 12 and time.monotonic() < until:
            if aside.whole(["./gone", name], tmp_path / "aside") == [name]:
                taken.append((tmp_path / "aside" / name).read_bytes())
            time.sleep(0.013)
    finally:
        done.set()
        writer.join()
    assert len(taken) == 12 and all(len(copy) == 2 * HALF and len(set(copy)) == 1 for copy in taken)


def test_a_copy_never_takes_the_room_the_command_needs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    Path("big").write_bytes(b"x" * 1000)
    Path("small").touch()
    monkeypatch.setattr(aside, "BATCH", 1)
    room = namedtuple("room", "free")
    for free, copied in ((1999, ["small"]), (2000, ["big", "small"])):
        monkeypatch.setattr(aside.shutil, "disk_usage", lambda _, free=free: room(free))
        assert aside.whole(["big", "small"], tmp_path / "aside") == copied
        assert (tmp_path / "aside" / "big").exists() == ("big" in copied)


def test_one_that_is_written_to_during_its_copy_is_left_for_the_next_time(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    Path("file").write_text("one")
    copyfileobj = shutil.copyfileobj

    def slow(source: BinaryIO, made: BinaryIO) -> None:
        copyfileobj(source, made)
        Path("file").write_text("other")

    monkeypatch.setattr(aside.shutil, "copyfileobj", slow)
    assert aside.whole(["file"], tmp_path / "aside") == [] and not (tmp_path / "aside" / "file").exists()
