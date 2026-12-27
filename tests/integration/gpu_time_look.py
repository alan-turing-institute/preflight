"""Ten seconds of GPU work on a machine that fetches its own jobs, with what `gpu_time.used` says before, while and after it, and of a process
that uses none. For a kind of machine that is new to the pool: the unused-GPU stop rests on that figure rising with use and standing still without.

    python3 gpu_time_look.py RESULT_FILE        with the Python of a PyTorch that knows the GPU there
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "slurm" / "outside"))

import gpu_time  # noqa: E402 - path set just above
import torch  # noqa: E402

SPELL_S, SIZE = 2.0, 2000


def main(result: Path) -> None:
    mine, lines = os.getpgid(0), []

    def look(what: str, group: int = mine) -> None:
        at = time.perf_counter()
        figure = gpu_time.used(group)
        lines.append(f"{what}: {figure} (the look took {time.perf_counter() - at:.2f} s)")

    look("nothing used yet")
    device = "mps" if torch.backends.mps.is_available() else "xpu" if torch.xpu.is_available() else "cpu"
    x = torch.randn(SIZE, SIZE, device=device)
    for _ in range(3):
        until = time.perf_counter() + SPELL_S
        while time.perf_counter() < until:
            x = torch.tanh(x @ x / SIZE)
            x.sum().item()
        look(f"{SPELL_S:g} s of work on {device}")
    for _ in range(2):
        time.sleep(SPELL_S)
        look(f"{SPELL_S:g} s of rest")
    with subprocess.Popen(["sleep", "30"], start_new_session=True) as other:
        time.sleep(0.5)
        look("a process that uses none", other.pid)
        other.kill()
    result.parent.mkdir(parents=True, exist_ok=True)
    result.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
