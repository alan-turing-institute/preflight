#!/usr/bin/env python3
"""What the machine it runs on is made of, and how fast it is: the short job behind the Specifications page.

    measure.py [--torch-python PATH] [--gpu] [--out DIR]

It prints one line, `MEASURED {json}`, and with `--out` writes the same to `DIR/measured.json`. `measuring.py` queues it and
`specs.py` reads what it says. It holds one GPU (`--gpu`) and up to `CORES` cores, and takes about a minute. The GPU is held while the
cores are timed too: where both share one memory, another job on the GPU takes it from them (GB10, 24 December 2026: 8 cores copied
41 GB/s beside a GPU job and 140 GB/s without one).

It runs on machines of any kind, under the Python they have: Python 3.8 or newer, the standard library only, no import of these
tools. The training steps are timed by a second process, under the Python there that has PyTorch (`--torch-python`, else this one,
else `python3`). Without PyTorch the facts and the memory's speed are still told, and what is missing.

On the cores each trains its own part of the small set, one process on one core, as studies on processors are run. One process with a
thread on each core says little of a machine: on so small a set the threads mostly wait for each other (GB10, 24 December 2026: 8
threads took from 17 to 68 ms a step, one alone 41).

Every time is the best of `ROUNDS` rounds, as the STREAM benchmark reports it: others may be working on the machine, and the best
round is the least disturbed. `spread` is the slowest round over the best one, at its largest.
"""

import argparse
import ctypes
import json
import multiprocessing
import os
import re
import shutil
import subprocess
import sys
import threading
import time

SCHEMA = 1
MARK = "MEASURED "
RESULT = "measured.json"
#: So that a processor figure of one machine can be set beside another's: the same number of cores everywhere, or all where a job
#: gets fewer.
CORES = 8
ROUNDS = 5
#: Whether a program can be kept on a core. macOS has no way to, so single cores are not timed there.
PINS = hasattr(os, "sched_setaffinity")
#: Prints the version of the PyTorch a Python has, without loading it; fails when it has none.
TORCH_PACKAGE = 'import importlib.metadata as m; print(m.version("torch"))'
#: What `nvidia-smi` is asked about each GPU; `gpu_jobs.parse_cards` reads the answer.
CARDS_QUERY = ("--query-gpu=name,memory.total,driver_version", "--format=csv,noheader,nounits")
#: The commands whose output `specs.facts` reads, by name. English, whatever the language there.
FACTS = {
    "cores": ("env", "LC_ALL=C", "lscpu", "-p=CPU,CORE,SOCKET,MAXMHZ"),
    "lscpu": ("env", "LC_ALL=C", "lscpu"),
    "memory": ("head", "-1", "/proc/meminfo"),
    "cards": ("nvidia-smi", *CARDS_QUERY),
    "devices": ("env", "LC_ALL=C", "lspci"),
    # macOS, where none of the others answers
    "mac": ("sysctl", "machdep.cpu.brand_string", "hw.memsize", "hw.perflevel0.physicalcpu", "hw.perflevel1.physicalcpu"),
    "mac_gpu": ("system_profiler", "SPDisplaysDataType"),
}
FACT_WAIT_S = 20
#: Importing PyTorch from a network disk may take a minute by itself.
TIMING_WAIT_S = 900
#: Two sets of networks, each trained together as one batch: (networks, nodes a layer, rows each, inputs, layers).
SMALL, LARGE = (240, 64, 256, 16, 2), (12, 512, 4096, 64, 4)
#: Steps a core trains before it is timed, and in each round.
WARM_STEPS, CORE_STEPS = 10, 40
#: Larger than any processor's cache, small beside any machine's memory.
COPY_BYTES = 512 * 2**20
COPY_PASSES = 8
TRIAD_NUMBERS = 2**27


def told(argv, wait=FACT_WAIT_S):
    """What a command printed, "" when it is missing, fails or hangs."""
    try:
        done = subprocess.run(argv, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL, timeout=wait, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return ""
    return done.stdout.decode(errors="replace") if done.returncode == 0 else ""


def cores_table(text):
    """{CPU number: (core, socket, top speed in MHz or 0)} from `FACTS["cores"]`."""
    found = {}
    for line in text.splitlines():
        words = line.split(",")
        if line[:1].isdigit() and len(words) >= len(("cpu", "core", "socket", "MHz")):
            found[int(words[0])] = (words[1], words[2], int(float(words[3] or 0)))
    return found


def kinds(speeds):
    """{speed: the top speed of its kind}: cores within a tenth of each other are of one kind, though the makers give each its own limit."""
    found, top = {}, None
    for mhz in sorted(set(speeds), reverse=True):
        top = mhz if top is None or mhz < 0.9 * top else top
        found[mhz] = top
    return found


def chosen(held, table):
    """The CPUs to time: the fastest of those held, a second thread of the same core last, `CORES` at most."""
    seen, order = {}, []
    for cpu in sorted(held):
        core, socket, mhz = table.get(cpu, (cpu, "", 0))
        nth = seen[core, socket] = seen.get((core, socket), 0) + 1
        order.append((nth, -mhz, cpu))
    return [cpu for _, _, cpu in sorted(order)][:CORES]


def one_of_each(held, table):
    """{top speed of a kind in MHz: a CPU of that kind}, of the CPUs held; one entry where the cores are alike."""
    kind = kinds(mhz for _, _, mhz in table.values())
    return {kind.get(table.get(cpu, ("", "", 0))[2], 0): cpu for cpu in sorted(held, reverse=True)}


def copy_speed(threads):
    """Bytes read and written each second when `threads` threads copy at once, each its own part (decimal GB/s)."""
    part, clock = COPY_BYTES // threads, []
    buffers = [(ctypes.create_string_buffer(part), ctypes.create_string_buffer(part)) for _ in range(threads)]
    for pair in buffers:
        for buffer in pair:
            ctypes.memset(buffer, 1, part)  # memory that was never written is not there yet
    # the gate itself takes the time, before it lets anybody through: a thread of its own would start its clock late on busy cores
    gate = threading.Barrier(threads, action=lambda: clock.append(time.perf_counter()))

    def work(source, target):
        for _ in range(ROUNDS):
            gate.wait()
            for _ in range(COPY_PASSES):
                ctypes.memmove(target, source, part)  # ctypes lets the other threads run meanwhile
            gate.wait()

    team = [threading.Thread(target=work, args=pair, daemon=True) for pair in buffers]
    for one in team:
        one.start()
    for one in team:
        one.join()
    best = min(end - began for began, end in zip(clock[::2], clock[1::2]))  # noqa: B905 - Python 3.9 has no `strict`
    return 2 * part * threads * COPY_PASSES / best / 1e9


# -- under the Python that has PyTorch ----------------------------------------------------------------------------------


class Stopwatch:
    """Times a step in rounds and keeps the largest spread it saw."""

    def __init__(self, settle):
        self.settle, self.spread = settle, 1.0

    def best(self, step, warm, steps):
        """Milliseconds a step takes in the best of `ROUNDS` rounds."""
        for _ in range(warm):
            step()
        took = []
        for _ in range(ROUNDS):
            self.settle()
            began = time.perf_counter()
            for _ in range(steps):
                step()
            self.settle()
            took.append((time.perf_counter() - began) / steps * 1e3)
        self.spread = max(self.spread, max(took) / min(took))
        return min(took)


def training(torch, device, shape):
    """One training step of a set of networks: forward, backward, Adam, in float32 and not compiled."""
    count, width, rows, inputs, layers = shape
    torch.manual_seed(0)
    sizes = [inputs] + [width] * layers + [1]
    weights = [torch.nn.Parameter(torch.randn(count, a, b, device=device) / a**0.5) for a, b in zip(sizes, sizes[1:])]  # noqa: B905 - unequal on purpose
    biases = [torch.nn.Parameter(torch.zeros(count, 1, b, device=device)) for b in sizes[1:]]
    x, y = torch.randn(count, rows, inputs, device=device), torch.randn(count, rows, 1, device=device)
    adam = torch.optim.Adam(weights + biases, lr=1e-3)

    def step():
        h = x
        for i, (weight, bias) in enumerate(zip(weights, biases)):  # noqa: B905 - Python 3.9 has no `strict`
            h = torch.baddbmm(bias.expand(-1, rows, -1), h, weight)
            if i < len(weights) - 1:
                h = torch.relu(h)
        loss = ((h - y) ** 2).mean((1, 2)).sum()
        adam.zero_grad(set_to_none=True)
        loss.backward()
        adam.step()

    return step


def gpu_here(torch):
    """(what PyTorch calls the kind of GPU, its name), the first "" when it can use none."""
    if torch.cuda.is_available():
        return "cuda", torch.cuda.get_device_name()
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps", told(FACTS["mac"][:1] + ("-n", "machdep.cpu.brand_string")).strip() + " GPU"
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        return "xpu", torch.xpu.get_device_name()
    return "", ""


def time_gpu(torch, device, name):
    watch = Stopwatch(getattr(torch, device).synchronize)
    found = {"name": name, "small_ms": watch.best(training(torch, device, SMALL), 20, 100),
             "large_ms": watch.best(training(torch, device, LARGE), 10, 20)}
    a, b, c = (torch.ones(TRIAD_NUMBERS, device=device) for _ in range(3))
    ms = watch.best(lambda: torch.add(b, c, alpha=3.0, out=a), 3, 10)
    return dict(found, gb_s=3 * a.element_size() * TRIAD_NUMBERS / ms / 1e6, spread=watch.spread)


def together(cpus, networks):
    """(milliseconds a step, spread) when each of `cpus` trains `networks` small networks of its own, all at once. Never in a process that has
    loaded PyTorch: it sets itself up for the cores it sees when it loads, and tied to one of eight afterwards a step took 17 ms instead
    of 4 (GB10, 24 December 2026)."""
    fork = multiprocessing.get_context("fork")
    gate = fork.Barrier(len(cpus) + 1)

    def work(cpu):
        os.sched_setaffinity(0, {cpu})
        import torch

        torch.set_num_threads(1)
        step = training(torch, "cpu", (networks, *SMALL[1:]))
        for _ in range(WARM_STEPS):
            step()
        for _ in range(ROUNDS):
            gate.wait(TIMING_WAIT_S)  # the others may still be loading PyTorch
            for _ in range(CORE_STEPS):
                step()
            gate.wait(FACT_WAIT_S)

    team = [fork.Process(target=work, args=(cpu,), daemon=True) for cpu in cpus]
    for one in team:
        one.start()
    took = []
    for _ in range(ROUNDS):
        gate.wait(TIMING_WAIT_S)
        began = time.perf_counter()
        gate.wait(TIMING_WAIT_S)
        took.append((time.perf_counter() - began) / CORE_STEPS * 1e3)
    for one in team:
        one.join()
    return min(took), max(took) / min(took)


def time_cores(cpus, kinds):
    """The small set shared out over `cpus`, and what one core of each kind (`one_of_each`) takes for the share it has when there are
    `CORES`."""
    ms, spread = together(cpus, SMALL[0] // len(cpus))
    one = {str(mhz): together([cpu], SMALL[0] // CORES) for mhz, cpu in sorted(kinds.items(), reverse=True)}
    return {"cores": len(cpus), "small_ms": ms, "one_core_ms": {mhz: ms for mhz, (ms, _) in one.items()},
            "spread": max([spread] + [spread for _, spread in one.values()])}


def timings(asked):
    """What the second process prints: `asked` is its `cpus`, `kinds` and whether a GPU is held."""
    # the cores first, before PyTorch is loaded here (`together`)
    cores = time_cores(asked["cpus"], {int(mhz): cpu for mhz, cpu in asked["kinds"].items()}) if PINS else None
    import torch

    found = {"torch": torch.__version__, **({"cpu": cores} if cores else {})}
    if asked["gpu"]:
        device, name = gpu_here(torch)
        if device:
            found["gpu"] = time_gpu(torch, device, name)
        else:
            found["problem"] = "the PyTorch there cannot use the GPU"
    return found


# -- the job ------------------------------------------------------------------------------------------------------------


def with_torch(named):
    """The Python to time with, "" when none of those it may be has PyTorch."""
    for python in [os.path.expanduser(named)] if named else [sys.executable, shutil.which("python3") or ""]:
        if python and told([python, "-c", TORCH_PACKAGE], TIMING_WAIT_S):
            return python
    return ""


def timed(python, asked):
    """The second process's figures, or the reason there are none."""
    try:
        done = subprocess.run([python, os.path.abspath(__file__), "--timings", json.dumps(asked)], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                              stdin=subprocess.DEVNULL, timeout=TIMING_WAIT_S, check=False)
    except subprocess.TimeoutExpired:
        return {"problem": "timing it took more than %d minutes" % (TIMING_WAIT_S // 60)}
    line = next((line for line in done.stdout.decode(errors="replace").splitlines() if line.startswith(MARK)), "")
    if done.returncode or not line:
        said = done.stderr.decode(errors="replace").strip().splitlines()
        # a worker that dies leaves the others waiting, and what they say of it comes last
        said = [line for line in said if re.match(r"\w*(Error|Exception)\b", line) and not line.startswith("threading.")] or said
        return {"problem": "timing it failed: %s" % (said[-1][-300:] if said else "exit %d" % done.returncode)}
    return json.loads(line[len(MARK):])


def measure(named, gpu, run):
    facts = {name: told(argv) for name, argv in FACTS.items()}
    held, table = os.sched_getaffinity(0) if PINS else set(range(os.cpu_count() or 1)), cores_table(facts["cores"])
    cpus = chosen(held, table)
    found = {"schema": SCHEMA, "run": run, "at": time.time(), "host": os.uname().nodename, "facts": facts}
    if PINS:
        os.sched_setaffinity(0, cpus)
    found["copy"] = {"cores": len(cpus), "gb_s": copy_speed(len(cpus))}
    if PINS:
        os.sched_setaffinity(0, held)
    python = with_torch(named)
    if not python:
        return dict(found, problem="no PyTorch in %s there" % (named or "python3"))
    return dict(found, python=python, torch_package=told([python, "-c", TORCH_PACKAGE], TIMING_WAIT_S).strip(), **timed(python, {"cpus": cpus, "kinds": one_of_each(held, table), "gpu": gpu}))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--torch-python", default="", metavar="PATH", help="the Python here that has PyTorch (default: this one, else python3)")
    parser.add_argument("--gpu", action="store_true", help="time the GPU this job holds")
    parser.add_argument("--out", default="", metavar="DIR", help="write the result there as well")
    parser.add_argument("--run", default="", metavar="WORD", help="repeated in the result, so that it is known which job it is of")
    parser.add_argument("--timings", default="", help=argparse.SUPPRESS)
    asked = parser.parse_args()
    if asked.timings:
        print(MARK + json.dumps(timings(json.loads(asked.timings))))
        return 0
    line = json.dumps(measure(asked.torch_python, asked.gpu, asked.run))
    if asked.out:
        os.makedirs(asked.out, exist_ok=True)
        with open(os.path.join(asked.out, RESULT + ".part"), "w", encoding="utf-8") as handle:
            handle.write(line)
        os.replace(handle.name, os.path.join(asked.out, RESULT))
    print(re.sub(r"[^\x20-\x7e]", "?", MARK + line), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
