#!/usr/bin/env python3
"""Start a job's container with exactly the GPUs slurm gave the job, and the job's label, or refuse.

    slurm/gpu_container.py [--slurm] [--share-host] [--no-gpu] [--dry-run] [--runtime podman|docker] -- RUN-OPTIONS IMAGE [COMMAND...]

Without cgroup device fencing (a user-mode install) a job's GPUs are only what slurm puts in its environment, so a container
the job starts by hand with `--device nvidia.com/gpu=0` uses card 0 whatever the job was given. This is the one way a job
starts a container: it reads the job's GPUs (`SLURM_STEP_GPUS`, else `SLURM_JOB_GPUS`, else `CUDA_VISIBLE_DEVICES`), gives the
container those cards and no others (podman: `--device nvidia.com/gpu=<i>`, CDI; docker: `--gpus '"device=<i>,<j>"'`), sets the
container's own `CUDA_VISIBLE_DEVICES` to the cards' numbers inside it, and labels it `slurm-job=<id>` so the epilog stops it when
the job ends (rootless podman's conmon keeps a container outside the job's process tree, so slurm's own kill never reaches it).

It refuses: to run outside a slurm job; a job that holds no GPU but asks for one (`--device nvidia.com/gpu=...`, `--gpus`,
NVIDIA_VISIBLE_DEVICES); a hand-given device list that differs from the job's.

`--slurm` adds what a container needs to call this slurm's commands (the press's barrier runs `squeue` inside its image):
`Layout.container_slurm_options`, with its SELinux reason. `--share-host` adds `--ipc host --pid host` (NCCL between a job's tasks).
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent / "install"))

import gpu_jobs  # noqa: E402 - path set just above
import site_config  # noqa: E402
from site_config import ContainerRuntime  # noqa: E402

#: The docker/podman options that hand a container GPUs or name which ones, and the variables that do the same.
GPU_OPTIONS = ("--device", "--gpus")
GPU_VARIABLES = ("NVIDIA_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES")
_CDI_GPU = re.compile(r"nvidia\.com/gpu=(.+)")
_DEV_NODE = re.compile(r"/dev/nvidia(\d+)")
ALL = "all"


class Refused(Exception):
    """The container is not started; `problems` lists every reason together."""

    def __init__(self, problems: list[str]):
        super().__init__("\n".join(problems))
        self.problems = problems


def _ids(spec: str) -> list[int]:
    """Whole numbers from a slurm list such as "0,2" or "0-3"."""
    return site_config.cpu_ids(spec)


def held_gpus(environ: Mapping[str, str], node: site_config.Node | None) -> list[int]:
    """The indices of the GPUs this job or step holds: `SLURM_STEP_GPUS`, else `SLURM_JOB_GPUS` (slurm's own record), else
    `CUDA_VISIBLE_DEVICES` (indices, or uuids resolved through the site file's node). Empty: the job holds none."""
    for name in ("SLURM_STEP_GPUS", "SLURM_JOB_GPUS"):
        if environ.get(name, "").strip():
            return _ids(environ[name].strip())
    wanted = [item.strip() for item in environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if item.strip()]
    by_uuid = {gpu.uuid: gpu.index for gpu in (node.gpus if node else ())}
    out = []
    for item in wanted:
        if item.isdigit():
            out.append(int(item))
        elif item in by_uuid:
            out.append(by_uuid[item])
        else:
            raise Refused([f"CUDA_VISIBLE_DEVICES names {item!r}, which is neither a GPU number nor one of the node's uuids in the site file"])
    return out


def given_by_hand(args: Sequence[str]) -> tuple[list[tuple[str, set[int] | None]], list[str]]:
    """The GPU requests among the container's own options, as (the option, the cards it names; None = all), and the options
    left once those are taken out. Recognised: `--device nvidia.com/gpu=...`, `--device /dev/nvidiaN`, `--gpus ...`, and
    `-e/--env NVIDIA_VISIBLE_DEVICES=...` / `CUDA_VISIBLE_DEVICES=...`."""
    asked: list[tuple[str, set[int] | None]] = []
    kept: list[str] = []
    rest = list(args)
    while rest:
        arg = rest.pop(0)
        name, equals, inline = arg.partition("=") if arg.startswith("--") else (arg, "", "")
        if arg in ("-e", "--env") or name == "--env":
            value = inline if equals else (rest.pop(0) if rest else "")
            key, _, spec = value.partition("=")
            if key in GPU_VARIABLES:
                asked.append((f"{key}={spec}", _cards(spec)))
            else:
                kept += [arg, value] if not equals else [f"--env={value}"]
        elif name in GPU_OPTIONS:
            value = inline if equals else (rest.pop(0) if rest else "")
            if name == "--gpus" or _CDI_GPU.fullmatch(value) or _DEV_NODE.fullmatch(value):
                counted = name == "--gpus" and value.strip("'\"").isdigit()  # `--gpus 2` is a count: it names no card
                asked.append((f"{name} {value}", None if counted else _cards(value)))
            else:
                kept += [arg, value] if not equals else [f"{name}={value}"]
        else:
            kept.append(arg)
    return asked, kept


def _cards(spec: str) -> set[int] | None:
    """The card numbers a GPU request names; None for all (or a count, which names no card)."""
    spec = spec.strip().strip("'\"")
    for pattern in (_CDI_GPU, _DEV_NODE):
        if found := pattern.fullmatch(spec):
            spec = found[1]
    spec = re.sub(r"^device=", "", spec)
    if spec.lower() in (ALL, "") or not re.fullmatch(r"[\d,\- ]+", spec):
        return None
    return set(_ids(spec.replace(" ", "")))


def gpu_flags(runtime: ContainerRuntime, cards: Sequence[int]) -> list[str]:
    """The runtime's options that hand the container these cards (podman: CDI devices; docker: the quoted `device=` list that
    docker's CSV parser needs, per NVIDIA's container-toolkit documentation)."""
    if runtime is ContainerRuntime.PODMAN:
        return [x for i in cards for x in ("--device", f"nvidia.com/gpu={i}")]
    return ["--gpus", '"device=' + ",".join(map(str, cards)) + '"']


def plan(args: Sequence[str], environ: Mapping[str, str], site: site_config.Site, runtime: ContainerRuntime, *, slurm: bool = False,
         share_host: bool = False, no_gpu: bool = False) -> list[str]:
    """The full `run` command for a job's container, or `Refused` listing every reason."""
    node = site_config.gpu_node(site)
    problems: list[str] = []
    job = environ.get("SLURM_JOB_ID", "")
    if not job:
        problems.append("this is not a slurm job (SLURM_JOB_ID is not set): never start GPU work outside slurm; submit it with submit.py")
    try:
        held = held_gpus(environ, node)
    except Refused as refused:
        problems += refused.problems
        held = []
    asked, rest = given_by_hand(args)
    every = {gpu.index for gpu in node.gpus} if node else set()
    if not held:
        problems += [f"{what}: this job holds no GPU, so its container may use none (submit it with --gpus)" for what, _ in asked]
    elif asked and set().union(*(every if cards is None else cards for _, cards in asked)) != set(held):
        problems.append(f"{', '.join(what for what, _ in asked)} differs from the job's GPUs {','.join(map(str, held))}: leave GPU options "
                        "out, this helper hands the container exactly the GPUs slurm gave the job")
    if slurm:
        try:
            _ = layout_for(site).container_slurm_options(runtime)
        except ValueError as error:
            problems.append(str(error))
    if problems:
        raise Refused(problems)
    cards = [] if no_gpu else sorted(held)
    command = [runtime.value, "run", *([] if "--rm" in rest else ["--rm"]), "--label", f"{gpu_jobs.JOB_LABEL}={job}",
               *([] if any(a.startswith("lifecycle=") for a in rest) else ["--label", "lifecycle=ephemeral"]),
               *(gpu_flags(runtime, cards) if cards else []), *(["-e", "CUDA_VISIBLE_DEVICES=" + ",".join(map(str, range(len(cards))))] if cards else []),
               *(layout_for(site).container_slurm_options(runtime) if slurm else []),
               *(["--ipc", "host", "--pid", "host"] if share_host else []), *rest]
    return command


def layout_for(site: site_config.Site):
    import layouts  # noqa: PLC0415 - slurm/install/, found through the path set above

    return layouts.layout_for(site)


def main(argv: list[str] | None = None, environ: Mapping[str, str] | None = None, execute=os.execvp) -> int:
    argv = sys.argv[1:] if argv is None else argv
    head, _, tail = (argv[: argv.index("--")], "--", argv[argv.index("--") + 1:]) if "--" in argv else (argv, "", [])
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runtime", choices=[r.value for r in ContainerRuntime])
    parser.add_argument("--slurm", action="store_true", help="the container calls this slurm's commands (user mode, podman)")
    parser.add_argument("--share-host", action="store_true", help="--ipc host --pid host, for NCCL between a job's tasks")
    parser.add_argument("--no-gpu", action="store_true", help="start the container without the job's GPUs")
    parser.add_argument("--dry-run", action="store_true", help="print the command, start nothing")
    arguments = parser.parse_args(head)
    if not tail:
        parser.error("give the container's run options, the image and its command after --")
    site = gpu_jobs.load_site()
    runtime = ContainerRuntime(arguments.runtime) if arguments.runtime else site.user.container_runtime
    try:
        command = plan(tail, os.environ if environ is None else environ, site, runtime, slurm=arguments.slurm,
                       share_host=arguments.share_host, no_gpu=arguments.no_gpu)
    except Refused as refused:
        for problem in refused.problems:
            print(f"[gpu_container] REFUSED: {problem}", file=sys.stderr)
        return 1
    if arguments.dry_run:
        print(" ".join(command))
        return 0
    execute(command[0], command)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
