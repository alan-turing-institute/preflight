"""The helper a job starts its container with: exactly the job's GPUs, the job's label, and refusals for the rest."""

from __future__ import annotations

import tomllib
from pathlib import Path

import pytest

import gpu_container
import site_config
from site_config import ContainerRuntime

FIXTURE = Path(__file__).parent / "fixtures" / "user_mode" / "site_gpu01.toml"
SITE = site_config.load(FIXTURE)
IMAGE = ["docker.io/pytorch/pytorch:2.10.0-cuda12.6-cudnn9-runtime", "python", "-c", "print(1)"]
JOB = {"SLURM_JOB_ID": "77", "SLURM_JOB_GPUS": "1,3"}
PODMAN, DOCKER = ContainerRuntime.PODMAN, ContainerRuntime.DOCKER


def plan(args, environ=JOB, runtime=PODMAN, **kwargs):
    return gpu_container.plan(args, environ, SITE, runtime, **kwargs)


def test_podman_gets_exactly_the_jobs_cards_the_job_label_and_the_numbers_they_have_inside():
    assert plan(["-v", "/data:/data", *IMAGE]) == [
        "podman", "run", "--rm", "--label", "slurm-job=77", "--label", "lifecycle=ephemeral",
        "--device", "nvidia.com/gpu=1", "--device", "nvidia.com/gpu=3", "-e", "CUDA_VISIBLE_DEVICES=0,1", "-v", "/data:/data", *IMAGE]


def test_docker_gets_the_quoted_device_list_its_csv_parser_needs():
    command = plan(IMAGE, runtime=DOCKER)
    assert command[:2] == ["docker", "run"] and ["--gpus", '"device=1,3"'] == command[command.index("--gpus"):command.index("--gpus") + 2]


def test_the_step_and_the_uuid_forms_name_the_same_cards():
    assert plan(IMAGE, {**JOB, "SLURM_STEP_GPUS": "2"})[7:9] == ["--device", "nvidia.com/gpu=2"]  # a task's own card beats the job's
    node = site_config.gpu_node(SITE)  # the site file's uuids: GPU-0 .. GPU-3
    assert gpu_container.held_gpus({"CUDA_VISIBLE_DEVICES": "GPU-1,3"}, node) == [1, 3]
    with pytest.raises(gpu_container.Refused, match="neither a GPU number nor one of the node's uuids"):
        gpu_container.held_gpus({"CUDA_VISIBLE_DEVICES": "GPU-zzz"}, node)


def test_a_hand_given_list_that_matches_is_replaced_one_that_differs_is_refused_with_every_reason():
    same = plan(["--device", "nvidia.com/gpu=1", "--device=nvidia.com/gpu=3", "-e", "CUDA_VISIBLE_DEVICES=1,3", *IMAGE])
    assert same.count("nvidia.com/gpu=1") == 1 and same.count("CUDA_VISIBLE_DEVICES=0,1") == 1  # the helper's own, once
    with pytest.raises(gpu_container.Refused) as refused:
        plan(["--device", "nvidia.com/gpu=0", "-e", "NVIDIA_VISIBLE_DEVICES=all", "--gpus", "2", *IMAGE])
    [problem] = refused.value.problems  # one reason naming every request: together they are all four cards, not the job's two
    assert all(request in problem for request in ("--device nvidia.com/gpu=0", "NVIDIA_VISIBLE_DEVICES=all", "--gpus 2"))
    assert "differs from the job's GPUs 1,3" in problem
    with pytest.raises(gpu_container.Refused, match="differs"):
        plan(["--device", "nvidia.com/gpu=1", *IMAGE])  # one of the job's two cards is still not the job's cards
    every = {"SLURM_JOB_ID": "9", "SLURM_JOB_GPUS": "0-3"}  # a job holding every card may say "all"
    assert plan(["-e", "NVIDIA_VISIBLE_DEVICES=all", *IMAGE], every)[-4:] == IMAGE


def test_a_job_with_no_gpu_may_not_ask_for_one_and_nothing_starts_outside_slurm():
    with pytest.raises(gpu_container.Refused, match="this job holds no GPU"):
        plan(["--device", "nvidia.com/gpu=0", *IMAGE], {"SLURM_JOB_ID": "1"})
    cpu = plan(IMAGE, {"SLURM_JOB_ID": "1"})  # a CPU container of a CPU job: labelled, no card
    assert "--device" not in cpu and "CUDA_VISIBLE_DEVICES" not in " ".join(cpu) and "slurm-job=1" in cpu
    with pytest.raises(gpu_container.Refused, match="never start GPU work outside slurm"):
        plan(IMAGE, {})
    assert "--device" not in plan(IMAGE, JOB, no_gpu=True)  # a job may start a container without its cards


def test_options_that_show_the_container_other_cards_or_relabel_it_are_refused_together_with_their_remedies():
    every_escape = ["--privileged", "-v", "/dev:/dev", "--volume=/dev/nvidia0:/x", "--mount", "type=bind,src=/dev/dri,dst=/dev/dri",
                    "--device", "/dev/nvidia3:/dev/nvidia3:rwm", "--label", "slurm-job=999", "-l=slurm-job", *IMAGE]
    with pytest.raises(gpu_container.Refused) as refused:
        plan(every_escape)
    problems = " | ".join(refused.value.problems)
    assert len(refused.value.problems) == 4  # privileged, the mounts, the device node, the label: one reason each, all at once
    for named in ("--privileged", "/dev, /dev/dri, /dev/nvidia0", "--device /dev/nvidia3:/dev/nvidia3:rwm", "slurm-job label of your own"):
        assert named in problems, named
    for form in (["--privileged=true"], ["-v/dev:/dev"], ["--volume", "/dev/nvidiactl:/dev/nvidiactl:ro"], ["--device=/dev"]):
        with pytest.raises(gpu_container.Refused):
            plan([*form, *IMAGE])
    assert plan(["-v", "/dev/shm:/dev/shm", "-l", "team=a", "--label=slurm-jobs=1", "-v", "/data:/dev-data", "--privileged=false",
                 *IMAGE])[-4:] == IMAGE  # not cards; --privileged=false is the default spelled out


def test_the_press_case_a_container_that_also_calls_slurm_gets_every_option_measured_to_be_needed(monkeypatch):
    args = ["--ipc", "host", "-v", "/scratch:/scratch", "-e", "SLURM*", "-w", "/work", *IMAGE]
    command = plan(args, JOB, slurm=True, share_host=True)
    options = " ".join(command)
    for needed in ("--userns=keep-id", "--network host", "--security-opt label=disable", "SLURM_SACK_SOCKET=/run/user/1009/slurm/sack.socket",
                   "-v /run/user/1009/slurm:/run/user/1009/slurm", "-v /home/slurm-user/slurm/26.05.6:/home/slurm-user/slurm/26.05.6:ro",
                   "LD_LIBRARY_PATH=/home/slurm-user/slurm/deps", "SLURM_CONF=/home/slurm-user/slurm/etc/slurm.conf", "--pid host"):
        assert needed in options, needed
    assert command[-len(args):] == args and ":Z" not in options  # the caller's own options and image come last, unchanged
    # slurm's commands come in FRONT of the image's own PATH: the pytorch image keeps its python in /opt/conda/bin
    merge = command.index("--env-merge")
    assert command[merge + 1] == "PATH=/home/slurm-user/slurm/26.05.6/bin:${PATH}" and "-e PATH=" not in options
    with pytest.raises(gpu_container.Refused, match="proven with rootless podman only"):
        plan(IMAGE, JOB, DOCKER, slurm=True)
    monkeypatch.setattr(gpu_container, "layout_for", lambda site: (_ for _ in ()).throw(ModuleNotFoundError("layouts")))
    with pytest.raises(gpu_container.Refused, match="--slurm is for a user-mode install"):  # a root install's tools have no layout module
        plan(IMAGE, JOB, slurm=True)


def test_main_prints_the_command_refuses_with_status_1_and_hands_the_run_to_the_runtime(capsys, monkeypatch):
    monkeypatch.setattr(gpu_container.gpu_jobs, "load_site", lambda: SITE)
    assert gpu_container.main(["--dry-run", "--", *IMAGE], JOB) == 0
    assert capsys.readouterr().out.startswith("podman run --rm --label slurm-job=77")
    assert gpu_container.main(["--", *IMAGE], {}) == 1 and "REFUSED" in capsys.readouterr().err
    root = site_config.parse({**tomllib.loads(FIXTURE.read_text()), "mode": "system", "slurm": {}, "constrain_devices": True})
    monkeypatch.setattr(gpu_container.gpu_jobs, "load_site", lambda: root)  # a root site's containers are docker's, whatever [user] says
    assert gpu_container.main(["--dry-run", "--", *IMAGE], JOB) == 0 and capsys.readouterr().out.startswith("docker run --rm --label slurm-job=77")
    monkeypatch.setattr(gpu_container.gpu_jobs, "load_site", lambda: SITE)
    started = []
    assert gpu_container.main(["--", *IMAGE], JOB, execute=lambda program, argv: started.append((program, argv))) == 0
    assert started[0][0] == "podman" and started[0][1][0] == "podman"
