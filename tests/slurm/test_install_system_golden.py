"""Today's root install renders the same bytes for every site below: the digests were taken from the code before the
user-space mode was added (`fixtures/render/system_mode_sha256.json`). Regenerate only for an intended change to a
system-mode file: `python3 tests/slurm/test_install_system_golden.py > tests/slurm/fixtures/render/system_mode_sha256.json`.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "slurm"))
spec = importlib.util.spec_from_file_location("gpujobs_install", ROOT / "slurm" / "install" / "install.py")
cli = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cli)
import site_config  # noqa: E402 - path set just above

DIGESTS = Path(__file__).parent / "fixtures" / "render" / "system_mode_sha256.json"
GPU = {"index": 0, "uuid": "GPU-0", "device": "/dev/nvidia0", "type": "gb10"}
#: Site files as tracked, and site shapes the render tests build in code (one GPU node, eight GPUs, a shared card with
#: fast cores, a part-time machine with a health check and a pinned slurm, a unified-memory node, every feature on).
SITES: dict[str, Path | dict] = {
    "fixture": ROOT / "tests/slurm/fixtures/site.toml",
    "example": ROOT / "slurm/site.example.toml",
    "eight_gpus": {"name": "big", "admin_group": "ops", "constrain_devices": False, "job_swap_percent": 0,
                   "nodes": [{"name": "n1", "cpus": 64, "real_memory_mb": 500000, "cores_per_gpu": 4,
                              "gpus": [{**GPU, "index": i, "device": f"/dev/nvidia{i}", "type": "h100"} for i in range(8)]}]},
    "shared_fast": {"name": "s", "service": {"cores": 4},
                    "nodes": [{"name": "n1", "cpus": 20, "real_memory_mb": 100000, "cores_per_gpu": 12,
                               "fast_cpus": "5-9,15-19", "gpus": [{**GPU, "shards": "cores"}]}]},
    "part_time": {"name": "mix", "service": {"cores": 4}, "health_check": {"interval_s": 45},
                  "slurm": {"version": "26.05.5", "sha256": "0" * 64}, "unified_memory": True,
                  "nodes": [{"name": "head", "cpus": 8, "real_memory_mb": 60000, "jobs_memory_gb": 40, "gpus": [GPU]},
                            {"name": "lap", "cpus": 22, "real_memory_mb": 33000, "part_time": True, "address": "100.64.0.2",
                             "keep_cpus": "12-21", "jobs_memory_gb": 20, "mains_only": True, "close_below_gb": 8,
                             "cores_per_socket": 16}]},
    "no_gpu": {"name": "plain", "nodes": [{"name": "n1", "cpus": 4, "real_memory_mb": 1000}]},
}


#: A file the installer copies verbatim from this repository (the tools under install_dir, the agent's copy of render.py,
#: the site file itself) follows the source it came from, so an edit to that source is not a change of rendering.
SOURCE_COPY = "copy of the repository file"
SITE_COPY = "/etc/gpujobs/site.toml"


def _digest(site: site_config.Site, target: str, spec) -> str:
    inside = Path(target).relative_to(site.install_dir) if Path(target).is_relative_to(site.install_dir) else None
    if target == SITE_COPY or (inside is not None and (ROOT / inside).is_file() and (ROOT / inside).read_text() == spec.content):
        return f"{spec.mode:o} {spec.owner} {SOURCE_COPY}"
    return hashlib.sha256(f"{spec.mode:o} {spec.owner}\n{spec.content}".encode()).hexdigest()


def digests(tmp: Path) -> dict[str, dict[str, str]]:
    out = {}
    for name, source in SITES.items():
        if isinstance(source, Path):
            site = site_config.load(source)
            cli.components.SITE_PATH = source
        else:
            site = site_config.parse(source)
            cli.components.SITE_PATH = tmp / f"{name}.toml"
            cli.components.SITE_PATH.write_text(f"name = {name!r}\n")
        files = cli._all(cli.components.load(site), site, "files")
        out[name] = {target: _digest(site, target, spec) for target, spec in sorted(files.items())}
    return out


def test_system_mode_renders_the_same_bytes_as_before_user_mode(tmp_path):
    golden = json.loads(DIGESTS.read_text())
    got = digests(tmp_path)
    assert sorted(got) == sorted(golden)
    for name in golden:
        assert sorted(got[name]) == sorted(golden[name]), f"{name}: the set of files changed"
        changed = [target for target in golden[name] if got[name][target] != golden[name][target]]
        assert not changed, f"{name}: content, mode or owner changed in {changed}"


if __name__ == "__main__":
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        print(json.dumps(digests(Path(tmp)), indent=1, sort_keys=True))
