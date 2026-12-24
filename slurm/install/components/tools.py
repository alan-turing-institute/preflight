"""The command-line tools: the repo's slurm/ tree copied under install_dir, plus a shim per tool in /usr/local/bin.

The import-closure check (`dgx/assert_code_parity.py`) goes beside it, for `submit.py --site` ships a job's code by it; hostguard and
the rest of the DGX gate do when the site turns them on. The tools find them next to their own `slurm/` directory.
"""

from __future__ import annotations

from pathlib import Path

import remote
import render
import site_config

NAME = "tools"
SLURM_DIR = Path(__file__).resolve().parents[2]
REPO = SLURM_DIR.parent
SHIM_DIR = "/usr/local/bin"
TOOLS = ["submit", "status", "pause", "resume", "kill", "urgent", "wait", "footprint", "audit", "sharing", "fetch_back", "credit", "pool", "usage"]
NODE_CHECK_JSON = "/etc/gpujobs/node_check.json"
SHIM = '#!/bin/sh\nexec /usr/bin/python3 {install_dir}/slurm/{tool}.py "$@"\n'


def enabled(site) -> bool:
    return True


def _tree(site) -> list[Path]:
    """Every .py directly in slurm/ and in its outside/ and placement/ packages, the catalogue beside those, the published figures, and everything under slurm/ood_app/; never tests or caches. hostguard when the
    site uses it or the DGX gate (whose leg 4 reads it), and the rest of dgx/ with the gate."""
    found = sorted([*SLURM_DIR.glob("*.py"), *(SLURM_DIR / "outside").glob("*.py"), *(SLURM_DIR / "placement").glob("*.py"),
                    site_config.CATALOGUE, site_config.PUBLISHED]) + [remote.PARITY]
    ood = SLURM_DIR / "ood_app"
    if ood.is_dir():
        found += sorted(p for p in ood.rglob("*") if p.is_file() and "__pycache__" not in p.parts)
    if site.hostguard or site.dgx_gate:
        # sitecustomize.py loads the guard in any Python started with its folder on the path (the wrapper's `cap_torch`)
        found += [REPO / "hostguard" / name for name in ("hostguard.py", "sitecustomize.py")]
    if site.dgx_gate:
        # never a machine's own untracked settings (dgx.local.env): the installed tree is what git holds
        found += sorted(p for p in (REPO / "dgx").iterdir() if p.is_file() and p != remote.PARITY and not p.name.endswith(".local.env"))
    return found


def _mode(path: Path) -> int:
    """Executable in the repository (the app's bin/python launcher) stays executable; everything else is 0644."""
    return render.EXEC_MODE if path.stat().st_mode & 0o100 else render.FILE_MODE


def files(site) -> dict[str, render.FileSpec]:
    out = {
        str(site.install_dir / p.relative_to(REPO)): render.FileSpec(p.read_text(), _mode(p), "root")
        for p in _tree(site)
    }
    if site.health_check:
        out[NODE_CHECK_JSON] = render.FileSpec(render.node_check_json(site), render.FILE_MODE, "root")
    for tool in TOOLS:
        shim = SHIM.format(install_dir=site.install_dir, tool=tool)
        out[f"{SHIM_DIR}/gpujobs-{tool.replace('_', '-')}"] = render.FileSpec(shim, render.EXEC_MODE, "root")
    return out


def packages(site) -> list[str]:
    return ["git"]  # a submission asks it which code may leave this machine, and which folder holds source files


def refusals(site) -> list[str]:
    return []


def post_install(site) -> list:
    """With the portal installed here, stop the per-user web servers once the page's code is replaced: Open OnDemand
    keeps a page's old code loaded until its server restarts (2026-10-21: the queue page lacked a new column after an
    apply of the tools). Only when the portal is there to stop: a fresh box installs it after the tools."""
    from . import portal

    if not (portal.enabled(site) and portal._installing(site)):
        return []
    return [lambda: [[portal.NGINX_STAGE, "nginx_clean", "--force"]] if Path(portal.NGINX_STAGE).exists() else []]
