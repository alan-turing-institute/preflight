"""Nothing of the installation these tools run on stands in `slurm/`: another pool gets the files as they are. The names
are read from the installed site file, so the test says something only on a machine that has one."""

from __future__ import annotations

import re
import subprocess
import tomllib
from collections.abc import Iterator
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
INSTALLED = Path("/etc/gpujobs/site.toml")  # not `site_config.SITE_FILE`: conftest points that at the fixture
#: Settings whose value names a machine or a person; `*_user` keys count too.
NAMING_KEYS = frozenset({"host", "address", "owner", "user", "users", "server_name"})
#: Names that are also common words, which the files may rightly hold.
COMMON_WORDS = frozenset({
    "fedora",  # the Linux distribution, which the installer asks about
    "spark",  # NVIDIA's DGX Spark, a product
})


def _named(table: object) -> Iterator[str]:
    """Every value below `table` of a naming setting."""
    if isinstance(table, list):
        for item in table:
            yield from _named(item)
    if not isinstance(table, dict):
        return
    for key, value in table.items():
        if key in NAMING_KEYS or key.endswith("_user"):
            yield from (str(one) for one in (value if isinstance(value, list) else [value]))
        yield from _named(value)


def ours(site: dict[str, object]) -> frozenset[str]:
    """The names of this installation: its machines, hosts, people and domains."""
    names = {site["name"], site.get("cluster_name", ""), *(node["name"] for node in site["nodes"]), *site.get("priority_users", {})}
    for value in _named(site):
        names.update(value.split("@"))
    domain = site.get("portal", {}).get("server_name", "").split(".")
    names.update(".".join(domain[start:]) for start in range(len(domain) - 1))  # each domain the server's name stands under
    return frozenset(names) - COMMON_WORDS - {""}


def test_no_name_of_the_installed_site_stands_in_slurm() -> None:
    if not INSTALLED.is_file():
        pytest.skip(f"no {INSTALLED} here")
    words = ours(tomllib.loads(INSTALLED.read_text()))
    wanted = re.compile(rf"(?<!\w)({'|'.join(map(re.escape, sorted(words, key=len, reverse=True)))})(?!\w)")
    tracked = subprocess.run(["git", "ls-files", "-z", "slurm"], cwd=REPO, capture_output=True, text=True, check=True).stdout
    found = [
        f"{name}:{number}: {match[1]}"
        for name in filter(None, tracked.split("\0"))
        for number, line in enumerate((REPO / name).read_text(errors="replace").splitlines(), 1)
        if (match := wanted.search(line))
    ]
    assert not found, "names of this installation in files every pool gets:\n" + "\n".join(found)
