"""Refuse a commit that carries machine-private details: private network addresses, tailnet host names, secret-shaped strings.

    python3 tools/check_private.py            # every tracked file
    python3 tools/check_private.py --staged   # only what is staged (the pre-commit hook)
    python3 tools/check_private.py --message FILE   # a commit message (the commit-msg hook)

Hooks, in each clone: `.git/hooks/pre-commit` runs `--staged`, `.git/hooks/commit-msg` runs `--message "$1"`. A commit
message is published with the commit, so it is held to the same rules as the files.

Your own names (user name, host names, domains) go one regular expression per line in `.private-patterns` at the
repository root: that file is ignored by git, so the names it holds never reach a commit. Machine-specific files
(`machine/slurm/`, `upgrade/projects.toml`) are ignored for the same reason; see `.gitignore`.
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SELF = {"tools/check_private.py", "tests/test_check_private.py"}  # they hold the sample lines the rules must catch
LOCAL_PATTERNS = ROOT / ".private-patterns"
# (what it is, regular expression). Each part of an address is 0-255, so a version number such as 10.0.22621.0 is
# not one; 10.0.0.x is the documentation example used in the tests; 172.17.0.1 is Docker's default bridge, the same
# on every machine. 192.168.0.0/16 and 172.16.0.0/12 are RFC 1918's own ranges, written whole: a standard, no one's network.
_OCTET = r"(25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)"
GENERIC = (
    ("private network address",
     rf"\b(192\.168\.(?!0\.0/16\b){_OCTET}\.{_OCTET}|10\.(?!0\.0\.){_OCTET}\.{_OCTET}\.{_OCTET}"
     rf"|172\.(?!17\.0\.1\b)(?!16\.0\.0/12\b)(1[6-9]|2\d|3[01])\.{_OCTET}\.{_OCTET})\b"),
    ("tailnet host name", r"\b[\w-]+\.(?!tailnet-example\.)[\w-]+\.ts\.net\b"),
    ("secret-shaped string", r"ghp_[A-Za-z0-9]{20}|github_pat_|sk-[A-Za-z0-9]{20,}|AKIA(?![0-9A-Z]{9}EXAMPLE)[0-9A-Z]{12}|BEGIN (RSA|OPENSSH|EC|PRIVATE)"),
)


def main_checkout_patterns() -> Path | None:
    """The main checkout's `.private-patterns` when this is a linked worktree. The file is ignored by git, so a new
    worktree has none of its own, and a hook run there would otherwise check no names at all."""
    done = subprocess.run(["git", "rev-parse", "--path-format=absolute", "--git-common-dir"], cwd=ROOT,
                          capture_output=True, text=True, check=False)
    main = Path(done.stdout.strip()).parent / LOCAL_PATTERNS.name if done.returncode == 0 and done.stdout.strip() else None
    return main if main is not None and main != LOCAL_PATTERNS else None


def patterns() -> list[tuple[str, re.Pattern[str]]]:
    found = [(name, re.compile(rx)) for name, rx in GENERIC]
    files = [f for f in (LOCAL_PATTERNS, main_checkout_patterns()) if f is not None and f.exists()]
    if not files:
        print(f"check_private: no {LOCAL_PATTERNS.name} here or in the main checkout: only the generic rules were checked",
              file=sys.stderr)
    for path in files:
        lines = [x.strip() for x in path.read_text().splitlines()]
        found += [("a name in .private-patterns", re.compile(x)) for x in lines if x and not x.startswith("#")]
    return found


def hits(text: str, rules: list[tuple[str, re.Pattern[str]]]) -> list[tuple[int, str]]:
    return [(n, name) for n, line in enumerate(text.splitlines(), 1) for name, rx in rules if rx.search(line)]


def _git(*args: str) -> list[str]:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.split("\0")


def main(argv: list[str]) -> int:
    if "--message" in argv:  # the commit-msg hook: the message, minus git's own comment lines
        path = Path(argv[argv.index("--message") + 1])
        text = "\n".join(line for line in path.read_text().splitlines() if not line.startswith("#"))
        found = hits(text, patterns())
        for line_no, what in found:
            print(f"commit message:{line_no}: {what}")
        if found:
            print("check_private: the commit message names something private; say it generically "
                  "(\"the GPU host\", \"a part-time machine\")")
        return 1 if found else 0
    staged = "--staged" in argv
    names = _git("diff", "--cached", "--name-only", "--diff-filter=ACM", "-z") if staged else _git("ls-files", "-z")
    rules, bad = patterns(), 0
    for name in filter(None, names):
        if name in SELF:
            continue
        if staged:
            blob = subprocess.run(["git", "show", f":{name}"], cwd=ROOT, capture_output=True, check=True).stdout
        else:
            path = ROOT / name
            blob = path.read_bytes() if path.is_file() else b""
        try:
            text = blob.decode()
        except UnicodeDecodeError:
            continue
        for line_no, what in hits(text, rules):
            print(f"{name}:{line_no}: {what}")
            bad += 1
    if bad:
        print(f"check_private: {bad} private-looking line(s); use a placeholder (192.0.2.x, 100.64.0.x, example.com, /home/user)")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
