"""How many files a job may have open at once: its soft limit goes up to the hard one, wherever the job runs.

Many systems start a program with a soft limit of 1024 (macOS: 256) and leave it to the program to ask for more. PyTorch does not: each
tensor another process hands over keeps a file open, and at the limit it ends with "Too many open files" or "received 0 items of ancdata".
A limit that is already higher is never lowered, and a system that refuses the higher one stops no job.
"""

from __future__ import annotations

import resource

#: systemd's own hard limit for every service (systemd-system.conf(5), DefaultLimitNOFILE). A machine may allow a billion: a program that closes
#: every number up to its limit would then stand still for minutes.
MOST = 524288
#: What macOS takes where it refuses more, whatever its hard limit says (setrlimit(2) there, OPEN_MAX).
SURE = 10240
#: The same as `raise_limit`, as a line for any shell there.
LINE = (f'gj_n=$(ulimit -Hn); [ "$gj_n" != unlimited ] && [ "$gj_n" -lt {MOST} ] || gj_n={MOST}; '
        f'for gj_n in "$gj_n" {SURE}; do gj_s=$(ulimit -Sn); [ "$gj_s" = unlimited ] || [ "$gj_s" -ge "$gj_n" ] || ulimit -Sn "$gj_n" 2>/dev/null; done; ')
#: Words that go before a command: it runs under the raised limit, in the same process.
UNDER = ("sh", "-c", f'{LINE}exec "$@"', "sh")


def raise_limit() -> str:
    """Raise it for this process and all it starts; what to say of it, "" when nothing changed."""
    before, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    for wanted in (MOST if hard == resource.RLIM_INFINITY else min(hard, MOST), SURE):
        soft = resource.getrlimit(resource.RLIMIT_NOFILE)[0]
        if soft != resource.RLIM_INFINITY and soft < wanted:
            try:
                resource.setrlimit(resource.RLIMIT_NOFILE, (wanted, hard))
            except (ValueError, OSError):
                continue
    now = resource.getrlimit(resource.RLIMIT_NOFILE)[0]
    return "" if now == before else f"[job] open files: at most {now} at once (it was {before})"
