#!/usr/bin/env python3
"""The jobs pages as a rehearsal, for looking at them and for readers: the real data of this machine, frozen at the first look, and buttons that change nothing.

    rehearse_pages.py PORT [--state real|nothing|silent] [--moving] [--code DIR]

`nothing`: no job runs, waits or has ended. `silent`: slurm and the other machines do not answer. `--moving`: read afresh at each look, to see
what is told while things change. `--code`: another checkout, or the installed copy (/opt/gpujobs). Answers this machine only.
"""

from __future__ import annotations

import argparse
import dataclasses
import functools
import sys
import tempfile
from collections.abc import Callable
from enum import StrEnum
from pathlib import Path
from socketserver import ThreadingMixIn
from types import ModuleType
from wsgiref.simple_server import WSGIServer, make_server

REHEARSED = (0, "(a rehearsal: nothing was done)")


class Shown(StrEnum):
    REAL = "real"
    NOTHING = "nothing"
    SILENT = "silent"


class Server(ThreadingMixIn, WSGIServer):
    daemon_threads = True


def frozen(ask: Callable[..., object]) -> Callable[..., object]:
    """The first answer to each question, again and again; one whose arguments cannot be remembered is asked each time."""
    kept = functools.lru_cache(maxsize=None)(ask)

    def answer(*args: object, **named: object) -> object:
        try:
            hash((args, tuple(named.items())))
        except TypeError:
            return ask(*args, **named)
        return kept(*args, **named)

    return answer


def backend(app: ModuleType, shown: Shown, requests: Path, *, moving: bool) -> object:
    """The app's own way to everything it reads, with these answers in place of some."""
    real = app.Backend(run=lambda _argv: REHEARSED, requests_dir=requests)
    instead: dict[str, Callable[..., object]] = {}
    if shown is Shown.NOTHING:
        instead = {"queue": list, "other_sites": list, "history": lambda *_a, **_k: [], "used": lambda *_a, **_k: []}
    elif shown is Shown.SILENT:
        def quiet() -> object:
            pool, silent = real.pool(), app.pool_view.State.SILENT
            return pool and dataclasses.replace(pool, machines=tuple(dataclasses.replace(m, state=silent, label="No answer") if m.host else m for m in pool.machines))

        instead = {"queue": lambda: None, "history": lambda *_a, **_k: None, "used": lambda *_a, **_k: [], "recorded": lambda _name: None, "pool": quiet}
    changed = dataclasses.replace(real, **instead)
    if moving:
        return changed
    asks = {f.name: frozen(value) for f in dataclasses.fields(changed) if callable(value := getattr(changed, f.name)) and f.name != "run"}
    return dataclasses.replace(changed, **asks)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("port", type=int)
    parser.add_argument("--state", type=Shown, choices=list(Shown), default=Shown.REAL)
    parser.add_argument("--moving", action="store_true")
    parser.add_argument("--code", type=Path, default=Path(__file__).resolve().parents[2])
    asked = parser.parse_args()
    sys.path[:0] = [str(asked.code / "slurm"), str(asked.code / "slurm" / "ood_app")]
    import app  # of the copy that was asked for

    with tempfile.TemporaryDirectory() as requests:
        make_server("127.0.0.1", asked.port, app.make_application(backend(app, asked.state, Path(requests), moving=asked.moving)), server_class=Server).serve_forever()


if __name__ == "__main__":
    main()
