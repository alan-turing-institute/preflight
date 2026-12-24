"""Which class drives which kind of outside machine: the one place that maps `OutsideKind` to code."""

from __future__ import annotations

from site_config import Outside, OutsideKind

from outside import spool
from outside.colab import Colab
from outside.kaggle import Kaggle
from outside.provider import Provider, Refused
from outside.pull import Pull


def lender(name: str, site: Outside) -> Provider:
    if site.kind is OutsideKind.COLAB:
        return Colab.of(site.tool, site.env_file, uncollected_s=site.uncollected_s, idle_stop_s=site.idle_stop_s)
    if site.kind is OutsideKind.KAGGLE:
        return Kaggle.of(site.tool, site.env_file, hours=Kaggle.hours_of(site.accelerators), idle_stop_s=site.idle_stop_s)
    if site.kind is OutsideKind.PULL:
        return Pull(spool.of(name), site.sync_every_s)
    raise Refused(f"[outside.{name}] kind = {site.kind.value!r}: this version of the tools cannot drive it yet")
