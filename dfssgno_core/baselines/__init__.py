"""Baseline models extracted into the clean core project."""

from dfssgno_core.baselines.fno import FNOBaseline
from dfssgno_core.baselines.iufno import IUFNOBaseline
from dfssgno_core.baselines.unet import UNetBaseline

__all__ = ["FNOBaseline", "UNetBaseline", "IUFNOBaseline"]