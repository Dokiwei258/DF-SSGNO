"""Minimal readable package for DF-SSGNO core algorithms."""

from dfssgno_core.factory import build_core_model, count_model_parameters, default_core_hyperparameters
from dfssgno_core.original import DFSSGNO
from dfssgno_core.baselines import FNOBaseline, IUFNOBaseline, UNetBaseline
from dfssgno_core.lite import (
	DFSSGNOKolmogorovLiteEdgeBandedPrototype,
	DFSSGNOKolmogorovLiteEdgePrototype,
	DFSSGNOStructuredLiteEdgeBandedPrototype,
	DFSSGNOStructuredLiteEdgePrototype,
)

__all__ = [
	"build_core_model",
	"count_model_parameters",
	"default_core_hyperparameters",
	"DFSSGNO",
	"FNOBaseline",
	"UNetBaseline",
	"IUFNOBaseline",
	"DFSSGNOKolmogorovLiteEdgePrototype",
	"DFSSGNOKolmogorovLiteEdgeBandedPrototype",
	"DFSSGNOStructuredLiteEdgePrototype",
	"DFSSGNOStructuredLiteEdgeBandedPrototype",
]
