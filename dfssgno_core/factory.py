"""Minimal factory helpers for the clean DF-SSGNO core project."""

from __future__ import annotations

from typing import Any, Dict

import torch

from dfssgno_core.baselines import FNOBaseline, IUFNOBaseline, UNetBaseline
from dfssgno_core.lite import (
    DFSSGNOKolmogorovLiteEdgeBandedPrototype,
    DFSSGNOKolmogorovLiteEdgePrototype,
    DFSSGNOStructuredLiteEdgeBandedPrototype,
    DFSSGNOStructuredLiteEdgePrototype,
)
from dfssgno_core.original import DFSSGNO


def default_core_hyperparameters(model_type: str) -> Dict[str, Any]:
    """Return default hyperparameters for the supported clean-core models."""
    if model_type == "dfssgno":
        return {
            "latent_channels": 16,
            "dt": 0.05,
            "num_derivative_branches": 4,
            "num_product_pairs": 4,
            "smooth_filter_strength": 1.0,
            "num_internal_substeps": 1,
        }
    if model_type == "fno":
        return {
            "hidden_channels": 32,
            "modes_height": 16,
            "modes_width": 16,
            "num_blocks": 4,
        }
    if model_type == "unet":
        return {"base_channels": 32}
    if model_type == "iufno":
        return {
            "hidden_channels": 32,
            "modes_height": 16,
            "modes_width": 16,
        }
    if model_type == "lite_edge":
        return {
            "dt": 0.05,
            "state_kind": "scalar_vorticity_2d",
            "linear_family": "viscous",
            "viscosity_init": 1.0,
            "instability_weight_init": 0.5,
            "hyperdiffusion_weight_init": 4.0,
            "low_mode_count": 8,
            "hidden_state_dim": 12,
            "mlp_hidden_dim": 16,
            "num_forcing_modes": 4,
            "forcing_kind": "kolmogorov",
            "smooth_filter_strength": 0.15,
            "filter_order": 8,
            "correction_scale_init": 0.10,
            "forcing_scale_init": 0.10,
        }
    if model_type == "lite_edge_banded":
        return {
            "dt": 0.05,
            "state_kind": "scalar_vorticity_2d",
            "linear_family": "viscous",
            "viscosity_init": 1.0,
            "instability_weight_init": 0.5,
            "hyperdiffusion_weight_init": 4.0,
            "low_mode_count": 8,
            "hidden_state_dim": 12,
            "mlp_hidden_dim": 16,
            "num_forcing_modes": 4,
            "forcing_kind": "kolmogorov",
            "smooth_filter_strength": 0.15,
            "filter_order": 8,
            "correction_scale_init": 0.10,
            "forcing_scale_init": 0.10,
            "band_low_cutoff": 0.20,
            "band_high_cutoff": 0.60,
            "band_hidden_dim": 16,
            "band_correction_scale_init": 0.05,
        }
    raise ValueError(f"Unsupported model type: {model_type}")


def build_core_model(
    model_type: str,
    channel_count: int,
    hyperparameters: Dict[str, Any] | None = None,
) -> torch.nn.Module:
    """Construct one of the supported clean-core models."""
    model_kwargs = default_core_hyperparameters(model_type)
    if hyperparameters is not None:
        model_kwargs.update(hyperparameters)

    if model_type == "dfssgno":
        return DFSSGNO(in_channels=channel_count, **model_kwargs)
    if model_type == "fno":
        return FNOBaseline(in_channels=channel_count, out_channels=channel_count, **model_kwargs)
    if model_type == "unet":
        return UNetBaseline(in_channels=channel_count, out_channels=channel_count, **model_kwargs)
    if model_type == "iufno":
        return IUFNOBaseline(in_channels=channel_count, out_channels=channel_count, **model_kwargs)
    if model_type == "lite_edge":
        return DFSSGNOStructuredLiteEdgePrototype(in_channels=channel_count, **model_kwargs)
    if model_type == "lite_edge_banded":
        return DFSSGNOStructuredLiteEdgeBandedPrototype(in_channels=channel_count, **model_kwargs)
    raise ValueError(f"Unsupported model type: {model_type}")


def count_model_parameters(model: torch.nn.Module) -> int:
    """Count trainable parameters."""
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)