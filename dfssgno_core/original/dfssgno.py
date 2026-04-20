"""Top-level DF-SSGNO model definition."""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn

from dfssgno_core.original.ifrk4 import IFRK4Stepper
from dfssgno_core.original.pi_block import PhysicsDiscoverPiBlock
from dfssgno_core.original.spectral_linear import LearnableSpectralLinear


class DFSSGNO(nn.Module):
    """Divergence-Free Stable Spectral Generator Neural Operator."""

    def __init__(
        self,
        in_channels: int = 2,
        latent_channels: int = 16,
        dt: float = 1.0,
        num_derivative_branches: int = 4,
        num_product_pairs: int = 4,
        smooth_filter_strength: float = 1.0,
        num_internal_substeps: int = 1,
    ) -> None:
        super().__init__()
        if num_internal_substeps <= 0:
            raise ValueError(
                "num_internal_substeps must be positive, "
                f"but received {num_internal_substeps}."
            )

        self.in_channels = in_channels
        self.latent_channels = latent_channels
        self.default_dt = float(dt)
        self.num_internal_substeps = int(num_internal_substeps)

        self.lift_weight = nn.Parameter(0.1 * torch.randn(latent_channels, in_channels))
        self.proj_weight = nn.Parameter(0.1 * torch.randn(in_channels, latent_channels))

        self.learnable_spectral_linear = LearnableSpectralLinear(hidden_channels=latent_channels)
        self.pi_block = PhysicsDiscoverPiBlock(
            hidden_channels=latent_channels,
            num_derivative_branches=num_derivative_branches,
            num_product_pairs=num_product_pairs,
            smooth_filter_strength=smooth_filter_strength,
        )
        self.stepper = IFRK4Stepper(
            learnable_linear_operator=self.learnable_spectral_linear,
            pi_block=self.pi_block,
        )

    def forward(
        self,
        vorticity_velocity_spec: torch.Tensor,
        k_grid: torch.Tensor,
        dt_override: Optional[float] = None,
    ) -> torch.Tensor:
        if not torch.is_complex(vorticity_velocity_spec):
            raise TypeError("DFSSGNO expects complex spectral input.")
        if vorticity_velocity_spec.ndim != 4:
            raise ValueError(
                "Expected input shape [B, 2, H, W//2+1], "
                f"but received {tuple(vorticity_velocity_spec.shape)}."
            )
        if vorticity_velocity_spec.shape[1] != self.in_channels:
            raise ValueError(
                f"Expected {self.in_channels} input channels, "
                f"but received {vorticity_velocity_spec.shape[1]}."
            )

        lift_weight_complex = self.lift_weight.to(vorticity_velocity_spec.dtype)
        lifted_latent_spec = torch.einsum(
            "bihw,ci->bchw",
            vorticity_velocity_spec,
            lift_weight_complex,
        )

        dt_value = self.default_dt if dt_override is None else float(dt_override)
        internal_dt_value = dt_value / float(self.num_internal_substeps)
        advanced_latent_spec = lifted_latent_spec
        for _ in range(self.num_internal_substeps):
            advanced_latent_spec = self.stepper(advanced_latent_spec, internal_dt_value, k_grid)

        projection_weight_complex = self.proj_weight.to(advanced_latent_spec.dtype)
        projected_output_spec = torch.einsum(
            "bchw,ic->bihw",
            advanced_latent_spec,
            projection_weight_complex,
        )
        return projected_output_spec.to(torch.cfloat)

    def get_sparsity_loss(self) -> torch.Tensor:
        return self.pi_block.get_sparsity_loss()