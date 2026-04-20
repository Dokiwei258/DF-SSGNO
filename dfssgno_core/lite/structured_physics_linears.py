"""Exact or semi-exact linear skeletons for structured PDE prototypes."""

from __future__ import annotations

import torch
import torch.nn as nn

from dfssgno_core.lite.structured_physics_utils import build_exact_1d_frequency_grids, build_exact_2d_frequency_grids


class ExactViscousVorticityLinear(nn.Module):
    """Return the exact 2D viscous spectrum -nu*|k|^2 for scalar vorticity."""

    def __init__(self, viscosity_init: float = 1.0) -> None:
        super().__init__()
        self.log_viscosity = nn.Parameter(torch.log(torch.tensor(float(viscosity_init), dtype=torch.float32)))
        self.register_buffer("k_squared", torch.empty(0), persistent=False)

    def _refresh_cache(self, k_grid: torch.Tensor) -> None:
        expected_shape = tuple(k_grid.shape[:-1])
        if (
            self.k_squared.numel() > 0
            and tuple(self.k_squared.shape) == expected_shape
            and self.k_squared.device == k_grid.device
            and self.k_squared.dtype == k_grid.dtype
        ):
            return

        _, _, spectral_height, spectral_half_width, _ = k_grid.shape
        _, _, k_squared, _, _ = build_exact_2d_frequency_grids(
            spectral_height=spectral_height,
            spectral_half_width=spectral_half_width,
            device=k_grid.device,
            dtype=k_grid.dtype,
        )
        self.k_squared = k_squared

    def forward(self, k_grid: torch.Tensor) -> torch.Tensor:
        self._refresh_cache(k_grid)
        viscosity = torch.exp(self.log_viscosity).to(k_grid.dtype)
        return torch.complex(-viscosity * self.k_squared, torch.zeros_like(self.k_squared)).to(torch.cfloat)


class ExactKS1DLinear(nn.Module):
    """Return a semilinear KS spectrum alpha*k^2 - beta*k^4 for H=1 layouts."""

    def __init__(
        self,
        instability_weight_init: float = 0.5,
        hyperdiffusion_weight_init: float = 4.0,
    ) -> None:
        super().__init__()
        self.log_instability_weight = nn.Parameter(
            torch.log(torch.tensor(float(instability_weight_init), dtype=torch.float32))
        )
        self.log_hyperdiffusion_weight = nn.Parameter(
            torch.log(torch.tensor(float(hyperdiffusion_weight_init), dtype=torch.float32))
        )
        self.register_buffer("k_squared", torch.empty(0), persistent=False)
        self.register_buffer("k_fourth", torch.empty(0), persistent=False)

    def _refresh_cache(self, k_grid: torch.Tensor) -> None:
        if int(k_grid.shape[2]) != 1:
            raise ValueError("ExactKS1DLinear expects H=1 spectral grids.")

        expected_shape = tuple(k_grid.shape[:-1])
        if (
            self.k_squared.numel() > 0
            and tuple(self.k_squared.shape) == expected_shape
            and self.k_squared.device == k_grid.device
            and self.k_squared.dtype == k_grid.dtype
        ):
            return

        _, k_squared, k_fourth, _ = build_exact_1d_frequency_grids(
            spectral_half_width=int(k_grid.shape[3]),
            device=k_grid.device,
            dtype=k_grid.dtype,
        )
        self.k_squared = k_squared
        self.k_fourth = k_fourth

    def forward(self, k_grid: torch.Tensor) -> torch.Tensor:
        self._refresh_cache(k_grid)
        instability_weight = torch.exp(self.log_instability_weight).to(k_grid.dtype)
        hyperdiffusion_weight = torch.exp(self.log_hyperdiffusion_weight).to(k_grid.dtype)
        lambda_grid = instability_weight * self.k_squared - hyperdiffusion_weight * self.k_fourth
        return torch.complex(lambda_grid, torch.zeros_like(lambda_grid)).to(torch.cfloat)