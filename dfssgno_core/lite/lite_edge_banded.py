"""Lite Kolmogorov edge prototype with cheap banded nonlinear correction."""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn

from dfssgno_core.lite.lite_edge import DFSSGNOKolmogorovLiteEdgePrototype
from dfssgno_core.lite.structured_physics_utils import (
    create_normalized_band_pass_mask,
    create_normalized_high_pass_mask,
    create_normalized_low_pass_mask,
)


class DFSSGNOKolmogorovLiteEdgeBandedPrototype(DFSSGNOKolmogorovLiteEdgePrototype):
    """Add a tiny state-dependent band correction on top of the Lite edge model."""

    def __init__(
        self,
        in_channels: int = 1,
        dt: float = 1.0,
        viscosity_init: float = 1.0,
        low_mode_count: int = 8,
        hidden_state_dim: int = 12,
        mlp_hidden_dim: int = 16,
        num_forcing_modes: int = 4,
        smooth_filter_strength: float = 0.15,
        filter_order: int = 8,
        correction_scale_init: float = 0.10,
        forcing_scale_init: float = 0.10,
        band_low_cutoff: float = 0.20,
        band_high_cutoff: float = 0.60,
        band_hidden_dim: int = 16,
        band_correction_scale_init: float = 0.05,
    ) -> None:
        super().__init__(
            in_channels=in_channels,
            dt=dt,
            viscosity_init=viscosity_init,
            low_mode_count=low_mode_count,
            hidden_state_dim=hidden_state_dim,
            mlp_hidden_dim=mlp_hidden_dim,
            num_forcing_modes=num_forcing_modes,
            smooth_filter_strength=smooth_filter_strength,
            filter_order=filter_order,
            correction_scale_init=correction_scale_init,
            forcing_scale_init=forcing_scale_init,
        )
        if not (0.0 < float(band_low_cutoff) < float(band_high_cutoff) < 1.5):
            raise ValueError("Expected 0 < band_low_cutoff < band_high_cutoff < 1.5.")
        if band_hidden_dim <= 0:
            raise ValueError("band_hidden_dim must be positive.")

        self.band_low_cutoff = float(band_low_cutoff)
        self.band_high_cutoff = float(band_high_cutoff)
        self.band_hidden_dim = int(band_hidden_dim)
        self.band_correction_scale = nn.Parameter(torch.tensor(float(band_correction_scale_init), dtype=torch.float32))
        self.band_descriptor_network = nn.Sequential(
            nn.Linear(self.hidden_state_dim + 9, self.band_hidden_dim),
            nn.GELU(),
            nn.Linear(self.band_hidden_dim, 6),
        )

        self.register_buffer("low_band_mask", torch.empty(0), persistent=False)
        self.register_buffer("mid_band_mask", torch.empty(0), persistent=False)
        self.register_buffer("high_band_mask", torch.empty(0), persistent=False)
        self.register_buffer("low_band_norm", torch.empty(0), persistent=False)
        self.register_buffer("mid_band_norm", torch.empty(0), persistent=False)
        self.register_buffer("high_band_norm", torch.empty(0), persistent=False)

    def _refresh_band_caches(self, k_grid: torch.Tensor) -> None:
        expected_shape = tuple(k_grid.shape[:-1])
        if (
            self.low_band_mask.numel() > 0
            and tuple(self.low_band_mask.shape) == expected_shape
            and self.low_band_mask.device == k_grid.device
            and self.low_band_mask.dtype == k_grid.dtype
        ):
            return

        self.low_band_mask = create_normalized_low_pass_mask(k_grid, cutoff=self.band_low_cutoff)
        self.mid_band_mask = create_normalized_band_pass_mask(
            k_grid,
            low_cutoff=self.band_low_cutoff,
            high_cutoff=self.band_high_cutoff,
        )
        self.high_band_mask = create_normalized_high_pass_mask(k_grid, cutoff=self.band_high_cutoff)

        self.low_band_norm = self.low_band_mask.sum().clamp_min(1.0).to(k_grid.dtype)
        self.mid_band_norm = self.mid_band_mask.sum().clamp_min(1.0).to(k_grid.dtype)
        self.high_band_norm = self.high_band_mask.sum().clamp_min(1.0).to(k_grid.dtype)

    def _compute_band_descriptors(self, state_spec: torch.Tensor, k_grid: torch.Tensor) -> torch.Tensor:
        self._refresh_band_caches(k_grid)

        state_real = state_spec[:, 0].real
        state_imag = state_spec[:, 0].imag
        state_abs = state_spec[:, 0].abs()

        descriptors = []
        for band_mask, band_norm in (
            (self.low_band_mask, self.low_band_norm),
            (self.mid_band_mask, self.mid_band_norm),
            (self.high_band_mask, self.high_band_norm),
        ):
            band_mask_2d = band_mask[0, 0]
            masked_real = (state_real * band_mask_2d).sum(dim=(-2, -1)) / band_norm
            masked_imag = (state_imag * band_mask_2d).sum(dim=(-2, -1)) / band_norm
            masked_abs = (state_abs * band_mask_2d).sum(dim=(-2, -1)) / band_norm
            descriptors.extend([masked_real, masked_imag, masked_abs])
        return torch.stack(descriptors, dim=1).to(state_spec.real.dtype)

    def _banded_nonlinear_correction(
        self,
        state_spec: torch.Tensor,
        hidden_state: torch.Tensor,
        k_grid: torch.Tensor,
    ) -> torch.Tensor:
        self._refresh_band_caches(k_grid)
        band_descriptors = self._compute_band_descriptors(state_spec, k_grid)
        band_coefficients = self.band_descriptor_network(torch.cat([hidden_state, band_descriptors], dim=1))
        band_coefficients = band_coefficients.to(state_spec.real.dtype)

        coeff_real = band_coefficients[:, :3]
        coeff_imag = band_coefficients[:, 3:]
        coeff_complex = torch.complex(coeff_real, coeff_imag).to(torch.cfloat)

        correction_spec = (
            coeff_complex[:, 0].view(-1, 1, 1, 1) * state_spec * self.low_band_mask.to(state_spec.dtype)
            + coeff_complex[:, 1].view(-1, 1, 1, 1) * state_spec * self.mid_band_mask.to(state_spec.dtype)
            + coeff_complex[:, 2].view(-1, 1, 1, 1) * state_spec * self.high_band_mask.to(state_spec.dtype)
        )
        return correction_spec.to(torch.cfloat)

    def step_observed_state(
        self,
        observed_state_spec: torch.Tensor,
        hidden_state: torch.Tensor,
        k_grid: torch.Tensor,
        dt_override: Optional[float] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if not torch.is_complex(observed_state_spec):
            raise TypeError("DFSSGNOKolmogorovLiteEdgeBandedPrototype expects complex spectral input.")
        if observed_state_spec.ndim != 4 or observed_state_spec.shape[1] != 1:
            raise ValueError(
                "Expected observed_state_spec shape [B, 1, H, W//2+1], "
                f"but received {tuple(observed_state_spec.shape)}."
            )
        if hidden_state.ndim != 2 or hidden_state.shape[1] != self.hidden_state_dim:
            raise ValueError(
                "Expected hidden_state shape [B, D], "
                f"but received {tuple(hidden_state.shape)}."
            )

        self._refresh_spectral_caches(observed_state_spec, k_grid)
        self._refresh_band_caches(k_grid)
        dt_tensor = torch.as_tensor(
            self.default_dt if dt_override is None else float(dt_override),
            device=observed_state_spec.device,
            dtype=observed_state_spec.real.dtype,
        )

        lambda_k = self.learnable_spectral_linear(k_grid).expand(observed_state_spec.shape[0], 1, -1, -1)
        linear_next_spec = observed_state_spec * torch.exp(lambda_k * dt_tensor)
        linear_next_spec = linear_next_spec * self.smooth_mask.to(linear_next_spec.dtype)

        low_mode_features = self._extract_low_mode_features(linear_next_spec, k_grid)
        hidden_state_delta = self.low_mode_dynamics(torch.cat([low_mode_features, hidden_state], dim=1))
        next_hidden_state = hidden_state + dt_tensor * hidden_state_delta

        low_mode_increment = self._decode_low_mode_increment(next_hidden_state, observed_state_spec, k_grid)
        forcing_increment = self._forcing_increment(observed_state_spec, k_grid)
        band_correction = self._banded_nonlinear_correction(linear_next_spec, next_hidden_state, k_grid)

        next_observed_state = linear_next_spec + dt_tensor * (
            self.correction_scale.to(low_mode_increment.real.dtype) * low_mode_increment
            + self.band_correction_scale.to(band_correction.real.dtype) * band_correction
            + forcing_increment
        )
        return next_observed_state.to(torch.cfloat), next_hidden_state