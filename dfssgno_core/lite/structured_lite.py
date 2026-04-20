"""Structured lite DF-SSGNO variants that can be specialized to several PDE families."""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn

from dfssgno_core.lite.structured_physics_linears import ExactKS1DLinear, ExactViscousVorticityLinear
from dfssgno_core.lite.structured_physics_utils import (
    create_normalized_band_pass_mask,
    create_normalized_high_pass_mask,
    create_normalized_low_pass_mask,
)
from dfssgno_core.spectral.grids import create_smooth_filter_mask


def _build_structured_linear_operator(
    linear_family: str,
    viscosity_init: float,
    instability_weight_init: float,
    hyperdiffusion_weight_init: float,
) -> nn.Module:
    if linear_family == "viscous":
        return ExactViscousVorticityLinear(viscosity_init=viscosity_init)
    if linear_family == "ks1d":
        return ExactKS1DLinear(
            instability_weight_init=instability_weight_init,
            hyperdiffusion_weight_init=hyperdiffusion_weight_init,
        )
    raise ValueError(f"Unsupported linear_family: {linear_family}")


class DFSSGNOStructuredLiteEdgePrototype(nn.Module):
    """Compact structured lite model with exact linear flow and learned low-mode correction."""

    def __init__(
        self,
        in_channels: int = 1,
        dt: float = 1.0,
        state_kind: str = "scalar_vorticity_2d",
        linear_family: str = "viscous",
        viscosity_init: float = 1.0,
        instability_weight_init: float = 0.5,
        hyperdiffusion_weight_init: float = 4.0,
        low_mode_count: int = 8,
        hidden_state_dim: int = 12,
        mlp_hidden_dim: int = 16,
        num_forcing_modes: int = 4,
        forcing_kind: str = "kolmogorov",
        smooth_filter_strength: float = 0.15,
        filter_order: int = 8,
        correction_scale_init: float = 0.10,
        forcing_scale_init: float = 0.10,
    ) -> None:
        super().__init__()
        if in_channels <= 0:
            raise ValueError("in_channels must be positive.")
        if low_mode_count <= 0:
            raise ValueError("low_mode_count must be positive.")
        if hidden_state_dim <= 0:
            raise ValueError("hidden_state_dim must be positive.")
        if mlp_hidden_dim <= 0:
            raise ValueError("mlp_hidden_dim must be positive.")
        if num_forcing_modes < 0:
            raise ValueError("num_forcing_modes must be non-negative.")
        if state_kind not in {"scalar_vorticity_2d", "vector_velocity_2d", "scalar_1d"}:
            raise ValueError(f"Unsupported state_kind: {state_kind}")
        if linear_family not in {"viscous", "ks1d"}:
            raise ValueError(f"Unsupported linear_family: {linear_family}")
        if forcing_kind not in {"none", "kolmogorov"}:
            raise ValueError(f"Unsupported forcing_kind: {forcing_kind}")
        if linear_family == "ks1d" and state_kind != "scalar_1d":
            raise ValueError("linear_family='ks1d' only supports state_kind='scalar_1d'.")
        if linear_family == "viscous" and state_kind == "scalar_1d":
            raise ValueError("state_kind='scalar_1d' requires linear_family='ks1d'.")
        if forcing_kind != "none" and (state_kind != "scalar_vorticity_2d" or in_channels != 1):
            raise ValueError("Only scalar_vorticity_2d with one channel supports learned forcing in this lite model.")

        self.in_channels = int(in_channels)
        self.default_dt = float(dt)
        self.state_kind = state_kind
        self.linear_family = linear_family
        self.low_mode_count = int(low_mode_count)
        self.hidden_state_dim = int(hidden_state_dim)
        self.mlp_hidden_dim = int(mlp_hidden_dim)
        self.num_forcing_modes = int(num_forcing_modes)
        self.forcing_kind = forcing_kind
        self.smooth_filter_strength = float(smooth_filter_strength)
        self.filter_order = int(filter_order)

        feature_dim = 2 * self.low_mode_count * self.in_channels
        self.low_mode_encoder = nn.Sequential(
            nn.Linear(feature_dim, self.mlp_hidden_dim),
            nn.GELU(),
            nn.Linear(self.mlp_hidden_dim, self.hidden_state_dim),
        )
        self.low_mode_dynamics = nn.Sequential(
            nn.Linear(feature_dim + self.hidden_state_dim, self.mlp_hidden_dim),
            nn.GELU(),
            nn.Linear(self.mlp_hidden_dim, self.hidden_state_dim),
        )
        self.low_mode_decoder = nn.Sequential(
            nn.Linear(self.hidden_state_dim, self.mlp_hidden_dim),
            nn.GELU(),
            nn.Linear(self.mlp_hidden_dim, feature_dim),
        )

        self.learnable_spectral_linear = _build_structured_linear_operator(
            linear_family=linear_family,
            viscosity_init=viscosity_init,
            instability_weight_init=instability_weight_init,
            hyperdiffusion_weight_init=hyperdiffusion_weight_init,
        )
        self.correction_scale = nn.Parameter(torch.tensor(float(correction_scale_init), dtype=torch.float32))
        if self.num_forcing_modes > 0 and self.forcing_kind != "none":
            self.forcing_coefficients = nn.Parameter(torch.zeros(2 * self.num_forcing_modes, dtype=torch.float32))
            self.forcing_coefficients.data[0] = float(forcing_scale_init)
        else:
            self.register_parameter("forcing_coefficients", None)

        self.register_buffer("selected_mode_indices", torch.empty(0, dtype=torch.long), persistent=False)
        self.register_buffer("cached_mode_radii", torch.empty(0), persistent=False)
        self.register_buffer("smooth_mask", torch.empty(0), persistent=False)
        self.register_buffer("forcing_basis_spec", torch.empty(0, dtype=torch.cfloat), persistent=False)

    def _refresh_spectral_caches(self, observed_state_spec: torch.Tensor, k_grid: torch.Tensor) -> None:
        expected_shape = tuple(k_grid.shape[:-1])
        if (
            self.smooth_mask.numel() > 0
            and tuple(self.smooth_mask.shape) == expected_shape
            and self.smooth_mask.device == k_grid.device
            and self.smooth_mask.dtype == k_grid.dtype
            and self.selected_mode_indices.numel() == self.low_mode_count
            and self.selected_mode_indices.device == observed_state_spec.device
        ):
            return

        spectral_height = int(observed_state_spec.shape[-2])
        spectral_half_width = int(observed_state_spec.shape[-1])
        spatial_width = int((spectral_half_width - 1) * 2)

        radial_wave_number = torch.sqrt(k_grid[..., 0].square() + k_grid[..., 1].square()).reshape(-1)
        nonzero_mask = radial_wave_number > 0
        candidate_indices = torch.nonzero(nonzero_mask, as_tuple=False).squeeze(-1)
        if int(candidate_indices.numel()) < self.low_mode_count:
            raise ValueError(
                f"Requested low_mode_count={self.low_mode_count}, but only {int(candidate_indices.numel())} nonzero modes exist."
            )
        candidate_radii = radial_wave_number[candidate_indices]
        sorted_order = torch.argsort(candidate_radii)
        self.selected_mode_indices = candidate_indices[sorted_order[: self.low_mode_count]].to(torch.long)
        self.cached_mode_radii = candidate_radii[sorted_order[: self.low_mode_count]]

        self.smooth_mask = create_smooth_filter_mask(
            k_grid,
            gamma=self.smooth_filter_strength,
            filter_order=self.filter_order,
        )

        if self.num_forcing_modes <= 0 or self.forcing_kind == "none":
            self.forcing_basis_spec = observed_state_spec.new_zeros((1, 0, spectral_height, spectral_half_width))
            return

        y_coordinates = torch.arange(
            spectral_height,
            device=observed_state_spec.device,
            dtype=observed_state_spec.real.dtype,
        ) / max(float(spectral_height), 1.0)
        forcing_basis = []
        for mode_index in range(self.num_forcing_modes):
            mode_number = float(mode_index + 1)
            phase = 2.0 * math.pi * mode_number * y_coordinates
            cos_phys = torch.cos(phase).view(1, 1, spectral_height, 1).expand(1, 1, spectral_height, spatial_width)
            sin_phys = torch.sin(phase).view(1, 1, spectral_height, 1).expand(1, 1, spectral_height, spatial_width)
            forcing_basis.append(torch.fft.rfftn(cos_phys, s=(spectral_height, spatial_width), dim=(-2, -1)).to(torch.cfloat))
            forcing_basis.append(torch.fft.rfftn(sin_phys, s=(spectral_height, spatial_width), dim=(-2, -1)).to(torch.cfloat))
        self.forcing_basis_spec = torch.cat(forcing_basis, dim=1)

    def _extract_low_mode_features(self, observed_state_spec: torch.Tensor, k_grid: torch.Tensor) -> torch.Tensor:
        self._refresh_spectral_caches(observed_state_spec, k_grid)
        flattened_state = observed_state_spec.reshape(observed_state_spec.shape[0], observed_state_spec.shape[1], -1)
        selected_coefficients = flattened_state.index_select(2, self.selected_mode_indices)
        real_features = selected_coefficients.real.reshape(observed_state_spec.shape[0], -1)
        imag_features = selected_coefficients.imag.reshape(observed_state_spec.shape[0], -1)
        return torch.cat([real_features, imag_features], dim=1).to(observed_state_spec.real.dtype)

    def _decode_low_mode_increment(self, hidden_state: torch.Tensor, observed_state_spec: torch.Tensor, k_grid: torch.Tensor) -> torch.Tensor:
        self._refresh_spectral_caches(observed_state_spec, k_grid)
        decoded_features = self.low_mode_decoder(hidden_state)
        channel_feature_dim = self.in_channels * self.low_mode_count
        decoded_real = decoded_features[:, :channel_feature_dim].view(-1, self.in_channels, self.low_mode_count)
        decoded_imag = decoded_features[:, channel_feature_dim:].view(-1, self.in_channels, self.low_mode_count)
        decoded_coefficients = torch.complex(decoded_real, decoded_imag).to(torch.cfloat)

        flattened_increment = observed_state_spec.new_zeros(
            (observed_state_spec.shape[0], self.in_channels, observed_state_spec.shape[-2] * observed_state_spec.shape[-1])
        )
        scatter_index = self.selected_mode_indices.view(1, 1, -1).expand(observed_state_spec.shape[0], self.in_channels, -1)
        flattened_increment = flattened_increment.scatter(2, scatter_index, decoded_coefficients.to(flattened_increment.dtype))
        return flattened_increment.view(
            observed_state_spec.shape[0],
            self.in_channels,
            observed_state_spec.shape[-2],
            observed_state_spec.shape[-1],
        ).to(torch.cfloat)

    def _forcing_increment(self, observed_state_spec: torch.Tensor, k_grid: torch.Tensor) -> torch.Tensor:
        self._refresh_spectral_caches(observed_state_spec, k_grid)
        if self.num_forcing_modes <= 0 or self.forcing_kind == "none":
            return torch.zeros_like(observed_state_spec)

        forcing_weights = self.forcing_coefficients.to(self.forcing_basis_spec.real.dtype).view(1, -1, 1, 1)
        forcing_increment = (self.forcing_basis_spec * forcing_weights.to(self.forcing_basis_spec.dtype)).sum(dim=1, keepdim=True)
        return forcing_increment.expand(observed_state_spec.shape[0], self.in_channels, -1, -1).to(torch.cfloat)

    def initialize_hidden_state(
        self,
        observed_state_spec: torch.Tensor,
        k_grid: torch.Tensor,
    ) -> torch.Tensor:
        if not torch.is_complex(observed_state_spec):
            raise TypeError("DFSSGNOStructuredLiteEdgePrototype expects complex spectral input.")
        if observed_state_spec.ndim != 4 or observed_state_spec.shape[1] != self.in_channels:
            raise ValueError(
                f"Expected observed_state_spec shape [B, {self.in_channels}, H, W//2+1], but received {tuple(observed_state_spec.shape)}."
            )
        low_mode_features = self._extract_low_mode_features(observed_state_spec, k_grid)
        return self.low_mode_encoder(low_mode_features)

    def step_observed_state(
        self,
        observed_state_spec: torch.Tensor,
        hidden_state: torch.Tensor,
        k_grid: torch.Tensor,
        dt_override: Optional[float] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if not torch.is_complex(observed_state_spec):
            raise TypeError("DFSSGNOStructuredLiteEdgePrototype expects complex spectral input.")
        if observed_state_spec.ndim != 4 or observed_state_spec.shape[1] != self.in_channels:
            raise ValueError(
                f"Expected observed_state_spec shape [B, {self.in_channels}, H, W//2+1], but received {tuple(observed_state_spec.shape)}."
            )
        if hidden_state.ndim != 2 or hidden_state.shape[1] != self.hidden_state_dim:
            raise ValueError(
                f"Expected hidden_state shape [B, {self.hidden_state_dim}], but received {tuple(hidden_state.shape)}."
            )

        self._refresh_spectral_caches(observed_state_spec, k_grid)
        dt_tensor = torch.as_tensor(
            self.default_dt if dt_override is None else float(dt_override),
            device=observed_state_spec.device,
            dtype=observed_state_spec.real.dtype,
        )

        lambda_k = self.learnable_spectral_linear(k_grid).expand(
            observed_state_spec.shape[0],
            observed_state_spec.shape[1],
            -1,
            -1,
        )
        linear_next_spec = observed_state_spec * torch.exp(lambda_k * dt_tensor)
        linear_next_spec = linear_next_spec * self.smooth_mask.to(linear_next_spec.dtype)

        low_mode_features = self._extract_low_mode_features(linear_next_spec, k_grid)
        hidden_state_delta = self.low_mode_dynamics(torch.cat([low_mode_features, hidden_state], dim=1))
        next_hidden_state = hidden_state + dt_tensor * hidden_state_delta

        low_mode_increment = self._decode_low_mode_increment(next_hidden_state, observed_state_spec, k_grid)
        forcing_increment = self._forcing_increment(observed_state_spec, k_grid)
        next_observed_state = linear_next_spec + dt_tensor * (
            self.correction_scale.to(low_mode_increment.real.dtype) * low_mode_increment + forcing_increment
        )
        return next_observed_state.to(torch.cfloat), next_hidden_state

    def forward(
        self,
        observed_state_spec: torch.Tensor,
        k_grid: torch.Tensor,
        dt_override: Optional[float] = None,
    ) -> torch.Tensor:
        hidden_state = self.initialize_hidden_state(observed_state_spec, k_grid)
        advanced_observed_state, _ = self.step_observed_state(
            observed_state_spec,
            hidden_state,
            k_grid,
            dt_override,
        )
        return advanced_observed_state.to(torch.cfloat)

    def get_sparsity_loss(self) -> torch.Tensor:
        return self.correction_scale.new_zeros(())


class DFSSGNOStructuredLiteEdgeBandedPrototype(DFSSGNOStructuredLiteEdgePrototype):
    """Structured lite model with a tiny band-wise correction head."""

    def __init__(
        self,
        in_channels: int = 1,
        dt: float = 1.0,
        state_kind: str = "scalar_vorticity_2d",
        linear_family: str = "viscous",
        viscosity_init: float = 1.0,
        instability_weight_init: float = 0.5,
        hyperdiffusion_weight_init: float = 4.0,
        low_mode_count: int = 8,
        hidden_state_dim: int = 12,
        mlp_hidden_dim: int = 16,
        num_forcing_modes: int = 4,
        forcing_kind: str = "kolmogorov",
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
            state_kind=state_kind,
            linear_family=linear_family,
            viscosity_init=viscosity_init,
            instability_weight_init=instability_weight_init,
            hyperdiffusion_weight_init=hyperdiffusion_weight_init,
            low_mode_count=low_mode_count,
            hidden_state_dim=hidden_state_dim,
            mlp_hidden_dim=mlp_hidden_dim,
            num_forcing_modes=num_forcing_modes,
            forcing_kind=forcing_kind,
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
            nn.Linear(self.hidden_state_dim + 9 * self.in_channels, self.band_hidden_dim),
            nn.GELU(),
            nn.Linear(self.band_hidden_dim, 6 * self.in_channels),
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

        state_real = state_spec.real
        state_imag = state_spec.imag
        state_abs = state_spec.abs()

        descriptors = []
        for band_mask, band_norm in (
            (self.low_band_mask, self.low_band_norm),
            (self.mid_band_mask, self.mid_band_norm),
            (self.high_band_mask, self.high_band_norm),
        ):
            masked_real = (state_real * band_mask).sum(dim=(-2, -1)) / band_norm
            masked_imag = (state_imag * band_mask).sum(dim=(-2, -1)) / band_norm
            masked_abs = (state_abs * band_mask).sum(dim=(-2, -1)) / band_norm
            descriptors.extend([masked_real, masked_imag, masked_abs])
        return torch.cat(descriptors, dim=1).to(state_spec.real.dtype)

    def _banded_nonlinear_correction(
        self,
        state_spec: torch.Tensor,
        hidden_state: torch.Tensor,
        k_grid: torch.Tensor,
    ) -> torch.Tensor:
        self._refresh_band_caches(k_grid)
        band_descriptors = self._compute_band_descriptors(state_spec, k_grid)
        band_coefficients = self.band_descriptor_network(torch.cat([hidden_state, band_descriptors], dim=1))
        band_coefficients = band_coefficients.view(state_spec.shape[0], self.in_channels, 6).to(state_spec.real.dtype)

        coeff_real = band_coefficients[..., :3]
        coeff_imag = band_coefficients[..., 3:]
        coeff_complex = torch.complex(coeff_real, coeff_imag).to(torch.cfloat)

        correction_spec = (
            coeff_complex[..., 0].unsqueeze(-1).unsqueeze(-1) * state_spec * self.low_band_mask.to(state_spec.dtype)
            + coeff_complex[..., 1].unsqueeze(-1).unsqueeze(-1) * state_spec * self.mid_band_mask.to(state_spec.dtype)
            + coeff_complex[..., 2].unsqueeze(-1).unsqueeze(-1) * state_spec * self.high_band_mask.to(state_spec.dtype)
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
            raise TypeError("DFSSGNOStructuredLiteEdgeBandedPrototype expects complex spectral input.")
        if observed_state_spec.ndim != 4 or observed_state_spec.shape[1] != self.in_channels:
            raise ValueError(
                f"Expected observed_state_spec shape [B, {self.in_channels}, H, W//2+1], but received {tuple(observed_state_spec.shape)}."
            )
        if hidden_state.ndim != 2 or hidden_state.shape[1] != self.hidden_state_dim:
            raise ValueError(
                f"Expected hidden_state shape [B, {self.hidden_state_dim}], but received {tuple(hidden_state.shape)}."
            )

        self._refresh_spectral_caches(observed_state_spec, k_grid)
        self._refresh_band_caches(k_grid)
        dt_tensor = torch.as_tensor(
            self.default_dt if dt_override is None else float(dt_override),
            device=observed_state_spec.device,
            dtype=observed_state_spec.real.dtype,
        )

        lambda_k = self.learnable_spectral_linear(k_grid).expand(
            observed_state_spec.shape[0],
            observed_state_spec.shape[1],
            -1,
            -1,
        )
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
