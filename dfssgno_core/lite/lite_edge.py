"""Lite Kolmogorov edge prototype with cheap per-step spectral updates."""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn

from dfssgno_core.lite.structured_physics_linears import ExactViscousVorticityLinear
from dfssgno_core.spectral.grids import create_smooth_filter_mask


class DFSSGNOKolmogorovLiteEdgePrototype(nn.Module):
    """Edge-friendly Kolmogorov predictor using exact linear flow plus low-mode correction."""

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
    ) -> None:
        super().__init__()
        if in_channels != 1:
            raise ValueError(
                "DFSSGNOKolmogorovLiteEdgePrototype expects one vorticity channel, "
                f"but received in_channels={in_channels}."
            )
        if low_mode_count <= 0:
            raise ValueError("low_mode_count must be positive.")
        if hidden_state_dim <= 0:
            raise ValueError("hidden_state_dim must be positive.")
        if mlp_hidden_dim <= 0:
            raise ValueError("mlp_hidden_dim must be positive.")
        if num_forcing_modes < 0:
            raise ValueError("num_forcing_modes must be non-negative.")

        self.in_channels = int(in_channels)
        self.default_dt = float(dt)
        self.low_mode_count = int(low_mode_count)
        self.hidden_state_dim = int(hidden_state_dim)
        self.mlp_hidden_dim = int(mlp_hidden_dim)
        self.num_forcing_modes = int(num_forcing_modes)
        self.smooth_filter_strength = float(smooth_filter_strength)
        self.filter_order = int(filter_order)

        feature_dim = 2 * self.low_mode_count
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

        self.learnable_spectral_linear = ExactViscousVorticityLinear(viscosity_init=viscosity_init)
        self.correction_scale = nn.Parameter(torch.tensor(float(correction_scale_init), dtype=torch.float32))
        self.forcing_coefficients = nn.Parameter(torch.zeros(2 * self.num_forcing_modes, dtype=torch.float32))
        if self.num_forcing_modes > 0:
            self.forcing_coefficients.data[0] = float(forcing_scale_init)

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

        if self.num_forcing_modes <= 0:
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
        flattened_state = observed_state_spec[:, 0].reshape(observed_state_spec.shape[0], -1)
        selected_coefficients = flattened_state.index_select(1, self.selected_mode_indices)
        return torch.cat([selected_coefficients.real, selected_coefficients.imag], dim=1).to(observed_state_spec.real.dtype)

    def _decode_low_mode_increment(self, hidden_state: torch.Tensor, observed_state_spec: torch.Tensor, k_grid: torch.Tensor) -> torch.Tensor:
        self._refresh_spectral_caches(observed_state_spec, k_grid)
        decoded_features = self.low_mode_decoder(hidden_state)
        decoded_real = decoded_features[:, : self.low_mode_count]
        decoded_imag = decoded_features[:, self.low_mode_count :]
        decoded_coefficients = torch.complex(decoded_real, decoded_imag).to(torch.cfloat)

        flattened_increment = observed_state_spec[:, 0].new_zeros((observed_state_spec.shape[0], observed_state_spec.shape[-2] * observed_state_spec.shape[-1]))
        flattened_increment[:, self.selected_mode_indices] = decoded_coefficients.to(flattened_increment.dtype)
        return flattened_increment.view(observed_state_spec.shape[0], 1, observed_state_spec.shape[-2], observed_state_spec.shape[-1]).to(torch.cfloat)

    def _forcing_increment(self, observed_state_spec: torch.Tensor, k_grid: torch.Tensor) -> torch.Tensor:
        self._refresh_spectral_caches(observed_state_spec, k_grid)
        if self.num_forcing_modes <= 0:
            return torch.zeros_like(observed_state_spec)

        forcing_weights = self.forcing_coefficients.to(self.forcing_basis_spec.real.dtype).view(1, -1, 1, 1)
        forcing_increment = (self.forcing_basis_spec * forcing_weights.to(self.forcing_basis_spec.dtype)).sum(dim=1, keepdim=True)
        return forcing_increment.expand(observed_state_spec.shape[0], -1, -1, -1).to(torch.cfloat)

    def initialize_hidden_state(
        self,
        observed_state_spec: torch.Tensor,
        k_grid: torch.Tensor,
    ) -> torch.Tensor:
        if not torch.is_complex(observed_state_spec):
            raise TypeError("DFSSGNOKolmogorovLiteEdgePrototype expects complex spectral input.")
        if observed_state_spec.ndim != 4 or observed_state_spec.shape[1] != 1:
            raise ValueError(
                "Expected observed_state_spec shape [B, 1, H, W//2+1], "
                f"but received {tuple(observed_state_spec.shape)}."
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
            raise TypeError("DFSSGNOKolmogorovLiteEdgePrototype expects complex spectral input.")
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