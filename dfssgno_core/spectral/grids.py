"""Wave-number grid and spectral mask utilities."""

from __future__ import annotations

from typing import Tuple

import torch


def create_rfft_wave_number_grid(
    spatial_height: int,
    spatial_width: int,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Create normalized wave-number grid for 2D rFFT layout."""
    ky_frequency = torch.fft.fftfreq(spatial_height, d=1.0, device=device, dtype=dtype)
    kx_frequency = torch.fft.rfftfreq(spatial_width, d=1.0, device=device, dtype=dtype)

    ky_mesh, kx_mesh = torch.meshgrid(ky_frequency, kx_frequency, indexing="ij")

    ky_scale = ky_frequency.abs().max().clamp_min(1.0e-6)
    kx_scale = kx_frequency.abs().max().clamp_min(1.0e-6)

    ky_normalized = ky_mesh / ky_scale
    kx_normalized = kx_mesh / kx_scale

    wave_number_grid = torch.stack([kx_normalized, ky_normalized], dim=-1)
    return wave_number_grid.unsqueeze(0).unsqueeze(0)


def create_two_thirds_dealias_mask(k_grid: torch.Tensor) -> torch.Tensor:
    """Create the classical 2/3-rule de-aliasing mask."""
    kx_grid = k_grid[..., 0]
    ky_grid = k_grid[..., 1]

    kx_limit = (2.0 / 3.0) * kx_grid.abs().max().clamp_min(1.0e-6)
    ky_limit = (2.0 / 3.0) * ky_grid.abs().max().clamp_min(1.0e-6)

    dealias_mask = (kx_grid.abs() <= kx_limit) & (ky_grid.abs() <= ky_limit)
    return dealias_mask.to(k_grid.dtype)


def create_smooth_filter_mask(
    k_grid: torch.Tensor,
    gamma: float,
    filter_order: int = 8,
) -> torch.Tensor:
    """Create smooth high-frequency damping mask exp(-gamma*(|k|/k_max)^p)."""
    kx_grid = k_grid[..., 0]
    ky_grid = k_grid[..., 1]

    radial_wave_number = torch.sqrt(kx_grid * kx_grid + ky_grid * ky_grid)
    max_radial_wave_number = radial_wave_number.max().clamp_min(1.0e-6)
    normalized_wave_number = radial_wave_number / max_radial_wave_number

    smooth_mask = torch.exp(-gamma * normalized_wave_number.pow(filter_order))
    return smooth_mask.to(k_grid.dtype)


def create_frequency_masks(
    k_grid: torch.Tensor,
    smooth_filter_strength: float,
    filter_order: int = 8,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Create both de-alias and smooth masks for convenience."""
    dealias_mask = create_two_thirds_dealias_mask(k_grid)
    smooth_mask = create_smooth_filter_mask(
        k_grid,
        gamma=smooth_filter_strength,
        filter_order=filter_order,
    )
    return dealias_mask, smooth_mask