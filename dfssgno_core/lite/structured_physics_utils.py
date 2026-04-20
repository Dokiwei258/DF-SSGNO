"""Shared spectral geometry helpers for structured PDE prototypes."""

from __future__ import annotations

from typing import Tuple

import torch


def infer_spatial_width_from_spectral_half_width(spectral_half_width: int) -> int:
    return int((spectral_half_width - 1) * 2)


def build_exact_2d_frequency_grids(
    spectral_height: int,
    spectral_half_width: int,
    device: torch.device,
    dtype: torch.dtype,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
    spatial_width = infer_spatial_width_from_spectral_half_width(spectral_half_width)
    ky_frequency = torch.fft.fftfreq(spectral_height, d=1.0, device=device, dtype=dtype)
    kx_frequency = torch.fft.rfftfreq(spatial_width, d=1.0, device=device, dtype=dtype)
    ky_mesh, kx_mesh = torch.meshgrid(ky_frequency, kx_frequency, indexing="ij")
    k_squared = kx_mesh.square() + ky_mesh.square()
    safe_inverse = torch.where(k_squared > 0, 1.0 / k_squared, torch.zeros_like(k_squared))
    return (
        kx_mesh.unsqueeze(0).unsqueeze(0),
        ky_mesh.unsqueeze(0).unsqueeze(0),
        k_squared.unsqueeze(0).unsqueeze(0),
        safe_inverse.unsqueeze(0).unsqueeze(0),
        spatial_width,
    )


def build_exact_1d_frequency_grids(
    spectral_half_width: int,
    device: torch.device,
    dtype: torch.dtype,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    spatial_width = infer_spatial_width_from_spectral_half_width(spectral_half_width)
    kx_frequency = torch.fft.rfftfreq(spatial_width, d=1.0, device=device, dtype=dtype)
    kx_grid = kx_frequency.view(1, 1, 1, -1)
    return kx_grid, kx_grid.square(), kx_grid.pow(4), spatial_width


def spectral_zero_mode_channel(channel_spec: torch.Tensor) -> torch.Tensor:
    zero_mode_channel = torch.zeros_like(channel_spec)
    zero_mode_channel[..., 0, 0] = channel_spec[..., 0, 0]
    return zero_mode_channel


def create_normalized_high_pass_mask(k_grid: torch.Tensor, cutoff: float) -> torch.Tensor:
    if cutoff <= 0.0:
        return torch.ones_like(k_grid[..., 0])

    radial_wave_number = torch.sqrt(k_grid[..., 0].square() + k_grid[..., 1].square())
    high_pass_mask = radial_wave_number >= float(cutoff)
    return high_pass_mask.to(k_grid.dtype)


def create_normalized_low_pass_mask(k_grid: torch.Tensor, cutoff: float) -> torch.Tensor:
    if cutoff <= 0.0:
        return torch.zeros_like(k_grid[..., 0])

    radial_wave_number = torch.sqrt(k_grid[..., 0].square() + k_grid[..., 1].square())
    low_pass_mask = radial_wave_number < float(cutoff)
    return low_pass_mask.to(k_grid.dtype)


def create_normalized_band_pass_mask(k_grid: torch.Tensor, low_cutoff: float, high_cutoff: float) -> torch.Tensor:
    if high_cutoff <= 0.0:
        return torch.zeros_like(k_grid[..., 0])
    if low_cutoff <= 0.0:
        return create_normalized_low_pass_mask(k_grid, cutoff=high_cutoff)

    radial_wave_number = torch.sqrt(k_grid[..., 0].square() + k_grid[..., 1].square())
    band_pass_mask = (radial_wave_number >= float(low_cutoff)) & (radial_wave_number < float(high_cutoff))
    return band_pass_mask.to(k_grid.dtype)


def project_out_zero_mode(state_spec: torch.Tensor) -> torch.Tensor:
    projected_state = state_spec.clone()
    projected_state[..., 0, 0] = 0.0
    return projected_state