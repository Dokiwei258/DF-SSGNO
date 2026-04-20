"""Hybrid IUFNO-style baseline combining local U-net-like and global spectral paths."""

from __future__ import annotations

import torch
import torch.nn as nn

from dfssgno_core.baselines.fno import SpectralConv2d


class IUFNOBaseline(nn.Module):
    """A lightweight hybrid baseline inspired by U-FNO / IUFNO ideas."""

    def __init__(
        self,
        in_channels: int = 2,
        hidden_channels: int = 32,
        out_channels: int = 2,
        modes_height: int = 16,
        modes_width: int = 16,
    ) -> None:
        super().__init__()
        self.input_projection = nn.Conv2d(in_channels, hidden_channels, kernel_size=1)

        self.local_branch = nn.Sequential(
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding=1),
            nn.GELU(),
        )
        self.global_spectral_branch = SpectralConv2d(
            in_channels=hidden_channels,
            out_channels=hidden_channels,
            modes_height=modes_height,
            modes_width=modes_width,
        )

        self.fusion_projection = nn.Sequential(
            nn.Conv2d(hidden_channels * 2, hidden_channels, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(hidden_channels, out_channels, kernel_size=1),
        )

    def forward(self, input_spec: torch.Tensor, *_: torch.Tensor) -> torch.Tensor:
        spatial_height = input_spec.shape[-2]
        spatial_width = (input_spec.shape[-1] - 1) * 2
        input_phys = torch.fft.irfftn(input_spec, s=(spatial_height, spatial_width), dim=(-2, -1))

        hidden_phys = self.input_projection(input_phys)
        local_features = self.local_branch(hidden_phys)
        global_features = self.global_spectral_branch(hidden_phys)

        fused_features = torch.cat([local_features, global_features], dim=1)
        output_phys = self.fusion_projection(fused_features)
        output_spec = torch.fft.rfftn(output_phys, s=(spatial_height, spatial_width), dim=(-2, -1))
        return output_spec.to(torch.cfloat)