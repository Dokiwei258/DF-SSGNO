"""Minimal pure-PyTorch FNO-style baseline for 2D rollout tasks."""

from __future__ import annotations

import torch
import torch.nn as nn


class SpectralConv2d(nn.Module):
    """2D spectral convolution with learned low-mode complex kernels."""

    def __init__(self, in_channels: int, out_channels: int, modes_height: int, modes_width: int) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes_height = modes_height
        self.modes_width = modes_width

        scale = 1.0 / max(in_channels * out_channels, 1)
        self.weight_positive = nn.Parameter(
            scale
            * torch.randn(
                in_channels,
                out_channels,
                modes_height,
                modes_width,
                dtype=torch.cfloat,
            )
        )
        self.weight_negative = nn.Parameter(
            scale
            * torch.randn(
                in_channels,
                out_channels,
                modes_height,
                modes_width,
                dtype=torch.cfloat,
            )
        )

    def forward(self, input_phys: torch.Tensor) -> torch.Tensor:
        batch_size, _, spatial_height, spatial_width = input_phys.shape
        input_spec = torch.fft.rfftn(input_phys, dim=(-2, -1))
        output_spec = torch.zeros(
            batch_size,
            self.out_channels,
            spatial_height,
            spatial_width // 2 + 1,
            dtype=torch.cfloat,
            device=input_phys.device,
        )

        active_modes_height = min(self.modes_height, spatial_height)
        active_modes_width = min(self.modes_width, spatial_width // 2 + 1)

        output_spec[:, :, :active_modes_height, :active_modes_width] = torch.einsum(
            "bihw,iohw->bohw",
            input_spec[:, :, :active_modes_height, :active_modes_width],
            self.weight_positive[:, :, :active_modes_height, :active_modes_width],
        )

        output_spec[:, :, -active_modes_height:, :active_modes_width] = torch.einsum(
            "bihw,iohw->bohw",
            input_spec[:, :, -active_modes_height:, :active_modes_width],
            self.weight_negative[:, :, :active_modes_height, :active_modes_width],
        )

        return torch.fft.irfftn(output_spec, s=(spatial_height, spatial_width), dim=(-2, -1))


class FNOBlock(nn.Module):
    """One FNO block mixing spectral and local channel pathways."""

    def __init__(self, hidden_channels: int, modes_height: int, modes_width: int) -> None:
        super().__init__()
        self.spectral_conv = SpectralConv2d(
            in_channels=hidden_channels,
            out_channels=hidden_channels,
            modes_height=modes_height,
            modes_width=modes_width,
        )
        self.pointwise_conv = nn.Conv2d(hidden_channels, hidden_channels, kernel_size=1)
        self.activation = nn.GELU()

    def forward(self, hidden_phys: torch.Tensor) -> torch.Tensor:
        spectral_component = self.spectral_conv(hidden_phys)
        local_component = self.pointwise_conv(hidden_phys)
        return self.activation(spectral_component + local_component)


class FNOBaseline(nn.Module):
    """FNO-style baseline accepting spectral input and returning spectral output."""

    def __init__(
        self,
        in_channels: int = 2,
        hidden_channels: int = 32,
        out_channels: int = 2,
        modes_height: int = 16,
        modes_width: int = 16,
        num_blocks: int = 4,
    ) -> None:
        super().__init__()
        self.lift_conv = nn.Conv2d(in_channels, hidden_channels, kernel_size=1)
        self.fno_blocks = nn.ModuleList(
            [
                FNOBlock(
                    hidden_channels=hidden_channels,
                    modes_height=modes_height,
                    modes_width=modes_width,
                )
                for _ in range(num_blocks)
            ]
        )
        self.projection_conv = nn.Conv2d(hidden_channels, out_channels, kernel_size=1)

    def forward(self, input_spec: torch.Tensor, *_: torch.Tensor) -> torch.Tensor:
        spatial_height = input_spec.shape[-2]
        spatial_width = (input_spec.shape[-1] - 1) * 2

        input_phys = torch.fft.irfftn(input_spec, s=(spatial_height, spatial_width), dim=(-2, -1))
        hidden_phys = self.lift_conv(input_phys)

        for fno_block in self.fno_blocks:
            hidden_phys = fno_block(hidden_phys)

        output_phys = self.projection_conv(hidden_phys)
        output_spec = torch.fft.rfftn(output_phys, s=(spatial_height, spatial_width), dim=(-2, -1))
        return output_spec.to(torch.cfloat)