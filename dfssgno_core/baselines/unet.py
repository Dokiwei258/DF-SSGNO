"""Minimal U-Net baseline operating in physical space with spectral I/O."""

from __future__ import annotations

import torch
import torch.nn as nn


class DoubleConv(nn.Module):
    """Two-layer convolution block with GELU activations."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.GELU(),
        )

    def forward(self, input_tensor: torch.Tensor) -> torch.Tensor:
        return self.block(input_tensor)


class UNetBaseline(nn.Module):
    """Compact U-Net baseline with spectral input/output wrappers."""

    def __init__(
        self,
        in_channels: int = 2,
        base_channels: int = 32,
        out_channels: int = 2,
    ) -> None:
        super().__init__()
        self.encoder_level1 = DoubleConv(in_channels, base_channels)
        self.shallow_refine = DoubleConv(base_channels, base_channels)
        self.encoder_level2 = DoubleConv(base_channels, base_channels * 2)
        self.bottleneck = DoubleConv(base_channels * 2, base_channels * 4)

        self.pool = nn.MaxPool2d(kernel_size=2)
        self.up_level2 = nn.ConvTranspose2d(base_channels * 4, base_channels * 2, kernel_size=2, stride=2)
        self.decoder_level2 = DoubleConv(base_channels * 4, base_channels * 2)

        self.up_level1 = nn.ConvTranspose2d(base_channels * 2, base_channels, kernel_size=2, stride=2)
        self.decoder_level1 = DoubleConv(base_channels * 2, base_channels)
        self.output_conv = nn.Conv2d(base_channels, out_channels, kernel_size=1)

    def forward(self, input_spec: torch.Tensor, *_: torch.Tensor) -> torch.Tensor:
        spatial_height = input_spec.shape[-2]
        spatial_width = (input_spec.shape[-1] - 1) * 2
        input_phys = torch.fft.irfftn(input_spec, s=(spatial_height, spatial_width), dim=(-2, -1))

        if spatial_height < 4 or spatial_width < 4:
            shallow_features = self.encoder_level1(input_phys)
            refined_features = self.shallow_refine(shallow_features)
            output_phys = self.output_conv(refined_features)
            output_spec = torch.fft.rfftn(output_phys, s=(spatial_height, spatial_width), dim=(-2, -1))
            return output_spec.to(torch.cfloat)

        encoder_level1 = self.encoder_level1(input_phys)
        encoder_level2 = self.encoder_level2(self.pool(encoder_level1))
        bottleneck = self.bottleneck(self.pool(encoder_level2))

        decoder_level2 = self.up_level2(bottleneck)
        decoder_level2 = torch.cat([decoder_level2, encoder_level2], dim=1)
        decoder_level2 = self.decoder_level2(decoder_level2)

        decoder_level1 = self.up_level1(decoder_level2)
        decoder_level1 = torch.cat([decoder_level1, encoder_level1], dim=1)
        decoder_level1 = self.decoder_level1(decoder_level1)

        output_phys = self.output_conv(decoder_level1)
        output_spec = torch.fft.rfftn(output_phys, s=(spatial_height, spatial_width), dim=(-2, -1))
        return output_spec.to(torch.cfloat)