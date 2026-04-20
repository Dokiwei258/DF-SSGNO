"""Learnable spectral linear operator with guaranteed dissipative real part."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as functional


class LearnableSpectralLinear(nn.Module):
    """Learn a diagonal linear spectrum Lambda_k with dissipative prior."""

    def __init__(self, hidden_channels: int) -> None:
        super().__init__()
        self.hidden_channels = hidden_channels
        self.frequency_to_eta_mlp = nn.Sequential(
            nn.Linear(2, 16),
            nn.GELU(),
            nn.Linear(16, 16),
            nn.GELU(),
            nn.Linear(16, 1),
        )
        self.register_buffer("cached_lambda_k", torch.empty(0, dtype=torch.cfloat), persistent=False)
        self._cached_lambda_signature: tuple[object, ...] | None = None

    def _parameter_version_signature(self) -> tuple[int, ...]:
        return tuple(int(parameter._version) for parameter in self.parameters())

    def _build_lambda_cache_signature(self, k_grid: torch.Tensor) -> tuple[object, ...]:
        return (
            tuple(k_grid.shape),
            str(k_grid.device),
            str(k_grid.dtype),
            *self._parameter_version_signature(),
        )

    def clear_runtime_cache(self) -> None:
        self.cached_lambda_k = torch.empty(0, dtype=torch.cfloat, device=self.cached_lambda_k.device)
        self._cached_lambda_signature = None

    def train(self, mode: bool = True) -> "LearnableSpectralLinear":
        if mode:
            self.clear_runtime_cache()
        return super().train(mode)

    def forward(self, k_grid: torch.Tensor) -> torch.Tensor:
        if k_grid.ndim != 5 or k_grid.shape[-1] != 2:
            raise ValueError(
                "Expected k_grid shape [1, 1, H, W//2+1, 2], "
                f"but received {tuple(k_grid.shape)}."
            )

        use_runtime_cache = (not self.training) and (not torch.is_grad_enabled())
        cache_signature = self._build_lambda_cache_signature(k_grid)
        if (
            use_runtime_cache
            and self.cached_lambda_k.numel() > 0
            and self._cached_lambda_signature == cache_signature
        ):
            return self.cached_lambda_k

        flattened_k_grid = k_grid.reshape(-1, 2)
        eta_flattened = self.frequency_to_eta_mlp(flattened_k_grid).squeeze(-1)
        eta_grid = eta_flattened.reshape(k_grid.shape[:-1])

        real_dissipation = -functional.softplus(eta_grid)
        imaginary_frequency_shift = torch.zeros_like(real_dissipation)
        lambda_k = torch.complex(real_dissipation, imaginary_frequency_shift)
        if use_runtime_cache:
            self.cached_lambda_k = lambda_k.detach()
            self._cached_lambda_signature = cache_signature
        return lambda_k.to(torch.cfloat)