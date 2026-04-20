"""IFRK4 time stepper module using a stable spectral linear skeleton."""

from __future__ import annotations

from typing import Union

import torch
import torch.nn as nn

from dfssgno_core.original.pi_block import PhysicsDiscoverPiBlock
from dfssgno_core.original.spectral_linear import LearnableSpectralLinear


class IFRK4Stepper(nn.Module):
    """Advance one step with a simplified SSNO-style IFRK4 expansion."""

    def __init__(
        self,
        learnable_linear_operator: LearnableSpectralLinear,
        pi_block: PhysicsDiscoverPiBlock,
    ) -> None:
        super().__init__()
        self.learnable_linear_operator = learnable_linear_operator
        self.pi_block = pi_block
        self.register_buffer(
            "cached_linear_propagator_half",
            torch.empty(0, dtype=torch.cfloat),
            persistent=False,
        )
        self.register_buffer(
            "cached_linear_propagator_full",
            torch.empty(0, dtype=torch.cfloat),
            persistent=False,
        )
        self._cached_linear_propagator_signature: tuple[object, ...] | None = None

    def _linear_operator_version_signature(self) -> tuple[int, ...]:
        return tuple(int(parameter._version) for parameter in self.learnable_linear_operator.parameters())

    def _build_linear_propagator_cache_signature(
        self,
        k_grid: torch.Tensor,
        dt_value: float,
    ) -> tuple[object, ...]:
        return (
            tuple(k_grid.shape),
            str(k_grid.device),
            str(k_grid.dtype),
            float(dt_value),
            *self._linear_operator_version_signature(),
        )

    def clear_runtime_cache(self) -> None:
        self.cached_linear_propagator_half = torch.empty(
            0,
            dtype=torch.cfloat,
            device=self.cached_linear_propagator_half.device,
        )
        self.cached_linear_propagator_full = torch.empty(
            0,
            dtype=torch.cfloat,
            device=self.cached_linear_propagator_full.device,
        )
        self._cached_linear_propagator_signature = None
        if hasattr(self.learnable_linear_operator, "clear_runtime_cache"):
            self.learnable_linear_operator.clear_runtime_cache()
        if hasattr(self.pi_block, "clear_runtime_cache"):
            self.pi_block.clear_runtime_cache()

    def train(self, mode: bool = True) -> "IFRK4Stepper":
        if mode:
            self.clear_runtime_cache()
        return super().train(mode)

    def _compute_linear_propagators(
        self,
        k_grid: torch.Tensor,
        dt_tensor: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        lambda_k = self.learnable_linear_operator(k_grid)
        linear_propagator_half = torch.exp(lambda_k * (0.5 * dt_tensor))
        linear_propagator_full = torch.exp(lambda_k * dt_tensor)
        return linear_propagator_half, linear_propagator_full

    def forward(
        self,
        u_spec: torch.Tensor,
        dt: Union[float, torch.Tensor],
        k_grid: torch.Tensor,
    ) -> torch.Tensor:
        if not torch.is_complex(u_spec):
            raise TypeError("IFRK4Stepper expects complex spectral input.")

        dt_tensor = torch.as_tensor(dt, dtype=u_spec.real.dtype, device=u_spec.device)
        if dt_tensor.ndim != 0:
            raise ValueError("Time step dt must be a scalar.")

        use_runtime_cache = (not self.training) and (not torch.is_grad_enabled())
        dt_value = float(dt_tensor.item())
        cache_signature = self._build_linear_propagator_cache_signature(k_grid, dt_value)
        if (
            use_runtime_cache
            and self.cached_linear_propagator_half.numel() > 0
            and self._cached_linear_propagator_signature == cache_signature
        ):
            linear_propagator_half_base = self.cached_linear_propagator_half
            linear_propagator_full_base = self.cached_linear_propagator_full
        else:
            linear_propagator_half_base, linear_propagator_full_base = self._compute_linear_propagators(
                k_grid,
                dt_tensor,
            )
            if use_runtime_cache:
                self.cached_linear_propagator_half = linear_propagator_half_base.detach()
                self.cached_linear_propagator_full = linear_propagator_full_base.detach()
                self._cached_linear_propagator_signature = cache_signature

        linear_propagator_half = linear_propagator_half_base.expand(u_spec.shape[0], u_spec.shape[1], -1, -1)
        linear_propagator_full = linear_propagator_full_base.expand(u_spec.shape[0], u_spec.shape[1], -1, -1)

        linearly_half_advanced_spec = u_spec * linear_propagator_half
        linearly_full_advanced_spec = u_spec * linear_propagator_full

        a_spec = self.pi_block(u_spec, k_grid)
        b_input_spec = linearly_half_advanced_spec + (0.5 * dt_tensor) * a_spec
        b_spec = self.pi_block(b_input_spec, k_grid)

        c_input_spec = linearly_half_advanced_spec + (0.5 * dt_tensor) * b_spec
        c_spec = self.pi_block(c_input_spec, k_grid)

        d_input_spec = linearly_full_advanced_spec + (0.5 * dt_tensor) * c_spec
        d_spec = self.pi_block(d_input_spec, k_grid)

        rk4_nonlinear_sum_spec = a_spec + 2.0 * b_spec + 2.0 * c_spec + d_spec
        u_next_spec = linearly_full_advanced_spec + (dt_tensor / 6.0) * rk4_nonlinear_sum_spec
        return u_next_spec.to(torch.cfloat)