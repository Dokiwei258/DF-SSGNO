"""Physics-discovery Pi block for nonlinear pseudo-spectral interactions."""

from __future__ import annotations

import torch
import torch.nn as nn

from dfssgno_core.spectral.grids import create_smooth_filter_mask, create_two_thirds_dealias_mask


class PhysicsDiscoverPiBlock(nn.Module):
    """Learn nonlinear PDE products via spectral derivatives and physical products."""

    def __init__(
        self,
        hidden_channels: int,
        num_derivative_branches: int = 4,
        num_product_pairs: int = 4,
        smooth_filter_strength: float = 1.0,
    ) -> None:
        super().__init__()
        self.hidden_channels = hidden_channels
        self.num_derivative_branches = num_derivative_branches
        self.num_product_pairs = num_product_pairs
        self.smooth_filter_strength = smooth_filter_strength

        self.freq2vec_pi = nn.Sequential(
            nn.Linear(2, 16),
            nn.GELU(),
            nn.Linear(16, 16),
            nn.GELU(),
            nn.Linear(16, num_derivative_branches),
        )

        self.weight_v = nn.Parameter(0.05 * torch.randn(num_product_pairs, num_derivative_branches))
        self.weight_w = nn.Parameter(0.05 * torch.randn(num_product_pairs, num_derivative_branches))
        self.sparse_mask = nn.Parameter(torch.full((num_product_pairs,), 0.1))
        self.agg_weight = nn.Parameter(0.05 * torch.randn(hidden_channels, num_product_pairs))

        self.register_buffer("dealias_mask", torch.empty(0), persistent=False)
        self.register_buffer("smooth_mask", torch.empty(0), persistent=False)
        self.register_buffer(
            "cached_derivative_multiplier_spec",
            torch.empty(0, dtype=torch.cfloat),
            persistent=False,
        )
        self._cached_derivative_signature: tuple[object, ...] | None = None

    def _frequency_encoder_version_signature(self) -> tuple[int, ...]:
        return tuple(int(parameter._version) for parameter in self.freq2vec_pi.parameters())

    def _build_derivative_cache_signature(
        self,
        k_grid: torch.Tensor,
        output_dtype: torch.dtype,
    ) -> tuple[object, ...]:
        return (
            tuple(k_grid.shape),
            str(k_grid.device),
            str(k_grid.dtype),
            str(output_dtype),
            *self._frequency_encoder_version_signature(),
        )

    def clear_runtime_cache(self) -> None:
        self.cached_derivative_multiplier_spec = torch.empty(
            0,
            dtype=torch.cfloat,
            device=self.cached_derivative_multiplier_spec.device,
        )
        self._cached_derivative_signature = None

    def train(self, mode: bool = True) -> "PhysicsDiscoverPiBlock":
        if mode:
            self.clear_runtime_cache()
        return super().train(mode)

    def _refresh_frequency_masks(self, k_grid: torch.Tensor) -> None:
        expected_mask_shape = k_grid.shape[:-1]
        if (
            self.dealias_mask.numel() == 0
            or tuple(self.dealias_mask.shape) != tuple(expected_mask_shape)
            or self.dealias_mask.device != k_grid.device
        ):
            self.dealias_mask = create_two_thirds_dealias_mask(k_grid)
            self.smooth_mask = create_smooth_filter_mask(
                k_grid,
                gamma=self.smooth_filter_strength,
                filter_order=8,
            )

    def _compute_derivative_multiplier_spec(
        self,
        k_grid: torch.Tensor,
        output_dtype: torch.dtype,
    ) -> torch.Tensor:
        flattened_k_grid = k_grid.reshape(-1, 2)
        derivative_feature_embedding = self.freq2vec_pi(flattened_k_grid)
        derivative_feature_embedding = derivative_feature_embedding.reshape(
            *k_grid.shape[:-1],
            self.num_derivative_branches,
        )
        derivative_feature_embedding = derivative_feature_embedding.squeeze(1).permute(0, 3, 1, 2)
        return torch.complex(
            torch.zeros_like(derivative_feature_embedding),
            derivative_feature_embedding,
        ).to(output_dtype)

    def _get_derivative_multiplier_spec(
        self,
        k_grid: torch.Tensor,
        output_dtype: torch.dtype,
    ) -> torch.Tensor:
        use_runtime_cache = (not self.training) and (not torch.is_grad_enabled())
        cache_signature = self._build_derivative_cache_signature(k_grid, output_dtype)
        if (
            use_runtime_cache
            and self.cached_derivative_multiplier_spec.numel() > 0
            and self._cached_derivative_signature == cache_signature
        ):
            return self.cached_derivative_multiplier_spec

        derivative_multiplier_spec = self._compute_derivative_multiplier_spec(k_grid, output_dtype)
        if use_runtime_cache:
            self.cached_derivative_multiplier_spec = derivative_multiplier_spec.detach()
            self._cached_derivative_signature = cache_signature
        return derivative_multiplier_spec

    def forward(self, x_spec: torch.Tensor, k_grid: torch.Tensor) -> torch.Tensor:
        if not torch.is_complex(x_spec):
            raise TypeError("PhysicsDiscoverPiBlock expects complex spectral input.")
        if k_grid.ndim != 5 or k_grid.shape[-1] != 2:
            raise ValueError(
                "Expected k_grid shape [1, 1, H, W//2+1, 2], "
                f"but received {tuple(k_grid.shape)}."
            )

        self._refresh_frequency_masks(k_grid)

        _, _, spectral_height, spectral_half_width = x_spec.shape
        spatial_width = (spectral_half_width - 1) * 2

        derivative_multiplier_spec = self._get_derivative_multiplier_spec(
            k_grid=k_grid,
            output_dtype=x_spec.dtype,
        )

        mean_channel_spec = x_spec.mean(dim=1)
        derivative_feature_library_spec = mean_channel_spec.unsqueeze(1) * derivative_multiplier_spec

        weight_v_complex = self.weight_v.to(derivative_feature_library_spec.dtype)
        weight_w_complex = self.weight_w.to(derivative_feature_library_spec.dtype)
        v_branches_spec = torch.einsum(
            "brhw,qr->bqhw",
            derivative_feature_library_spec,
            weight_v_complex,
        )
        w_branches_spec = torch.einsum(
            "brhw,qr->bqhw",
            derivative_feature_library_spec,
            weight_w_complex,
        )

        stacked_branches_spec = torch.cat((v_branches_spec, w_branches_spec), dim=1)
        stacked_branches_phys = torch.fft.irfftn(
            stacked_branches_spec,
            s=(spectral_height, spatial_width),
            dim=(-2, -1),
        )
        v_branches_phys, w_branches_phys = stacked_branches_phys.split(
            self.num_product_pairs,
            dim=1,
        )

        nonlinear_product_phys = v_branches_phys * w_branches_phys
        sparse_gate = self.sparse_mask.view(1, -1, 1, 1)
        nonlinear_product_phys = nonlinear_product_phys * sparse_gate

        product_spec = torch.fft.rfftn(
            nonlinear_product_phys,
            s=(spectral_height, spatial_width),
            dim=(-2, -1),
        )

        filtered_spec = product_spec * self.dealias_mask * self.smooth_mask
        aggregation_weight_complex = self.agg_weight.to(filtered_spec.dtype)
        aggregated_spec = torch.einsum("bqhw,cq->bchw", filtered_spec, aggregation_weight_complex)
        return aggregated_spec.to(torch.cfloat)

    def get_sparsity_loss(self) -> torch.Tensor:
        return torch.norm(self.sparse_mask, p=1)