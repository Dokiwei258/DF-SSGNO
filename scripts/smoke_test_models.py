"""Minimal smoke test for all extracted clean-core models."""

from __future__ import annotations

import torch

from dfssgno_core import build_core_model, count_model_parameters


def main() -> None:
    model_types = [
        "dfssgno",
        "fno",
        "unet",
        "iufno",
        "lite_edge",
        "lite_edge_banded",
    ]
    x_spec = torch.randn(2, 1, 16, 9, dtype=torch.cfloat)
    k_grid = torch.randn(1, 1, 16, 9, 2)

    for model_type in model_types:
        model = build_core_model(model_type, channel_count=1)
        output_spec = model(x_spec, k_grid)
        print(model_type, tuple(output_spec.shape), count_model_parameters(model))


if __name__ == "__main__":
    main()