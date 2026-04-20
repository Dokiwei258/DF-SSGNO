"""Train and evaluate four standard PDE tasks with the clean DF-SSGNO core models."""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

try:
    from apebench.scenarios import scenario_dict
except ImportError as exc:  # pragma: no cover - handled at runtime for missing optional dep.
    raise SystemExit(
        "apebench is required for scripts/demo_train_four_pdes.py. "
        "Install it with `pip install -r requirements.txt`."
    ) from exc

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from dfssgno_core.factory import build_core_model, count_model_parameters, default_core_hyperparameters
from dfssgno_core.spectral.grids import create_rfft_wave_number_grid


EPS = 1.0e-8
SUPPORTED_MODEL_TYPES = ["dfssgno", "fno", "unet", "iufno", "lite_edge", "lite_edge_banded"]


@dataclass(frozen=True)
class PDESpec:
    name: str
    label: str
    scenario_key: str
    state_kind: str
    scenario_kwargs: Dict[str, Any]


PDE_SPECS: Dict[str, PDESpec] = {
    "kolmogorov_2d": PDESpec(
        name="kolmogorov_2d",
        label="Kolmogorov 2D",
        scenario_key="phy_kolm_flow",
        state_kind="scalar_vorticity_2d",
        scenario_kwargs={
            "num_spatial_dims": 2,
            "num_points": 48,
            "num_channels": 1,
            "num_warmup_steps": 500,
            "num_train_samples": 50,
            "train_temporal_horizon": 50,
            "num_test_samples": 30,
            "test_temporal_horizon": 200,
            "num_substeps": 20,
        },
    ),
    "decaying_turbulence_2d": PDESpec(
        name="decaying_turbulence_2d",
        label="Decaying Turbulence 2D",
        scenario_key="phy_decay_turb",
        state_kind="scalar_vorticity_2d",
        scenario_kwargs={
            "num_spatial_dims": 2,
            "num_points": 48,
            "num_channels": 1,
            "num_warmup_steps": 0,
            "num_train_samples": 50,
            "train_temporal_horizon": 50,
            "num_test_samples": 30,
            "test_temporal_horizon": 200,
            "num_substeps": 1,
        },
    ),
    "burgers_2d": PDESpec(
        name="burgers_2d",
        label="Burgers 2D",
        scenario_key="phy_burgers",
        state_kind="vector_velocity_2d",
        scenario_kwargs={
            "num_spatial_dims": 2,
            "num_points": 48,
            "num_channels": 2,
            "num_warmup_steps": 0,
            "num_train_samples": 50,
            "train_temporal_horizon": 50,
            "num_test_samples": 30,
            "test_temporal_horizon": 200,
            "num_substeps": 1,
        },
    ),
    "kuramoto_sivashinsky_1d": PDESpec(
        name="kuramoto_sivashinsky_1d",
        label="Kuramoto-Sivashinsky 1D",
        scenario_key="phy_ks",
        state_kind="scalar_1d",
        scenario_kwargs={
            "num_spatial_dims": 1,
            "num_points": 160,
            "num_channels": 1,
            "num_warmup_steps": 500,
            "num_train_samples": 50,
            "train_temporal_horizon": 50,
            "num_test_samples": 30,
            "test_temporal_horizon": 200,
            "num_substeps": 1,
        },
    ),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-type", default="dfssgno", choices=SUPPORTED_MODEL_TYPES, help="Single model type for backward-compatible runs.")
    parser.add_argument(
        "--model-types",
        nargs="+",
        choices=SUPPORTED_MODEL_TYPES,
        help="Run multiple model types and write a joint comparison report.",
    )
    parser.add_argument(
        "--pdes",
        nargs="+",
        default=list(PDE_SPECS.keys()),
        choices=list(PDE_SPECS.keys()),
        help="Subset of PDEs to run.",
    )
    parser.add_argument("--epochs", type=int, default=20, help="Training epochs for each PDE.")
    parser.add_argument("--batch-size", type=int, default=8, help="One-step training batch size.")
    parser.add_argument("--learning-rate", type=float, default=1.0e-3, help="Adam learning rate.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument(
        "--device",
        default="auto",
        choices=["auto", "cuda", "cpu"],
        help="Training device. `auto` prefers CUDA when available.",
    )
    parser.add_argument(
        "--output-tag",
        default="apebench_four_pdes",
        help="Top-level folder tag under runs/ and reports/.",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip PDEs that already have a checkpoint and evaluation file in the chosen output tag.",
    )
    parser.add_argument(
        "--reuse-training-artifacts",
        action="store_true",
        help="Reuse existing checkpoints/history/metadata and rerun evaluation/report generation only.",
    )
    parser.add_argument(
        "--spectral-amplitude-loss-weight",
        type=float,
        default=0.0,
        help="Optional spectral log-amplitude loss added to the training objective.",
    )
    parser.add_argument(
        "--train-one-step-loss-weight",
        type=float,
        default=1.0,
        help="Weight on one-step relative L2 loss.",
    )
    return parser.parse_args()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device_name: str) -> torch.device:
    if device_name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device_name == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA was requested but no CUDA device is available.")
    return torch.device(device_name)


def resolve_model_types(args: argparse.Namespace) -> List[str]:
    if args.model_types:
        return list(dict.fromkeys(args.model_types))
    return [args.model_type]


def resolve_model_hyperparameters(model_type: str, pde_spec: PDESpec) -> Dict[str, Any]:
    model_hyperparameters = default_core_hyperparameters(model_type)
    if model_type not in {"lite_edge", "lite_edge_banded"}:
        return model_hyperparameters

    scenario_kwargs = pde_spec.scenario_kwargs
    if pde_spec.state_kind == "scalar_vorticity_2d":
        model_hyperparameters.update(
            {
                "state_kind": "scalar_vorticity_2d",
                "linear_family": "viscous",
                "viscosity_init": float(scenario_kwargs.get("diffusivity", 1.0e-2)),
                "forcing_kind": "kolmogorov" if pde_spec.name == "kolmogorov_2d" else "none",
                "num_forcing_modes": 4 if pde_spec.name == "kolmogorov_2d" else 0,
                "low_mode_count": 10,
                "hidden_state_dim": 16,
                "mlp_hidden_dim": 24,
            }
        )
        return model_hyperparameters

    if pde_spec.state_kind == "vector_velocity_2d":
        model_hyperparameters.update(
            {
                "state_kind": "vector_velocity_2d",
                "linear_family": "viscous",
                "viscosity_init": float(scenario_kwargs.get("diffusion_coef", scenario_kwargs.get("diffusivity", 3.0e-4))),
                "forcing_kind": "none",
                "num_forcing_modes": 0,
                "low_mode_count": 8,
                "hidden_state_dim": 16,
                "mlp_hidden_dim": 24,
            }
        )
        return model_hyperparameters

    if pde_spec.state_kind == "scalar_1d":
        model_hyperparameters.update(
            {
                "state_kind": "scalar_1d",
                "linear_family": "ks1d",
                "forcing_kind": "none",
                "num_forcing_modes": 0,
                "low_mode_count": 12,
                "hidden_state_dim": 16,
                "mlp_hidden_dim": 24,
                "instability_weight_init": 0.5,
                "hyperdiffusion_weight_init": 4.0,
            }
        )
        return model_hyperparameters

    return model_hyperparameters


def ensure_spatial_tensor(array: np.ndarray | torch.Tensor, device: torch.device | None = None) -> torch.Tensor:
    if isinstance(array, np.ndarray):
        tensor = torch.from_numpy(np.array(array, dtype=np.float32, copy=True))
    else:
        tensor = torch.as_tensor(array, dtype=torch.float32)
    if tensor.ndim == 3:
        tensor = tensor.unsqueeze(-2)
    if tensor.ndim != 4:
        raise ValueError(f"Expected [B, C, H, W] or [B, C, W], received {tuple(tensor.shape)}.")
    if device is not None:
        tensor = tensor.to(device=device)
    return tensor.contiguous()


def rollout_to_spatial_tensor(array: np.ndarray | torch.Tensor, device: torch.device | None = None) -> torch.Tensor:
    if isinstance(array, np.ndarray):
        tensor = torch.from_numpy(np.array(array, dtype=np.float32, copy=True))
    else:
        tensor = torch.as_tensor(array, dtype=torch.float32)
    if tensor.ndim == 4:
        tensor = tensor.unsqueeze(-2)
    if tensor.ndim != 5:
        raise ValueError(f"Expected [B, T, C, H, W] or [B, T, C, W], received {tuple(tensor.shape)}.")
    if device is not None:
        tensor = tensor.to(device=device)
    return tensor.contiguous()


def make_k_grid(spatial_height: int, spatial_width: int, device: torch.device) -> torch.Tensor:
    return create_rfft_wave_number_grid(
        spatial_height=spatial_height,
        spatial_width=spatial_width,
        device=device,
        dtype=torch.float32,
    )


def to_spectral(field: torch.Tensor) -> torch.Tensor:
    return torch.fft.rfftn(field, s=field.shape[-2:], dim=(-2, -1)).to(torch.cfloat)


def to_physical(field_spec: torch.Tensor, spatial_shape: Tuple[int, int]) -> torch.Tensor:
    return torch.fft.irfftn(field_spec, s=spatial_shape, dim=(-2, -1)).real.to(torch.float32)


def run_model_step(
    model: torch.nn.Module,
    input_spec: torch.Tensor,
    k_grid: torch.Tensor,
    dt_value: float,
) -> torch.Tensor:
    try:
        return model(input_spec, k_grid, dt_override=dt_value)
    except TypeError as exc:
        if "dt_override" not in str(exc):
            raise
        return model(input_spec, k_grid)


def relative_l2_batch(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    prediction_flat = prediction.to(torch.float64).reshape(prediction.shape[0], -1)
    target_flat = target.to(torch.float64).reshape(target.shape[0], -1)
    numerator = torch.linalg.vector_norm(prediction_flat - target_flat, dim=1)
    denominator = torch.linalg.vector_norm(target_flat, dim=1).clamp_min(EPS)
    return numerator / denominator


def mean_relative_l2(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return relative_l2_batch(prediction, target).mean()


def spectral_log_amplitude_loss(prediction_spec: torch.Tensor, target_spec: torch.Tensor) -> torch.Tensor:
    prediction_log = torch.log1p(prediction_spec.abs())
    target_log = torch.log1p(target_spec.abs())
    return torch.mean((prediction_log - target_log).square())


def build_train_pairs(train_rollout: np.ndarray) -> Tuple[torch.Tensor, torch.Tensor]:
    rollout_tensor = rollout_to_spatial_tensor(train_rollout)
    inputs = rollout_tensor[:, :-1].reshape(-1, *rollout_tensor.shape[2:])
    targets = rollout_tensor[:, 1:].reshape(-1, *rollout_tensor.shape[2:])
    return inputs, targets


def evaluate_one_step_loss(
    model: torch.nn.Module,
    inputs: torch.Tensor,
    targets: torch.Tensor,
    k_grid: torch.Tensor,
    dt_value: float,
    batch_size: int,
    device: torch.device,
) -> float:
    loader = DataLoader(TensorDataset(inputs, targets), batch_size=batch_size, shuffle=False)
    weighted_sum = 0.0
    num_examples = 0
    model.eval()
    with torch.no_grad():
        for batch_input, batch_target in loader:
            batch_input = batch_input.to(device=device)
            batch_target = batch_target.to(device=device)
            prediction_spec = run_model_step(model, to_spectral(batch_input), k_grid, dt_value)
            prediction = to_physical(prediction_spec, batch_input.shape[-2:])
            batch_loss = mean_relative_l2(prediction, batch_target)
            current_batch_size = int(batch_input.shape[0])
            weighted_sum += float(batch_loss.detach().cpu()) * current_batch_size
            num_examples += current_batch_size
    return weighted_sum / max(num_examples, 1)


def train_model_for_pde(
    pde_spec: PDESpec,
    model_type: str,
    args: argparse.Namespace,
    device: torch.device,
    run_dir: Path,
) -> Tuple[Dict[str, Any], Dict[str, Any], torch.nn.Module, Dict[str, Any]]:
    scenario = scenario_dict[pde_spec.scenario_key](**pde_spec.scenario_kwargs)
    train_rollout = np.asarray(scenario.get_train_data(), dtype=np.float32)
    test_rollout = np.asarray(scenario.get_test_data(), dtype=np.float32)

    train_inputs, train_targets = build_train_pairs(train_rollout)
    test_inputs, test_targets = build_train_pairs(test_rollout)

    sample_shape = tuple(train_inputs.shape[1:])
    spatial_height = int(sample_shape[-2])
    spatial_width = int(sample_shape[-1])
    k_grid = make_k_grid(spatial_height, spatial_width, device=device)

    model_hyperparameters = resolve_model_hyperparameters(model_type, pde_spec)
    model = build_core_model(
        model_type=model_type,
        channel_count=int(train_inputs.shape[1]),
        hyperparameters=model_hyperparameters,
    ).to(device=device)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    train_loader = DataLoader(
        TensorDataset(train_inputs, train_targets),
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=False,
    )

    best_val_rel_l2 = math.inf
    history: Dict[str, Any] = {
        "train_rel_l2": [],
        "train_amplitude_loss": [],
        "train_total_loss": [],
        "val_rel_l2": [],
    }

    dt_value = float(scenario.dt)
    training_start = time.perf_counter()
    for _epoch_index in range(args.epochs):
        model.train()
        rel_l2_sum = 0.0
        amplitude_sum = 0.0
        total_sum = 0.0
        num_examples = 0

        for batch_input, batch_target in train_loader:
            batch_input = batch_input.to(device=device)
            batch_target = batch_target.to(device=device)
            input_spec = to_spectral(batch_input)
            target_spec = to_spectral(batch_target)
            prediction_spec = run_model_step(model, input_spec, k_grid, dt_value)
            prediction = to_physical(prediction_spec, batch_input.shape[-2:])

            rel_l2 = mean_relative_l2(prediction, batch_target)
            amplitude_loss = spectral_log_amplitude_loss(prediction_spec, target_spec)
            total_loss = (
                args.train_one_step_loss_weight * rel_l2
                + args.spectral_amplitude_loss_weight * amplitude_loss
            )

            optimizer.zero_grad(set_to_none=True)
            total_loss.backward()
            optimizer.step()

            current_batch_size = int(batch_input.shape[0])
            rel_l2_sum += float(rel_l2.detach().cpu()) * current_batch_size
            amplitude_sum += float(amplitude_loss.detach().cpu()) * current_batch_size
            total_sum += float(total_loss.detach().cpu()) * current_batch_size
            num_examples += current_batch_size

        epoch_train_rel_l2 = rel_l2_sum / max(num_examples, 1)
        epoch_train_amplitude_loss = amplitude_sum / max(num_examples, 1)
        epoch_train_total_loss = total_sum / max(num_examples, 1)
        epoch_val_rel_l2 = evaluate_one_step_loss(
            model=model,
            inputs=test_inputs,
            targets=test_targets,
            k_grid=k_grid,
            dt_value=dt_value,
            batch_size=args.batch_size,
            device=device,
        )

        history["train_rel_l2"].append(epoch_train_rel_l2)
        history["train_amplitude_loss"].append(epoch_train_amplitude_loss)
        history["train_total_loss"].append(epoch_train_total_loss)
        history["val_rel_l2"].append(epoch_val_rel_l2)

        if epoch_val_rel_l2 < best_val_rel_l2:
            best_val_rel_l2 = epoch_val_rel_l2
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "model_type": model_type,
                    "pde": pde_spec.name,
                    "model_hyperparameters": model_hyperparameters,
                    "scenario_key": pde_spec.scenario_key,
                    "scenario_kwargs": pde_spec.scenario_kwargs,
                },
                run_dir / "best.pt",
            )

    training_time_seconds = time.perf_counter() - training_start
    trainable_parameter_count = count_model_parameters(model)
    history["training_time_seconds"] = training_time_seconds
    history["parameter_count"] = trainable_parameter_count
    history["trainable_parameter_count"] = trainable_parameter_count

    metadata = {
        "pde": pde_spec.name,
        "label": pde_spec.label,
        "model_type": model_type,
        "model_hyperparameters": model_hyperparameters,
        "scenario_key": pde_spec.scenario_key,
        "scenario_kwargs": pde_spec.scenario_kwargs,
        "parameter_count": trainable_parameter_count,
        "trainable_parameter_count": trainable_parameter_count,
        "training_time_seconds": training_time_seconds,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "device": str(device),
        "train_rollout_horizon": 1,
        "train_one_step_loss_weight": args.train_one_step_loss_weight,
        "train_rollout_loss_weight": 0.0,
        "train_rollout_terminal_loss_weight": 0.0,
        "train_rollout_terminal_rms_loss_weight": 0.0,
        "spectral_amplitude_loss_weight": args.spectral_amplitude_loss_weight,
        "spectral_amplitude_low_band_weight": 1.0,
        "spectral_amplitude_mid_band_weight": 1.0,
        "spectral_amplitude_high_band_weight": 1.0,
        "seed": args.seed,
        "skip_existing": bool(args.skip_existing),
    }

    with (run_dir / "history.json").open("w", encoding="utf-8") as handle:
        json.dump(history, handle, indent=2)
    with (run_dir / "metadata.json").open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)

    checkpoint = torch.load(run_dir / "best.pt", map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    extras = {
        "scenario": scenario,
        "test_rollout": test_rollout,
    }
    return history, metadata, model, extras


def load_existing_training_artifacts(
    pde_spec: PDESpec,
    model_type: str,
    args: argparse.Namespace,
    device: torch.device,
    run_dir: Path,
) -> Tuple[Dict[str, Any], Dict[str, Any], torch.nn.Module, Dict[str, Any]]:
    history_path = run_dir / "history.json"
    metadata_path = run_dir / "metadata.json"
    checkpoint_path = run_dir / "best.pt"
    if not history_path.exists() or not metadata_path.exists() or not checkpoint_path.exists():
        raise SystemExit(
            f"Missing training artifacts for {pde_spec.name}. Expected history.json, metadata.json, and best.pt in {run_dir}."
        )

    with history_path.open("r", encoding="utf-8") as handle:
        history = json.load(handle)
    with metadata_path.open("r", encoding="utf-8") as handle:
        metadata = json.load(handle)

    channel_count = int(pde_spec.scenario_kwargs["num_channels"])
    model_hyperparameters = metadata.get("model_hyperparameters", resolve_model_hyperparameters(model_type, pde_spec))
    model = build_core_model(
        model_type=model_type,
        channel_count=channel_count,
        hyperparameters=model_hyperparameters,
    ).to(device=device)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model_state_dict = checkpoint["model_state_dict"] if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint else checkpoint
    model.load_state_dict(model_state_dict)
    model.eval()

    scenario = scenario_dict[pde_spec.scenario_key](**pde_spec.scenario_kwargs)
    extras = {
        "scenario": scenario,
        "test_rollout": np.asarray(scenario.get_test_data(), dtype=np.float32),
    }
    return history, metadata, model, extras


def compute_vorticity_velocity(field: torch.Tensor) -> torch.Tensor:
    field = field.to(torch.float64)
    omega = field[:, :, 0]
    spatial_height = int(omega.shape[-2])
    spatial_width = int(omega.shape[-1])
    omega_spec = torch.fft.rfftn(omega, s=(spatial_height, spatial_width), dim=(-2, -1))
    ky = (torch.fft.fftfreq(spatial_height, d=1.0, device=field.device) * spatial_height).view(1, 1, spatial_height, 1)
    kx = (torch.fft.rfftfreq(spatial_width, d=1.0, device=field.device) * spatial_width).view(1, 1, 1, -1)
    k_squared = kx.square() + ky.square()
    safe_inverse = torch.where(k_squared > 0.0, 1.0 / k_squared, torch.zeros_like(k_squared))
    u_spec = (1j * ky) * safe_inverse * omega_spec
    v_spec = (-1j * kx) * safe_inverse * omega_spec
    u = torch.fft.irfftn(u_spec, s=(spatial_height, spatial_width), dim=(-2, -1)).real
    v = torch.fft.irfftn(v_spec, s=(spatial_height, spatial_width), dim=(-2, -1)).real
    return torch.stack([u, v], dim=2)


def compute_rms_curve(field: torch.Tensor) -> torch.Tensor:
    field = field.to(torch.float64)
    return torch.sqrt(field.square().mean(dim=tuple(range(2, field.ndim))).clamp_min(EPS)).mean(dim=0)


def compute_energy_spectrum_evolution(field: torch.Tensor, state_kind: str) -> torch.Tensor:
    field = field.to(torch.float64)
    spatial_height = int(field.shape[-2])
    spatial_width = int(field.shape[-1])

    if state_kind == "scalar_vorticity_2d":
        velocity = compute_vorticity_velocity(field)
        velocity_spec = torch.fft.rfftn(velocity, s=(spatial_height, spatial_width), dim=(-2, -1))
        spectral_energy = 0.5 * velocity_spec.abs().square().sum(dim=2) / float(spatial_height * spatial_width) ** 2
        ky = (torch.fft.fftfreq(spatial_height, d=1.0, device=field.device) * spatial_height).view(spatial_height, 1)
        kx = (torch.fft.rfftfreq(spatial_width, d=1.0, device=field.device) * spatial_width).view(1, -1)
        shells = torch.floor(torch.sqrt(ky.square() + kx.square())).to(torch.long)
        max_shell = spatial_width // 2
        shell_curves = []
        for shell_index in range(1, max_shell + 1):
            shell_mask = shells == shell_index
            shell_energy = spectral_energy[..., shell_mask].sum(dim=-1)
            shell_curves.append(shell_energy)
        return torch.stack(shell_curves, dim=-1).mean(dim=0)

    if state_kind == "vector_velocity_2d":
        velocity_spec = torch.fft.rfftn(field, s=(spatial_height, spatial_width), dim=(-2, -1))
        spectral_energy = 0.5 * velocity_spec.abs().square().sum(dim=2) / float(spatial_height * spatial_width) ** 2
        ky = (torch.fft.fftfreq(spatial_height, d=1.0, device=field.device) * spatial_height).view(spatial_height, 1)
        kx = (torch.fft.rfftfreq(spatial_width, d=1.0, device=field.device) * spatial_width).view(1, -1)
        shells = torch.floor(torch.sqrt(ky.square() + kx.square())).to(torch.long)
        max_shell = spatial_width // 2
        shell_curves = []
        for shell_index in range(1, max_shell + 1):
            shell_mask = shells == shell_index
            shell_energy = spectral_energy[..., shell_mask].sum(dim=-1)
            shell_curves.append(shell_energy)
        return torch.stack(shell_curves, dim=-1).mean(dim=0)

    if state_kind == "scalar_1d":
        field_spec = torch.fft.rfftn(field, s=(spatial_height, spatial_width), dim=(-2, -1))
        spectral_energy = 0.5 * field_spec.abs().square() / float(spatial_width) ** 2
        return spectral_energy[:, :, 0, 0].mean(dim=0)

    raise ValueError(f"Unsupported state kind: {state_kind}")


def compute_observables(field: torch.Tensor, state_kind: str) -> Dict[str, torch.Tensor]:
    field = field.to(torch.float64)
    observables: Dict[str, torch.Tensor] = {}
    spectrum = compute_energy_spectrum_evolution(field, state_kind=state_kind)
    high_cutoff = max(int(spectrum.shape[-1] * 2 / 3), 1)

    if state_kind == "scalar_vorticity_2d":
        velocity = compute_vorticity_velocity(field)
        observables["enstrophy"] = field.square().mean(dim=(2, 3, 4)).mean(dim=0)
        observables["kinetic_energy_proxy"] = 0.5 * velocity.square().sum(dim=2).mean(dim=(2, 3)).mean(dim=0)
        observables["high_frequency_energy"] = spectrum[:, high_cutoff:].sum(dim=-1)
        return observables

    if state_kind == "vector_velocity_2d":
        observables["kinetic_energy"] = 0.5 * field.square().sum(dim=2).mean(dim=(2, 3)).mean(dim=0)
        observables["mass"] = field.mean(dim=(2, 3, 4)).mean(dim=0)
        return observables

    if state_kind == "scalar_1d":
        observables["total_energy"] = 0.5 * field.square().mean(dim=(2, 3, 4)).mean(dim=0)
        observables["spatial_mean"] = field.mean(dim=(2, 3, 4)).mean(dim=0)
        observables["high_frequency_energy"] = spectrum[:, high_cutoff:].sum(dim=-1)
        return observables

    raise ValueError(f"Unsupported state kind: {state_kind}")


def compute_reynolds_stress_curve(field: torch.Tensor, state_kind: str) -> torch.Tensor | None:
    field = field.to(torch.float64)
    if state_kind == "scalar_vorticity_2d":
        velocity = compute_vorticity_velocity(field)
        return (velocity[:, :, 0] * velocity[:, :, 1]).mean(dim=(2, 3)).mean(dim=0)
    if state_kind == "vector_velocity_2d":
        return (field[:, :, 0] * field[:, :, 1]).mean(dim=(2, 3)).mean(dim=0)
    return None


def autoregressive_rollout(
    model: torch.nn.Module,
    initial_state: torch.Tensor,
    horizon: int,
    k_grid: torch.Tensor,
    dt_value: float,
) -> Tuple[torch.Tensor, float]:
    predictions = []
    current_state = initial_state
    inference_start = time.perf_counter()
    with torch.no_grad():
        for _step_index in range(horizon):
            current_spec = to_spectral(current_state)
            next_spec = run_model_step(model, current_spec, k_grid, dt_value)
            next_state = to_physical(next_spec, current_state.shape[-2:])
            if not torch.isfinite(next_state).all():
                break
            current_state = next_state
            predictions.append(current_state)
    inference_time_seconds = time.perf_counter() - inference_start
    if not predictions:
        empty_rollout = initial_state.new_empty((initial_state.shape[0], 0, *initial_state.shape[1:]))
        return empty_rollout, inference_time_seconds
    return torch.stack(predictions, dim=1), inference_time_seconds


def evaluate_rollout(
    model: torch.nn.Module,
    pde_spec: PDESpec,
    scenario: Any,
    test_rollout: np.ndarray,
    device: torch.device,
) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    test_tensor = rollout_to_spatial_tensor(test_rollout, device=device)
    initial_state = test_tensor[:, 0]
    target_rollout = test_tensor[:, 1:]
    k_grid = make_k_grid(int(initial_state.shape[-2]), int(initial_state.shape[-1]), device=device)

    prediction_rollout, inference_time_seconds = autoregressive_rollout(
        model=model,
        initial_state=initial_state,
        horizon=int(target_rollout.shape[1]),
        k_grid=k_grid,
        dt_value=float(scenario.dt),
    )

    if int(prediction_rollout.shape[1]) == 0:
        raise RuntimeError(f"Rollout for {pde_spec.name} became non-finite at the first autoregressive step.")

    prediction_cpu = prediction_rollout.detach().cpu().to(torch.float64)
    target_cpu = target_rollout[:, : prediction_cpu.shape[1]].detach().cpu().to(torch.float64)
    nrmse_curve = relative_l2_batch(
        prediction_cpu.reshape(-1, *prediction_cpu.shape[2:]),
        target_cpu.reshape(-1, *target_cpu.shape[2:]),
    ).view(prediction_cpu.shape[0], prediction_cpu.shape[1]).mean(dim=0)

    prediction_rms_curve = compute_rms_curve(prediction_cpu)
    target_rms_curve = compute_rms_curve(target_cpu)
    final_rms_relative_error = float(
        torch.mean(
            torch.abs(prediction_rms_curve[-1] - target_rms_curve[-1]) / target_rms_curve[-1].abs().clamp_min(EPS)
        ).item()
    )

    prediction_spectrum = compute_energy_spectrum_evolution(prediction_cpu, state_kind=pde_spec.state_kind)
    target_spectrum = compute_energy_spectrum_evolution(target_cpu, state_kind=pde_spec.state_kind)
    energy_spectrum_relative_error = float(
        torch.linalg.vector_norm(prediction_spectrum[-1] - target_spectrum[-1]).item()
        / torch.linalg.vector_norm(target_spectrum[-1]).clamp_min(EPS).item()
    )

    prediction_observables = compute_observables(prediction_cpu, state_kind=pde_spec.state_kind)
    target_observables = compute_observables(target_cpu, state_kind=pde_spec.state_kind)
    primary_observable_name = next(iter(prediction_observables.keys()))
    prediction_temporal_spectrum = torch.fft.rfft(prediction_observables[primary_observable_name])
    target_temporal_spectrum = torch.fft.rfft(target_observables[primary_observable_name])
    temporal_spectrum_relative_error = float(
        torch.linalg.vector_norm((prediction_temporal_spectrum - target_temporal_spectrum).abs()).item()
        / torch.linalg.vector_norm(target_temporal_spectrum.abs()).clamp_min(EPS).item()
    )

    prediction_reynolds = compute_reynolds_stress_curve(prediction_cpu, state_kind=pde_spec.state_kind)
    target_reynolds = compute_reynolds_stress_curve(target_cpu, state_kind=pde_spec.state_kind)
    reynolds_stress_abs_error: float | None
    if prediction_reynolds is None or target_reynolds is None:
        reynolds_stress_abs_error = None
    else:
        reynolds_stress_abs_error = float(torch.abs(prediction_reynolds[-1] - target_reynolds[-1]).item())

    evaluation = {
        "valid_steps": int(target_cpu.shape[1]),
        "requested_steps": int(target_rollout.shape[1]),
        "terminated_early_due_to_non_finite": bool(int(prediction_cpu.shape[1]) < int(target_rollout.shape[1])),
        "one_step_nrmse": float(nrmse_curve[0].item()),
        "final_nrmse": float(nrmse_curve[-1].item()),
        "gmean100": float(
            np.exp(np.mean(np.log(np.clip(nrmse_curve[: min(100, int(nrmse_curve.shape[0]))].numpy(), EPS, None))))
        ),
        "mean_nrmse_curve": nrmse_curve.numpy().tolist(),
        "diagnostics": {
            "final_rms_relative_error": final_rms_relative_error,
            "energy_spectrum_relative_error": energy_spectrum_relative_error,
            "temporal_spectrum_relative_error": temporal_spectrum_relative_error,
            "reynolds_stress_abs_error": reynolds_stress_abs_error,
        },
        "observables": {
            name: {
                "prediction_mean_curve": curve.numpy().tolist(),
                "target_mean_curve": target_observables[name].numpy().tolist(),
            }
            for name, curve in prediction_observables.items()
        },
        "prediction_spectrum_evolution": prediction_spectrum.numpy().tolist(),
        "target_spectrum_evolution": target_spectrum.numpy().tolist(),
        "inference_time_seconds": inference_time_seconds,
        "seconds_per_rollout_step": inference_time_seconds / max(int(target_cpu.shape[1]), 1),
    }

    analysis_arrays: Dict[str, np.ndarray] = {
        "mean_nrmse_curve": nrmse_curve.numpy(),
        "prediction_spectrum_evolution": prediction_spectrum.numpy(),
        "target_spectrum_evolution": target_spectrum.numpy(),
    }
    for name, curve in prediction_observables.items():
        analysis_arrays[f"{name}_prediction_mean_curve"] = curve.numpy()
        analysis_arrays[f"{name}_target_mean_curve"] = target_observables[name].numpy()
    return evaluation, analysis_arrays


def plot_training_history(history: Dict[str, Any], output_path: Path) -> None:
    epoch_index = np.arange(1, len(history["train_total_loss"]) + 1)
    figure, axis = plt.subplots(figsize=(7, 4))
    axis.plot(epoch_index, np.asarray(history["train_total_loss"]) + EPS, label="train total")
    axis.plot(epoch_index, np.asarray(history["train_rel_l2"]) + EPS, label="train rel L2")
    axis.plot(epoch_index, np.asarray(history["train_amplitude_loss"]) + EPS, label="train amp")
    if history.get("val_rel_l2"):
        axis.plot(epoch_index, np.asarray(history["val_rel_l2"]) + EPS, label="val rel L2")
    axis.set_yscale("log")
    axis.set_xlabel("Epoch")
    axis.set_ylabel("Loss")
    axis.set_title("Training history")
    axis.grid(True, alpha=0.25)
    axis.legend(frameon=False)
    figure.tight_layout()
    figure.savefig(output_path, dpi=200)
    plt.close(figure)


def plot_nrmse_curve(evaluation: Dict[str, Any], output_path: Path) -> None:
    curve = np.asarray(evaluation["mean_nrmse_curve"], dtype=np.float64)
    figure, axis = plt.subplots(figsize=(7, 4))
    axis.plot(np.arange(1, len(curve) + 1), curve, color="#0068b5", linewidth=2.0)
    axis.set_xlabel("Rollout step")
    axis.set_ylabel("Mean nRMSE")
    axis.set_title("Autoregressive rollout error")
    axis.grid(True, alpha=0.25)
    figure.tight_layout()
    figure.savefig(output_path, dpi=200)
    plt.close(figure)


def plot_observables(evaluation: Dict[str, Any], output_path: Path) -> None:
    observables = evaluation["observables"]
    item_count = len(observables)
    figure, axes = plt.subplots(item_count, 1, figsize=(7, max(3, 2.6 * item_count)), squeeze=False)
    for axis, (name, payload) in zip(axes[:, 0], observables.items()):
        prediction_curve = np.asarray(payload["prediction_mean_curve"], dtype=np.float64)
        target_curve = np.asarray(payload["target_mean_curve"], dtype=np.float64)
        steps = np.arange(1, len(prediction_curve) + 1)
        axis.plot(steps, target_curve, label="target", linewidth=2.0)
        axis.plot(steps, prediction_curve, label="prediction", linewidth=1.8)
        axis.set_title(name.replace("_", " "))
        axis.grid(True, alpha=0.25)
        axis.legend(frameon=False)
    axes[-1, 0].set_xlabel("Rollout step")
    figure.tight_layout()
    figure.savefig(output_path, dpi=200)
    plt.close(figure)


def plot_spectrum_evolution(evaluation: Dict[str, Any], output_path: Path) -> None:
    prediction_spectrum = np.asarray(evaluation["prediction_spectrum_evolution"], dtype=np.float64)
    target_spectrum = np.asarray(evaluation["target_spectrum_evolution"], dtype=np.float64)
    figure, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    shared_vmin = float(np.log10(np.maximum(min(prediction_spectrum.min(), target_spectrum.min()), EPS)))
    shared_vmax = float(np.log10(np.maximum(max(prediction_spectrum.max(), target_spectrum.max()), EPS)))
    for axis, image_data, title in (
        (axes[0], target_spectrum, "Target spectrum evolution"),
        (axes[1], prediction_spectrum, "Prediction spectrum evolution"),
    ):
        image = axis.imshow(
            np.log10(np.maximum(image_data.T, EPS)),
            aspect="auto",
            origin="lower",
            interpolation="nearest",
            vmin=shared_vmin,
            vmax=shared_vmax,
        )
        axis.set_title(title)
        axis.set_xlabel("Rollout step")
        axis.set_ylabel("Mode shell")
    figure.colorbar(image, ax=axes.ravel().tolist(), label="log10 energy")
    figure.savefig(output_path, dpi=200)
    plt.close(figure)


def plot_final_spectrum(evaluation: Dict[str, Any], output_path: Path) -> None:
    prediction_spectrum = np.asarray(evaluation["prediction_spectrum_evolution"], dtype=np.float64)[-1]
    target_spectrum = np.asarray(evaluation["target_spectrum_evolution"], dtype=np.float64)[-1]
    mode_index = np.arange(1, len(prediction_spectrum) + 1)
    figure, axis = plt.subplots(figsize=(7, 4))
    axis.semilogy(mode_index, np.maximum(target_spectrum, EPS), label="target", linewidth=2.0)
    axis.semilogy(mode_index, np.maximum(prediction_spectrum, EPS), label="prediction", linewidth=1.8)
    axis.set_xlabel("Mode shell")
    axis.set_ylabel("Energy")
    axis.set_title("Final-step energy spectrum")
    axis.grid(True, alpha=0.25)
    axis.legend(frameon=False)
    figure.tight_layout()
    figure.savefig(output_path, dpi=200)
    plt.close(figure)


def format_metric(value: float | None) -> str:
    if value is None:
        return "n/a"
    if not math.isfinite(value):
        return str(value)
    abs_value = abs(value)
    if abs_value >= 1.0e4 or (0.0 < abs_value < 1.0e-3):
        return f"{value:.3e}"
    return f"{value:.6f}"


def write_suite_reports(
    report_root: Path,
    suite_payload: Dict[str, Any],
    model_type: str,
) -> None:
    model_report_root = report_root / model_type
    model_report_root.mkdir(parents=True, exist_ok=True)

    summary_json_path = model_report_root / "summary.json"
    with summary_json_path.open("w", encoding="utf-8") as handle:
        json.dump(suite_payload, handle, indent=2)

    table_lines = [
        f"# Four-PDE demo summary for {model_type}",
        "",
        "| PDE | GMean100 | Final nRMSE | One-step nRMSE | RMS err | Energy spectrum err | Temporal spectrum err | Reynolds err | Train s | Eval s |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for run in suite_payload["runs"]:
        evaluation = run["evaluation"]
        diagnostics = evaluation["diagnostics"]
        training = run["training"]
        table_lines.append(
            "| {label} | {gmean100} | {final_nrmse} | {one_step_nrmse} | {rms} | {spectrum} | {temporal} | {reynolds} | {train_s:.2f} | {eval_s:.2f} |".format(
                label=run["label"],
                gmean100=format_metric(evaluation["gmean100"]),
                final_nrmse=format_metric(evaluation["final_nrmse"]),
                one_step_nrmse=format_metric(evaluation["one_step_nrmse"]),
                rms=format_metric(diagnostics["final_rms_relative_error"]),
                spectrum=format_metric(diagnostics["energy_spectrum_relative_error"]),
                temporal=format_metric(diagnostics["temporal_spectrum_relative_error"]),
                reynolds=format_metric(diagnostics["reynolds_stress_abs_error"]),
                train_s=training["training_time_seconds"],
                eval_s=evaluation["inference_time_seconds"],
            )
        )

    table_lines.extend(["", "## Artifacts", ""])
    for run in suite_payload["runs"]:
        table_lines.extend(
            [
                f"### {run['label']}",
                "",
                f"- checkpoint: runs/{report_root.name}/{model_type}/{run['name']}/best.pt",
                f"- history json: runs/{report_root.name}/{model_type}/{run['name']}/history.json",
                f"- metadata json: runs/{report_root.name}/{model_type}/{run['name']}/metadata.json",
                f"- evaluation json: reports/{report_root.name}/{model_type}/{run['name']}/evaluation.json",
                f"- rollout npz: reports/{report_root.name}/{model_type}/{run['name']}/rollout_analysis.npz",
                f"- training plot: reports/{report_root.name}/{model_type}/{run['name']}/training_history.png",
                f"- nrmse plot: reports/{report_root.name}/{model_type}/{run['name']}/rollout_nrmse.png",
                f"- observables plot: reports/{report_root.name}/{model_type}/{run['name']}/observable_curves.png",
                f"- spectrum evolution plot: reports/{report_root.name}/{model_type}/{run['name']}/energy_spectrum_evolution.png",
                f"- final spectrum plot: reports/{report_root.name}/{model_type}/{run['name']}/final_energy_spectrum.png",
                "",
            ]
        )

    summary_md_path = model_report_root / "summary.md"
    summary_md_path.write_text("\n".join(table_lines), encoding="utf-8")


def write_comparison_reports(report_root: Path, suite_payloads: List[Dict[str, Any]]) -> None:
    flattened_runs: List[Dict[str, Any]] = []
    for suite_payload in suite_payloads:
        for run in suite_payload["runs"]:
            flattened_runs.append(
                {
                    "model_type": suite_payload["model_type"],
                    "device": suite_payload["device"],
                    "seed": suite_payload["seed"],
                    **run,
                }
            )

    comparison_json_path = report_root / "comparison.json"
    with comparison_json_path.open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "model_types": [suite_payload["model_type"] for suite_payload in suite_payloads],
                "device": suite_payloads[0]["device"] if suite_payloads else "n/a",
                "seed": suite_payloads[0]["seed"] if suite_payloads else None,
                "suite_seconds": sum(suite_payload["suite_seconds"] for suite_payload in suite_payloads),
                "suites": suite_payloads,
                "runs": flattened_runs,
            },
            handle,
            indent=2,
        )

    comparison_lines = [
        "# Four-PDE comparison",
        "",
        "| PDE | Model | GMean100 | Final nRMSE | One-step nRMSE | RMS err | Energy spectrum err | Temporal spectrum err | Reynolds err | Train s | Eval s |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for pde_name in PDE_SPECS:
        pde_runs = [run for run in flattened_runs if run["name"] == pde_name]
        pde_runs.sort(key=lambda run: [suite_payload["model_type"] for suite_payload in suite_payloads].index(run["model_type"]))
        for run in pde_runs:
            evaluation = run["evaluation"]
            diagnostics = evaluation["diagnostics"]
            training = run["training"]
            comparison_lines.append(
                "| {label} | {model_type} | {gmean100} | {final_nrmse} | {one_step_nrmse} | {rms} | {spectrum} | {temporal} | {reynolds} | {train_s:.2f} | {eval_s:.2f} |".format(
                    label=run["label"],
                    model_type=run["model_type"],
                    gmean100=format_metric(evaluation["gmean100"]),
                    final_nrmse=format_metric(evaluation["final_nrmse"]),
                    one_step_nrmse=format_metric(evaluation["one_step_nrmse"]),
                    rms=format_metric(diagnostics["final_rms_relative_error"]),
                    spectrum=format_metric(diagnostics["energy_spectrum_relative_error"]),
                    temporal=format_metric(diagnostics["temporal_spectrum_relative_error"]),
                    reynolds=format_metric(diagnostics["reynolds_stress_abs_error"]),
                    train_s=training["training_time_seconds"],
                    eval_s=evaluation["inference_time_seconds"],
                )
            )
    (report_root / "comparison.md").write_text("\n".join(comparison_lines), encoding="utf-8")


def validate_model_pde_compatibility(model_type: str, pde_names: Iterable[str]) -> None:
    if model_type not in SUPPORTED_MODEL_TYPES:
        raise SystemExit(f"Unsupported model type: {model_type}")


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    device = resolve_device(args.device)
    model_types = resolve_model_types(args)
    for model_type in model_types:
        validate_model_pde_compatibility(model_type, args.pdes)

    repo_root = Path(__file__).resolve().parents[1]
    comparison_root = repo_root / "reports" / args.output_tag
    comparison_root.mkdir(parents=True, exist_ok=True)

    suite_payloads: List[Dict[str, Any]] = []
    overall_start = time.perf_counter()
    for model_type in model_types:
        runs_root = repo_root / "runs" / args.output_tag / model_type
        reports_root = comparison_root / model_type
        runs_root.mkdir(parents=True, exist_ok=True)
        reports_root.mkdir(parents=True, exist_ok=True)

        suite_start = time.perf_counter()
        suite_runs: List[Dict[str, Any]] = []
        for pde_name in args.pdes:
            pde_spec = PDE_SPECS[pde_name]
            run_dir = runs_root / pde_name
            report_dir = reports_root / pde_name
            run_dir.mkdir(parents=True, exist_ok=True)
            report_dir.mkdir(parents=True, exist_ok=True)

            if args.skip_existing and (run_dir / "best.pt").exists() and (report_dir / "evaluation.json").exists():
                with (run_dir / "metadata.json").open("r", encoding="utf-8") as handle:
                    metadata = json.load(handle)
                with (report_dir / "evaluation.json").open("r", encoding="utf-8") as handle:
                    evaluation = json.load(handle)
                suite_runs.append(
                    {
                        "name": pde_spec.name,
                        "label": pde_spec.label,
                        "model_type": model_type,
                        "training": metadata,
                        "evaluation": evaluation,
                    }
                )
                continue

            if args.reuse_training_artifacts:
                history, metadata, model, extras = load_existing_training_artifacts(
                    pde_spec=pde_spec,
                    model_type=model_type,
                    args=args,
                    device=device,
                    run_dir=run_dir,
                )
            else:
                history, metadata, model, extras = train_model_for_pde(
                    pde_spec=pde_spec,
                    model_type=model_type,
                    args=args,
                    device=device,
                    run_dir=run_dir,
                )
            evaluation, analysis_arrays = evaluate_rollout(
                model=model,
                pde_spec=pde_spec,
                scenario=extras["scenario"],
                test_rollout=extras["test_rollout"],
                device=device,
            )

            with (report_dir / "evaluation.json").open("w", encoding="utf-8") as handle:
                json.dump(evaluation, handle, indent=2)
            np.savez(report_dir / "rollout_analysis.npz", **analysis_arrays)

            plot_training_history(history, report_dir / "training_history.png")
            plot_nrmse_curve(evaluation, report_dir / "rollout_nrmse.png")
            plot_observables(evaluation, report_dir / "observable_curves.png")
            plot_spectrum_evolution(evaluation, report_dir / "energy_spectrum_evolution.png")
            plot_final_spectrum(evaluation, report_dir / "final_energy_spectrum.png")

            suite_runs.append(
                {
                    "name": pde_spec.name,
                    "label": pde_spec.label,
                    "model_type": model_type,
                    "training": metadata,
                    "evaluation": evaluation,
                }
            )

        suite_payload = {
            "model_type": model_type,
            "device": str(device),
            "seed": args.seed,
            "suite_seconds": time.perf_counter() - suite_start,
            "runs": suite_runs,
        }
        write_suite_reports(report_root=comparison_root, suite_payload=suite_payload, model_type=model_type)
        suite_payloads.append(suite_payload)

    write_comparison_reports(report_root=comparison_root, suite_payloads=suite_payloads)

    print(json.dumps({
        "output_tag": args.output_tag,
        "model_types": model_types,
        "runs": {suite_payload["model_type"]: [run["name"] for run in suite_payload["runs"]] for suite_payload in suite_payloads},
        "suite_seconds": time.perf_counter() - overall_start,
    }, indent=2))


if __name__ == "__main__":
    main()