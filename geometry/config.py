"""Configuration and mathematical constraint contracts for GeoFlowNet."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Tuple


@dataclass(frozen=True)
class TheoryConstraints:
    """Explicit mathematical bounds and certification parameters for Theorems T1-T5."""

    # Theorem T1: Certified diffeomorphic residual flow bounds
    rho_max: float = 0.75
    num_flow_steps: int = 3
    grid_resolutions: Tuple[Tuple[int, int], ...] = ((3, 4), (5, 7))
    support_overlap: float = 1.65
    chord_subdivision_tol_px: float = 0.35
    max_subdivision_depth: int = 3

    # Theorem T2: Spatially varying Sobolev H^2 metric bounds
    mu0_base: float = 2e-3
    mu1_base: float = 1.5e-3
    mu2_min: float = 3e-4
    mu2_max: float = 6e-3
    gamma_reliability: float = 2.0
    ell_min: float = 0.25
    ell_max: float = 1.50

    # Theorem T3: Contaminated Gaussian-Outlier observation mixture
    inlier_sigma_min_px: float = 0.60
    inlier_sigma_max_px: float = 4.50
    outlier_support_factor: float = 1.05
    min_prior_pi: float = 0.05
    max_prior_pi: float = 0.98

    # Theorem T4 & T5: Damped Gauss-Newton & Certified Armijo line search
    gn_damping_init: float = 0.08
    gn_damping_min: float = 1e-3
    gn_damping_max: float = 5.0
    armijo_c: float = 1e-4
    backtrack_beta: float = 0.5
    max_backtracks: int = 8
    soft_volume_prior_weight: float = 0.05

    def __post_init__(self) -> None:
        if not (0.0 < self.rho_max < 1.0):
            raise ValueError(f"rho_max must lie in (0, 1) for Theorem T1, got {self.rho_max}.")
        if self.num_flow_steps < 1:
            raise ValueError("num_flow_steps must be >= 1.")
        if not (0.0 < self.mu2_min <= self.mu2_max):
            raise ValueError("Sobolev mu2 bounds must satisfy 0 < mu2_min <= mu2_max.")
        if not (0.0 < self.ell_min <= self.ell_max):
            raise ValueError("Local scale ell bounds must satisfy 0 < ell_min <= ell_max.")
        if not (0.0 < self.armijo_c < 1.0) or not (0.0 < self.backtrack_beta < 1.0):
            raise ValueError("Armijo c and backtrack_beta must lie in (0, 1).")


@dataclass(frozen=True)
class GeoFlowConfig:
    """Unified GeoFlowNet architecture configuration supporting multi-scale family & tasks."""

    scale_variant: str = "small"
    task_type: str = "echo_measure"  # "echo_measure" | "vos"
    input_size: Tuple[int, int] = (112, 112)
    in_channels: int = 1
    encoder_channels: int = 32
    shape_dim: int = 64
    motion_dim: int = 16
    decoder_hidden: Tuple[int, ...] = (256, 256)
    initializer_dim: int = 128
    initializer_layers: int = 2
    initializer_heads: int = 4
    iterations: int = 3
    normal_search_radius_px: Tuple[float, ...] = (12.0, 6.0, 3.0)
    normal_candidates: int = 25
    boundary_samples: int = 64
    neighbor_offsets: Tuple[int, ...] = (-4, -2, -1, 1, 2, 4)
    correspondence_radius_px: float = 16.0
    correspondence_grid_size: int = 9
    observation_hidden: int = 64
    token_dim: int = 128
    updater_layers: int = 2
    updater_heads: int = 4
    num_fourier_modes: int = 10
    use_soft_axis_prior: bool = True
    constraints: TheoryConstraints = field(default_factory=TheoryConstraints)

    def to_dict(self) -> dict:
        return asdict(self)


GEOFLOW_SCALE_PRESETS = {
    "nano": dict(
        scale_variant="nano",
        encoder_channels=16,
        shape_dim=32,
        motion_dim=8,
        decoder_hidden=(128, 128),
        initializer_dim=64,
        initializer_layers=1,
        initializer_heads=2,
        observation_hidden=32,
        token_dim=64,
        updater_layers=1,
        updater_heads=2,
        iterations=2,
        normal_search_radius_px=(12.0, 4.0),
        num_fourier_modes=8,
    ),
    "small": dict(
        scale_variant="small",
        encoder_channels=32,
        shape_dim=64,
        motion_dim=16,
        decoder_hidden=(256, 256),
        initializer_dim=128,
        initializer_layers=2,
        initializer_heads=4,
        observation_hidden=64,
        token_dim=128,
        updater_layers=2,
        updater_heads=4,
        iterations=3,
        normal_search_radius_px=(12.0, 6.0, 3.0),
        num_fourier_modes=10,
    ),
    "medium": dict(
        scale_variant="medium",
        encoder_channels=64,
        shape_dim=96,
        motion_dim=24,
        decoder_hidden=(384, 384),
        initializer_dim=192,
        initializer_layers=3,
        initializer_heads=6,
        observation_hidden=96,
        token_dim=192,
        updater_layers=3,
        updater_heads=6,
        iterations=3,
        normal_search_radius_px=(12.0, 6.0, 3.0),
        num_fourier_modes=12,
    ),
    "large": dict(
        scale_variant="large",
        encoder_channels=96,
        shape_dim=128,
        motion_dim=32,
        decoder_hidden=(512, 512),
        initializer_dim=256,
        initializer_layers=4,
        initializer_heads=8,
        observation_hidden=128,
        token_dim=256,
        updater_layers=4,
        updater_heads=8,
        iterations=3,
        normal_search_radius_px=(12.0, 6.0, 3.0),
        num_fourier_modes=12,
    ),
    "xlarge": dict(
        scale_variant="xlarge",
        encoder_channels=128,
        shape_dim=192,
        motion_dim=48,
        decoder_hidden=(768, 768),
        initializer_dim=384,
        initializer_layers=6,
        initializer_heads=8,
        observation_hidden=192,
        token_dim=384,
        updater_layers=6,
        updater_heads=8,
        iterations=3,
        normal_search_radius_px=(12.0, 6.0, 3.0),
        num_fourier_modes=14,
    ),
}


def build_geoflownet_scale_config(scale: str = "small", **overrides) -> GeoFlowConfig:
    key = scale.lower().strip()
    if key not in GEOFLOW_SCALE_PRESETS:
        raise ValueError(f"Unknown scale {scale!r}; choose from {tuple(GEOFLOW_SCALE_PRESETS)}")
    params = dict(GEOFLOW_SCALE_PRESETS[key])
    params.update(overrides)
    return GeoFlowConfig(**params)
