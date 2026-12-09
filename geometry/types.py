"""Core data structures and interpretable diagnostic contracts for GeoFlowNet.

Directly implements the unified GeometricState, ObservationPacket, MetricPacket,
CertificateReport, and SolverReport specified in Sections 6-8 of the GeoFlowNet
theoretical specification, supporting both PyTorch tensors and NumPy arrays.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional
import numpy as np
import torch


@dataclass
class RingContour:
    """Single closed contour ring with explicit topological metadata."""

    ring_id: int
    points: np.ndarray | torch.Tensor  # [M, 2] or [B, M, 2]
    parent_ring_id: Optional[int] = None
    is_hole: bool = False
    orientation: int = 1  # +1 for CCW outer ring, -1 for CW inner hole

    def copy(self) -> "RingContour":
        pts = self.points.clone() if isinstance(self.points, torch.Tensor) else self.points.copy()
        return RingContour(
            ring_id=self.ring_id,
            points=pts,
            parent_ring_id=self.parent_ring_id,
            is_hole=self.is_hole,
            orientation=self.orientation,
        )


@dataclass
class Sim2Pose:
    """Orientation-preserving similarity transformation A in Sim+(2): A(x) = s * R(theta) x + t."""

    scale: float | torch.Tensor = 1.0
    theta: float | torch.Tensor = 0.0
    translation: np.ndarray | torch.Tensor = field(default_factory=lambda: np.zeros(2, dtype=np.float64))

    def __post_init__(self) -> None:
        if isinstance(self.scale, (int, float)) and self.scale <= 0.0:
            raise ValueError(f"Sim+(2) scale must be strictly positive, got {self.scale}.")
        if not isinstance(self.translation, torch.Tensor):
            self.translation = np.asarray(self.translation, dtype=np.float64).reshape(2)

    def rotation_matrix(self) -> np.ndarray | torch.Tensor:
        if isinstance(self.theta, torch.Tensor):
            c, s = torch.cos(self.theta), torch.sin(self.theta)
            return torch.stack((torch.stack((c, -s), -1), torch.stack((s, c), -1)), -2)
        c, s = np.cos(self.theta), np.sin(self.theta)
        return np.array([[c, -s], [s, c]], dtype=np.float64)

    def apply(self, pts: np.ndarray | torch.Tensor) -> np.ndarray | torch.Tensor:
        r_mat = self.rotation_matrix()
        if isinstance(pts, torch.Tensor):
            return self.scale * torch.matmul(pts, r_mat.transpose(-1, -2)) + self.translation
        return self.scale * (pts @ r_mat.T) + self.translation

    def inverse(self, pts: np.ndarray | torch.Tensor) -> np.ndarray | torch.Tensor:
        r_mat = self.rotation_matrix()
        if isinstance(pts, torch.Tensor):
            return torch.matmul((pts - self.translation) / self.scale, r_mat)
        return ((pts - self.translation) / self.scale) @ r_mat


@dataclass
class CertificateReport:
    """Explicit invertibility and topological validity diagnostics for Theorem T1."""

    step_lip_bounds_global: List[float]
    step_lip_bounds_local: List[float]
    step_safety_alphas: List[float]
    step_numerical_max_sigma: List[float]
    min_det_jacobian: float
    max_det_jacobian: float
    theoretical_det_lower_bound: float
    theoretical_det_upper_bound: float
    max_inverse_error: float
    mean_inverse_error: float
    continuous_certified: bool
    coarse_self_intersections: int
    subdivided_self_intersections: int
    ring_collision_count: int
    hole_containment_valid: bool
    orientation_preserved: bool

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ObservationPacket:
    """Probabilistic contaminated observation state for Theorem T3 (Eq. 15-18)."""

    offsets: torch.Tensor | np.ndarray        # [B, N, K] or [N]
    mu_inlier: torch.Tensor | np.ndarray      # [B, N] or [N], expected offset conditional on inlier
    sigma2: torch.Tensor | np.ndarray         # [B, N] or [N], inlier variance
    inlier_prior_pi: torch.Tensor | np.ndarray # [B, N] or [N], learned/calibrated prior visibility in (0, 1)
    null_prob: torch.Tensor | np.ndarray      # [B, N] or [N], occlusion/null probability
    q_inlier: torch.Tensor | np.ndarray       # [B, N] or [N], posterior responsibility Pr(z=inlier | y, r)
    precision_weights: torch.Tensor | np.ndarray # [B, N] or [N], W_u = q_u / (sigma_u^2 + eps)
    outlier_bound_r: float
    nll: torch.Tensor | float
    diagnostics: Dict[str, Any] = field(default_factory=dict)


@dataclass
class MetricPacket:
    """Spatially varying Sobolev H^2 metric state for Theorem T2 (Eq. 8-12)."""

    arclength: torch.Tensor | np.ndarray      # [N]
    ell_local: torch.Tensor | np.ndarray      # [B, N] or [N], bounded in [ell_min, ell_max]
    q_reliability: torch.Tensor | np.ndarray  # [B, N] or [N], in [0, 1]
    mu0: torch.Tensor | np.ndarray            # [B, N] or [N], positive bounded
    mu1: torch.Tensor | np.ndarray            # [B, N] or [N], positive bounded
    mu2: torch.Tensor | np.ndarray            # [B, N] or [N], positive bounded
    operator_matrix: torch.Tensor | np.ndarray # [B, P, P] or [N, N], SPD metric matrix L(q, ell)
    coercivity_c_min: float
    continuity_c_max: float
    smallest_eigenvalue: float
    bend_prior: Optional[torch.Tensor | np.ndarray] = None


@dataclass
class GeometricState:
    """Unified shared geometric state C(a, A) = A(phi_a(C_0))."""

    reference_rings: List[RingContour] | torch.Tensor
    pose: torch.Tensor | Sim2Pose             # [B, T, 4] or Sim2Pose
    flow_coeffs: torch.Tensor | np.ndarray    # [B, K, J, 2] or [B, P]
    visibility: torch.Tensor | np.ndarray     # [B, N]
    z_shape: Optional[torch.Tensor] = None
    z_motion: Optional[torch.Tensor] = None
    topology_id: str = "genus_0"
    timestamp: Optional[torch.Tensor | float] = None


@dataclass
class SolverReport:
    """Auditable per-iteration trace for Theorem T5 (Damped GN + Constrained Armijo)."""

    iteration: int
    accepted: torch.Tensor | bool
    alpha: torch.Tensor | float
    energy_before: torch.Tensor | float
    energy_after: torch.Tensor | float
    energy_obs_before: torch.Tensor | float
    energy_obs_after: torch.Tensor | float
    energy_reg_before: torch.Tensor | float
    energy_reg_after: torch.Tensor | float
    directional_derivative: torch.Tensor | float
    gn_grad_norm: torch.Tensor | float
    hessian_min_eig: float
    hessian_cond: float
    lip_certificate: torch.Tensor | float
    invalid_poly_count: int
    rejection_reason: str = "accepted"

    def to_dict(self) -> Dict[str, Any]:
        out = {}
        for k, v in asdict(self).items():
            if isinstance(v, torch.Tensor):
                out[k] = v.detach().cpu().tolist() if v.numel() > 1 else float(v.detach().cpu().item())
            else:
                out[k] = v
        return out
