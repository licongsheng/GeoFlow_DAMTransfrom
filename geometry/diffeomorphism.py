"""Theorem T1 Implementation: Certified Compositional Residual Diffeomorphic Flow Layer.

Implements:
  phi = F_K o ... o F_1,   F_k(x) = x + alpha_k u_k(x),
where u_k(x) = sum_{j=1}^J a_{k,j} psi_j(x) is parameterized by multiscale compactly
supported C^2 Wendland radial basis functions, and alpha_k = min(1, rho_max / (B_k + eps))
strictly enforces sup_x ||D(alpha_k u_k)(x)||_2 <= rho_max < 1 (Theorem T1 & Corollary T1.1).

All rings (exterior boundaries, interior holes, and slender limbs) share the EXACT SAME
ambient diffeomorphism phi, guaranteeing preservation of connectedness, hole containment,
and non-self-intersection.
"""
from __future__ import annotations

from typing import Callable, Dict, List, Tuple
import numpy as np
import torch
from torch import nn

from .basis import CompactWendlandBasis2D
from .config import TheoryConstraints
from .types import CertificateReport, RingContour


def signed_polygon_area(pts: np.ndarray) -> float:
    x = pts[:, 0]
    y = pts[:, 1]
    return float(0.5 * np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def _ccw(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    return (c[..., 1] - a[..., 1]) * (b[..., 0] - a[..., 0]) - (b[..., 1] - a[..., 1]) * (c[..., 0] - a[..., 0])


def count_polygon_self_intersections(pts: np.ndarray, closed: bool = True, eps: float = 1e-12) -> int:
    """Scale-invariant CCW test for exact non-adjacent segment intersections."""
    n = pts.shape[0]
    if n < 4:
        return 0
    if closed:
        p1 = pts
        p2 = np.roll(pts, -1, axis=0)
        num_segs = n
    else:
        p1 = pts[:-1]
        p2 = pts[1:]
        num_segs = n - 1

    seg_len_sq = np.sum((p2 - p1) ** 2, axis=-1) + 1e-30
    count = 0
    for i in range(num_segs):
        j_start = i + 2
        j_end = num_segs - (1 if (closed and i == 0) else 0)
        if j_start >= j_end:
            continue
        a = p1[i]
        b = p2[i]
        c = p1[j_start:j_end]
        d = p2[j_start:j_end]

        d1 = _ccw(a, b, c)
        d2 = _ccw(a, b, d)
        d3 = _ccw(c, d, a)
        d4 = _ccw(c, d, b)

        scale_ab = seg_len_sq[i]
        scale_cd = seg_len_sq[j_start:j_end]
        proper = ((d1 * d2) < -eps * (scale_ab ** 2)) & ((d3 * d4) < -eps * (scale_cd ** 2))
        count += int(np.sum(proper))
    return count


def count_inter_ring_intersections(ring_a: np.ndarray, ring_b: np.ndarray, eps: float = 1e-12) -> int:
    """Count exact segment intersections between two closed rings using scale-invariant CCW tests."""
    n_a = ring_a.shape[0]
    p1_a = ring_a
    p2_a = np.roll(ring_a, -1, axis=0)
    p1_b = ring_b
    p2_b = np.roll(ring_b, -1, axis=0)

    len_sq_a = np.sum((p2_a - p1_a) ** 2, axis=-1) + 1e-30
    len_sq_b = np.sum((p2_b - p1_b) ** 2, axis=-1) + 1e-30

    count = 0
    for i in range(n_a):
        a = p1_a[i]
        b = p2_a[i]
        d1 = _ccw(a, b, p1_b)
        d2 = _ccw(a, b, p2_b)
        d3 = _ccw(p1_b, p2_b, a)
        d4 = _ccw(p1_b, p2_b, b)
        proper = ((d1 * d2) < -eps * (len_sq_a[i] ** 2)) & ((d3 * d4) < -eps * (len_sq_b ** 2))
        count += int(np.sum(proper))
    return count


def point_in_polygon(pt: np.ndarray, poly: np.ndarray) -> bool:
    x, y = float(pt[0]), float(pt[1])
    x1 = poly[:, 0]
    y1 = poly[:, 1]
    x2 = np.roll(x1, -1)
    y2 = np.roll(y1, -1)
    cond = (y1 > y) != (y2 > y)
    x_intersect = x1[cond] + (y - y1[cond]) * (x2[cond] - x1[cond]) / (y2[cond] - y1[cond] + 1e-30)
    crossings = np.sum(x < x_intersect)
    return bool(crossings % 2 == 1)


def curvature_adaptive_subdivide_ref_contour(
    ref_pts: np.ndarray,
    forward_map: Callable[[np.ndarray], np.ndarray],
    chord_tol: float = 0.008,
    max_depth: int = 5,
) -> np.ndarray:
    """Recursive curvature-driven edge subdivision on reference contour S_0 (Eq. 7a)."""
    def _subdivide_edge(p_start: np.ndarray, p_end: np.ndarray, depth: int) -> List[np.ndarray]:
        if depth >= max_depth:
            return [p_start]
        p_mid = 0.5 * (p_start + p_end)
        mapped = forward_map(np.vstack([p_start, p_mid, p_end]))
        chord_mid = 0.5 * (mapped[0] + mapped[2])
        true_mid = mapped[1]
        if float(np.linalg.norm(chord_mid - true_mid)) <= chord_tol:
            return [p_start]
        return _subdivide_edge(p_start, p_mid, depth + 1) + _subdivide_edge(p_mid, p_end, depth + 1)

    refined_ref: List[np.ndarray] = []
    n = ref_pts.shape[0]
    for i in range(n):
        refined_ref.extend(_subdivide_edge(ref_pts[i], ref_pts[(i + 1) % n], 0))
    return np.vstack(refined_ref)


class GeoFlowLayer(nn.Module):
    """Differentiable PyTorch layer implementing Theorem T1 compositional residual diffeomorphism.

    Given reference coordinates x in R^{..., N, 2} and multiscale basis coefficients
    coeffs in R^{..., K, J, 2}, computes:
        x^{(0)} = x,
        x^{(k)} = x^{(k-1)} + alpha_k * sum_{j=1}^J psi_j(x^{(k-1)}) a_{k,j},   k = 1..K,
    where alpha_k = min(1, rho_max / (B_k + eps)) guarantees ||D(alpha_k u_k)||_2 <= rho_max < 1.
    Also supports exact Banach fixed-point inversion x = F_k^{-1}(y) via x^{(m+1)} = y - alpha_k u_k(x^{(m)}).
    """

    def __init__(self, constraints: TheoryConstraints | None = None) -> None:
        super().__init__()
        c = constraints or TheoryConstraints()
        self.constraints = c
        self.rho_max = float(c.rho_max)
        self.num_steps = int(c.num_flow_steps)
        self.basis = CompactWendlandBasis2D.build_multiscale_grid(
            domain_min=(-0.6, -0.2),
            domain_max=(0.6, 1.2),
            grid_resolutions=c.grid_resolutions,
            support_overlap=c.support_overlap,
        )

    @property
    def num_basis(self) -> int:
        return self.basis.num_basis

    def certify_step_coeffs(self, step_coeffs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute local Partition-of-Support Lipschitz bound B_k, global bound, and safety alpha_k."""
        b_local = self.basis.local_partition_lipschitz_bound_torch(step_coeffs)  # [...]
        b_global = self.basis.global_lipschitz_bound_torch(step_coeffs)          # [...]
        alpha_k = torch.clamp(self.rho_max / (b_local + 1e-8), max=1.0)          # [...]
        return step_coeffs * alpha_k[..., None, None], b_local, alpha_k

    def forward_step(self, pts: torch.Tensor, step_coeffs: torch.Tensor, certify: bool = True) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Apply single residual diffeomorphism step F_k(x) = x + alpha_k u_k(x)."""
        if certify:
            eff_coeffs, b_local, alpha_k = self.certify_step_coeffs(step_coeffs)
        else:
            eff_coeffs = step_coeffs
            b_local = self.basis.local_partition_lipschitz_bound_torch(step_coeffs)
            alpha_k = torch.ones_like(b_local)

        phi_mat = self.basis.evaluate_torch(pts)  # [..., N, J]
        disp = torch.matmul(phi_mat, eff_coeffs)  # [..., N, 2]
        out_pts = pts + disp
        return out_pts, {"b_local": b_local, "alpha": alpha_k, "eff_coeffs": eff_coeffs}

    def forward(self, ref_pts: torch.Tensor, flow_coeffs: torch.Tensor, certify: bool = True) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Apply K-step compositional diffeomorphic flow phi = F_K o ... o F_1 to ref_pts [..., N, 2].
        flow_coeffs has shape [..., K, J, 2].
        """
        curr = ref_pts
        b_locals = []
        alphas = []
        eff_all = []
        k_steps = flow_coeffs.shape[-3]
        for k in range(k_steps):
            curr, info = self.forward_step(curr, flow_coeffs[..., k, :, :], certify=certify)
            b_locals.append(info["b_local"])
            alphas.append(info["alpha"])
            eff_all.append(info["eff_coeffs"])

        b_stack = torch.stack(b_locals, dim=-1)
        a_stack = torch.stack(alphas, dim=-1)
        eff_stack = torch.stack(eff_all, dim=-3)
        return curr, {
            "step_lip_bounds_local": b_stack,
            "step_safety_alphas": a_stack,
            "effective_coeffs": eff_stack,
            "max_step_lip": (b_stack * a_stack).amax(dim=-1),
        }

    @torch.no_grad()
    def inverse(self, target_pts: torch.Tensor, flow_coeffs: torch.Tensor, certify: bool = True, max_iter: int = 35, tol: float = 1e-7) -> torch.Tensor:
        """Exact Banach contraction fixed-point inversion (Theorem T1 proof Part 2):
            F_k^{-1}(y) solved via x^{(m+1)} = y - tilde_u_k(x^{(m)}).
        """
        _, info = self.forward(target_pts, flow_coeffs, certify=certify)
        eff_coeffs = info["effective_coeffs"]
        k_steps = eff_coeffs.shape[-3]
        curr = target_pts.clone()
        for k in range(k_steps - 1, -1, -1):
            c_k = eff_coeffs[..., k, :, :]
            x_est = curr.clone()
            for _ in range(max_iter):
                phi_mat = self.basis.evaluate_torch(x_est)
                u_val = torch.matmul(phi_mat, c_k)
                x_next = curr - u_val
                if float((x_next - x_est).abs().amax().item()) < tol:
                    x_est = x_next
                    break
                x_est = x_next
            curr = x_est
        return curr

    @torch.no_grad()
    def compute_jacobian_determinants(self, pts: torch.Tensor, flow_coeffs: torch.Tensor, certify: bool = True) -> torch.Tensor:
        """Compute exact chain-rule Jacobian determinants det D phi(x) = prod_{k=1}^K det(I + D tilde_u_k(x^{(k-1)}))."""
        curr = pts
        det_total = torch.ones(pts.shape[:-1], dtype=pts.dtype, device=pts.device)
        k_steps = flow_coeffs.shape[-3]
        for k in range(k_steps):
            c_k = flow_coeffs[..., k, :, :]
            if certify:
                c_k, _, _ = self.certify_step_coeffs(c_k)
            grad_phi = self.basis.evaluate_gradients_torch(curr)  # [..., N, J, 2]
            # du_{m, n} = sum_j c_{k, j, m} * grad_phi_{j, n}
            du = torch.einsum("...jm,...xjn->...xmn", c_k, grad_phi)
            eye = torch.eye(2, dtype=pts.dtype, device=pts.device)
            df = eye + du
            det_k = df[..., 0, 0] * df[..., 1, 1] - df[..., 0, 1] * df[..., 1, 0]
            det_total = det_total * det_k
            phi_mat = self.basis.evaluate_torch(curr)
            curr = curr + torch.matmul(phi_mat, c_k)
        return det_total

    def warp_multiring_hierarchy(
        self,
        rings: List[RingContour],
        flow_coeffs: torch.Tensor,
        certify: bool = True,
    ) -> Tuple[List[RingContour], Dict[str, float]]:
        """Warp all exterior rings and interior holes with the EXACT SAME diffeomorphism phi."""
        warped_rings: List[RingContour] = []
        self_int_total = 0
        for ring in rings:
            pts_t = torch.as_tensor(ring.points, dtype=torch.float32, device=flow_coeffs.device)
            single = pts_t.ndim == 2
            if single:
                pts_t = pts_t.unsqueeze(0)
            w_pts, _ = self.forward(pts_t, flow_coeffs if flow_coeffs.ndim == 4 else flow_coeffs.unsqueeze(0), certify=certify)
            w_np = w_pts[0].detach().cpu().numpy() if single else w_pts.detach().cpu().numpy()
            if single:
                self_int_total += count_polygon_self_intersections(w_np, closed=True)
            warped_rings.append(RingContour(
                ring_id=ring.ring_id,
                points=w_np,
                parent_ring_id=ring.parent_ring_id,
                is_hole=ring.is_hole,
                orientation=ring.orientation,
            ))

        inter_collisions = 0
        for i in range(len(warped_rings)):
            for j in range(i + 1, len(warped_rings)):
                if warped_rings[i].points.ndim == 2 and warped_rings[j].points.ndim == 2:
                    inter_collisions += count_inter_ring_intersections(warped_rings[i].points, warped_rings[j].points)

        return warped_rings, {
            "self_intersections": int(self_int_total),
            "inter_ring_collisions": int(inter_collisions),
        }
