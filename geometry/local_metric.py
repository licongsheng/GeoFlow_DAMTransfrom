"""Theorem T2 Implementation: Structure-Adaptive and Evidence-Modulated Sobolev H^2 Metric Head.

Implements:
  1. 4th-order periodic central finite-difference derivative operators D_1, D_2 on S^1.
  2. Spatially varying Sobolev metric weights (Eq. 8 & Eq. 11):
       mu_2(s) = mu_min + (mu_max - mu_min) * (1 - q(s))^gamma,
       ell(s)  = clip(ell_robust(s), ell_min, ell_max),
       ||w||^2_{H_{q, ell}} = int [ mu_0 ||w||^2 + mu_1 ell(s)^2 ||D_s w||^2 + mu_2(s) ell(s)^4 ||D_s^2 w||^2 ] ds.
  3. Exact Fourier transfer function H(n) = q / (q + mu_0 + mu_1 ell^2 n^2 + mu_2 ell^4 n^4) (Eq. 12)
     that suppresses high-frequency jaggedness at rate O(n^{-4}) while preserving low-frequency
     slender neck bending and high-confidence anatomical curvature.
"""
from __future__ import annotations

import math
from typing import Tuple
import numpy as np
import torch
from torch import nn

from .config import TheoryConstraints
from .types import MetricPacket


def assemble_periodic_derivative_matrices(num_pts: int, device: torch.device | None = None, dtype: torch.dtype = torch.float32) -> Tuple[torch.Tensor, torch.Tensor]:
    """Assemble 4th-order periodic central finite-difference matrices D1 and D2 on [0, 2*pi)."""
    h = 2.0 * math.pi / num_pts
    idx = torch.arange(num_pts, device=device)
    d1 = torch.zeros((num_pts, num_pts), dtype=dtype, device=device)
    d2 = torch.zeros((num_pts, num_pts), dtype=dtype, device=device)

    d1[idx, (idx - 2) % num_pts] = 1.0 / (12.0 * h)
    d1[idx, (idx - 1) % num_pts] = -8.0 / (12.0 * h)
    d1[idx, (idx + 1) % num_pts] = 8.0 / (12.0 * h)
    d1[idx, (idx + 2) % num_pts] = -1.0 / (12.0 * h)

    d2[idx, (idx - 2) % num_pts] = -1.0 / (12.0 * (h ** 2))
    d2[idx, (idx - 1) % num_pts] = 16.0 / (12.0 * (h ** 2))
    d2[idx, idx] = -30.0 / (12.0 * (h ** 2))
    d2[idx, (idx + 1) % num_pts] = 16.0 / (12.0 * (h ** 2))
    d2[idx, (idx + 2) % num_pts] = -1.0 / (12.0 * (h ** 2))
    return d1, d2


def compute_high_frequency_jaggedness_energy(pred_pts: np.ndarray | torch.Tensor, gt_pts: np.ndarray | torch.Tensor | None = None) -> float:
    """Compute arclength-normalized high-frequency curvature jaggedness energy E_HF = int |D_s^2(C - C_ref)|^2 ds
    along the open ventricular contour (interior wall stations 2..62, excluding the sharp basal closure corners 0, 64).
    """
    p = np.asarray(pred_pts.detach().cpu() if isinstance(pred_pts, torch.Tensor) else pred_pts, dtype=np.float64)
    if gt_pts is not None:
        g = np.asarray(gt_pts.detach().cpu() if isinstance(gt_pts, torch.Tensor) else gt_pts, dtype=np.float64)
        diff = p - g
    else:
        # 5-point moving average reference along open contour to isolate high-frequency jaggedness
        kernel = np.array([0.1, 0.2, 0.4, 0.2, 0.1], dtype=np.float64)
        c_smooth = np.column_stack([
            np.convolve(np.pad(p[:, j], (2, 2), mode="edge"), kernel, mode="valid")
            for j in range(2)
        ])
        diff = p - c_smooth

    # Interior second derivative along open wall (indices 2..62)
    d2 = diff[2:-2] - 2.0 * diff[1:-3] + diff[:-4]
    h = 1.0 / max(len(d2), 1)
    return float(np.sum(d2 ** 2) / h)


class StructureMetricHead(nn.Module):
    """Computes spatially adaptive Sobolev H^2 metric L(q(s), ell(s)) from current contour geometry
    (local opposite-wall thickness / curvature scale) and posterior evidence reliability q(s).
    """

    def __init__(self, num_nodes: int = 64, constraints: TheoryConstraints | None = None) -> None:
        super().__init__()
        c = constraints or TheoryConstraints()
        self.constraints = c
        self.num_nodes = int(num_nodes)
        d1, d2 = assemble_periodic_derivative_matrices(self.num_nodes)
        self.register_buffer("d1_mat", d1)
        self.register_buffer("d2_mat", d2)
        self.register_buffer("arclength", torch.linspace(0.0, 2.0 * math.pi, self.num_nodes + 1)[:-1])

    def estimate_local_scale_ell(self, contour_nodes: torch.Tensor) -> torch.Tensor:
        """Estimate local geometric length scale ell(s) in [ell_min, ell_max] from local clearance
        and smooth baseline curvature radius of contour_nodes [B, N, 2].
        """
        c = self.constraints
        b, n, _ = contour_nodes.shape
        # Pairwise non-adjacent clearance distance normalized by contour diameter (smooth norm to avoid 0-grad on diagonal)
        diff = contour_nodes.unsqueeze(2) - contour_nodes.unsqueeze(1)  # [B, N, N, 2]
        dist_mat = torch.sqrt(diff.square().sum(dim=-1) + 1e-8)         # [B, N, N]
        diam = dist_mat.amax(dim=(-2, -1), keepdim=True).clamp_min(1.0)
        idx = torch.arange(n, device=contour_nodes.device)
        cyc = torch.minimum((idx[:, None] - idx[None, :]).abs(), n - (idx[:, None] - idx[None, :]).abs())
        non_adj = cyc >= 4
        masked_d = torch.where(non_adj[None, :, :], dist_mat / diam, torch.full_like(dist_mat, 2.0))
        clearance_norm = masked_d.amin(dim=-1)  # [B, N], small in slender necks, ~0.5-1.0 in wide cavities

        # Map normalized clearance into [ell_min, ell_max] and smooth along arclength
        ell_raw = c.ell_min + (c.ell_max - c.ell_min) * torch.clamp(1.8 * clearance_norm, 0.0, 1.0)
        # 3-tap periodic smoothing so ell(s) is C^1 smooth
        ell_smooth = 0.25 * torch.roll(ell_raw, 1, dims=-1) + 0.50 * ell_raw + 0.25 * torch.roll(ell_raw, -1, dims=-1)
        return torch.clamp(ell_smooth, min=c.ell_min, max=c.ell_max)

    def forward(self, contour_nodes: torch.Tensor, q_reliability: torch.Tensor) -> MetricPacket:
        """Build batch of SPD Sobolev H^2 operators L(q, ell) of shape [B, N, N]."""
        c = self.constraints
        b, n, _ = contour_nodes.shape
        if n != self.num_nodes:
            d1, d2 = assemble_periodic_derivative_matrices(n, device=contour_nodes.device, dtype=contour_nodes.dtype)
            s_grid = torch.linspace(0.0, 2.0 * math.pi, n + 1, device=contour_nodes.device, dtype=contour_nodes.dtype)[:-1]
        else:
            d1, d2 = self.d1_mat, self.d2_mat
            s_grid = self.arclength

        q_clip = torch.clamp(q_reliability.float(), 0.0, 1.0)  # [B, N]
        ell = self.estimate_local_scale_ell(contour_nodes.float())  # [B, N]

        mu0 = torch.full_like(q_clip, c.mu0_base)
        mu1 = torch.full_like(q_clip, c.mu1_base)
        mu2 = c.mu2_min + (c.mu2_max - c.mu2_min) * ((1.0 - q_clip) ** c.gamma_reliability)

        w0 = torch.diag_embed(mu0)                          # [B, N, N]
        w1 = torch.diag_embed(mu1 * (ell ** 2))             # [B, N, N]
        w2 = torch.diag_embed(mu2 * (ell ** 4))             # [B, N, N]

        d1_b = d1.unsqueeze(0).expand(b, -1, -1)
        d2_b = d2.unsqueeze(0).expand(b, -1, -1)

        op_l = w0 + torch.bmm(d1_b.transpose(1, 2), torch.bmm(w1, d1_b)) + torch.bmm(d2_b.transpose(1, 2), torch.bmm(w2, d2_b))
        op_l = 0.5 * (op_l + op_l.transpose(1, 2))

        c_min = float(min(
            c.mu0_base,
            c.mu1_base * (c.ell_min ** 2),
            c.mu2_min * (c.ell_min ** 4),
        ))
        c_max = float(max(
            c.mu0_base,
            c.mu1_base * (c.ell_max ** 2),
            c.mu2_max * (c.ell_max ** 4),
        ))

        return MetricPacket(
            arclength=s_grid,
            ell_local=ell,
            q_reliability=q_clip,
            mu0=mu0,
            mu1=mu1,
            mu2=mu2,
            operator_matrix=op_l,
            coercivity_c_min=c_min,
            continuity_c_max=c_max,
            smallest_eigenvalue=float(c.mu0_base),
        )
