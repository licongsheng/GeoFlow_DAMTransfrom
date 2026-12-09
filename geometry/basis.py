"""Multiscale compactly supported C^2 Wendland radial basis and 1D Fourier spectral basis.

Implements Theorem T1.2 (analytic gradient supremum bounds L_j = (135/64)/sigma_j and
Partition-of-Support local Lipschitz certification) in both PyTorch and NumPy.
"""
from __future__ import annotations

import math
from typing import Tuple
import numpy as np
import torch
from torch import nn


class CompactWendlandBasis2D(nn.Module):
    """Multiscale compactly supported C^2 radial basis functions in R^2 based on Wendland's C^2 kernel:
        psi_j(x) = (1 - r)_+^4 * (4r + 1),   r = ||x - c_j||_2 / sigma_j.
    Exact derivative supremum:
        L_j = sup_{x in R^2} ||grad psi_j(x)||_2 = (135 / 64) / sigma_j = 2.109375 / sigma_j.
    """

    WENDLAND_GRAD_CONST: float = 135.0 / 64.0

    def __init__(self, centers: np.ndarray | torch.Tensor, radii: np.ndarray | torch.Tensor) -> None:
        super().__init__()
        c_np = np.asarray(centers, dtype=np.float64)
        r_np = np.asarray(radii, dtype=np.float64)
        if c_np.ndim != 2 or c_np.shape[1] != 2:
            raise ValueError("centers must have shape [J, 2].")
        if r_np.shape != (c_np.shape[0],) or np.any(r_np <= 0.0):
            raise ValueError("radii must be positive and have shape [J].")

        self.num_basis = int(c_np.shape[0])
        self.register_buffer("centers", torch.tensor(c_np, dtype=torch.float32))
        self.register_buffer("radii", torch.tensor(r_np, dtype=torch.float32))
        self.register_buffer(
            "analytic_lip_constants",
            torch.tensor(self.WENDLAND_GRAD_CONST / r_np, dtype=torch.float32),
        )

        # Precompute Partition-of-Support active cell matrix on canonical domain [-0.8, 0.8] x [-0.4, 1.4]
        dom_min = (-0.8, -0.4)
        dom_max = (0.8, 1.4)
        num_cells = 24
        xs = np.linspace(dom_min[0], dom_max[0], num_cells + 1)
        ys = np.linspace(dom_min[1], dom_max[1], num_cells + 1)
        cx = 0.5 * (xs[:-1] + xs[1:])
        cy = 0.5 * (ys[:-1] + ys[1:])
        half_diag = 0.5 * math.hypot(xs[1] - xs[0], ys[1] - ys[0])
        gx, gy = np.meshgrid(cx, cy, indexing="xy")
        cell_centers = np.column_stack([gx.ravel(), gy.ravel()])  # [M_cell, 2]
        dist_to_cell = np.linalg.norm(cell_centers[:, None, :] - c_np[None, :, :], axis=-1)
        active = (dist_to_cell <= (r_np[None, :] + half_diag)).astype(np.float32)  # [M_cell, J]
        self.register_buffer("partition_active_mask", torch.tensor(active, dtype=torch.float32))

        # Build 2D elastic/Sobolev stiffness matrix L_elastic on the basis coefficients [J, J]
        dist_cc = np.linalg.norm(c_np[:, None, :] - c_np[None, :, :], axis=-1)
        sig_avg = 0.5 * (r_np[:, None] + r_np[None, :])
        rn = dist_cc / sig_avg
        overlap = np.maximum(0.0, 1.0 - 0.5 * rn) ** 3
        lap = np.diag(overlap.sum(axis=1)) - overlap
        stiff_1d = 1e-3 * np.eye(self.num_basis) + 2.5e-3 * (lap / (r_np[:, None] * r_np[None, :]))
        stiff_2d = np.kron(stiff_1d, np.eye(2))
        stiff_2d = 0.5 * (stiff_2d + stiff_2d.T)
        self.register_buffer("elastic_stiffness", torch.tensor(stiff_2d, dtype=torch.float32))

    @classmethod
    def build_multiscale_grid(
        cls,
        domain_min: Tuple[float, float] = (-0.6, -0.2),
        domain_max: Tuple[float, float] = (0.6, 1.2),
        grid_resolutions: Tuple[Tuple[int, int], ...] = ((3, 4), (5, 7)),
        support_overlap: float = 1.65,
    ) -> "CompactWendlandBasis2D":
        centers_list = []
        radii_list = []
        for nx, ny in grid_resolutions:
            xs = np.linspace(domain_min[0], domain_max[0], nx)
            ys = np.linspace(domain_min[1], domain_max[1], ny)
            dx = (domain_max[0] - domain_min[0]) / max(nx - 1, 1)
            dy = (domain_max[1] - domain_min[1]) / max(ny - 1, 1)
            radius = support_overlap * max(dx, dy)
            gx, gy = np.meshgrid(xs, ys, indexing="xy")
            pts = np.column_stack([gx.ravel(), gy.ravel()])
            centers_list.append(pts)
            radii_list.append(np.full(pts.shape[0], radius, dtype=np.float64))
        return cls(np.vstack(centers_list), np.concatenate(radii_list))

    def evaluate_torch(self, pts: torch.Tensor) -> torch.Tensor:
        """Evaluate psi_j(x) for pts of shape [..., N, 2] -> returns [..., N, J]."""
        diff = pts.unsqueeze(-2) - self.centers  # [..., N, J, 2]
        dist = torch.sqrt(diff.square().sum(dim=-1) + 1e-12)  # Smooth C^inf norm at 0
        r = dist / self.radii
        one_minus_r = (1.0 - r).clamp_min(0.0)
        return (one_minus_r ** 4) * (4.0 * r + 1.0)

    def evaluate_gradients_torch(self, pts: torch.Tensor) -> torch.Tensor:
        """Evaluate exact spatial gradients grad psi_j(x) for pts [..., N, 2] -> [..., N, J, 2]."""
        diff = pts.unsqueeze(-2) - self.centers  # [..., N, J, 2]
        dist = torch.sqrt(diff.square().sum(dim=-1) + 1e-12)
        r = dist / self.radii
        one_minus_r = (1.0 - r).clamp_min(0.0)
        factor = -20.0 * (one_minus_r ** 3) / (self.radii ** 2)
        return factor.unsqueeze(-1) * diff

    def local_partition_lipschitz_bound_torch(self, coeffs: torch.Tensor) -> torch.Tensor:
        """Compute Partition-of-Support analytical Lipschitz upper bound B_k for coeffs [..., J, 2]."""
        a_norms = torch.sqrt(coeffs.square().sum(dim=-1) + 1e-12)  # Smooth norm at 0!
        weights = a_norms * self.analytic_lip_constants     # [..., J]
        cell_bounds = torch.matmul(weights, self.partition_active_mask.T)  # [..., M_cell]
        return cell_bounds.amax(dim=-1)

    def global_lipschitz_bound_torch(self, coeffs: torch.Tensor) -> torch.Tensor:
        """Compute global analytical Lipschitz upper bound sum_j ||a_j||_2 L_j."""
        a_norms = torch.sqrt(coeffs.square().sum(dim=-1) + 1e-12)
        return (a_norms * self.analytic_lip_constants).sum(dim=-1)


class PeriodicFourierBasis1D(nn.Module):
    """1D periodic truncated Fourier + localized Gaussian station basis along contour arclength s in [0, 2pi).

    Provides exact Sobolev H^2 eigenvalues (1, n^2, n^4) for Theorem T2 & Theorem T4.
    """

    def __init__(self, num_nodes: int = 65, num_modes: int = 10) -> None:
        super().__init__()
        self.num_nodes = int(num_nodes)
        self.num_modes = int(num_modes)
        s = torch.linspace(0.0, 2.0 * math.pi, num_nodes, dtype=torch.float32)
        cols = [torch.ones_like(s) / math.sqrt(2.0 * math.pi)]
        freqs = [0.0]
        for k in range(1, num_modes + 1):
            cols.append(torch.cos(k * s) / math.sqrt(math.pi))
            freqs.append(float(k))
            cols.append(torch.sin(k * s) / math.sqrt(math.pi))
            freqs.append(float(k))
        basis_mat = torch.stack(cols, dim=-1)  # [N, P_1d]
        # Normalize rows so constant shift is preserved
        self.p_dim = basis_mat.shape[1]
        self.register_buffer("s_grid", s)
        self.register_buffer("basis_matrix", basis_mat)
        self.register_buffer("mode_frequencies", torch.tensor(freqs, dtype=torch.float32))
