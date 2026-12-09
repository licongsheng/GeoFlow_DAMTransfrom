"""Unified Differentiable Geometric Variational Energy (Eq. 1-2 & Eq. 19-23).

Combines:
  - E_obs(a | q): precision-weighted observation fidelity 0.5 ||W^{1/2}(r(a) - y)||_2^2
  - E_sobolev(a; q, ell): spatially varying H^2 Sobolev / elastic energy 0.5 (a - a_0)^T L(q, ell) (a - a_0)
  - E_measure(C; V_prior): soft confidence-conditioned volume prior (Eq. 23) replacing hard volume rescaling.
"""
from __future__ import annotations

from typing import Dict, Tuple
import torch
from torch import nn

from .config import TheoryConstraints
from .types import MetricPacket, ObservationPacket


class UnifiedGeometricEnergy(nn.Module):
    """Evaluates the unified inner variational objective E_m(a; q, ell) and its components."""

    def __init__(self, constraints: TheoryConstraints | None = None) -> None:
        super().__init__()
        self.constraints = constraints or TheoryConstraints()

    def evaluate_normal_displacement_energy(
        self,
        delta_n: torch.Tensor,
        obs_packet: ObservationPacket,
        metric_packet: MetricPacket,
        prior_delta_n: torch.Tensor | None = None,
    ) -> Dict[str, torch.Tensor]:
        """Evaluate 1D normal displacement field energy E(w) along N stations [B, N]:
            E_obs = 0.5 * sum_u W_u * (w_u - y_u)^2
            E_reg = 0.5 * (w - w_0)^T L(q, ell) (w - w_0)
        """
        w_prec = obs_packet.precision_weights.float()  # [B, N]
        y_obs = obs_packet.mu_inlier.float()           # [B, N]
        l_mat = metric_packet.operator_matrix.float()  # [B, N, N]
        w0 = torch.zeros_like(delta_n) if prior_delta_n is None else prior_delta_n.float()

        res = delta_n - y_obs
        e_obs = 0.5 * (w_prec * res.square()).sum(dim=-1)  # [B]
        diff = (delta_n - w0).unsqueeze(-1)                # [B, N, 1]
        e_reg = 0.5 * torch.bmm(diff.transpose(1, 2), torch.bmm(l_mat, diff)).squeeze(-1).squeeze(-1)  # [B]
        e_total = e_obs + e_reg
        return {
            "total": e_total,
            "obs": e_obs,
            "reg": e_reg,
        }

    def soft_volume_prior_regularization(
        self,
        nodes_full: torch.Tensor,
        nodes_prior: torch.Tensor,
        q_reliability: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Confidence-conditioned soft volume coordination (Section 5.4, Eq. 23):
            E_measure = lambda_V(q_V) * [log V(C) - log V_prior]^2.
        Unlike the legacy hard cube-root rescaling, when boundary observations have high
        inlier responsibility q_V, the contour is allowed to adjust global volume naturally;
        only when observations are weak/occluded (low q_V) does the soft prior pull volume
        toward V_prior.
        """
        from echoseg.losses.dynamic_geometry_losses import differentiable_simpson_volume

        orig_shape = nodes_full.shape
        f_flat = nodes_full.reshape(-1, 65, 2)
        p_flat = nodes_prior.reshape(-1, 65, 2)
        v_full, _, _ = differentiable_simpson_volume(f_flat)
        v_prior, _, _ = differentiable_simpson_volume(p_flat)

        q_mean = q_reliability.float().mean(dim=-1).reshape(-1)  # [B_flat]
        # Soft blending weight: when q_mean is high, trust observation-refined geometry;
        # when q_mean is low, blend smoothly toward prior volume scale
        soft_trust = torch.clamp(0.15 + 0.70 * (1.0 - q_mean), 0.15, 0.85)
        raw_ratio = (v_prior.clamp_min(1e-5) / v_full.clamp_min(1e-5)).pow(1.0 / 3.0).clamp(0.88, 1.14)
        scale_soft = 1.0 + soft_trust * (raw_ratio - 1.0)

        center_f = f_flat.mean(dim=-2, keepdim=True)
        out_nodes = (center_f + (f_flat - center_f) * scale_soft[:, None, None]).reshape(orig_shape)
        e_vol = (soft_trust * (torch.log(v_full.clamp_min(1.0)) - torch.log(v_prior.clamp_min(1.0))).square()).mean()
        return out_nodes, {"e_measure": e_vol, "scale_soft": scale_soft.mean()}
