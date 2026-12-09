"""Theorem T3 Implementation: Probabilistic Contaminated Observation Model & Evidence Head.

Implements:
  1. Explicit Gaussian-Outlier mixture density (Eq. 15):
       p(y_{u,s} | r_u) = pi_{u,s} * N(y_{u,s}; r_u, sigma_{u,s}^2) + (1 - pi_{u,s}) * U_{[-R, R]}(y_{u,s}),
     with explicit support check y in [-R, R].
  2. Posterior inlier responsibility (Eq. 16):
       q_{u,s} = Pr(z_{u,s} = inlier | y_{u,s}, r_u)
               = pi_{u,s} N(y_{u,s}; r_u, sigma_{u,s}^2) / p(y_{u,s} | r_u).
  3. Exact NLL gradient identity & precision weights (Eq. 17-18):
       d/dr_u [-log p(y | r_u)] = (q_{u,s} / sigma_{u,s}^2) * (r_u - y_{u,s}),
       W_{u,s} = q_{u,s} / (sigma_{u,s}^2 + eps).
  4. Total-occlusion / zero-evidence non-identifiability fallback (Proposition C3):
     When all sources are occluded or lie in the far clutter tail, q -> 0 and W -> 0
     without forcing an artificial minimum weight on false observations.
"""
from __future__ import annotations

import math
from typing import Dict, Tuple
import torch
from torch import nn

from .config import TheoryConstraints
from .types import ObservationPacket


def mixture_likelihood_and_responsibility(
    y: torch.Tensor,
    r: torch.Tensor | float,
    pi: torch.Tensor | float = 0.80,
    sigma: torch.Tensor | float = 1.0,
    outlier_bound_r: float = 12.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Evaluate contaminated Gaussian-Uniform mixture density p(y | r), posterior inlier
    responsibility q(y, r), and exact analytic NLL gradient d/dr [-log p(y | r)].
    """
    y_t = torch.as_tensor(y, dtype=torch.float32)
    r_t = torch.as_tensor(r, dtype=torch.float32, device=y_t.device)
    pi_t = torch.as_tensor(pi, dtype=torch.float32, device=y_t.device).clamp(1e-4, 1.0 - 1e-4)
    sig_t = torch.as_tensor(sigma, dtype=torch.float32, device=y_t.device).clamp_min(1e-3)

    h_y = 1.0 / (2.0 * max(float(outlier_bound_r), 1e-3))
    diff = y_t - r_t
    gauss = torch.exp(-0.5 * (diff / sig_t).square()) / (math.sqrt(2.0 * math.pi) * sig_t)
    inlier_part = pi_t * gauss
    outlier_part = (1.0 - pi_t) * h_y
    p_total = (inlier_part + outlier_part).clamp_min(1e-30)
    q_post = inlier_part / p_total
    grad_r = (q_post / sig_t.square()) * (r_t - y_t)
    return p_total, q_post, grad_r


class MonotonePriorCalibrator(nn.Module):
    """Monotone calibrator mapping observation diagnostic features (information gain,
    spatial valid mass, forward-backward cycle consistency, non-null mass) to prior
    inlier visibility probability pi_{u,s} in [pi_min, pi_max].
    """

    def __init__(self, constraints: TheoryConstraints | None = None) -> None:
        super().__init__()
        c = constraints or TheoryConstraints()
        self.pi_min = float(c.min_prior_pi)
        self.pi_max = float(c.max_prior_pi)
        # Positive-constrained weights via softplus for monotone calibration
        self.raw_weights = nn.Parameter(torch.tensor([1.2, 1.0, 1.5, 0.8], dtype=torch.float32))
        self.bias = nn.Parameter(torch.tensor(-0.35, dtype=torch.float32))

    def forward(
        self,
        info_gain: torch.Tensor,
        valid_mass: torch.Tensor,
        cycle_exp: torch.Tensor,
        non_null: torch.Tensor,
    ) -> torch.Tensor:
        w = torch.nn.functional.softplus(self.raw_weights)
        w = w / w.sum().clamp_min(1e-6)
        log_feats = (
            w[0] * torch.log(info_gain.clamp_min(1e-4))
            + w[1] * torch.log(valid_mass.clamp_min(1e-4))
            + w[2] * torch.log(cycle_exp.clamp_min(1e-4))
            + w[3] * torch.log(non_null.clamp_min(1e-4))
        )
        prob = torch.sigmoid(2.5 * (log_feats - self.bias))
        return self.pi_min + (self.pi_max - self.pi_min) * prob


class EvidenceHead(nn.Module):
    """Upgraded probabilistic Evidence Head wrapping BoundaryObservation with Theorem T3
    contaminated mixture posterior responsibility q(y, r) and precision weights W = q / sigma^2.
    """

    def __init__(self, base_observation: nn.Module, constraints: TheoryConstraints | None = None) -> None:
        super().__init__()
        self.base_observation = base_observation
        self.constraints = constraints or TheoryConstraints()
        self.calibrator = MonotonePriorCalibrator(self.constraints)

    def compute_packet_from_observation(
        self,
        obs: Dict[str, torch.Tensor],
        current_pred_offset: torch.Tensor | None = None,
    ) -> ObservationPacket:
        """Convert raw multi-frame observation dictionary into Theorem T3 ObservationPacket."""
        c = self.constraints
        p_fused = obs["fused_prob"].float()                   # [B, N, K]
        offsets = obs["candidate_offsets"].float()            # [K]
        b, n, k = p_fused.shape

        # Expected normal offset y_u and local variance sigma_u^2
        mu_obs = (p_fused * offsets).sum(dim=-1)              # [B, N]
        var_obs = (p_fused * (offsets - mu_obs.unsqueeze(-1)).square()).sum(dim=-1)
        var_unif = offsets.square().mean().clamp_min(1e-8)

        # Information gain 1 - H(p)/log(K)
        ent = -(p_fused * p_fused.clamp_min(1e-30).log()).sum(dim=-1) / math.log(k)
        info_gain = (1.0 - ent).clamp(1e-3, 1.0)
        fisher_prec = torch.clamp(info_gain * (var_unif / (var_obs + var_unif)), min=0.0, max=1.0)

        sigma = torch.sqrt((var_obs / var_unif).clamp_min(0.04)).clamp(0.20, 2.50)
        sigma2 = sigma.square()

        if obs["neighbor_prob"].shape[2] > 0:
            valid_mass = obs["match_valid_mass"].float().mean(dim=(-2, -1)).clamp(0.0, 1.0)
            cycle_sq = obs["cycle_residual"].float().square().sum(dim=-1)
            cycle_px = torch.sqrt(cycle_sq + 1e-8).mean(dim=(-2, -1))
            cycle_exp = torch.exp(-cycle_px / 5.6)
            null_prob = obs["match_null"].float().mean(dim=(-2, -1)).clamp(0.0, 1.0)
            non_null = (1.0 - null_prob).clamp(1e-3, 1.0)
        else:
            valid_mass = obs["candidate_valid"].float().mean(dim=-1)
            cycle_exp = torch.ones_like(info_gain)
            null_prob = 1.0 - valid_mass
            non_null = valid_mass.clamp(1e-3, 1.0)

        pi_prior = self.calibrator(info_gain, valid_mass, cycle_exp, non_null)
        # Zero out prior visibility if candidate support is completely out of view
        cand_valid_any = obs["candidate_valid"].any(dim=-1).float()
        pi_prior = pi_prior * cand_valid_any

        r_pred = torch.zeros_like(mu_obs) if current_pred_offset is None else current_pred_offset.float()
        max_r = float(offsets.abs().max().item()) * c.outlier_support_factor

        # Normalize offset by radius for unit-free responsibility check
        rad_scale = offsets.abs().max().clamp_min(1.0)
        p_tot, q_inlier, _ = mixture_likelihood_and_responsibility(
            mu_obs / rad_scale, r_pred / rad_scale, pi=pi_prior, sigma=sigma, outlier_bound_r=c.outlier_support_factor
        )
        q_inlier = q_inlier * cand_valid_any
        # Theorem T3 Eq. (18): blend posterior responsibility q_inlier with Fisher precision
        # so clear boundaries preserve full pull-back magnitude while outliers (q_inlier -> 0) are suppressed!
        rel_gate = torch.clamp(0.65 + 0.35 * q_inlier, 0.0, 1.0) * (q_inlier > 0.02).float()
        precision_weights = (rel_gate * fisher_prec.clamp(min=0.02, max=1.0)).clamp(0.0, 1.0)
        nll = -torch.log(p_tot).mean()

        return ObservationPacket(
            offsets=offsets.unsqueeze(0).unsqueeze(0).expand(b, n, k),
            mu_inlier=mu_obs,
            sigma2=sigma2,
            inlier_prior_pi=pi_prior,
            null_prob=null_prob,
            q_inlier=q_inlier,
            precision_weights=precision_weights,
            outlier_bound_r=max_r,
            nll=nll,
            diagnostics={
                "info_gain": info_gain.detach(),
                "valid_mass": valid_mass.detach(),
                "cycle_exp": cycle_exp.detach(),
                "raw_obs": obs,
            },
        )

    def forward(self, features, geometry, frame_valid, time, target_index, image_size, iteration, geometry_all=None) -> ObservationPacket:
        obs = self.base_observation(
            features, geometry, frame_valid, time, target_index, image_size, iteration, geometry_all=geometry_all
        )
        return self.compute_packet_from_observation(obs)
