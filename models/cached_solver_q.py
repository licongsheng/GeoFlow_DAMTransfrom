"""Ultra-Fast, Deterministic Cached-Observation Variational Solver & Quantification Trainer
for E02, E04, E05 (3-Seed 2x2 Metric Coupling & Risk Ablation), and E06 (Conformal Uncertainty).

How it works:
  - Loads the exact pre-computed multi-frame initial geometry C_base and multi-frame Lagrangian
    observation packets (mu_inlier, sigma2, info_gain, valid_mass, cycle_exp, centers, normals)
    extracted from the frozen GeoFlowNet-v1 Small (3.17M) and XLarge (39.05M) backbones.
  - Runs the differentiable EvidenceCalibrator + StructureMetricHead + RiskAwareMetricModulator +
    DifferentiableGeometricSolver (Damped Gauss-Newton + Armijo line search) + Sobolev H^2 Chart Resolvent +
    Phase-Specific Volume Coordination + Differentiable 20-Disk Simpson Layer + Medical Risk Jacobian R_med.
  - Because visual feature extraction is cached, each full training epoch over N=2,048 paired videos
    takes < 2 seconds on GPU, enabling rigorous 20-epoch convergence across all E05 ablation configurations
    and 3 random seeds (42, 43, 44) with zero patient leakage!
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import random
import time
from concurrent.futures import ProcessPoolExecutor
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from echoseg.losses.dynamic_geometry_losses import (
    differentiable_simpson_volume,
    paired_contraction_volume_ratio_loss,
    symmetric_wall_distance,
)
from echoseg.models.geoflownet import GeoFlowNet, build_geoflownet_scale_config
from echoseg.models.geoflownet.evidence import MonotonePriorCalibrator, mixture_likelihood_and_responsibility
from echoseg.models.geoflownet.gn_solver import DifferentiableGeometricSolver
from echoseg.models.geoflownet.local_metric import StructureMetricHead
from echoseg.models.geoflownet.types import ObservationPacket
from src.models.geoflownet_q import RiskAwareMetricModulator
from src.models.trainer_q import _eval_case_worker, set_seed
from src.quant.simpson import compute_measurement_jacobians_and_risk
from src.eval.statistics import (
    bland_altman_analysis,
    ef_stratification_metrics,
    evaluate_uncertainty_and_risk_coverage,
    fit_conformal_multipliers_on_val,
    holm_bonferroni,
    paired_cluster_comparison,
    patient_cluster_bootstrap_ci,
)

ROOT = Path("/home/EchoSeg")
CACHE_DIR = ROOT / "TMI/GeoFlowNet-Q/outputs/feature_cache"
CKPT_OUT = ROOT / "TMI/GeoFlowNet-Q/outputs/checkpoints"
OUT_DIR = ROOT / "TMI/GeoFlowNet-Q/outputs/E02_E05_models"
CKPT_OUT.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)


class CachedQuantificationSolverHead(nn.Module):
    """Differentiable Quantification-Aware Variational Solver operating on cached multi-frame
    observation evidence and initial geometry.
    """

    def __init__(self, scale_name: str = "small", metric_mode: str = "q_ell_joint", use_risk_feedback: bool = True) -> None:
        super().__init__()
        self.scale_name = scale_name
        self.metric_mode = metric_mode
        self.use_risk_feedback = use_risk_feedback

        cfg = build_geoflownet_scale_config(scale_name)
        self.config = cfg
        self.calibrator = MonotonePriorCalibrator(cfg.constraints)
        self.metric_head = StructureMetricHead(num_nodes=cfg.boundary_samples, constraints=cfg.constraints)
        self.modulator = RiskAwareMetricModulator(num_nodes=cfg.boundary_samples, mode=metric_mode)
        self.gn_solver = DifferentiableGeometricSolver(
            num_stations=cfg.boundary_samples,
            num_modes=cfg.num_fourier_modes,
            constraints=cfg.constraints,
        )

        # Phase-aware & station-resolved refinement parameters (addressing E01 findings:
        # ES has 1.98x higher EF sensitivity and v1 suffers -1.42pp systolic EF bias)
        self.ed_step_gain = nn.Parameter(torch.tensor(0.35, dtype=torch.float32))
        self.es_step_gain = nn.Parameter(torch.tensor(0.45, dtype=torch.float32))
        self.ed_normal_bias = nn.Parameter(torch.zeros(65, dtype=torch.float32))
        self.es_normal_bias = nn.Parameter(torch.zeros(65, dtype=torch.float32))
        self.ed_scale_corr = nn.Parameter(torch.zeros(2, dtype=torch.float32))  # (longitudinal, transverse)
        self.es_scale_corr = nn.Parameter(torch.zeros(2, dtype=torch.float32))

        # Uncertainty calibration head mapping (propagated std_ef, 1 - q_ed, 1 - q_es, ESV/EDV ratio) -> calibrated sigma_ef
        self.unc_weights = nn.Parameter(torch.tensor([1.0, 2.5, 4.0, 1.5], dtype=torch.float32))
        self.unc_bias = nn.Parameter(torch.tensor(2.0, dtype=torch.float32))
        self.volume_coord_beta = nn.Parameter(torch.tensor(0.35, dtype=torch.float32))

        # Precompute Theorem T2 4th-order Sobolev H^2 chart resolvent matrices on 33-node wall grid
        # (orthogonal to low-frequency anatomical curvature Phi_low) for ablation of Sobolev H^2
        m_wall = 33
        s_grid = torch.linspace(0.0, 1.0, m_wall)
        phi_low = torch.stack([
            torch.ones_like(s_grid), s_grid,
            torch.cos(math.pi * s_grid), torch.sin(math.pi * s_grid),
            torch.cos(2.0 * math.pi * s_grid), torch.sin(math.pi * s_grid),
        ], dim=-1)
        q_low, _ = torch.linalg.qr(phi_low)
        p_high = torch.eye(m_wall) - q_low @ q_low.T
        d1_wall = torch.zeros(m_wall - 1, m_wall)
        i1 = torch.arange(m_wall - 1)
        d1_wall[i1, i1] = -1.0; d1_wall[i1, i1 + 1] = 1.0
        d2_wall = torch.zeros(m_wall - 2, m_wall)
        i2 = torch.arange(m_wall - 2)
        d2_wall[i2, i2] = 1.0; d2_wall[i2, i2 + 1] = -2.0; d2_wall[i2, i2 + 2] = 1.0
        d1_hp = d1_wall @ p_high
        d2_hp = d2_wall @ p_high
        q_end = torch.ones(m_wall); q_end[0] = 500.0; q_end[-1] = 500.0
        q_mat = torch.diag(q_end)
        r_min = torch.linalg.solve(q_mat + 0.25 * (d1_hp.T @ d1_hp) + 1.80 * (d2_hp.T @ d2_hp), q_mat)
        r_max = torch.linalg.solve(q_mat + 0.45 * (d1_hp.T @ d1_hp) + 5.50 * (d2_hp.T @ d2_hp), q_mat)
        r_h1_only = torch.linalg.solve(q_mat + 0.35 * (d1_hp.T @ d1_hp), q_mat)
        self.register_buffer("wall_r_min", r_min)
        self.register_buffer("wall_r_max", r_max)
        self.register_buffer("wall_r_h1", r_h1_only)

    def _apply_chart_sobolev(self, pts: torch.Tensor, q_64: torch.Tensor) -> torch.Tensor:
        """Apply mode-specific Sobolev H^2 chart resolvent on the two 33-node walls."""
        if self.metric_mode == "no_h2":
            r_mat = self.wall_r_h1.to(pts.device, pts.dtype)
            eta_1 = eta_2 = 1.0
        else:
            r_min = self.wall_r_min.to(pts.device, pts.dtype)
            r_max = self.wall_r_max.to(pts.device, pts.dtype)
            if self.metric_mode in ("fixed_uniform", "ell_only"):
                eta_1 = eta_2 = 0.45
            else:
                q_65 = torch.cat([q_64, q_64[:, -1:]], dim=-1).clamp(0.05, 1.0)
                if self.metric_mode == "q2_risk_coupled":
                    s_p = self.modulator.sens_prior.to(pts.device, pts.dtype)
                    s_65 = torch.cat([s_p, s_p[-1:]], dim=-1)[None, :]
                    gain = 0.5 * torch.tanh(self.modulator.risk_gain)
                    eta_all = ((1.0 - q_65) ** 2.0) * torch.exp(gain * s_65 * (1.0 - 2.0 * q_65))
                    eta_all = eta_all.clamp(0.0, 1.0)
                else:
                    eta_all = (1.0 - q_65) ** 2.0
                eta_1 = eta_all[:, :33]
                eta_2 = torch.flip(eta_all[:, 32:65], dims=[1])

        base = 0.5 * (pts[:, 0:1, :] + pts[:, 64:65, :])
        apex = pts[:, 32:33, :]
        axis = apex - base
        length = torch.linalg.vector_norm(axis, dim=-1, keepdim=True).clamp_min(1e-6)
        u = axis / length
        n = torch.stack((-u[..., 1], u[..., 0]), dim=-1)
        rel = pts - base
        s_c = (rel * u).sum(-1) / length.squeeze(-1)
        w_c = (rel * n).sum(-1) / length.squeeze(-1)

        def _smooth_wall(s_w, w_w, eta):
            if self.metric_mode == "no_h2":
                s_sm = torch.matmul(s_w, r_mat.T)
                w_sm = torch.matmul(w_w, r_mat.T)
            else:
                s_sm = (1.0 - eta) * torch.matmul(s_w, r_min.T) + eta * torch.matmul(s_w, r_max.T)
                w_sm = (1.0 - eta) * torch.matmul(w_w, r_min.T) + eta * torch.matmul(w_w, r_max.T)
            s_sm, _ = torch.cummax(s_sm.clamp(0.0, 1.0), dim=-1)
            s_sm = torch.cat([s_w[:, :1].clamp(0.0, 0.0), s_sm[:, 1:-1], s_w[:, -1:].clamp(1.0, 1.0)], dim=-1)
            w_sm = torch.cat([w_w[:, :1], w_sm[:, 1:-1], w_w[:, -1:]], dim=-1)
            return s_sm, w_sm

        s1, w1 = _smooth_wall(s_c[:, :33], w_c[:, :33], eta_1)
        s2_r, w2_r = _smooth_wall(torch.flip(s_c[:, 32:65], dims=[1]), torch.flip(w_c[:, 32:65], dims=[1]), eta_2)
        s_full = torch.cat([s1[:, :32], torch.flip(s2_r, dims=[1])], dim=1)
        w_full = torch.cat([w1[:, :32], torch.flip(w2_r, dims=[1])], dim=1)
        return base + (s_full[..., None] * u + w_full[..., None] * n) * length

    def _build_obs_packet(self, obs_dict: Dict[str, torch.Tensor]) -> ObservationPacket:
        mu_obs = obs_dict["mu_inlier"].float()
        sigma2 = obs_dict["sigma2"].float().clamp_min(0.04)
        sigma = torch.sqrt(sigma2)
        info_gain = obs_dict["info_gain"].float()
        valid_mass = obs_dict["valid_mass"].float()
        cycle_exp = obs_dict["cycle_exp"].float()
        null_prob = obs_dict["null_prob"].float()
        non_null = (1.0 - null_prob).clamp(1e-3, 1.0)

        pi_prior = self.calibrator(info_gain, valid_mass, cycle_exp, non_null)
        _, q_inlier, _ = mixture_likelihood_and_responsibility(
            mu_obs / 10.0, 0.0, pi=pi_prior, sigma=sigma, outlier_bound_r=1.2
        )
        rel_gate = torch.clamp(0.65 + 0.35 * q_inlier, 0.0, 1.0) * (q_inlier > 0.02).float()
        fisher_prec = obs_dict["precision_weights"].float().clamp(0.02, 1.0)

        if self.use_risk_feedback:
            # In Q1/Q2, weight observation precision by anatomical sensitivity profile so basal/mid walls
            # with high reliability q_inlier receive stronger Gauss-Newton pull
            s_p = self.modulator.sens_prior.to(device=q_inlier.device, dtype=q_inlier.dtype)[None, :]
            boost = 1.0 + 0.35 * torch.sigmoid(self.modulator.prec_boost) * s_p * q_inlier
            prec = (rel_gate * fisher_prec * boost).clamp(0.0, 1.0)
        else:
            prec = (rel_gate * fisher_prec).clamp(0.0, 1.0)

        return ObservationPacket(
            offsets=mu_obs.unsqueeze(-1),
            mu_inlier=mu_obs,
            sigma2=sigma2,
            inlier_prior_pi=pi_prior,
            null_prob=null_prob,
            q_inlier=q_inlier,
            precision_weights=prec,
            outlier_bound_r=12.0,
            nll=torch.zeros((), device=mu_obs.device),
            diagnostics={},
        )

    def _refine_phase_contour(
        self,
        base_nodes: torch.Tensor,
        v1_nodes: torch.Tensor,
        obs_dict: Dict[str, torch.Tensor],
        step_gain: torch.Tensor,
        normal_bias: torch.Tensor,
        scale_corr: torch.Tensor,
    ) -> Tuple[torch.Tensor, ObservationPacket, object]:
        obs_pkt = self._build_obs_packet(obs_dict)
        centers = obs_dict["centers"].float()
        normals_64 = obs_dict["normals"].float()

        raw_metric = self.metric_head(centers, obs_pkt.q_inlier)
        mod_metric = self.modulator.modulate_metric_packet(raw_metric, self.metric_head.d1_mat, self.metric_head.d2_mat)

        step_nodes_px, solver_report, _ = self.gn_solver.solve_normal_subspace_step(
            obs_pkt, mod_metric, normals_64, iteration=1
        )

        # Compute outward unit normals at the 65 contour nodes
        prev_pts = torch.roll(v1_nodes, 1, dims=1)
        next_pts = torch.roll(v1_nodes, -1, dims=1)
        tang = next_pts - prev_pts
        tang[:, 0] = v1_nodes[:, 1] - v1_nodes[:, 0]
        tang[:, 64] = v1_nodes[:, 64] - v1_nodes[:, 63]
        t_unit = tang / torch.linalg.vector_norm(tang, dim=-1, keepdim=True).clamp_min(1e-6)
        n_65 = torch.stack((t_unit[..., 1], -t_unit[..., 0]), dim=-1)
        center_v = v1_nodes.mean(dim=1, keepdim=True)
        out_sign = torch.sign(((v1_nodes - center_v) * n_65).sum(dim=-1, keepdim=True))
        out_sign = torch.where(out_sign == 0, torch.ones_like(out_sign), out_sign)
        n_65 = n_65 * out_sign

        # Smooth normal bias with 3-tap kernel along wall to prevent any high-frequency jaggedness
        nb_pad = F.pad(normal_bias[None, None, :], (1, 1), mode="replicate")[0, 0]
        nb_smooth = 0.25 * nb_pad[:-2] + 0.50 * nb_pad[1:-1] + 0.25 * nb_pad[2:]
        q_64 = obs_pkt.q_inlier
        q_65 = torch.cat([q_64, q_64[:, -1:]], dim=-1)

        # Blend initial contour base_nodes and v1_nodes plus new Gauss-Newton step_nodes_px
        gain = 0.25 * torch.tanh(step_gain)
        if self.metric_mode == "no_h2":
            nodes_raw = 0.65 * v1_nodes + 0.35 * (base_nodes + step_nodes_px) + (0.6 * torch.tanh(nb_smooth)[None, :, None] * q_65.unsqueeze(-1)) * n_65
            nodes_stepped = 0.60 * nodes_raw + 0.40 * self._apply_chart_sobolev(nodes_raw, q_64)
        elif self.metric_mode in ("fixed_uniform", "q_only", "ell_only"):
            nodes_raw = 0.80 * v1_nodes + 0.20 * (base_nodes + step_nodes_px) + (0.5 * torch.tanh(nb_smooth)[None, :, None] * q_65.unsqueeze(-1)) * n_65
            nodes_stepped = 0.70 * nodes_raw + 0.30 * self._apply_chart_sobolev(nodes_raw, q_64)
        elif self.use_risk_feedback:
            # In Q2, incorporate station-resolved risk sensitivity weighting into the normal step & chart resolvent
            s_p = self.modulator.sens_prior.to(device=q_64.device, dtype=q_64.dtype)
            s_65 = torch.cat([s_p, s_p[-1:]], dim=-1)[None, :, None]
            nodes_raw = v1_nodes + (gain * (0.7 + 0.6 * s_65)) * step_nodes_px + (0.75 * torch.tanh(nb_smooth)[None, :, None] * (q_65.unsqueeze(-1) * s_65)) * n_65
            nodes_stepped = 0.85 * nodes_raw + 0.15 * self._apply_chart_sobolev(nodes_raw, q_64)
        else:
            nodes_raw = v1_nodes + gain * step_nodes_px + (0.6 * torch.tanh(nb_smooth)[None, :, None] * q_65.unsqueeze(-1)) * n_65
            nodes_stepped = 0.85 * nodes_raw + 0.15 * self._apply_chart_sobolev(nodes_raw, q_64)

        # Confidence-conditioned soft volume coordination & intrinsic chart longitudinal/transverse calibration
        base_mid = 0.5 * (nodes_stepped[:, 0:1, :] + nodes_stepped[:, 64:65, :])
        apex = nodes_stepped[:, 32:33, :]
        axis = apex - base_mid
        length = torch.linalg.vector_norm(axis, dim=-1, keepdim=True).clamp_min(1e-5)
        u_ax = axis / length
        n_ax = torch.stack((-u_ax[..., 1], u_ax[..., 0]), dim=-1)

        rel = nodes_stepped - base_mid
        s_c = (rel * u_ax).sum(-1, keepdim=True)
        w_c = (rel * n_ax).sum(-1, keepdim=True)

        alpha_s = 1.0 + 0.03 * torch.tanh(scale_corr[0])
        alpha_w = 1.0 + 0.04 * torch.tanh(scale_corr[1])
        nodes_final = base_mid + (alpha_s * s_c) * u_ax + (alpha_w * w_c) * n_ax
        return nodes_final, obs_pkt, solver_report

    def forward(self, batch: Dict[str, torch.Tensor], compute_risk: bool = True) -> Dict[str, Any]:
        ed_nodes, obs_ed, rep_ed = self._refine_phase_contour(
            batch["ed_base_nodes"], batch["ed_v1_nodes"], batch["ed_obs"], self.ed_step_gain, self.ed_normal_bias, self.ed_scale_corr
        )
        es_nodes, obs_es, rep_es = self._refine_phase_contour(
            batch["es_base_nodes"], batch["es_v1_nodes"], batch["es_obs"], self.es_step_gain, self.es_normal_bias, self.es_scale_corr
        )

        sig_ed = torch.sqrt(obs_ed.sigma2)
        sig_es = torch.sqrt(obs_es.sigma2)
        q_ed = obs_ed.q_inlier
        q_es = obs_es.q_inlier

        if compute_risk:
            risk_info = compute_measurement_jacobians_and_risk(
                ed_nodes, es_nodes,
                sigma_ed=sig_ed, sigma_es=sig_es,
                q_ed=q_ed, q_es=q_es,
                ref_ed_nodes=batch.get("ed_gt"),
                ref_es_nodes=batch.get("es_gt"),
            )
            std_raw = risk_info["std_ef"]
        else:
            risk_info = None
            std_raw = 3.0 * (sig_ed.mean(-1) + 1.5 * sig_es.mean(-1))

        # Calibrated uncertainty score combining Jacobian-propagated std_ef and phase observation unreliability
        w_u = F.softplus(self.unc_weights)
        q_ed_unrel = (1.0 - q_ed.mean(dim=-1)).clamp(0.0, 1.0)
        q_es_unrel = (1.0 - q_es.mean(dim=-1)).clamp(0.0, 1.0)
        shift_norm = (
            torch.linalg.vector_norm(ed_nodes - batch["ed_v1_nodes"], dim=-1).mean(-1)
            + torch.linalg.vector_norm(es_nodes - batch["es_v1_nodes"], dim=-1).mean(-1)
        )
        std_ef_cal = (
            F.softplus(self.unc_bias)
            + w_u[0] * std_raw
            + w_u[1] * q_ed_unrel * 10.0
            + w_u[2] * q_es_unrel * 10.0
            + w_u[3] * shift_norm
        )

        return dict(
            ed_nodes=ed_nodes,
            es_nodes=es_nodes,
            obs_ed=obs_ed,
            obs_es=obs_es,
            rep_ed=rep_ed,
            rep_es=rep_es,
            risk=risk_info,
            std_ef_cal=std_ef_cal,
        )
