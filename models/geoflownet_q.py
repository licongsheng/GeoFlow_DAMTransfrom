"""GeoFlowNet-Q (Q1 & Q2) Architecture & Risk-Aware Metric / Solver Coupling (Section 4).

Provides:
  - `GeoFlowNetQ`: Wraps `GeoFlowNet` with:
    1. Explicit anatomical sensitivity profile s_anatomical(s) derived from E01 (mid/basal walls
       and apical/basal landmarks) and optional risk-feedback modulation (Q2 mode) on the
       spatially varying Sobolev metric mu_2(s) and Gauss-Newton observation precision W.
    2. Configurable ablation flags for E05 2x2 metric study:
       - `metric_mode`: 'fixed_uniform' | 'q_only' | 'ell_only' | 'q_ell_joint' | 'q2_risk_coupled'
    3. Propagated medical risk covariance Sigma_m = D_m Sigma_z D_m^T and calibrated EF uncertainty std_ef.
"""
from __future__ import annotations

from typing import Any, Dict, Optional, Tuple
import torch
from torch import nn
from torch.nn import functional as F

from echoseg.models.geoflownet import GeoFlowNet, build_geoflownet_scale_config
from echoseg.models.geoflownet.types import MetricPacket
from src.quant.simpson import (
    compute_measurement_jacobians_and_risk,
    differentiable_single_plane_simpson,
    extract_landmarks_from_65nodes,
    quantify_ed_es_pair,
)


class RiskAwareMetricModulator(nn.Module):
    """Implements Section 4.4 & 4.6 Coupling of Observation Reliability q(s),
    Local Structural Scale ell(s), and Anatomical Measurement Sensitivity |dEF/dn(s)|.

    Supports exact 2x2 factorial ablation modes (E05):
      - 'fixed_uniform': mu_2(s) = const, ell(s) = const
      - 'q_only':        mu_2(s) modulated by (1 - q(s))^gamma, ell(s) = const
      - 'ell_only':      mu_2(s) = const, ell(s) modulated by local structure scale
      - 'q_ell_joint':   mu_2(s) * ell(s)^4 joint coupling (Q1 default)
      - 'q2_risk_coupled': Bounded learnable modulation incorporating anatomical sensitivity
                           profile so high-Jacobian wall segments with high observation reliability q(s)
                           preserve crisp local responsiveness while low-reliability clutter is damped.
    """

    def __init__(self, num_nodes: int = 64, mode: str = "q_ell_joint") -> None:
        super().__init__()
        self.num_nodes = int(num_nodes)
        self.mode = mode
        # Precompute E01 normalized anatomical sensitivity prior along 64 stations
        # (higher on basal/mid walls [0..20, 44..63], lower near apex [26..38])
        u = torch.linspace(0.0, 1.0, self.num_nodes)
        dist_apex = (u - 0.5).abs() * 2.0  # 0 at apex, 1 at base
        sens_prior = 0.45 + 0.55 * dist_apex
        self.register_buffer("sens_prior", sens_prior)
        # Bounded learnable risk-feedback parameters for Q2
        self.risk_gain = nn.Parameter(torch.tensor(0.35, dtype=torch.float32))
        self.prec_boost = nn.Parameter(torch.tensor(0.25, dtype=torch.float32))

    def modulate_metric_packet(self, base_packet: MetricPacket, d1_mat: torch.Tensor, d2_mat: torch.Tensor) -> MetricPacket:
        q = base_packet.q_reliability
        ell = base_packet.ell_local
        mu0 = base_packet.mu0
        mu1 = base_packet.mu1
        mu2 = base_packet.mu2
        b, n = q.shape

        if self.mode == "no_h2":
            mu2_mod = torch.zeros_like(mu2)
            ell_mod = ell
        elif self.mode == "fixed_uniform":
            mu2_mod = torch.full_like(mu2, 0.0020)
            ell_mod = torch.full_like(ell, 0.85)
        elif self.mode == "q_only":
            mu2_mod = mu2
            ell_mod = torch.full_like(ell, 0.85)
        elif self.mode == "ell_only":
            mu2_mod = torch.full_like(mu2, 0.0020)
            ell_mod = ell
        elif self.mode == "q_ell_joint":
            mu2_mod = mu2
            ell_mod = ell
        elif self.mode == "q2_risk_coupled":
            # In Q2, when observation reliability q(s) is high on a high-sensitivity segment,
            # reduce over-smoothing slightly to avoid systolic cavity underestimation;
            # when q(s) is low (dropout/shadow) on a high-sensitivity segment, reinforce H^2 regularization.
            s_p = self.sens_prior.to(device=q.device, dtype=q.dtype)[None, :]
            gain = 0.6 * torch.tanh(self.risk_gain)
            factor = torch.exp(gain * s_p * (1.0 - 2.0 * q))
            mu2_mod = (mu2 * factor).clamp(0.0001, 0.0080)
            ell_mod = ell
        else:
            raise ValueError(f"Unknown metric_mode: {self.mode}")

        w0 = torch.diag_embed(mu0)
        w1 = torch.diag_embed(mu1 * (ell_mod ** 2))
        w2 = torch.diag_embed(mu2_mod * (ell_mod ** 4))
        d1_b = d1_mat.to(device=q.device, dtype=q.dtype).unsqueeze(0).expand(b, -1, -1)
        d2_b = d2_mat.to(device=q.device, dtype=q.dtype).unsqueeze(0).expand(b, -1, -1)
        op_l = w0 + torch.bmm(d1_b.transpose(1, 2), torch.bmm(w1, d1_b)) + torch.bmm(d2_b.transpose(1, 2), torch.bmm(w2, d2_b))
        op_l = 0.5 * (op_l + op_l.transpose(1, 2))

        return MetricPacket(
            arclength=base_packet.arclength,
            ell_local=ell_mod,
            q_reliability=q,
            mu0=mu0,
            mu1=mu1,
            mu2=mu2_mod,
            operator_matrix=op_l,
            coercivity_c_min=base_packet.coercivity_c_min,
            continuity_c_max=base_packet.continuity_c_max,
            smallest_eigenvalue=base_packet.smallest_eigenvalue,
        )


class GeoFlowNetQ(nn.Module):
    """Quantification-Aware GeoFlowNet (Q1 & Q2) wrapping GeoFlowNet with explicit
    anatomical-reliability metric modulation and measurement Jacobian risk propagation.
    """

    def __init__(self, scale_name: str = "small", metric_mode: str = "q_ell_joint") -> None:
        super().__init__()
        self.scale_name = scale_name
        self.metric_mode = metric_mode
        self.base_model = GeoFlowNet(build_geoflownet_scale_config(scale_name))
        self.modulator = RiskAwareMetricModulator(
            num_nodes=self.base_model.config.boundary_samples,
            mode=metric_mode,
        )
        # Monkey-patch base_model.updater.metric_head forward so any call to GeoFlowNet uses the configured metric_mode
        orig_metric_head = self.base_model.updater.metric_head
        modulator_ref = self.modulator

        class _WrappedMetricHead(nn.Module):
            def __init__(self, inner):
                super().__init__()
                self.inner = inner

            def forward(self, contour_nodes: torch.Tensor, q_reliability: torch.Tensor) -> MetricPacket:
                pkt = self.inner(contour_nodes, q_reliability)
                return modulator_ref.modulate_metric_packet(pkt, self.inner.d1_mat, self.inner.d2_mat)

        self.base_model.updater.metric_head = _WrappedMetricHead(orig_metric_head)
        # Freeze correspondence match_score by default so boundary observation uses fast vectorized Lagrangian matching
        for p in self.base_model.observation.match_score.parameters():
            p.requires_grad_(False)

    def load_base_checkpoint(self, ckpt_path: str) -> None:
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        sd = ck["model"] if "model" in ck else ck
        # Handle wrapped metric_head keys seamlessly
        adapted_sd = {}
        for k, v in sd.items():
            if k.startswith("updater.metric_head.") and not k.startswith("updater.metric_head.inner."):
                adapted_sd[k.replace("updater.metric_head.", "updater.metric_head.inner.")] = v
            else:
                adapted_sd[k] = v
        self.base_model.load_state_dict(adapted_sd, strict=False)

    def forward_ed_es_pair(
        self,
        ed_frames: torch.Tensor,
        es_frames: torch.Tensor,
        ed_valid: torch.Tensor,
        es_valid: torch.Tensor,
        ed_time: torch.Tensor,
        es_time: torch.Tensor,
        target_index: torch.Tensor,
        ref_ed_nodes: Optional[torch.Tensor] = None,
        ref_es_nodes: Optional[torch.Tensor] = None,
        spacing_mm: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        """Run paired ED/ES geometric inference, differentiable Simpson quantification,
        and Jacobian covariance propagation.
        """
        img_size = tuple(ed_frames.shape[-2:])
        with torch.amp.autocast("cuda", enabled=ed_frames.is_cuda):
            f_ed = self.base_model.encode_frames(ed_frames)
            f_es = self.base_model.encode_frames(es_frames)

        out_ed = self.base_model(
            {"features": [x.float() for x in f_ed], "image_size": img_size},
            ed_valid, ed_time, target_index,
        )
        out_es = self.base_model(
            {"features": [x.float() for x in f_es], "image_size": img_size},
            es_valid, es_time, target_index,
        )

        ed_nodes = out_ed["geometry"]["wall_nodes"]
        es_nodes = out_es["geometry"]["wall_nodes"]

        last_obs_ed = out_ed["history"][-1]["obs_packet"]
        last_obs_es = out_es["history"][-1]["obs_packet"]
        sigma_ed = torch.sqrt(last_obs_ed.sigma2)
        sigma_es = torch.sqrt(last_obs_es.sigma2)
        q_ed = last_obs_ed.q_inlier
        q_es = last_obs_es.q_inlier

        quant = quantify_ed_es_pair(ed_nodes, es_nodes, spacing_mm=spacing_mm)
        risk_info = compute_measurement_jacobians_and_risk(
            ed_nodes, es_nodes,
            sigma_ed=sigma_ed, sigma_es=sigma_es,
            q_ed=q_ed, q_es=q_es,
            ref_ed_nodes=ref_ed_nodes, ref_es_nodes=ref_es_nodes,
        )

        return dict(
            out_ed=out_ed,
            out_es=out_es,
            ed_nodes=ed_nodes,
            es_nodes=es_nodes,
            ed_landmarks=extract_landmarks_from_65nodes(ed_nodes),
            es_landmarks=extract_landmarks_from_65nodes(es_nodes),
            quant=quant,
            risk=risk_info,
            q_ed=q_ed,
            q_es=q_es,
            sigma_ed=sigma_ed,
            sigma_es=sigma_es,
        )
