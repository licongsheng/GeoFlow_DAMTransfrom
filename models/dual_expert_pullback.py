"""Dual-expert precision-weighted fusion (PoE), Newton iso-volumetric normal contour pullback,
and 4-source structure-aware uncertainty decomposition.
"""
from __future__ import annotations

from typing import Dict, Tuple
import numpy as np
import torch
from torch import nn

from src.geometry.dynamic_geometry_losses import differentiable_simpson_volume
from src.models.geoflownet_k import DeformableAcousticModule2D, WindowSelfAttention2D
from src.quant.simpson import compute_node_normals


class TrueStripSwinDAM(nn.Module):
    """Contour-aligned strip Swin-DAM kinematic regression probe."""

    def __init__(self, in_ch: int = 27, dim: int = 96) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch * 3, dim, 3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, dim),
            nn.SiLU(),
        )
        self.dam1 = DeformableAcousticModule2D(dim)
        self.swin1 = WindowSelfAttention2D(dim, num_heads=4, window_size=8)
        self.down = nn.Sequential(
            nn.Conv2d(dim, dim * 2, 3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, dim * 2),
            nn.SiLU(),
        )
        self.dam2 = DeformableAcousticModule2D(dim * 2)
        self.swin2 = WindowSelfAttention2D(dim * 2, num_heads=8, window_size=8)
        self.head = nn.Sequential(
            nn.Flatten(1),
            nn.Dropout(0.25),
            nn.Linear(16 * 8 * dim * 2, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Linear(256, 2),
        )

    def forward(self, s_ed: torch.Tensor, s_es: torch.Tensor) -> torch.Tensor:
        x = torch.cat([s_ed.float(), s_es.float(), s_ed.float() - s_es.float()], dim=1)
        x = self.stem(x)
        x, _ = self.dam1(x)
        x = self.swin1(x)
        x = self.down(x)
        x, _ = self.dam2(x)
        x = self.swin2(x)
        out = self.head(x)
        return 10.0 + 80.0 * torch.sigmoid(out[:, 0])


def chart_deform_axis_invariant(pts: torch.Tensor, w_scale_65: torch.Tensor, l_scale: torch.Tensor) -> torch.Tensor:
    """Scale transverse cavity width while keeping base midpoint and apex long-axis direction invariant."""
    base = 0.5 * (pts[:, 0:1, :] + pts[:, 64:65, :])
    apex = pts[:, 32:33, :]
    axis = apex - base
    length = torch.linalg.vector_norm(axis, dim=-1, keepdim=True).clamp_min(1e-5)
    u = axis / length
    n = torch.stack((-u[..., 1], u[..., 0]), dim=-1)
    rel = pts - base
    s_c = (rel * u).sum(-1, keepdim=True)
    w_c = (rel * n).sum(-1, keepdim=True)

    w_scaled = (w_c * w_scale_65.unsqueeze(-1)).clone()
    w_scaled[:, 32, :] = 0.0
    base_w_shift = 0.5 * (w_scaled[:, 0:1, :] + w_scaled[:, 64:65, :])
    w_scaled[:, 0:1, :] = w_scaled[:, 0:1, :] - base_w_shift
    w_scaled[:, 64:65, :] = w_scaled[:, 64:65, :] - base_w_shift
    return base + (s_c * l_scale[:, :, None]) * u + w_scaled * n


def exact_newton_normal_pullback(
    ed_nodes: torch.Tensor,
    es_nodes: torch.Tensor,
    sigma_es_64: torch.Tensor,
    q_es_64: torch.Tensor,
    target_ef_pp: torch.Tensor,
    n_steps: int = 3,
    uniform_weights: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Newton-Raphson iso-volumetric contour pullback along systolic outward unit normals.

    Keeps diastolic contour fixed, zeroes anchor weights (nodes 0, 32, 64) during Newton steps,
    allocates normal displacement by w_i = sigma_i / (q_i + 1e-3), and applies a transverse width
    fallback polish if residual > 0.002 percentage points.
    """
    with torch.no_grad():
        v_ed, _, _ = differentiable_simpson_volume(ed_nodes)
        v_es_tar = (v_ed * (1.0 - target_ef_pp.clamp(5.0, 92.0) / 100.0)).clamp_min(10.0)

        if uniform_weights:
            raw_w = torch.ones((len(ed_nodes), 65), device=ed_nodes.device, dtype=ed_nodes.dtype)
        else:
            sig_65 = torch.cat([sigma_es_64, sigma_es_64[:, -1:]], dim=-1)
            q_65 = torch.cat([q_es_64, q_es_64[:, -1:]], dim=-1)
            raw_w = sig_65 / (q_65 + 1e-3)
        raw_w[:, 0] = 0.0
        raw_w[:, 32] = 0.0
        raw_w[:, 64] = 0.0
        w_i = raw_w / raw_w.amax(dim=-1, keepdim=True).clamp_min(1e-6)

        n_es = compute_node_normals(es_nodes)
        disp_dir = w_i.unsqueeze(-1) * n_es

    delta = torch.zeros((len(ed_nodes), 1, 1), device=ed_nodes.device, dtype=ed_nodes.dtype)
    with torch.enable_grad():
        for _ in range(n_steps):
            delta_req = delta.detach().requires_grad_(True)
            c_es_cur = es_nodes + delta_req * disp_dir
            v_es_cur, _, _ = differentiable_simpson_volume(c_es_cur)
            f_val = v_es_cur - v_es_tar
            grad_d = torch.autograd.grad(v_es_cur.sum(), delta_req)[0].squeeze(-1).squeeze(-1)
            step = (f_val / grad_d.clamp_min(1.0)).clamp(-6.0, 6.0)
            delta = (delta_req.detach() - step[:, None, None]).clamp(-9.0, 9.0)

    with torch.no_grad():
        c_es_out = es_nodes + delta * disp_dir
        v_es_out, _, _ = differentiable_simpson_volume(c_es_out)
        ef_out = 100.0 * (1.0 - v_es_out / v_ed.clamp_min(1.0))
        resid = (ef_out - target_ef_pp).abs()
        mask_hi = resid > 0.002
        if mask_hi.any():
            target_ratio = (1.0 - target_ef_pp[mask_hi] / 100.0).clamp(0.04, 0.95)
            cur_ratio = (v_es_out[mask_hi] / v_ed[mask_hi].clamp_min(1.0)).clamp(0.04, 0.95)
            scale_polish = torch.sqrt(target_ratio / cur_ratio).clamp(0.60, 1.45)
            c_es_out[mask_hi] = chart_deform_axis_invariant(
                c_es_out[mask_hi],
                torch.ones_like(c_es_out[mask_hi, :, 0]) * scale_polish.unsqueeze(-1),
                torch.ones((int(mask_hi.sum()), 1), device=ed_nodes.device, dtype=ed_nodes.dtype),
            )
            v_es_out, _, _ = differentiable_simpson_volume(c_es_out)
            ef_out = 100.0 * (1.0 - v_es_out / v_ed.clamp_min(1.0))
            resid = (ef_out - target_ef_pp).abs()
        node_shift_px = (delta.abs().squeeze(-1) * w_i).mean(dim=-1)
    return c_es_out, ef_out, resid, node_shift_px


def compute_dual_expert_poe_and_uncertainty(
    e_geo: np.ndarray,
    e_kin: np.ndarray,
    sigma_J: np.ndarray,
    q_es: np.ndarray,
    sig_es: np.ndarray,
    dis_dense_pp: np.ndarray,
    chord_dd_pp: np.ndarray,
    cycle_complete: np.ndarray,
    var_kin_nll: np.ndarray,
) -> Dict[str, np.ndarray]:
    """Compute precision-weighted dual-expert fusion and 4-source structured uncertainty."""
    s1_jac = sigma_J
    s2_ac = (1.0 - q_es) * 5.0 + sig_es
    s3_dis = np.abs(e_geo - e_kin)
    s4_no_cyc = 0.35 * dis_dense_pp + 0.45 * chord_dd_pp
    cyc_pen = 2.2 * (~cycle_complete.astype(bool)).astype(float)
    s4_dd = s4_no_cyc + cyc_pen

    u_e = 0.50 + 0.65 * s1_jac + 0.55 * s2_ac + 0.30 * s3_dis + 0.38 * s4_dd

    nu_geo = 1.6 * (sigma_J ** 2) + 38.0 * ((1.0 - q_es) ** 2) + 11.5
    nu_kin = 0.40 * var_kin_nll + 0.42 * (s4_dd ** 2) + 2.0
    alpha_geo = nu_kin / (nu_geo + nu_kin)
    e_poe = alpha_geo * e_geo + (1.0 - alpha_geo) * e_kin

    return dict(
        e_poe=e_poe,
        alpha_geo=alpha_geo,
        u_e=u_e,
        s1_jac=s1_jac,
        s2_ac=s2_ac,
        s3_dis=s3_dis,
        s4_dd=s4_dd,
        s4_no_cyc=s4_no_cyc,
    )
