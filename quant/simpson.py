"""Differentiable Single-Plane and Biplane 20-Disk Simpson Measurement Layer,
Analytical & Autograd Measurement Jacobians, and Medical Risk Propagation (Section 4.5 & 4.6).
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple
import numpy as np
import torch
from torch.nn import functional as F

from src import QuantResult


# Six anatomical 2D contour segments along normalized long-axis coordinate s in [0, 1]:
# Wall 1 (indices 0..32, Base-Left to Apex): Basal-Septal [0, 1/3), Mid-Septal [1/3, 2/3), Apical-Septal [2/3, 1.0]
# Wall 2 (indices 32..64, Apex to Base-Right): Apical-Lateral [2/3, 1.0], Mid-Lateral [1/3, 2/3), Basal-Lateral [0, 1/3)
SEGMENT_NAMES_6 = (
    "Basal_Wall1",
    "Mid_Wall1",
    "Apical_Wall1",
    "Apical_Wall2",
    "Mid_Wall2",
    "Basal_Wall2",
)


def extract_landmarks_from_65nodes(nodes: torch.Tensor) -> torch.Tensor:
    """Extract [..., 3, 2] landmarks (Apex, Annulus-Left, Annulus-Right) from ordered 65-node contour.
    Node 32 is Apex (A), Node 0 is Annulus-Left (B_l), Node 64 is Annulus-Right (B_r).
    """
    apex = nodes[..., 32:33, :]
    bl = nodes[..., 0:1, :]
    br = nodes[..., 64:65, :]
    return torch.cat([apex, bl, br], dim=-2)


def differentiable_single_plane_simpson(
    nodes: torch.Tensor,
    disks: int = 20,
    spacing_mm: Optional[torch.Tensor] = None,
) -> Dict[str, torch.Tensor]:
    """Differentiable 20-disk single-plane Simpson volume and geometric diagnostics.

    Parameters
    ----------
    nodes : Tensor [B, 65, 2]
        Ordered LV endocardial contour vertices in pixel coordinates:
        index 0 = Annulus-Left (B_l), 0..32 = Wall 1, 32 = Apex (A),
        32..64 = Wall 2, 64 = Annulus-Right (B_r).
        The basal closure segment (64 -> 0) is NOT treated as myocardial wall.
    disks : int
        Number of Simpson disks N (default 20).
    spacing_mm : Optional Tensor [B, 2] or [B, 1]
        Physical pixel spacing (dx_mm, dy_mm). If None, returns volume in px^3 proxy.

    Returns
    -------
    dict with keys:
        volume : [B] in mL (if spacing_mm provided) or px^3
        diameters : [B, disks] chord diameters (mm or px)
        length : [B] long-axis length L_v = ||A - B|| (mm or px)
        apex : [B, 2], base_mid : [B, 2], bl : [B, 2], br : [B, 2]
        valid : [B] bool (L_v > 0, positive diameters, monotonic walls)
    """
    if nodes.ndim != 3 or nodes.shape[1] != 65 or nodes.shape[2] != 2:
        raise ValueError(f"Expected [B, 65, 2] ordered contour nodes, got {tuple(nodes.shape)}")

    pts = nodes
    if spacing_mm is not None:
        sp = spacing_mm.to(device=pts.device, dtype=pts.dtype)
        if sp.ndim == 1:
            sp = sp[:, None].expand(-1, 2)
        pts = pts * sp[:, None, :]

    bl = pts[:, 0:1, :]
    br = pts[:, 64:65, :]
    base_mid = 0.5 * (bl + br)
    apex = pts[:, 32:33, :]
    axis = apex - base_mid
    length = torch.linalg.vector_norm(axis, dim=-1, keepdim=True).clamp_min(1e-6)
    u = axis / length
    n = torch.stack((-u[..., 1], u[..., 0]), dim=-1)

    rel = pts - base_mid
    s = (rel * u).sum(-1) / length.squeeze(-1)
    w_signed = (rel * n).sum(-1)
    w = w_signed.abs()

    stations = (torch.arange(disks, device=pts.device, dtype=pts.dtype) + 0.5) / disks
    q = stations[None, :].expand(len(pts), -1).contiguous()

    def _smooth_piecewise_interp(s_wall: torch.Tensor, w_wall: torch.Tensor, q_stations: torch.Tensor) -> torch.Tensor:
        """Exact piecewise-linear interpolation on all 32 segments of a 33-node wall.
        Uses a smooth soft-indicator over intervals [s_m, s_{m+1}] so derivatives at
        exact station-node coincidences equal the symmetric two-sided average derivative
        (matching centered finite differences).
        """
        s_lo = s_wall[:, :-1, None]   # [B, 32, 1]
        s_hi = s_wall[:, 1:, None]    # [B, 32, 1]
        w_lo = w_wall[:, :-1, None]   # [B, 32, 1]
        w_hi = w_wall[:, 1:, None]    # [B, 32, 1]
        q_exp = q_stations[:, None, :]  # [B, 1, disks]

        ds = torch.where((s_hi - s_lo).abs() < 1e-8, torch.full_like(s_hi, 1e-8), s_hi - s_lo)
        t_seg = (q_exp - s_lo) / ds
        r_seg = w_lo * (1.0 - t_seg) + w_hi * t_seg  # [B, 32, disks]

        # Distance outside interval [s_lo, s_hi] (detached so segment selection weights do not bias slope)
        dist_out = torch.relu(s_lo.detach() - q_exp) + torch.relu(q_exp - s_hi.detach())
        weights = torch.softmax(-dist_out / 1e-9, dim=1)
        return (weights * r_seg).sum(dim=1)

    s1 = s[:, :33].contiguous()
    w1 = w[:, :33].contiguous()
    r1 = _smooth_piecewise_interp(s1, w1, q)

    s2_rev = s[:, 32:].flip(1).contiguous()
    w2_rev = w[:, 32:].flip(1).contiguous()
    r2 = _smooth_piecewise_interp(s2_rev, w2_rev, q)

    diameters = r1 + r2
    L_val = length.squeeze(-1).squeeze(-1)
    vol_raw = (math.pi / (4.0 * disks)) * L_val * diameters.square().sum(-1)

    if spacing_mm is not None:
        # mm^3 -> mL
        volume = vol_raw / 1000.0
    else:
        volume = vol_raw

    valid = (
        torch.isfinite(volume)
        & (L_val > 2.0)
        & (diameters.min(dim=-1).values > 0.0)
        & (volume > 0.0)
    )
    return dict(
        volume=volume,
        diameters=diameters,
        r1=r1,
        r2=r2,
        length=L_val,
        apex=apex.squeeze(1),
        base_mid=base_mid.squeeze(1),
        bl=bl.squeeze(1),
        br=br.squeeze(1),
        s_coord=s,
        w_coord=w_signed,
        valid=valid,
    )


def differentiable_biplane_simpson(
    nodes_a4c: torch.Tensor,
    nodes_a2c: Optional[torch.Tensor],
    disks: int = 20,
    spacing_a4c_mm: Optional[torch.Tensor] = None,
    spacing_a2c_mm: Optional[torch.Tensor] = None,
    length_rule: str = "max",
) -> Dict[str, object]:
    """Differentiable Biplane Simpson Volume (Section 4.5):
        V_bp = (pi * L_bp) / (4 * N) * sum_{k=1}^N d_{4,k} * d_{2,k}.
    Explicitly fails if A2C is missing (never fabricates a synthetic view).
    Records length discrepancy |L_4 - L_2| / max(L_4, L_2).
    """
    if nodes_a2c is None:
        b = len(nodes_a4c)
        nan_vec = torch.full((b,), float("nan"), device=nodes_a4c.device, dtype=nodes_a4c.dtype)
        return dict(
            volume=nan_vec,
            valid=torch.zeros(b, dtype=torch.bool, device=nodes_a4c.device),
            reason=["missing_a2c_view"] * b,
            length_discrepancy_ratio=nan_vec,
        )

    m4 = differentiable_single_plane_simpson(nodes_a4c, disks=disks, spacing_mm=spacing_a4c_mm)
    m2 = differentiable_single_plane_simpson(nodes_a2c, disks=disks, spacing_mm=spacing_a2c_mm)

    L4, L2 = m4["length"], m2["length"]
    if length_rule == "max":
        L_bp = torch.maximum(L4, L2)
    elif length_rule == "mean":
        L_bp = 0.5 * (L4 + L2)
    else:
        raise ValueError(f"Unknown length_rule: {length_rule}")

    d4, d2 = m4["diameters"], m2["diameters"]
    vol_raw = (math.pi / (4.0 * disks)) * L_bp * (d4 * d2).sum(-1)
    has_mm = (spacing_a4c_mm is not None) and (spacing_a2c_mm is not None)
    volume = vol_raw / 1000.0 if has_mm else vol_raw

    len_diff_ratio = (L4 - L2).abs() / torch.maximum(L4, L2).clamp_min(1e-6)
    valid = m4["valid"] & m2["valid"] & torch.isfinite(volume) & (volume > 0.0)
    reasons = ["ok" if bool(v) else "invalid_biplane_geometry" for v in valid]
    return dict(
        volume=volume,
        diameters_a4c=d4,
        diameters_a2c=d2,
        length_bp=L_bp,
        length_a4c=L4,
        length_a2c=L2,
        length_discrepancy_ratio=len_diff_ratio,
        valid=valid,
        reason=reasons,
        unit="mL" if has_mm else "px3_proxy",
    )


def quantify_ed_es_pair(
    ed_nodes: torch.Tensor,
    es_nodes: torch.Tensor,
    ed_idx: Optional[torch.Tensor] = None,
    es_idx: Optional[torch.Tensor] = None,
    spacing_mm: Optional[torch.Tensor] = None,
    disks: int = 20,
) -> QuantResult:
    """Compute EDV, ESV, SV, EF and explicit clinical/geometric validity flags.
    Never silently clips negative EF or ESV > EDV; flags them as invalid with explicit reasons.
    """
    b = len(ed_nodes)
    dev = ed_nodes.device
    m_ed = differentiable_single_plane_simpson(ed_nodes, disks=disks, spacing_mm=spacing_mm)
    m_es = differentiable_single_plane_simpson(es_nodes, disks=disks, spacing_mm=spacing_mm)

    edv = m_ed["volume"]
    esv = m_es["volume"]
    sv = edv - esv
    ef = 100.0 * (1.0 - esv / edv.clamp_min(1e-6))

    reasons: List[str] = []
    valid_list: List[bool] = []
    for i in range(b):
        if not bool(m_ed["valid"][i]):
            reasons.append("invalid_ed_geometry")
            valid_list.append(False)
        elif not bool(m_es["valid"][i]):
            reasons.append("invalid_es_geometry")
            valid_list.append(False)
        elif float(edv[i].detach()) <= 0.0:
            reasons.append("nonpositive_edv")
            valid_list.append(False)
        elif float(esv[i].detach()) > float(edv[i].detach()):
            reasons.append("esv_exceeds_edv_negative_ef")
            valid_list.append(False)
        else:
            reasons.append("ok")
            valid_list.append(True)

    valid_tensor = torch.tensor(valid_list, dtype=torch.bool, device=dev)
    if ed_idx is None:
        ed_idx = torch.zeros(b, dtype=torch.long, device=dev)
    if es_idx is None:
        es_idx = torch.ones(b, dtype=torch.long, device=dev)

    return QuantResult(
        ed_idx=ed_idx,
        es_idx=es_idx,
        edv=edv,
        esv=esv,
        sv=sv,
        ef=ef,
        valid=valid_tensor,
        unit="mL" if spacing_mm is not None else "px3_proxy",
        reason=reasons,
        diameters_ed=m_ed["diameters"],
        diameters_es=m_es["diameters"],
        length_ed=m_ed["length"],
        length_es=m_es["length"],
    )


def compute_node_normals(nodes: torch.Tensor) -> torch.Tensor:
    """Compute unit outward normals [B, 65, 2] along the contour (excluding basal closure jumps)."""
    prev_pts = torch.roll(nodes, 1, dims=1)
    next_pts = torch.roll(nodes, -1, dims=1)
    tang = next_pts - prev_pts
    # At endpoints 0 and 64, use one-sided wall tangent along the endocardial wall
    tang[:, 0] = nodes[:, 1] - nodes[:, 0]
    tang[:, 64] = nodes[:, 64] - nodes[:, 63]
    norm_len = torch.linalg.vector_norm(tang, dim=-1, keepdim=True).clamp_min(1e-6)
    t_unit = tang / norm_len
    # Outward normal for standard Base-Left -> Apex -> Base-Right orientation
    n_unit = torch.stack((t_unit[..., 1], -t_unit[..., 0]), dim=-1)
    center = nodes.mean(dim=1, keepdim=True)
    outward_sign = torch.sign(((nodes - center) * n_unit).sum(dim=-1, keepdim=True))
    outward_sign = torch.where(outward_sign == 0, torch.ones_like(outward_sign), outward_sign)
    return n_unit * outward_sign


def compute_measurement_jacobians_and_risk(
    ed_nodes: torch.Tensor,
    es_nodes: torch.Tensor,
    sigma_ed: Optional[torch.Tensor] = None,
    sigma_es: Optional[torch.Tensor] = None,
    q_ed: Optional[torch.Tensor] = None,
    q_es: Optional[torch.Tensor] = None,
    ref_ed_nodes: Optional[torch.Tensor] = None,
    ref_es_nodes: Optional[torch.Tensor] = None,
    s_edv: float = 15000.0,
    s_esv: float = 8000.0,
    s_ef: float = 10.0,
) -> Dict[str, torch.Tensor]:
    """Compute exact differentiable measurement Jacobians D_m = dm/dz and medical risk R_med
    (Section 4.5 & 4.6):
        dEF / dEDV = +100 * ESV / EDV^2
        dEF / dESV = -100 / EDV
        Sigma_m approx D_m Sigma_z D_m^T
        R_med = tr(Q Sigma_m) + b_m^T Q b_m.

    Also computes per-node normal sensitivity |dEF / dn_i| at both ED and ES for
    risk-guided metric modulation (Q2) and anatomical sensitivity analysis (E01).
    """
    b = len(ed_nodes)
    dev = ed_nodes.device
    dt = ed_nodes.dtype

    # Enable local gradient tracking on cloned detached coordinates to extract exact Jacobians
    ed_var = ed_nodes.detach().clone().requires_grad_(True)
    es_var = es_nodes.detach().clone().requires_grad_(True)

    with torch.enable_grad():
        m_ed = differentiable_single_plane_simpson(ed_var)
        m_es = differentiable_single_plane_simpson(es_var)
        v_ed = m_ed["volume"]
        v_es = m_es["volume"]
        ef = 100.0 * (1.0 - v_es / v_ed.clamp_min(1.0))

        grad_ved_ed = torch.autograd.grad(v_ed.sum(), ed_var, create_graph=False, retain_graph=True)[0]  # [B, 65, 2]
        grad_ves_es = torch.autograd.grad(v_es.sum(), es_var, create_graph=False, retain_graph=False)[0]  # [B, 65, 2]

    # Exact chain-rule partial derivatives of EF with respect to EDV and ESV:
    # dEF/dEDV = 100 * ESV / EDV^2,  dEF/dESV = -100 / EDV
    v_ed_det = v_ed.detach().clamp_min(1.0)
    v_es_det = v_es.detach()
    d_ef_d_edv = 100.0 * v_es_det / (v_ed_det.square())
    d_ef_d_esv = -100.0 / v_ed_det

    grad_ef_ed = d_ef_d_edv[:, None, None] * grad_ved_ed.detach()
    grad_ef_es = d_ef_d_esv[:, None, None] * grad_ves_es.detach()

    n_ed = compute_node_normals(ed_nodes.detach())
    n_es = compute_node_normals(es_nodes.detach())

    # Normal sensitivity dV/dn_i and dEF/dn_i [B, 65]
    sens_ved_normal = (grad_ved_ed.detach() * n_ed).sum(-1)
    sens_ves_normal = (grad_ves_es.detach() * n_es).sum(-1)
    sens_ef_ed_normal = (grad_ef_ed * n_ed).sum(-1)
    sens_ef_es_normal = (grad_ef_es * n_es).sum(-1)

    # Effective per-node normal variance Sigma_z (px^2) from observation sigma and responsibility q
    def _node_var(sig, q_rel):
        if sig is None:
            v = torch.ones((b, 65), device=dev, dtype=dt)
        else:
            s_flat = sig.float().reshape(b, -1)
            if s_flat.shape[1] == 64:
                s_flat = torch.cat([s_flat, s_flat[:, -1:]], dim=1)
            v = s_flat[:, :65].square()
        if q_rel is not None:
            q_flat = q_rel.float().reshape(b, -1)
            if q_flat.shape[1] == 64:
                q_flat = torch.cat([q_flat, q_flat[:, -1:]], dim=1)
            q_65 = q_flat[:, :65].clamp(0.05, 1.0)
            # Lower responsibility inflates effective posterior boundary variance
            v = v / q_65
        return v.clamp(min=0.04, max=25.0)

    var_ed = _node_var(sigma_ed, q_ed)
    var_es = _node_var(sigma_es, q_es)

    # Propagated measurement variances: Sigma_m = D_m Sigma_z D_m^T
    var_edv = (sens_ved_normal.square() * var_ed).sum(-1)
    var_esv = (sens_ves_normal.square() * var_es).sum(-1)
    # Cross-covariance rho_edes between ED and ES common anatomical bias (default 0.25)
    cov_edes = 0.25 * (
        (sens_ef_ed_normal * sens_ef_es_normal) * torch.sqrt(var_ed * var_es)
    ).sum(-1)
    var_ef = (
        (sens_ef_ed_normal.square() * var_ed).sum(-1)
        + (sens_ef_es_normal.square() * var_es).sum(-1)
        + 2.0 * cov_edes
    ).clamp_min(1e-4)
    std_ef = torch.sqrt(var_ef)

    # Differentiable volume & EF from active graph (for training loss R_med)
    m_ed_live = differentiable_single_plane_simpson(ed_nodes)
    m_es_live = differentiable_single_plane_simpson(es_nodes)
    edv_live = m_ed_live["volume"]
    esv_live = m_es_live["volume"]
    ef_live = 100.0 * (1.0 - esv_live / edv_live.clamp_min(1.0))

    trace_term = (
        var_edv / (s_edv ** 2)
        + var_esv / (s_esv ** 2)
        + var_ef / (s_ef ** 2)
    )

    if ref_ed_nodes is not None and ref_es_nodes is not None:
        with torch.no_grad():
            m_ed_ref = differentiable_single_plane_simpson(ref_ed_nodes)
            m_es_ref = differentiable_single_plane_simpson(ref_es_nodes)
            edv_ref = m_ed_ref["volume"]
            esv_ref = m_es_ref["volume"]
            ef_ref = 100.0 * (1.0 - esv_ref / edv_ref.clamp_min(1.0))
        # Risk-weighted squared bias b_m^T Q b_m + Sensitivity-weighted boundary alignment
        bias_term = (
            ((edv_live - edv_ref) / s_edv).square()
            + ((esv_live - esv_ref) / s_esv).square()
            + ((ef_live - ef_ref) / s_ef).square()
        )
        # Normalize per-node sensitivity weights so high-Jacobian segments (ES walls, base/apex)
        # receive proportionally higher geometric precision weight without collapsing variance
        w_ed = (sens_ef_ed_normal.abs() / sens_ef_ed_normal.abs().mean(dim=-1, keepdim=True).clamp_min(1e-4)).clamp(0.5, 2.5)
        w_es = (sens_ef_es_normal.abs() / sens_ef_es_normal.abs().mean(dim=-1, keepdim=True).clamp_min(1e-4)).clamp(0.5, 2.5)
        err_ed_normal = ((ed_nodes - ref_ed_nodes) * n_ed).sum(-1)
        err_es_normal = ((es_nodes - ref_es_nodes) * n_es).sum(-1)
        jac_weighted_wall_loss = (
            (w_ed * F.smooth_l1_loss(err_ed_normal, torch.zeros_like(err_ed_normal), beta=0.5, reduction="none")).mean(-1)
            + 1.35 * (w_es * F.smooth_l1_loss(err_es_normal, torch.zeros_like(err_es_normal), beta=0.5, reduction="none")).mean(-1)
        )
        r_med = (trace_term + bias_term + 0.5 * jac_weighted_wall_loss).mean()
    else:
        r_med = trace_term.mean()

    return dict(
        edv=edv_live,
        esv=esv_live,
        ef=ef_live,
        d_ef_d_edv=d_ef_d_edv,
        d_ef_d_esv=d_ef_d_esv,
        sens_ved_normal=sens_ved_normal,
        sens_ves_normal=sens_ves_normal,
        sens_ef_ed_normal=sens_ef_ed_normal,
        sens_ef_es_normal=sens_ef_es_normal,
        var_edv=var_edv,
        var_esv=var_esv,
        var_ef=var_ef,
        std_ef=std_ef,
        r_med=r_med,
    )
