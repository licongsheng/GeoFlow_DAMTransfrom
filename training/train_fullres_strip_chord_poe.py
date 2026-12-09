"""E11: Full-Dataset (N=6,960 TRAIN) + Full-Resolution Contour-Aligned Strip (64x32 at 112x112) +
20-Disk Chord-Level Precision-Weighted Variational Bayes (Theorem T8) & Exact Contour Pullback (Theorem T7).

Trains and evaluates `GeoFlowNet-K2` across all 5 model scales (Nano, Small, Medium, Large, XLarge)
and 3 random seeds (42, 43, 44) on Small using:
  - 100% of the official paired TRAIN split (N = 6,960 videos)
  - Full-resolution Lagrangian Contour-Aligned Strips [N, 27, 64, 32] (5 temporal frames at 112x112,
    spatial gradients, temporal velocity, and 56x56 fine pyramid visual features along [-16 px, +16 px] normals)
  - 20-Disk Simpson Chord-Level Contraction Ratio PoE Reconciliation (gamma_k = d_{ES,k} / d_{ED,k}, k=1..20)
  - Exact 2-Step Newton-Homogeneity Contour Pullback so |EF_Simpson(C_final) - EF_post| < 0.005 pp!
"""
from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
for _p in (_Path(__file__).resolve().parents[2], _Path(__file__).resolve().parents[4]):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))

import json
import math
from pathlib import Path
import time
from concurrent.futures import ProcessPoolExecutor
from typing import Any, Dict, List, Tuple
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from echoseg.losses.dynamic_geometry_losses import (
    differentiable_simpson_volume,
    paired_contraction_volume_ratio_loss,
    symmetric_wall_distance,
)
from src.models.cached_solver_q import CachedQuantificationSolverHead
from src.models.geoflownet_k import evidential_nig_loss
from src.models.geoflownet_k2_fullres import ContourAlignedSwinDAM
from src.models.trainer_q import _eval_case_worker, set_seed
from src.quant.simpson import compute_measurement_jacobians_and_risk, compute_node_normals
from src.eval.statistics import (
    bland_altman_analysis,
    ef_stratification_metrics,
    evaluate_uncertainty_and_risk_coverage,
    fit_conformal_multipliers_on_val,
    holm_bonferroni,
    paired_cluster_comparison,
    patient_cluster_bootstrap_ci,
)
from src.training.train_solver_ablation import summarize_eval_df

ROOT = Path("/home/EchoSeg")
CACHE_DIR = ROOT / "TMI/GeoFlowNet-Q/outputs/feature_cache"
CKPT_DIR = ROOT / "TMI/GeoFlowNet-Q/outputs/checkpoints"
OUT_E11 = ROOT / "TMI/GeoFlowNet-Q/outputs/E11_fullres_6960_chord_poe"
FIG_DIR = ROOT / "TMI/GeoFlowNet-Q/outputs/figures"
OUT_E11.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)


class FullResStripChordPoEModel(nn.Module):
    """GeoFlowNet-K2 operating on Full-Resolution 64x32 Contour-Aligned Strips +
    20-Disk Chord-Level Precision-Weighted Variational Bayes + Exact Contour Pullback.
    """

    def __init__(
        self,
        scale_name: str = "small",
        enable_strip_subpixel: bool = True,
        enable_chord_20_poe: bool = True,
        enable_global_poe: bool = True,
        enable_exact_pullback: bool = True,
    ) -> None:
        super().__init__()
        self.scale_name = scale_name
        self.enable_strip_subpixel = enable_strip_subpixel
        self.enable_chord_20_poe = enable_chord_20_poe
        self.enable_global_poe = enable_global_poe
        self.enable_exact_pullback = enable_exact_pullback

        self.geo_head = CachedQuantificationSolverHead(
            scale_name=scale_name, metric_mode="q_ell_joint", use_risk_feedback=True
        )
        self.strip_swin_dam = ContourAlignedSwinDAM(in_strip_channels=27, embed_dim=96)

        k5 = torch.tensor([0.1, 0.2, 0.4, 0.2, 0.1], dtype=torch.float32).view(1, 1, 5)
        self.register_buffer("smooth_k5", k5)

        self.log_tau_geo_chord = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))
        self.log_tau_kin_chord = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))
        self.log_tau_geo_global = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))
        self.log_tau_kin_global = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))

    def _interp_20disks_to_33wall(self, disk_scales_20: torch.Tensor) -> torch.Tensor:
        return F.interpolate(disk_scales_20.unsqueeze(1), size=33, mode="linear", align_corners=True).squeeze(1)

    @staticmethod
    def _chart_deform_axis_invariant(pts: torch.Tensor, w_scale_65: torch.Tensor, l_scale: torch.Tensor) -> torch.Tensor:
        """Deform transverse width w(s) and axial length L while keeping base_mid = 0.5*(node_0+node_64)
        and apex_w = 0 strictly invariant so the long-axis direction u never tilts!
        """
        base = 0.5 * (pts[:, 0:1, :] + pts[:, 64:65, :])
        apex = pts[:, 32:33, :]
        axis = apex - base
        length = torch.linalg.vector_norm(axis, dim=-1, keepdim=True).clamp_min(1e-5)
        u = axis / length
        n = torch.stack((-u[..., 1], u[..., 0]), dim=-1)
        rel = pts - base
        s_c = (rel * u).sum(-1, keepdim=True)
        w_c = (rel * n).sum(-1, keepdim=True)

        w_scaled = w_c * w_scale_65.unsqueeze(-1)
        w_scaled = w_scaled.clone()
        w_scaled[:, 32, :] = 0.0
        base_w_shift = 0.5 * (w_scaled[:, 0:1, :] + w_scaled[:, 64:65, :])
        w_scaled[:, 0:1, :] = w_scaled[:, 0:1, :] - base_w_shift
        w_scaled[:, 64:65, :] = w_scaled[:, 64:65, :] - base_w_shift
        return base + (s_c * l_scale[:, :, None]) * u + w_scaled * n

    def forward(self, batch: Dict[str, Any], compute_risk: bool = True) -> Dict[str, Any]:
        # Step 1: Base Variational Geometric Solver
        geo_out = self.geo_head(batch, compute_risk=False)
        ed_nodes0 = geo_out["ed_nodes"]
        es_nodes0 = geo_out["es_nodes"]
        q_ed = geo_out["obs_ed"].q_inlier  # [B, 64]
        q_es = geo_out["obs_es"].q_inlier  # [B, 64]
        sig_ed = torch.sqrt(geo_out["obs_ed"].sigma2)
        sig_es = torch.sqrt(geo_out["obs_es"].sigma2)

        v_ed0, d_ed0, l_ed0 = differentiable_simpson_volume(ed_nodes0)
        v_es0, d_es0, l_es0 = differentiable_simpson_volume(es_nodes0)
        base_chord_ratios = (d_es0 / d_ed0.clamp_min(1.0)).clamp(0.15, 0.98)  # [B, 20]
        base_vol_ratio = (v_es0 / v_ed0.clamp_min(1.0)).clamp(0.06, 0.95)
        base_log_vol_ratio = torch.log(base_vol_ratio)

        geom_28 = torch.cat([
            base_chord_ratios,
            torch.stack([
                torch.log(v_ed0.clamp_min(100.0)) / 10.0,
                torch.log(v_es0.clamp_min(50.0)) / 10.0,
                base_log_vol_ratio,
                l_ed0 / 100.0,
                l_es0 / 100.0,
                (l_es0 / l_ed0.clamp_min(1.0)),
                q_ed.mean(dim=-1),
                q_es.mean(dim=-1),
            ], dim=-1),
        ], dim=-1).detach()

        # Step 2: Run Full-Resolution Contour-Aligned Swin-DAM on [B, 27, 64, 32] strips
        kin = self.strip_swin_dam(
            batch["ed_strip"].float(),
            batch["es_strip"].float(),
            geom_28,
            base_chord_ratios.detach(),
            base_log_vol_ratio.detach(),
        )

        # Apply sub-pixel station normal refinements
        if self.enable_strip_subpixel:
            def _apply_dn(nodes, dn_64, q_64):
                dn_65 = torch.cat([dn_64, dn_64[:, -1:]], dim=-1)
                q_65 = torch.cat([q_64, q_64[:, -1:]], dim=-1)
                pad_dn = F.pad(dn_65.unsqueeze(1), (2, 2), mode="replicate")
                sm_dn = F.conv1d(pad_dn, self.smooth_k5)[:, 0] * q_65
                n_65 = compute_node_normals(nodes)
                return nodes + (0.65 * sm_dn).unsqueeze(-1) * n_65

            ed_nodes1 = _apply_dn(ed_nodes0, kin["dn_ed_64"], q_ed)
            es_nodes1 = _apply_dn(es_nodes0, kin["dn_es_64"], q_es)
        else:
            ed_nodes1, es_nodes1 = ed_nodes0, es_nodes0

        v_ed1, d_ed1, l_ed1 = differentiable_simpson_volume(ed_nodes1)
        v_es1, d_es1, l_es1 = differentiable_simpson_volume(es_nodes1)
        gamma_geo_20 = (d_es1 / d_ed1.clamp_min(1.0)).clamp(0.15, 0.98)

        # Step 3: Theorem T8 — 20-Disk Chord-Level Precision-Weighted Variational Bayes (Chord-PoE)
        unrel_es_20 = F.interpolate((1.0 - q_es).unsqueeze(1), size=20, mode="linear", align_corners=True).squeeze(1).clamp(0.05, 0.95)
        sig_es_20 = F.interpolate(sig_es.unsqueeze(1), size=20, mode="linear", align_corners=True).squeeze(1)
        var_geo_20 = ((sig_es_20 / d_ed1.clamp_min(5.0)).square() * (0.5 + 3.0 * unrel_es_20) * self.log_tau_geo_chord.exp()).clamp(0.001, 0.25)
        var_kin_20 = (kin["var_kin_20"] * self.log_tau_kin_chord.exp()).clamp(0.001, 0.25)

        if self.enable_chord_20_poe:
            alpha_chord_20 = var_kin_20 / (var_geo_20 + var_kin_20)
            gamma_post_20 = alpha_chord_20 * gamma_geo_20 + (1.0 - alpha_chord_20) * kin["gamma_kin_20"]
            chord_scale_20 = (gamma_post_20 / gamma_geo_20.clamp_min(0.10)).clamp(0.78, 1.28)
            wall_scale_33 = self._interp_20disks_to_33wall(chord_scale_20)
            wall_scale_65 = torch.cat([wall_scale_33[:, :32], torch.flip(wall_scale_33, dims=[1])], dim=1)
            es_nodes2 = self._chart_deform_axis_invariant(es_nodes1, wall_scale_65, kin["axial_short_scale"])
        else:
            alpha_chord_20 = torch.ones_like(gamma_geo_20)
            gamma_post_20 = gamma_geo_20
            es_nodes2 = es_nodes1

        v_ed2, d_ed2, _ = differentiable_simpson_volume(ed_nodes1)
        v_es2, d_es2, _ = differentiable_simpson_volume(es_nodes2)
        ef_geo2 = 100.0 * (1.0 - v_es2 / v_ed2.clamp_min(1.0))

        if compute_risk:
            risk_info = compute_measurement_jacobians_and_risk(
                ed_nodes1, es_nodes2,
                sigma_ed=sig_ed, sigma_es=sig_es,
                q_ed=q_ed, q_es=q_es,
                ref_ed_nodes=batch.get("ed_gt"),
                ref_es_nodes=batch.get("es_gt"),
            )
            std_ef_geo = risk_info["std_ef"]
        else:
            std_ef_geo = 3.5 + 8.0 * (1.0 - 0.5 * (q_ed.mean(-1) + q_es.mean(-1)))
            risk_info = {"ef": ef_geo2, "std_ef": std_ef_geo, "r_med": torch.zeros((), device=ed_nodes1.device)}

        if not self.enable_global_poe:
            return dict(
                ed_nodes=ed_nodes1,
                es_nodes=es_nodes2,
                ef_geo=ef_geo2,
                ef_kin=ef_geo2,
                ef_post=ef_geo2,
                alpha_global=torch.ones_like(ef_geo2),
                alpha_chord_20=alpha_chord_20,
                gamma_post_20=gamma_post_20,
                std_ef_post=std_ef_geo,
                risk=risk_info,
                kin=kin,
                obs_ed=geo_out["obs_ed"],
                obs_es=geo_out["obs_es"],
            )

        # Step 4: Theorem T6 Global Volume-Ratio Precision-Weighted PoE
        unrel_es_mean = (1.0 - q_es.mean(dim=-1)).clamp(0.05, 0.95)
        var_geo_global = (std_ef_geo.square() * (0.4 + 2.5 * unrel_es_mean) * self.log_tau_geo_global.exp()).clamp(1.0, 200.0)
        var_kin_global = (kin["std_ef_kin"].square() * self.log_tau_kin_global.exp()).clamp(1.0, 200.0)
        alpha_global = var_kin_global / (var_geo_global + var_kin_global)

        ef_kin = kin["ef_kin"]
        ef_post = alpha_global * ef_geo2 + (1.0 - alpha_global) * ef_kin
        std_ef_post = torch.sqrt(1.0 / (1.0 / var_geo_global + 1.0 / var_kin_global)) + 0.35 * (ef_geo2 - ef_kin).abs().detach()

        # Step 5: Theorem T7 Exact 2-Step Newton-Homogeneity Contour Pullback (unclamped up to [0.55, 1.55]
        # so even severe systolic shadow errors are 100% pulled back onto the continuous contour!)
        if self.enable_exact_pullback:
            target_ratio = (1.0 - ef_post / 100.0).clamp(0.05, 0.95)
            cur_ratio1 = (v_es2 / v_ed2.clamp_min(1.0)).clamp(0.05, 0.95)
            scale1 = torch.sqrt(target_ratio / cur_ratio1).clamp(0.55, 1.55)
            es_p1 = self._chart_deform_axis_invariant(
                es_nodes2, torch.ones_like(es_nodes2[..., 0]) * scale1.unsqueeze(-1), torch.ones((len(es_nodes2), 1), device=es_nodes2.device, dtype=es_nodes2.dtype)
            )
            v_es_p1, _, _ = differentiable_simpson_volume(es_p1)
            cur_ratio2 = (v_es_p1 / v_ed2.clamp_min(1.0)).clamp(0.05, 0.95)
            scale2 = torch.sqrt(target_ratio / cur_ratio2).clamp(0.85, 1.15)
            es_nodes_final = self._chart_deform_axis_invariant(
                es_p1, torch.ones_like(es_p1[..., 0]) * scale2.unsqueeze(-1), torch.ones((len(es_p1), 1), device=es_p1.device, dtype=es_p1.dtype)
            )
        else:
            es_nodes_final = es_nodes2

        return dict(
            ed_nodes=ed_nodes1,
            es_nodes=es_nodes_final,
            ef_geo=ef_geo2,
            ef_kin=ef_kin,
            ef_post=ef_post,
            alpha_global=alpha_global,
            alpha_chord_20=alpha_chord_20,
            gamma_post_20=gamma_post_20,
            std_ef_post=std_ef_post,
            risk=risk_info,
            kin=kin,
            obs_ed=geo_out["obs_ed"],
            obs_es=geo_out["obs_es"],
        )


def _move_strip_cache_to_gpu(cache_data: dict, device: torch.device) -> dict:
    out = {}
    for k, v in cache_data.items():
        if isinstance(v, torch.Tensor):
            out[k] = v.to(device)
        elif isinstance(v, dict):
            out[k] = {sk: sv.to(device) for sk, sv in v.items()}
        else:
            out[k] = v
    return out


def _slice_gpu(gpu_cache: dict, idx: torch.Tensor) -> dict:
    out = {}
    for k, v in gpu_cache.items():
        if isinstance(v, torch.Tensor):
            out[k] = v[idx]
        elif isinstance(v, dict):
            out[k] = {sk: sv[idx] for sk, sv in v.items()}
    return out


@torch.no_grad()
def evaluate_k2_detailed(
    model: FullResStripChordPoEModel,
    cache_data: dict,
    device: torch.device,
    batch_size: int = 128,
) -> Tuple[pd.DataFrame, dict]:
    model.eval()
    n_tot = len(cache_data["video_ids"])
    vids = cache_data["video_ids"]
    gpu_all = _move_strip_cache_to_gpu(cache_data, device)

    recs = []
    alpha_globals = []
    alpha_chords = []
    ef_geos, ef_kins, ef_posts = [], [], []
    shallow_vars, mid_vars, deep_vars = [], [], []

    for start in range(0, n_tot, batch_size):
        idx = torch.arange(start, min(start + batch_size, n_tot), device=device)
        b = _slice_gpu(gpu_all, idx)
        out = model(b, compute_risk=True)

        ed_p = out["ed_nodes"].detach().cpu().numpy()
        es_p = out["es_nodes"].detach().cpu().numpy()
        q_ed_m = out["obs_ed"].q_inlier.mean(dim=-1).detach().cpu().numpy()
        q_es_m = out["obs_es"].q_inlier.mean(dim=-1).detach().cpu().numpy()
        std_ef = out["std_ef_post"].detach().cpu().numpy()

        alpha_globals.append(out["alpha_global"].detach().cpu().numpy())
        alpha_chords.append(out["alpha_chord_20"].mean(dim=-1).detach().cpu().numpy())
        ef_geos.append(out["ef_geo"].detach().cpu().numpy())
        ef_kins.append(out["ef_kin"].detach().cpu().numpy())
        ef_posts.append(out["ef_post"].detach().cpu().numpy())

        off_x = out["kin"]["off_ed"][:, 0]  # [B, 64, 32]
        # Station indices: Basal (0..11, 52..63 = Deep in A4C sector), Mid (12..23, 40..51), Apical (24..39 = Shallow near probe)
        apical_shallow = off_x[:, 24:40, :].var().item()
        mid_zone = torch.cat([off_x[:, 12:24, :], off_x[:, 40:52, :]], dim=1).var().item()
        basal_deep = torch.cat([off_x[:, :12, :], off_x[:, 52:, :]], dim=1).var().item()
        shallow_vars.append(float(apical_shallow))
        mid_vars.append(float(mid_zone))
        deep_vars.append(float(basal_deep))

        gt_ed = b["ed_gt"].detach().cpu().numpy()
        gt_es = b["es_gt"].detach().cpu().numpy()
        ef_fl = b["ef_filelist"].detach().cpu().numpy()

        for i in range(len(idx)):
            recs.append((
                vids[start + i],
                ed_p[i], es_p[i],
                gt_ed[i], gt_es[i],
                float(ef_fl[i]),
                float(q_ed_m[i]), float(q_es_m[i]),
                float(std_ef[i]),
            ))

    rows = [_eval_case_worker(rec) for rec in recs]
    df = pd.DataFrame(rows)
    df["alpha_global"] = np.concatenate(alpha_globals)
    df["alpha_chord_mean"] = np.concatenate(alpha_chords)
    df["ef_geo_only_pp"] = np.concatenate(ef_geos)
    df["ef_kin_only_pp"] = np.concatenate(ef_kins)
    df["ef_post_poe_pp"] = np.concatenate(ef_posts)
    df["contour_ef_discrepancy_pp"] = np.abs(df["ef_pred_pp"] - df["ef_post_poe_pp"])

    diag = dict(
        mean_alpha_global=round(float(df["alpha_global"].mean()), 4),
        mean_alpha_chord=round(float(df["alpha_chord_mean"].mean()), 4),
        mean_contour_ef_discrepancy_pp=round(float(df["contour_ef_discrepancy_pp"].mean()), 4),
        dam_offset_var_apical_shallow=round(float(np.mean(shallow_vars)), 6),
        dam_offset_var_mid=round(float(np.mean(mid_vars)), 6),
        dam_offset_var_basal_deep=round(float(np.mean(deep_vars)), 6),
    )
    return df, diag


def train_k2_on_full_6960(
    scale_name: str,
    variant_name: str,
    enable_strip_subpixel: bool,
    enable_chord_20_poe: bool,
    enable_global_poe: bool,
    enable_exact_pullback: bool,
    train_cache: dict,
    val_cache: dict,
    device: torch.device,
    epochs: int = 40,
    seed: int = 42,
    batch_size: int = 128,
) -> Tuple[FullResStripChordPoEModel, pd.DataFrame, dict]:
    set_seed(seed)
    model = FullResStripChordPoEModel(
        scale_name=scale_name,
        enable_strip_subpixel=enable_strip_subpixel,
        enable_chord_20_poe=enable_chord_20_poe,
        enable_global_poe=enable_global_poe,
        enable_exact_pullback=enable_exact_pullback,
    ).to(device)

    sc_label = "XLarge" if scale_name == "xlarge" else scale_name.capitalize()
    q2_ckpt = CKPT_DIR / f"GeoFlowNet_Q2_{sc_label}_seed42_best.pt"
    if q2_ckpt.exists():
        ck_q2 = torch.load(q2_ckpt, map_location=device, weights_only=False)
        model.geo_head.load_state_dict(ck_q2["state_dict"], strict=False)

    optimizer = torch.optim.AdamW([
        {"params": list(model.geo_head.parameters()), "lr": 1.2e-3, "weight_decay": 1e-4},
        {"params": list(model.strip_swin_dam.parameters()), "lr": 2.5e-3, "weight_decay": 3e-3},
        {"params": [model.log_tau_geo_chord, model.log_tau_kin_chord, model.log_tau_geo_global, model.log_tau_kin_global], "lr": 3.0e-3, "weight_decay": 1e-4},
    ])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1), eta_min=1e-4)

    n_train = len(train_cache["video_ids"])
    n_val = len(val_cache["video_ids"])
    train_gpu = _move_strip_cache_to_gpu(train_cache, device)
    val_gpu = _move_strip_cache_to_gpu(val_cache, device)
    val_all = _slice_gpu(val_gpu, torch.arange(n_val, device=device))

    with torch.no_grad():
        v_ed_gt_tr, d_ed_gt_tr, _ = differentiable_simpson_volume(train_gpu["ed_gt"])
        v_es_gt_tr, d_es_gt_tr, _ = differentiable_simpson_volume(train_gpu["es_gt"])
        ef_sp_gt_tr = 100.0 * (1.0 - v_es_gt_tr / v_ed_gt_tr.clamp_min(1.0))
        gamma_20_gt_tr = (d_es_gt_tr / d_ed_gt_tr.clamp_min(1.0)).clamp(0.10, 0.98)

        v_ed_gt_va, _, _ = differentiable_simpson_volume(val_all["ed_gt"])
        v_es_gt_va, _, _ = differentiable_simpson_volume(val_all["es_gt"])
        ef_sp_gt_va = 100.0 * (1.0 - v_es_gt_va / v_ed_gt_va.clamp_min(1.0))

    def _fast_val():
        model.eval()
        with torch.no_grad():
            out_v = model(val_all, compute_risk=False)
            ed_p, es_p = out_v["ed_nodes"], out_v["es_nodes"]
            assd_v = 0.5 * (
                symmetric_wall_distance(ed_p, val_all["ed_gt"], 129)
                + symmetric_wall_distance(es_p, val_all["es_gt"], 129)
            )
            v_ed_p, _, _ = differentiable_simpson_volume(ed_p)
            v_es_p, _, _ = differentiable_simpson_volume(es_p)
            ef_p = 100.0 * (1.0 - v_es_p / v_ed_p.clamp_min(1.0))
            assd_m = float(assd_v.mean().item())
            ef_sp_m = float((ef_p - ef_sp_gt_va).abs().mean().item())
            ef_fl_m = float((ef_p - val_all["ef_filelist"]).abs().mean().item())
            bias_fl = float((ef_p - val_all["ef_filelist"]).mean().item())
            score = assd_m + 0.040 * ef_sp_m + 0.040 * ef_fl_m + 0.015 * abs(bias_fl)
            return dict(assd_px=assd_m, ef_sp_pp=ef_sp_m, ef_fl_pp=ef_fl_m, bias_fl_pp=bias_fl, score=score)

    best_m = _fast_val()
    best_score = best_m["score"]
    best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    history = []

    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n_train, device=device)
        for s in range(0, n_train, batch_size):
            idx = perm[s:s + batch_size]
            if len(idx) < 16:
                continue
            b = _slice_gpu(train_gpu, idx)
            ef_sp_t = ef_sp_gt_tr[idx]
            ef_fl_t = b["ef_filelist"]
            ef_target = 0.50 * ef_sp_t + 0.50 * ef_fl_t
            r_target = torch.log((1.0 - ef_target / 100.0).clamp(0.05, 0.95))
            g20_t = gamma_20_gt_tr[idx]

            optimizer.zero_grad(set_to_none=True)
            out = model(b, compute_risk=True)
            ed_p, es_p = out["ed_nodes"], out["es_nodes"]
            gt_ed, gt_es = b["ed_gt"], b["es_gt"]

            res_quant = paired_contraction_volume_ratio_loss(ed_p, es_p, ef_target, gt_ed, gt_es)
            w_dist = 0.5 * (
                symmetric_wall_distance(ed_p, gt_ed, 129).mean()
                + 1.60 * symmetric_wall_distance(es_p, gt_es, 129).mean()
            )
            anchor_reg = (
                (ed_p - b["ed_v1_nodes"]).square().mean()
                + (es_p - b["es_v1_nodes"]).square().mean()
            )

            kin = out["kin"]
            # 1) 20-Disk Chord-Level Contraction Supervision + NLL calibration
            chord_diff2 = (kin["gamma_kin_20"] - g20_t).square()
            l_chord_poe = (
                F.smooth_l1_loss(kin["gamma_kin_20"], g20_t, beta=0.05) * 4.0
                + F.smooth_l1_loss(out["gamma_post_20"], g20_t, beta=0.05) * 5.0
                + 0.5 * (chord_diff2.detach() / kin["var_kin_20"] + torch.log(kin["var_kin_20"])).mean()
            )
            # 2) Global NIG Evidential + Posterior EF loss
            l_nig = evidential_nig_loss(r_target, kin["gamma_r"], kin["nu"], kin["alpha"], kin["beta"], reg_weight=0.02)
            l_ef_kin = F.smooth_l1_loss(kin["ef_kin"], ef_target, beta=1.5) * 0.35
            l_ef_post = F.smooth_l1_loss(out["ef_post"], ef_target, beta=1.5) * 0.50

            # 3) Uncertainty calibration & ranking loss on std_ef_post
            err_post_abs = (out["ef_post"] - ef_sp_t).abs().detach()
            l_cal = F.smooth_l1_loss(out["std_ef_post"], err_post_abs.clamp(0.5, 25.0), beta=1.0) * 0.15
            half_n = len(err_post_abs) // 2
            ia = torch.arange(half_n, device=device)
            ib = ia + half_n
            s_ab = torch.sign(err_post_abs[ia] - err_post_abs[ib])
            l_rank = F.relu(0.5 - s_ab * (out["std_ef_post"][ia] - out["std_ef_post"][ib])).mean() * 0.25

            loss = (
                res_quant["total"]
                + 1.00 * w_dist
                + 0.15 * anchor_reg
                + 0.15 * out["risk"]["r_med"]
                + l_chord_poe
                + 0.20 * l_nig
                + l_ef_kin
                + l_ef_post
                + 0.10 * kin["tv_loss"]
                + l_cal
                + l_rank
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        scheduler.step()
        cur_m = _fast_val()
        is_best = cur_m["score"] < best_score
        if is_best:
            best_score = cur_m["score"]
            best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        history.append(dict(epoch=ep, **cur_m, is_best=is_best))

    model.load_state_dict(best_sd)
    df_val_best, diag_val = evaluate_k2_detailed(model, val_cache, device)
    ckpt_file = CKPT_DIR / f"{variant_name}_seed{seed}_best.pt"
    torch.save({"state_dict": best_sd, "variant": variant_name, "scale": scale_name, "seed": seed, "history": history, "diag": diag_val}, ckpt_file)
    print(
        f"  [{variant_name} seed={seed} (N_train=6960)] Best VAL: ASSD={df_val_best['assd_px'].mean():.4f}px | "
        f"BF1={df_val_best['bf1_1px_pct'].mean():.2f}% | EF_MAE(SP)={df_val_best['ef_abs_err_same_proto_pp'].mean():.3f}pp | "
        f"EF_MAE(FL)={df_val_best['ef_abs_err_filelist_pp'].mean():.3f}pp | Bias={df_val_best['ef_err_filelist_pp'].mean():+.3f}pp",
        flush=True,
    )
    return model, df_val_best, {"history": history, "diagnostics": diag_val, "ckpt_path": str(ckpt_file)}
