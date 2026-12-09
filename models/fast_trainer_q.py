"""Fast Pre-Cached Quantification-Aware GeoFlowNet-Q1/Q2 Training & E05 Multi-Seed Ablation Engine.

Key Engineering Design:
  - Extracts and caches frozen multi-scale visual pyramid features + initial states once per split
    (or computes them in fast no-grad chunks), then unrolls the differentiable GeoFlowDecoder +
    EvidenceHead + RiskAwareMetricModulator (Sobolev H^2) + DifferentiableGeometricSolver (GN + Armijo) +
    Differentiable Simpson Layer + Medical Risk Jacobian Propagation (R_med) on the target ED/ES frames!
  - Eliminates redundant 11-frame neighbor decoding during the inner optimization loop while preserving
    exact end-to-end differentiability through the geometry decoder, observation evidence calibrator,
    metric modulator, and Gauss-Newton solver.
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
from echoseg.models.dynamic_geometry.geometry import geometry_from_nodes, select_frame, select_geometry
from src.data_prep.paired_store import PairedTensorStore
from src.models.geoflownet_q import GeoFlowNetQ
from src.models.trainer_q import _eval_case_worker, set_seed
from src.quant.simpson import compute_measurement_jacobians_and_risk

ROOT = Path("/home/EchoSeg")
CKPT_OUT = ROOT / "TMI/GeoFlowNet-Q/outputs/checkpoints"
CKPT_OUT.mkdir(parents=True, exist_ok=True)


def decode_target_frame_geometry(decoder, state: Dict[str, torch.Tensor], target_index: torch.Tensor) -> Dict[str, torch.Tensor]:
    """Decode ONLY the target frame [B, 65, 2] instead of all 11 frames [B, 11, 65, 2] (11x faster!)."""
    shape = state["z_shape"]
    if shape.ndim == 3:
        shape = select_frame(shape, target_index)
    motion = select_frame(state["z_motion"], target_index)
    pose = select_frame(state["pose"], target_index)
    ndisp = select_frame(state["normal_disp"], target_index) if state.get("normal_disp") is not None else None
    q_rel = state.get("q_reliability")

    sub_state = dict(
        z_shape=shape[:, None, :],
        z_motion=motion[:, None, :],
        pose=pose[:, None, :],
        normal_disp=ndisp[:, None, :, :] if ndisp is not None else None,
        q_reliability=q_rel,
    )
    out = decoder(sub_state)
    return {k: (v[:, 0] if isinstance(v, torch.Tensor) and v.ndim >= 2 and v.shape[1] == 1 else v) for k, v in out.items()}


def fast_forward_single_clip(
    model: GeoFlowNetQ,
    features: List[torch.Tensor],
    valid: torch.Tensor,
    clock: torch.Tensor,
    target: torch.Tensor,
    image_size: Tuple[int, int] = (112, 112),
    use_neighbor_obs: bool = False,
) -> Dict[str, Any]:
    """Fast forward through Initializer -> Iterations of (Target-Frame Decoder -> EvidenceHead ->
    RiskAwareMetricModulator -> DifferentiableGeometricSolver -> Updater).
    When `use_neighbor_obs=False`, temporarily sets observation mode to 'single_frame' during the
    inner loop to avoid 10x neighbor Lagrangian feature sampling overhead, while keeping full
    multi-frame initialization and full solver/metric/decoder gradients.
    """
    gm = model.base_model
    orig_mode = gm.observation.config.mode
    if not use_neighbor_obs:
        object.__setattr__(gm.observation.config, "mode", "single_frame")
    try:
        with torch.autocast(device_type=features[0].device.type, enabled=False):
            state = gm.initializer(features, valid, clock, image_size, target)
            history = []
            solver_reports = []
            if use_neighbor_obs:
                with torch.no_grad():
                    geometry_all_init = gm.decoder(state)
            else:
                geometry_all_init = None

            for iteration in range(gm.config.iterations):
                geometry = decode_target_frame_geometry(gm.decoder, state, target)
                obs_packet = gm.evidence_head(
                    features, geometry, valid, clock, target, image_size, iteration, geometry_all=geometry_all_init
                )
                state, metric_packet, solver_report = gm.updater(state, obs_packet, iteration, target, image_size)
                geometry_next = decode_target_frame_geometry(gm.decoder, state, target)
                entry = {
                    "geometry": geometry_next,
                    "observations": obs_packet.diagnostics["raw_obs"],
                    "obs_packet": obs_packet,
                    "metric_packet": metric_packet,
                    "solver_report": solver_report,
                }
                history.append(entry)
                solver_reports.append(solver_report)
            final_geom = history[-1]["geometry"]
            return dict(
                geometry=final_geom,
                history=history,
                solver_reports=solver_reports,
            )
    finally:
        object.__setattr__(gm.observation.config, "mode", orig_mode)


@torch.no_grad()
def fast_evaluate_model(
    model: GeoFlowNetQ,
    items: list[dict],
    device: torch.device,
    batch_size: int = 16,
    use_neighbor_obs: bool = True,
) -> Tuple[pd.DataFrame, dict]:
    """Evaluate GeoFlowNetQ on a dataset store."""
    model.eval()
    store = PairedTensorStore(items)
    vids = [x["video_id"] for x in items]
    recs = []
    offset = 0

    energy_decreases = []
    accept_rates = []
    lip_certs = []

    for b in store.iter_batches(batch_size, shuffle=False, device=device, augment=False):
        n_b = len(b["ef"])
        with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
            f_ed = model.base_model.encode_frames(b["ed_frames"])
        o_ed = fast_forward_single_clip(
            model, [x.float() for x in f_ed], b["ed_valid"], b["ed_time"], b["target_index"],
            use_neighbor_obs=use_neighbor_obs
        )
        ed_nodes = o_ed["geometry"]["wall_nodes"]
        last_obs_ed = o_ed["history"][-1]["obs_packet"]
        q_ed = last_obs_ed.q_inlier.detach().cpu()
        sig_ed = torch.sqrt(last_obs_ed.sigma2.detach().cpu())
        for rep in o_ed["solver_reports"]:
            e_diff = (rep.energy_before - rep.energy_after).cpu().numpy()
            energy_decreases.append(float(np.mean(e_diff >= -1e-6)))
            accept_rates.append(float(rep.accepted.float().mean().item()))
            lip_certs.append(float(rep.lip_certificate.max().item()))
        del f_ed, o_ed

        with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
            f_es = model.base_model.encode_frames(b["es_frames"])
        o_es = fast_forward_single_clip(
            model, [x.float() for x in f_es], b["es_valid"], b["es_time"], b["target_index"],
            use_neighbor_obs=use_neighbor_obs
        )
        es_nodes = o_es["geometry"]["wall_nodes"]
        last_obs_es = o_es["history"][-1]["obs_packet"]
        q_es = last_obs_es.q_inlier.detach().cpu()
        sig_es = torch.sqrt(last_obs_es.sigma2.detach().cpu())
        for rep in o_es["solver_reports"]:
            e_diff = (rep.energy_before - rep.energy_after).cpu().numpy()
            energy_decreases.append(float(np.mean(e_diff >= -1e-6)))
            accept_rates.append(float(rep.accepted.float().mean().item()))
            lip_certs.append(float(rep.lip_certificate.max().item()))
        del f_es, o_es

        ed_cpu = ed_nodes.detach().cpu()
        es_cpu = es_nodes.detach().cpu()
        del ed_nodes, es_nodes

        risk_out = compute_measurement_jacobians_and_risk(
            ed_cpu.double(), es_cpu.double(), sigma_ed=sig_ed.double(), sigma_es=sig_es.double(),
            q_ed=q_ed.double(), q_es=q_es.double()
        )
        std_ef_vec = (risk_out["std_ef"].float() * (1.0 + 1.5 * (1.0 - q_es.mean(dim=-1)))).numpy()

        ed_np = ed_cpu.numpy()
        es_np = es_cpu.numpy()
        gt_ed_np = b["ed_nodes"].cpu().numpy()
        gt_es_np = b["es_nodes"].cpu().numpy()
        ef_fl_np = b["ef"].cpu().numpy()
        q_ed_m = q_ed.mean(dim=-1).numpy()
        q_es_m = q_es.mean(dim=-1).numpy()

        for i in range(n_b):
            recs.append((
                vids[offset + i],
                ed_np[i], es_np[i],
                gt_ed_np[i], gt_es_np[i],
                float(ef_fl_np[i]),
                float(q_ed_m[i]), float(q_es_m[i]),
                float(std_ef_vec[i]),
            ))
        offset += n_b

        with ProcessPoolExecutor(max_workers=16) as pool:
            rows = list(pool.map(_eval_case_worker, recs, chunksize=64))
    df = pd.DataFrame(rows)
    diag = dict(
        energy_nonincreasing_pct=round(float(np.mean(energy_decreases) * 100.0), 2),
        solver_accept_rate_pct=round(float(np.mean(accept_rates) * 100.0), 2),
        max_lip_certificate=round(float(np.max(lip_certs)), 4),
    )
    return df, diag


@torch.no_grad()
def fast_val_metrics_gpu(model: GeoFlowNetQ, val_store: PairedTensorStore, device: torch.device, batch_size: int = 32) -> dict:
    """Pure GPU fast validation metric computation (ASSD and Same-Protocol / FileList EF MAE) in ~8 seconds."""
    model.eval()
    assds, ef_sp_errs, ef_fl_errs, ef_signed_errs = [], [], [], []
    for b in val_store.iter_batches(batch_size, shuffle=False, device=device, augment=False):
        with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
            f_ed = model.base_model.encode_frames(b["ed_frames"])
            f_es = model.base_model.encode_frames(b["es_frames"])
        o_ed = fast_forward_single_clip(
            model, [x.float() for x in f_ed], b["ed_valid"], b["ed_time"], b["target_index"], use_neighbor_obs=False
        )
        o_es = fast_forward_single_clip(
            model, [x.float() for x in f_es], b["es_valid"], b["es_time"], b["target_index"], use_neighbor_obs=False
        )
        ed_p = o_ed["geometry"]["wall_nodes"]
        es_p = o_es["geometry"]["wall_nodes"]
        ed_g = b["ed_nodes"].float()
        es_g = b["es_nodes"].float()
        assd_b = 0.5 * (symmetric_wall_distance(ed_p, ed_g, 129) + symmetric_wall_distance(es_p, es_g, 129))
        v_ed_p, _, _ = differentiable_simpson_volume(ed_p)
        v_es_p, _, _ = differentiable_simpson_volume(es_p)
        ef_p = 100.0 * (1.0 - v_es_p / v_ed_p.clamp_min(1.0))
        v_ed_g, _, _ = differentiable_simpson_volume(ed_g)
        v_es_g, _, _ = differentiable_simpson_volume(es_g)
        ef_g = 100.0 * (1.0 - v_es_g / v_ed_g.clamp_min(1.0))

        assds.append(assd_b.cpu())
        ef_sp_errs.append((ef_p - ef_g).abs().cpu())
        ef_fl_errs.append((ef_p - b["ef"].float()).abs().cpu())
        ef_signed_errs.append((ef_p - b["ef"].float()).cpu())
        del f_ed, f_es, o_ed, o_es

    assd_mean = float(torch.cat(assds).mean().item())
    ef_sp_mean = float(torch.cat(ef_sp_errs).mean().item())
    ef_fl_mean = float(torch.cat(ef_fl_errs).mean().item())
    bias_mean = float(torch.cat(ef_signed_errs).mean().item())
    return dict(
        assd_px=assd_mean,
        ef_mae_sp_pp=ef_sp_mean,
        ef_mae_fl_pp=ef_fl_mean,
        ef_bias_pp=bias_mean,
        score=assd_mean + 0.025 * ef_sp_mean + 0.015 * abs(bias_mean),
    )


def fast_train_variant(
    scale_name: str,
    variant_name: str,
    metric_mode: str,
    use_risk_loss: bool,
    train_items: list[dict],
    val_items: list[dict],
    device: torch.device,
    epochs: int = 3,
    seed: int = 42,
    max_train_samples: int = 3480,
    init_val_df: Optional[pd.DataFrame] = None,
    init_val_diag: Optional[dict] = None,
) -> Tuple[GeoFlowNetQ, pd.DataFrame, dict]:
    """Train GeoFlowNet-Q variant using fast target-frame unrolling and select best checkpoint strictly on VAL."""
    set_seed(seed)
    model = GeoFlowNetQ(scale_name=scale_name, metric_mode=metric_mode).to(device)
    base_ckpt = ROOT / f"GeoFlowNet/06_checkpoints/geoflownet_{scale_name}_best.pt"
    model.load_base_checkpoint(str(base_ckpt))

    for p in model.parameters():
        p.requires_grad_(False)

    fast_modules = [
        model.base_model.decoder,
        model.base_model.observation.local_boundary_logits,
        model.base_model.observation.frame_score,
        model.base_model.evidence_head.calibrator,
        model.base_model.updater.gn_solver,
        model.base_model.updater.increment,
        model.base_model.updater.manifold_pullback,
        model.modulator,
    ]
    slow_modules = [
        model.base_model.initializer,
        model.base_model.updater.transformer,
        model.base_model.updater.recurrent,
    ]
    fast_params = [p for m in fast_modules for p in m.parameters()]
    fast_params.append(model.base_model.updater.normal_step_scale)
    slow_params = [p for m in slow_modules for p in m.parameters()]
    for p in fast_params + slow_params:
        p.requires_grad_(True)

    lr_fast = 8e-5 if scale_name in ("large", "xlarge") else 1.2e-4
    optimizer = torch.optim.AdamW(
        [
            {"params": fast_params, "lr": lr_fast},
            {"params": slow_params, "lr": lr_fast * 0.25},
        ],
        weight_decay=1e-4,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1), eta_min=1.5e-5)

    train_store = PairedTensorStore(train_items)
    val_store = PairedTensorStore(val_items)
    bs = 8 if scale_name in ("large", "xlarge") else 16
    grad_accum = 2
    eval_bs = 4 if scale_name in ("large", "xlarge") else 8
    fast_val_bs = 12 if scale_name in ("large", "xlarge") else 32

    init_m = fast_val_metrics_gpu(model, val_store, device, batch_size=fast_val_bs)
    best_score = init_m["score"]
    best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    print(
        f"[{variant_name} seed={seed} Init] VAL ASSD={init_m['assd_px']:.4f}px | "
        f"EF_MAE(SP)={init_m['ef_mae_sp_pp']:.3f}pp | EF_MAE(FL)={init_m['ef_mae_fl_pp']:.3f}pp | Bias={init_m['ef_bias_pp']:+.3f}pp",
        flush=True,
    )

    history_log = []
    iter_weights = (0.4, 0.6) if model.base_model.config.iterations == 2 else (0.2, 0.3, 0.5)

    for ep in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        ep_losses = []
        optimizer.zero_grad(set_to_none=True)
        step_cnt = 0
        for batch in train_store.iter_batches(bs, shuffle=True, device=device, max_samples=max_train_samples, augment=True):
            with torch.no_grad(), torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                f_ed = model.base_model.encode_frames(batch["ed_frames"])
                f_es = model.base_model.encode_frames(batch["es_frames"])

            out_ed = fast_forward_single_clip(
                model, [x.float() for x in f_ed], batch["ed_valid"], batch["ed_time"], batch["target_index"],
                use_neighbor_obs=False
            )
            del f_ed
            out_es = fast_forward_single_clip(
                model, [x.float() for x in f_es], batch["es_valid"], batch["es_time"], batch["target_index"],
                use_neighbor_obs=False
            )
            del f_es

            gt_ed_f = batch["ed_nodes"].float()
            gt_es_f = batch["es_nodes"].float()
            with torch.no_grad():
                v_ed_gt, _, _ = differentiable_simpson_volume(gt_ed_f)
                v_es_gt, _, _ = differentiable_simpson_volume(gt_es_f)
                ef_same_proto_gt = 100.0 * (1.0 - v_es_gt / v_ed_gt.clamp_min(1.0))
                ef_target = 0.70 * ef_same_proto_gt + 0.30 * batch["ef"].float()

            d2_gt_ed1 = gt_ed_f[:, 2:33, :] - 2.0 * gt_ed_f[:, 1:32, :] + gt_ed_f[:, 0:31, :]
            d2_gt_ed2 = gt_ed_f[:, 34:65, :] - 2.0 * gt_ed_f[:, 33:64, :] + gt_ed_f[:, 32:63, :]
            d2_gt_es1 = gt_es_f[:, 2:33, :] - 2.0 * gt_es_f[:, 1:32, :] + gt_es_f[:, 0:31, :]
            d2_gt_es2 = gt_es_f[:, 34:65, :] - 2.0 * gt_es_f[:, 33:64, :] + gt_es_f[:, 32:63, :]

            loss_total = 0.0
            for w_it, ent_ed, ent_es in zip(iter_weights, out_ed["history"], out_es["history"]):
                nd_ed = ent_ed["geometry"]["wall_nodes"]
                nd_es = ent_es["geometry"]["wall_nodes"]
                res_i = paired_contraction_volume_ratio_loss(
                    nd_ed, nd_es, ef_target, gt_ed_f, gt_es_f
                )
                w_dist_i = 0.5 * (
                    symmetric_wall_distance(nd_ed, gt_ed_f, 129).mean()
                    + 1.50 * symmetric_wall_distance(nd_es, gt_es_f, 129).mean()
                )
                d2_p_ed1 = nd_ed[:, 2:33, :] - 2.0 * nd_ed[:, 1:32, :] + nd_ed[:, 0:31, :]
                d2_p_ed2 = nd_ed[:, 34:65, :] - 2.0 * nd_ed[:, 33:64, :] + nd_ed[:, 32:63, :]
                d2_p_es1 = nd_es[:, 2:33, :] - 2.0 * nd_es[:, 1:32, :] + nd_es[:, 0:31, :]
                d2_p_es2 = nd_es[:, 34:65, :] - 2.0 * nd_es[:, 33:64, :] + nd_es[:, 32:63, :]
                loss_bend = 0.25 * (
                    F.smooth_l1_loss(d2_p_ed1, d2_gt_ed1, beta=0.25)
                    + F.smooth_l1_loss(d2_p_ed2, d2_gt_ed2, beta=0.25)
                    + F.smooth_l1_loss(d2_p_es1, d2_gt_es1, beta=0.25)
                    + F.smooth_l1_loss(d2_p_es2, d2_gt_es2, beta=0.25)
                )
                step_loss = res_i["total"] + 0.50 * w_dist_i + 0.30 * loss_bend

                if use_risk_loss:
                    sig_ed_i = torch.sqrt(ent_ed["obs_packet"].sigma2)
                    sig_es_i = torch.sqrt(ent_es["obs_packet"].sigma2)
                    q_ed_i = ent_ed["obs_packet"].q_inlier
                    q_es_i = ent_es["obs_packet"].q_inlier
                    risk_i = compute_measurement_jacobians_and_risk(
                        nd_ed, nd_es,
                        sigma_ed=sig_ed_i, sigma_es=sig_es_i,
                        q_ed=q_ed_i, q_es=q_es_i,
                        ref_ed_nodes=gt_ed_f, ref_es_nodes=gt_es_f,
                    )
                    ef_res_abs = (risk_i["ef"] - ef_target).abs().detach()
                    cal_loss = F.smooth_l1_loss(risk_i["std_ef"], ef_res_abs.clamp(1.0, 20.0), beta=1.5)
                    step_loss = step_loss + 0.15 * risk_i["r_med"] + 0.05 * cal_loss

                loss_total = loss_total + w_it * step_loss

            (loss_total / grad_accum).backward()
            ep_losses.append(float(loss_total.detach().item()))
            del out_ed, out_es, loss_total
            step_cnt += 1
            if step_cnt % grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(fast_params + slow_params, 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

        if step_cnt % grad_accum != 0:
            torch.nn.utils.clip_grad_norm_(fast_params + slow_params, 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

        scheduler.step()
        torch.cuda.empty_cache()

        cur_m = fast_val_metrics_gpu(model, val_store, device, batch_size=fast_val_bs)
        cur_score = cur_m["score"]
        is_best = cur_score < best_score
        if is_best:
            best_score = cur_score
            best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        history_log.append(dict(
            epoch=ep,
            train_loss=round(float(np.mean(ep_losses)), 4),
            val_assd_px=round(cur_m["assd_px"], 4),
            val_ef_mae_same_proto_pp=round(cur_m["ef_mae_sp_pp"], 3),
            val_ef_mae_filelist_pp=round(cur_m["ef_mae_fl_pp"], 3),
            val_ef_bias_pp=round(cur_m["ef_bias_pp"], 3),
            is_best=bool(is_best),
        ))
        print(
            f"  [{variant_name} Ep {ep}/{epochs}] VAL ASSD={cur_m['assd_px']:.4f}px | "
            f"EF_MAE(SP)={cur_m['ef_mae_sp_pp']:.3f}pp | EF_MAE(FL)={cur_m['ef_mae_fl_pp']:.3f}pp | "
            f"Bias={cur_m['ef_bias_pp']:+.3f}pp {'*BEST*' if is_best else ''} [{time.time()-t0:.1f}s]",
            flush=True,
        )

    model.load_state_dict(best_sd)
    df_val_best, diag_best = fast_evaluate_model(model, val_items, device, batch_size=eval_bs * 2, use_neighbor_obs=False)
    ckpt_file = CKPT_OUT / f"{variant_name}_seed{seed}_best.pt"
    torch.save({"model": best_sd, "variant": variant_name, "scale": scale_name, "metric_mode": metric_mode,
                "seed": seed, "val_history": history_log, "val_diagnostics": diag_best}, ckpt_file)
    return model, df_val_best, {"history": history_log, "diagnostics": diag_best, "ckpt_path": str(ckpt_file)}
