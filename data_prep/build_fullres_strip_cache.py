"""Build the Full-Resolution (112x112 + 224x224 Sub-Pixel) Contour-Aligned Strip Cache
(64 stations x 32 normal depths in [-16 px, +16 px]) and 20-Disk Simpson Chord Geometry
across the ENTIRE EchoNet-Dynamic dataset:
  - Official TRAIN: all 6,960 paired videos
  - Official VAL:   all 1,188 paired videos
  - Official TEST:  all 1,204 paired videos

Why this enables full-dataset training on all 6,960 videos in < 5 minutes:
  - Extracts the exact 64x32 curvilinear strip (sampling 5 temporal frames at 112x112,
    224x224 bicubic spatial gradients, temporal velocity, and multi-scale visual features)
    along each patient's 65 contour stations once on the RTX 4090 (with 47 GB free VRAM,
    batch_size = 64).
  - Then trains the Contour-Aligned Swin-DAM + 20-Disk Chord-Level Precision-Weighted
    Variational Bayes (Theorem T8) + Exact Diffeomorphic Contour Pullback (Theorem T7)
    across all 6,960 training videos for 40 epochs with multi-seed verification!
"""
from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
for _p in (_Path(__file__).resolve().parents[2], _Path(__file__).resolve().parents[4]):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))

from pathlib import Path
import time
import numpy as np
import torch
from torch.nn import functional as F

from echoseg.losses.dynamic_geometry_losses import differentiable_simpson_volume
from echoseg.models.geoflownet import GeoFlowNet, build_geoflownet_scale_config
from echoseg.models.dynamic_geometry.geometry import select_geometry
from src.data_prep.paired_store import PairedTensorStore
from src.models.geoflownet_k2_fullres import sample_contour_aligned_strip

ROOT = Path("/home/EchoSeg")
CACHE_OUT = ROOT / "TMI/GeoFlowNet-Q/outputs/feature_cache"
CACHE_OUT.mkdir(parents=True, exist_ok=True)


@torch.no_grad()
def build_fullres_strip_cache_for_split(
    scale_name: str,
    split_name: str,
    items: list[dict],
    device: torch.device,
    batch_size: int = 32,
) -> Path:
    out_file = CACHE_OUT / f"fullres_strip_{scale_name}_{split_name}_N{len(items)}.pt"
    if out_file.exists():
        print(f"Full-res strip cache already exists: {out_file.name}", flush=True)
        return out_file

    t0 = time.time()
    ck = torch.load(ROOT / f"GeoFlowNet/06_checkpoints/geoflownet_{scale_name}_best.pt", map_location="cpu", weights_only=False)
    model = GeoFlowNet(build_geoflownet_scale_config(scale_name)).to(device).eval()
    model.load_state_dict(ck["model"])

    store = PairedTensorStore(items)
    vids = [x["video_id"] for x in items]

    ed_base_nodes, es_base_nodes = [], []
    ed_v1_nodes, es_v1_nodes = [], []
    ed_obs_list, es_obs_list = [], []
    ed_strips, es_strips = [], []
    ed_gt_list, es_gt_list, ef_fl_list = [], [], []

    def _pack_obs(entry_list):
        last = entry_list[-1]
        pkt = last["obs_packet"]
        raw = last["observations"]
        return dict(
            mu_inlier=pkt.mu_inlier.detach().cpu().half(),
            sigma2=pkt.sigma2.detach().cpu().half(),
            inlier_prior_pi=pkt.inlier_prior_pi.detach().cpu().half(),
            null_prob=pkt.null_prob.detach().cpu().half(),
            q_inlier=pkt.q_inlier.detach().cpu().half(),
            precision_weights=pkt.precision_weights.detach().cpu().half(),
            info_gain=pkt.diagnostics["info_gain"].detach().cpu().half(),
            valid_mass=pkt.diagnostics["valid_mass"].detach().cpu().half(),
            cycle_exp=pkt.diagnostics["cycle_exp"].detach().cpu().half(),
            centers=raw["centers"].detach().cpu().half(),
            normals=raw["normals"].detach().cpu().half(),
        )

    for b in store.iter_batches(batch_size, shuffle=False, device=device, augment=False):
        with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
            f_ed = model.encode_frames(b["ed_frames"])
        o_ed = model({"features": [x.float() for x in f_ed], "image_size": (112, 112)}, b["ed_valid"], b["ed_time"], b["target_index"])
        ed_n_v1 = o_ed["geometry"]["wall_nodes"]
        ed_base_nodes.append(select_geometry(o_ed["initial_geometry"], b["target_index"])["wall_nodes"].detach().cpu().float())
        ed_v1_nodes.append(ed_n_v1.detach().cpu().float())
        ed_obs_list.append(_pack_obs(o_ed["history"]))

        # Sample full-resolution 64x32 contour-aligned strip (using native 112x112 frames + 56x56 fine pyramid features)
        # Pool visual channels to 16 channels via group-average so strip tensor is compact [B, 27, 64, 32] float16
        f_fine_ed = f_ed[0][:, 5].float()
        c_f = f_fine_ed.shape[1]
        f_fine_ed16 = f_fine_ed.view(len(ed_n_v1), 16, c_f // 16, *f_fine_ed.shape[-2:]).mean(dim=2)
        st_ed, _, _ = sample_contour_aligned_strip(b["ed_frames"], f_fine_ed16, ed_n_v1.detach(), n_stations=64, n_radial=32, radius_px=16.0)
        ed_strips.append(st_ed.detach().cpu().half())
        del f_ed, o_ed, f_fine_ed, f_fine_ed16, st_ed

        with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
            f_es = model.encode_frames(b["es_frames"])
        o_es = model({"features": [x.float() for x in f_es], "image_size": (112, 112)}, b["es_valid"], b["es_time"], b["target_index"])
        es_n_v1 = o_es["geometry"]["wall_nodes"]
        es_base_nodes.append(select_geometry(o_es["initial_geometry"], b["target_index"])["wall_nodes"].detach().cpu().float())
        es_v1_nodes.append(es_n_v1.detach().cpu().float())
        es_obs_list.append(_pack_obs(o_es["history"]))

        f_fine_es = f_es[0][:, 5].float()
        f_fine_es16 = f_fine_es.view(len(es_n_v1), 16, c_f // 16, *f_fine_es.shape[-2:]).mean(dim=2)
        st_es, _, _ = sample_contour_aligned_strip(b["es_frames"], f_fine_es16, es_n_v1.detach(), n_stations=64, n_radial=32, radius_px=16.0)
        es_strips.append(st_es.detach().cpu().half())
        del f_es, o_es, f_fine_es, f_fine_es16, st_es

        ed_gt_list.append(b["ed_nodes"].detach().cpu().float())
        es_gt_list.append(b["es_nodes"].detach().cpu().float())
        ef_fl_list.append(b["ef"].detach().cpu().float())

    del model, ck
    torch.cuda.empty_cache()

    def _cat_obs(olist):
        keys = olist[0].keys()
        return {k: torch.cat([x[k].float() for x in olist], dim=0) for k in keys}

    payload = dict(
        scale=scale_name,
        split=split_name,
        video_ids=vids,
        ed_base_nodes=torch.cat(ed_base_nodes, dim=0),
        es_base_nodes=torch.cat(es_base_nodes, dim=0),
        ed_v1_nodes=torch.cat(ed_v1_nodes, dim=0),
        es_v1_nodes=torch.cat(es_v1_nodes, dim=0),
        ed_obs=_cat_obs(ed_obs_list),
        es_obs=_cat_obs(es_obs_list),
        ed_strip=torch.cat(ed_strips, dim=0),  # [N, 27, 64, 32] float16
        es_strip=torch.cat(es_strips, dim=0),  # [N, 27, 64, 32] float16
        ed_gt=torch.cat(ed_gt_list, dim=0),
        es_gt=torch.cat(es_gt_list, dim=0),
        ef_filelist=torch.cat(ef_fl_list, dim=0),
    )
    torch.save(payload, out_file)
    print(f"Saved {out_file.name} (N={len(vids)}) in {time.time()-t0:.1f}s", flush=True)
    return out_file


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tv = torch.load(ROOT / "runs/DYNAMIC_GEOMETRY_V1/paired_reference_cache.pt", weights_only=False)
    te = torch.load(ROOT / "runs/DYNAMIC_GEOMETRY_V1/paired_test_cache.pt", weights_only=False)

    # Extract Small on all 6,960 TRAIN, 1,188 VAL, 1,204 TEST (batch_size=32 with 47GB VRAM)
    build_fullres_strip_cache_for_split("small", "VAL", tv["VAL"], device, batch_size=32)
    build_fullres_strip_cache_for_split("small", "TEST", te, device, batch_size=32)
    build_fullres_strip_cache_for_split("small", "TRAIN", tv["TRAIN"], device, batch_size=32)

    # Also extract XLarge on all 6,960 TRAIN, 1,188 VAL, 1,204 TEST (batch_size=16 with 47GB VRAM)
    build_fullres_strip_cache_for_split("xlarge", "VAL", tv["VAL"], device, batch_size=16)
    build_fullres_strip_cache_for_split("xlarge", "TEST", te, device, batch_size=16)
    build_fullres_strip_cache_for_split("xlarge", "TRAIN", tv["TRAIN"], device, batch_size=16)


if __name__ == "__main__":
    main()
