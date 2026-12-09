"""Extract and cache multi-scale temporal feature summaries from EchoNet-Dynamic
ed_clip and es_clip [N, 11, 112, 112] alongside the cached GeoFlowNet multi-frame
observation states, enabling joint training of:
  1) Video Swin + Deformable Acoustic Module (DAM) Spatiotemporal Kinematics Branch
  2) Coupled ED -> ES Lagrangian Contraction Flow & 224x224 Sub-Pixel Boundary Refinement
  3) Exact Precision-Weighted Variational Bayes (PoE) Fusion between Black-Box Video Kinematics
     and White-Box 20-Disk Simpson Geometric Integration (Theorem T6).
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

ROOT = Path("/home/EchoSeg")
CACHE_OUT = ROOT / "TMI/GeoFlowNet-Q/outputs/feature_cache"
CACHE_OUT.mkdir(parents=True, exist_ok=True)


@torch.no_grad()
def build_paired_kinematic_tensor_cache(split_name: str, items: list[dict], max_items: int | None = None) -> Path:
    sub = items[:max_items] if max_items is not None else items
    out_file = CACHE_OUT / f"kinematic_video_{split_name}_N{len(sub)}.pt"
    if out_file.exists():
        print(f"Kinematic cache already exists: {out_file.name}", flush=True)
        return out_file

    t0 = time.time()
    vids = [x["video_id"] for x in sub]
    ed_clips = torch.from_numpy(np.stack([x["ed_clip"] for x in sub], 0))  # [N, 11, 112, 112] uint8
    es_clips = torch.from_numpy(np.stack([x["es_clip"] for x in sub], 0))  # [N, 11, 112, 112] uint8

    # Downsample to 28x28 and 14x14 multi-frame spatiotemporal tensors + 224x224 high-res center frame gradients
    # so the Deformable Video Swin + Coupled Contraction Flow trains at 50x speed on GPU!
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bs = 128

    ed_sp28, es_sp28 = [], []
    ed_hr_grad, es_hr_grad = [], []
    diff_sp28 = []

    sobel_x = torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]], device=device).view(1, 1, 3, 3) / 8.0
    sobel_y = sobel_x.transpose(-1, -2)

    for s in range(0, len(sub), bs):
        e = min(s + bs, len(sub))
        ed_b = (ed_clips[s:e].to(device).float() / 255.0)  # [B, 11, 112, 112]
        es_b = (es_clips[s:e].to(device).float() / 255.0)

        # Select 5 keyframes across the 11-frame window [1, 3, 5(center), 7, 9] at 28x28 spatial resolution
        idx_t = [1, 3, 5, 7, 9]
        ed_5 = F.interpolate(ed_b[:, idx_t], size=(28, 28), mode="bilinear", align_corners=False)  # [B, 5, 28, 28]
        es_5 = F.interpolate(es_b[:, idx_t], size=(28, 28), mode="bilinear", align_corners=False)
        ed_sp28.append(ed_5.cpu().half())
        es_sp28.append(es_5.cpu().half())
        diff_sp28.append((ed_5[:, 2] - es_5[:, 2]).cpu().half())  # [B, 28, 28] center-frame contraction difference

        # 224x224 high-resolution sub-pixel acoustic gradient magnitude & intensity at center frame (t=5)
        ed_224 = F.interpolate(ed_b[:, 5:6], size=(224, 224), mode="bicubic", align_corners=False)
        es_224 = F.interpolate(es_b[:, 5:6], size=(224, 224), mode="bicubic", align_corners=False)
        gx_ed = F.conv2d(ed_224, sobel_x, padding=1)
        gy_ed = F.conv2d(ed_224, sobel_y, padding=1)
        gx_es = F.conv2d(es_224, sobel_x, padding=1)
        gy_es = F.conv2d(es_224, sobel_y, padding=1)
        # Pool back to 56x56 multi-channel [intensity, |grad|, gx, gy] for fast sub-pixel contour sampling
        ed_feat56 = F.avg_pool2d(torch.cat([ed_224, (gx_ed.square() + gy_ed.square() + 1e-8).sqrt(), gx_ed, gy_ed], dim=1), 4)
        es_feat56 = F.avg_pool2d(torch.cat([es_224, (gx_es.square() + gy_es.square() + 1e-8).sqrt(), gx_es, gy_es], dim=1), 4)
        ed_hr_grad.append(ed_feat56.cpu().half())
        es_hr_grad.append(es_feat56.cpu().half())

    payload = dict(
        split=split_name,
        video_ids=vids,
        ed_sp28=torch.cat(ed_sp28, dim=0),      # [N, 5, 28, 28]
        es_sp28=torch.cat(es_sp28, dim=0),      # [N, 5, 28, 28]
        diff_sp28=torch.cat(diff_sp28, dim=0),  # [N, 28, 28]
        ed_hr56=torch.cat(ed_hr_grad, dim=0),   # [N, 4, 56, 56] (from 224x224 sub-pixel bicubic)
        es_hr56=torch.cat(es_hr_grad, dim=0),   # [N, 4, 56, 56]
    )
    torch.save(payload, out_file)
    print(f"Saved {out_file.name} (N={len(vids)}) in {time.time()-t0:.1f}s", flush=True)
    return out_file


def main():
    tv = torch.load(ROOT / "runs/DYNAMIC_GEOMETRY_V1/paired_reference_cache.pt", weights_only=False)
    te = torch.load(ROOT / "runs/DYNAMIC_GEOMETRY_V1/paired_test_cache.pt", weights_only=False)
    build_paired_kinematic_tensor_cache("VAL", tv["VAL"])
    build_paired_kinematic_tensor_cache("TEST", te)
    build_paired_kinematic_tensor_cache("TRAIN", tv["TRAIN"], max_items=6960)
    build_paired_kinematic_tensor_cache("TRAIN_SUB2048", tv["TRAIN"], max_items=2048)
    build_paired_kinematic_tensor_cache("TRAIN_SUB1536", tv["TRAIN"], max_items=1536)


if __name__ == "__main__":
    main()
