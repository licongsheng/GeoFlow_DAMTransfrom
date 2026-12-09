"""In-memory paired ED/ES clip tensor store and boundary F1 metric helper."""
from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
for _p in (_Path(__file__).resolve().parents[2], _Path(__file__).resolve().parents[4]):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))

import math
import numpy as np
from scipy.ndimage import binary_dilation, binary_erosion
import torch
from torch.nn import functional as F


def bf1_1px(pred_mask: np.ndarray, gt_mask: np.ndarray) -> float:
    """Compute 1-pixel tolerance boundary F1 score (%) between binary masks."""
    pb = pred_mask ^ binary_erosion(pred_mask)
    gb = gt_mask ^ binary_erosion(gt_mask)
    if not pb.any() or not gb.any():
        return 0.0
    pdil = binary_dilation(pb, iterations=1)
    gdil = binary_dilation(gb, iterations=1)
    pr = (pb & gdil).sum() / max(pb.sum(), 1)
    rc = (gb & pdil).sum() / max(gb.sum(), 1)
    return float(200.0 * pr * rc / max(pr + rc, 1e-8))


class PairedTensorStore:
    """In-memory contiguous tensor store for paired ED/ES 11-frame clips."""

    def __init__(self, items, mean: float = 0.5, std: float = 0.5) -> None:
        self.n = len(items)
        self.mean = float(mean)
        self.std = float(std)
        self.ed_clip = torch.from_numpy(np.stack([x["ed_clip"] for x in items], 0))
        self.es_clip = torch.from_numpy(np.stack([x["es_clip"] for x in items], 0))
        self.ed_valid = torch.from_numpy(np.stack([x["ed_valid"] for x in items], 0)).bool()
        self.es_valid = torch.from_numpy(np.stack([x["es_valid"] for x in items], 0)).bool()
        self.ed_time = torch.from_numpy(np.stack([x["ed_time"] for x in items], 0)).float()
        self.es_time = torch.from_numpy(np.stack([x["es_time"] for x in items], 0)).float()
        self.ed_nodes = torch.from_numpy(np.stack([x["ed_nodes"] for x in items], 0)).float()
        self.es_nodes = torch.from_numpy(np.stack([x["es_nodes"] for x in items], 0)).float()
        self.ef = torch.tensor([x["ef"] for x in items], dtype=torch.float32)

    def __len__(self) -> int:
        return self.n

    def iter_batches(self, batch_size: int, shuffle: bool = True, device=None, max_samples=None, augment: bool = False):
        perm = torch.randperm(self.n) if shuffle else torch.arange(self.n)
        if max_samples is not None:
            perm = perm[:max_samples]
        for start in range(0, len(perm), batch_size):
            idx = perm[start : start + batch_size]
            if shuffle and len(idx) < batch_size:
                continue
            b = len(idx)
            ed_u8 = self.ed_clip[idx].to(device, non_blocking=True)
            es_u8 = self.es_clip[idx].to(device, non_blocking=True)
            ed_frames = ((ed_u8.float() / 255.0 - self.mean) / self.std)[:, :, None]
            es_frames = ((es_u8.float() / 255.0 - self.mean) / self.std)[:, :, None]
            ed_nodes = self.ed_nodes[idx].to(device, non_blocking=True)
            es_nodes = self.es_nodes[idx].to(device, non_blocking=True)

            if augment:
                c_scale = 1.0 + (torch.rand(b, 1, 1, 1, 1, device=device) - 0.5) * 0.30
                c_bias = (torch.rand(b, 1, 1, 1, 1, device=device) - 0.5) * 0.25
                ed_frames = ed_frames * c_scale + c_bias + torch.randn_like(ed_frames) * 0.04
                es_frames = es_frames * c_scale + c_bias + torch.randn_like(es_frames) * 0.04

                ang = (torch.rand(b, device=device) - 0.5) * (20.0 * math.pi / 180.0)
                sc = 1.0 + (torch.rand(b, device=device) - 0.5) * 0.24
                tx_px = (torch.rand(b, device=device) - 0.5) * 12.0
                ty_px = (torch.rand(b, device=device) - 0.5) * 12.0
                co, si = ang.cos(), ang.sin()

                center = ed_nodes.new_tensor([55.5, 55.5])
                rot = torch.stack((co, -si, si, co), -1).reshape(b, 2, 2)
                trans = torch.stack((tx_px, ty_px), -1)[:, None, :]
                ed_nodes = torch.matmul(ed_nodes - center, rot.transpose(-1, -2)) * sc[:, None, None] + center + trans
                es_nodes = torch.matmul(es_nodes - center, rot.transpose(-1, -2)) * sc[:, None, None] + center + trans

                inv_sc = 1.0 / sc
                a00 = co * inv_sc
                a01 = si * inv_sc
                a10 = -si * inv_sc
                a11 = co * inv_sc
                tx_norm = -2.0 * (a00 * tx_px + a01 * ty_px) / 112.0
                ty_norm = -2.0 * (a10 * tx_px + a11 * ty_px) / 112.0
                theta = torch.stack(
                    (
                        torch.stack((a00, a01, tx_norm), -1),
                        torch.stack((a10, a11, ty_norm), -1),
                    ),
                    1,
                )
                t_len = ed_frames.shape[1]
                theta_bt = theta[:, None].expand(b, t_len, 2, 3).reshape(b * t_len, 2, 3)
                grid = F.affine_grid(theta_bt, (b * t_len, 1, 112, 112), align_corners=False)
                ed_frames = F.grid_sample(
                    ed_frames.reshape(b * t_len, 1, 112, 112), grid, align_corners=False, padding_mode="border"
                ).reshape(b, t_len, 1, 112, 112)
                es_frames = F.grid_sample(
                    es_frames.reshape(b * t_len, 1, 112, 112), grid, align_corners=False, padding_mode="border"
                ).reshape(b, t_len, 1, 112, 112)

            yield dict(
                ef=self.ef[idx].to(device, non_blocking=True),
                ed_frames=ed_frames,
                es_frames=es_frames,
                ed_valid=self.ed_valid[idx].to(device, non_blocking=True),
                es_valid=self.es_valid[idx].to(device, non_blocking=True),
                ed_time=self.ed_time[idx].to(device, non_blocking=True),
                es_time=self.es_time[idx].to(device, non_blocking=True),
                ed_nodes=ed_nodes,
                es_nodes=es_nodes,
                target_index=torch.full((b,), 5, dtype=torch.long, device=device),
            )
