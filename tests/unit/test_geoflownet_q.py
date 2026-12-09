import sys as _sys
from pathlib import Path as _Path
for _p in (_Path(__file__).resolve().parents[2], _Path(__file__).resolve().parents[4]):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))
"""Unit test for GeoFlowNetQ forward pass, 2x2 metric modes, and gradient flow."""
import torch
from src.models.geoflownet_q import GeoFlowNetQ


def test_geoflownet_q_modes_and_gradients():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ed_f = torch.randn(2, 11, 1, 112, 112, device=device)
    es_f = torch.randn(2, 11, 1, 112, 112, device=device)
    valid = torch.ones(2, 11, dtype=torch.bool, device=device)
    tm = torch.linspace(0.0, 0.2, 11, device=device)[None, :].expand(2, -1)
    tgt = torch.full((2,), 5, dtype=torch.long, device=device)

    for mode in ["fixed_uniform", "q_only", "ell_only", "q_ell_joint", "q2_risk_coupled"]:
        m = GeoFlowNetQ(scale_name="nano", metric_mode=mode).to(device)
        out = m.forward_ed_es_pair(ed_f, es_f, valid, valid, tm, tm, tgt)
        assert out["ed_nodes"].shape == (2, 65, 2)
        assert out["ed_landmarks"].shape == (2, 3, 2)
        assert out["quant"].ef.shape == (2,)
        assert torch.isfinite(out["risk"]["r_med"]).all()
        if mode == "q2_risk_coupled":
            loss = out["quant"].ef.mean() + out["risk"]["r_med"]
            loss.backward()
            assert m.modulator.risk_gain.grad is not None
        del m, out
        if device.type == "cuda":
            torch.cuda.empty_cache()
