import sys as _sys
from pathlib import Path as _Path
for _p in (_Path(__file__).resolve().parents[2], _Path(__file__).resolve().parents[4]):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))
"""Unit tests for GeoFlowNet-K (Theorem T6 Precision-Weighted Variational Bayes PoE,
Theorem T7 Kinematic-Constrained Contour Pullback, Deformable Acoustic Module depth offsets,
and 224x224 Sub-Pixel + Coupled ED->ES Contraction Field).
"""
import torch
from echoseg.losses.dynamic_geometry_losses import differentiable_simpson_volume
from src.models.geoflownet_k import GeoFlowNetK, evidential_nig_loss


def test_geoflownet_k_poe_and_pullback_consistency():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    b = 4
    t = torch.linspace(0.0, 1.0, 33, device=device)
    t_rev = torch.linspace(1.0, 0.0, 33, device=device)[1:]
    w1 = 20.0 * torch.sin(3.14159 * t); w1[0] = 2.0
    w2 = 20.0 * torch.sin(3.14159 * t_rev); w2[-1] = 2.0
    ed_n = torch.cat([torch.stack([56 - w1, 20 + 60 * t], -1), torch.stack([56 + w2, 20 + 60 * t_rev], -1)], 0)
    es_n = torch.cat([torch.stack([56 - 0.65 * w1, 22 + 52 * t], -1), torch.stack([56 + 0.65 * w2, 22 + 52 * t_rev], -1)], 0)
    ed_nodes = ed_n.unsqueeze(0).expand(b, -1, -1).clone()
    es_nodes = es_n.unsqueeze(0).expand(b, -1, -1).clone()

    def _mock_obs():
        return dict(
            mu_inlier=torch.zeros(b, 64, device=device),
            sigma2=torch.full((b, 64), 0.25, device=device),
            inlier_prior_pi=torch.full((b, 64), 0.8, device=device),
            null_prob=torch.full((b, 64), 0.1, device=device),
            q_inlier=torch.full((b, 64), 0.75, device=device),
            precision_weights=torch.full((b, 64), 0.6, device=device),
            info_gain=torch.full((b, 64), 0.7, device=device),
            valid_mass=torch.full((b, 64), 0.9, device=device),
            cycle_exp=torch.full((b, 64), 0.8, device=device),
            centers=ed_nodes[:, :64, :].clone(),
            normals=torch.ones(b, 64, 2, device=device) * 0.7071,
        )

    batch = dict(
        ed_base_nodes=ed_nodes,
        es_base_nodes=es_nodes,
        ed_v1_nodes=ed_nodes,
        es_v1_nodes=es_nodes,
        ed_obs=_mock_obs(),
        es_obs=_mock_obs(),
        ed_gt=ed_nodes,
        es_gt=es_nodes,
        ef_filelist=torch.full((b,), 58.0, device=device),
        ed_sp28=torch.randn(b, 5, 28, 28, device=device),
        es_sp28=torch.randn(b, 5, 28, 28, device=device),
        diff_sp28=torch.randn(b, 28, 28, device=device),
        ed_hr56=torch.randn(b, 4, 56, 56, device=device),
        es_hr56=torch.randn(b, 4, 56, 56, device=device),
    )

    model = GeoFlowNetK(
        scale_name="small",
        enable_subpixel=True,
        enable_coupled_flow=True,
        enable_swin_dam_poe=True,
        enable_contour_pullback=True,
    ).to(device)

    out = model(batch, compute_risk=True)
    assert out["ed_nodes"].shape == (b, 65, 2)
    assert out["es_nodes"].shape == (b, 65, 2)
    assert torch.all((out["alpha_geo"] > 0.0) & (out["alpha_geo"] < 1.0))

    # Theorem T7 check: The 20-disk Simpson integral of the pulled-back contour (ed_nodes, es_nodes)
    # must match ef_post to within numerical precision (when within the +/-10% width pullback bound)!
    v_ed_f, _, _ = differentiable_simpson_volume(out["ed_nodes"])
    v_es_f, _, _ = differentiable_simpson_volume(out["es_nodes"])
    ef_from_contour = 100.0 * (1.0 - v_es_f / v_ed_f.clamp_min(1.0))
    assert torch.allclose(ef_from_contour, out["ef_post"], atol=1e-2)

    # Check NIG loss and gradients
    ko = out["kin_out"]
    loss = evidential_nig_loss(torch.full((b,), -0.8, device=device), ko["gamma_r"], ko["nu"], ko["alpha"], ko["beta"]) + ko["tv_loss"]
    loss.backward()
    assert model.kin_branch.nig_head.weight.grad is not None
