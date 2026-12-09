import sys as _sys
from pathlib import Path as _Path
for _p in (_Path(__file__).resolve().parents[2], _Path(__file__).resolve().parents[4]):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))
"""Unit tests for patient-clustered statistics, Bland-Altman, EF stratification,
and validation-only conformal calibration (Section 5, 6, 7.3).
"""
import numpy as np
import pytest

from src.eval.statistics import (
    bland_altman_analysis,
    ef_stratification_metrics,
    evaluate_uncertainty_and_risk_coverage,
    fit_conformal_multipliers_on_val,
    holm_bonferroni,
    paired_cluster_comparison,
    patient_cluster_bootstrap_ci,
)


def test_patient_cluster_bootstrap_and_holm():
    rng = np.random.default_rng(123)
    pids = [f"P{i // 2:03d}" for i in range(100)]
    vals_a = rng.normal(4.0, 1.0, size=100)
    vals_b = vals_a + 0.8 + rng.normal(0.0, 0.3, size=100)

    ci = patient_cluster_bootstrap_ci(vals_a, pids, n_boot=2000)
    assert ci["n"] == 100
    assert ci["n_clusters"] == 50
    assert ci["ci_low"] < ci["mean"] < ci["ci_high"]

    comp = paired_cluster_comparison(vals_a, vals_b, pids, n_boot=2000)
    assert comp["diff_mean"] < -0.5
    assert comp["ci_high"] < 0.0
    assert comp["p_wilcoxon"] < 1e-4

    adj = holm_bonferroni([0.04, 0.001, 0.02])
    assert adj[1] == pytest.approx(0.003)
    assert adj[2] == pytest.approx(0.04)
    assert adj[0] == pytest.approx(0.04)


def test_ef_stratification_and_conformal_calibration():
    ref = np.linspace(20.0, 75.0, 200)
    sigma = np.linspace(1.0, 4.0, 200)
    rng = np.random.default_rng(42)
    noise = rng.normal(0.0, 1.0, size=200) * sigma
    pred = ref + noise

    ba = bland_altman_analysis(pred, ref)
    assert ba["n"] == 200
    assert ba["loa_width"] > 0.0

    strat = ef_stratification_metrics(pred, ref)
    assert 0.5 < strat["weighted_kappa"] <= 1.0
    assert sum(sum(r) for r in strat["confusion_matrix"]) == 200

    # Fit on first 100 (VAL), evaluate on second 100 (TEST)
    mult = fit_conformal_multipliers_on_val(np.abs(noise[:100]), sigma[:100])
    rc = evaluate_uncertainty_and_risk_coverage(np.abs(noise[100:]), sigma[100:], val_multipliers=mult)
    assert rc["aurc_mae_pp"] < rc["selective"]["cov_100"]["mae_pp"]
    assert 75.0 <= rc["intervals"]["q_90"]["empirical_coverage_pct"] <= 99.0
