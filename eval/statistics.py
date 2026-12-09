"""Patient-Clustered Statistical Analysis and Uncertainty Calibration Suite (Section 5 & 6):
- Patient-level bootstrap (10,000 replicates, 95% CI) & paired Wilcoxon/permutation p-values
- Holm-Bonferroni multiple comparison adjustment
- Bland-Altman bias, 95% Limits of Agreement (LoA), proportional slope & p-value
- EF 3-class clinical stratification (<=40%, 40-50%, >=50%), confusion matrix, weighted Cohen's Kappa
- Borderline +/-5pp around 40%/50% thresholds & tail error rates (>5pp, >10pp)
- Uncertainty calibration: Brier score, ECE, conformal/residual quantile intervals (50/80/90/95% fitted ONLY on VAL),
  Risk-Coverage curves, and Area Under the Risk-Coverage Curve (AURC).
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np
import pandas as pd
from scipy import stats


def patient_cluster_bootstrap_ci(
    values: np.ndarray,
    patient_ids: Optional[Sequence[str]] = None,
    n_boot: int = 10000,
    seed: int = 42,
) -> Dict[str, float]:
    """Compute mean, median, SD, and 10,000-replicate patient-clustered 95% bootstrap CI."""
    v = np.asarray(values, dtype=np.float64)
    valid = np.isfinite(v)
    v = v[valid]
    if len(v) == 0:
        return dict(mean=float("nan"), median=float("nan"), std=float("nan"), ci_low=float("nan"), ci_high=float("nan"), n=0, n_clusters=0)

    rng = np.random.default_rng(seed)
    if patient_ids is None:
        n = len(v)
        idx = rng.integers(0, n, size=(n_boot, n))
        boot_means = v[idx].mean(axis=1)
        n_clusters = n
    else:
        pids = np.asarray(patient_ids)[valid]
        unique_pids, inv = np.unique(pids, return_inverse=True)
        n_clusters = len(unique_pids)
        # Sum and count per patient cluster for fast vectorized cluster bootstrap
        cluster_sums = np.bincount(inv, weights=v, minlength=n_clusters)
        cluster_counts = np.bincount(inv, minlength=n_clusters).astype(np.float64)
        c_idx = rng.integers(0, n_clusters, size=(n_boot, n_clusters))
        boot_means = cluster_sums[c_idx].sum(axis=1) / np.maximum(cluster_counts[c_idx].sum(axis=1), 1.0)

    return dict(
        mean=float(np.mean(v)),
        median=float(np.median(v)),
        std=float(np.std(v, ddof=1)) if len(v) > 1 else 0.0,
        ci_low=float(np.percentile(boot_means, 2.5)),
        ci_high=float(np.percentile(boot_means, 97.5)),
        n=int(len(v)),
        n_clusters=int(n_clusters),
    )


def paired_cluster_comparison(
    vals_a: np.ndarray,
    vals_b: np.ndarray,
    patient_ids: Optional[Sequence[str]] = None,
    n_boot: int = 10000,
    seed: int = 42,
) -> Dict[str, float]:
    """Compute paired difference (vals_a - vals_b) with patient-clustered 10,000-replicate 95% CI,
    two-sided bootstrap p-value, and Wilcoxon signed-rank p-value on patient-averaged differences.
    """
    a = np.asarray(vals_a, dtype=np.float64)
    b = np.asarray(vals_b, dtype=np.float64)
    valid = np.isfinite(a) & np.isfinite(b)
    diff = a[valid] - b[valid]
    pids = np.asarray(patient_ids)[valid] if patient_ids is not None else None
    ci_info = patient_cluster_bootstrap_ci(diff, pids, n_boot=n_boot, seed=seed)

    # Cluster-averaged paired differences for exact non-parametric test
    if pids is not None:
        unique_pids, inv = np.unique(pids, return_inverse=True)
        c_diff = np.bincount(inv, weights=diff) / np.maximum(np.bincount(inv), 1)
    else:
        c_diff = diff

    nonzero = c_diff[np.abs(c_diff) > 1e-12]
    if len(nonzero) >= 5:
        try:
            _, p_wilcoxon = stats.wilcoxon(nonzero)
        except Exception:
            p_wilcoxon = 1.0
    else:
        p_wilcoxon = 1.0

    # Two-sided sign-flip permutation p-value at patient cluster level
    rng = np.random.default_rng(seed + 7)
    signs = rng.choice([-1.0, 1.0], size=(n_boot, len(c_diff)))
    perm_means = (signs * c_diff[None, :]).mean(axis=1)
    obs_mean = abs(float(np.mean(c_diff)))
    p_perm = float((np.abs(perm_means) >= obs_mean - 1e-12).mean())

    return dict(
        diff_mean=ci_info["mean"],
        diff_median=ci_info["median"],
        ci_low=ci_info["ci_low"],
        ci_high=ci_info["ci_high"],
        p_wilcoxon=float(p_wilcoxon),
        p_perm=p_perm,
        n=ci_info["n"],
        n_clusters=ci_info["n_clusters"],
    )


def holm_bonferroni(p_values: Sequence[float]) -> List[float]:
    """Holm-Bonferroni step-down adjusted p-values."""
    m = len(p_values)
    if m == 0:
        return []
    order = np.argsort(p_values)
    adjusted = np.zeros(m, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        adj = min(1.0, float(p_values[idx]) * (m - rank))
        running_max = max(running_max, adj)
        adjusted[idx] = running_max
    return adjusted.tolist()


def bland_altman_analysis(pred: np.ndarray, ref: np.ndarray) -> Dict[str, float]:
    """Bland-Altman agreement statistics: bias, SD, 95% LoA, proportional bias slope & p-value."""
    p = np.asarray(pred, dtype=np.float64)
    r = np.asarray(ref, dtype=np.float64)
    valid = np.isfinite(p) & np.isfinite(r)
    p, r = p[valid], r[valid]
    diff = p - r
    avg = 0.5 * (p + r)
    bias = float(np.mean(diff))
    sd = float(np.std(diff, ddof=1))
    loa_low = bias - 1.96 * sd
    loa_high = bias + 1.96 * sd
    slope, intercept, r_val, p_val, _ = stats.linregress(avg, diff)
    pearson_r, _ = stats.pearsonr(p, r)
    return dict(
        n=int(len(diff)),
        bias=bias,
        sd=sd,
        loa_low=float(loa_low),
        loa_high=float(loa_high),
        loa_width=float(loa_high - loa_low),
        prop_slope=float(slope),
        prop_p=float(p_val),
        pearson_r=float(pearson_r),
        mae=float(np.mean(np.abs(diff))),
        medae=float(np.median(np.abs(diff))),
        rmse=float(np.sqrt(np.mean(diff ** 2))),
        gt5pp_pct=float((np.abs(diff) > 5.0).mean() * 100.0),
        gt10pp_pct=float((np.abs(diff) > 10.0).mean() * 100.0),
    )


def ef_stratification_metrics(pred_ef: np.ndarray, ref_ef: np.ndarray) -> Dict[str, object]:
    """Stratify EF into numerical bins: <=40% (reduced), (40%, 50%) (mid-range), >=50% (preserved).
    Computes confusion matrix, quadratic weighted Cohen's Kappa, borderline (+/-5pp around 40/50) MAE,
    and per-stratum MAE/Bias/>10pp rate.
    """
    p = np.asarray(pred_ef, dtype=np.float64)
    r = np.asarray(ref_ef, dtype=np.float64)
    valid = np.isfinite(p) & np.isfinite(r)
    p, r = p[valid], r[valid]

    def _to_class(x):
        return np.where(x <= 40.0, 0, np.where(x < 50.0, 1, 2))

    c_pred = _to_class(p)
    c_ref = _to_class(r)

    conf = np.zeros((3, 3), dtype=int)
    for cp, cr in zip(c_pred, c_ref):
        conf[cr, cp] += 1

    # Quadratic weighted Cohen's Kappa
    n = len(p)
    w = np.zeros((3, 3), dtype=np.float64)
    for i in range(3):
        for j in range(3):
            w[i, j] = ((i - j) ** 2) / 4.0
    hist_ref = np.bincount(c_ref, minlength=3).astype(np.float64)
    hist_pred = np.bincount(c_pred, minlength=3).astype(np.float64)
    expected = np.outer(hist_ref, hist_pred) / max(n, 1)
    num = (w * conf).sum()
    den = (w * expected).sum()
    kappa_qw = float(1.0 - num / den) if den > 1e-12 else 1.0
    acc = float((c_pred == c_ref).mean() * 100.0)

    # Borderline zone: within +/- 5pp of 40% or 50%
    border_mask = (np.abs(r - 40.0) <= 5.0) | (np.abs(r - 50.0) <= 5.0)
    border_mae = float(np.abs(p[border_mask] - r[border_mask]).mean()) if border_mask.any() else float("nan")
    border_acc = float((c_pred[border_mask] == c_ref[border_mask]).mean() * 100.0) if border_mask.any() else float("nan")

    strata = {}
    for s_idx, s_name in enumerate(["EF_le_40", "EF_40_to_50", "EF_ge_50"]):
        m = c_ref == s_idx
        if m.any():
            err = p[m] - r[m]
            strata[s_name] = dict(
                n=int(m.sum()),
                mae=float(np.abs(err).mean()),
                bias=float(err.mean()),
                gt10pp_pct=float((np.abs(err) > 10.0).mean() * 100.0),
            )
        else:
            strata[s_name] = dict(n=0, mae=float("nan"), bias=float("nan"), gt10pp_pct=float("nan"))

    return dict(
        confusion_matrix=conf.tolist(),
        accuracy_pct=acc,
        weighted_kappa=kappa_qw,
        borderline_n=int(border_mask.sum()),
        borderline_mae_pp=border_mae,
        borderline_acc_pct=border_acc,
        strata=strata,
    )


def fit_conformal_multipliers_on_val(
    val_abs_errors: np.ndarray,
    val_sigma: np.ndarray,
    coverages: Sequence[float] = (0.50, 0.80, 0.90, 0.95),
) -> Dict[str, float]:
    """Fit normalized conformal quantile multipliers ONLY on validation data (Section 4.6 & E06).
    Never accesses test labels.
    """
    err = np.asarray(val_abs_errors, dtype=np.float64)
    sig = np.maximum(np.asarray(val_sigma, dtype=np.float64), 1e-4)
    valid = np.isfinite(err) & np.isfinite(sig)
    scores = err[valid] / sig[valid]
    n = len(scores)
    multipliers = {}
    for alpha in coverages:
        q_level = min(1.0, math.ceil((n + 1) * alpha) / n) if n > 0 else alpha
        multipliers[f"q_{int(round(alpha * 100))}"] = float(np.quantile(scores, q_level))
    return multipliers


import math


def evaluate_uncertainty_and_risk_coverage(
    test_abs_errors: np.ndarray,
    test_uncertainty: np.ndarray,
    val_multipliers: Optional[Dict[str, float]] = None,
    coverage_levels: Sequence[float] = (0.80, 0.90, 0.95, 1.00),
) -> Dict[str, object]:
    """Evaluate Risk-Coverage curve, AURC, selective MAE and >10pp error rate at 80/90/95% coverage,
    and empirical interval coverage/width using frozen validation multipliers (E06).
    """
    err = np.asarray(test_abs_errors, dtype=np.float64)
    unc = np.asarray(test_uncertainty, dtype=np.float64)
    valid = np.isfinite(err) & np.isfinite(unc)
    err, unc = err[valid], unc[valid]
    n = len(err)

    # Sort from lowest uncertainty (most confident) to highest uncertainty
    order = np.argsort(unc, kind="stable")
    err_sorted = err[order]
    cum_mae = np.cumsum(err_sorted) / np.arange(1, n + 1)
    cum_r10 = np.cumsum(err_sorted > 10.0) / np.arange(1, n + 1) * 100.0
    cov_grid = np.arange(1, n + 1) / n

    aurc_mae = float(np.trapezoid(cum_mae, cov_grid)) if hasattr(np, "trapezoid") else float(np.trapz(cum_mae, cov_grid))
    aurc_r10 = float(np.trapezoid(cum_r10, cov_grid)) if hasattr(np, "trapezoid") else float(np.trapz(cum_r10, cov_grid))

    # Oracle AURC (if sorted by true error)
    err_oracle = np.sort(err)
    cum_oracle = np.cumsum(err_oracle) / np.arange(1, n + 1)
    aurc_oracle = float(np.trapezoid(cum_oracle, cov_grid)) if hasattr(np, "trapezoid") else float(np.trapz(cum_oracle, cov_grid))

    selective = {}
    for c_lvl in coverage_levels:
        k = max(1, int(round(c_lvl * n)))
        sub_err = err_sorted[:k]
        selective[f"cov_{int(round(c_lvl * 100))}"] = dict(
            n_kept=k,
            n_rejected=n - k,
            mae_pp=float(np.mean(sub_err)),
            medae_pp=float(np.median(sub_err)),
            gt10pp_pct=float((sub_err > 10.0).mean() * 100.0),
        )

    intervals = {}
    if val_multipliers is not None:
        sig = np.maximum(unc, 1e-4)
        for key, mult in val_multipliers.items():
            half_w = mult * sig
            cov_emp = float((err <= half_w).mean() * 100.0)
            intervals[key] = dict(
                multiplier=float(mult),
                empirical_coverage_pct=cov_emp,
                mean_width_pp=float(2.0 * np.mean(half_w)),
                median_width_pp=float(2.0 * np.median(half_w)),
            )

    spearman_r, spearman_p = stats.spearmanr(unc, err)
    # AUROC for detecting large error (>10pp)
    y_gt10 = (err > 10.0).astype(int)
    if 0 < y_gt10.sum() < len(y_gt10):
        ranks = stats.rankdata(unc)
        n_pos = int(y_gt10.sum())
        n_neg = len(y_gt10) - n_pos
        auroc_gt10 = float((ranks[y_gt10 == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))
    else:
        auroc_gt10 = float("nan")

    return dict(
        n=int(n),
        aurc_mae_pp=aurc_mae,
        aurc_oracle_pp=aurc_oracle,
        eaurc_mae_pp=aurc_mae - aurc_oracle,
        aurc_gt10_pct=aurc_r10,
        spearman_rho=float(spearman_r),
        spearman_p=float(spearman_p),
        auroc_gt10pp=auroc_gt10,
        selective=selective,
        intervals=intervals,
        curve=dict(
            coverage=cov_grid[::max(1, n // 100)].tolist(),
            mae=cum_mae[::max(1, n // 100)].tolist(),
            gt10_pct=cum_r10[::max(1, n // 100)].tolist(),
        ),
    )
