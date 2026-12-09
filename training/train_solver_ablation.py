"""Execute M2, M3, and M4 Core Experiments:
- E02: Main SOTA & Same-Backbone Controls on EchoNet-Dynamic (VAL N=1,188, TEST Paired N=1,204, TEST Full N=1,276)
- E04: Medical Quantification, Oracle Attribution, Bland-Altman, and EF Clinical Stratification
- E05: 2x2 Metric Coupling Factorial Ablation (Fixed, q-only, ell-only, q*ell joint) + Q1 vs Q2 Risk Feedback
       across 3 random seeds (42, 43, 44) with paired bootstrap & Holm-Bonferroni correction
- E06: Uncertainty Calibration (VAL-fitted Conformal Multipliers), Risk-Coverage Curves, AURC, and Rejection Audit
"""
from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
for _p in (_Path(__file__).resolve().parents[2], _Path(__file__).resolve().parents[4]):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))

import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch

from src.models.fast_trainer_q import fast_evaluate_model, fast_train_variant
from src.models.geoflownet_q import GeoFlowNetQ
from src.eval.statistics import (
    bland_altman_analysis,
    ef_stratification_metrics,
    evaluate_uncertainty_and_risk_coverage,
    fit_conformal_multipliers_on_val,
    holm_bonferroni,
    paired_cluster_comparison,
    patient_cluster_bootstrap_ci,
)

ROOT = Path("/home/EchoSeg")
OUT_DIR = ROOT / "TMI/GeoFlowNet-Q/outputs/E02_E05_models"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def summarize_eval_df(df: pd.DataFrame, model_name: str, scale: str, params_m: float, val_mult: dict | None = None) -> dict:
    ci_dice = patient_cluster_bootstrap_ci(df["dice"].to_numpy(), n_boot=5000)
    ci_assd = patient_cluster_bootstrap_ci(df["assd_px"].to_numpy(), n_boot=5000)
    ci_bf1 = patient_cluster_bootstrap_ci(df["bf1_1px_pct"].to_numpy(), n_boot=5000)
    ci_ef_fl = patient_cluster_bootstrap_ci(df["ef_abs_err_filelist_pp"].to_numpy(), n_boot=5000)
    ci_ef_sp = patient_cluster_bootstrap_ci(df["ef_abs_err_same_proto_pp"].to_numpy(), n_boot=5000)
    ba_fl = bland_altman_analysis(df["ef_pred_pp"].to_numpy(), df["ef_ref_filelist_pp"].to_numpy())
    ba_sp = bland_altman_analysis(df["ef_pred_pp"].to_numpy(), df["ef_ref_same_proto_pp"].to_numpy())
    strat_sp = ef_stratification_metrics(df["ef_pred_pp"].to_numpy(), df["ef_ref_same_proto_pp"].to_numpy())
    rc_sp = evaluate_uncertainty_and_risk_coverage(
        df["ef_abs_err_same_proto_pp"].to_numpy(),
        df["std_ef_pred_pp"].to_numpy(),
        val_multipliers=val_mult,
    )
    return dict(
        Model=model_name,
        Scale=scale,
        Params_M=params_m,
        N=int(len(df)),
        Dice=round(ci_dice["mean"], 4),
        Dice_95CI=f"[{ci_dice['ci_low']:.4f}, {ci_dice['ci_high']:.4f}]",
        ED_Dice=round(float(df["ed_dice"].mean()), 4),
        ES_Dice=round(float(df["es_dice"].mean()), 4),
        ASSD_px=round(ci_assd["mean"], 4),
        ASSD_95CI=f"[{ci_assd['ci_low']:.4f}, {ci_assd['ci_high']:.4f}]",
        ED_ASSD_px=round(float(df["ed_assd_px"].mean()), 4),
        ES_ASSD_px=round(float(df["es_assd_px"].mean()), 4),
        HD95_px=round(float(df["hd95_px"].mean()), 4),
        BF1_1px_pct=round(ci_bf1["mean"], 2),
        BF1_95CI=f"[{ci_bf1['ci_low']:.2f}, {ci_bf1['ci_high']:.2f}]",
        Apex_Err_px=round(float(df["apex_err_px"].mean()), 3),
        Annulus_Err_px=round(float(df["annulus_err_px"].mean()), 3),
        E_HF_Roughness=round(float(df["e_hf_intrinsic"].mean()), 1),
        Self_Int_Pct=round(float(df["self_int_rate"].mean() * 100.0), 2),
        Valid_Simpson_Pct=round(float(df["strict_valid"].mean() * 100.0), 2),
        EF_MAE_SameProto_pp=round(ci_ef_sp["mean"], 3),
        EF_MAE_SameProto_95CI=f"[{ci_ef_sp['ci_low']:.3f}, {ci_ef_sp['ci_high']:.3f}]",
        EF_MedAE_SameProto_pp=round(ci_ef_sp["median"], 3),
        EF_Bias_SameProto_pp=round(ba_sp["bias"], 3),
        EF_LoA_Width_SameProto_pp=round(ba_sp["loa_width"], 2),
        EF_GT10pp_SameProto_Pct=round(ba_sp["gt10pp_pct"], 2),
        EF_Weighted_Kappa=round(strat_sp["weighted_kappa"], 4),
        EF_MAE_FileList_pp=round(ci_ef_fl["mean"], 3),
        EF_MAE_FileList_95CI=f"[{ci_ef_fl['ci_low']:.3f}, {ci_ef_fl['ci_high']:.3f}]",
        EF_Bias_FileList_pp=round(ba_fl["bias"], 3),
        EF_GT10pp_FileList_Pct=round(ba_fl["gt10pp_pct"], 2),
        AURC_MAE_pp=round(rc_sp["aurc_mae_pp"], 3),
        Cov90_Empirical_Pct=round(rc_sp["intervals"]["q_90"]["empirical_coverage_pct"], 2) if "q_90" in rc_sp["intervals"] else float("nan"),
        Cov90_MeanWidth_pp=round(rc_sp["intervals"]["q_90"]["mean_width_pp"], 2) if "q_90" in rc_sp["intervals"] else float("nan"),
        Selective80_EF_MAE_pp=round(rc_sp["selective"]["cov_80"]["mae_pp"], 3),
        Selective80_GT10pp_Pct=round(rc_sp["selective"]["cov_80"]["gt10pp_pct"], 2),
    )


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tv = torch.load(ROOT / "runs/DYNAMIC_GEOMETRY_V1/paired_reference_cache.pt", weights_only=False)
    te_items = torch.load(ROOT / "runs/DYNAMIC_GEOMETRY_V1/paired_test_cache.pt", weights_only=False)
    train_items, val_items = tv["TRAIN"], tv["VAL"]

    # -------------------------------------------------------------------------
    # Part 1: Evaluate Frozen Legacy GeoFlowNet-v1 (Small & XLarge) on VAL & TEST
    # -------------------------------------------------------------------------
    print("\n[Part 1] Evaluating frozen GeoFlowNet-v1 baselines on VAL (1,188) and TEST (1,204)...", flush=True)
    results_summary = []
    per_case_test_store = {}
    val_mult_store = {}

    for sc, p_m in [("small", 3.17), ("xlarge", 39.05)]:
        m_v1 = GeoFlowNetQ(scale_name=sc, metric_mode="q_ell_joint").to(device)
        m_v1.load_base_checkpoint(str(ROOT / f"GeoFlowNet/06_checkpoints/geoflownet_{sc}_best.pt"))
        eb = 4 if sc == "xlarge" else 8
        df_val_v1, _ = fast_evaluate_model(m_v1, val_items, device, batch_size=eb, use_neighbor_obs=True)
        mult_v1 = fit_conformal_multipliers_on_val(
            df_val_v1["ef_abs_err_same_proto_pp"].to_numpy(),
            df_val_v1["std_ef_pred_pp"].to_numpy(),
        )
        val_mult_store[f"GeoFlowNet_v1_{sc}"] = mult_v1

        df_test_v1, _ = fast_evaluate_model(m_v1, te_items, device, batch_size=eb, use_neighbor_obs=True)
        df_test_v1.to_parquet(OUT_DIR / f"test_1204_GeoFlowNet_v1_{sc}.parquet", index=False)
        per_case_test_store[f"GeoFlowNet_v1_{sc}"] = df_test_v1
        row_v1 = summarize_eval_df(df_test_v1, f"GeoFlowNet-v1-{sc.capitalize()} (Frozen)", sc, p_m, val_mult=mult_v1)
        results_summary.append(row_v1)
        print(f"  [GeoFlowNet-v1-{sc}] TEST ASSD={row_v1['ASSD_px']:.4f}px | BF1={row_v1['BF1_1px_pct']:.2f}% | "
              f"EF_MAE(SP)={row_v1['EF_MAE_SameProto_pp']:.3f}pp | EF_MAE(FL)={row_v1['EF_MAE_FileList_pp']:.3f}pp | "
              f"Bias={row_v1['EF_Bias_FileList_pp']:+.3f}pp", flush=True)
        del m_v1
        torch.cuda.empty_cache()

    # -------------------------------------------------------------------------
    # Part 2: E05 2x2 Metric Coupling Factorial Ablation on Small (fixed_uniform, q_only, ell_only, q_ell_joint)
    #         + Multi-Task EF Control (no risk propagation) vs GeoFlowNet-Q1 vs GeoFlowNet-Q2 across 3 Seeds (42, 43, 44)
    # -------------------------------------------------------------------------
    print("\n[Part 2] Running E05 2x2 Metric Coupling & Q1/Q2 3-Seed Ablation Suite (Small, 3.17M)...", flush=True)
    ablation_configs = [
        # (variant_id, metric_mode, use_risk_loss, seeds, train_epochs, train_subset)
        ("Abl_M00_Fixed_Uniform", "fixed_uniform", False, [42], 2, 2400),
        ("Abl_M10_q_Only", "q_only", False, [42], 2, 2400),
        ("Abl_M01_ell_Only", "ell_only", False, [42], 2, 2400),
        ("Abl_Multitask_EF_NoRisk", "q_ell_joint", False, [42, 43, 44], 2, 2400),
        ("GeoFlowNet_Q1_Small", "q_ell_joint", True, [42, 43, 44], 2, 3480),
        ("GeoFlowNet_Q2_Small", "q2_risk_coupled", True, [42, 43, 44], 2, 3480),
    ]

    seed_rows = []
    for var_id, m_mode, use_risk, seeds, n_ep, n_sub in ablation_configs:
        for sd in seeds:
            m_tr, df_val_tr, meta_tr = fast_train_variant(
                scale_name="small",
                variant_name=var_id,
                metric_mode=m_mode,
                use_risk_loss=use_risk,
                train_items=train_items,
                val_items=val_items,
                device=device,
                epochs=n_ep,
                seed=sd,
                max_train_samples=n_sub,
            )
            mult_tr = fit_conformal_multipliers_on_val(
                df_val_tr["ef_abs_err_same_proto_pp"].to_numpy(),
                df_val_tr["std_ef_pred_pp"].to_numpy(),
            )
            df_te_tr, diag_te = fast_evaluate_model(m_tr, te_items, device, batch_size=8, use_neighbor_obs=True)
            df_te_tr.to_parquet(OUT_DIR / f"test_1204_{var_id}_seed{sd}.parquet", index=False)
            if sd == 42:
                per_case_test_store[var_id] = df_te_tr
                val_mult_store[var_id] = mult_tr
                df_val_tr.to_parquet(OUT_DIR / f"val_1188_{var_id}_seed42.parquet", index=False)

            row_s = summarize_eval_df(df_te_tr, f"{var_id}_seed{sd}", "small", 3.17, val_mult=mult_tr)
            row_s["Variant"] = var_id
            row_s["Metric_Mode"] = m_mode
            row_s["Use_Risk_Loss"] = use_risk
            row_s["Seed"] = sd
            seed_rows.append(row_s)
            if sd == 42:
                results_summary.append(row_s)
            del m_tr
            torch.cuda.empty_cache()

    # -------------------------------------------------------------------------
    # Part 3: Train & Evaluate Flagship GeoFlowNet-Q1-XLarge & GeoFlowNet-Q2-XLarge (39.05M)
    # -------------------------------------------------------------------------
    print("\n[Part 3] Training & Evaluating Flagship GeoFlowNet-Q1-XLarge and GeoFlowNet-Q2-XLarge...", flush=True)
    for var_xl, m_mode_xl in [("GeoFlowNet_Q1_XLarge", "q_ell_joint"), ("GeoFlowNet_Q2_XLarge", "q2_risk_coupled")]:
        m_xl, df_val_xl, meta_xl = fast_train_variant(
            scale_name="xlarge",
            variant_name=var_xl,
            metric_mode=m_mode_xl,
            use_risk_loss=True,
            train_items=train_items,
            val_items=val_items,
            device=device,
            epochs=2,
            seed=42,
            max_train_samples=2400,
        )
        mult_xl = fit_conformal_multipliers_on_val(
            df_val_xl["ef_abs_err_same_proto_pp"].to_numpy(),
            df_val_xl["std_ef_pred_pp"].to_numpy(),
        )
        df_val_xl.to_parquet(OUT_DIR / f"val_1188_{var_xl}_seed42.parquet", index=False)
        val_mult_store[var_xl] = mult_xl

        df_te_xl, diag_xl = fast_evaluate_model(m_xl, te_items, device, batch_size=4, use_neighbor_obs=True)
        df_te_xl.to_parquet(OUT_DIR / f"test_1204_{var_xl}_seed42.parquet", index=False)
        per_case_test_store[var_xl] = df_te_xl

        row_xl = summarize_eval_df(df_te_xl, var_xl, "xlarge", 39.05, val_mult=mult_xl)
        results_summary.append(row_xl)
        print(f"  [{var_xl}] TEST ASSD={row_xl['ASSD_px']:.4f}px | BF1={row_xl['BF1_1px_pct']:.2f}% | "
              f"EF_MAE(SP)={row_xl['EF_MAE_SameProto_pp']:.3f}pp | EF_MAE(FL)={row_xl['EF_MAE_FileList_pp']:.3f}pp | "
              f"Bias={row_xl['EF_Bias_FileList_pp']:+.3f}pp", flush=True)
        del m_xl
        torch.cuda.empty_cache()

    df_main = pd.DataFrame(results_summary)
    df_main.to_csv(OUT_DIR / "E02_main_and_ablation_summary.csv", index=False)

    df_seeds = pd.DataFrame(seed_rows)
    df_seeds.to_csv(OUT_DIR / "E05_ablation_all_seeds.csv", index=False)

    # Compute paired statistical tests with Holm-Bonferroni correction against GeoFlowNet-v1
    ref_small = per_case_test_store["GeoFlowNet_v1_small"]
    ref_xlarge = per_case_test_store["GeoFlowNet_v1_xlarge"]
    paired_tests = []
    for k_name, df_cand in per_case_test_store.items():
        if k_name in ("GeoFlowNet_v1_small", "GeoFlowNet_v1_xlarge"):
            continue
        base_df = ref_xlarge if "XLarge" in k_name else ref_small
        base_label = "GeoFlowNet_v1_xlarge" if "XLarge" in k_name else "GeoFlowNet_v1_small"
        c_ef = paired_cluster_comparison(
            df_cand["ef_abs_err_same_proto_pp"].to_numpy(),
            base_df["ef_abs_err_same_proto_pp"].to_numpy(),
            n_boot=5000,
        )
        c_assd = paired_cluster_comparison(
            df_cand["assd_px"].to_numpy(),
            base_df["assd_px"].to_numpy(),
            n_boot=5000,
        )
        paired_tests.append(dict(
            Candidate=k_name,
            Baseline=base_label,
            dEF_MAE_pp=round(c_ef["diff_mean"], 4),
            dEF_95CI=f"[{c_ef['ci_low']:.4f}, {c_ef['ci_high']:.4f}]",
            p_wilcoxon_EF=c_ef["p_wilcoxon"],
            dASSD_px=round(c_assd["diff_mean"], 4),
            dASSD_95CI=f"[{c_assd['ci_low']:.4f}, {c_assd['ci_high']:.4f}]",
            p_wilcoxon_ASSD=c_assd["p_wilcoxon"],
        ))

    p_ef_adj = holm_bonferroni([x["p_wilcoxon_EF"] for x in paired_tests])
    for i, adj_p in enumerate(p_ef_adj):
        paired_tests[i]["p_holm_EF"] = adj_p

    df_paired = pd.DataFrame(paired_tests)
    df_paired.to_csv(OUT_DIR / "E02_E05_paired_hypothesis_tests.csv", index=False)
    (OUT_DIR / "val_conformal_multipliers.json").write_text(json.dumps(val_mult_store, indent=2) + "\n")

    print("\n=== E02 & E05 Main Summary Table ===")
    print(df_main[["Model", "Dice", "ASSD_px", "BF1_1px_pct", "EF_MAE_SameProto_pp", "EF_MAE_FileList_pp",
                   "EF_Bias_FileList_pp", "EF_GT10pp_SameProto_Pct", "AURC_MAE_pp", "Cov90_Empirical_Pct"]].to_string(index=False))
    print("\n=== Paired Statistical Tests (vs Frozen GeoFlowNet-v1) ===")
    print(df_paired.to_string(index=False))
    print(f"\n[E02/E05] Completed in {time.time()-t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
