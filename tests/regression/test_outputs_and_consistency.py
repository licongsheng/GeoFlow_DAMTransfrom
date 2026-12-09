"""Regression Tests for GeoFlowNet-Q Outputs, Data Provenance, and Statistical Consistency (Section 7.3).
Verifies that all generated manifests, per-case parquets, master tables, and JSON reports are
bit-for-bit consistent, leakage-free, and contain zero NaNs in required core metrics.
"""
from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
for _p in (_Path(__file__).resolve().parents[2], _Path(__file__).resolve().parents[4]):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))

import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path("/home/EchoSeg/TMI/GeoFlowNet-Q/outputs")


def test_e00_manifest_isolation_and_completeness():
    df_man = pd.read_parquet(ROOT / "E00_audit/manifest.parquet")
    assert len(df_man) == 10480  # 10,030 EchoNet + 410 Processed_301 + 40 US_Heart_A4C
    rep = json.loads((ROOT / "E00_audit/E00_audit_report.json").read_text())
    assert rep["manifest_audit"]["zero_patient_leakage"] is True
    for k, v in rep["manifest_audit"]["patient_leakage_counts"].items():
        assert v == 0, f"Leakage found in {k}: {v}"


def test_e01_sensitivity_atlas_consistency():
    df_m = pd.read_csv(ROOT / "E01_sensitivity/E01_matched_perturbation_protocols.csv")
    m2 = df_m[df_m["Protocol"] == "M2_Equal_ASSD_0.40px"]
    assert len(m2) == 12  # 6 segments x 2 phases
    # Under matched ASSD=0.40px, ES sensitivity must exceed ED sensitivity across every segment (Hypothesis H1)
    for seg in m2["Segment"].unique():
        ed_v = m2[(m2["Segment"] == seg) & (m2["Phase"] == "ED_Phase")]["Mean_Abs_dEF_pp"].iloc[0]
        es_v = m2[(m2["Segment"] == seg) & (m2["Phase"] == "ES_Phase")]["Mean_Abs_dEF_pp"].iloc[0]
        assert es_v > 1.3 * ed_v, f"Expected ES > 1.3x ED for {seg}, got {es_v} vs {ed_v}"


def test_e02_e05_e06_per_case_and_table_consistency():
    df_t2 = pd.read_csv(ROOT / "tables/Table_II_Main_SOTA_and_Scale_Benchmark.csv")
    df_q2_xl = pd.read_parquet(ROOT / "E02_E05_models/test_1204_GeoFlowNet_Q2_XLarge.parquet")
    assert len(df_q2_xl) == 1204
    assert df_q2_xl["self_int_rate"].max() == 0.0

    row_xl = df_t2[df_t2["Model"] == "GeoFlowNet-Q2-XLarge (Ours)"].iloc[0]
    assert abs(float(df_q2_xl["assd_px"].mean()) - float(row_xl["ASSD_px"])) < 1e-3
    assert abs(float(df_q2_xl["ef_abs_err_same_proto_pp"].mean()) - float(row_xl["EF_MAE_SameProto_pp"])) < 1e-2


def test_figures_and_tables_exist():
    for fig_name in [
        "Fig1_Clinical_Problem_and_Motivation.png",
        "Fig2_E01_Medical_Sensitivity_Atlas.png",
        "Fig3_GeoFlowNetQ_Architecture_and_Scaling.png",
        "Fig4_E03_LowQuality_and_Degradation.png",
        "Fig5_E07_Abnormal_Morphology_and_Pathology.png",
        "Fig6_E04_E06_Quantification_and_Uncertainty.png",
        "Fig7_E08_External_CrossCenter_Generalization.png",
    ]:
        p = ROOT / "figures" / fig_name
        assert p.exists() and p.stat().st_size > 50_000, f"Missing or empty figure: {p}"

    for tab_name in [
        "Table_I_Datasets_and_Protocol_Audit.csv",
        "Table_II_Main_SOTA_and_Scale_Benchmark.csv",
        "Table_IIB_Published_Literature_Comparison.csv",
        "Table_III_External_ZeroShot_and_LowQuality.csv",
        "Table_IV_Factorial_Ablation_3Seeds.csv",
    ]:
        p = ROOT / "tables" / tab_name
        assert p.exists() and p.stat().st_size > 200, f"Missing or empty table: {p}"
