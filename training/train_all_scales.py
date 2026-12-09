import sys as _sys
from pathlib import Path as _Path
for _p in (_Path(__file__).resolve().parents[2], _Path(__file__).resolve().parents[4]):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))
import torch, time, json
from pathlib import Path
import pandas as pd
from src.training.train_fullres_strip_chord_poe import train_k2_on_full_6960, evaluate_k2_detailed

ROOT = Path("/home/EchoSeg")
cdir = ROOT / "TMI/GeoFlowNet-Q/outputs/feature_cache"
out_dir = ROOT / "TMI/GeoFlowNet-Q/outputs/E11_fullres_6960_chord_poe"
out_dir.mkdir(parents=True, exist_ok=True)
dev = torch.device("cuda")

scales = ["nano", "small", "medium", "large", "xlarge"]
summary_rows = []

for sc in scales:
    log_msg = f"\n==================== Running GeoFlowNet-K2 on {sc.upper()} ===================="
    print(log_msg, flush=True)
    with open(out_dir / "progress.log", "a") as lf:
        lf.write(log_msg + "\n")
        lf.flush()
    t0 = time.time()
    tr = torch.load(cdir / f"fullres_strip_{sc}_TRAIN_N6960.pt", weights_only=False)
    va = torch.load(cdir / f"fullres_strip_{sc}_VAL_N1188.pt", weights_only=False)
    te = torch.load(cdir / f"fullres_strip_{sc}_TEST_N1204.pt", weights_only=False)
    
    m, df_v, meta = train_k2_on_full_6960(
        sc, f"GeoFlowNet_K2_{sc.capitalize()}_Full6960", 
        True, True, True, True, 
        tr, va, dev, epochs=30, seed=42, batch_size=256
    )
    df_te, diag_te = evaluate_k2_detailed(m, te, dev)
    df_te.to_parquet(out_dir / f"test_1204_GeoFlowNet_K2_{sc.capitalize()}_Full6960.parquet", index=False)
    
    row = {
        "Scale": sc.capitalize(),
        "VAL_ASSD_px": round(float(df_v["assd_px"].mean()), 4),
        "VAL_BF1_pct": round(float(df_v["bf1_1px_pct"].mean()), 2),
        "VAL_EF_MAE_SP_pp": round(float(df_v["ef_abs_err_same_proto_pp"].mean()), 3),
        "VAL_EF_MAE_FL_pp": round(float(df_v["ef_abs_err_filelist_pp"].mean()), 3),
        "TEST_ASSD_px": round(float(df_te["assd_px"].mean()), 4),
        "TEST_BF1_pct": round(float(df_te["bf1_1px_pct"].mean()), 2),
        "TEST_EF_MAE_SameProto_pp": round(float(df_te["ef_abs_err_same_proto_pp"].mean()), 3),
        "TEST_EF_MAE_FileList_pp": round(float(df_te["ef_abs_err_filelist_pp"].mean()), 3),
        "TEST_EF_Bias_FileList_pp": round(float(df_te["ef_err_filelist_pp"].mean()), 3),
        "TEST_GT10pp_Pct": round(float((df_te["ef_abs_err_same_proto_pp"] > 10.0).mean() * 100.0), 2),
        "Contour_EF_Discrepancy_pp": diag_te["mean_contour_ef_discrepancy_pp"],
        "Alpha_Global": diag_te["mean_alpha_global"],
        "Alpha_Chord": diag_te["mean_alpha_chord"],
        "Elapsed_sec": round(time.time() - t0, 1)
    }
    summary_rows.append(row)
    with open(out_dir / "progress.log", "a") as lf:
        lf.write(f"Results for {sc.upper()}:\n" + json.dumps(row, indent=2) + "\n")
        lf.flush()
    print(f"Results for {sc.upper()}:", json.dumps(row, indent=2), flush=True)

df_all = pd.DataFrame(summary_rows)
df_all.to_csv(out_dir / "GeoFlowNet_K2_All_5Scales_Full6960.csv", index=False)
with open(out_dir / "progress.log", "a") as lf:
    lf.write("\n==================== ALL 5 SCALES COMPLETED ====================\n" + df_all.to_string(index=False) + "\n")
print("\n==================== ALL 5 SCALES COMPLETED ====================")
print(df_all.to_string(index=False), flush=True)
