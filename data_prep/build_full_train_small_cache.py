import sys as _sys
from pathlib import Path as _Path
for _p in (_Path(__file__).resolve().parents[2], _Path(__file__).resolve().parents[4]):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))
""" Build observation & initial geometry cache on the FULL 6,960 TRAIN split for Small,
so the Swin-DAM + Coupled Lagrangian Contraction + PoE Variational Dual-Consistent (GeoFlowNet-K)
model can be trained on the entire 6,960 training set!
"""
import torch
from pathlib import Path
from src.data_prep.build_observation_cache import extract_split_state_and_obs_cache

ROOT = Path("/home/EchoSeg")

def main():
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tv = torch.load(ROOT / "runs/DYNAMIC_GEOMETRY_V1/paired_reference_cache.pt", weights_only=False)
    extract_split_state_and_obs_cache("small", "TRAIN_FULL", tv["TRAIN"], dev, batch_size=8, max_items=6960)

if __name__ == "__main__":
    main()
