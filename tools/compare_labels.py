"""Compare hand labels with the AI labels. Usage: python tools/compare_labels.py CT   (or MR)"""
import sys
from pathlib import Path
import pandas as pd
R = Path(__file__).resolve().parent.parent
mod = sys.argv[1] if len(sys.argv) > 1 else "CT"
hand = pd.read_csv(R / f"labels/slice_labels_{mod}_all.csv")
ai = pd.read_csv(R / "labels/slice_labels_claude.csv")[["png", "slice_label", "confidence"]]
pack = pd.read_csv(R / "check/check_100_scans.csv")
need = set(pack[pack.Modality == mod].SeriesInstanceUID)
m = hand.merge(ai, on="png", suffixes=("_hand", "_ai"), validate="one_to_one")
m["same"] = m.slice_label_hand == m.slice_label_ai
print(f"{m.SeriesInstanceUID.nunique()} of {len(need)} scans labelled, {m.same.sum()} of {len(m)} slices agree ({m.same.mean():.1%})")
print(pd.crosstab(m.slice_label_hand, m.slice_label_ai).to_string())
