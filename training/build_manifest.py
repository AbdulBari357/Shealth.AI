"""Build training/manifest.csv: one row per image with its label, patient and split.

* Test patients = the 100 scans in check/check_100_scans.csv, plus the extra MRI scans in check/extra_mr_test.csv.
  Every other scan from a test patient is dropped, so no patient is on both sides.
* Test labels come from a person where we have them (label_source = "hand"), otherwise from the AI labels ("ai").
* Near-duplicates: scans from different patients whose five slices are almost identical pixel for pixel. The copy in
  training is dropped when the other one is in the test set; otherwise the second copy is dropped.

Usage: python training/build_manifest.py <folder that holds all PNGs>
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

R = Path(__file__).resolve().parent.parent
SAME = 0.999  # correlation between two scans' 32 x 32 thumbnails


def fix_spine_side_views(d):
    """Side views from the spine collections: the outer slices miss the vertebrae but are still a close-up of the back.
    The labelling rule ("front of the body cut off = Spine") was applied unevenly to them, so apply it to all."""
    side = (d.zip == "spine") & (d.plane == "sagittal")
    many = d[side].groupby("SeriesInstanceUID").label.transform(lambda s: (s == "Spine").sum() >= 2)
    m = side & many.reindex(d.index, fill_value=False) & d.label.isin(["Several", "Thorax"])
    d.loc[m, "label"] = "Spine"
    return int(m.sum())


def near_duplicates(d, img):
    s = d.sort_values(["SeriesInstanceUID", "slice_frac"])
    uid, sig = [], []
    for u, g in s.groupby("SeriesInstanceUID"):
        v = np.concatenate([np.asarray(Image.open(img / p).convert("L").resize((32, 32), Image.BOX), np.float32).ravel() for p in g.png])
        uid.append(u), sig.append((v - v.mean()) / (v.std() + 1e-6))
    m = np.stack(sig)
    c = np.triu(m @ m.T / m.shape[1], 1)
    pid = s.drop_duplicates("SeriesInstanceUID").set_index("SeriesInstanceUID").PatientID
    return sorted(((float(c[i, j]), uid[i], uid[j]) for i, j in np.argwhere(c > 0.98) if pid[uid[i]] != pid[uid[j]]), reverse=True)


def main(img):
    img = Path(img)
    meta = pd.read_csv(R / "data/all_slices.csv", low_memory=False)
    lab = pd.read_csv(R / "labels/slice_labels_claude.csv")[["png", "slice_label", "confidence"]]
    d = meta.merge(lab, on="png", validate="one_to_one")
    f = R / "labels/tsmr_labels_claude.csv"
    if f.exists():
        extra = pd.read_csv(R / "data/tsmr_slices.csv").merge(pd.read_csv(f)[["png", "slice_label", "confidence"]], on="png", validate="one_to_one")
        d = pd.concat([d, extra], ignore_index=True)
    d = d.rename(columns={"slice_label": "label"})
    d["label_source"] = "ai"
    free = d.license_short_name.fillna("").str.startswith("CC BY")
    print("scans left out because they have no Creative Commons licence:", d[~free].SeriesInstanceUID.nunique())
    d = d[free].reset_index(drop=True)
    print("side-view spine slices set to Spine:", fix_spine_side_views(d))

    test = set(pd.read_csv(R / "check/check_100_scans.csv").SeriesInstanceUID)
    f = R / "check/extra_mr_test.csv"
    test |= set(pd.read_csv(f).SeriesInstanceUID) if f.exists() else set()
    d["split"] = np.where(d.SeriesInstanceUID.isin(test), "test", "train")
    for mod in ("CT", "MR"):
        f = R / f"labels/slice_labels_{mod}_all.csv"
        if f.exists():
            h = pd.read_csv(f).set_index("png").slice_label
            m = d.png.isin(h.index)
            d.loc[m, "label"], d.loc[m, "label_source"] = d.png[m].map(h), "hand"
    other = d.PatientID.isin(d.PatientID[d.split == "test"]) & (d.split == "train")
    print("scans dropped because the patient is in the test set:", d[other].SeriesInstanceUID.nunique())
    d = d[~other].reset_index(drop=True)

    split, drop, rows = d.drop_duplicates("SeriesInstanceUID").set_index("SeriesInstanceUID").split, set(), []
    for mod, g in d.groupby("Modality"):
        for c, a, b in near_duplicates(g, img):
            gone = ""
            if c >= SAME and a not in drop and b not in drop:
                gone = a if split[b] == "test" else b
                drop.add(gone)
            rows.append((mod, round(c, 5), a, b, gone))
    pd.DataFrame(rows, columns=["modality", "similarity", "scan_a", "scan_b", "dropped"]).to_csv(R / "training/near_duplicates.csv", index=False)
    print("near-duplicate scans dropped:", len(drop))
    d = d[~d.SeriesInstanceUID.isin(drop)]

    cols = ["png", "Modality", "PatientID", "SeriesInstanceUID", "collection_id", "plane", "slice_frac", "label", "label_source", "confidence",
            "split", "body_part", "SeriesDescription", "PixelSpacing", "SliceThickness", "Rows", "Columns", "n_slices", "Manufacturer", "license_short_name"]
    d[cols].to_csv(R / "training/manifest.csv", index=False)
    assert not set(d.PatientID[d.split == "train"]) & set(d.PatientID[d.split == "test"])
    print(d.groupby(["Modality", "split"]).agg(images=("png", "size"), scans=("SeriesInstanceUID", "nunique"), patients=("PatientID", "nunique")))
    print(pd.crosstab(d.label, [d.Modality, d.split]).to_string())


if __name__ == "__main__":
    main(sys.argv[1])
