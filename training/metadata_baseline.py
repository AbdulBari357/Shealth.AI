"""How far do the DICOM details alone get you? Same patients, same test set, same scan-level answer as the image model.

Three comparisons per modality, on test scans:
  tag     the BodyPartExamined tag, translated to our body parts. A tag that names several parts, such as
          CHESTABDPELVIS, counts as right when the scan is mostly one of them
  numbers a random forest on image size, pixel spacing, slice thickness, number of slices and plane
  all     the same forest plus the words in the series description and the tag

python training/metadata_baseline.py --results results
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer

from evaluate import macro, scan_label

R = Path(__file__).resolve().parent.parent
TAG = {"HEAD": "Head", "BRAIN": "Head", "SKULL": "Head", "NECK": "Neck", "HEADNECK": "Neck", "CHEST": "Thorax", "LUNG": "Thorax", "THORAX": "Thorax", "HEART": "Thorax",
       "ABDOMEN": "Abdomen", "LIVER": "Abdomen", "KIDNEY": "Abdomen", "PANCREAS": "Abdomen", "COLON": "Abdomen", "STOMACH": "Abdomen", "PELVIS": "Pelvis", "PROSTATE": "Pelvis",
       "BLADDER": "Pelvis", "UTERUS": "Pelvis", "OVARY": "Pelvis", "CERVIX": "Pelvis", "RECTUM": "Pelvis", "EXTREMITY": "Extremity", "LEG": "Extremity", "ARM": "Extremity", "KNEE": "Extremity",
       "SPINE": "Spine", "LSPINE": "Spine", "TSPINE": "Spine", "CSPINE": "Spine", "BREAST": "Breast", "CHESTABDPELVIS": "Several", "CHESTABDOMEN": "Several", "ABDOMENPELVIS": "Several", "WHOLEBODY": "Several"}


def from_tag(tag, label):
    key = str(tag if isinstance(tag, str) else "").upper().replace(" ", "").replace("_", "")
    parts = {p for w, p in (("CHEST", "Thorax"), ("ABD", "Abdomen"), ("PELVIS", "Pelvis")) if w in key}
    return label if len(parts) > 1 and label in parts else "Several" if len(parts) > 1 else TAG.get(key, "No usable tag")


def main(a):
    d = pd.read_csv(R / "training/manifest.csv", low_memory=False)
    d = d[d.label != "Unsure"].sort_values("slice_frac")
    s = d.groupby("SeriesInstanceUID").agg({**{c: "first" for c in ("Modality", "split", "PatientID", "body_part", "SeriesDescription", "PixelSpacing", "SliceThickness", "Rows", "Columns", "n_slices", "plane", "collection_id")},
                                            "label": lambda x: scan_label(x.to_numpy(), {v: v for v in x})}).reset_index()
    out = {}
    for mod, g in s.groupby("Modality"):
        # Only DICOM scans: the NIfTI sources have no tags to read
        g = g[~g.collection_id.isin(["totalsegmentator", "totalsegmentator_mri", "verse"])]
        num = g[["PixelSpacing", "SliceThickness", "Rows", "Columns", "n_slices"]].apply(pd.to_numeric, errors="coerce")
        num["width_mm"] = num.PixelSpacing * num.Columns
        num = pd.concat([num.fillna(-1), pd.get_dummies(g.plane).astype(float)], axis=1)
        tr, te = (g.split == "train").to_numpy(), (g.split == "test").to_numpy()
        tf = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=2)
        words = (g.SeriesDescription.fillna("") + " " + g.body_part.fillna("")).str.lower()
        tf.fit(words[tr])
        sets = {"numbers": csr_matrix(num.to_numpy(float)), "all": hstack([csr_matrix(num.to_numpy(float)), tf.transform(words)]).tocsr()}
        tag = pd.Series([from_tag(*x) for x in zip(g.body_part, g.label)], index=g.index)
        r = dict(test_scans=int(te.sum()), tag_present=round(float(g.body_part.notna().mean()), 3),
                 tag_usable_all_scans=round(float((tag != "No usable tag").mean()), 3), tag_agrees_all_scans=round(float((tag == g.label).mean()), 3),
                 tag=dict(macro_f1=round(macro(g.label[te], tag[te]), 3), accuracy=round(float((tag[te] == g.label[te]).mean()), 3)))
        for n, X in sets.items():
            f = RandomForestClassifier(500, class_weight="balanced_subsample", min_samples_leaf=2, n_jobs=-1, random_state=0).fit(X[tr], g.label[tr])
            p = f.predict(X[te])
            r[n] = dict(macro_f1=round(macro(g.label[te], p), 3), accuracy=round(float((p == g.label[te]).mean()), 3))
            if n == "numbers":
                r["most_useful_numbers"] = {c: round(float(v), 3) for v, c in sorted(zip(f.feature_importances_, num.columns), reverse=True)[:5]}
        t = Path(a.results) / mod / "test_scans.csv"
        if t.exists():
            t = pd.read_csv(t)
            t = t[t.uid.isin(g.SeriesInstanceUID[te])]
            r["image_model_same_scans"] = dict(macro_f1=round(macro(t.truth, t.pred), 3), accuracy=round(float((t.truth == t.pred).mean()), 3))
        out[mod] = r
    Path(a.results).mkdir(exist_ok=True)
    (Path(a.results) / "metadata_comparison.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    main(ap.parse_args())
