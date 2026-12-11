"""Figures and tables that describe the CT and MRI data. Writes to results/eda.

python training/eda.py --images <folder of PNGs>
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from metadata_baseline import TAG

R = Path(__file__).resolve().parent.parent
INK, GREEN, TEAL, RUST = "#0f2421", "#0b4a45", "#3f9c8c", "#a8321a"
ORDER = ["Head", "Neck", "Thorax", "Abdomen", "Pelvis", "Extremity", "Spine", "Several", "Breast"]
plt.rcParams.update({"font.size": 10.5, "font.family": ["Arial", "DejaVu Sans"], "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "savefig.bbox": "tight", "axes.edgecolor": "#7d9690", "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 170})


def save(fig, out, name):
    fig.tight_layout(), fig.savefig(out / f"{name}.png"), plt.close(fig)


def main(a):
    out = R / "results/eda"
    out.mkdir(parents=True, exist_ok=True)
    d = pd.read_csv(R / "training/manifest.csv", low_memory=False)
    s = d.drop_duplicates("SeriesInstanceUID")
    facts = {}

    # 1. How much of each body part
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, m, c in zip(axes, ("CT", "MR"), (GREEN, TEAL)):
        n = d[(d.Modality == m) & (d.split == "train")].label.value_counts().reindex(ORDER, fill_value=0)
        ax.barh(ORDER, n, color=c, height=0.7), ax.invert_yaxis()
        for i, v in enumerate(n):
            ax.text(v + 12, i, f"{v}", va="center", color=INK)
        ax.set_title({"CT": "CT", "MR": "MRI"}[m] + ": training slices", loc="left", fontweight="bold"), ax.set_xticks([]), ax.spines["bottom"].set_visible(False)
        facts[m] = dict(images=int((d.Modality == m).sum()), scans=int((s.Modality == m).sum()), patients=int(s[s.Modality == m].PatientID.nunique()),
                        collections=int(s[s.Modality == m].collection_id.nunique()), largest_to_smallest=round(float(n[n > 0].max() / n[n > 0].min()), 1))
    axes[1].invert_yaxis()
    save(fig, out, "body_parts")

    # 2. How often the typed tag matches the picture (DICOM scans only)
    t = d[~d.collection_id.isin(["totalsegmentator", "totalsegmentator_mri", "verse"]) & d.label.isin(ORDER)].copy()
    tag = t.body_part.fillna("").str.upper().str.replace(r"[ _]", "", regex=True)

    def state(tag, label):  # a tag such as CHESTABDPELVIS is right for a slice of any part it names
        if not tag:
            return "No tag"
        parts = {p for w, p in (("CHEST", "Thorax"), ("ABD", "Abdomen"), ("PELVIS", "Pelvis"), ("WHOLEBODY", label)) if w in tag}
        meant = parts | {"Several"} if len(parts) > 1 or tag == "WHOLEBODY" else {TAG[tag]} if tag in TAG else set()
        return "Tag of no use" if not meant else "Right" if label in meant else "Wrong"
    t["state"] = [state(*x) for x in zip(tag, t.label)]
    q = pd.crosstab([t.Modality], t.state, normalize="index").reindex(columns=["Right", "Wrong", "Tag of no use", "No tag"], fill_value=0)
    facts["tag_vs_picture"] = {m: q.loc[m].round(3).to_dict() for m in q.index}
    fig, ax = plt.subplots(figsize=(9, 2.5))
    left = np.zeros(len(q))
    for c, col in zip(q.columns, (GREEN, RUST, "#d9b25f", "#c3d1cd")):
        ax.barh(["CT", "MRI"], q[c], left=left, color=col, height=0.62, label=c)
        for i, v in enumerate(q[c]):
            if v > 0.04:
                ax.text(left[i] + v / 2, i, f"{v:.0%}", ha="center", va="center", color="white" if col in (GREEN, RUST) else INK, fontweight="bold")
        left += q[c].to_numpy()
    ax.invert_yaxis(), ax.set_xticks([]), ax.spines["bottom"].set_visible(False), ax.spines["left"].set_visible(False), ax.tick_params(length=0)
    ax.set_title("Body part tag in the file, compared with what each slice shows", loc="left", fontweight="bold")
    ax.legend(frameon=False, ncol=4, loc="upper left", bbox_to_anchor=(0, 0.02))
    save(fig, out, "tags")

    # 3. Image details that could be used as features
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4))
    for ax, (c, name, hi) in zip(axes, (("PixelSpacing", "Pixel spacing (mm)", 2), ("SliceThickness", "Slice thickness (mm)", 12), ("n_slices", "Slices in the scan", 400))):
        for m, col in (("CT", GREEN), ("MR", TEAL)):
            v = pd.to_numeric(s[s.Modality == m][c], errors="coerce").dropna()
            ax.hist(v.clip(upper=hi), bins=30, range=(0, hi), color=col, alpha=0.65, label={"CT": "CT", "MR": "MRI"}[m])
        ax.set_xlabel(name), ax.set_yticks([]), ax.spines["left"].set_visible(False)
    axes[0].legend(frameon=False)
    save(fig, out, "image_details")

    # 4. One example per body part and modality
    rng = np.random.default_rng(4)
    fig, axes = plt.subplots(2, len(ORDER), figsize=(13, 3.4))
    for r, m in enumerate(("CT", "MR")):
        for ax, c in zip(axes[r], ORDER):
            g = d[(d.Modality == m) & (d.label == c) & (d.split == "train") & (d.slice_frac == 0.5)]
            ax.axis("off")
            if r == (c == "Breast"):
                ax.set_title(c, fontsize=10)
            if len(g):
                im = np.asarray(Image.open(Path(a.images) / g.png.iloc[rng.integers(len(g))]).convert("RGB"))
                ax.imshow(im[..., 1], cmap="gray")
    save(fig, out, "examples")

    facts["near_duplicate_scans_removed"] = int(pd.read_csv(R / "training/near_duplicates.csv").dropped.notna().sum())
    facts["planes"] = {m: g.plane.value_counts().to_dict() for m, g in s.groupby("Modality")}
    (out / "facts.json").write_text(json.dumps(facts, indent=2))
    print(json.dumps(facts, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    main(ap.parse_args())
