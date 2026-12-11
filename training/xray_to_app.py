"""Put the X-ray model from the Colab notebooks into the app, and score it through the app's own code.

python training/xray_to_app.py --handoff <folder with xray_model_v3.pth, png_v2/, split_*.csv> [--external "<Anatomy Dataset.zip>"]

The notebooks are in notebooks/xray_*.ipynb. This script needs torch and timm (training/requirements.txt) and:

1. exports the network to app/models/xr.onnx and checks that it gives the same numbers as PyTorch;
2. sets the review threshold on the validation patients: the lowest one at which at least 97% of the accepted pictures
   were right, the same rule as for CT and MRI. The test patients play no part in it;
3. scores the test patients by sending every picture through app.scans and app.model, as the app does;
4. scores pictures from a public source that was never used for training (Mendeley, CC BY 4.0), if given;
5. compares with answers based only on the DICOM header;
6. writes results/XR and app/results/XR: metrics.json, predictions and figures.
"""
import argparse
import json
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import timm
from PIL import Image
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_recall_fscore_support
from scipy.sparse import csr_matrix, hstack

R = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(R), str(R / "training")]
from evaluate import confusion, ece, interval, reliability  # noqa: E402

GOAL = 0.97  # share of accepted pictures that must be right, as for CT and MRI
# Mendeley folder names, and what the pictures in them show (looked at by eye): its "Leg" pictures are mostly feet and
# ankles, its "Pelvis" ones mostly lower spine and belly, its "Hand" ones include wrists and forearms. Teeth are a body
# part the model never saw, used to check that it asks for help.
EXTERNAL_RULES = [("TEETH", "Teeth"), ("DENT", "Teeth"), ("CHEST", "Chest"), ("PELVIS", "Pelvis"), ("NECK", "Spine"),
                  ("HEAD", "Skull"), ("SKULL", "Skull"), ("HAND", "Hand"), ("LEG", "Leg")]
NEAR = {"Leg": {"Leg", "Foot", "Knee"}, "Pelvis": {"Pelvis", "Abdomen", "Spine"}, "Hand": {"Hand", "Arm"},
        "Spine": {"Spine"}, "Chest": {"Chest"}, "Skull": {"Skull"}}


def export(bundle, out):
    net = timm.create_model(bundle["arch"], pretrained=False, num_classes=len(bundle["classes"]))
    net.load_state_dict(bundle["model"])
    net.eval()
    x = torch.rand(2, 3, bundle["img_size"], bundle["img_size"])
    torch.onnx.export(net, x, str(out), input_names=["image"], output_names=["logits"],
                      dynamic_axes={"image": {0: "n"}, "logits": {0: "n"}}, opset_version=17, dynamo=False)
    return net


def app_logits(model, scans, paths, batch=8):
    """Each file read as the app reads an uploaded picture, then the network as the app runs it."""
    out = []
    for i in range(0, len(paths), batch):
        arrays = [scans.picture_scan(Path(p).name, Image.open(p), scans.XR).get(0) for p in paths[i:i + batch]]
        out.append(model.logits(arrays, mirrored=False)[0])
    return np.concatenate(out)


def threshold(conf, ok, other):
    """Lowest limit at which at least GOAL of the accepted pictures were right. "Other" answers always go to a person.
    If no limit gets there, the lowest one that gives the best accuracy: past it, a higher limit only turns away right
    answers. Returns (limit, rule)."""
    conf, grid = np.round(conf, 2), np.round(np.arange(0.5, 1.0, 0.01), 2)
    right = np.array([ok[(conf >= t) & ~other].mean() if ((conf >= t) & ~other).any() else 0 for t in grid])
    if (right >= GOAL).any():
        return float(grid[right >= GOAL][0]), f"lowest limit at which at least {GOAL:.0%} of accepted validation pictures were right"
    best = right.max()
    return float(grid[right >= best - 1e-9][0]), (f"no limit reached {GOAL:.0%} on validation pictures (best {best:.1%}, held back by "
                                                   "confident answers on pictures whose label looks wrong), so the lowest limit with the best accuracy")


def review_stats(conf, ok, other, t):
    sent = (np.round(conf, 2) < t) | other
    return {"threshold": t, "sent_to_review": round(float(sent.mean()), 3),
            "accuracy_when_accepted": round(float(ok[~sent].mean()), 3) if (~sent).any() else None,
            "mistakes_sent_to_review": round(float(sent[~ok].mean()), 3) if (~ok).any() else None}


def failures(paths, truth, pred, conf, path, title):
    import matplotlib.pyplot as plt
    w = pd.DataFrame({"png": paths, "label": truth, "pred": pred, "conf": conf})
    w = w[w.pred != w.label].sort_values("conf", ascending=False).head(12)
    rows = 1 if len(w) <= 6 else 2
    fig, axes = plt.subplots(rows, 6, figsize=(12, 2.7 * rows), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, r in zip(axes.flat, w.itertuples()):
        ax.imshow(Image.open(r.png).convert("L"), cmap="gray")
        ax.set_title(f"said {r.pred} ({r.conf:.0%})\nlabel {r.label}", fontsize=8.5)
    fig.suptitle(title, x=0.01, ha="left", fontsize=11, fontweight="bold")
    fig.tight_layout(), fig.savefig(path), plt.close(fig)


def header_baseline(train, test, classes):
    """Answers from the DICOM header alone, as in the training notebook: numbers with a random forest, the description text
    with a linear model, then both."""
    def numbers(d):
        x = pd.DataFrame({"rows": pd.to_numeric(d.Rows, errors="coerce"), "cols": pd.to_numeric(d.Columns, errors="coerce"),
                          "pixel_spacing": pd.to_numeric(d.PixelSpacing.astype(str).str.extract(r"([\d.]+)")[0], errors="coerce"),
                          "mono1": (d.Photometric == "MONOCHROME1").astype(int)}, index=d.index)
        x["aspect"], x["height_mm"], x["width_mm"] = x.rows / x.cols, x.rows * x.pixel_spacing, x.cols * x.pixel_spacing
        return x.join(pd.get_dummies(d.Manufacturer.fillna("unknown").astype(str), prefix="mfr").astype(int)).fillna(-1)

    score = lambda p: {"macro_f1": round(float(f1_score(test.cls, p, labels=classes, average="macro", zero_division=0)), 3),
                       "accuracy": round(float((np.asarray(p) == test.cls.to_numpy()).mean()), 3)}
    xtr, xte = numbers(train), numbers(test).reindex(columns=numbers(train).columns, fill_value=0)
    rf = RandomForestClassifier(n_estimators=500, class_weight="balanced", random_state=42).fit(xtr, train.cls)
    text = lambda d: d.SeriesDescription.fillna("").astype(str).str.upper()
    try:
        tf = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=2)
        ttr, tte = tf.fit_transform(text(train)), tf.transform(text(test))
    except ValueError:  # every description is the same word
        ttr, tte = csr_matrix((len(train), 0)), csr_matrix((len(test), 0))
    scale = xtr.abs().max().replace(0, 1)
    both = LogisticRegression(max_iter=3000, class_weight="balanced").fit(hstack([ttr, csr_matrix((xtr / scale).values)]), train.cls)
    tag = test.BodyPartExamined.fillna("").astype(str).str.strip()
    imp = pd.Series(rf.feature_importances_, xtr.columns).sort_values(ascending=False).head(5).round(3)
    return {"test_scans": len(test), "tag_present": round(float((tag != "").mean()), 3),
            "descriptions": sorted(text(test).unique().tolist())[:5],
            "numbers": score(rf.predict(xte)), "most_useful_numbers": imp.to_dict(),
            "all": score(both.predict(hstack([tte, csr_matrix((xte / scale).values)])))}


def external(zip_path, model, scans, classes, t):
    folder = Path(tempfile.mkdtemp(prefix="xray_external_"))
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(folder)
    rows = []
    for p in sorted(folder.rglob("*")):
        if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".bmp"):
            name = str(p.relative_to(folder)).upper()
            cls = next((c for k, c in EXTERNAL_RULES if k in name), None)
            if cls:
                rows.append({"path": str(p), "cls": cls})
    d = pd.DataFrame(rows)
    prob = model.probabilities(app_logits(model, scans, d.path.tolist()), 1)
    d["pred"], d["conf"] = [classes[k] for k in prob.argmax(1)], prob.max(1)
    d["review"] = (d.conf.round(2) < t) | (d.pred == "Other")
    known, teeth = d[d.cls != "Teeth"], d[d.cls == "Teeth"]
    strict, near = known.pred == known.cls, np.array([p in NEAR[c] for p, c in zip(known.pred, known.cls)])
    per = {c: {"images": int((known.cls == c).sum()), "accuracy_strict": round(float(strict[known.cls == c].mean()), 3),
               "accuracy_fair": round(float(near[(known.cls == c).to_numpy()].mean()), 3),
               "most_common_answer": known[known.cls == c].pred.value_counts().index[0]} for c in sorted(known.cls.unique())}
    return {"name": "A Multi-Class X-ray Image Dataset for Human Anatomy Classification (Mendeley Data, CC BY 4.0)",
            "images": len(known), "accuracy_strict": round(float(strict.mean()), 3), "accuracy_fair": round(float(near.mean()), 3),
            "macro_f1_strict": round(float(f1_score(known.cls, known.pred, labels=sorted(known.cls.unique()), average="macro", zero_division=0)), 3),
            "sent_to_review": round(float(known.review.mean()), 3),
            "near_mistakes_sent_to_review": round(float(known.review[~near].mean()), 3),
            "accuracy_fair_when_accepted": round(float(near[~known.review.to_numpy()].mean()), 3),
            "per_class": per, "teeth": {"images": len(teeth), "sent_to_review": round(float(teeth.review.mean()), 3),
                                        "answered_other": round(float((teeth.pred == "Other").mean()), 3)}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--handoff", required=True, type=Path)
    ap.add_argument("--external", type=Path)
    args = ap.parse_args()
    h = args.handoff
    bundle = torch.load(h / "xray_model_v3.pth", map_location="cpu", weights_only=False)
    classes, pre = bundle["classes"], bundle["preprocess"]
    models = R / "app" / "models"
    info = {"modality": "XR", "classes": classes, "backbone": bundle["arch"], "image_size": bundle["img_size"],
            "mean": pre["normalize_mean"], "std": pre["normalize_std"], "temperature": round(float(bundle["temperature"]), 4),
            "mirror": False, "review_labels": ["Other"], "experiment": bundle.get("experiment", "")}

    split = {k: pd.read_csv(h / f"split_{k}.csv", dtype={"PatientID": str}) for k in ("train", "val", "test")}
    png = lambda d: [str(h / "png_v2" / f"{f}.png") for f in d.file_id]
    mean, std = (np.array(info[k], np.float32)[:, None, None] for k in ("mean", "std"))

    def notebook(paths):
        """Pictures prepared the way the notebooks prepared them, run in PyTorch."""
        x = np.stack([np.asarray(Image.open(p).convert("L").resize((224, 224), Image.BILINEAR), np.float32)[None].repeat(3, 0) / 255 for p in paths])
        with torch.no_grad():
            return np.concatenate([net(torch.from_numpy((x[i:i + 32] - mean) / std)).numpy() for i in range(0, len(x), 32)]), (x - mean) / std

    # 1. The network, and a check on real pictures that ONNX gives what PyTorch gives
    net = export(bundle, models / "xr.onnx")
    import onnxruntime as ort
    a, x = notebook(png(split["val"])[:32])
    b = ort.InferenceSession(str(models / "xr.onnx")).run(None, {"image": x})[0]
    soft = lambda z: np.exp(z / info["temperature"] - (z / info["temperature"]).max(1, keepdims=True))
    pa, pb = (soft(z) / soft(z).sum(1, keepdims=True) for z in (a, b))
    diff = float(np.abs(pa - pb).max())
    print(f"ONNX against PyTorch on 32 validation pictures: largest difference in a probability {diff:.1e}, same answers: {(a.argmax(1) == b.argmax(1)).all()}")
    assert diff < 1e-3 and (a.argmax(1) == b.argmax(1)).all()
    (models / "xr.json").write_text(json.dumps(info, indent=1), encoding="utf-8")

    from app import scans
    from app.model import Model

    # 2. Review threshold from validation patients
    model = Model("XR")
    val = split["val"]
    pv = model.probabilities(app_logits(model, scans, png(val)), 1)
    vpred = np.array([classes[k] for k in pv.argmax(1)])
    t, rule = threshold(pv.max(1), vpred == val.cls.to_numpy(), vpred == "Other")
    info["review_threshold"], info["review_threshold_rule"] = t, rule
    (models / "xr.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    print(f"Review threshold from {len(val)} validation pictures: {t} ({rule})")

    # 3. Test patients, through the app
    test = split["test"]
    lt = app_logits(model, scans, png(test))
    pt = model.probabilities(lt, 1)
    pred, conf, truth = np.array([classes[k] for k in pt.argmax(1)]), pt.max(1), test.cls.to_numpy()
    ok = pred == truth
    # The same pictures the way the notebook read them (no second brightness stretch), to show the app changes nothing
    nb = notebook(png(test))[0].argmax(1)
    same = float((nb == pt.argmax(1)).mean())
    print(f"App and notebook give the same answer on {same:.1%} of test pictures")

    p_, r_, f_, s_ = precision_recall_fscore_support(truth, pred, labels=classes, zero_division=0)
    body = [c for c in classes if c != "Other"]
    mf1 = lambda y: round(float(f1_score(y, pred, labels=classes, average="macro", zero_division=0)), 3)
    fixes = pd.read_csv(h / "test_label_corrections.csv") if (h / "test_label_corrections.csv").exists() else pd.DataFrame(columns=["file_id", "new"])
    fixed = test.cls.copy()
    fixed[test.file_id.isin(fixes.file_id)] = test.file_id.map(dict(zip(fixes.file_id, fixes.new)))
    metrics = {
        "model": {"backbone": bundle["arch"], "image_size": bundle["img_size"], "recipe": info["experiment"],
                  "train_images": len(split["train"]), "train_patients": int(split["train"].PatientID.nunique()),
                  "validation_images": len(val), "validation_patients": int(val.PatientID.nunique())},
        "test": {"images": len(test), "scans": len(test), "patients": int(test.PatientID.nunique()),
                 "scan_macro_f1": mf1(truth), "scan_macro_f1_95": interval(truth, pred, test.PatientID),
                 "slice_macro_f1": mf1(truth), "accuracy": round(float(ok.mean()), 3),
                 "macro_f1_body_parts_only": round(float(f1_score(truth, pred, labels=body, average="macro", zero_division=0)), 3),
                 "ece": round(ece(conf, ok), 3), "ece_before_calibration": round(ece(model.probabilities(lt * info["temperature"], 1).max(1), ok), 3),
                 "review": review_stats(conf, ok, pred == "Other", t),
                 "same_answer_as_notebook": round(same, 3),
                 "label_sources": {"radiology_residents": len(test)},
                 "label_note": f"Test labels come with the UNIFESP dataset and were made by radiology residents. Six of the {len(test)} look wrong to us; with them corrected the average F1 is {mf1(fixed.to_numpy()):.2f}, but we only checked labels where the model disagreed, so that number flatters the model.",
                 "with_corrected_labels": {"labels_changed": int(len(fixes)), "macro_f1": mf1(fixed.to_numpy()),
                                           "accuracy": round(float((pred == fixed.to_numpy()).mean()), 3)},
                 "per_class": {c: {"precision": round(float(p_[i]), 3), "recall": round(float(r_[i]), 3), "f1": round(float(f_[i]), 3), "images": int(s_[i])}
                               for i, c in enumerate(classes)}}}

    # 4. A public source never used in training
    if args.external:
        metrics["external"] = external(args.external, model, scans, classes, t)
        print("External:", {k: v for k, v in metrics["external"].items() if k not in ("per_class",)})

    # 5. The DICOM header alone, on the same test pictures
    meta = header_baseline(split["train"], test, classes)
    meta["image_model_same_scans"] = {"macro_f1": mf1(truth), "accuracy": round(float(ok.mean()), 3)}

    # 6. Files
    for out in (R / "results" / "XR", R / "app" / "results" / "XR"):
        out.mkdir(parents=True, exist_ok=True)
        (out / "metrics.json").write_text(json.dumps(metrics, indent=1), encoding="utf-8")
        confusion(truth, pred, classes, f"X-ray: {len(test)} test pictures", out / "confusion_scans.png")
        reliability([("Validation", pv.max(1), vpred == val.cls.to_numpy()), ("Test", conf, ok)], "X-ray: confidence", out / "calibration.png")
        failures(png(test), truth, pred, conf, out / "failures.png", "X-ray: the mistakes it was most sure about")
    pd.DataFrame({"file_id": test.file_id, "PatientID": test.PatientID, "label": truth, "pred": pred, "confidence": conf.round(3),
                  "review": (np.round(conf, 2) < t) | (pred == "Other")}).to_csv(R / "results" / "XR" / "test_predictions.csv", index=False)
    for f in (R / "results" / "metadata_comparison.json", R / "app" / "results" / "metadata_comparison.json"):
        d = json.loads(f.read_text(encoding="utf-8"))
        d["XR"] = meta
        f.write_text(json.dumps(d, indent=2), encoding="utf-8")
    print(json.dumps(metrics["test"] | {"per_class": "..."}, indent=1))
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
