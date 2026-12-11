"""Score the saved predictions. No GPU needed, so it can be re-run whenever a label is corrected.

python training/evaluate.py --results results --images <folder of PNGs>

For each modality it writes results/<MOD>/metrics.json and the figures, and it adds the calibration, the review
threshold and the slice-order model to the JSON file the app reads. All three are fitted on training patients only.
The confidence and the threshold use two held-out predictions for every training patient: one from a model that knew
the patient's data source and one from a model that did not, because the app will meet both familiar and unfamiliar
hospitals. They change how sure the model says it is, never its answer.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support

R = Path(__file__).resolve().parent.parent
INK, GREEN, TEAL, RUST, GRID = "#0f2421", "#0b4a45", "#3f9c8c", "#a8321a", "#d3dfdc"
GREENS = LinearSegmentedColormap.from_list("greens", ["#f5faf9", "#9fcdc4", GREEN])
NAME = {"CT": "CT", "MR": "MRI", "XR": "X-ray"}
plt.rcParams.update({"font.size": 10, "font.family": ["Arial", "DejaVu Sans"], "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "savefig.bbox": "tight", "axes.edgecolor": "#7d9690", "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 160})


def softmax(x):
    e = np.exp(x - x.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def smooth(p, trans, prior):
    """Forward-backward over the slices of one scan: a lone odd slice between two sure ones is pulled back in line."""
    e = p / prior
    n, f, b = len(p), np.zeros_like(p), np.ones_like(p)
    f[0] = prior * e[0]
    f[0] /= f[0].sum()
    for i in range(1, n):
        f[i] = e[i] * (f[i - 1] @ trans)
        f[i] /= f[i].sum()
    for i in range(n - 2, -1, -1):
        b[i] = trans @ (e[i + 1] * b[i + 1])
        b[i] /= b[i].sum()
    q = f * b
    return q / q.sum(1, keepdims=True)


def soften(p, t):
    """Same order of answers, different confidence."""
    q = np.clip(p, 1e-9, 1) ** (1 / t)
    return q / q.sum(1, keepdims=True)


def scan_label(labels, names):
    """One answer per scan: the body part on most slices, or "Several" when none covers more than half."""
    v, c = np.unique(labels, return_counts=True)
    return names[v[c.argmax()]] if c.max() > len(labels) / 2 else "Several"


def ece(conf, ok, bins=10):
    b = np.clip((conf * bins).astype(int), 0, bins - 1)
    return float(sum(abs(conf[b == i].mean() - ok[b == i].mean()) * (b == i).mean() for i in range(bins) if (b == i).any()))


def macro(t, p):
    return f1_score(t, p, labels=sorted(set(t)), average="macro", zero_division=0)


def interval(t, p, group, reps=1000):
    """95% interval from resampling whole patients."""
    rng, g = np.random.default_rng(0), pd.Series(range(len(t))).groupby(np.asarray(group)).apply(np.array).to_list()
    t, p, s = np.asarray(t), np.asarray(p), []
    for _ in range(reps):
        i = np.concatenate([g[k] for k in rng.integers(0, len(g), len(g))])
        s.append(macro(t[i], p[i]))
    return [round(float(v), 3) for v in np.percentile(s, [2.5, 97.5])]


def scans(d, probs, classes):
    rows = []
    for uid, g in d.assign(row=range(len(d))).sort_values("slice_frac").groupby("SeriesInstanceUID"):
        p = probs[g.row]
        rows.append(dict(uid=uid, patient=g.PatientID.iloc[0], truth=scan_label(g.label.to_numpy(), {c: c for c in classes}),
                         pred=scan_label(p.argmax(1), dict(enumerate(classes))), conf=round(float(p.max(1).mean()), 2)))  # whole percent, as the app shows it
    return pd.DataFrame(rows)


def confusion(t, p, names, title, path):
    m = confusion_matrix(t, p, labels=names)
    share = m / m.sum(1, keepdims=True).clip(1)
    fig, ax = plt.subplots(figsize=(6.6, 5.6))
    ax.imshow(share, cmap=GREENS, vmin=0, vmax=1)
    for i in range(len(names)):
        for j in range(len(names)):
            if m[i, j]:
                ax.text(j, i, m[i, j], ha="center", va="center", color="white" if share[i, j] > 0.55 else INK, fontsize=9)
    ax.set_xticks(range(len(names)), names, rotation=40, ha="right"), ax.set_yticks(range(len(names)), names)
    ax.set_xlabel("Model's answer"), ax.set_ylabel("True body part"), ax.set_title(title, loc="left", fontsize=11, fontweight="bold")
    fig.tight_layout(), fig.savefig(path), plt.close(fig)


def reliability(sets, title, path):
    fig, ax = plt.subplots(figsize=(4.8, 4.4))
    ax.plot([0, 1], [0, 1], color="#7d9690", lw=1, ls="--")
    for (name, conf, ok), col in zip(sets, ("#9db3ae", GREEN)):
        b = np.clip((conf * 10).astype(int), 0, 9)
        xy = [(conf[b == i].mean(), ok[b == i].mean()) for i in range(10) if (b == i).sum() >= 5]
        ax.plot(*zip(*xy), marker="o", ms=5, color=col, label=f"{name} (ECE {ece(conf, ok):.3f})")
    ax.set(xlabel="Confidence", ylabel="Share correct", xlim=(0, 1.02), ylim=(0, 1.02))
    ax.set_title(title, loc="left", fontsize=11, fontweight="bold"), ax.legend(frameon=False, loc="lower right"), ax.grid(color=GRID, lw=0.6)
    fig.tight_layout(), fig.savefig(path), plt.close(fig)


def failures(d, pred, conf, images, path, title):
    w = d.assign(pred=pred, conf=conf)
    w = w[w.pred != w.label].sort_values("conf", ascending=False).drop_duplicates("SeriesInstanceUID").head(12)
    if not len(w):
        return
    rows = 1 if len(w) <= 6 else 2
    fig, axes = plt.subplots(rows, 6, figsize=(12, 2.7 * rows), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, r in zip(axes.flat, w.itertuples()):
        im = np.asarray(Image.open(Path(images) / r.png).convert("RGB"))
        ax.imshow(im[..., 1], cmap="gray")
        ax.set_title(f"said {r.pred} ({r.conf:.0%})\nlabel {r.label}", fontsize=8.5, color=INK)
    fig.suptitle(title, x=0.01, ha="left", fontsize=11, fontweight="bold")
    fig.tight_layout(), fig.savefig(path), plt.close(fig)


def run(mod, res, man, images):
    out = res / mod
    meta = json.loads((out / f"{mod.lower()}.json").read_text())
    P, classes = pd.read_csv(out / "predictions.csv"), meta["classes"]
    k = {c: i for i, c in enumerate(classes)}
    # Labels may have been corrected since training: always take them from the manifest
    P = P.drop(columns="label").merge(man[["png", "label", "label_source", "plane", "confidence"]], on="png")
    P = P[P.label.isin(k)]
    L = P[[f"logit_{c}" for c in classes]].to_numpy()
    prob = softmax(L / meta["temperature"])
    cv, te = (P.kind == "cv").to_numpy(), (P.kind == "test").to_numpy()

    # Slice-order model from the training labels
    trans, prior = np.ones((len(classes),) * 2), np.bincount(P.label[cv].map(k), minlength=len(classes)) + 1.0
    for _, g in P[cv].sort_values("slice_frac").groupby("SeriesInstanceUID"):
        s = g.label.map(k).to_numpy()
        np.add.at(trans, (s[:-1], s[1:]), 1), np.add.at(trans, (s[1:], s[:-1]), 1)
    trans, prior = trans / trans.sum(1, keepdims=True), prior / prior.sum()

    def smoothed(mask):
        q = prob[mask].copy()
        for _, g in P[mask].assign(row=range(mask.sum())).sort_values("slice_frac").groupby("SeriesInstanceUID"):
            q[g.row] = smooth(q[g.row], trans, prior)
        return q
    names, res_ = np.array(classes), {}
    scv = smoothed(cv)
    use = macro(P.label[cv], names[scv.argmax(1)]) > macro(P.label[cv], names[prob[cv].argmax(1)])
    answers = lambda m: smoothed(m) if use else prob[m]

    # Confidence and review threshold: the lowest confidence at which the accepted scans are at least 97% right
    new = (P.kind == "unseen_collection").to_numpy()
    P.loc[new, "SeriesInstanceUID"] += "/new"  # the same scan is in cv too: keep the two apart
    ref = cv | new
    q, y = answers(ref), P.label[ref].map(k).to_numpy()
    ct = float(min(np.geomspace(0.5, 5, 200), key=lambda t: -np.log(soften(q, t)[np.arange(len(y)), y] + 1e-9).mean()))
    final = lambda m: soften(answers(m), ct)
    s = scans(P[ref].reset_index(drop=True), final(ref), classes)
    thr = next((t for t in np.arange(40, 99) / 100 if (a := s[s.conf >= t]).shape[0] and (a.truth == a.pred).mean() >= 0.97), 0.95)

    # Fewer than five slices: no or few neighbours to lean on, so the confidence needs its own setting. A scan of n slices is
    # imitated with n of the five, and n = 1 treats every slice as a scan of its own.
    def short(mask, n):
        d = P[mask].assign(prob=list(prob[mask])).sort_values(["SeriesInstanceUID", "slice_frac"])
        place = d.groupby("SeriesInstanceUID").cumcount()
        if n == 1:
            d["SeriesInstanceUID"] = d.SeriesInstanceUID + "/" + place.astype(str)
        else:
            d = d[place.isin({2: [1, 3], 3: [0, 2, 4], 4: [0, 1, 3, 4]}[n])]
        d = d.reset_index(drop=True)
        q = np.stack(d.prob)
        if use and n > 1:
            for _, g in d.groupby("SeriesInstanceUID"):
                q[g.index] = smooth(q[g.index], trans, prior)
        return d, q
    by_count, single = {}, {}
    for n in (1, 2, 3, 4):
        d, q = short(ref, n)
        y = d.label.map(k).to_numpy()
        t_ = float(min(np.geomspace(0.5, 5, 200), key=lambda t: -np.log(soften(q, t)[np.arange(len(y)), y] + 1e-9).mean()))
        s = scans(d, soften(q, t_), classes)
        h = next((t for t in np.arange(40, 99) / 100 if (a := s[s.conf >= t]).shape[0] and (a.truth == a.pred).mean() >= 0.97), 0.95)
        by_count[str(n)] = dict(confidence_temperature=round(t_, 3), review_threshold=round(float(h), 2))
        if te.any():
            d, q = short(te, n)
            s = scans(d, soften(q, t_), classes)
            ok, kept = (s.truth == s.pred).to_numpy(float), s[s.conf >= h]
            single[str(n)] = dict(scans=len(s), accuracy=round(float(ok.mean()), 3), mean_confidence=round(float(s.conf.mean()), 3), ece=round(ece(s.conf.to_numpy(), ok), 3), threshold=round(float(h), 2),
                                  sent_to_review=round(1 - len(kept) / len(s), 3), accuracy_when_accepted=round(float((kept.truth == kept.pred).mean()), 3))
            print(f"{mod} test with {n} slice(s): {single[str(n)]}, confidence temperature {t_:.2f}")

    for name, m in (("cross_validation", cv), ("unseen_collection", new), ("test", te)):
        if not m.any():
            continue
        d, q = P[m].reset_index(drop=True), final(m)
        t, p, raw = d.label.to_numpy(), names[q.argmax(1)], names[prob[m].argmax(1)]
        s = scans(d, q, classes)
        kept = s[s.conf >= thr]
        merge = lambda a: np.where(np.isin(a, ["Neck", "Spine"]), "Neck or spine", a)
        ok = (t == p).astype(float)
        res_[name] = dict(
            images=len(d), scans=len(s), patients=int(d.PatientID.nunique()),
            slice_macro_f1=round(macro(t, p), 3), slice_macro_f1_95=interval(t, p, d.PatientID), slice_accuracy=round(float(ok.mean()), 3),
            slice_macro_f1_without_smoothing=round(macro(t, raw), 3),
            scan_macro_f1=round(macro(s.truth, s.pred), 3), scan_macro_f1_95=interval(s.truth, s.pred, s.patient), scan_accuracy=round(float((s.truth == s.pred).mean()), 3),
            scan_macro_f1_neck_spine_merged=round(macro(merge(s.truth), merge(s.pred)), 3),
            ece=round(ece(q.max(1), ok), 3), ece_before_calibration=round(ece(softmax(L[m]).max(1), (raw == t).astype(float)), 3),
            review=dict(threshold=round(float(thr), 2), sent_to_review=round(1 - len(kept) / len(s), 3), accuracy_when_accepted=round(float((kept.truth == kept.pred).mean()), 3) if len(kept) else None),
            label_sources=d.label_source.value_counts().to_dict(),
            per_class={c: dict(precision=round(float(a), 3), recall=round(float(b), 3), f1=round(float(f), 3), images=int(n))
                       for c, a, b, f, n in zip(classes, *precision_recall_fscore_support(t, p, labels=classes, zero_division=0)) if n})
        if name == "test":
            present = [c for c in classes if c in set(t) | set(p)]
            confusion(t, p, present, f"{NAME[mod]}: test slices", out / "confusion_slices.png")
            confusion(s.truth, s.pred, [c for c in classes if c in set(s.truth) | set(s.pred)], f"{NAME[mod]}: test scans", out / "confusion_scans.png")
            reliability([("before", softmax(L[m]).max(1), (raw == t).astype(float)), ("after", q.max(1), ok)], f"{NAME[mod]}: is the confidence honest?", out / "calibration.png")
            failures(d, p, q.max(1), images, out / "failures.png", f"{NAME[mod]}: most confident mistakes on the test set")
            by_source = pd.concat([P[new][["png", "label", "collection_id", "plane"]].reset_index(drop=True), pd.Series(names[final(new).argmax(1)], name="pred")], axis=1) if new.any() else None
            if by_source is not None:
                by_source.to_csv(out / "unseen_sources.csv", index=False)
            s.to_csv(out / "test_scans.csv", index=False)
            d.assign(pred=p, conf=q.max(1).round(4))[["png", "SeriesInstanceUID", "label", "label_source", "pred", "conf"]].to_csv(out / "test_slices.csv", index=False)
    if "test" in res_:
        res_["test"]["fewer_slices"] = single
    (out / "metrics.json").write_text(json.dumps(dict(model={k_: meta[k_] for k_ in ("backbone", "backbone_scores", "image_size", "epochs", "train_images", "train_patients", "minutes") if k_ in meta}, **res_), indent=2))
    meta.update(review_threshold=round(float(thr), 2), smoothing=bool(use), confidence_temperature=round(ct, 3), confidence_by_slices=by_count, transitions=trans.round(5).tolist(), prior=prior.round(5).tolist(),
                test_scan_macro_f1=res_["test"]["scan_macro_f1"] if "test" in res_ else None)
    (out / f"{mod.lower()}.json").write_text(json.dumps(meta, indent=2))
    for n_, r in res_.items():
        print(f"{mod} {n_:18} slice F1 {r['slice_macro_f1']} {r['slice_macro_f1_95']}  scan F1 {r['scan_macro_f1']} {r['scan_macro_f1_95']}  acc {r['scan_accuracy']}  ECE {r['ece']}  review {r['review']}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--images", required=True)
    ap.add_argument("--manifest", default=str(R / "training/manifest.csv"))
    a = ap.parse_args()
    man = pd.read_csv(a.manifest, low_memory=False)
    for column, value in (("label_source", "dataset"), ("plane", ""), ("confidence", "")):
        man[column] = man[column].fillna(value) if column in man else value
    for j in sorted(Path(a.results).glob("*/predictions.csv")):
        if j.parent.name not in set(man.Modality):
            continue
        run(j.parent.name, Path(a.results), man, a.images)
