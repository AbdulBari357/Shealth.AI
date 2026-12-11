"""Train one body part classifier (CT, MR or XR) on 256 x 256 images and export it to ONNX.

python training/train.py --modality CT --manifest training/manifest.csv --images <folder of PNGs> --out results

The manifest needs the columns: png, Modality, PatientID, SeriesInstanceUID, collection_id, slice_frac, label, split
(split is "train" or "test"; rows labelled "Unsure" are ignored). Test rows are never used for training, for choosing
a network, for calibration or for setting the review threshold.
"""
import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold

ORDER = ["Head", "Neck", "Thorax", "Abdomen", "Pelvis", "Extremity", "Spine", "Several", "Breast"]
BACKBONES = ["resnet18.a1_in1k", "tf_efficientnetv2_b0.in1k", "convnext_nano.in12k_ft_in1k"]
DEV = "cuda" if torch.cuda.is_available() else "cpu"
SIZE = 256


def seed_all(s):
    random.seed(s), np.random.seed(s), torch.manual_seed(s)


def load_images(files):
    return torch.from_numpy(np.stack([np.asarray(Image.open(f).convert("RGB").resize((SIZE, SIZE))) for f in files])).permute(0, 3, 1, 2)


class Net(nn.Module):
    """timm network that also returns a coarse map of class scores, so the app can show where the evidence was."""

    def __init__(self, name, n, pretrained=True):
        super().__init__()
        self.body = timm.create_model(name, pretrained=pretrained, num_classes=0, global_pool="")
        self.drop = nn.Dropout(0.2)
        self.fc = nn.Linear(self.body.num_features, n)
        self.norm = nn.LayerNorm(self.body.num_features)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x):  # x: float 0..1, N x 3 x H x W
        f = self.body((x - self.mean) / self.std)
        maps = self.fc(self.norm(f.permute(0, 2, 3, 1))).permute(0, 3, 1, 2)
        return self.fc(self.drop(self.norm(f.mean((2, 3))))), maps


def augment(x, ct):
    """Random geometry and brightness on the GPU. x: float 0..1."""
    n = len(x)
    r = lambda lo, hi: torch.empty(n, device=x.device).uniform_(lo, hi)
    a, s = r(-0.35, 0.35), r(0.75, 1.25)
    flip, vflip = torch.where(r(0, 1) < 0.5, -1.0, 1.0), torch.where(r(0, 1) < 0.08, -1.0, 1.0)  # vflip: patient lying face down
    t = torch.stack([torch.stack([torch.cos(a) * s * flip, -torch.sin(a) * s, r(-0.15, 0.15)], 1),
                     torch.stack([torch.sin(a) * s * flip, torch.cos(a) * s * vflip, r(-0.15, 0.15)], 1)], 1)
    x = F.grid_sample(x, F.affine_grid(t, x.shape, align_corners=False), align_corners=False)
    x = (x.clamp(0, 1) + 1e-6) ** torch.exp(r(-0.45, 0.45)).view(-1, 1, 1, 1)
    x = x * r(0.8, 1.2).view(-1, 1, 1, 1) + r(-0.08, 0.08).view(-1, 1, 1, 1)
    noise = r(0, 1).view(-1, 1, 1, 1) < 0.25
    x = torch.where(noise, x + torch.randn_like(x) * 0.05, x)
    if ct:  # sometimes show one window only, so a plain screenshot of a CT slice also works
        one = x[torch.arange(n), torch.randint(0, 3, (n,), device=x.device)].unsqueeze(1).expand_as(x)
        x = torch.where(r(0, 1).view(-1, 1, 1, 1) < 0.25, one, x)
    for i in torch.nonzero(r(0, 1) < 0.25).flatten().tolist():  # hide a block
        h, w = random.randint(30, 90), random.randint(30, 90)
        y0, x0 = random.randint(0, SIZE - h), random.randint(0, SIZE - w)
        x[i, :, y0:y0 + h, x0:x0 + w] = 0
    return x.clamp(0, 1)


@torch.no_grad()
def predict(model, X, idx, bs=128):
    model.eval()
    out = []
    for i in range(0, len(idx), bs):
        x = X[idx[i:i + bs]].to(DEV).float() / 255
        with torch.autocast(DEV, enabled=DEV == "cuda"):
            p = model(x)[0] + model(x.flip(3))[0]
        out.append((p / 2).float().cpu().numpy())
    out = np.concatenate(out)
    assert np.isfinite(out).all(), "the network returned values that are not numbers"
    return out


def fit(name, X, y, idx, n_cls, ct, epochs, seed=0, bs=48, lr=4e-4):
    seed_all(seed)
    model = Net(name, n_cls).to(DEV)
    count = np.bincount(y[idx], minlength=n_cls).clip(1)
    w = (1 / np.sqrt(count))[y[idx]]  # rarer body parts are drawn more often
    steps = max(1, len(idx) // bs)
    head = [p for n, p in model.named_parameters() if not n.startswith("body")]
    body = [p for n, p in model.named_parameters() if n.startswith("body")]
    opt = torch.optim.AdamW([{"params": body, "lr": lr / 4}, {"params": head, "lr": lr}], weight_decay=0.05)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, [lr / 4, lr], total_steps=epochs * steps, pct_start=0.15)
    scaler = torch.amp.GradScaler(enabled=DEV == "cuda")
    rng = np.random.default_rng(seed)
    ema = timm.utils.ModelEmaV2(model, decay=0.995)
    for ep in range(epochs):
        model.train()
        order, tot = rng.choice(idx, size=steps * bs, p=w / w.sum()), 0.0
        for s in range(steps):
            b = order[s * bs:(s + 1) * bs]
            x, t = augment(X[b].to(DEV).float() / 255, ct), torch.from_numpy(y[b]).to(DEV)
            with torch.autocast(DEV, enabled=DEV == "cuda"):
                loss = F.cross_entropy(model(x)[0], t, label_smoothing=0.05)
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            ema.update(model)
            tot += loss.item()
        print(f"    epoch {ep + 1}/{epochs} loss {tot / steps:.3f}", flush=True) if ep in (0, epochs - 1) else None
    return ema.module


def fit_temperature(logits, y):
    """The single number that makes the confidence match how often the network is right (lowest log loss)."""
    L, t = torch.tensor(logits), torch.tensor(y)
    return float(min(np.geomspace(0.25, 4, 200), key=lambda T: F.cross_entropy(L / T, t).item()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modality", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--out", default="results")
    ap.add_argument("--epochs", type=int, default=14)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--backbones", nargs="*", default=BACKBONES)
    ap.add_argument("--limit", type=int, help="quick test on this many patients")
    a = ap.parse_args()
    t0, out = time.time(), Path(a.out) / a.modality
    out.mkdir(parents=True, exist_ok=True)

    d = pd.read_csv(a.manifest, low_memory=False)
    d = d[(d.Modality == a.modality) & (d.label != "Unsure")]
    if a.limit:
        d = d[d.PatientID.isin(d.PatientID.drop_duplicates().sample(a.limit, random_state=0))]
    d = d.reset_index(drop=True)
    classes = [c for c in ORDER if c in set(d.label)] + sorted(set(d.label) - set(ORDER))
    y, n = d.label.map({c: i for i, c in enumerate(classes)}).to_numpy(), len(classes)
    tr, te = np.flatnonzero(d.split == "train"), np.flatnonzero(d.split == "test")
    assert not set(d.PatientID[tr]) & set(d.PatientID[te]), "a patient is in both train and test"
    X = load_images([Path(a.images) / p for p in d.png])
    print(f"{a.modality}: {len(tr)} training and {len(te)} test images, classes {classes}, device {DEV}", flush=True)

    f1 = lambda t, p: f1_score(t, p, labels=sorted(set(t)), average="macro")
    groups = d.PatientID.to_numpy()[tr]
    folds = list(StratifiedGroupKFold(a.folds, shuffle=True, random_state=42).split(tr, y[tr], groups))

    # 1. Choose the network on two folds
    scores = {}
    for b in a.backbones if len(a.backbones) > 1 else []:
        s = []
        for k, (i, j) in enumerate(folds[:2]):
            s.append(f1(y[tr[j]], predict(fit(b, X, y, tr[i], n, a.modality == "CT", a.epochs, k), X, tr[j]).argmax(1)))
        scores[b] = float(np.mean(s))
        print(f"  {b}: macro-F1 {scores[b]:.3f} ({(time.time() - t0) / 60:.0f} min)", flush=True)
    best = max(scores, key=scores.get) if scores else a.backbones[0]

    # 2. Full cross-validation by patient: gives honest predictions for calibration
    oof = np.zeros((len(tr), n), np.float32)
    for k, (i, j) in enumerate(folds):
        assert not set(groups[i]) & set(groups[j])
        oof[j] = predict(fit(best, X, y, tr[i], n, a.modality == "CT", a.epochs, k), X, tr[j])
        print(f"  fold {k + 1}: macro-F1 {f1(y[tr[j]], oof[j].argmax(1)):.3f}", flush=True)
    T = fit_temperature(oof, y[tr])

    # 3. Harder test of generalisation: whole source collections held out
    coll = d.collection_id.to_numpy()[tr]
    ood = np.full((len(tr), n), np.nan, np.float32)
    if len(set(coll)) >= a.folds:
        for k, (i, j) in enumerate(GroupKFold(a.folds).split(tr, y[tr], coll)):
            ood[j] = predict(fit(best, X, y, tr[i], n, a.modality == "CT", a.epochs, k), X, tr[j])
        print(f"  unseen collections: macro-F1 {f1(y[tr], ood.argmax(1)):.3f}", flush=True)

    # 4. Final network on all training patients, then the test set once
    model = fit(best, X, y, tr, n, a.modality == "CT", a.epochs, 0)
    test = predict(model, X, te) if len(te) else np.zeros((0, n), np.float32)

    def table(idx, logits, kind):
        t = d.loc[idx, ["png", "SeriesInstanceUID", "PatientID", "collection_id", "slice_frac", "label"]].copy()
        t["kind"] = kind
        t[[f"logit_{c}" for c in classes]] = logits
        return t
    parts = [table(tr, oof, "cv"), table(te, test, "test")] + ([table(tr, ood, "unseen_collection")] if not np.isnan(ood).any() else [])
    pd.concat(parts).to_csv(out / "predictions.csv", index=False)

    model = model.cpu().float().eval()
    torch.save({k: v.half() if v.is_floating_point() else v for k, v in model.state_dict().items()}, out / "weights_fp16.pt")
    torch.onnx.export(model, torch.rand(2, 3, SIZE, SIZE), str(out / f"{a.modality.lower()}.onnx"), input_names=["image"],
                      output_names=["logits", "maps"], dynamic_axes={"image": {0: "n"}, "logits": {0: "n"}, "maps": {0: "n"}},
                      opset_version=17, dynamo=False)
    meta = dict(modality=a.modality, classes=classes, backbone=best, backbone_scores=scores, temperature=T, image_size=SIZE,
                epochs=a.epochs, train_images=len(tr), train_patients=int(d.PatientID[tr].nunique()),
                test_images=len(te), test_patients=int(d.PatientID[te].nunique()), minutes=round((time.time() - t0) / 60, 1))
    (out / f"{a.modality.lower()}.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
