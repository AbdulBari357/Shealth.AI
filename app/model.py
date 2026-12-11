"""Run a trained network on a scan and turn its slice answers into one answer per scan."""
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

FRACS = [0.20, 0.35, 0.50, 0.65, 0.80]  # the five slices the scan answer is based on, as in the evaluation
FOLDER = Path(__file__).parent / "models"


def softmax(x):
    e = np.exp(x - x.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def smooth(p, trans, prior):
    """Forward-backward over neighbouring slices. Same function as in training/evaluate.py."""
    e, n = p / prior, len(p)
    f, b = np.zeros_like(p), np.ones_like(p)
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


class Model:
    """models/<modality>.onnx plus models/<modality>.json.

    The JSON needs "classes". Optional: image_size (256), mean and std (when the network does not normalise by itself),
    temperature (1), confidence_temperature (1, applied last), review_threshold (0.6), smoothing with transitions and prior,
    confidence_by_slices {"1": {confidence_temperature, review_threshold}, ...} for scans with fewer than five slices,
    mirror (true: also look at the mirror image, for networks trained with mirrored pictures),
    review_labels (answers that always go to a person, such as an "Other" class for unusual pictures).
    """

    def __init__(self, modality):
        self.info = json.loads((FOLDER / f"{modality.lower()}.json").read_text(encoding="utf-8"))
        self.net = ort.InferenceSession(str(FOLDER / f"{modality.lower()}.onnx"), providers=["CPUExecutionProvider"])
        self.input = self.net.get_inputs()[0].name
        self.classes = self.info["classes"]
        self.size = self.info.get("image_size", 256)
        self.mirror = self.info.get("mirror", True)

    def setting(self, name, default, slices):
        """A picture without neighbours needs its own confidence setting."""
        return self.info.get("confidence_by_slices", {}).get(str(slices), {}).get(name, self.info.get(name, default))

    def logits(self, arrays, mirrored):
        """arrays: list of H x W x 3, 0..1. Returns (logits, maps); maps is None for networks without that output.
        mirrored: also look at the mirror image and average, as in the evaluation."""
        x = []
        for a in arrays:
            im = Image.fromarray((a * 255).astype(np.uint8)).resize((self.size, self.size), Image.BILINEAR)
            x.append(np.asarray(im, np.float32).transpose(2, 0, 1) / 255)
        x = np.stack(x)
        if "mean" in self.info:
            x = (x - np.array(self.info["mean"], np.float32).reshape(1, -1, 1, 1)) / np.array(self.info["std"], np.float32).reshape(1, -1, 1, 1)
        out = self.net.run(None, {self.input: x})
        logits = (out[0] + self.net.run(None, {self.input: x[..., ::-1].copy()})[0]) / 2 if mirrored and self.mirror else out[0]
        return logits, out[1] if len(out) > 1 else None

    def probabilities(self, logits, slices):
        """slices: how many slices the scan answer rests on."""
        p = softmax(logits / self.info.get("temperature", 1.0))
        if self.info.get("smoothing") and len(p) > 1:
            p = smooth(p, np.array(self.info["transitions"]), np.array(self.info["prior"]))
        q = np.clip(p, 1e-9, 1) ** (1 / self.setting("confidence_temperature", 1.0, slices))
        return q / q.sum(1, keepdims=True)


def five(n):
    return sorted({min(n - 1, int(round(f * (n - 1)))) for f in FRACS})


def spread(n, most):
    return sorted(set(np.linspace(0, n - 1, min(n, most)).round().astype(int).tolist()) | set(five(n)))


def heat(m):
    """Evidence for one class on a coarse grid, 0..1."""
    m = np.maximum(m - np.median(m), 0)
    return (m / (m.max() + 1e-6)).round(2).tolist()


def analyse(model, arrays, positions):
    """arrays: {slice number: pixels}. positions: the slices the scan answer uses. Returns (scan answer, slice answers)."""
    nums = sorted(arrays)
    logits, maps = {}, {}
    for group, mirrored in ((positions, True), ([n for n in nums if n not in positions], False)):
        for i in range(0, len(group), 8):
            part = group[i:i + 8]
            l, m = model.logits([arrays[n] for n in part], mirrored)
            logits.update(zip(part, l)), maps.update(zip(part, m if m is not None else []))
    answer_logits, logits = np.stack([logits[n] for n in positions]), np.stack([logits[n] for n in nums])
    shown = model.probabilities(logits, len(positions))
    slices = []
    for r, n in enumerate(nums):
        k = int(shown[r].argmax())
        slices.append({"slice": n, "label": model.classes[k], "confidence": round(float(shown[r, k]), 3), "used": n in positions,
                       "heat": heat(maps[n][k]) if maps else None})

    p = model.probabilities(answer_logits, len(positions))
    votes, counts = np.unique(p.argmax(1), return_counts=True)
    label = model.classes[votes[counts.argmax()]] if counts.max() > len(p) / 2 else "Several"
    confidence = float(p.max(1).mean())
    mean = p.mean(0)
    threshold = model.setting("review_threshold", 0.6, len(positions))
    review = round(confidence, 2) < threshold or label in model.info.get("review_labels", [])
    answer = {"label": label, "confidence": round(confidence, 3), "review": review, "threshold": threshold,
              "scores": [{"label": model.classes[i], "share": round(float(mean[i]), 3)} for i in np.argsort(-mean)[:4] if mean[i] >= 0.01]}
    # Parts seen on at least two neighbouring slices, in scan order
    runs = []
    for s in slices:
        if runs and runs[-1][0] == s["label"]:
            runs[-1][1] += 1
        else:
            runs.append([s["label"], 1])
    answer["covers"] = list(dict.fromkeys(r[0] for r in runs if r[0] != "Several" and (r[1] >= 2 or len(slices) < 4)))
    return answer, slices
