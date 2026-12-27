"""Web server: one page, one endpoint that reads a scan, and the test results."""
import base64
import io
import json
import logging
import time
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image

from . import scans
from .model import FOLDER, Model, analyse, five, spread

HERE = Path(__file__).parent
SAMPLES, RESULTS = HERE / "samples", HERE / "results"
MAX_UPLOAD, MAX_SCANS = 1024 ** 3, 12
TAGS = {"HEAD": "Head", "BRAIN": "Head", "SKULL": "Head", "NECK": "Neck", "HEADNECK": "Neck", "CHEST": "Thorax", "LUNG": "Thorax", "THORAX": "Thorax", "HEART": "Thorax",
        "ABDOMEN": "Abdomen", "LIVER": "Abdomen", "KIDNEY": "Abdomen", "PANCREAS": "Abdomen", "COLON": "Abdomen", "STOMACH": "Abdomen", "PELVIS": "Pelvis", "PROSTATE": "Pelvis",
        "BLADDER": "Pelvis", "UTERUS": "Pelvis", "OVARY": "Pelvis", "CERVIX": "Pelvis", "RECTUM": "Pelvis", "EXTREMITY": "Extremity", "LEG": "Extremity", "ARM": "Extremity",
        "SPINE": "Spine", "LSPINE": "Spine", "TSPINE": "Spine", "CSPINE": "Spine", "BREAST": "Breast", "SHOULDER": "Shoulder", "HAND": "Hand", "KNEE": "Knee", "FOOT": "Foot"}
LIMBS = ("Arm", "Hand", "Shoulder", "Knee", "Leg", "Foot")
# X-ray body parts are finer than CT and MRI ones. Terms from the DICOM list of BodyPartExamined values, plus common ones.
XR_TAGS = {**{k: ("Skull",) for k in ("SKULL", "HEAD", "BRAIN", "SINUS", "FACE", "JAW", "MANDIBLE", "ORBIT", "NOSE", "TMJ")},
           **{k: ("Spine",) for k in ("SPINE", "CSPINE", "TSPINE", "LSPINE", "SSPINE", "WHOLESPINE", "COCCYX", "SACRUM", "NECK")},
           **{k: ("Chest",) for k in ("CHEST", "THORAX", "LUNG", "RIB", "RIBS", "CLAVICLE", "HEART", "STERNUM")},
           **{k: ("Abdomen",) for k in ("ABDOMEN", "ABD", "KUB")}, **{k: ("Pelvis",) for k in ("PELVIS", "HIP", "SIJOINT")},
           **{k: ("Shoulder",) for k in ("SHOULDER", "SCAPULA")}, **{k: ("Arm",) for k in ("ARM", "ELBOW", "FOREARM", "HUMERUS", "UPPERARM")},
           **{k: ("Hand",) for k in ("HAND", "WRIST", "FINGER", "THUMB")}, **{k: ("Knee",) for k in ("KNEE", "PATELLA")},
           **{k: ("Leg",) for k in ("LEG", "LOWERLEG", "FEMUR", "TIBIA", "FIBULA", "THIGH")},
           **{k: ("Foot",) for k in ("FOOT", "ANKLE", "TOE", "HEEL", "CALCANEUS")}, "EXTREMITY": LIMBS, "LOWLIMB": ("Knee", "Leg", "Foot"), "UPPLIMB": ("Arm", "Hand", "Shoulder")}

log = logging.getLogger("uvicorn.error")
app = FastAPI(title="Anomate - Body Part Recognition", docs_url="/api/docs", openapi_url="/api/openapi.json")


@app.middleware("http")
async def fresh_page(request, call_next):
    """Make browsers check for a newer page, script and style sheet on every load, so a rebuild shows at once."""
    response = await call_next(request)
    if not request.url.path.startswith(("/api", "/samples", "/results")):
        response.headers["Cache-Control"] = "no-cache"
    return response
models = {m: Model(m) for m in (scans.CT, scans.MR, scans.XR) if (FOLDER / f"{m.lower()}.onnx").exists()}


def picture(a, modality):
    """JPEG for the viewer. CT slices carry their three windows stacked from top to bottom."""
    g = (a * 255).astype(np.uint8)
    size = min(512, g.shape[0])
    parts = [Image.fromarray(g[..., c]).resize((size, size), Image.LANCZOS) for c in (range(3) if modality == scans.CT else [1])]
    sheet = Image.new("L", (size, size * len(parts)))
    for i, p in enumerate(parts):
        sheet.paste(p, (0, i * size))
    buf = io.BytesIO()
    sheet.save(buf, "JPEG", quality=86)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def compare_tag(tag, answer, modality):
    """Does the body part typed into the file fit the answer? Tags such as CHESTABDPELVIS name several parts."""
    key = tag.upper().replace(" ", "").replace("_", "").replace("-", "")
    chest = "Chest" if modality == scans.XR else "Thorax"
    if modality == scans.XR and key in XR_TAGS:
        meant = set(XR_TAGS[key])
    elif modality != scans.XR and key in TAGS:
        meant = {TAGS[key]}
    else:
        meant = {part for word, part in (("CHEST", chest), ("ABD", "Abdomen"), ("PELVIS", "Pelvis")) if word in key}
    if not tag:
        return {"tag": "", "state": "missing"}
    if not meant:
        return {"tag": tag, "state": "unknown"}
    if answer["label"] == "Other":  # the picture is not a standard view, so there is nothing to compare
        return {"tag": tag, "state": "unchecked"}
    fits = answer["label"] in meant or answer["label"] == "Several" and (len(meant) > 1 or meant & set(answer["covers"]))
    return {"tag": tag, "state": "agrees" if fits else "differs"}


def read_scan(s, most):
    out = {"name": s.name, "modality": s.modality, "slices_total": s.count, "plane": s.plane, "details": s.details}
    model = models.get(s.modality)
    if not model:
        return {**out, "error": "The X-ray model has not been added to this build yet." if s.modality == scans.XR else f"There is no {s.modality} model in this build."}
    try:
        use = five(s.count)
        arrays = {n: s.get(n) for n in spread(s.count, most)}
        # Empty slices at the ends of a scan show no body part, so they get no vote
        filled = {n: a for n, a in arrays.items() if (a[..., 1] > 0.05).mean() > 0.005}
        if not filled:
            return {**out, "error": "The images in this series are empty, so there is no body part to find."}
        arrays, use = filled, [n for n in use if n in filled] or list(filled)
    except Exception as e:
        log.warning("could not read pixels: %s", type(e).__name__)
        return {**out, "error": "The images in this series could not be decoded."}
    answer, slices = analyse(model, arrays, use)
    for x in slices:
        x["image"] = picture(arrays[x["slice"]], s.modality)
    return {**out, "answer": answer, "slices": slices, "tag": compare_tag(s.tag, answer, s.modality)}


def run(files, kind):
    t = time.time()
    try:
        found, notes = scans.read(files, kind)
    except scans.Problem as e:
        raise HTTPException(422, str(e))
    if len(found) > MAX_SCANS:
        notes.append(f"Found {len(found)} scans. Showing the {MAX_SCANS} with the most images.")
        found = found[:MAX_SCANS]
    most = 24 if len(found) <= 4 else 12
    return {"scans": [read_scan(s, most) for s in found], "notes": notes, "seconds": round(time.time() - t, 1)}


@app.post("/api/scans")
def upload(files: list[UploadFile] = File(...), picture_type: str = Form("")):
    if picture_type and picture_type not in (scans.CT, scans.MR, scans.XR):
        raise HTTPException(422, "picture_type must be CT, MR or XR.")
    if sum(f.size or 0 for f in files) > MAX_UPLOAD:
        raise HTTPException(413, "This upload is larger than 1 GB. Upload one scan at a time.")
    return run([(f.filename or "file", f.file.read()) for f in files], picture_type)


@app.get("/api/samples")
def samples():
    f = SAMPLES / "samples.json"
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else []


@app.post("/api/samples/{name}")
def sample(name: str):
    s = next((s for s in samples() if s["id"] == name), None)
    if not s:
        raise HTTPException(404, "There is no such sample.")
    return run([(s["file"], (SAMPLES / s["file"]).read_bytes())], s["modality"])


@app.get("/api/results")
def results():
    out = {}
    for m in (scans.CT, scans.MR, scans.XR):
        f = RESULTS / m / "metrics.json"
        if f.exists():
            out[m] = json.loads(f.read_text(encoding="utf-8"))
    f = RESULTS / "metadata_comparison.json"
    if f.exists():
        out["metadata"] = json.loads(f.read_text(encoding="utf-8"))
    return out


@app.get("/api/health")
def health():
    return {"ok": bool(models), "models": {m: {"classes": v.classes, "network": v.info.get("backbone")} for m, v in models.items()}}


@app.exception_handler(Exception)
def failed(_, e):
    log.exception("request failed", exc_info=e)
    return JSONResponse({"detail": "Something went wrong while reading this scan."}, 500)


if RESULTS.exists():
    app.mount("/results", StaticFiles(directory=RESULTS), name="results")
if SAMPLES.exists():
    app.mount("/samples", StaticFiles(directory=SAMPLES), name="samples")
app.mount("/", StaticFiles(directory=HERE / "web", html=True), name="web")
