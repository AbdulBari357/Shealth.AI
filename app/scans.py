"""Turn uploaded files into scans: DICOM files, ZIP archives of them, or plain JPG and PNG images.

The conversion to pixels is the same as the one used to prepare the training data. Nothing is written to disk and no
patient detail leaves this module except the modality, the series description and the body part tag.
"""
import io
import zipfile
from collections import Counter, defaultdict
from dataclasses import dataclass, field

import numpy as np
import pydicom
from PIL import Image, ImageOps
from pydicom.pixels import apply_modality_lut, apply_voi_lut

CT_WINDOWS = [(-600, 1500), (40, 400), (400, 1800)]  # (centre, width): lung, soft tissue, bone
CT, MR, XR = "CT", "MR", "XR"
KIND = {"CT": CT, "MR": MR, "CR": XR, "DX": XR, "DR": XR, "RG": XR, "XR": XR, "XA": XR, "RF": XR}
ASK_KIND = "JPG and PNG files do not say what kind of scan they show. Choose X-rays, CT or MRI under the upload box and the reading starts."
MAX_UNZIPPED = 3 * 1024 ** 3


@dataclass
class Scan:
    modality: str
    name: str
    count: int
    plane: str = "unknown"
    tag: str = ""             # BodyPartExamined, as typed at the scanner
    details: dict = field(default_factory=dict)
    get: object = None        # function: slice number -> H x W x 3 array, 0..1 (CT: lung, soft tissue, bone)


class Problem(ValueError):
    """Something about the upload that the person can fix. The message is shown to them."""


def pad_square(a):
    h, w = a.shape[:2]
    s = max(h, w)
    out = np.zeros((s, s) + a.shape[2:], a.dtype)
    y, x = (s - h) // 2, (s - w) // 2
    out[y:y + h, x:x + w] = a
    return out


def unpack(files, total=0, inside=0):
    """files: list of (name, bytes). Opens ZIP archives, also one inside another, and skips system files."""
    for name, data in files:
        if not zipfile.is_zipfile(io.BytesIO(data)):
            yield name, data
            continue
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            for i in z.infolist():
                leaf = i.filename.rsplit("/", 1)[-1]
                if i.is_dir() or leaf.startswith(".") or leaf.upper() == "DICOMDIR" or "__MACOSX" in i.filename:
                    continue
                total += i.file_size
                if total > MAX_UNZIPPED:
                    raise Problem("This archive is larger than 3 GB when unpacked. Upload one scan at a time.")
                if i.flag_bits & 1:
                    raise Problem("This archive is password protected. Unpack it first, then upload the files.")
                data = z.read(i)
                if inside < 2 and zipfile.is_zipfile(io.BytesIO(data)):
                    yield from unpack([(i.filename, data)], total, inside + 1)
                else:
                    yield i.filename, data


def group(h, frame, sequence, item):
    """A value that multi-frame files keep per frame, or once for all frames."""
    for where, i in (("PerFrameFunctionalGroupsSequence", frame), ("SharedFunctionalGroupsSequence", 0)):
        try:
            v = h[where][i][sequence][0].get(item)
            if v is not None:
                return v
        except (KeyError, IndexError):
            pass
    return None


def frame_order(h, frames):
    """Multi-frame files list slices in any order and may repeat them over time. Returns (frame numbers along the scan, orientation)."""
    o = [group(h, i, "PlaneOrientationSequence", "ImageOrientationPatient") for i in range(frames)]
    at = [group(h, i, "PlanePositionSequence", "ImagePositionPatient") for i in range(frames)]
    if any(v is None for v in o + at):
        return list(range(frames)), orientation(h)
    o = [tuple(np.round(np.array(v, float), 2)) for v in o]
    main = Counter(o).most_common(1)[0][0]
    normal, places = np.cross(main[:3], main[3:]), {}
    for i in range(frames):
        if o[i] == main:
            places.setdefault(round(float(np.dot(normal, np.array(at[i], float))), 1), i)
    return [places[k] for k in sorted(places)], main


def to_pixels(ds, modality, frame=None):
    a = ds.pixel_array
    if frame is not None:
        a = a[frame]
    if a.ndim == 3:  # colour image
        a = a[..., :3].mean(-1)
    if modality == CT:
        slope, shift = (group(ds, frame or 0, "PixelValueTransformationSequence", k) for k in ("RescaleSlope", "RescaleIntercept"))
        hu = a.astype(np.float32) * float(slope) + float(shift or 0) if slope is not None else apply_modality_lut(a, ds).astype(np.float32)
        a = np.stack([np.clip((hu - (c - w / 2)) / w, 0, 1) for c, w in CT_WINDOWS], -1)
    else:
        if modality == XR:
            a = apply_voi_lut(apply_modality_lut(a, ds), ds)
        a = a.astype(np.float32)
        lo, hi = np.percentile(a, [1, 99])
        a = np.clip((a - lo) / (hi - lo + 1e-6), 0, 1)
        if ds.get("PhotometricInterpretation") == "MONOCHROME1":
            a = 1 - a
        a = np.repeat(a[..., None], 3, -1)
    return pad_square(a)


def orientation(h):
    o = h.get("ImageOrientationPatient")
    if o is None and "SharedFunctionalGroupsSequence" in h:
        try:
            o = h.SharedFunctionalGroupsSequence[0].PlaneOrientationSequence[0].ImageOrientationPatient
        except (AttributeError, IndexError):
            o = None
    return tuple(np.round(np.array(o, float), 2)) if o is not None else None


def plane_of(o):
    return "unknown" if o is None else ["sagittal", "coronal", "axial"][int(np.argmax(np.abs(np.cross(o[:3], o[3:]))))]


def order(slices):
    """Drop scout images, keep the most common orientation, sort along the direction of the scan."""
    s = [d for d in slices if "LOCALIZER" not in [str(x).upper() for x in d.get("ImageType") or []]] or slices
    main = Counter(orientation(d) for d in s).most_common(1)[0][0]
    s = [d for d in s if orientation(d) == main]
    if main is not None and all(d.get("ImagePositionPatient") is not None for d in s):
        normal = np.cross(main[:3], main[3:])
        return sorted(s, key=lambda d: float(np.dot(normal, np.array(d.ImagePositionPatient, float)))), main
    return sorted(s, key=lambda d: int(d.get("InstanceNumber") or 0)), main


def dicom_scan(slices, modality):
    h = slices[0]
    text = lambda k: str(h.get(k) or "").strip()
    number = lambda k: float(h[k].value) if h.get(k) not in (None, "") else None
    spacing = h.get("PixelSpacing") or h.get("ImagerPixelSpacing")
    details = {"rows": int(h.Rows), "columns": int(h.Columns), "pixel_mm": round(float(spacing[0]), 2) if spacing else None,
               "thickness_mm": number("SliceThickness"), "manufacturer": text("Manufacturer")}
    out = dict(modality=modality, name=text("SeriesDescription") or "Series without a description", tag=text("BodyPartExamined"), details=details)
    frames = int(h.get("NumberOfFrames") or 1)
    if frames > 1:
        use, main = frame_order(h, frames)
        return Scan(**out, count=len(use), plane=plane_of(main), get=lambda i: to_pixels(h, modality, use[i]))
    s, main = order(slices)
    return Scan(**out, count=len(s), plane=plane_of(main), get=lambda i: to_pixels(s[i], modality))


def picture_scan(name, im, modality):
    im = ImageOps.exif_transpose(im)
    if im.mode[0] in "IF":  # 16-bit or floating point pictures: use their own range
        a = np.nan_to_num(np.asarray(im, np.float32))
        a = np.repeat(((a - a.min()) / (a.max() - a.min() + 1e-6))[..., None], 3, -1)
    else:
        a = np.asarray(im.convert("RGB"), np.float32) / 255
    if modality != CT:  # brightness as for DICOM files, so a dim picture reads the same
        a = a.mean(-1, keepdims=True)
        lo, hi = np.percentile(a, [1, 99])
        a = np.repeat(np.clip((a - lo) / (hi - lo + 1e-6), 0, 1), 3, -1)
    a = a.astype(np.float32)  # the percentiles are 64-bit and would double the memory of a large picture
    return Scan(modality, name.rsplit("/", 1)[-1], 1, details={"rows": im.height, "columns": im.width}, get=lambda i, a=pad_square(a): a)


def read(files, picture_modality):
    """Return (scans, notes). picture_modality is what plain JPG and PNG files are, since they do not say. When it is
    empty, they are taken to be the same kind as the DICOM files they came with."""
    series, scans, pictures, skipped = defaultdict(list), [], [], Counter()
    for name, data in unpack(files):
        try:
            ds = pydicom.dcmread(io.BytesIO(data), force=data[128:132] != b"DICM" and name.lower().endswith((".dcm", ".ima")))
            if "PixelData" not in ds:
                skipped["without an image"] += 1
            elif not ds.get("Modality"):
                skipped["without a scan type"] += 1
            elif str(ds.Modality) not in KIND:
                skipped[f"of type {ds.get('Modality', 'unknown')}, which this tool does not read"] += 1
            else:
                series[str(ds.get("SeriesInstanceUID", name))].append(ds)
            continue
        except pydicom.errors.InvalidDicomError:
            pass
        try:
            im = Image.open(io.BytesIO(data))
            im.load()
            pictures.append((name, im))
        except Exception:
            skipped["not DICOM, JPG or PNG"] += 1
    for slices in series.values():
        kind = KIND[str(slices[0].Modality)]
        # X-ray views share a series but are separate pictures
        for group in ([s] for s in slices) if kind == XR else [slices]:
            scans.append(dicom_scan(group, kind))
    if pictures and not picture_modality:
        kinds = {s.modality for s in scans}
        if len(kinds) != 1:
            raise Problem(ASK_KIND)
        picture_modality = kinds.pop()
    scans += [picture_scan(name, im, picture_modality) for name, im in pictures]
    notes = [f"Skipped {n} file{'s' if n > 1 else ''} {why}." for why, n in skipped.items()]
    if not scans:
        raise Problem("No readable scan was found. Upload DICOM files, a ZIP of them, or JPG and PNG images." + (" " + " ".join(notes) if notes else ""))
    return sorted(scans, key=lambda s: (-s.count, s.name)), notes
