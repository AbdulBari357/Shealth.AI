"""Turn TotalSegmentator MRI scans (NIfTI) into the same five 256 x 256 slices we use for DICOM scans.

Usage: python training/prepare_totalseg_mri.py <folder with sXXXX.nii.gz> <picked scans csv> <output folder>
Data:  TotalSegmentator MRI dataset v3.0.0, Zenodo 22688334, CC BY 4.0. Scans that came from IDC are left out,
       because IDC is our main source and they could be duplicates.
"""
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
from PIL import Image

FRACS, SIZE = [0.20, 0.35, 0.50, 0.65, 0.80], 256


def slices(path):
    """Return (number of slices, function i -> 2D array, plane, (row spacing, column spacing), slice spacing)."""
    img = nib.as_closest_canonical(nib.load(path))  # axes are now x = right, y = front, z = up
    sp = [float(v) for v in img.header.get_zooms()[:3]]
    a = np.asanyarray(img.dataobj).astype(np.float32)
    a = a[..., 0] if a.ndim == 4 else a
    ext = [s * n for s, n in zip(sp, a.shape)]
    # Scans are sliced along their coarsest axis. Near-cubic voxels: along the axis with the fewest slices.
    k = int(np.argmax(sp)) if max(sp) / min(sp) >= 1.2 else int(np.argmin(a.shape))
    if k == 2:
        return a.shape[2], lambda i: a[::-1, ::-1, i].T, "axial", (sp[1], sp[0]), sp[2]
    if k == 0:
        return a.shape[0], lambda i: a[i, ::-1, ::-1].T, "sagittal", (sp[2], sp[1]), sp[0]
    return a.shape[1], lambda i: a[::-1, a.shape[1] - 1 - i, ::-1].T, "coronal", (sp[2], sp[0]), sp[1]


def to_png(a, inplane):
    lo, hi = np.percentile(a, [1, 99])  # MRI has no fixed intensity scale
    im = Image.fromarray((np.clip((a - lo) / (hi - lo + 1e-6), 0, 1) * 255).astype(np.uint8))
    if max(inplane) / min(inplane) > 1.02:  # make pixels square
        u = min(inplane)
        im = im.resize((round(im.width * inplane[1] / u), round(im.height * inplane[0] / u)), Image.BILINEAR)
    s = max(im.size)
    sq = Image.new("L", (s, s))
    sq.paste(im, ((s - im.width) // 2, (s - im.height) // 2))
    return sq.resize((SIZE, SIZE), Image.BILINEAR)


def main(src, picks, out):
    out = Path(out)
    (out / "png").mkdir(parents=True, exist_ok=True)
    rows = []
    for r in pd.read_csv(picks).itertuples():
        path = Path(src) / f"{r.image_id}.nii.gz"
        uid = f"tsmr_{r.image_id}"
        try:
            n, get, plane, inplane, thick = slices(path)
            if n < 5:
                raise ValueError("fewer than 5 slices")
            for f in FRACS:
                i = min(n - 1, round(f * (n - 1)))
                name = f"MR_{uid}_{round(f * 100):02d}.png"
                a = get(i)
                to_png(a, inplane).save(out / "png" / name)
                rows.append(dict(SeriesInstanceUID=uid, PatientID=uid, collection_id="totalsegmentator_mri", Modality="MR",
                                 SeriesDescription=r.st, slice_frac=f, slice_index=i, n_slices=n, plane=plane, png=name,
                                 PixelSpacing=inplane[0], SliceThickness=thick, Rows=a.shape[0], Columns=a.shape[1],
                                 license_short_name="CC BY 4.0", zip="tsmr"))
        except Exception as e:
            print("skipped", r.image_id, e)
    pd.DataFrame(rows).to_csv(out / "tsmr_slices.csv", index=False)
    print(len(rows) // 5, "scans converted")


if __name__ == "__main__":
    main(*sys.argv[1:4])
