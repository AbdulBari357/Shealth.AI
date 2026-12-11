"""Run inside the container, so the same decoders are used as in the app:

docker compose run --rm --user root -v ./tests:/srv/tests app sh -c "pip install -q pytest httpx && python -m pytest -q tests"
"""
import io
import zipfile

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image
from pydicom.dataset import Dataset, FileMetaDataset
from pydicom.uid import CTImageStorage, ExplicitVRLittleEndian, JPEG2000Lossless, RLELossless, generate_uid

from app import scans
from app.main import app, compare_tag, models

client = TestClient(app)


def dicom(z=0.0, series="1.2.3", modality="CT", pixels=None, syntax=None, **tags):
    d = Dataset()
    d.file_meta = FileMetaDataset()
    d.file_meta.TransferSyntaxUID, d.file_meta.MediaStorageSOPClassUID = ExplicitVRLittleEndian, CTImageStorage
    d.file_meta.MediaStorageSOPInstanceUID = d.SOPInstanceUID = generate_uid()
    d.SOPClassUID, d.SeriesInstanceUID, d.Modality = CTImageStorage, series, modality
    a = np.full((64, 64), 1024, np.uint16) if pixels is None else pixels.astype(np.uint16)
    d.Rows, d.Columns, d.SamplesPerPixel, d.PhotometricInterpretation = *a.shape, 1, "MONOCHROME2"
    d.BitsAllocated, d.BitsStored, d.HighBit, d.PixelRepresentation = 16, 16, 15, 0
    d.RescaleSlope, d.RescaleIntercept = 1, -1024
    d.ImageOrientationPatient, d.ImagePositionPatient = [1, 0, 0, 0, 1, 0], [0, 0, z]
    for k, v in tags.items():
        setattr(d, k, v)
    d.PixelData = a.tobytes()
    if syntax:
        d.compress(syntax, generate_instance_uid=False)
    buf = io.BytesIO()
    d.save_as(buf, enforce_file_format=True)
    return buf.getvalue()


def only(files, kind="XR"):
    found, _ = scans.read(files, kind)
    assert len(found) == 1
    return found[0]


def test_slices_are_sorted_by_position_not_by_name():
    s = only([(f"{i}.dcm", dicom(z, pixels=np.full((8, 8), 1024 + z))) for i, z in enumerate((20, 0, 10))])
    middle = [float(s.get(i)[4, 4, 1]) for i in range(3)]
    assert s.count == 3 and s.plane == "axial" and middle == sorted(middle)


def test_ct_windows():
    a = only([("a.dcm", dicom())]).get(0)[32, 32]  # 0 HU, water
    assert a == pytest.approx([0.9, 0.4, 0.278], abs=0.01)


def test_monochrome1_is_inverted():
    ramp = np.tile(np.arange(64), (64, 1)) * 10
    kw = dict(modality="DX", pixels=ramp, RescaleIntercept=0)
    normal, inverted = (only([("a.dcm", dicom(PhotometricInterpretation=p, **kw))]).get(0) for p in ("MONOCHROME2", "MONOCHROME1"))
    assert normal[5, 60, 0] > 0.9 and inverted[5, 60, 0] < 0.1


@pytest.mark.parametrize("syntax", [JPEG2000Lossless, RLELossless])
def test_compressed_files(syntax):
    ramp = np.tile(np.arange(64), (64, 1)) * 30
    assert np.allclose(only([("a.dcm", dicom(pixels=ramp, syntax=syntax))]).get(0), only([("a.dcm", dicom(pixels=ramp))]).get(0))


def test_x_ray_views_stay_separate_and_wide_pictures_are_padded():
    found, _ = scans.read([(f"{i}.dcm", dicom(modality="CR", pixels=np.random.randint(0, 900, (20, 40)))) for i in range(2)], "XR")
    assert [s.count for s in found] == [1, 1] and found[0].get(0).shape == (40, 40, 3)


def test_bad_uploads_get_a_clear_message():
    r = client.post("/api/scans", files={"files": ("notes.txt", b"hello")})
    assert r.status_code == 422 and "No readable scan" in r.json()["detail"]
    assert client.post("/api/samples/nope").status_code == 404


@pytest.mark.parametrize("tag, label, state", [("CHEST", "Thorax", "agrees"), ("CHESTABDPELVIS", "Abdomen", "agrees"), ("SHOULDER", "Spine", "differs"), ("", "Head", "missing"), ("TOTAL", "Head", "unknown")])
def test_tag_comparison(tag, label, state):
    assert compare_tag(tag, {"label": label, "covers": []}, "CT")["state"] == state


@pytest.mark.skipif("CT" not in models, reason="no CT model in this build")
def test_zip_and_picture_give_an_answer():
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for i in range(7):
            z.writestr(f"scan/{i}.dcm", dicom(i, pixels=np.random.randint(0, 2000, (64, 64)), BodyPartExamined="HEAD"))
    s = client.post("/api/scans", files={"files": ("scan.zip", buf.getvalue())}).json()["scans"][0]
    assert len(s["slices"]) == 7 and sum(x["used"] for x in s["slices"]) == 5 and 0 < s["answer"]["confidence"] <= 1
    empty = [("files", (f"{i}.dcm", dicom(i, pixels=np.zeros((64, 64)) if i > 4 else np.random.randint(900, 1300, (64, 64))))) for i in range(7)]
    assert len(client.post("/api/scans", files=empty).json()["scans"][0]["slices"]) == 5
    png = io.BytesIO()
    Image.new("L", (50, 80), 90).save(png, "PNG")
    r = client.post("/api/scans", files={"files": ("a.png", png.getvalue())}, data={"picture_type": "CT"}).json()
    assert r["scans"][0]["slices_total"] == 1 and r["scans"][0]["answer"]["label"]


@pytest.mark.skipif("CT" not in models, reason="no CT model in this build")
def test_pictures_take_their_kind_from_the_dicom_files_beside_them():
    png = io.BytesIO()
    Image.new("L", (50, 80), 90).save(png, "PNG")
    noise = dicom(0, pixels=np.random.randint(900, 1300, (64, 64)))
    both = client.post("/api/scans", files=[("files", ("a.png", png.getvalue())), ("files", ("0.dcm", noise))]).json()["scans"]
    assert [s["modality"] for s in both] == ["CT", "CT"] and not any("error" in s for s in both)
    alone = client.post("/api/scans", files={"files": ("a.png", png.getvalue())})
    assert alone.status_code == 422 and "Choose" in alone.json()["detail"]


@pytest.mark.parametrize("name", sorted(models))
def test_single_pictures_have_their_own_confidence(name):
    m = models[name]
    if "confidence_by_slices" not in m.info:
        pytest.skip("this model has one setting for all scans")
    sure = np.full((1, len(m.classes)), 0.0)
    sure[0, 0] = 6.0
    assert m.probabilities(sure, 1).max() > 0.9 > m.probabilities(sure, 5).max()


@pytest.mark.parametrize("sample", client.get("/api/samples").json(), ids=lambda s: s["id"])
def test_samples_open(sample):
    s = client.post(f"/api/samples/{sample['id']}").json()["scans"][0]
    assert s["modality"] == sample["modality"] and "error" not in s
