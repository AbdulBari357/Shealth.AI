# Adding the X-ray model

The app already reads X-rays (DICOM, JPG and PNG), shows them and has a place for their results. It only needs two files:

| File | What it is |
|---|---|
| `app/models/xr.onnx` | The network. Input: `N x 3 x size x size`, values 0 to 1. First output: one score per body part, before softmax |
| `app/models/xr.json` | At least `{"classes": ["Chest", "Spine", ...], "image_size": 224}` in the order of the outputs |

Restart with `docker compose up --build`, and the X-ray option works.

Optional keys in `xr.json`:

- `mean`, `std`: three numbers each, if the network expects normalised input, for example ImageNet values. Leave them out if the network normalises inside.
- `temperature`: from calibration. Default 1.
- `review_threshold`: below this confidence the app asks a person to check. Default 0.6.

## Option A: you already have a trained PyTorch model

```python
import json, torch
model.eval().cpu()
torch.onnx.export(model, torch.rand(2, 3, 224, 224), "app/models/xr.onnx", input_names=["image"], output_names=["logits"],
                  dynamic_axes={"image": {0: "n"}, "logits": {0: "n"}}, opset_version=17, dynamo=False)
json.dump({"classes": CLASSES, "image_size": 224, "mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]}, open("app/models/xr.json", "w"))
```

For Keras, use `tf2onnx` and make sure the input is channels first.

The app pads X-rays to a square, stretches brightness between the 1st and 99th percentile, inverts MONOCHROME1 and repeats the grey channel three times. Train on pictures prepared the same way, or change `to_pixels` in `app/scans.py`.

## Option B: train with our script

Make `training/manifest_xray.csv` with one row per picture and these columns:

`png, Modality, PatientID, SeriesInstanceUID, collection_id, slice_frac, label, split`

- `Modality` is `XR`, `slice_frac` is `0.5`, `SeriesInstanceUID` can be the file name.
- `collection_id` is the dataset the picture came from. With five or more datasets the script also tests on unseen ones.
- `split` is `train` or `test`. **Never put one patient in both.** The script stops if it finds one.

Then, on a GPU (Colab works, see `notebooks/02_train.ipynb`):

```bash
python training/train.py --modality XR --manifest training/manifest_xray.csv --images <folder> --out results
python training/evaluate.py --manifest training/manifest_xray.csv --images <folder> --results results
cp results/XR/xr.onnx results/XR/xr.json app/models/
mkdir -p app/results/XR && cp results/XR/*.png results/XR/metrics.json app/results/XR/
```

The last line makes the X-ray scores appear on the **Test results** page.

## Before you push

- [ ] `docker compose up --build` starts, and an X-ray gives a sensible answer
- [ ] Test patients were never used for training or tuning
- [ ] Dataset names, links and licences are added to the README and slides
- [ ] X-ray numbers are added to the results table in the README and slides
