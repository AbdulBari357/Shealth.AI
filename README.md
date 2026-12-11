# Anomate - Body Part Recognition

Anomate looks at an X-ray, CT or MRI and names the body part. It uses the pictures, not the tag in the file, because that tag is often wrong. When it is unsure, it says a person should check.

Built for the Middlesex University and Shealth AI Hackathon, Problem 1: Body Part Recognition.

**Authors:** Abdul Bari Mohammed and Umair Raizan

![The app reading a spine MRI whose file says SHOULDER](docs/app.png)

## Run it

You need Docker. Nothing else, and no GPU.

```bash
git clone https://github.com/AbdulBari357/Shealth.AI.git
cd Shealth.AI
docker compose up
```

Open **http://localhost:8000**. The first start takes a few minutes while Docker downloads the packages. The trained models are in the repository, so there is nothing to train.

Click one of the six sample scans, or drop in your own DICOM files, a folder, a ZIP, or JPG and PNG pictures. If port 8000 is taken, set another one first, for example `PORT=8080`.

**Status:** the app reads CT and MRI. The X-ray model was trained separately and its file is not in this repository yet, so the app does not answer on X-rays. Its results are below, and [docs/ADD_XRAY.md](docs/ADD_XRAY.md) explains how to add it.

## Results

Scored on patients the models never saw. Macro-F1 counts every body part equally, so rare ones matter as much as common ones.

|  | CT | MRI |
|---|---|---|
| Test scans | 59 | 66 |
| **Macro-F1 per scan** | **0.90** | **0.97** |
| Likely range (95%) | 0.80 to 0.97 | 0.92 to 1.00 |
| Scans named correctly | 90% | 97% |
| Macro-F1 per slice | 0.92 | 0.96 |
| Macro-F1 per slice, new patients in cross-validation | 0.95 | 0.92 |
| Macro-F1 per slice, whole data sources left out of training | 0.91 | 0.71 |
| Confidence error (ECE) | 0.035 | 0.074 |
| Scans sent to a person | 5% | 32% |
| Correct among the rest | 93% | 100% |

Two things to know when reading this table:

- **MRI looks better than CT, but do not read too much into it.** Its test labels come from the same AI assistant that labelled the training data, while the CT test labels were made by a person.
- **MRI drops on unfamiliar sources.** Nine in ten of our MRI neck and chest slices come from one dataset. Leaving it out removes almost every example of those two body parts.

**Compared with the details in the file.** Same test scans, only those that came as DICOM:

| Answer based on | CT (40 scans) | MRI (38 scans) |
|---|---|---|
| The body part tag | 0.64 | 0.63 |
| Image size and spacing | 0.48 | 0.59 |
| All file details | 0.73 | 0.79 |
| **The pictures (ours)** | 0.92 | 0.92 |

"All file details" is a random forest on pixel spacing, slice thickness, image size, number of slices, the description and the tag.

**F1 for each body part, per slice**

| Body part | CT, F1 (test slices) | MRI, F1 (test slices) |
|---|---|---|
| Head | 0.93 (40) | 0.99 (40) |
| Neck | 0.97 (28) | 1.00 (15) |
| Thorax | 0.87 (47) | 0.95 (31) |
| Abdomen | 0.88 (36) | 0.96 (38) |
| Pelvis | 0.95 (35) | 0.94 (38) |
| Extremity | 0.94 (30) | 1.00 (62) |
| Spine | 0.92 (36) | 0.94 (45) |
| Several | 0.86 (35) | 0.86 (28) |
| Breast |  | 1.00 (30) |

Figures are in `results/CT` and `results/MR`: confusion matrices, calibration and the most confident mistakes. The app shows them too, under **Test results**.

### X-ray

An EfficientNet-B0, trained separately from the CT and MRI models. Scored per picture on patients it never saw.

| | X-ray |
|---|---|
| Data | UNIFESP X-ray Body Part Classifier (Kaggle), 1,738 DICOM X-rays, 1,698 after cleaning |
| Split by patient | 1,247 training, 217 validation and 234 test pictures |
| **Macro-F1 per picture** | **0.85** (likely range 0.74 to 0.91) |
| Named correctly | 91% (212 of 234) |
| Confidence error (ECE) | 0.056 |
| Another source (Mendeley, 1,025 pictures) | 83% right with its class names matched to ours, 45% with its names as written |

Leg and arm have only 3 and 4 test pictures. Five training recipes were compared on this same test set, so the score may be slightly too kind.

Charts and details: [results/XR](results/XR/README.md).

### Extra check on public scans

We also ran the finished app on 95 more human scans from 36 public collections, none from a patient used for training or testing, plus DICOM files from several scanner makers and pictures from Wikimedia Commons. These have no trusted labels, so this is a check by eye by the AI assistant, not a score. We saw no clearly wrong answer that the app was sure about on the 95 scans, and it sent 14 of them to a person. The check did find faults in how files were read (empty scans, multi-frame files, 16-bit pictures), which are now fixed and covered by tests.

### Where not to trust it

**CT**

- The border between chest and belly. Seven of the 25 wrong test slices were chest read as belly.
- Pictures that show several parts at once, such as a head with raised arms beside it. Nine of the 25 wrong test slices were of this kind.
- Side views. It was right on 86% of these test slices, against 93% of normal cross-sections.
- Spine scans from an unfamiliar hospital. With our main spine dataset left out of training, only 62% of its slices were right.
- Anything that is not a person. Test objects and animal scans still get a body part, often with high confidence, because the model has no "none of these" answer.

**MRI**

- Necks and chests from a new hospital. Most of ours come from one dataset. With that dataset left out of training, the F1 for both is below 0.5.
- Front views. It was right on 88% of these test slices, against 98% of cross-sections.
- Hips against thighs, and lower spine against pelvis. They share bones, and where one ends is a matter of definition.
- The score itself. An AI assistant made the MRI test labels, so a mistake it shares with the model would not show up here.
- Anything that is not a person. Test objects and animal scans still get a body part, often with high confidence, because the model has no "none of these" answer.

## How it works

1. **Read.** Files are grouped into scans. Scout images are dropped and slices are sorted by position.
2. **Pick five slices** at 20, 35, 50, 65 and 80% of the scan. No full 3D volume is needed.
3. **Prepare.** CT becomes three pictures with lung, soft tissue and bone brightness. MRI and X-ray are stretched between the 1st and 99th percentile, and MONOCHROME1 is inverted. All are padded to a square and resized to 256 × 256.
4. **Recognise.** One ConvNeXt-Nano network per modality, trained on our data after starting from ImageNet weights.
5. **Combine.** Slices are read in order, so one odd answer between two sure ones is corrected. The scan gets the body part that most of the five slices show. If none covers more than half, the answer is "Several parts".
6. **Decide.** Below a confidence limit, the app asks for a person. The limit is the lowest one at which at least 97% of the accepted scans were right, measured on held-out predictions for training patients: one with their data source known to the model and one with it left out. Scans with fewer than five slices have their own limits, because one picture has no neighbours to support it.

Body parts: Head, Neck, Thorax, Abdomen, Pelvis, Extremity (arms and legs), Spine, Several, and Breast for MRI.

## Data

| Source | CT scans | MRI scans | Licence | Why |
|---|---|---|---|---|
| NCI Imaging Data Commons | 633 | 508 | CC BY, 20 scans CC BY-NC | Real DICOM files from many hospitals and scanners, tags included |
| VerSe | 100 |  | CC BY-SA 4.0 | CT of the spine, rare elsewhere |
| TotalSegmentator CT | 140 |  | CC BY 4.0 | Head, neck, arms and legs |
| TotalSegmentator MRI |  | 319 | CC BY 4.0 | Wide mix of body parts and hospitals |
| **Total** | 873 | 827 |  | 8,500 slices |

Every scan has a Creative Commons licence. Twenty of them are non-commercial, so the image pack is for non-commercial use. The images and a credit line for each one are in the [data-v1 release](https://github.com/AbdulBari357/Shealth.AI/releases/tag/data-v1).

**Labels.** File tags were too unreliable to use as truth, so every slice was labelled from the picture, following written rules.

- Training labels: made by an AI assistant (Claude).
- CT test labels: made by a team member. Before any comparison, they agreed with the AI labels on 264 of 300 slices. After a review, 7 were corrected.
- MRI test labels: made by the AI assistant, then labelled a second time without seeing the first answers. Both rounds agreed on all 200 slices of the 40 scans (of 68) that were repeated.
- No radiologist checked any label. This is the main limit of our scores.

**Against leakage.** No patient is in both training and test. We compared all pictures with each other and removed 5 near-duplicate scans; 4 of them were the same scan filed under two patient numbers. The network and the confidence limit were chosen on training patients. After testing, we changed how confidence is set twice. The model was too sure of itself on unfamiliar sources, and then far too unsure about single pictures. Both changes use training patients only and change no answer for any scan.

**What the data showed.** The tag in the file was right for 63% of CT slices and 69% of MRI slices. The rarest body part has about six times fewer slices than the most common one, so rare ones are drawn more often in training. Figures are in `results/eda`.

## Repeat the training

Open [notebooks/02_train.ipynb](https://colab.research.google.com/github/AbdulBari357/Shealth.AI/blob/main/notebooks/02_train.ipynb) in Colab, choose a GPU and run all cells. It downloads the image pack by itself. It took 1 h 52 min on a T4.

Or on your own computer, with the images unpacked in `img/`:

```bash
pip install -r training/requirements.txt
python training/train.py --modality CT --manifest training/manifest.csv --images img --out results
python training/train.py --modality MR --manifest training/manifest.csv --images img --out results
python training/evaluate.py --images img --results results
python training/metadata_baseline.py --results results
```

## Folders

| Folder | What is in it |
|---|---|
| `app/` | The web app: `scans.py` reads files, `model.py` runs the networks, `main.py` is the server, `web/` is the page, `models/` has the trained models |
| `training/` | Making the split, training, scoring, file-details comparison, data figures. `manifest.csv` lists every slice with its label, source and split |
| `results/` | Scores, predictions and figures for CT and MRI, and the X-ray charts in `XR/` |
| `data/` | Tables of all slices. The images are in the [image pack](https://github.com/AbdulBari357/Shealth.AI/releases/tag/data-v1) |
| `check/` | The scans chosen for the test set |
| `labels/` | All slice labels. `_CT_first` holds the hand labels as they were before the review |
| `notebooks/` | Colab notebooks: `00` finds the collections, `01…` collected the data, `02_train` trains the models |
| `tools/` | The page used for labelling by hand |
| `tests/` | Tests for the app. The command is at the top of the file |
| `docs/` | How to add the X-ray model, and similar papers and code |
| `submission/` | Slides, demo video and its voice-over script |

## Credits

X-ray data: [UNIFESP X-ray Body Part Classifier](https://www.kaggle.com/competitions/unifesp-x-ray-body-part-classifier) and [Mendeley Data](https://doi.org/10.17632/dpzwsncw97.1) (CC BY 4.0). Other data: [NCI Imaging Data Commons](https://imaging.datacommons.cancer.gov/), [VerSe](https://github.com/anjany/verse), [TotalSegmentator CT](https://doi.org/10.5281/zenodo.10047292) and [TotalSegmentator MRI](https://doi.org/10.5281/zenodo.22688334).
Starting weights: [timm](https://github.com/huggingface/pytorch-image-models) (Apache-2.0). Typeface: Atkinson Hyperlegible Next (SIL Open Font License).
AI tools used: Claude (Anthropic), for the labels described above and for help with code and documents. The demo video is narrated by an AI voice (Microsoft Ava).

For research use only. Not a medical device.
