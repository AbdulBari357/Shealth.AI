# Anomate - Body Part Recognition

Anomate looks at an X-ray, CT or MRI and names the body part. It uses the pictures, not the tag in the file, because that tag is often wrong. When it is unsure, it says a person should check.

Built for the Middlesex University and Shealth AI Hackathon, Problem 1: Body Part Recognition.

**Authors:** Abdul Bari Mohammed (the app, the CT and MRI models) and Umair Raizan (the X-ray model)

![The app reading a spine MRI whose file says SHOULDER](docs/app.png)

## Run it

You need Docker. Nothing else, and no GPU.

```bash
git clone https://github.com/AbdulBari357/Shealth.AI.git
cd Shealth.AI
docker compose up
```

Open **http://localhost:8000**. The first start takes a few minutes while Docker downloads the packages. The trained models are in the repository, so there is nothing to train.

Click one of the ten sample scans, or drop in your own DICOM files, a folder, a ZIP, or JPG and PNG pictures. If port 8000 is taken, set another one first, for example `PORT=8080`.

All three kinds of scan work: X-ray, CT and MRI.

## Results

Scored on patients the models never saw. Macro-F1 counts every body part equally, so rare ones matter as much as common ones.

### X-ray

An X-ray is one picture, so each picture gets one answer. There are 12 answers: 11 body parts and "Other" for pictures that are not a standard view, which always go to a person.

|  | X-ray |
|---|---|
| Test pictures | 234, from 107 patients |
| **Macro-F1** | **0.85** |
| Likely range (95%) | 0.75 to 0.94 |
| Pictures named correctly | 91% |
| Macro-F1 without "Other" | 0.87 |
| Confidence error (ECE) | 0.055 |
| Pictures sent to a person | 21% |
| Correct among the rest | 96% |
| Outside dataset, 1,025 pictures, a neighbouring part counts as right | 84% |
| Outside dataset, with its own names | 46% |

- **The test labels come from radiology residents**, who labelled the UNIFESP dataset. Six of the 234 look wrong to us, for example a foot labelled Knee. With those six corrected, the macro-F1 is 0.87. We only looked at labels where the model disagreed, so that number flatters the model; the table uses the original labels.
- **The outside dataset** is a public set from another source ([Mendeley](https://data.mendeley.com/datasets/dpzwsncw97/1), CC BY 4.0), never used for training or tuning. Its folder names differ from ours: most of its "Leg" pictures show feet and ankles, and its "Pelvis" pictures show the lower spine and belly. Counted by what the pictures show, 84% were right; by its folder names, 46%. It sent 64% of these pictures to a person, and 98% of the ones it accepted were right. All 231 dental X-rays, a body part it never learned, went to a person.

**F1 for each X-ray body part**

| Body part | F1 (test pictures) | Body part | F1 (test pictures) |
|---|---|---|---|
| Chest | 0.98 (96) | Skull | 0.93 (7) |
| Hand | 0.93 (21) | Abdomen | 0.92 (11) |
| Knee | 0.93 (21) | Leg | 0.80 (3) |
| Foot | 0.90 (20) | Pelvis | 0.70 (8) |
| Spine | 0.87 (18) | Arm | 0.60 (4) |
| Shoulder | 1.00 (6) | Other | 0.59 (19) |

### CT and MRI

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

**Compared with the details in the file.** Macro-F1 on the same test scans, only those that came as DICOM:

| Answer based on | X-ray (234 pictures) | CT (40 scans) | MRI (38 scans) |
|---|---|---|---|
| The body part tag | empty in every file | 0.64 | 0.63 |
| Image size and spacing | 0.14 | 0.48 | 0.59 |
| All file details | 0.09 | 0.73 | 0.79 |
| **The pictures (ours)** | 0.85 | 0.92 | 0.92 |

For CT and MRI, "All file details" is a random forest on pixel spacing, slice thickness, image size, number of slices, the description and the tag. For X-ray it is a linear model on image size, pixel spacing, photometric interpretation, scanner maker and the description, which says "XRAY" in every file.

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

Figures are in `results/XR`, `results/CT` and `results/MR`: confusion matrices, calibration and the most confident mistakes. The app shows them too, under **Test results**. More X-ray charts, from the training notebooks: [results/XR](results/XR/README.md).

### Extra check on public scans

We also ran the finished app on 95 more human scans from 36 public collections, none from a patient used for training or testing, plus DICOM files from several scanner makers and pictures from Wikimedia Commons. These have no trusted labels, so this is a check by eye by the AI assistant, not a score. We saw no clearly wrong answer that the app was sure about on the 95 scans, and it sent 14 of them to a person. The check did find faults in how files were read (empty scans, multi-frame files, 16-bit pictures), which are now fixed and covered by tests.

### Where not to trust it

**X-ray**

- Pictures that are not a standard view, such as contrast studies of the bladder or scout images. The radiologists labelled 19 test pictures "Other"; the model named a body part for 11 of them, often Pelvis, sometimes with high confidence.
- How another hospital names a view. On the outside dataset its "Leg" pictures were mostly read as Foot and its "Pelvis" pictures as Spine. Those answers fit what the pictures show, but not that dataset's names.
- Rare body parts. The test set has only 4 arms, 3 legs and 8 pelvises, so their scores could easily be off by a lot. Arms and hands, elbows in particular, get mixed up.
- Hospitals it has not seen. All training pictures come from one source, the UNIFESP dataset from São Paulo. On the outside dataset 79% of chests and 77% of skulls were right, against 98% and 100% on our test patients.
- Body parts it never learned. All 231 dental X-rays went to a person, but that is no promise for every unknown picture.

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

**X-ray**

1. **Read.** Each X-ray view is its own picture. The grey values go through the file's own display settings (VOI LUT), are stretched between the 1st and 99th percentile, and MONOCHROME1 pictures are inverted. The picture is padded to a square, not squashed, and resized to 224 × 224.
2. **Recognise.** An EfficientNet-B0, trained on our data after starting from ImageNet weights, gives a score for each of the 12 answers. The scores are calibrated with one temperature fitted on validation patients.
3. **Decide.** If the answer is "Other", or the model is less than 80% sure, the app asks for a person. The 80% limit was set on validation patients: no limit reached 97% correct there, as it did for CT and MRI, because a few confident answers were on pictures whose label itself looks wrong. 80% is the lowest limit with the best accuracy; above it, the model only turns away right answers.

**CT and MRI**

1. **Read.** Files are grouped into scans. Scout images are dropped and slices are sorted by position.
2. **Pick five slices** at 20, 35, 50, 65 and 80% of the scan. No full 3D volume is needed.
3. **Prepare.** CT becomes three pictures with lung, soft tissue and bone brightness. MRI is stretched between the 1st and 99th percentile. All are padded to a square and resized to 256 × 256.
4. **Recognise.** One ConvNeXt-Nano network per modality, trained on our data after starting from ImageNet weights.
5. **Combine.** Slices are read in order, so one odd answer between two sure ones is corrected. The scan gets the body part that most of the five slices show. If none covers more than half, the answer is "Several parts".
6. **Decide.** Below a confidence limit, the app asks for a person. The limit is the lowest one at which at least 97% of the accepted scans were right, measured on held-out predictions for training patients: one with their data source known to the model and one with it left out. Scans with fewer than five slices have their own limits, because one picture has no neighbours to support it.

Body parts: Head, Neck, Thorax, Abdomen, Pelvis, Extremity (arms and legs), Spine, Several, and Breast for MRI. X-rays are split finer, because one X-ray shows one region: Skull, Spine, Chest, Abdomen, Pelvis, Shoulder, Arm, Hand, Leg, Knee, Foot, and Other.

The page also checks the body part tag in the file against the answer. X-rays use their own list of DICOM terms, so WRIST fits Hand and EXTREMITY fits any limb.

## Data

**X-ray.** The [UNIFESP X-ray Body Part Classification Dataset](https://www.kaggle.com/datasets/felipekitamura/unifesp-xray-bodypart-classification) (CC BY-NC-SA 4.0): 1,738 labelled pictures, all DICOM. We merged its 22 labels into 12, kept "Others" as its own answer, set aside 31 pictures with mixed body parts, and removed 9 near-duplicates, which left 1,698 pictures from 764 patients. They are split by patient: 1,247 for training, 217 for validation and 234 for testing, with every body part in each part and no patient in two parts. The labels were made by radiology residents. The split is in `training/manifest_xray.csv`.

The X-ray outside test uses [A Multi-Class X-ray Image Dataset for Human Anatomy Classification](https://data.mendeley.com/datasets/dpzwsncw97/1) (Mendeley Data, CC BY 4.0), JPG pictures from another source. It was never used for training or tuning.

**CT and MRI.**

| Source | CT scans | MRI scans | Licence | Why |
|---|---|---|---|---|
| NCI Imaging Data Commons | 633 | 508 | CC BY, 20 scans CC BY-NC | Real DICOM files from many hospitals and scanners, tags included |
| VerSe | 100 |  | CC BY-SA 4.0 | CT of the spine, rare elsewhere |
| TotalSegmentator CT | 140 |  | CC BY 4.0 | Head, neck, arms and legs |
| TotalSegmentator MRI |  | 319 | CC BY 4.0 | Wide mix of body parts and hospitals |
| **Total** | 873 | 827 |  | 8,500 slices |

Every CT and MRI scan has a Creative Commons licence. Twenty of them are non-commercial, so the image pack is for non-commercial use. The X-ray data is non-commercial too. The images and a credit line for each one are in the [data-v1 release](https://github.com/AbdulBari357/Shealth.AI/releases/tag/data-v1).

**Labels.** File tags were too unreliable to use as truth. The X-ray labels come with the UNIFESP dataset. For CT and MRI, every slice was labelled from the picture, following written rules.

- Training labels: made by an AI assistant (Claude).
- CT test labels: made by a team member. Before any comparison, they agreed with the AI labels on 264 of 300 slices. After a review, 7 were corrected.
- MRI test labels: made by the AI assistant, then labelled a second time without seeing the first answers. Both rounds agreed on all 200 slices of the 40 scans (of 68) that were repeated.
- No fully trained radiologist checked any label. This is the main limit of our scores.

**Against leakage.** No patient is in both training and test.

For X-ray, training stopped at the epoch with the best validation score, and the temperature and the review limit were fitted on validation patients. We trained five recipes (label smoothing, early stopping, stronger augmentation, dropping suspected wrong labels) and kept the one with the best combined score. That score used the test patients and the outside dataset, which is a mild leak. The winner was the plain recipe we had started with, the one we would have used anyway.

For CT and MRI, we compared all pictures with each other and removed 5 near-duplicate scans; 4 of them were the same scan filed under two patient numbers. The network and the confidence limit were chosen on training patients. After testing, we changed how confidence is set twice. The model was too sure of itself on unfamiliar sources, and then far too unsure about single pictures. Both changes use training patients only and change no answer for any scan.

**What the data showed.** The tag in the file was right for 63% of CT slices and 69% of MRI slices. The rarest body part has about six times fewer slices than the most common one, so rare ones are drawn more often in training. In the X-ray files the tag was empty every time, and the description always said "XRAY". Chest pictures make up 43% of the X-rays and legs 1.5%, so X-ray training weighs each body part by how rare it is. Figures are in `results/eda` and `results/XR/notebook/figures`.

## Repeat the training

**X-ray.** In Colab, run `notebooks/03_xray_train.ipynb` on a GPU. It downloads the UNIFESP data from Kaggle (you need a Kaggle token), prepares the pictures, splits the patients and trains. `04_xray_experiments` compares the five recipes, `05_xray_external_test` and `06_xray_final_scoring` score the outside dataset on a CPU. Then, on your own computer, with the notebook's folder copied to `xray_handoff/shealth_hackathon`:

```bash
pip install -r requirements.txt -r training/requirements.txt
python training/xray_to_app.py --handoff xray_handoff/shealth_hackathon --external "xray_handoff/shealth_hackathon/external/Anatomy Dataset.zip"
```

This exports the network to `app/models/xr.onnx`, sets the review limit on validation patients and writes the scores and figures to `results/XR`.

**CT and MRI.** Open [notebooks/02_train.ipynb](https://colab.research.google.com/github/AbdulBari357/Shealth.AI/blob/main/notebooks/02_train.ipynb) in Colab, choose a GPU and run all cells. It downloads the image pack by itself. It took 1 h 52 min on a T4.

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
| `results/` | Scores, predictions and figures. The app reads `metrics.json` and the figures from here |
| `data/` | Tables of all slices. The images are in the [image pack](https://github.com/AbdulBari357/Shealth.AI/releases/tag/data-v1) |
| `check/` | The scans chosen for the test set |
| `labels/` | All slice labels. `_CT_first` holds the hand labels as they were before the review |
| `notebooks/` | Colab notebooks: `00` finds the collections, `01…` collected the data, `02_train` trains the CT and MRI models, `03…06` prepare, train and score the X-ray model |
| `tools/` | The page used for labelling by hand |
| `tests/` | Tests for the app. The command is at the top of the file |
| `docs/` | The screenshot, the logo, and similar papers and code |
| `submission/` | Slides, demo video and its voice-over script |

## Credits

X-ray data: [UNIFESP X-ray Body Part Classifier](https://www.kaggle.com/competitions/unifesp-x-ray-body-part-classifier) (the four X-ray samples come from its test patients) and [Mendeley Data](https://doi.org/10.17632/dpzwsncw97.1) (CC BY 4.0). Other data: [NCI Imaging Data Commons](https://imaging.datacommons.cancer.gov/), [VerSe](https://github.com/anjany/verse), [TotalSegmentator CT](https://doi.org/10.5281/zenodo.10047292) and [TotalSegmentator MRI](https://doi.org/10.5281/zenodo.22688334).
Starting weights: [timm](https://github.com/huggingface/pytorch-image-models) (Apache-2.0). Typeface: Atkinson Hyperlegible Next (SIL Open Font License).
AI tools used: Claude (Anthropic), for the labels described above and for help with code and documents. The demo video is narrated by an AI voice (Microsoft Ava).

For research use only. Not a medical device.
