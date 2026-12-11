# Work similar to ours (checked 11 December 2026)

Licences are what the repository or page showed on that date. Check again before using anything in the final app.

## Papers to cite

| Paper | What they did | Result they report | Use for us |
|---|---|---|---|
| [Raffy et al., "Deep Learning Body Region Classification of MRI and CT"](https://arxiv.org/abs/2104.13826) ([journal version, 2023](https://link.springer.com/article/10.1007/s10278-022-00767-9)) | ResNet50V2 on single axial slices, 17 CT and 18 MRI regions, then rules to combine the slices of a scan. Trained on 1,804 CT and 1,911 MRI studies, tested on a different health network | Slice sensitivity 92.5% CT, 92.3% MRI. Combining slices added 1.1 to 1.6 points | Closest match to our method. Our main comparison |
| Same paper, metadata check | Compared the DICOM `BodyPartExamined` tag with the real body part, per study | Tag correct for only 22.3% of CT and 58.3% of MRI studies | Evidence for our "don't trust the metadata" slide |
| [Khun Jush et al. (Bayer), "Zero-shot System for Automatic Body Region Detection"](https://arxiv.org/abs/2602.08717), February 2026 | Compared TotalSegmentator plus rules, a general AI model (Gemini 2.5 Flash) and a trained model on 887 CT/MRI scans | TotalSegmentator plus rules: F1 0.87 to 1.00 on CT, 0.80 to 0.96 on MRI. Gemini: neck on MRI only 0.40 | Table I has radiologist-defined region borders. Shows a general chatbot model is not enough. Needs the full 3D scan, ours needs only a few slices |
| [Hrzic et al., "Body part recognition on CT based on projection estimation"](https://arxiv.org/abs/2504.21810), 2025 | Squashes a CT into one X-ray-like picture, then a small network (EfficientNet-B0), 14 regions, 15,622 scans | F1 0.980 against 0.840 for a 2.5D network | Shows a small network is enough. Also needs the full scan |
| [MRI-CORE](https://arxiv.org/abs/2506.12186), 2025 | Model pre-trained on 6 million MRI slices from 18 body locations | Better results when labelled data is limited | Possible starting weights for our MRI model |

These scores are not directly comparable with ours: different data, different classes, and some are per scan rather than per slice.

## Code and models

| Project | Licence | Use for us |
|---|---|---|
| [TotalSegmentator](https://github.com/wasserth/TotalSegmentator) | Apache-2.0 for the main CT and MRI tasks; some extra tasks need a licence | Organ outlines for the body part boxes later |
| [BodyPartRegression](https://github.com/MIC-DKFZ/BodyPartRegression) | Apache-2.0 | Ready-made CT comparison. Full CT scans only, pelvis to head, adults, no legs |
| [MONAI](https://github.com/Project-MONAI/MONAI) | Apache-2.0 | Medical image training tools, if needed |
| [OHIF Viewer](https://github.com/OHIF/Viewers), [Cornerstone3D](https://github.com/cornerstonejs/cornerstone3D) | MIT | DICOM viewer in the browser for our app |
| [RadImageNet](https://github.com/BMEII-AI/RadImageNet) | Repository is MIT; dataset is by request | Medical starting weights to test against ImageNet weights |
| [BiomedCLIP](https://huggingface.co/microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224) | MIT | Quick "no training" comparison |
| [MRI-CORE code](https://github.com/mazurowski-lab/mri_foundation) | Paper says permissive, but GitHub shows no licence | Ask or check before use |
| [DICOM Imaging Router](https://github.com/vinbigdata-medical/DICOM-Imaging-Router) | MIT | X-ray body part classifier, for the X-ray part |

## NVIDIA-Medtech

| Repository | Licence | Use for us |
|---|---|---|
| [NV-Segment-CTMR](https://github.com/NVIDIA-Medtech/NV-Segment-CTMR) | CT model: NVIDIA open model licence, described as commercial friendly. CT+MRI model: non-commercial | Organ outlines. TotalSegmentator has simpler terms |
| [NV-Generate-CTMR](https://github.com/NVIDIA-Medtech/NV-Generate-CTMR) | Apache-2.0 code | Makes artificial scans. Not recommended: we have real data, and fake scans could teach wrong patterns |
| NV-Reason-CT, NV-Reason-CXR | Mixed | Written reasoning about CT and chest X-rays. Larger than our task |

## Products

| Product | What it does | What we can learn |
|---|---|---|
| [LabLumen](https://www.lablumen.net/medical-imaging-ai) | Upload an image, get an AI report and ask follow-up questions | Simple three-step upload page. Its 94 to 96% accuracy figure refers to outside studies, not a test of its own product |
| [ReadYourLab](https://readyourlab.com/) | Upload a scan folder or ZIP, view it, get a report, organs coloured on CT | Folder/ZIP upload, series list, viewer opened at the right slice |

Both explain findings to patients. Neither page offers checking or correcting the body part label, which is our task.
