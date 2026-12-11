# X-ray results

Scores of the X-ray model on 234 X-rays from patients it never saw. The charts and this table come from the training notebooks. The app runs the same model as `app/models/xr.onnx`; `metrics.json`, `calibration.png`, `confusion_scans.png` and `failures.png` were scored again through the app's own reading code (`training/xray_to_app.py`), which gives almost the same numbers (macro-F1 0.85, likely range 0.75 to 0.94; 84% and 46% on the other source).

| What | Value |
|---|---|
| Data | UNIFESP X-ray Body Part Classifier (Kaggle): 1,738 DICOM X-rays, 1,698 after removing 31 mixed pictures and 9 near-duplicates |
| Split by patient | 1,247 training, 217 validation, 234 test |
| Classes | 11 body parts and "Other", such as contrast or bone-density studies |
| Model | EfficientNet-B0 with ImageNet weights, one 224 × 224 picture per X-ray |
| **Macro-F1** | **0.85** (likely range 0.74 to 0.91). Body parts only: 0.87 |
| Named correctly | 91% (212 of 234), or 93% with 6 wrong test labels fixed |
| Confidence error (ECE) | 0.056 |
| Asking a person below 0.8 | Catches 81% of wrong answers and 17% of right ones. The rest are 96% right |
| Another source (Mendeley, 1,025 X-rays) | 83% right with its class names matched to ours, 45% as written |
| Teeth, never in training (231 X-rays) | All sent to a person |
| File details only | Macro-F1 0.09. The body part tag is empty in all 1,738 files |

The UNIFESP pictures fall under the competition's terms, so none are shared here.
