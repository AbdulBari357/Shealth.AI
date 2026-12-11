# Change log, 11 December 2026

## Still missing

- [TO FILL: trained X-ray model file] The X-ray scores come from the team's X-ray notes. The model file is not in the repository, so the app does not read X-rays, and these scores were not re-run here.
- [TO FILL: X-ray failure pictures and one X-ray read by the model] Not supplied. The slides and video show X-ray charts instead.
- [TO FILL: X-ray calibration plot] Only the calibration error (0.056) is known.
- [TO FILL: screen recording of `docker compose up`] Not supplied. The video shows the command as text.
- Chat assistant clips: not used, because the app has no chat assistant.

## Slides

| Slide | Change |
|---|---|
| 1 | Macro-F1 for X-ray, CT and MRI |
| 2 | X-ray added to the tag chart. Says which numbers are ours and which are published |
| 3 | X-ray sources, who made the labels, patients per split, and how near-duplicates were found |
| 4 | X-ray counts, class imbalance, look-alike parts and label noise |
| 5 | X-ray added to the assumptions |
| 6 | Flow with arrows, rare-part sampling, the file details compared, and why five slices decide when the app reads 25 |
| 7 | X-ray preparation |
| 8 | All three scan types, with the number of test scans per body part. The MRI label note is next to its score |
| 9 | Three large confusion matrices |
| 10 | File details against pictures, harder tests with their units, and calibration before and after |
| 11 | Four large failures, CT and MRI |
| 12 | Where the README and models are, and that the app reads CT and MRI |
| 13 | X-ray challenges |
| 14 | An "unknown" answer and more hospitals replace the chatbot |
| 15 | X-ray data and network |

Confidence was not set again on validation data, so both calibration errors are shown. The review rates (CT 5%, MRI 32%) belong to the current setting.

## Video

New order, larger captions in their own band, no loading screens, an X-ray part, slower results pages and a new end card.

## Checklist

| Asked for | Slides | Video |
|---|---|---|
| 1. Collect data | 3 | Samples |
| 2. Explore data | 2, 4 | Wrong tag |
| 3. Build features | 6, 7 | Three CT views |
| 4. Train a model | 6 | X-ray part |
| 5. Evaluate | 8 to 11 | Test results |
| Docker and README | 12 | Start card |
| Limits and failures | 10, 11 | Unsure scan, weak spots |
