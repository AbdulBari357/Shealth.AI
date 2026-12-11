# Shealth AI hackathon: body part recognition (CT and MRI)

X-ray is added by a teammate.

| Folder | What is in it |
|---|---|
| `brief/` | Hackathon briefing and problem statements |
| `data/` | Images and slice tables. `ctmr` = first IDC run, `spine` = VerSe + IDC, `headneck` = TotalSegmentator + IDC. `all_slices.csv` = every CT and MRI slice we use, in one table |
| `labels/` | `slice_labels_claude.csv` = AI labels for all 7,180 slices. `slice_labels_CT_all.csv` = hand labels for the 60 CT test scans. 7 of them were corrected after a review that compared them with the AI labels; the untouched first version is in `original/`. `CT_disagreements.csv` = the 36 slices where the first version and the AI differed (264 of 300 agreed) |
| `check/` | The 100-scan test set. Keep these patients out of training |
| `notebooks/` | Colab notebooks: `01b` first run, `01d` spine, `01e` head and neck. `old/` is no longer used |
| `tools/` | `label_slices.html` = labelling page, `compare_labels.py` = hand labels against AI labels |
| `research/` | `related_work.md` = similar papers, code and products, with licences |
| `spotcheck/` | Picture sheets from early data checks |

AI labels were made from small pictures and are not radiologist labels. Hand labels were made by a team member.
The old CT Head & Neck and Spine scans in `ctmr` are not used; `spine` and `headneck` replaced them.
