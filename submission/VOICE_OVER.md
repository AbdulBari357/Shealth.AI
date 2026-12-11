# Voice-over script

The times match `Body_part_recognition_demo.mp4`. Read at a calm pace, about 145 words per minute.

| Time | On screen | Say |
|---|---|---|
| 0:00 to 0:03 | (title card) | This is Anomate. It names the body part in a scan. |
| 0:03 to 0:09 | (start card) | One Docker command starts the app. It runs on a normal computer, with no GPU. |
| 0:09 to 0:18 | Six sample scans the models never saw, or your own files | You can drop in DICOM files, a folder, a ZIP, or pictures. These six samples are real scans the models never saw. |
| 0:20 to 0:36 | The file says SHOULDER. The picture shows a spine. | This MRI file says shoulder. But the picture clearly shows a spine, and the app says so. In our data, the tag was wrong for about one in four CT slices. That is why we trust the picture. |
| 0:36 to 0:47 | Top left: this slice. On the right: the whole scan. | The number at the top left is for the slice on screen. The answer on the right is for the whole scan, based on five slices. |
| 0:51 to 0:59 | One scan can cover more than one body part | This CT covers the belly and the lower chest. The coloured bar shows which body part each slice shows. |
| 0:59 to 1:07 | The answer changes from abdomen to thorax | As we move up, the lungs and heart appear, and the answer for the slice changes to thorax. |
| 1:07 to 1:14 | Three CT views: lung, soft tissue and bone | The model sees three brightness views of each CT slice: lung, soft tissue and bone. |
| 1:14 to 1:22 | Orange shows where the model found its evidence | And this overlay shows where the model found its evidence, so a person can check its reasoning. |
| 1:23 to 1:29 | Upload a ZIP of DICOM files | Next, we upload a ZIP of DICOM files, as a hospital would. |
| 1:30 to 1:37 | No tag in the file. The answer is neck. | This file has no body part tag at all. From the picture, the answer is neck. |
| 1:37 to 1:52 | X-ray: macro-F1 0.85 on 234 pictures from unseen patients | For X-ray, we trained a separate model. On two hundred and thirty four pictures from patients it never saw, its macro F1 is zero point eight five, and it names ninety one percent correctly. |
| 1:52 to 2:03 | X-ray results by body part. 212 of 234 are right. | In this table, dark squares on the diagonal are correct answers. The main mix-up is between the pelvis and the group called other, which holds contrast studies. |
| 2:03 to 2:13 | Teeth were never in training. All 231 went to a person. | We also showed it teeth, a body part it never learned. It sent every one of them to a person instead of guessing. |
| 2:15 to 2:28 | Only 43% sure, so it asks a person | Here is a hard one. Most of the body is cut off. The model is only forty three percent sure, so it asks a person to check, instead of guessing. |
| 2:30 to 2:41 | CT: macro-F1 0.90 per scan, 59 unseen scans | On CT, the macro F1 is zero point nine zero per scan, on fifty nine unseen scans. The details in the file alone do much worse. |
| 2:42 to 2:50 | Where CT is weak: the border of chest and belly | We also show where not to trust it. On CT, that is mostly the border between chest and belly. |
| 2:51 to 3:01 | MRI: macro-F1 0.97 per scan, 66 unseen scans | On MRI, it is zero point nine seven, on sixty six scans. An AI assistant made those test labels, so read that score with care. |
| 3:02 to 3:09 | Where MRI is weak: necks and chests from new hospitals | The weak spot for MRI is necks and chests from a hospital it has not seen. |
| 3:09 to 3:19 | X-ray from another source: 83% right once names match | For X-ray, we tested a second source. It was right on eighty three percent, once that source's names were matched to ours. |
| 3:19 to 3:28 | (end card) | That is Anomate: X-ray, CT and MRI results on unseen patients, and an app that says when it is not sure. Thank you. |
