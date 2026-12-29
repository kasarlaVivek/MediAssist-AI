# Phase 12 | Service-based college demo

Run Start-Offline-Demo.cmd and use http://127.0.0.1:8000 on the demo computer. Keep the control window open. After changing code, run .\.venv\Scripts\python.exe deploy/stage.py and restart the launcher. It uses the newest staged build.

## Five ways to start

- **Medical image analysis** runs one of three models. Choose a sample to avoid uploads. Operator access is available for authorized research files.
- **Symptom assessment** works without an account, file or network request after the page loads. Personal answers remain in the open React view. Leaving it clears answers. Printing, saving a PDF or opening an external source is a user action outside that view.
- **Comprehensive assessment** lets visitors review fictional symptoms alongside image results. The image scores and educational evidence are independent. There is no combined cancer probability.
- **Explore & learn** provides six sample cases, guided image explanations and the glossary.
- **My reports** opens a private profile. Inside a visit, Assessment history lists the current workspace. A temporary visit expires after inactivity. Create a profile before doing work you want to keep. Keep its access key private.

For a saved symptom example, enter a sample visit or profile, choose Symptom assessment, review answers and explicitly confirm a fictional example. The server accepts only predefined answers. It validates follow-ups and computes its own guidance snapshot. Saved reports support history, reopen, deletion, JSON export and print. Pairwise comparison applies to matching image workflows.

## Implementation and checks

| Phase | Outcome |
| --- | --- |
| 12.1 | Technical scope details collapse. Core safety messages stay visible. |
| 12.2 | Slice A is the default. Slice C now uses held-out glioma 1841 from [Jun Cheng, Brain Tumor Dataset](https://doi.org/10.6084/m9.figshare.1512427.v5), normalized under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Slice 857 remains in the audit and upload folder. The demo example was selected after evaluation and is unsuitable for estimating accuracy. |
| 12.3 | Standalone symptom review, optional fictional SQLite reports and session isolation. |
| 12.4 | Adult breast and neurological questions with conditional follow-ups, duration and change over time. Timing is descriptive and does not reduce urgency. |
| 12.5–12.7 | Priority-ordered educational guidance, immediate warning messages and six linked NHS pages in frontend/src/guidance.json. The guide is limited and has no clinical validation. |
| 12.8 | Findings, next steps and source links in report views. No negative screening claim. |
| 12.9 | Frozen prediction audit below. No new model weights or changes to thresholds. |
| 12.10 | Data readiness reviewed. Training and testing a no-tumor class remain blocked by missing matched controls. |

## Held-out brain classifier audit

Run .\.venv\Scripts\python.exe scripts/audit_brain_classifier.py to reconcile the saved scores with the manifest and evaluation matrix. Rows show the reference label. Columns show the highest-scoring class before abstention.

| Reference | Meningioma | Glioma | Pituitary tumor |
| --- | ---: | ---: | ---: |
| Meningioma | 92 | 7 | 0 |
| Glioma | 3 | 216 | 1 |
| Pituitary tumor | 5 | 0 | 141 |

449 of 465 slices matched (96.56%). The 16 errors involved eight individuals. Five errors had scores at or above 90%. Slice 857 is one of three glioma slices labeled meningioma. Its top score was 97.12%. The audit measures the error and cannot establish a biological or technical cause. Slice-level accuracy does not establish patient-level performance.

Before evaluating a no-tumor model, obtain licensed, independently labeled scans with comparable contrast, modality and preprocessing. Include tumor and negative cases from overlapping acquisition sources. Split by patient before training, reserve an external test set and report sensitivity, specificity, calibration and uncertainty by source. A low tumor score, a small segmentation or a benign tissue patch cannot certify that someone is cancer-free.

## Reproduction

- Run .\.venv\Scripts\python.exe -m unittest discover -s backend/tests -q for the API suite.
- Run npm.cmd test in frontend. The live contract also requires a running isolated API and its test credentials.
- Verify the personal flow with the network inspector, then try a fictional save, history, reopen and delete in a temporary workspace. Check the Slice C label against the actual prediction.
- Only the local Windows demo is covered here. A hosted instance needs its own access controls, sample configuration and persistent storage.
