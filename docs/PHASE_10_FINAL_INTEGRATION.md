# Phase 10 — MediAssist AI final research integration

This release implements Phase 9.5.5 and 10.1–10.3 and prepares 10.4.
Actual Windows model-backed acceptance is pending; no clinical deployment
or external validation. The project is deliberately limited to breast
histopathology, four-sequence glioma MRI region estimation, and independent
known-tumor T1-CE slice classification. No additional cancer types.

## Verified research evidence
User-provided Phase 9.5 verification ZIP: original Figshare v5, 3,064 slices
from 233 patients; train/val/test = 2,134/465/465 slices, 165/34/34 patients.
Native 256/512 dimension normalization and canonical 512 grayscale PNG,
model-size 224. Tesla T4, 9 epochs, best epoch 5, temperature 1.25. Internal
test slice accuracy 96.56%, macro-F1 95.97%; patient-level accuracy
94.12% (32/34), macro-F1 94.66%. Three model reports and Grad-CAM outputs
matched frozen scores/pixel hashes. One glioma was incorrectly classified
as meningioma at 97.12% model score; maps can be diffuse. Never use scores
as diagnostic probabilities; not a normal-vs-tumor or malignancy classifier.
Weights were not uploaded; independent model execution here is not proven.

## 9.5.5 / 10.1
Classifier report: independent case identity, input provenance, immutable
image scores, internal cohort performance with denominator, explicit
high-score error warning, input/Grad-CAM side by side and individual views.
Optional neurological context is independently typed with explicit
synthetic review and separate revision-bound evidence. No image/history
linkage or score fusion. No MedGemma automatic inference on the classifier.
Existing MRI context, evidence, visualizer and breast workflows unchanged.
History uses stable unique report IDs and base report filesystem timestamp
(not acquisition time), sorted across workflows. Legacy reports are not
rewritten. Context sidecars and evidence are stored beside their own report;
editing context invalidates evidence, not image results.

## 10.2 / 10.3
Synthetic backend/API tests exercise CPU random-weight fixture, protected
routes, invalid inputs, cross-workflow isolation, revision conflicts,
negated topics, unchanged image scores, history, and storage separation.
ML regression and frontend component tests plus production build. Real
trained MRI/breast/classifier weights are supplied only by operator.
Read-only local preflight checks directory isolation, configured token
(not exposed), and artifact availability. Local loopback, single worker,
no remote deployment or PHI. Existing .env and reports preserved.

## 10.4 operator acceptance (after source update)
From project root, with servers stopped, extract update ZIP and execute
the included apply_update.py --project . to dry-run, then --apply. Check
any conflict rather than overwriting locally changed source. Existing
Phase 9.4 model/data/report files stay in place. Copy only the verified
Phase 9.5 Colab bundle to artifacts/models/phase9_5/bundle. Source remains
unchanged in Drive. Required best.pt, manifest.json, evaluation.json,
bundle.json; samples/ and training_history.json recommended. Do NOT copy
checkpoint from unknown parties or use untrusted pickle.
Then:
```powershell
.\.venv\Scripts\python.exe scripts/phase10_preflight.py --require-models
.\.venv\Scripts\python.exe -m unittest discover -s backend/tests -v
.\.venv\Scripts\python.exe -m unittest discover -s ml/tests -q
cd frontend
npm test
npm run build
```
Start existing backend via project root:
```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```
Second terminal from root: cd frontend; npm run dev. Use existing operator
token. Confirm model registry, breast held-out sample and its report,
BRATS_009 compatible research MRI (with declared input), exact classifier
sample from bundle/samples, all three score displays and unique IDs. Check
each context save/edit/retrieve/clear, ensure image finding unchanged;
print each report and verify required warnings, source evidence, history,
filter, export and delete (delete only disposable demo assessments).
Compare actual classifier report to frozen scores; known glioma example
857 can be wrong with high score; correct behavior displays the model
output, not a fabricated correct class. Do not claim local acceptance until
these checks pass. No clinical deployment.

## Phase 10.4 Windows acceptance, 2026-12-28

All six groups exercised on Windows with the local trained checkpoints,
synthetic case IDs and isolated storage. A temporary process token enabled
the protected API for this run. Normal startup still requires a local
PHASE6_API_TOKEN. No changes to .env, checkpoints or existing report stores.
Preflight passed for the isolated configuration. Backend 49/49, ML 171/171,
frontend 30/30 including live React/API, production build successful.
The console wrapper failed to encode a checkmark after saving the successful
Vitest log. See artifacts/reports/acceptance104/suite.log.

| Input | Observed research output |
| --- | --- |
| sample_01.png | Benign score 91.50%, Grad-CAM available, matching VLM answered |
| sample_02.png | Malignant score 99.87%, Grad-CAM available, no clinical branch |
| BRATS_009.nii.gz | Compatible mode, 222605 foreground voxels, 222.605 cm³ annotation estimate including edema |
| Glioma 857 | Incorrect meningioma prediction, 97.12% |
| Meningioma 60 | Meningioma score 99.66% |
| Pituitary 939 | Pituitary tumor score 97.80% |

The demo draft hash matched the handoff. Simulated review accepted structured-001
and note-001 through note-003, leaving note-004 through note-006 unresolved.
Evidence was partial. The live test now previews evidence and targets the
newly created UUID for deletion even when a case ID is reused.

All nine classifier scores matched the frozen evaluation within 0.000002
absolute error. Grad-CAM returned PNGs. Both neurological workflows saved,
retrieved and reopened evidence, rejected stale revisions after editing
(409) and cleared context without changing report IDs or image outputs.
Malformed classifier input returned 422.

Headless Edge reopened six distinct reports through filtered history, decoded
three MRI planes, exported JSON, and printed to PDF. Checked report identity,
research text in print mode and absence of the temporary token in JSON.
Deleted a disposable assessment and confirmed 404, locked and reconnected.
PDFs were generated programmatically without manual page-by-page review.
Research software checks only. Clinical and external validation remain open.
Local evidence package is artifacts/reports/acceptance104/Phase10-4.zip.
