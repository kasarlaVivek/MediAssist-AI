# Phase 8.2 — MRI visual observations with MedGemma

Phase 8.1 actual supplied output: epoch 3 checkpoint; mean validation Dice
0.807588; internal test mean Dice 0.883035, IoU 0.794119, recall 0.947316,
precision 0.832495, 9 volumes, 0 empty predictions; developer gate passed.
The supplied JSONs share checkpoint SHA-256
`a4017d64584db2a2eb1177d26d6e37e3d1ee2026ebc5d38c64bab87e75c9188e`.
The actual checkpoint and MRI bytes were not supplied in this workspace.

Phase 8.2 adds independent image appearance observations, not a radiology
report or disease prediction. The pinned MedGemma 1.5 4B IT GPU adapter is
reused unchanged. No retraining. The existing breast pipeline is untouched.

## Colab
Upload `MediAssist_AI_Phase_8_2.zip` to MyDrive/MediAssist_AI/phase8_2.
Open the Phase 8.2 notebook in a GPU runtime; set the existing Phase 8.1
timestamp directory (the notebook auto-selects only a unique matching
checkpoint). Use the same authorized MSD archive in phase8_1 and HF_TOKEN
secret after accepting the model terms. No new dataset is required.
The notebook extracts just dataset.json and the first frozen held-out MRI
from the archive, verifying hashes against the original manifest. No labels
are extracted. It does not rerun inference or train.

Input dependencies from existing Phase 8.1 Drive run:
manifest.json, run-01/best.pt, evaluation/evaluation.json,
inference/result.json; Task01_BrainTumour.tar. The actual supplied result
hash and input hash must match. A manifest and report are self-reported
provenance, not authenticated evidence.

The notebook renders original grayscale FLAIR and T2w at the center axial
index and at the already-recorded prediction preview index (deduplicated).
No colored mask, annotation, predicted label, clinical history or test
reference is supplied to the VLM. The latter slice selection is influenced
by the segmentation; it is a demonstration, not independent validation.
Each rendering is a full plane with its recorded intensity-window limits.
Two fixed appearance questions per image, with reversed A/B mappings,
require exact single-letter answers and agreement or abstention. Even
consistent answers are not verified observations. No free-text diagnosis,
anatomical laterality, tumor grade, clinical confidence, or management advice.

Outputs under phase8_2/results/<timestamp>:
- vlm_observations.json (provenance, generated choices, review status, summary)
- review_template.json (mark accept/reject/uncertain after examining matching
  rendered image; preserve original output)
- axial_*_FLAIR.png, axial_*_T2w.png (authorized research images only)

Review every pending observation against its exact image. The functional
review is complete only after all proposals have been reviewed, with
rejection and unresolved counts reported separately. Do not claim clinical
factuality or independent model accuracy from a single case. A later
separately frozen, independently annotated benchmark is required.

## Windows merge
Merge source ZIP preserving existing .env, .venv, artifacts, data, storage and
local changes; install requirements-phase8_1.txt if not already installed.
Run:
```powershell
.\.venv\Scripts\python.exe -m unittest ml.tests.test_phase82 -v
```
Copy the Phase 8.2 output folder to artifacts/reports/phase8_2/<timestamp>.
Keep the Phase 8.1 best.pt in artifacts/models/phase8_1/run-01/best.pt.
The locally imported report remains review-required; GPU generation is done
on Colab, not the Windows Intel iGPU.

## Deferred
The existing roadmap places modality-aware backend/React routing in 8.5 and
neurological clinical vocabulary and RAG in Phase 9. Do not send MRI through
breast endpoints or use breast-specific evidence for neurological cases.
The current phase is intentionally offline pending actual GPU output review.

After a human checks the PNGs, copy review_template.json to review.json and
replace each unreviewed decision with accept, reject or uncertain. Do not edit
the original observations JSON or PNGs. Run:
```powershell
.\.venv\Scripts\python.exe -m ml.brain_mri.vlm review-summary --folder artifacts/reports/phase8_2/demo --review artifacts/reports/phase8_2/demo/review.json --output artifacts/reports/phase8_2/demo/review_summary.json
```
This checks exact report and image hashes and review coverage, not reviewer
identity or clinical factuality. An empty proposal set remains incomplete.
