# Phase 8.2.2 — Hybrid MRI display-pixel audit

Phase 8.2.1 actual GPU result: 16/16 valid constrained votes, 8 pending
proposals, 0 unresolved; generation 68.057 s; all four brightness responses
claim no clear difference. All outline responses claim visible. The exact
uploaded report SHA-256 is
51343af3d559447c9c32510c7b54f7cf7d44638650e2feac81a3663dc701ae28.
The prior format gate passed but every observation still needs review.

The new module replays those actual MedGemma observations on **the exact four
original PNGs** from Phase 8.2.1. It does not invoke MedGemma, load its weights,
load the U-Net or change the prediction. No dataset archive, GPU or HF token
needed. Use only authorized research files. CPU local/Colab compatible.

## Audit method
- Verify Phase 8.1 result.json SHA-256 and checkpoint/manifest/input identifiers
  against VLM report; require identical individual PNG byte hashes and fixed
  slices/channels; recompute original reversed vote mappings and summary.
  Hashes establish binding, not authentication. No WebP replacements.
- OpenCV measures connected components/external contours of displayed pixels
  at intensity >=8; these are not a U-Net mask or anatomical region.
- NumPy splits the displayed image into left/right halves at fixed image
  midpoint, mirrors right half, skips odd center column, requires 128 foreground
  pixels each and at least 128 overlapping pairs, >=65% foreground overlap.
- Report foreground mean intensity difference, 16-bin histogram total
  variation, mirrored paired mean absolute pixel difference, fraction of
  mirrored pixels differing >=48 grayscale units. Strong proxy if
  (mean difference >=15 and histogram TV >=0.20) or
  (pair MAE >=20 and large-difference fraction >=0.20). Low proxy if
  mean <=3, TV <=0.10 and MAE <=5; otherwise indeterminate.
  Fixed demonstration thresholds, not learned from the test or validated
  clinically. No registration, no anatomical laterality, no pathology
  interpretation. Normal asymmetry, slice choice and display window can affect
  these metrics.
- A no-clear-difference proposal and a strong difference proxy (or a visible
  difference proposal with a low proxy) are flagged as proxy conflicts.
  Proxy consistency is not proof of a correct visual observation. Outline
  claims remain manual-review-only even if a connected contour exists.
- Preserve every original model proposal; never auto-repair or auto-accept
  any claim. Original VLM and inference JSONs copied byte-for-byte.
  The Phase 8.1 reported foreground voxel count is included separately,
  explicitly not remeasured: the original inference JSON lacks a signed
  mask hash. The region includes edema. No physical tumor volume claims.
- Human review of every audited observation is required. Indeterminate and
  conflicting cases are not hidden. No clinical validation or new accuracy
  claim. This is one frozen research case, not a model performance benchmark.
  Synthetic contrast/identical-half controls are unit tests of the logic only.

## Google Drive / Colab (CPU runtime)
Upload new project ZIP to MyDrive/MediAssist_AI/phase8_2_2. Retain exact
Phase 8.2.1 folder: vlm_observations.json and all four PNGs. Retain Phase 8.1
inference/result.json. Open notebook and run in order; the exact prior
report and inference hashes are selected automatically if unique. If not,
set OBS or INFERENCE to correct original file paths. No token required.

Outputs: hybrid_observations.json, hybrid_review_template.json,
source_vlm_observations.json, source_inference.json and the four original
PNGs. Share the hybrid JSON and template for the next review.

## Windows
Merge source ZIP; preserve .env, .venv, data, artifacts and storage.
Install requirements-phase8_2_2.txt if dependencies are missing.
```powershell
.\.venv\Scripts\python.exe -m unittest ml.tests.test_phase822 -v
.\.venv\Scripts\python.exe -m ml.brain_mri.hybrid audit --observations "artifacts/reports/phase8_2_1/demo/vlm_observations.json" --images "artifacts/reports/phase8_2_1/demo" --inference "artifacts/reports/phase8_1/inference/result.json" --output "artifacts/reports/phase8_2_2/demo"
```
Use actual existing result paths, not necessarily the illustrative demo
folder. Output directory must not exist. Copy hybrid_review_template.json
to review.json, have a research reviewer inspect exact images and record
accept/reject/uncertain for each original observation. Then:
```powershell
.\.venv\Scripts\python.exe -m ml.brain_mri.hybrid review-summary --folder "artifacts/reports/phase8_2_2/demo" --review "artifacts/reports/phase8_2_2/demo/review.json" --output "artifacts/reports/phase8_2_2/demo/review_summary.json"
```
Review summary reports coverage, not verified reviewer identity or clinical
factuality. The completed two-domain project must still route MRI and breast
separately in Phase 8.5; neurological context and RAG stay Phase 9.
