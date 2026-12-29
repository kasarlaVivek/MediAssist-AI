# Phase 8.5 — Breast and brain MRI research integration

## Approved scope
Only the two cancer-domain research workflows remain in the dashboard:
breast histopathology (existing EfficientNet-B0, Grad-CAM, imported VLM,
fictional clinical context and breast evidence) and brain glioma MRI
(Phase 8.1 U-Net, binary whole annotated region, including edema). Breast
clinical-context-only is still available; it is not a third modality.
Unsupported modality placeholders removed. No neurological symptom analysis
or RAG until Phase 9. No diagnostic claims, arbitrary clinical MRI, live
MedGemma, probability fusion or treatment decisions.

## MRI route
Separate bearer-protected /api/v1/mri/models and /api/v1/mri/assessments
(GET list, POST binary upload, GET /{id}, DELETE /{id}, GET
/{id}/artifacts/segmentation-preview or segmentation-mask).
Case ID SYN-..., data_mode=synthetic and declare_msd_input=yes explicit.
Raw application/octet-stream upload, 128 MiB bounded streaming; client
cannot supply local paths or choose checkpoints. No user-supplied NIfTI is
decompressed until its exact compressed file SHA-256 matches the nine
frozen internal held-out MRI files in the actual Phase 8.1 manifest.
The pinned accepted checkpoint/evaluation file hashes and manifest
fingerprint must match. This limits scope to authorized original MSD
research files only, not arbitrary scans or a general diagnostic system.
CPU U-Net inference on full axial volume, no training or model download.
Bounded isolated report storage, raw input deleted after inference, fixed
artifact names and protected downloads, shared single-worker analysis lock
with breast workflow. No raw patient data or cloud upload.

MRI report includes new CPU segmentation, mask and preview, provenance and
limitations. Historical MedGemma/hybrid audit imported only for the exact
BRATS_038 input and approved checkpoint with exact Phase 8.2.2 report hash;
the original source report, inference and PNG hashes are rechecked and
display-pixel audit recomputed. No conflicts automatically accepted.
Historical prediction-selected slice may differ from current CPU inference.
For other held-out MRI volumes, VLM/hybrid unavailable, not fabricated.
MRI contains explicit Phase 9 deferred context/evidence statuses. Existing
breast endpoints and storage unchanged; model registry adds MRI status.

## Local artifact prerequisites
Use the actual Phase 8.1 run and Phase 8.2.2 copied folder from the last
update. Paths default to:
- artifacts/models/phase8_1/run-01/best.pt
- data/manifests/brain-mri-v1/manifest.json
- artifacts/reports/phase8_1/evaluation/evaluation.json
- artifacts/reports/phase8_2_2/<timestamp>/hybrid_observations.json
  plus source_vlm_observations.json, source_inference.json and all four
  original PNGs in the SAME folder.
If different, set PHASE85_CHECKPOINT, PHASE85_MANIFEST, PHASE85_EVALUATION
and PHASE85_HYBRID_DIR (the exact folder or its immediate parent) in the
local .env or backend process environment. Do not overwrite .env. Preserve
old browser token flow. Exact hash checks are mandatory; do not modify
artifacts or disable them to force availability.

Upload original BRATS_038.nii.gz from Task01_BrainTumour/imagesTr (not mask,
not screenshot or PNG). Verify SHA-256:
31e49032920db4d8510c4278bbedb0a8916b9972b7141fcd851360ef29772568.
If you have the original authorized archive in Google Drive but not the
sample locally, use the optional Phase_8_5_Extract_MRI_Sample notebook (CPU,
no model downloads). Or locally use the existing extractor and original
archive/manifest if available:
```powershell
.\.venv\Scripts\python.exe -m ml.brain_mri.vlm extract-sample --archive "data/raw/Task01_BrainTumour.tar" --manifest "data/manifests/brain-mri-v1/manifest.json" --output "data/raw/phase85_demo"
```
This outputs data/raw/phase85_demo/imagesTr/BRATS_038.nii.gz. Choose a
fresh extraction folder; leave the original archive intact.

## Windows verification and run
Merge Phase 8.5 source-only patch. Keep local data, model, report, .env,
.venv, node_modules, storage. No new framework dependencies:
```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-phase8_1.txt -r requirements-phase8_2_2.txt
.\.venv\Scripts\python.exe -m unittest backend.tests.test_phase85 -v
.\.venv\Scripts\python.exe -m unittest discover -s backend/tests -v
cd frontend
npm test
npm run build
```
Restart old backend and frontend processes. From project root terminal 1,
reuse existing local token (never share it or put it in VITE_* variables):
```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --workers 1 --no-access-log
```
From terminal 2:
```powershell
cd frontend
npm run dev
```
Open http://localhost:5173, connect with same Phase 6 operator token.
Choose Brain MRI (separate tab or case setup card); inspect model status.
If unavailable check paths and accepted SHA-256 values. Use SYN-MRI-001,
upload exact original sample, confirm authorized research use, and run
segmentation. CPU can take several minutes. If timed out, refresh history
rather than immediately rerunning. Expect segmentation preview and mask
download, JSON export and MRI history. Check historical review status:
for exact demo with all prior artifacts there should be four proxy
conflicts and four manual-review-only outline proposals, zero human-confirmed
observations. New CPU voxel count need not exactly match historical GPU count.
Run existing breast demo separately; never enter real patient records.

## Verification boundary
Automated tests cover real CPU inference on generated NIfTI and untrained
fixture weights, token protection, exact-file allowlist, report separation,
artifact downloads/deletion, hybrid source binding, bad upload behavior,
and React MRI routing. Fixture weights/metrics are not published research
performance. Actual Windows checkpoint inference and user visual review
remain required. No Phase 9 functionality enabled.
