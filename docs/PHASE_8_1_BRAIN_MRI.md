# Phase 8.1 — Brain MRI research segmentation

Phase 7 user's exported assessment matched Phase 6 exactly and the PDF showed the
real classifier, heatmaps, VLM, clinical context and evidence. Phase 8.1 adds a
separate research model, not a new route in the breast API.

## Dataset decision
We use Medical Segmentation Decathlon **Task01_BrainTumour**, a BraTS 2016/2017
derived dataset. The official task is glioma region segmentation with 4 MRI
channels (FLAIR, T1w, T1gd, T2w), 484 labeled training volumes and 266 official test
images without public labels. It is not a benign/malignant or healthy-vs-tumor
classification dataset. Source: https://medicaldecathlon.com/ ; Antonelli et al.,
The Medical Segmentation Decathlon, Nature Communications (2022),
https://doi.org/10.1038/s41467-022-30695-9 . Data license CC BY-SA 4.0 according
to the publisher; review attribution, data terms and cloud-processing permission
before download or sharing derived images/masks. Do not redistribute raw data
with the project. The 2021 BraTS release is much larger and access can be
restricted; the selected MSD release is a practical adaptation, not raw BraTS
2021. Direct MONAI-hosted copy:
https://msd-for-monai.s3-us-west-2.amazonaws.com/Task01_BrainTumour.tar
(roughly 7 GB; current download availability not tested here).

Expected official root:
```
Task01_BrainTumour/
  dataset.json
  imagesTr/BRATS_*.nii.gz
  labelsTr/BRATS_*.nii.gz
  imagesTs/BRATS_*.nii.gz   # unused
```
Do not use raw BraTS 2021 per-sequence files, converted PNGs, arbitrary clinical
MRI or datasets with other code labels. The data schema requires channel order
and labels 0/1/2/3 and reads the original metadata. All annotated nonzero regions
(including edema) are merged into one binary reference; there is no implied
classification of disease type, grade, malignancy, absence or presence.

## Pipeline
- Deterministic selection of 60 labeled IDs prior to any mask/slice inspection;
  42 train, 9 validation, 9 internal test, seed 42. One entire volume ID stays in
  one split. True cross-ID patient identity is not independently available.
- Copy only selected labeled files from archive, reject path traversal and
  duplicate selected archive entries. No undocumented data conversion.
- Validate paired NIfTI dimensions/affines, four nonconstant finite channels,
  mask IDs and nonempty reference; canonical decoded MRI hash audit and file
  hashes. No near-duplicate audit.
- Canonicalize orientation without registration; normalize nonzero voxels by
  volume and channel, clip to ±5; resize complete axial plane to 160x160.
  Train slices sample up to 24 positive and 12 negative *training* slices per
  subject per epoch. No mask-based cropping; synchronized horizontal flips.
- 2D U-Net, 4 channels, single logit, GroupNorm, BCE + soft Dice loss, AdamW.
  15 epochs max, patience 5, select by validation mean volume Dice. No pretrained
  breast weights. Full axial volume inference restores native canonical grid
  with bilinear logits then thresholds at zero (sigmoid 0.5). All slices evaluated.
- Internal held-out test reports mean/median Dice, IoU, foreground precision and
  recall, specificity and counts. Compare with all-background baseline. Gate:
  at least eight test volumes, mean and median Dice >=.60, mean foreground recall
  >=.50, no completely empty predictions. These are predefined developer research
  targets, **not clinical thresholds**. A gate failure is not hidden; improve
  using validation data, then use a separately frozen independent test if needed.
- Inference produces binary canonical-grid NIfTI and a fixed predicted-area
  axial overlay. No disease probabilities or tumor boundary claims.

## Colab (recommended for training)
Download project ZIP and included notebook. Create
`MyDrive/MediAssist_AI/phase8_1/` and upload
`MediAssist_AI_Phase_8_1.zip` and authorized `Task01_BrainTumour.tar`.
Select a GPU runtime, open notebook, run in order. 60-case baseline may need
substantial time, disk and GPU memory; keep archive on Drive, local temporary
copy and extracted subset. If GPU memory is insufficient, reduce batch size
in training and evaluation (e.g. 4); record the setting. Do not change test
membership after viewing results. No network downloads of model weights.
A new timestamped run is generated; interrupted training is not resumed automatically.

Outputs under Drive:
```
MediAssist_AI/phase8_1/results/<timestamp>/
  manifest.json
  run-01/run.json
  run-01/history.json
  run-01/best.pt
  evaluation/evaluation.json
  inference/result.json
  inference/prediction.nii.gz
  inference/preview.png
```
Share run.json, history.json, evaluation.json, result.json and preview.png
for the Phase 8.1 acceptance review. Keep checkpoint and manifest for future
routing; do not overwrite Phase 2 model.

## Windows merge and local inference
Add ml/brain_mri/, ml/tests/test_brain_mri.py, requirements-phase8_1.txt,
notebook, docs/PHASE_8_1_BRAIN_MRI.md; update README.md, PROJECT_PROGRESS.md,
docs/PROJECT_ROADMAP.md. No existing UI/API or breast ML modifications.
Preserve .venv, .env, data, artifacts, storage. In your existing environment:
```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-phase8_1.txt
.\.venv\Scripts\python.exe -m unittest ml.tests.test_brain_mri -v
```
Local optional extraction and manifest generation (same official archive and seed):
```powershell
.\.venv\Scripts\python.exe -m ml.brain_mri.run extract --archive "data/raw/Task01_BrainTumour.tar" --output "data/raw/Task01_BrainTumour" --max-cases 60 --seed 42
.\.venv\Scripts\python.exe -m ml.brain_mri.run prepare --root "data/raw/Task01_BrainTumour" --output "data/manifests/brain-mri-v1/manifest.json" --max-cases 60 --seed 42
```
Copy the trained best.pt from Colab into
`artifacts/models/phase8_1/run-01/best.pt`. Select the fixed test image from the
manifest, and run CPU inference into a fresh folder:
```powershell
$manifest = Get-Content data/manifests/brain-mri-v1/manifest.json -Raw | ConvertFrom-Json
$image = $manifest.splits.test[0].image
.\.venv\Scripts\python.exe -m ml.brain_mri.run infer --checkpoint "artifacts/models/phase8_1/run-01/best.pt" --image "data/raw/Task01_BrainTumour/$image" --declare-msd-input --device cpu --output artifacts/reports/phase8_1/inference
```
This declaration is not automatic modality verification. Do not run on real
patient records. Actual GPU results and independent review required. UI brain
MRI remains disabled; add distinct 4D upload, segmentation report/visualization
and model routing in Phase 8.5 after accepted model evaluation; Phase 9 handles
separate clinical vocabulary/evidence. No arbitrary fusion and no breast-specific
RAG for brain cases.

## Local software verification
Nine new tests passed with generated NIfTI volumes: deterministic split,
archive safety, duplicate rejection, bytes tamper rejection, invalid geometry,
channel and label rejection, metrics, native-grid prediction, full one-epoch
train/evaluate/infer with a 32-pixel fixture model, and a separate real 160-pixel
network forward/backward test. Complete ML regression suite passed (135 tests).
The fixture performance is not a benchmark and the fixture gate was not passed
(only two test volumes). Nibabel 5.5.0 installed and exercised here. The real
MSD archive, actual GPU training, Colab runtime and performance were not
executed or verified here; use the notebook and submit actual outputs.
