# Phase 9.5 — Independent brain tumor-type classifier
Implementation of planned 9.5.1–9.5.5 as one update and one Colab notebook.
Real data download, training, held-out metrics, clinical validation and
Windows model-backed acceptance are pending. No checkpoint or research
metrics are fabricated. Phase 9.4 user confirmed all remaining checks.

## Dataset and scope
Cheng, Jun (2017), brain tumor dataset, Figshare v5:
https://doi.org/10.6084/m9.figshare.1512427.v5
Cheng et al., PLOS ONE 2015: https://doi.org/10.1371/journal.pone.0140381
Paper reports 3,064 T1-weighted contrast-enhanced slices from 233 patients:
meningioma 708, glioma 1,426, pituitary tumor 930. Dataset is reported as
CC BY 4.0. Figshare v5 reports null license fields (user Colab check).
The corrected downloader accepts explicit rights for the exact DOI from
DataCite (including the official /legalcode URL, confirmed in user metadata) or an official later CC BY 4.0 record only when all four original
archive names, sizes and MD5 fingerprints match v5; evidence is recorded
and verified. The archive names are the four published slice ranges. The
original Figshare artifact/API could not be accessed directly in the
development environment; verify download in Colab. No dataset mirror is
substituted. If explicit license evidence is not found, stop for review. Dataset contains known tumors only, not normal controls, and
does not support benign versus malignant or grade classification.
Dataset slices are 2D; not four-sequence NIfTI volumes, and not FLAIR.
No ground-truth tumor masks used as features. Only authorized research
material; no identifying or real clinical patient records in the app.

## Training contract
Preprocess MATLAB v7.3 image/label/PID from original archive, verify counts,
normalize finite native 256×256 or 512×512 full slice with nonzero 1st–99th percentiles to 8-bit PNG;
512×512 canonical PNG (native 256 pixels are bilinearly upsampled after normalization);
resize to 224×224, grayscale replicated RGB, ImageNet normalization.
Patient IDs are hashed; group patients connected by identical normalized
or model-size pixels before frozen approximately 70/15/15 group-disjoint
split. Audit patient overlap, cross-class duplicate conflicts, exact
pixel/model-pixel overlap and class coverage. No guarantee against all
near-duplicates or institution confounding. Test split not used in model
selection. Training balances patient/class sampling, mild horizontal flip,
ImageNet initialized EfficientNet-B0, AdamW, max 12 epochs, early stopping
patience four, validation patient mean-score macro-F1 selection. Fit
temperature on validation slice NLL only. Test once after freeze; record
slice and patient metrics (mean probabilities across available slices),
accuracy, balanced accuracy, macro-F1, per-class precision/recall/F1,
confusion matrices and abstention coverage. Gate before use:
patient macro-F1 >= 0.60, every patient class recall >= 0.40, >=25 test
patients. Development thresholds, not clinical accuracy. Report scores
and a fixed 0.65 abstention threshold, not validated probabilities.
Grad-CAM coarse target-class evidence; not tumor boundary. If no positive
map, withhold. No new dependencies locally; Colab may need h5py.

## Colab — single notebook
1. Make Drive folder MyDrive/MediAssist_AI/phase9_5; upload the local update
   ZIP unchanged. Upload/open notebooks/Phase_9_5_Brain_Tumor_Classification.ipynb
   using Colab. Choose T4 GPU and run all cells in order.
2. Source version/license/MD5 are checked before extracting; local cohort
   manifest records SHA-256. If source API/ZIP fails, share exact error and
   do not substitute Kaggle or a combined no-tumor dataset.
3. Check manifest audits and training logs; output is saved under
   MyDrive/MediAssist_AI/phase9_5/results/<run>/bundle.
4. Download evaluation.json and the generated
   MediAssist_AI_Phase95_Classifier_Bundle.zip. If the gate is false, share
   evaluation for review; do not force local enablement or select repeated
   runs based on test metrics.
5. If passed, extract bundle ZIP into artifacts/models/phase9_5 (so four
   required files directly inside bundle/). Optional samples/ contains
   one deterministic test PNG per class, selected by slice ID, not success.
   Training history and all source/manifest checks in bundle.

## Local upgrade / acceptance
Stop frontend and backend, dry-run then apply Phase 9.5 ZIP over 9.4.
From project root:
```powershell
.\.venv\Scripts\python.exe -m unittest discover -s backend/tests -v
.\.venv\Scripts\python.exe -m unittest discover -s ml/tests -q
cd frontend
npm test
npm run build
```
Restart backend/frontend, connect using existing operator token.
Model registry and Brain tumor type workspace show missing/invalid/failed
research bundle until the trained version is installed. Bundle digests,
manifest contract, test metrics recomputation and gate are verified on
read; checkpoint is loaded with weights_only=True, CPU architecture and
metadata validated; no local model downloads. Local operator must trust
and preserve their own run artifacts. This is not cryptographic signing or
external validation. Files in the bundle are produced by user-authorized
Colab run; never use untrusted checkpoint files.

Choose Brain tumor type > Exact held-out normalized T1-CE PNG, select a
sample from bundle/samples, confirm known-tumor research declaration, run.
Check distinct MA-BRAINCLASS- report ID, 3 model scores, abstention if
below threshold, normalized image and Grad-CAM if available, export/print
and shared history. Scores need not be correct for each example. Existing
breast MA-BREAST and U-Net MA-BRAIN reports stay distinct. A second
optional mode accepts an explicitly declared compatible preprocessed
512x512 grayscale 8-bit PNG known-tumor CE-T1 research slice, unvalidated
outside cohort; rejects exact development-cohort matches. No modality or
tumor-presence verification. No arbitrary image or normal-scan support.
Never reuse the Phase 9.4 FLAIR display cache for classifier input.

Classifier uses independent input and storage/API. A repeated synthetic
case ID does not establish patient linkage. No U-Net segmentation,
neurological context or RAG evidence is attached automatically to the
independent classifier. Maintain separate reports in shared history; safe
same-exam combination requires a later independently validated bridge.
Browser print styling follows existing reports, but final actual Windows
PDF and original-data GPU training remain unverified.

Phase 9.5.5: separate explicit fictional neurological context and educational
evidence can now be created per classifier report, not copied from another
report. The original report, scores and image artifacts are invariant. See
PHASE_10_FINAL_INTEGRATION.md. The original Colab run is verified from user
evaluation artifacts; no retraining is required to install the release.
