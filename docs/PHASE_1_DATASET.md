# Phase 1 — BreaKHis dataset preparation

## Objective

Prepare the authorized BreaKHis v1 dataset for binary breast histopathology patch classification, without training a model. Class 0 = benign, class 1 = malignant. Outputs are versioned split manifests, audit results, descriptive plots and PyTorch DataLoaders. This is research only; labels refer to the source samples, not a clinical diagnosis.

## Dataset acquisition and permission

Official source: https://web.inf.ufpr.br/vri/databases/breast-cancer-histopathological-database-breakhis/

Official archive (HTTPS redirect): https://www.inf.ufpr.br/vri/databases/BreaKHis_v1.tar.gz

The university specifies non-commercial research and citation of the original paper. Review the page and complete its requested download form. Do not share raw images or derived image previews publicly without checking the terms. The archive is around 4.27 GB (3.98 GiB); allow at least 12 GB free for archive, extracted images and Python packages. Do not download an unverified mirror or preprocessed split if the goal is reproducibility.

Citation: Spanhol FA, Oliveira LS, Petitjean C, Heutte L. A Dataset for Breast Cancer Histopathological Image Classification. IEEE Transactions on Biomedical Engineering. 2016;63(7):1455–1462. DOI: 10.1109/TBME.2015.2496264.

The official page includes conflicting totals (9,109 in its introduction and 7,909 in the class table). Our source download yielded 7,909 candidate PNGs. The SHA-256 of the downloaded archive is `d118014cf8a58f6d1fc4571e55efb523c932c85cfba2fb05627e455fc40bd640` (locally measured, not a publisher-provided checksum). Compare against your downloaded file to reproduce the same bytes.

## Setup (Windows, PowerShell, existing Phase 0 project)

Do not recreate the frontend/backend. Merge the supplied Phase 1 source into your existing project (if you modified Phase 0, copy the new directories/files and merge README/progress instead of replacing your changes). Keep your existing .env and .venv.

From the root, with Phase 0 Python already installed:
```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-phase1.txt
.\.venv\Scripts\python.exe -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -c "import torch, torchvision; print(torch.__version__, torchvision.__version__, torch.cuda.is_available())"
.\.venv\Scripts\python.exe -m pip check
```
Expected CUDA output on the supplied Intel Iris Xe system: False. The project uses CPU here. Use a compatible CUDA-enabled PyTorch pair in Colab when training in Phase 2; don't install the CPU wheels over Colab's GPU environment.

Download the original archive through your browser and move it into `data/raw/BreaKHis_v1.tar.gz`. Alternatively, after reading the terms, download via PowerShell (resume supported):
```powershell
curl.exe -fL -C - -o data/raw/BreaKHis_v1.tar.gz https://www.inf.ufpr.br/vri/databases/BreaKHis_v1.tar.gz
Get-FileHash data/raw/BreaKHis_v1.tar.gz -Algorithm SHA256
```

Extract once with a safe extractor (destination must not already exist):
```powershell
.\.venv\Scripts\python.exe -m ml.data.extract --archive data/raw/BreaKHis_v1.tar.gz
```

Directory example from the official archive:
```text
data/raw/breakhis/
  BreaKHis_v1/
    histology_slides/breast/
      benign/SOB/tubular_adenoma/SOB_B_TA_14-16184CD/400X/
        SOB_B_TA-14-16184CD-400-024.png
      malignant/SOB/ductal_carcinoma/...
```

For an already-extracted archive, use your actual root path with --root. Do not move data into a public Git repo.

## Prepare and inspect

```powershell
.\.venv\Scripts\python.exe -m ml.data.prepare --root data/raw/breakhis --output data/manifests/breakhis-v1
```
Output directory must be new; this prevents silently overwriting an experiment split. Reruns with identical inputs/config produce the same split. A separate new output path should be used for verification. Manifest paths are relative to the provided root, so the same folder structure works across operating systems.

Outputs:
- all.csv, train.csv, val.csv, test.csv: relative image path, source label, subtype, magnification, specimen ID, conservative patient group, image size, file hash and decoded pixel hash.
- rejected.csv: excluded malformed, unreadable or duplicate image paths and reasons.
- statistics.json: actual counts, stratified split statistics, leakage audit, config.
- distribution.png: retained image classes, magnification and patient-group split distribution.
- training_examples.png: original images sampled only from training (local research use).

## Validation and splitting decisions

- Use source filename pattern and class/subtype consistency plus directory class validation. JPEGs or unrelated files are not part of the official PNG inventory.
- Decode every candidate with Pillow and OpenCV; verify PNG integrity and RGB consistency. Hash both bytes and decoded pixel content. No silently substituted images.
- For exact decoded duplicates within a patient group/class, keep one deterministically (lexicographic path); quarantine all copies for exact duplicates crossing groups/classes. Near-duplicate/tissue-overlap detection is not implemented and remains a limitation.
- The documented filename contains year and slide/patient identifier, sometimes with letter suffixes. Retain full specimen ID, but conservatively merge suffix variants under year + numeric ID to prevent obvious related-specimen leakage. This is an inferred grouping, not verified individual identity beyond the dataset's documented identifiers. If a group contains both labels, abort and investigate.
- Stratify by group label with seed 42 and 70/15/15 target proportions. Integer rounding and unequal images per group mean exact image ratios vary. Groups, specimen IDs, file hashes and pixel hashes are forbidden across splits. Both labels must occur in each split.
- Never use validation or test images for augmentation or training; do not adjust the pipeline based on test metrics in Phase 2.

## Preprocessing and DataLoader

Pillow opens RGB images; torchvision resizes the shorter side to 256 using bicubic interpolation and center-crops to 224×224 (EfficientNet-B0 pretrained input). Training only: random horizontal/vertical flips and mild 15-degree rotation. No stain normalization or aggressive color transformations at this phase. Rescale and normalize using ImageNet mean [0.485, 0.456, 0.406] and std [0.229, 0.224, 0.225]. Validation/test are deterministic and have no augmentation. Preprocessing happens on demand; no duplicate set of resized files is written.

```powershell
.\.venv\Scripts\python.exe -m ml.data.check_loaders --root data/raw/breakhis --manifests data/manifests/breakhis-v1 --batch-size 16 --workers 0
```
Expected: finite float32 image tensor (16, 3, 224, 224), int64 labels (16,), and a PASS message for all three splits. The test loads batches, not a training epoch. Default worker count 0 avoids Windows process-spawn issues.

Automated tests:
```powershell
.\.venv\Scripts\python.exe -m unittest discover -s ml/tests -v
.\.venv\Scripts\python.exe -m unittest discover -s backend/tests -v
```
Synthetic test fixtures are generated exclusively for unit tests (corruption, duplicates, split leakage, transforms); they are not research data and never appear in reported dataset statistics.

## Colab later

Phase 2 will reuse the frozen manifests and config from Phase 1. Transfer authorized data, code and manifests through your own permitted storage, preserving relative paths. Run integrity checks on transfer. GPU availability varies. Do not start training until Phase 1 has been approved.

Source for exact pretrained preprocessing: https://docs.pytorch.org/vision/main/models/generated/torchvision.models.efficientnet_b0.html
CPU installation reference: https://pytorch.org/get-started/locally/

## Measured verification — official archive

Verified in the development workspace with the original 4,273,561,758-byte archive. All 7,909 candidate PNGs passed decoding/filename validation (2,480 benign, 5,429 malignant). Exactly 125 within-group duplicate decoded images (all malignant) were excluded; no cross-group exact duplicates or corrupt PNGs were identified. Retained: 7,784 images (2,480 benign, 5,304 malignant). Of retained images, 7,710 are 700×460 and 74 are 700×456. The official publication describes 82 patients, but the filenames expose 81 distinct year/full specimen identifiers; conservative suffix merging produces 70 groups. These groups are not independent confirmed patient identities; grouping reduces risk of related-specimen leakage. No claim is made that near-duplicate tissue or undocumented identities are absent.

| Split | Groups | Images | Benign | Malignant |
|---|---:|---:|---:|---:|
| Train | 49 | 5,107 | 1,220 | 3,887 |
| Validation | 10 | 1,542 | 749 | 793 |
| Test | 11 | 1,135 | 511 | 624 |

- Real DataLoader batch tensors (16, 3, 224, 224), labels (16,) for all splits; finite float32 images, int64 labels.
- Independent rerun of split assignment on the inventory produced identical mapping.
- Zero cross-split overlap by group, full specimen identifier, file SHA-256 and decoded-pixel SHA-256.
- 5/5 Phase 1 tests and 5/5 Phase 0 backend regression tests passed.
- Actual measured [statistics](PHASE_1_RESULTS.json) and [distribution plot](PHASE_1_DISTRIBUTION.png) included. Raw images, sample previews and manifests are not redistributed; regenerate on your laptop using setup instructions.
