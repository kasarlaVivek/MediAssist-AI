# Phase 3 — Grad-CAM explainability and review

## Scope and prerequisites

Phase 3 adds explanations to the existing Phase 2 two-class EfficientNet-B0 model. No retraining, new dependency or GPU required. The user has confirmed Windows inference with the real Epoch 3 checkpoint; the implementation workspace does not have that private checkpoint or raw dataset. Actual Grad-CAM outputs from it must be generated and verified on Windows. The included checks use synthetic fixtures only.

Required:
- Existing Phase 1 dataset and manifests.
- Phase 2 completed run, `artifacts/models/phase2/run-01/best.pt`.
- For qualitative review, keep the entire run folder including run.json, evaluation/metrics.json and evaluation/test_predictions.csv.
- Existing .venv with Phase 1/2 libraries (PyTorch/Torchvision CPU, Pillow, NumPy, OpenCV, Matplotlib, pandas).
- Research-use breast histopathology patches only.

## Method

Grad-CAM uses the gradient of a selected class **logit** with respect to spatial feature maps in the last convolutional feature block `model.features[-1]` (native 7×7 grid on the standard 224×224 EfficientNet-B0 input). Channel-average gradient weights are multiplied by their feature maps, summed and ReLU-clamped to focus on positive contributions. Bilinear interpolation and per-image normalization yield a map on the 224×224 crop. A flat/zero map is explicitly reported and does not create an artificial highlighted region. Hooks are removed even on error; no model weights are changed. By default the explained class is the model's top-scoring class. An optional target allows explaining benign or malignant evidence separately.

The model sees a center crop after bicubic resize to a 256-pixel shorter side. Grad-CAM uses exactly the checkpoint's Phase 2 preprocessing. The original image, actual crop, crop heatmap, crop overlay and projected original overlay are saved. The original overlay maps the crop back via the resize/crop geometry; the area outside the model crop is not colored. The observed mask records the analyzed area, not a tumor mask.

## Validation and uncertainty (heuristic, not calibrated)

- Explicit modality declaration: only breast_histopathology accepted. CT/MRI/mammography declared inputs are rejected. No automatic modality/OOD classifier exists, so a wrong declaration may still pass technical validation.
- Accept single-frame RGB PNG/JPEG only. Check existence, byte limit 10 MiB, pixel count <= 10 million, minimum side 224 px, decode integrity, and nearly uniform image rejection. These are conservative technical safeguards, not a validated image-quality or pathology assessment model.
- The review threshold is initially 0.80 on the highest uncalibrated softmax score; below it the service reports uncertain_abstain and sets review_output to null. The raw experimental prediction and class-specific explanation are retained for audit. Above it the output is merely score_above_review_threshold — not a certification of correctness. Normalized binary entropy is reported.
- Threshold is a configurable heuristic in config/gradcam.json, not derived from medical validation; do not change it based on the held-out test metrics. Future calibration and OOD evaluation should use separate validation data.
- Grad-CAM is coarse, relative, class-specific evidence; it is not a verified tumor location, region segmentation, diagnosis or clinical justification. The same color/intensity is not calibrated across images. High scores may be wrong; no near-duplicate/external validation or segmentation annotations are available. Inspect false positives/negatives as well as correct cases.

Reference: Selvaraju et al. Grad-CAM: Visual Explanations From Deep Networks via Gradient-Based Localization. ICCV 2017. https://openaccess.thecvf.com/content_ICCV_2017/papers/Selvaraju_Grad-CAM_Visual_Explanations_ICCV_2017_paper.pdf

## Windows execution

From the existing MediAssist-AI project, merge the new and updated source files. Keep the existing virtual environment, data, manifests, Phase 2 checkpoint, Git, frontend and backend.

Use PowerShell:
```powershell
.\.venv\Scripts\Activate.ps1
$image = (Import-Csv data/manifests/breakhis-v1/test.csv | Select-Object -First 1).path
python -m ml.explainability.explain --checkpoint artifacts/models/phase2/run-01/best.pt --image "data/raw/breakhis/$image" --modality breast_histopathology --output artifacts/reports/phase3/first_test
```

Or use `.\.venv\Scripts\python.exe` instead of python. Output directories must not exist before the command; choose a fresh output name for each run.

Expected output: class and model scores consistent with Phase 2 inference for that image (approximately benign 0.914965, malignant 0.085035 from the user's reported first test image), epoch 3, target class, native activation grid, review status and crop geometry. The values will differ for other images. The heatmap may have no varying positive activation for some targets.

Open the actual comparison in VS Code or File Explorer:
```powershell
Invoke-Item artifacts/reports/phase3/first_test/comparison.png
```

Files:
- original.png: original decoded image.
- model_input.png: actual model crop.
- heatmap.png: grayscale 0–255 representation of normalized 0–1 CAM on the crop.
- crop_overlay.png: color overlay on the model crop.
- overlay.png: mapped overlay on original, outside crop unchanged.
- observed_mask.png: model crop projection only, not tumor mask.
- comparison.png: four-panel view and relative intensity legend.
- result.json: prediction, class scores, target, hash of checkpoint, uncertainty, layer, geometry and limitation.

For a separate malignant-class Grad-CAM on the same image:
```powershell
python -m ml.explainability.explain --checkpoint artifacts/models/phase2/run-01/best.pt --image "data/raw/breakhis/$image" --modality breast_histopathology --target malignant --output artifacts/reports/phase3/first_test_malignant
```

## Compare correct and incorrect cases

Use the Phase 2 held-out prediction CSV (already generated). A fixed seed samples one image from each available category by default. The script verifies run completion, previously evaluated manifest hashes, stored path/label/group consistency and selected file hashes, re-evaluates each image with the same checkpoint on CPU and records prior/current predicted labels and any disagreement. No new test tuning or model training. Missing categories are reported.

```powershell
python -m ml.explainability.compare --run artifacts/models/phase2/run-01 --output artifacts/reports/phase3/test_review --per-category 1
```

Output contains summary.json, summary.csv, and one explanation directory per selected true_negative, true_positive, false_positive and false_negative. Each case comparison includes the source label and model class. Assess whether patterns appear plausible, but no medical correctness claim can be made without expert annotations. Do not upload raw images, previews or identifiers to public Git.

## Verification and completion

```powershell
python -m unittest discover -s ml/tests -v
python -m scripts.smoke_phase3
python -m scripts.smoke_phase3_review
```

Actual workspace results:
- 14/14 ML unit tests, 5/5 backend regression tests, pip check passed.
- Synthetic CPU smoke test on real EfficientNet-B0 architecture: two-class inference matches Phase 2 transform/score path, native 7×7 activation, class-specific gradients, valid output geometry, images/JSON, no parameter gradients, no retained forward hooks.
- Synthetic held-out review smoke: category sampling, missing categories, export, mismatching label rejection.
- Real trained checkpoint and raw user data unavailable in this workspace; actual Grad-CAM on user data pending. No medical results simulated.

Send result.json, comparison.png and test_review/summary.json (only authorized research artifacts) after local execution. Phase 3 completion requires user verification; Phase 4 MedGemma integration starts only after approval.
