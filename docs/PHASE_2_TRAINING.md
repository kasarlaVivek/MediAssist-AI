# Phase 2 — EfficientNet-B0 transfer learning

## Status and objective

The Phase 2 implementation has been verified locally on synthetic test fixtures, including real ImageNet pretrained weight loading, a one-epoch training run, checkpoint reload, held-out evaluation and CPU inference. The actual BreaKHis training run and medical research metrics are NOT yet available. Run the supplied Colab notebook on your own GPU runtime to complete the phase. The workspace has no accessible CUDA GPU. Do not begin Grad-CAM (Phase 3) before actual classifier inference is verified.

The user confirmed Phase 1 Windows DataLoader output: training 5,107, validation 1,542 and test 1,135 images. Reuse these exact manifests and original BreaKHis v1 archive. No new split is needed.

## Default experiment

| Item | Setting |
|---|---|
| Architecture | torchvision EfficientNet-B0 |
| Initialization | ImageNet IMAGENET1K_V1 |
| Output | 2 logits, benign=0 and malignant=1 |
| Input | RGB 224×224, fixed Phase 1 transforms |
| Optimizer | AdamW, weight decay 0.0001 |
| Learning rates | backbone 0.0001, new classifier 0.001 |
| Loss | inverse-frequency weighted cross-entropy (training only); validation/test unweighted |
| Batch size | 32 (reduce to 16 on GPU OOM using a NEW run) |
| Max epochs | 15 |
| Early stopping | 5 epochs without meaningful validation macro-F1 improvement |
| Min improvement | 0.0001 |
| LR scheduler | ReduceLROnPlateau on validation macro-F1 |
| Random seed | 42; epoch-seeded loader; deterministic cuDNN settings |
| Mixed precision | CUDA training only |
| Best checkpoint | highest validation macro-F1 subject to minimum improvement |
| Baseline | train-set majority class, no test-driven selection |

These are starting experimental settings, not empirically optimized hyperparameters. The fixed input preprocessing is embedded in the checkpoint. Training is full-network fine-tuning from ImageNet weights, with a larger classifier-head learning rate. Class weights are calculated from the training labels, not the test set (about 2.093 for benign and 0.657 for malignant on the verified split).

## Windows preparation

Open the existing MediAssist-AI project. Copy only the new config, classification modules, new test, notebook, smoke script, and changed docs/README/progress files; keep your .env, .venv, existing Git repository, data and source. Phase 2 uses the Phase 1 packages and the same CPU torch/torchvision pair; no new dependencies required.

Verify the existing split:
```powershell
.\.venv\Scripts\python.exe -m ml.data.check_loaders
```

From the project root create a small ZIP containing the CSVs at its root:
```powershell
Compress-Archive -Path data/manifests/breakhis-v1/*.csv -DestinationPath breakhis-manifests.zip
```
If a file with that name already exists, preserve it or choose a fresh name and update the notebook path.

## Colab GPU workflow

1. On Google Drive, create folder `MyDrive/MediAssistAI`.
2. Upload the supplied `MediAssist_AI_Phase_2.zip` and `breakhis-manifests.zip` to the folder. Optionally upload your original `BreaKHis_v1.tar.gz` if you prefer; otherwise the notebook downloads the original archive directly into the VM via the official university URL. Use the dataset only as permitted by the source's non-commercial research terms and required attribution/form.
3. Open https://colab.research.google.com/ → File → Upload notebook. Select `notebooks/Phase_2_EfficientNet_B0.ipynb`.
4. Choose Runtime → Change runtime type → GPU (e.g., T4 if offered). The first cell checks CUDA. Free GPU allocation is not guaranteed.
5. Run cells in order. Install data packages without replacing the runtime's CUDA-enabled PyTorch. The notebook verifies the archive SHA-256, extracts, restores the exact CSVs, and checks DataLoaders.
6. Execute training. The code hashes the raw files against the manifests; the run stores exact split fingerprints and preprocessing, versions, class weights, history and best checkpoint on your Drive. Validation macro-F1 selects the model; the test DataLoader is not iterated during training.
7. Inspect the validation curves. Evaluate the chosen checkpoint on the test set once you are satisfied with the training protocol. The test command checks the original manifest fingerprints, checkpoint epoch, preprocessing and raw test file hashes. Do not tune using test metrics.
8. Run final CPU inference on a known test patch only after evaluation. The notebook reports the experimental class and uncalibrated model scores. It cannot determine whether arbitrary inputs are valid histopathology; never use it as a diagnosis.

A 15-epoch GPU run can take significant time depending on hardware, IO and runtime; no fixed duration or accuracy is promised. If CUDA OOM occurs, use a new run name and lower --batch-size (e.g., 16). If the runtime disconnects, Drive stores the last saved best checkpoint and history, but automatic resume is not implemented. A run with status running is incomplete and cannot be evaluated by the normal held-out command. Start a new run name if necessary. GPU versions are recorded at runtime; exact reproducibility across devices/versions is not guaranteed.

## CLI equivalents for a GPU runtime

```bash
python -m ml.classification.train --device cuda --output artifacts/models/phase2/run-01 --epochs 15 --batch-size 32 --num-workers 2
python -m ml.classification.evaluate --device cuda --run artifacts/models/phase2/run-01 --batch-size 32
```

## Outputs

On Drive: `MyDrive/MediAssistAI/phase2_runs/run-01/`
```text
best.pt
run.json
history.json
training_curves.png
evaluation/
  metrics.json
  test_predictions.csv
  group_predictions.csv
  test_plots.png
```
- Checkpoint: architecture, model weights, exact class mapping, preprocessing, training settings, split fingerprints and selected validation epoch.
- Image-level metrics: accuracy, balanced accuracy, precision, recall/sensitivity, specificity, F1, macro-F1, ROC-AUC, confusion matrix, loss, elapsed time.
- Group-level metrics: mean malignant score over patches in each conservative specimen group; 11 groups only, not independent verified diagnoses.
- Baseline: a training-majority classifier with same fixed test cohort.
- Test predictions and group predictions use source file identifiers; treat them as research data, not public artifacts. Do not add generated outputs to Git.

Copy the completed run directory from Drive into `artifacts/models/phase2/run-01/` on Windows. Then test CPU inference on one known histopathology patch using its actual path. Example:
```powershell
$image = (Import-Csv data/manifests/breakhis-v1/test.csv | Select-Object -First 1).path
python -m ml.classification.infer --checkpoint artifacts/models/phase2/run-01/best.pt --image "data/raw/breakhis/$image"
```

## Verification

```powershell
python -m unittest discover -s ml/tests -v
python -m scripts.smoke_phase2
```
The optional smoke script downloads pretrained weights if not cached, creates temporary synthetic fixture data, performs a single CPU training epoch, writes/reloads a checkpoint, evaluates and performs inference, then removes all fixture artifacts. Synthetic scores must never be reported as BreaKHis results.

Actual workspace checks: Phase 1 and Phase 2 unit tests 9/9, backend tests 5/5; pip check passed; official pretrained weights downloaded/loaded and two-logit forward pass succeeded; complete one-epoch smoke test succeeded; notebook code cells compiled. Colab GPU execution and real dataset training have not been run in this workspace.

## Completion gate

Send the actual `run.json`, `evaluation/metrics.json` and CPU inference output after running the notebook. Review real findings, model limitations and data leakage assumptions. No clinical validation is claimed. Complete Phase 2 only when the real training, evaluation and local inference pass. Phase 3 (Grad-CAM) requires explicit approval.

References: https://docs.pytorch.org/vision/main/models/generated/torchvision.models.efficientnet_b0.html ; https://docs.pytorch.org/docs/stable/amp.html ; https://research.google.com/colaboratory/faq.html
