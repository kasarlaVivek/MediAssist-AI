# Phase 4 — MedGemma 1.5 4B IT

## Objective
Add an independent, pretrained medical vision-language model for observational descriptions and single-turn visual question answering (VQA), not a classifier or clinical system. No training, EfficientNet checkpoint changes, Grad-CAM changes, backend or frontend changes. Actual MedGemma inference and benchmark require a GPU and your authorized Hugging Face account. A 4-bit NF4 setup is the default for Colab; memory and compatibility depend on the assigned GPU. No CPU fallback is implemented.

## 1. Prepare authorized inputs on Windows
From your existing project directory, preserving your current data, manifests, checkpoint and .venv:

```powershell
New-Item -ItemType Directory -Force phase4_samples | Out-Null
$rows = Import-Csv data/manifests/breakhis-v1/test.csv
$a = ($rows | Where-Object { $_.class_name -eq 'benign' } | Select-Object -First 1).path
$b = ($rows | Where-Object { $_.class_name -eq 'malignant' } | Select-Object -First 1).path
Copy-Item -LiteralPath "data/raw/breakhis/$a" -Destination phase4_samples/sample_01.png
Copy-Item -LiteralPath "data/raw/breakhis/$b" -Destination phase4_samples/sample_02.png
```

Keep source filenames/labels in your local records, not the model prompt. Use only authorized research images, never identifiable patient images. Check BreaKHis terms and storage permissions before copying samples to your private Drive. If they do not permit this, use explicitly authorized representative histopathology patches instead. Two examples are a demonstration, not a VLM accuracy dataset.

## 2. Access and GPU notebook
1. Sign in to https://huggingface.co/google/medgemma-1.5-4b-it and review/accept the access terms. Create a read-only/fine-grained token with access to the gated repository at https://huggingface.co/settings/tokens.
2. Open the supplied notebook in https://colab.research.google.com/ . Runtime > Change runtime type > GPU (T4 if available). The project does not need local GPU installation.
3. In Colab Secrets (key icon), add `HF_TOKEN`, enable notebook access. Never paste the token into a cell, share it, save it to Drive or print it.
4. Upload the source ZIP to private Drive `MyDrive/MediAssistAI/` and the two images to `MyDrive/MediAssistAI/phase4_samples/`. The source archive has a MediAssist-AI/ top-level folder. The notebook extracts to /content and does not edit the Windows project.
5. Run cells in order. If package installation requests a restart, restart the session, rerun setup cells and continue. A new results directory is selected per notebook setup. Download your results after running. The model is loaded once per runtime; the checkpoint resolves to an immutable Hugging Face revision.
6. The final optional benchmark uses PathVQA test data. Review the underlying dataset and image rights first. Consent to downloading that research dataset is explicit in the notebook. No reference answer or filename is included in prompts.

## 3. Output
Under `MyDrive/MediAssistAI/phase4_runs/run-<UTC timestamp>/`:
- `sample_01_description.json`, `sample_02_description.json`
- `sample_01_vqa.json`, `sample_02_vqa.json` (one question each)
- `unsupported_question.json` (policy refusal, no model inference)
- `description_review.csv` (manual review template; blank fields, not measured scores)
- Optional `pathvqa/predictions.csv` and `pathvqa/metrics.json`

The status, model source, commit, precision, GPU, latency and peak allocated GPU memory are recorded when generation occurs. Malformed or screened outputs are withheld rather than repaired or fabricated. A successful schema parse does not validate factual correctness. No probabilities or confidence values are claimed. The VLM sees the original RGB patch, not the classifier's cropped tensor, heatmap, scores or label. This is deliberate for independent experiments.

The Phase 4 interactive VQA interface allows four explicit observable questions (colors, arrangement, patterns, clarity); other requests abstain without invoking the model. This conservative scope is a design choice for the MVP. The text screen is heuristic and cannot guarantee safety or factuality. Model-generated limitations are not verified. Benchmark mode is separate and returns yes/no/unknown on public dataset questions only. It is not intended for user clinical questions.

## 4. Benchmark and human review
The optional PathVQA streaming benchmark selects the first 30 unique decoded image/question pairs with yes/no references in the published test order, subject to image and question bounds. The dataset revision is recorded. It reports exact-match over all selected cases (unknown/invalid count as wrong), coverage, accuracy among answered cases and majority-reference baseline. This is a convenience subset, not independently verified patient-level data, breast-only evaluation, or an external clinical validation. Possible pretraining overlap is unknown. It does not evaluate open-ended answers. A human reviewer should compare each visual description with the original image, mark unsupported statements, omissions and uncertain statements in the review CSV. Prefer expert review for pathology claims. Do not interpret exact-match as a measured hallucination rate.

## 5. CLI (GPU environment only)
With matched PyTorch and torchvision already installed, install the Phase 4 requirements. Use an environment-provided HF_TOKEN and never include it in CLI args.
```bash
python -m pip install -r requirements-phase4-colab.txt
python -m ml.vlm.run --image sample_01.png --modality breast_histopathology --task describe --output artifacts/reports/phase4/description.json
python -m ml.vlm.run --image sample_01.png --modality breast_histopathology --task ask --question "What colors are visible in the image?" --output artifacts/reports/phase4/vqa.json
python -m ml.vlm.benchmark --limit 30 --output-dir artifacts/reports/phase4/pathvqa
```
Files and benchmark output directories must not already exist; use a fresh run path. CLI errors are explicit. On CUDA OOM, restart the runtime to release allocations, use NF4 and a suitable GPU; if unavailable, stop rather than substitute a different model. On 401/403, check gated access/token scope. The model is several GB and downloads may take time.

## 6. Phase 4 acceptance
- Genuine MedGemma loads from the gated repository in Colab, with recorded revision.
- At least one real description and one permitted VQA answer are returned or explicit abstentions are investigated.
- Unsupported question returns policy abstention, no generated advice.
- Run reference benchmark if authorized, or document why it is unavailable; human-review the actual observations.
- Share only research outputs (not tokens, raw private data or weights). Do not proceed to Phase 5 until reviewed.

## References
- Google MedGemma 1.5 model card: https://developers.google.com/health-ai-developer-foundations/medgemma/model-card-v1.5
- Gated model: https://huggingface.co/google/medgemma-1.5-4b-it
- Hugging Face bitsandbytes documentation: https://huggingface.co/docs/transformers/quantization/bitsandbytes
- PathVQA dataset mirror: https://huggingface.co/datasets/flaviagiammarino/path-vqa
- PathVQA paper: He et al., https://arxiv.org/abs/2003.10286
