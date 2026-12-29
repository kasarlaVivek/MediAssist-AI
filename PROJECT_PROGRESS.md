## Phase 12 college demo

Open Start-Offline-Demo.cmd for the local five-service app. See [Phase 12 results and remaining validation](docs/PHASE_12.md) for usage, privacy, testing and the brain classifier error audit.

## Phase 6 — FastAPI integration implemented, Windows smoke pending

User final Phase 5.4 report: independent_branches_available_review_required,
classifier/Grad-CAM/VLM available, reviewed_with_unresolved, partial_evidence.
Original/expanded/proposal hashes match; reconstructed clinical context,
provenance, RAG and full report assembly exactly matched. Phase 5.4 research
milestone passed (not clinical validation; no user image/weights available
here). Phase 6 local operator-protected API wraps existing branches; live
clinical-only server test with actual reviewed context passed. Synthetic CPU
architecture image test passed. Actual Windows trained-image API run pending;
Phase 7 dashboard not yet implemented. See docs/PHASE_6_FASTAPI.md.

## Phase 5.4 — offline review-queue gate passed, unified assessment pending

Actual Phase 5.3 GPU outputs: 18/24 automatic proposals, 0 false positives,
75% combined recall; all 5 safety cases passed. CPU replay with context-valid
disagreement candidates routed to explicit review: 24/24 expected queue
spans, 0 false positive queue spans, 22/22 exact queues, 8/8 negative
resolutions and 5/5 safety checks. No new GPU calls, no auto-acceptance.
These are synthetic queue metrics, not improved model accuracy. See
docs/PHASE_5_4_REVIEW_FIRST.md for Windows review and the final assessment.

## Phase 5.3 — implemented, GPU verification pending

Phase 5.2 actual GPU output: original 8/8 expected spans, 1 false positive,
88.89% precision; challenge 9/9 expected spans, 3 false positives, 75% precision.
All 23 benchmark decisions were INCLUDE, and the demo recovered both spans.
Phase 5.3 adds paired counterbalanced decisions, auditable scope guards,
a new context set and separate unresolved safety checks. Real GPU evaluation
and reviewed unified assessment remain the Phase 6 gate. See
docs/PHASE_5_3_CONTEXT_SELECTION.md. Synthetic development only.

## Phase 5.2 — implemented, GPU verification pending

Phase 5.1 actual user report: 6/6 completed after retries, 5/6 exact,
6/8 spans, precision 100%, recall 75%. The demo's two spans were missed.
Phase 5.2 uses independent constrained MedGemma decisions, explicit uncertainty,
and a separate eight-case challenge benchmark. No new model or image changes.
See docs/PHASE_5_2_LLM_SELECTION.md. Phase 6 awaits real GPU results and
explicit reviewed unified assessment. Synthetic only; not clinical validation.

# Project progress — MediAssist AI

**Current phase:** 5.1 — Text-only symptom extraction refinement.
**Status:** Phase 4.3 Windows synthetic demo user-verified; Phase 4.4 Windows synthetic results verified; Phase 5 trained checkpoint and image VLM user-verified; text benchmark and demo rejected at token cap. Phase 5.1 actual GPU rerun and unified assessment pending. Phase 4.2 GPU rerun user-confirmed; clinical factuality and PathVQA benchmark not supplied.

**Roadmap revision (24 Dec 2026):** clinician-facing decision-support research prototype. Phase 4.3 clinical history/symptom intake and Phase 4.4 local evidence RAG precede Phase 5 unified integration. Image classifier score remains independent of clinical context; true predictive fusion is deferred without matched data. See [revised roadmap](docs/PROJECT_ROADMAP.md).

**Phase 3 user-confirmed:** Epoch 3 checkpoint produced benign 0.914965, malignant 0.085035; native 7×7 Grad-CAM and crop-aligned original overlay available. User-supplied four-case summary reports previous/current predictions equal and heatmaps available. FP and FN examples had scores above 0.8 (91.14%, 92.73%); the threshold is heuristic, not reliable confidence. Four-case overlay images themselves have not all been visually inspected here.

## Phase 5.1 — text extraction refinement
- User GPU Phase 5: Tesla T4, pinned revision, NF4; demo note-004 and 6/6 benchmark requests token-limit rejected. Corrected metric rescore: 0/6 complete/exact, 0/8 expected spans, undefined precision, 0/2 successful negative abstention. Image branch actual Epoch 3 scores/Grad-CAM/MedGemma matched prior phase, first clinical review rejected, later review JSON contained original candidates only.
- Short exact-span prompt, explicit END line, EOS handling, bounded 128/256 tokens, at most one constrained numbered candidate selection retry or short literal retry when no bounded candidates; no forced empty-only answer or automatic acceptance. Literal grounding, nonmaximal contiguous span rejection and explicit review/provenance preserved.
- Correct failure-aware metrics, per-attempt diagnostics, v2 bundle and legacy import. 13 new tests, 84 total ML tests, 5 backend tests and pip check passed. Notebook compiles. Real GPU tokenizer/model generation not run here; reuse original image VLM, verify actual benchmark and unified result before Phase 6.
- See docs/PHASE_5_1_LLM_REFINEMENT.md.

## Phase 5 — independent-branch integration and bounded text LLM
- CPU pipeline joins image classification, Grad-CAM, imported hash-bound MedGemma image-only observation, reviewed fictional clinical data and local RAG. Each module preserves status; missing, rejected and unavailable branches cannot produce a fabricated prediction.
- Pinned MedGemma 1.5 4B GPU adapter now supports text-only prompts to select literal spans from unsupported clinical notes. Strict span grounding and schema, per-candidate simulated reviewer decisions, provenance and re-binding; no model-derived facts without review.
- No paired patient histories. Clinical evidence never changes model scores. Unlinked/invalid pairing flagged; benign classifier label never removes symptoms. Clinical-only and image-only supported.
- 14 new integration tests, 71 total ML tests, 5 backend tests, pip check and notebook compilation passed. Actual architecture smoke used randomly initialized synthetic fixture (not a trained model result); actual clinical-only CLI ran with verified fictional context. LLM/VLM test doubles are not clinical or actual model evaluation.
- Colab notebook includes actual six-case text-span benchmark; GPU/real checkpoint/Windows full run pending. Follow docs/PHASE_5_INTEGRATION.md. Phase 6 awaits user review and approval.

## Phase 4.4 — local RAG
- User Windows evaluation JSON exactly matched reference; pasted evidence hashes, scores, flags and five passage IDs matched. No clinical validation.
- Source-checked, pinned NCI educational corpus (4 pages, 14 paraphrased passages, 11 topics), section/date/URL metadata, local source checksums and snapshot age checks; no patient data or runtime web access.
- Pure Python BM25, controlled topic/site eligibility and positive-score cutoff, verified Phase 4.3 draft/review/context, index integrity, deterministic citation-bound assembly, partial/no-evidence states and explicit source-review withholding.
- Synthetic demo: 5 evidence cards for breast pain and prior biopsy; partial_evidence because unresolved/unknown context remains. No image score changes or patient-specific recommendations.
- 20-case developer-authored benchmark: ungated vs gated BM25 recall@3 90.91% vs 95.45%; precision@3 63.64% vs 66.67%; MRR@3 1.00 each; abstention 9/9 both; citation integrity 25/25. Not clinical validation. No FAISS, embeddings or generative medical synthesis; larger corpus and independent review deferred.
- 14/14 RAG tests, 57/57 ML tests, 5/5 backend tests and pip check passed. Windows execution was subsequently user-verified. See docs/PHASE_4_4_RAG.md; Phase 5 subsequently approved.

## Phase 4.3 — synthetic clinical intake
- User supplied Windows clinical_context.json: four symptoms, two history records, one unresolved complex note, zero conflicts, retrieval terms breast_pain and prior_breast_biopsy; expected output confirmed. No clinical validation.
- Strict typed input, optional demographics/concern, history, symptoms and limited full-clause extraction with negation, timing, laterality, uncertainty and provenance.
- Separate draft and simulated reviewer decisions, digest binding, conflicts and unresolved notes; controlled non-conflicting retrieval terms only.
- Local CPU-only CLI, no external API, new model, training, frontend/backend changes or medical recommendations. No real patient data; no verified clinician identity.
- Verification: 11/11 new clinical tests, 43/43 total ML tests, 5/5 backend tests, pip check and synthetic CLI prepare/confirm passed in Linux workspace. Windows execution was subsequently user-confirmed; existing Starlette TestClient deprecation warning remains.
- Follow docs/PHASE_4_3_CLINICAL.md; Phase 4.4 subsequently approved and implemented.

## Phase 4.2 — plain-text generation
- User-reported actual T4 NF4 rerun: 4/4 original requests answered (two recovered with retry), mean 10.921 s; 5/6 extended answered, mean 10.497 s. Total 9/10, one token-cap rejection. Policy refusal zero generation calls, peak GPU allocation 5529.6 MiB, same model revision. These are answer coverage and timing, not medical accuracy. PathVQA and manual image factuality results not supplied.
- User-reported Phase 4.1: original four 0/4 answered, extended six 5/6 answered; 12 invalid JSON failures, one placeholder and one restricted-content rejection across 19 attempts. Original request mean 51.312 s, extended 53.827 s; original Phase 4 mean 10.141 s. Policy rejection passed with zero attempts.
- Plain-text prompts and Python-produced JSON; no requirement for MedGemma to generate JSON. Preserve validated text, explicit application limitations and abstentions. Short per-task caps and truncation check; one bounded retry only on eligible failures, no restricted-response retries.
- Rerun notebook compares original and 4.1 runs and reports original six extended requests separately from optional extra samples. See docs/PHASE_4_2.md.
- 32 ML tests (18 VLM tests), 5 backend tests, dependency check and notebook compilation passed. GPU answer coverage was subsequently user-reported as above; clinical factuality and benchmark remain unverified. Phase 5 remains gated.

## Phase 4.1 refinement (historical)
- Original actual run: Tesla T4, NF4, model revision 91850547d9f0b2fdd21aa7c5f4f3d1a8a52c243b; 2/4 requests answered, 2/4 gated (sample 01 VQA and sample 02 description), unsupported question correctly rejected. Mean generation time 10.14 s; peak allocated GPU memory 5529.4 MiB. These are not medical accuracy results.
- Clear structured prompts, specific rejection reasons, one format-only retry, no retry for restricted output, no storage of rejected raw text. Pin the original model revision and preserve settings.
- Refined Colab notebook repeats the four baseline requests and verifies extended VQA. See docs/PHASE_4_REFINEMENT.md. All 28 ML tests (14 VLM tests), five backend regression tests, dependency check and notebook code compilation passed. Real run subsequently showed 0/4 baseline answers and prompted Phase 4.2; no Phase 5 changes.

## Phase 4 original implementation
- Separate original-image VLM, four observation-only VQA questions, explicit invalid-output and policy abstentions; no classifier scores or labels passed to the VLM.
- GPU Colab, gated token, immutable model revision, NF4 by default, generated-only decoding, runtime metadata. No fine-tuning or pretrained weight redistribution.
- Optional PathVQA first 30 unique yes/no test questions, exact match, coverage, answered accuracy, majority baseline, manual review template. No benchmark results claimed before execution.
- Seven Phase 4 synthetic unit tests passed; all 21 ML tests and five backend tests passed, pip check passed, notebook code cells compile. Original GPU loading/inference subsequently user-confirmed; refined rerun pending. No clinical validation.
- Next: follow docs/PHASE_4_MEDGEMMA.md and share actual results; Phase 5 requires explicit approval.

---

## Phase 3 historical implementation checkpoint

**Current phase:** 3 — Grad-CAM explainability and uncertainty handling.
**Status:** Code implemented and tested on synthetic CPU fixtures. Real Epoch 3 checkpoint explanation and held-out case review pending user verification. Phase 4 requires explicit approval.

**Phase 2 completion:** User confirmed Colab training, held-out evaluation, run history and Windows standalone inference. Best checkpoint Epoch 3, 8 completed epochs, 87.67% held-out image accuracy, ROC-AUC 0.9459, 11/11 group classifications (small inferred cohort). Overfitting noted; no clinical validation. See docs/PHASE_2_ACTUAL_RESULTS.md for reported figures.

## Phase 3 implementation
- Grad-CAM using class logits and last EfficientNet-B0 convolutional feature block. No new training, target class configurable, no persistent hooks or parameter gradients.
- Exact Phase 2 input transform and original crop-aligned overlays; original, model crop, CAM, crop overlay, original overlay, observed mask, four-panel comparison and JSON.
- Input rejection for unsupported declared modalities, unreadable/corrupt, non-RGB, oversized, too-small, nearly uniform images. No automatic modality identification.
- Heuristic review flag below top softmax score 0.80, entropy and uncalibrated warning; no validated reliability guarantee.
- Deterministic qualitative case review from frozen held-out evaluation records, matching manifests and file hashes, prior/current predictions compared. Do not optimize model using test cases.
- 14/14 ML tests and 5/5 backend tests passed; pip check passed; CPU actual architecture synthetic smoke and held-out review smoke passed. Real private checkpoint not present in workspace, so genuine Grad-CAM visuals pending.
- Next: user executes docs/PHASE_3_GRADCAM.md and shares actual result and review output. No clinical or tumor localization claims. Phase 4 medical VLM requires explicit approval.

---

## Phase 2 historical checkpoint (before user GPU run)

**Checkpoint phase:** 2 — EfficientNet-B0 classifier.
**Status:** Implementation complete and CPU smoke-verified; actual BreaKHis GPU training, held-out evaluation and Windows inference are pending. No clinical metrics or trained breast cancer checkpoint are claimed.

**Phase 1 completion:** User confirmed Windows DataLoaders succeeded with train 5,107, validation 1,542 and test 1,135; all leakage checks passed for documented groups and exact hashes.

## Phase 2 implementation
- Reuses the Phase 1 manifest files, class map and transforms; validates split fingerprints and raw file SHA-256 before model training.
- Implemented pretrained EfficientNet-B0 transfer learning, weights from training class frequencies, AdamW, GPU AMP, validation macro-F1 selection, learning-rate reduction, early stopping, best checkpoint and plotted training curves.
- Separate held-out evaluation command with accuracy, balanced accuracy, precision, recall, specificity, macro/malignant F1, ROC-AUC, confusion matrix and group-aggregated scores; train-majority baseline. Test data not used for model selection.
- Portable checkpoint with model architecture, exact preprocessing, class mapping, best epoch and split fingerprints; CPU single-image inference.
- Colab notebook mounts Drive, verifies the original archive and exact manifests, trains on GPU and saves outputs to Drive.
- Actual test results: 9/9 ML unit tests, 5/5 backend regression tests, pip check; pretrained weight download and two-logit forward pass; a complete 1-epoch synthetic smoke test (train, evaluation, checkpoint, plots, CPU inference); notebook code cells compile.
- Limitations: no CUDA in workspace; actual BreaKHis training not run; no reported real model accuracy; Colab availability varies; no automatic resume; model scores are uncalibrated and not clinical diagnostic probabilities. Patient grouping uses inferred specimen groups rather than verified independent identities.
- Review docs/PHASE_2_TRAINING.md for exact steps. Next: user executes GPU notebook and shares actual measured metrics, local inference. Phase 3 awaits verified model and explicit approval.

---

## Phase 1 historical checkpoint


**Checkpoint phase:** 1 — Dataset acquisition and preprocessing.

**Phase 0 local verification:** User confirmed the frontend and backend run successfully on Windows. Hardware supplied: Intel Core i5-13500H, 16 GB RAM, Intel Iris Xe; no NVIDIA GPU detected. CPU PyTorch locally; Colab GPU planned in Phase 2.

**Phase 1 status:** Implemented and verified on the original BreaKHis archive in the development workspace. Windows reproduction pending. **Phase 2 requires explicit user approval.** Model training has not begun.

### Phase 1 completed
- Official archive downloaded and safely extracted; user should review source research terms and complete the requested download form.
- Implemented filename parsing, class/magnification extraction, Pillow/OpenCV validation, file and pixel hashing, duplicate quarantine, group stratification, reusable transforms and DataLoaders.
- Source inventory: 7,909 PNGs, 2,480 benign, 5,429 malignant; all decoded; 125 within-group duplicate malignant images removed; retained 7,784. 81 distinct year/full specimen identifiers and 70 conservative patient groups. Official source reports 82 patients, so actual independent patient identities are not confirmed; suffix merging is deliberately conservative.
- Split: 49 training groups/5,107 images; 10 validation groups/1,542 images; 11 test groups/1,135 images. Zero cross-split overlap by group, specimen, exact file and decoded content; near-duplicates not checked. Deterministic split assignment independently verified.
- Generated actual CSV manifests, rejected list, statistics, distribution and local sample plot. Only aggregate statistics and distribution are included in the source package; data and manifests are excluded.
- DataLoader real-image verification: all three splits produced finite float32 tensors (16, 3, 224, 224) and int64 labels (16,).
- Phase 1 automated tests: 5/5 passed; backend regression 5/5 passed; pip check passed. CPU torch 2.9.1+cpu, torchvision 0.24.1+cpu; see requirements-phase1.txt.
- Original archive SHA-256: d118014cf8a58f6d1fc4571e55efb523c932c85cfba2fb05627e455fc40bd640 (locally measured).
- Phase 0 frontend/backend files unchanged; no model training, weights or predictions.
- See docs/PHASE_1_DATASET.md and docs/PHASE_1_RESULTS.json.

### Pending
Reproduce Phase 1 on the user's Windows laptop, then obtain approval for Phase 2. Phase 2 will train EfficientNet-B0 using Colab GPU, fixed split manifests, imbalance handling, early stopping, valid checkpoints and held-out performance evaluation.

---

# Phase 0 historical checkpoint — MediAssist AI

**Checkpoint phase:** 0 — Project planning and environment setup
**Status:** Phase 0 baseline implemented and core checks passed in the Linux workspace; local Windows setup and optional real-browser test remain to be confirmed.  
**At that checkpoint:** Phase 1 awaited approval. The latest status is recorded above.

## Completed

- Defined histopathology MVP, final stretch scope and research-use constraints.
- Documented modular architecture, API plan, data/model registry and phase-by-phase roadmap.
- Initialized local Git repository with baseline commit, ignore rules and environment examples.
- Built Python virtual environment and installed locked Phase 0 requirements.
- Installed React/Vite/Tailwind, created development health screen and package lock.
- Implemented FastAPI health endpoint, OpenAPI docs, explicit CORS and configuration.
- Wrote backend tests, frontend component tests, optional browser smoke test and hardware-check script.
- Documented Windows setup, local versus Colab task allocation, and planned dependencies.

## Implementation decisions

- Target Python 3.12 and Node 22.12+ for Windows. Test environment: Python 3.12.16 / Node 24.24.0.
- Split base requirements from future ML packages to avoid unnecessary downloads and CUDA mismatches.
- Use a simple health-check page rather than the eventual dashboard; no simulated clinical results.
- Keep generated data, checkpoints, uploads, database files and secrets outside Git.
- Local-only dev binding and restricted frontend origin by default.
- No external remote, no cloud deployment, no clinical use.

## Dataset and model status

- BreaKHis: source verified; archive not downloaded; official source inconsistent about total image count; verify archive in Phase 1. Non-commercial research terms/citation recorded in architecture.
- EfficientNet-B0: planned ImageNet initialization; no model or checkpoint downloaded.
- MedGemma 1.5 4B IT: exact Hugging Face model ID documented; access terms must be accepted by user before Phase 4. No weights or token loaded.
- Grad-CAM: planned, not implemented.
- MRI, CT, mammograms: planned stretch goals, not begun.

## Verification results

| Check | Actual result |
|---|---|
| Python venv and requirements installation | PASS |
| pip check | PASS — no broken requirements |
| Backend unittest suite | PASS — 5/5 |
| Live Uvicorn HTTP request /api/health | PASS — HTTP 200, phase 0 health JSON |
| npm dependency installation | PASS |
| Vite development server HTTP request | PASS — served starter HTML |
| Frontend Vitest/jsdom component tests | PASS — 3/3 (success, retry on failure, reject unexpected payload) |
| Vite production build | PASS |
| Optional real Chromium UI smoke test | BLOCKED — workspace Chromium executable missing; component tests passed, browser-level integration not proven |
| Windows machine installation / hardware | NOT RUN — user must verify on their own machine |
| ML evaluation | NOT RUN — deliberately out of scope |

The backend test suite emitted a Starlette TestClient deprecation warning for httpx; it did not fail. Review when updating dependencies. npm reported install-script and proxy config warnings in this environment; installation, tests and build succeeded. No clinical accuracy, sensitivity or other model metrics are claimed.

## Pending and known issues

- Run the README setup using Windows and verify the live connection in a real browser.
- Obtain user's actual CPU/RAM/GPU/storage specs via scripts/check_hardware.ps1; no dedicated GPU is required for Phase 0.
- Choose CPU/GPU PyTorch variants only after hardware and Colab runtime checks.
- Real browser smoke test can be rerun on a machine with Playwright Chromium installed.
- No licenses accepted, model weights downloaded, dataset staged, database created or external repository pushed.

## Phase 1 approval gate

After approval, obtain the original authorized BreaKHis archive, inspect filename structure, verify counts/hashes and corruption, generate stratified patient-group splits, prevent duplicates/leakage, create preprocessing and PyTorch DataLoader, generate real plots and document reproducibility. Do not train the classifier until Phase 2.

## Phase 7 — frontend integration (implemented; local acceptance pending)

Phase 6 user assessment and API result passed: exact Phase 5.4 report,
matching API report/artifact IDs. Added a local authenticated React research
workspace with synthetic intake, review queue, explicit symptom decisions,
RAG preview, independent image/clinical findings, authenticated heatmaps,
report exports and history/delete. Future cancer types disabled until new
models are trained and individually evaluated. No backend changes, real
patient workflow or new live GPU inference. See docs/PHASE_7_DASHBOARD.md.

## Phase 8.1 — Brain MRI (code implemented; actual dataset run pending)
Phase 7 user's exported report matched Phase 6 exactly; printed UI showed image
visualizations, context and evidence. Separate MSD Task01 BrainTumour (BraTS
2016/2017) 4-channel U-Net whole-annotated-region segmentation pipeline:
safe subset extraction, subject-volume split, exact duplicate and hash audit,
validation-selected training, internal held-out evaluation and NIfTI overlay
inference. Existing breast pipeline and frontend routing unchanged. See
docs/PHASE_8_1_BRAIN_MRI.md. No clinical or case-classification performance claim.

### Phase 8.2 — MRI visual observations

Phase 8.1 supplied artifacts passed the developer research gate (9 volumes, mean Dice 0.883035). Phase 8.2 offline observation protocol and Colab notebook are implemented; actual GPU outputs and human factuality review pending.

### Phase 8.2.1
Actual Phase 8.2 result: 16 returned, 4 valid votes, 12 rejected, 0 reviewable proposals, 8 unresolved. Constrained image-choice decoding and baseline comparison implemented; GPU replay and review pending. Final-year scope narrowed to breast histopathology and brain glioma MRI. Other modalities deferred.

### Phase 8.2.2 — Hybrid verification
Phase 8.2.1 actual GPU output: 16/16 valid votes and 8 pending review, all four brightness proposals reported no clear difference. Implemented pixel-level proxies and conflict-preserving audit with source binding, exact PNG checks and review summary. Real original PNG replay pending.

### Phase 8.5 — MRI frontend and backend
Phase 8.2.2 user audit reported all 8 observations audited, 4 proxy conflicts, 4 manual-review-only, zero auto-accepted; source JSON integrity confirmed. User verified 17 local tests. Phase 8.5 includes isolated authenticated CPU MRI segmentation route, exact source allowlist, optional pinned historical hybrid import, report and dashboard. Actual user Windows run pending.

### Phase 8.6 — Compatible research MRI input
User confirmed Phase 8.5 local checks passed. Phase 8.6 adds a separate bounded NIfTI-1 research pathway with original cohort exclusion and fixed-checkpoint evaluation on eight unused labeled MSD volumes. User Colab evaluation completed 8/8, mean Dice 0.773627, median 0.867873, minimum 0.381902, mean IoU 0.666631, mean foreground recall 0.846690 and precision 0.734855; zero empty predictions, research gate passed. Original MRI archive SHA corrected to d423911308d2ae5396d9c6bf4fad2b68cfde2dd09044269da9c0d639c22753c4. External dataset validation and Windows compatible-input verification pending; original MRI and breast workflows preserved. Phase 9 unified workflow and neurological context deferred.

### Phase 9.1 — Neurological clinical context
User verified all Phase 8.6 tests and compatible BRATS_009 dashboard assessment. Phase 9.1 adds fictional adult structured symptom/history intake, explicit simulated review, independent deterministic inventory and revision-checked report sidecar, including edit/remove and older report compatibility. Actual local verification pending. No RAG or unified UI until 9.2 and 9.3.

User confirmed all Phase 9.1 local checks passed.

### Phase 9.2 — Neurological evidence
Implemented separate curated NHS/NCI educational corpus, 13 structured topics, BM25 retrieval, source links and freshness gate, revision-bound evidence sidecar, context edit/clear invalidation and frontend integration. No retraining or new data. Windows user acceptance and clinical validation pending. Phase 9.3 unified workflow planned.

User confirmed all Phase 9.2 Windows checks passed; PDF showed 2/2 present topics matched and 3 skipped.

### Phase 9.3
Implemented immutable UUID-derived report IDs on both API routes and older reports, shared searchable/filterable history, direct reviewed assessment and combined neurological save/retrieve actions, print stylesheet. Original MRI and breast source reports unchanged. Windows acceptance and clinical validation pending.

### Phase 9.4
User requested standardized report and enhanced MRI visualization before separate brain tumor classification. Implemented primary model-finding summary, geometry-derived annotation volume with units gate, advanced technical fields, three-plane PNG navigation, optional exact-source attachment for legacy reports, new reduced FLAIR cache. 43 backend, 162 ML, 22 frontend tests passed (1 optional live API test skipped); production build passed; synthetic slice PNG inspected. Real Windows PDF and model-backed local acceptance pending. No training or classification performed.

User confirmed all Phase 9.4 checks passed. Phase 9.5 implemented original Figshare v5 download/preprocess/audit, patient-grouped training and evaluation, three-type independent T1-CE slice classifier API/UI with report IDs and shared history, conditional Grad-CAM and gated verified bundle. Synthetic fixture CPU tests only; no real dataset download, GPU training or clinical validation yet.

Phase 9.5 user Colab run — reviewed uploaded Phase_9_5_Verification.zip:
original licensed Figshare v5, 3,064 slices/233 patients, corrected native
256/512 normalization with canonical 512 output. Frozen split train
2,134 slices/165 patients, val 465/34, test 465/34. Strict manifest audit,
reported bundle/manifest/evaluation digests, exact test row identities and
recomputed held-out scores/metrics passed. Checkpoint epoch 5, 9 epochs
run, validation temperature 1.25, Tesla T4. Test slice accuracy 96.56%,
macro-F1 95.97%; patient accuracy 94.12% (32/34), macro-F1 94.66%,
per-class recalls 91.67% meningioma, 92.31% glioma, 100% pituitary.
Research gate passed; external clinical validation false. Review threshold
0.65 accepted 451/465 slices, 439/451 correct; 14 abstained. Three held-out
Grad-CAM reports match manifest pixel hashes and frozen prediction scores
(max absolute discrepancy 1.19e-6); 3/3 PNG overlays available, 2/3 types
correct; glioma slice 857 predicted meningioma at 97.12% score. Visual
review shows diffuse attribution in some scans, including outside brain;
not validated localization. Checkpoint/dataset bytes not included; their
hashes are reported only, actual checkpoint execution not independently
repeated here. User Colab inference evidence verified; Windows integration
and model-backed acceptance deferred to consolidated update.

Phase 9.5.5 / Phase 10 development complete: independent classifier
neurological context and RAG revision-bound sidecar, score invariance,
evaluation context, Grad-CAM view toggles, chronological unified history,
nonoverlapping storage protection, offline preflight and final acceptance
guide. 47 backend, 171 ML, 26 frontend checks passed; 1 optional live
browser/API test skipped; production build successful. Actual checkpoint
weights and local token absent from this workspace. Real Windows acceptance
and clinical/external validation not complete. No new tumor modalities.

## 2026-12-28 - Phase 10.4 Windows research acceptance

Exercised all six groups with trained models in isolated storage. Backend
49, ML 171 and frontend 30 passed including the updated live React/API test.
Six PDF/JSON pairs saved under artifacts/reports/acceptance104. See
docs/PHASE_10_FINAL_INTEGRATION.md for observations and limitations.
The normal local API still needs operator configuration. The known glioma
857 misclassification reproduced. No clinical validation claimed.

## 2026-12-28 | Phase 10.5 SQLite

Migrated 8 breast, 4 MRI and 1 brain classification report. A second import
preserved the counts. Integrity and foreign key checks passed in all three
stores. Backend suite passed 54 tests. Hosted build and isolated preflight
passed. Restart the college launcher to pick up the updated build. See
docs/PHASE_10_5_SQLITE.md for schema and session persistence.

## 2026-12-28 | Phase 11 release

Research studio, image previews, guided breast review, result explanations,
neurological evidence guidance, A4 reports, history analytics, comparison
and optional host-local profiles implemented. Phase 11.6 uses scope refinement.
MedGemma remains import-based. The offline launcher passed start and shutdown
checks. Cloudflare public DNS failures remain a limitation for public sharing.
57 backend, 171 ML and 32 frontend tests passed. Trained-model checks covered
six examples, three MRI planes and the guided breast review. Browser checks
covered visitor history, comparison, PDF output, profile creation, sign-out,
reload and report reopening. See docs/PHASE_11.md.
