# MediAssist AI
### Cancer Medical Image Analysis Using Vision-Language Models

B.Tech Information Technology major project — Anurag University (2026–27).

**Intended users:** pathologists, radiologists, physicians, oncologists and medical researchers. MediAssist AI is a clinician-facing decision-support research prototype, not a patient self-diagnosis tool or validated clinical system. Phase 2 classifier and Phase 3 Grad-CAM outputs and original Phase 4 MedGemma GPU inference were user-verified; Phase 4.2 GPU rerun was user-confirmed; Phase 4.3 synthetic clinical intake was user-verified; Phase 4.4 local RAG was user-verified; Phase 5 image branch was user-verified, but text-only extraction hit the token cap; Phase 5.1 refinement is implemented and actual GPU verification is pending.

## Running the college demo

This repository contains the source code, tests, synthetic examples and development notes. A fresh clone needs the trained models, authorized demo images and supporting artifacts before it can run all six cases. Keep credentials in local environment files. The model and sample folders stay on the demo computer.

See the [development handoff](MediAssist_AI_Development_Handoff.md), [deployment setup](deploy/README.md) and [verification summary](docs/DEMO_VERIFICATION.txt) for the latest workflows and release checks.

Open Start-Offline-Demo.cmd for the local five-service app. See [Phase 12 results and remaining validation](docs/PHASE_12.md) for usage, privacy, testing and the brain classifier error audit.

## 1. Objective and scope

The breast histopathology MVP combines image validation, EfficientNet-B0 binary classification, uncalibrated experimental scores, Grad-CAM class evidence and bounded MedGemma image descriptions/VQA. Phase 4.3 adds optional, clinician-confirmed symptom and clinical-history records; Phase 4.4 adds local, source-grounded medical evidence retrieval (RAG) and citation-bound deterministic assembly. Phase 5 integrates these independent research outputs and adds review-gated LLM-selected symptom spans without modifying image classifier scores based on symptoms. No paired patient clinical history is available in our BreaKHis manifests. A benign patch prediction does not establish absence of cancer; the report keeps unexplained symptoms visible for clinician review.

Final delivery scope: breast histopathology and brain glioma MRI only, with independent modality-specific data, preprocessing, evaluation and activation gates. CT, mammography, dermoscopy and colorectal images are deferred. No real patient identifiers, clinical deployment, autonomous diagnosis, treatment or test orders, whole-slide diagnosis or hospital integration are in scope.

Read the [revised project roadmap](docs/PROJECT_ROADMAP.md) for the complete revised phases and acceptance criteria. Run the [Phase 4.3 clinical intake guide](docs/PHASE_4_3_CLINICAL.md) for the local synthetic demonstration. Continue with the [Phase 4.4 RAG guide](docs/PHASE_4_4_RAG.md) using the reviewed Phase 4.3 outputs. Next follow the [Phase 5 integration guide](docs/PHASE_5_INTEGRATION.md) for the Windows CPU pipeline and Colab GPU image/text artifacts. Use [Phase 5.1 refinement](docs/PHASE_5_1_LLM_REFINEMENT.md) for the text-only rerun and updated review; reuse the same image VLM output.

## 2. Prerequisites

- Windows 10/11, VS Code (Python extension recommended), Git.
- Python 3.12 (tested here); Python 3.11 may be used but has not been tested.
- Node.js 22.12+ (Node 24 tested here), npm. Vite 7 also supports Node 20.19+.
- Internet access to Python and npm registries. GPU is not required for Phase 0.
- Hardware guidance in [architecture](docs/ARCHITECTURE.md); check your Windows machine using [hardware script](scripts/check_hardware.ps1).

## 3. Windows setup (VS Code, PowerShell)

Extract the project ZIP and open the **MediAssist-AI** folder in VS Code. Open a PowerShell terminal at the repository root.

```powershell
python --version
node --version
npm --version
git --version
py -3.12 -m venv .venv
Copy-Item .env.example .env
Copy-Item frontend/.env.example frontend/.env
.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
```

If the Python launcher is unavailable but `python --version` reports 3.12, use `python -m venv .venv`. No activation is required if you use the virtual environment's Python directly. For optional activation: `.\.venv\Scripts\Activate.ps1`. Select the .venv interpreter in VS Code. The lock file records the exact tested Python packages; requirements.txt lists the direct dependencies.

Start backend (terminal 1, root):

```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --reload --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000/docs or http://127.0.0.1:8000/api/health. Expected health JSON:

```json
{"status":"ok","service":"MediAssist AI","phase":0,"environment":"development"}
```

Start frontend (terminal 2, root):

```powershell
cd frontend
npm ci
npm run dev
```

Open http://localhost:5173. The screen should show a live backend connection status. Use Check again to retry if the backend was not running. Use localhost rather than 127.0.0.1 for the frontend unless you change FRONTEND_ORIGIN in the root .env file. If using a different backend port, update the CLI port and frontend .env URL (restart both processes). API_HOST/API_PORT are documented settings; the startup command supplies the actual Uvicorn binding.

## 4. Verify Phase 0

In terminal 3 (root):

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s backend/tests -v
.\.venv\Scripts\python.exe -m pip check
Invoke-RestMethod http://127.0.0.1:8000/api/health
cd frontend
npm test
npm run build
```

Optional real Chromium smoke test (backend and frontend must be running):
```powershell
cd ..
.\.venv\Scripts\python.exe -m pip install playwright
.\.venv\Scripts\python.exe -m playwright install chromium
.\.venv\Scripts\python.exe scripts/smoke_frontend.py
```

This optional browser dependency is intentionally separate from the application requirements. No actual ML inference is available.

Linux/macOS equivalent: `python3 -m venv .venv`, then `.venv/bin/python -m pip install -r requirements-lock.txt`; copy env files with `cp` and replace the Windows interpreter path in the commands.

## 5. Directory structure

```text
MediAssist-AI/
  backend/app/
    api/            # FastAPI routers (health implemented)
    core/           # Environment settings
    schemas/        # Validated API contracts
    services/       # Future model orchestration / persistence
    main.py
  backend/tests/    # API tests
  frontend/         # React, Vite, Tailwind, JS tests
  ml/
    data/           # Phase 1 preprocessing and manifests
    classification/ # Phase 2 EfficientNet
    explainability/ # Phase 3 Grad-CAM
    vlm/            # Phase 4 MedGemma
    modalities/     # Phase 8 modality-specific adapters
    evaluation/     # Phase 9 reproducible metrics
  notebooks/        # Future Google Colab notebooks
  config/           # Future experiment and model configuration
  data/             # Raw, processed, manifests (ignored by Git)
  artifacts/        # Model checkpoints and measured reports (ignored)
  storage/          # Future runtime upload/result storage (ignored)
  scripts/          # Hardware check; optional real-browser smoke test
  docs/             # Architecture and roadmap
  requirements.txt
  requirements-lock.txt
  .env.example
  .gitignore
  README.md
  PROJECT_PROGRESS.md
```

## 6. Git and repository safety

Keep datasets, checkpoints, patient records, local environment files and tokens private. Review data and model license terms before redistribution.

## 7. Next step

Read [PROJECT_PROGRESS.md](PROJECT_PROGRESS.md) and [architecture and roadmap](docs/ARCHITECTURE.md). Execute the existing Phase 4.2 notebook first; review the results before implementing planned Phase 4.3 (clinical intake) and 4.4 (RAG). Phase 5 is gated on those components and explicit approval.

## Phase 1 — BreaKHis preparation

Phase 1 adds a standalone research data pipeline without changing the Phase 0 API and UI. See [Phase 1 dataset setup and commands](docs/PHASE_1_DATASET.md), [Phase 1 configuration](config/breakhis.json) and [project progress](PROJECT_PROGRESS.md). No models are trained. Dataset archives, images, manifests and previews are intentionally not included in the repository. The archived source code preserves the Phase 0 baseline; do not overwrite your own ignored .env or local changes.

## Phase 2 — EfficientNet-B0 classification

Phase 2 real BreaKHis GPU training, held-out evaluation and Windows CPU inference were confirmed by the user. See [reported results](docs/PHASE_2_ACTUAL_RESULTS.md). Use [the Phase 2 guide](docs/PHASE_2_TRAINING.md) and [Colab training notebook](notebooks/Phase_2_EfficientNet_B0.ipynb). Preserve the exact Phase 1 split manifests, never choose model settings using test metrics, and do not start Grad-CAM until real checkpoint inference is verified.

## Phase 3 — Grad-CAM explainability

Implemented and synthetic smoke-tested; run the [Phase 3 guide](docs/PHASE_3_GRADCAM.md) using your existing Epoch 3 checkpoint. No retraining or new dependencies. Grad-CAM is relative class evidence, not tumor segmentation. The user confirmed a real Epoch 3 explanation and four-case summary; scores remain uncalibrated.

## Phase 4 — MedGemma

Standalone pretrained GPU VLM adapter and bounded observational VQA. See [Phase 4 guide](docs/PHASE_4_MEDGEMMA.md) and [Colab notebook](notebooks/Phase_4_MedGemma.ipynb). Original GPU execution is user-confirmed; two output-contract rejections prompted Phase 4.1 refinement. No changes to backend or frontend, and no clinical claims.

### Phase 4.1 — response refinement
Use the [refinement guide](docs/PHASE_4_REFINEMENT.md) and [refined Colab notebook](notebooks/Phase_4_MedGemma_Refined.ipynb) to rerun the original examples, inspect rejection reasons and measure answer coverage. Phase 5 remains pending.

### Phase 4.2 — plain-text generation
Use [Phase 4.2 guide](docs/PHASE_4_2.md) and [Phase 4.2 Colab notebook](notebooks/Phase_4_2_MedGemma.ipynb). MedGemma generates concise text, Python validates and structures it. Prior Phase 4.1 baseline acceptance dropped to 0/4; actual Phase 4.2 recovery remains unverified.

### Planned Phases 4.3 and 4.4
Clinician-entered symptom and history processing and local, versioned retrieval of authorized evidence. See [revised roadmap](docs/PROJECT_ROADMAP.md). No new implementation is claimed.

## Phase 5.2 — symptom-selection recall refinement

Use the [Phase 5.2 guide](docs/PHASE_5_2_LLM_SELECTION.md) and
[text-only Colab notebook](notebooks/Phase_5_2_MedGemma.ipynb). The user-reported
Phase 5.1 baseline was 75% span recall, 100% precision and 5/6 exact match.
Independent constrained decisions and a separate synthetic challenge set are
implemented; actual GPU performance and reviewed unified assessment remain
pending. Earlier image pipeline and evidence corpus are unchanged.

## Phase 5.3 — context-aware symptom validation

Follow [Phase 5.3 guide](docs/PHASE_5_3_CONTEXT_SELECTION.md) and
[Colab notebook](notebooks/Phase_5_3_MedGemma.ipynb). Actual Phase 5.2
recall was 100% but four false positive spans across the two benchmarks.
Paired label decisions and audited narrow context guards now implemented;
actual GPU performance and unified assessment pending. No image or RAG changes.

## Phase 5.4 — CPU-only review-first symptom workflow

Follow the [Phase 5.4 guide](docs/PHASE_5_4_REVIEW_FIRST.md).
Actual Phase 5.3 GPU outputs replayed with 24/24 expected review-queue spans,
zero false proposals on the synthetic extraction sets and 5/5 safety cases.
No new model calls; source automatic extraction metrics unchanged. Explicit
review and real unified assessment on the user's existing image pipeline
remain pending before Phase 6.

## Phase 6 — local FastAPI integration

The [Phase 6 guide](docs/PHASE_6_FASTAPI.md) documents verification of the
user's Phase 5.4 final assessment, the token-protected versioned API, storage
and deletion, and the Windows smoke script. Legacy health endpoint remains
compatible with the unchanged Phase 0 frontend; Phase 7 dashboard pending.
No new models or dependencies. Use exclusively synthetic research records
and authorized samples on loopback; no clinical diagnosis or deployment.

## Phase 7 local research frontend

React dashboard for the Phase 6 API: intake, review-first GPU artifact
import, assessment report with Grad-CAM and cited evidence, and local
history. Future cancer modalities are displayed as disabled. See
[Phase 7 guide](docs/PHASE_7_DASHBOARD.md) for Windows startup and reproduction
of the Phase 6 result. Research-only, synthetic clinical context.

## Phase 8.1 brain MRI research
Separate BraTS-derived MSD Task01 U-Net segmentation pipeline and Colab notebook.
Uses four-channel standardized NIfTI volumes and binary whole annotated region
(including edema), not case-level benign/malignant classification. See
[Phase 8.1 guide](docs/PHASE_8_1_BRAIN_MRI.md). Actual dataset training and gate
evaluation pending; brain MRI remains disabled in the web app.

### Phase 8.2 — Brain MRI visual observation

See [Phase 8.2](docs/PHASE_8_2_BRAIN_MRI_VLM.md). Run the GPU notebook using the existing frozen Phase 8.1 artifacts. No clinical diagnosis or API enablement.

### Phase 8.2.1 — MRI VLM refinement

[Phase 8.2.1 guide](docs/PHASE_8_2_1_MRI_VLM_REFINEMENT.md). Run the new GPU notebook against the exact prior Phase 8.1 and Phase 8.2 artifacts. No new data or training.

### Phase 8.2.2 — Hybrid MRI audit

[Phase 8.2.2 guide](docs/PHASE_8_2_2_MRI_HYBRID.md). CPU-only audit of the exact frozen MedGemma report and PNGs; no new training or GPU generation.

## Phase 8.5 — Multimodal routing

[Phase 8.5 guide](docs/PHASE_8_5_MULTIMODAL_INTEGRATION.md). Breast and MRI research workflows are separate; MRI is exact-held-out input only with prior hybrid review when matching. No Phase 9 clinical context or RAG.

## Phase 8.6 — Compatible MRI research input
[Phase 8.6 guide](docs/PHASE_8_6_MRI_GENERALIZATION.md). Two MRI input modes; new compatible research scans are format-checked, not clinically validated. Optional frozen-model Colab evaluation on eight additional MSD cases.

## Phase 9.1 — Neurological context
[Phase 9.1 guide](docs/PHASE_9_1_NEUROLOGICAL_CONTEXT.md). Open a saved MRI assessment; record and confirm independent fictional neurological context without rerunning segmentation. Phase 9.2 adds separate neurological evidence retrieval.

## Phase 9.2 — Neurological evidence
[Phase 9.2 guide](docs/PHASE_9_2_NEUROLOGICAL_RAG.md). Local curated source-linked BM25 evidence for confirmed synthetic neurological topics, with revision-bound persistence and explicit abstention. No clinical validation or new model training.

## Phase 9.3 — Unified workflow and report management
[Phase 9.3 guide](docs/PHASE_9_3_UNIFIED_WORKFLOW.md). Stable unique report IDs, shared searchable history, reduced review/retrieval clicks, and print-only layout. Existing modality validation and research separation retained.

## Phase 9.4 — Standardized reports and enhanced MRI visualization
[Phase 9.4 guide](docs/PHASE_9_4_STANDARDIZED_REPORTS.md). Geometry-based annotation volume, accessible model finding and technical details, axial/coronal/sagittal slice viewer, exact-original display attachment for older reports. No retraining. Brain tumor classification is a separate future task.

## Phase 9.5 — Brain tumor-type classification
[Phase 9.5 guide](docs/PHASE_9_5_BRAIN_TUMOR_CLASSIFICATION.md). Colab pipeline and local gated three-type whole T1-CE slice classifier, Grad-CAM, shared report history. User must train/evaluate on original Figshare v5 before local enablement. Separate from U-Net segmentation, no normal or benign/malignant classes.

## Phase 10 final integration
Use the consolidated Phase 10 source update from the verified 9.4 checkout.
The separately trained Phase 9.5 bundle remains in the operator's Google
Drive; install it only after preserving the original artifacts. Read
[Phase 10 final integration](docs/PHASE_10_FINAL_INTEGRATION.md) for
preflight, three model-backed acceptance paths and limits.

## Phase 10.5 | SQLite report storage

SQLite now stores reports and history for all three workflows. See the
[database schema, migration and backup guide](docs/PHASE_10_5_SQLITE.md).

## Phase 11 research studio

For the college presentation use [Start-Offline-Demo.cmd](Start-Offline-Demo.cmd)
and select **Open on this computer**. No account is needed to explore samples.
Use [Start-College-Demo.cmd](Start-College-Demo.cmd) instead for optional
temporary sharing. Launch only one at a time. See the
[Phase 11 demo guide](docs/PHASE_11.md) for profiles, comparison and PDF export.
