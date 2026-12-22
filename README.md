# MediAssist AI
### Cancer Medical Image Analysis Using Vision-Language Models

B.Tech Information Technology major project — Anurag University (2026–27).
Phase 0 establishes infrastructure only. This repository does not currently perform cancer detection, classification, image description, VQA, or diagnosis. Use only approved, de-identified research data in later phases.

## 1. Objective and scope

The MVP is a research prototype for breast histopathology image patches: image validation, EfficientNet-B0 binary classification (benign/malignant), experimental scores with uncertainty handling, Grad-CAM visualization, MedGemma 1.5 4B descriptions and single-image questions, optional local history, and measured test performance. Results are not a clinical diagnosis. Avoid false assurances from model scores or heatmaps.

The final stretch scope adds separate MRI, CT, and mammography adapters after the MVP is verified; each needs its own modality-specific dataset, model, preprocessing, validation, metrics and activation gate. No clinical deployment, treatment recommendations, whole-slide diagnosis or hospital integration is in scope.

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

A local Git repository is initialized with a Phase 0 baseline commit. No remote is connected, no data is downloaded and no credentials are included. If a ZIP extractor omits hidden .git, run `git init -b main`, then stage and commit. Use `git status` to check files. Create a private GitHub repo if desired, then configure your own remote and push deliberately. Do not upload datasets, checkpoints, patient records, .env, or tokens. Review data/model-specific terms before any redistribution.

## 7. Next step

Read [PROJECT_PROGRESS.md](PROJECT_PROGRESS.md) and [architecture and roadmap](docs/ARCHITECTURE.md). Phase 1 starts only with explicit approval: acquire the authorized BreaKHis dataset, validate it and produce leakage-free patient-level split manifests. There is no model training in Phase 0.
