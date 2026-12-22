# Project progress — MediAssist AI

**Current phase:** 0 — Project planning and environment setup  
**Status:** Phase 0 baseline implemented and core checks passed in the Linux workspace; local Windows setup and optional real-browser test remain to be confirmed.  
**Next phase:** 1 — Pending explicit approval. No dataset processing or model training begun.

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
