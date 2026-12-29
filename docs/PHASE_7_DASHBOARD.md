# Phase 7 — research dashboard

Phase 6 passed the user's local smoke test on 25 Dec 2026. Both submitted
JSON files matched the Phase 5.4 report and API contract. The trained
image/checkpoint output was reported by the user; the files themselves
were not independently inspected.

## Scope and security
This React interface replaces the Phase 0 health screen, using the existing
Phase 6 endpoints without changing backend/model contracts. It is a local
single-operator research tool for fictional clinical context and authorized
dataset images. No clinical use, verified clinician identity, patient data,
automatic modality detection, differential diagnosis, treatment, or fused
disease probability. Other cancer types remain disabled until validated
models and contracts exist. The modality registry is in src/clinical.js.
No browser-local token persistence, no raw data in URL, no third-party
analytics, no remote endpoints, no auto-download of models. Reports remain
in Phase 6 local storage until deleted; browser exports are separate copies.
A refresh/lock clears the in-memory workspace; an already submitted server
operation can continue, so check history before retrying it. Keep backend
bound to loopback and do not share the token. Use only http://localhost:5173
with the default CORS config. Source links go to educational NCI pages.

## Merge
Replace these files from the ZIP:
- frontend/index.html
- frontend/src/App.jsx
- frontend/src/index.css
- frontend/src/App.test.jsx

Add:
- frontend/src/api.js
- frontend/src/clinical.js
- frontend/src/components.jsx
- frontend/src/syntheticCase.json
- frontend/src/LiveApi.test.jsx (optional live integration test)
- docs/PHASE_7_DASHBOARD.md

Update README.md, PROJECT_PROGRESS.md and docs/PROJECT_ROADMAP.md.
Preserve existing .env and frontend/.env, .venv, data, artifacts, storage,
GPU outputs and phase4_samples. No new dependencies.

## Windows run
From project root, stop existing backend if needed. In PowerShell:
```powershell
$env:PHASE6_API_TOKEN = ( .\.venv\Scripts\python.exe -c "import secrets; print(secrets.token_hex(32))" ).Trim()
$env:PHASE6_CHECKPOINT = "artifacts/models/phase2/run-01/best.pt"
$apiProcess = Start-Process -FilePath (Resolve-Path .\.venv\Scripts\python.exe).Path -ArgumentList "-m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --workers 1 --no-access-log" -WorkingDirectory (Get-Location).Path -PassThru
$env:PHASE6_API_TOKEN | Set-Clipboard
```
The clipboard temporarily contains your secret. Paste it into the local
workspace token field only and clear the clipboard afterward (Set-Clipboard
-Value ""); never share the token or place it in VITE_* variables.
In another PowerShell from project root:
```powershell
cd frontend
npm ci
npm test
npm run dev
```
Open http://localhost:5173 and connect using the local token. If port is
already in use, stop the previous Vite instance. If API connection fails,
check Phase 6 readiness and exact frontend origin in root .env.
Token can also be generated in existing session and reused if API already running.

## Reproduce Phase 6 case via UI (no new GPU calls)
1. Connect. Click Load synthetic demo. Its case matches Phase 4.3 exactly.
2. Confirm the fictional/authorized data checkbox. Select
   phase4_samples/sample_01.png and artifacts/reports/phase5/gpu/vlm.json.
   Keep Include independent clinical context checked. Continue.
3. Inspect case notes, structured fever entry, and clinical history.
   Click Prepare review draft. Optionally export the original draft for
   a separate GPU run (needed for new notes).
4. Import untouched artifacts/reports/phase5_3/gpu/llm_proposals.json,
   click Create LLM review queue. The original notes and review tiers
   are shown, including withheld and unlinked candidates. Exact JSON
   numeric lexemes are preserved for Python hashes — do not reserialize
   the GPU files in PowerShell or browser.
5. For the same demonstration as Phase 5.4, explicitly choose Accept for
   structured-001 and note-001/002/003 and Unresolved for note-004/005/006.
   No decisions are automatically approved. Review the original notes and
   clinical history, check explicit simulated review, click Verify review &
   retrieve evidence. Expected reviewed_with_unresolved and partial_evidence.
6. Run assessment. Expect the previous Phase 6 classifier and related results.
   Clinical concerns must not disappear because the patch is benign.
7. View score bars, model provenance, Grad-CAM comparison and overlay,
   imported MedGemma observation, clinical context, review flags and
   five NCI evidence cards. Download report JSON and API result JSON.
8. Open Assessment history, reopen the assessment, optionally delete a
   test report, and check it disappears. Lock workspace to clear memory.

New cases: edit or create fictional intake records with the typed fields.
Use image-only or clinical-context-only mode if appropriate. The deterministic
parser works without GPU proposals; imported text proposals must match the
exact original draft. For an unsupported note, choose Replace and fill the
structured symptom, Unresolved, or Discard. New image VLM bundles must bind
the exact new image. Unsupported/rejected components are shown verbatim
as branch status, not converted into successful results.

## Acceptance
- Successful connection, disabled planned modalities, explicit synthetic and
  review confirmation, imported raw JSON bindings, report downloads, history
  and deletion, model registry, narrow/mobile layout.
- Verify the real trained image and actual GPU outputs on Windows before
  calling Phase 7 complete. The frontend itself does not run or train models.
- Phase 8: separately acquire datasets and train/evaluate new modality-specific
  models; then extend API and UI registry after validation, not before.


## Verification performed
- Eight frontend unit/DOM tests and production build passed.
- All 18 unchanged backend tests passed.
- Optional live DOM integration test passed using the real local FastAPI,
  the user's original Phase 5.3 proposal artifact, an artificial image,
  random-weight EfficientNet fixture and synthetic VLM bundle. The clinical,
  LLM provenance and medical evidence branches exactly matched the uploaded
  Phase 6 report. Classifier available, VLM answered, Grad-CAM correctly
  reported no positive/spatially varying signal. Report JSON export,
  authorized read/list/delete and locking passed.
- Chromium binary was missing in this environment. Actual browser rendering,
  real trained-model image/heatmap output and Windows acceptance remain pending.
  The live test uses actual loopback HTTP transport in jsdom, not a browser.
- Normal npm test skips the optional live test. To run it separately only on
  an isolated test service with authorized/artificial fixture files, set
  PHASE7_TEST_TOKEN, PHASE7_TEST_IMAGE, PHASE7_TEST_VLM,
  PHASE7_TEST_PROPOSALS and optionally PHASE7_TEST_EXPECTED (prior full
  report), plus VITE_API_BASE_URL. It creates and deletes a demo assessment.
