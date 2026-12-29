# Phase 6 — local FastAPI research integration

## Phase 5.4 acceptance (actual user report)

The user-provided final Phase 5.4 assessment was validated on 25 Dec 2026.
Status: independent_branches_available_review_required. Input declared breast
histopathology and validated quality; image SHA-256
17ee1b192eafa481d1123dea703f0f4369bba55201f19eac07ea593c2ca34cf6.
Epoch 3 checkpoint SHA-256
30bf4c5bbf4af2e81f4a64d4fad6a16fcb20b93058a784d1f00ac466c4718d20.
Experimental scores benign 0.9149651527404785, malignant 0.08503492176532745;
Grad-CAM available; MedGemma answered with imported, hash-bound observations.
Verified reported hashes and score consistency with earlier user reports, but
original image, checkpoint bytes and original VLM artifact are unavailable
in the coding workspace; visual factuality is not independently verified.

Reconstructed the exact reviewed clinical context from its explicit actions,
recomputed from the original draft and v5 proposal bundle, and obtained
identical clinical context, LLM provenance, RAG and assembled report.
Both new review links remained unresolved (correct behavior); only the
earlier accepted breast_pain and prior_breast_biopsy topics were retrieved.
RAG partial_evidence, no conflicts, three unresolved candidates, synthetic
unlinked pairing, no final clinical interpretation. This passes the research
integration gate, not clinical validation.

## Architecture / scope

Versioned, local-only API wraps the existing Phase 5 pipeline without
retraining, changing thresholds, re-running the LLM, adding arbitrary
probability fusion, or launching GPU inference. Phase 7 UI remains future.
Legacy GET /api/health stays phase:0 so the existing starter React screen
continues to work; versioned GET /api/v1/models reports phase:6.

All /api/v1 routes require a local operator bearer token. No token/short token
disables them. Only bind Uvicorn to 127.0.0.1, one worker, no access logs. CORS
allows only the configured local frontend origin; CORS is not authentication.
The token is a single-operator research control, not individual authentication,
RBAC, clinician identity, multi-tenant authorization or a production security
certification. Do not expose to a network or enter real patient records.
Use only authorized dataset patches and synthetic notes with SYN- IDs;
free text and image content cannot be automatically verified as fictional.
No real-patient identifier fields accepted. No external data transmission,
model downloads, live guideline retrieval or autonomous clinical decisions.

JSON request bodies limited to 2 MiB (image assessment body about 15.33 MiB),
base64-decoded image maximum 10 MiB; existing image pixel/quality/modality
checks enforced. Duplicate fields, nonfinite numbers, malformed JSON, extra
transport fields, invalid base64, unsupported modalities and client-supplied
checkpoint/filesystem paths rejected. Explicit clinical review, artifact hashes
and case matching retained. Validation errors do not echo notes or paths.
Server selects an admin-configured trusted local checkpoint only.
One assessment at a time; temporary upload bytes removed; retain only report
and allowlisted available Grad-CAM metadata/comparison/overlay (visualizations
may contain the specimen; not anonymous by magic), no separately saved raw
upload or unused image intermediates. Stored outside frontend webroot under
storage/results/phase6; generated UUIDs, 20-report/256 MiB total quota,
32 MiB per result; explicit authenticated retrieval/list/delete, no direct
file paths, no cache. Use OS disk/access controls; no encryption at rest or
secure erase. Clean leftover .phase6-* staging directories only with server
stopped after an abnormal process interruption; never use real data.

## A. Merge and test (Windows)

Updated files:
- backend/app/main.py, backend/app/core/config.py
- backend/app/api/research.py (new), backend/app/core/research_security.py (new)
- backend/app/schemas/research.py (new), backend/app/services/research.py (new)
- backend/tests/test_phase6.py (new)
- scripts/phase6_smoke.py (new), .env.example
- docs/PHASE_6_FASTAPI.md, docs/PROJECT_ROADMAP.md, PROJECT_PROGRESS.md, README.md

Preserve existing .env, .venv, data, artifacts, phase4_samples and local work.
No new dependencies if Phases 0–5.4 were installed.

```powershell
.\.venv\Scripts\python.exe -m unittest backend.tests.test_phase6 -v
```

## B. Start a local service

Stop your earlier backend server first if port 8000 is already in use.
Run the following in PowerShell from project root. Token is random and kept
in this shell's environment, not in the repo. Start-Process inherits it,
so the same terminal can make requests. Do not print, commit or share it.

```powershell
$env:PHASE6_API_TOKEN = ( .\.venv\Scripts\python.exe -c "import secrets; print(secrets.token_hex(32))" ).Trim()
$env:PHASE6_CHECKPOINT = "artifacts/models/phase2/run-01/best.pt"
$apiProcess = Start-Process -FilePath (Resolve-Path .\.venv\Scripts\python.exe).Path -ArgumentList "-m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --workers 1 --no-access-log" -WorkingDirectory (Get-Location).Path -PassThru
Start-Sleep -Seconds 3
$headers = @{ Authorization = "Bearer $env:PHASE6_API_TOKEN" }
Invoke-RestMethod http://127.0.0.1:8000/api/health
Invoke-RestMethod http://127.0.0.1:8000/api/v1/models -Headers $headers | ConvertTo-Json -Depth 10
```

If startup is slow, retry the readiness request. Model status
present_not_loaded indicates file availability, not proof of valid weights.
Inspect http://127.0.0.1:8000/docs for API schema. The Swagger Authorize
dialog can use the same local bearer token if needed; do not paste it here.

## C. Endpoints

| Method | Path | Result |
|---|---|---|
| GET | /api/health | Legacy health (public) |
| GET | /api/v1/models | Component availability, not model validation |
| POST | /api/v1/clinical/intake | Synthetic CaseInput -> draft and unapproved review template |
| POST | /api/v1/clinical/review-queue | Original draft + v4 GPU source + optional prior review -> Phase 5.4 queue and v5 artifacts |
| POST | /api/v1/clinical/review | Validate explicit review and linked provenance |
| POST | /api/v1/evidence | Reviewed structured inputs -> RAG with branch statuses |
| POST | /api/v1/assessments | Independent image/clinical processing -> assessment ID and URLs |
| GET | /api/v1/assessments | Stored report summaries |
| GET | /api/v1/assessments/{id} | Original Phase 5 report schema |
| GET | /api/v1/assessments/{id}/artifacts/{kind} | Available gradcam-overlay/comparison/metadata |
| DELETE | /api/v1/assessments/{id} | Delete report and attached visualizations (204) |

Assessment body has data_mode synthetic, SYN-prefixed case_id, modality
breast_histopathology or clinical_context_only, optional image_base64,
optional vlm_bundle (requires image), optional clinical object with
draft, review, original_draft, proposals. Original/proposals supplied as
a pair. At least one branch required. An image-only request can omit clinical
data; a clinical-only request must omit image and VLM. Pass actual v5
review_proposals.json with expanded draft for provenance. Review pending/
rejected, classifier unavailable, invalid image, VLM rejection, case
mismatch and partial evidence are expressible in the assessment report.
HTTP 201 means report saved, not successful clinical diagnosis. HTTP 401
missing/invalid token; 503 token disabled; 400 invalid JSON; 413 too large;
415 media mismatch; 422 invalid request/review; 429 busy; 507 quota.
No API accepts raw checkpoints, file paths, imported final assessments,
or an arbitrary diagnosis.

## D. Real Windows API smoke run (same Phase 5.4 case)

The included Python client reads your existing actual image, Phase 5 VLM bundle,
original draft, new reviewed Phase 5.4 draft and v5 proposal. It parses and transmits JSON with Python (the same canonical digest semantics
as the backend), and exports the HTTP response bytes without PowerShell
numeric reserialization. It first validates the
review via API, then runs the full image+clinical assessment and exports
assessment.json, api_result.json and available Grad-CAM files locally.

Set ReviewDir to the actual directory from your successful Phase 5.4 run,
including a timestamp suffix if applicable. Use the same terminal with
PHASE6_API_TOKEN; script requires the existing explicitly reviewed review.json.

```powershell
.\.venv\Scripts\python.exe -m scripts.phase6_smoke --review-dir "artifacts/reports/phase5_4/llm_review"
```

Optional script parameters --image, --vlm, --original-draft and --base-url let you
point to the local authorized files/loopback server. Example expected status
independent_branches_available_review_required, classifier available with
same Epoch 3 scores, Grad-CAM available, VLM answered, clinical
reviewed_with_unresolved, LLM reviewed_suggestions, RAG partial_evidence.
Share the printed assessment.json path's contents for verification.

List results without passwords/paths:
```powershell
Invoke-RestMethod http://127.0.0.1:8000/api/v1/assessments -Headers $headers
```

Delete a selected report after inspection (deletes only the API's stored
report, not independently exported copies):
```powershell
$id = "paste-the-assessment-id"
Invoke-RestMethod "http://127.0.0.1:8000/api/v1/assessments/$id" -Method Delete -Headers $headers
```

Stop your own server when finished:
```powershell
Stop-Process -Id $apiProcess.Id
Remove-Item Env:PHASE6_API_TOKEN
```

## E. What was verified here

Complete user Phase 5.4 report clinical context, provenance, RAG and report
assembly matched; no raw trained checkpoint/image or actual VLM input bundle
available here. Live loopback Uvicorn API reproduced the actual clinical
branch/provenance/RAG exactly; authorized report creation/retrieval/deletion
worked, no token returned 401. Actual CPU EfficientNet architecture and
Grad-CAM path tested via API using random checkpoint and artificial RGB noise,
not trained model results; VLM import tested with explicitly synthetic
fixtures, rejected mismatched hashes. Tests exercise independent branch
failure, score invariance, review gate, CORS, no secret/no paths, storage
quota, malformed requests and deletion. Actual Windows trained-image API
run is required before Phase 7. No clinical deployment or external validation.

Verification results: 18 backend tests (13 new), 126 ML tests, 3 existing
frontend tests, frontend production build and pip check passed. The smoke
client also completed the full live HTTP path with the artificial image,
random weights and synthetic VLM fixture. Grad-CAM correctly abstained on
that fixture (no positive/spatially varying signal); the other image branches
were available. This is not a substitute for testing the trained checkpoint.
