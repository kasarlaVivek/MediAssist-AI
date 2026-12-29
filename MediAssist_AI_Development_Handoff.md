# MediAssist AI | Development handoff

**29 December 2026 · Phase 12 · B.Tech IT college demo**

The five-service app was rebuilt and the temporary public demo passed a guest note suggestion check on 29 December. Public checks verified the homepage, assets, health endpoint, guest inference, report retrieval and guest revocation. Check [current launcher status](artifacts/reports/college-demo-status.txt) before sharing a link. The URL expires when the tunnel stops. Permanent hosting and validation of a no-tumor class remain open.

## Automatic symptom review

The demo build `build-q3b1wtzj` supports symptoms and typed notes without a JSON file. Open **Image + symptoms**, choose **Choose symptoms or type notes** for breast tissue, select a symptom or enter a fictional note, then select **Review symptoms**. Each decision and the final confirmation are required. Select **Use prefilled notes** for the prepared case. Keep examples fictional. The combined workflow sends notes to the demo host for review and stores assessed cases in history.

Simple notes use the existing parser. For selected unresolved notes the host runs Qwen2.5 0.5B locally. Topic suggestions start with presence unknown. A busy or missing model allows manual review. Matching saved artifacts require matching content hashes. Technical file fields are inside advanced options. See [local setup](deploy/README.md).

For a 3D MRI demo, open **Analyze an image** and choose **Analyze brain MRI**, or select **Analyze the built-in MRI** on the operator scan form. A compatible compressed four-sequence .nii.gz volume is only needed to run segmentation on a separate authorized research case.

Verified 171 ML tests, 63 backend tests, 40 frontend tests including the live API, six built-in image cases and six browser suites. The local model was exercised in Edge with a fictional note the parser could not match and a reviewer-confirmed report. See [latest results](docs/DEMO_VERIFICATION.txt).

## Earlier demo builds

The previous build `build-tk96ai6a` replaces the gallery glioma image with verified held-out slice 1841. Its model score for glioma is 97.68%. All six sample runs, the staged release checks, the service browser check and 40 frontend tests passed. [Image source and audit](docs/PHASE_12.md). The model weights and historical reports remain unchanged.

The previous simplified UI build `build-4gq47pug` passed all 268 automated tests across ML (171), backend (59) and frontend (38). Two new tests check direct navigation and the report panel. The five Edge checks and six sample runs passed separately. See the [latest verification](artifacts/reports/simple-ui/verified.txt) and [previous release notes](artifacts/reports/final-2026-12-29/RELEASE.md).

## Resume the demo

1. On the configured Windows computer, open the project folder and double-click [Start-Offline-Demo.cmd](Start-Offline-Demo.cmd). Keep the control window open. Run only one launcher at a time.
2. When the launcher reports readiness, open [MediAssist locally](http://127.0.0.1:8000/). If it fails, inspect [the launcher status](artifacts/reports/college-demo-status.txt).
3. Start with **Explore sample cases**. The six bundled cases in `MediAssist-Uploadables` require no personal files or operator token. Expand **Upload research files** for authorized uploads. **My reports** opens profile access. Returning users land directly in their history.
4. After changing code, stop the demo, run the staging command below from the project root, and relaunch. The launcher uses the newest staged release under `railway-release`. It depends on the installed environment, trained checkpoints and sample folder.

```powershell
.\.venv\Scripts\python.exe deploy/stage.py
```

For a public presentation, use [Start-College-Demo.cmd](Start-College-Demo.cmd) in place of the offline launcher. Use the address only when the control window confirms it is ready. Keep this computer awake and connected. Previous tunnel attempts encountered DNS failures. Run the checks in [the deployment guide](deploy/README.md) to verify a new address.

## What works

| Service | Implemented behavior |
| --- | --- |
| Analyze an image | Start in one click. Breast tissue patch classification with Grad-CAM, 3D brain MRI region segmentation, and single-slice classification of three known tumor types. |
| Symptom assessment | Adult breast and neurological questionnaires with conditional questions, immediate warnings, next steps, six NHS references and printable guidance. No scan or login required. |
| Image + symptoms | Review fictional symptoms alongside image findings. The two outputs remain independent. No combined cancer probability is calculated. |
| Explore sample cases | Six cases, visual explanations, glossary, and a verified glioma example. |
| My reports | Profile access, history, search, filters, reopen, delete, print and JSON export. Compare two image reports from the same workflow. |

Earlier development delivered the breast pipeline, reviewed clinical intake, evidence retrieval, FastAPI integration, dashboard, MRI viewer, neurological context, slice classifier, report identities, SQLite persistence and guest profiles. The demo uses saved MedGemma observations where available. It does not run live MedGemma inference.

## Implementation map

| Area | Files to start with |
| --- | --- |
| React navigation and service cards | [App.jsx](frontend/src/App.jsx), [Services.jsx](frontend/src/Services.jsx), [services.css](frontend/src/services.css) |
| Guided cases, comparisons and profiles | [Examples.jsx](frontend/src/Examples.jsx), [BeforeAnalysis.jsx](frontend/src/BeforeAnalysis.jsx), [Studio.jsx](frontend/src/Studio.jsx) |
| Symptoms and references | [Symptoms.jsx](frontend/src/Symptoms.jsx), [guidance.json](frontend/src/guidance.json), [symptoms.py](backend/app/api/symptoms.py) |
| Image reports | [components.jsx](frontend/src/components.jsx), [MriWorkspace.jsx](frontend/src/MriWorkspace.jsx), [BrainClassifierWorkspace.jsx](frontend/src/BrainClassifierWorkspace.jsx) |
| API and storage | [main.py](backend/app/main.py), [guests.py](backend/app/core/guests.py), [report_db.py](backend/app/services/report_db.py), [report_identity.py](backend/app/services/report_identity.py) |
| Build and launch | [stage.py](deploy/stage.py), [college_demo.py](deploy/college_demo.py) |

**Data flow.** Personal symptom answers stay in the browser view and clear when the user leaves it. In a visit or profile, explicitly confirmed fictional examples can be saved. The API validates predefined selections and dependencies, computes priority from the shared guidance file and stores a versioned snapshot. The collection at `/api/v1/symptoms/assessments` accepts POST and GET. Append the assessment ID for GET or DELETE.

Each workflow uses its own SQLite database. Temporary visits expire after 30 minutes of inactivity. Profiles persist on the demo host under `storage/results/profiles`. Keep profile keys private. Saving a PDF or JSON creates an independent copy that remains after deleting the report. Use fictional clinical information only.

## Phase 12 progress

| Phase | Status and evidence |
| --- | --- |
| 12.1 | Technical details collapse while essential warnings stay visible. |
| 12.2 | Slice C uses held-out glioma 1841. Slice 857 is retained for comparison. Historical predictions are unchanged. |
| 12.3–12.4 | Standalone symptom assessment and adaptive follow-ups implemented. Duration and trend are recorded for discussion. |
| 12.5–12.7 | Source-linked educational guidance and priority warnings implemented. Clinical validation remains outside the completed testing. |
| 12.8 | Reports show findings, next steps and references. |
| 12.9 | Frozen prediction audit complete. Weights and thresholds unchanged. |
| 12.10 | Data readiness reviewed. Training and evaluation of a no-tumor class are blocked by missing matched control scans. |

**Classifier audit.** The highest-scoring class matched 449 of 465 held-out tumor slices (96.56%) before abstention. The 16 errors involved eight individuals. Five wrong predictions scored at least 90%. Three of 220 glioma slices were labeled meningioma, including slice 857 at 97.12%. The audit cannot identify the cause of this error. These results establish neither patient-level accuracy nor screening performance. The app cannot rule out cancer.

## Previous verification on 28 December

| Check | Recorded result |
| --- | --- |
| [Backend suite](artifacts/reports/phase12/backend-tests.txt) | 59 passed |
| [Frontend suite](artifacts/reports/phase12/frontend-tests.log) | 36 passed across seven files, including the live API contract |
| Browser checks | Mobile layout, personal assessment without API requests, separate service paths, fictional save and deletion, profile reopening, Slice C warning and guided image workflows passed. |

The [previous demo evidence ZIP](artifacts/reports/phase12/MediAssist-Phase12-Demo.zip) contains screenshots, logs and phase notes. Keep the installed environment, models and sample directory for running the demo.

Run these commands from the project root to repeat the backend tests, classifier audit and frontend unit checks. The live frontend contract requires a separately configured isolated API and credentials and otherwise skips.

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s backend/tests -q
.\.venv\Scripts\python.exe scripts/audit_brain_classifier.py
Push-Location frontend
npm.cmd test
npm.cmd run build
Pop-Location
```

## Next development priorities

1. **Public college demo.** Verify a temporary link from another network or choose a host with adequate model memory and persistent storage. Test guest isolation, expiry, private profile access and sample availability on that host.
2. **Classifier validation.** Obtain licensed, independently labeled, comparable tumor and no-tumor scans. Split by patient, check acquisition-source bias and reserve external evaluation data. Measure sensitivity, specificity, calibration and uncertainty before exposing any screening feature.
3. **Teaching examples.** The selected glioma demo uses slice 1841. Keep the full held-out audit separate from selected teaching cases.

Further detail is in the [SQLite design](docs/PHASE_10_5_SQLITE.md), [college walkthrough](docs/PHASE_11.md), [Phase 12 audit and matrix](docs/PHASE_12.md) and [historical progress log](PROJECT_PROGRESS.md).
