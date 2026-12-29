# Phase 9.3 — Unified workflow and report management

The research workspace now shares new-assessment entry, report identity,
searchable history and print layout across breast/clinical-only and brain MRI.
The existing modality-specific models, input validation, clinical review,
storage, API routes and evidence engines remain independent. No new training,
Google Drive artifacts, dependencies, or handling of real patient records.

## Report identity
Report IDs are computed on the server from the existing full immutable
assessment UUID. Examples (illustrative):
- MA-BRAIN-AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA
- MA-BREAST-BBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBB

Full UUIDs are used instead of a date/sequential counter to avoid ID reuse,
counter loss and guessing a date for older reports. Case ID can repeat;
report ID is stable across reopen, exports, context edits and evidence
retrieval. The underlying UUID remains the route identifier. Old reports
automatically get the label on read and list; original assessment.json and
sidecar digests are untouched. Context-only reports use the breast research
workflow prefix. New UUID storage collisions are checked under the store lock.
Report identifiers appear in create responses, merged report GET, histories
and JSON filenames. No backfill or backup of user data is needed for upgrade.

## Workflow and print
- New assessment: select the existing breast or brain research modality.
- Breast: review every candidate and confirm as before; choose preview
  verified evidence or directly verify and run assessment.
- Brain: upload authorized standardized MRI, run image segmentation, then
  enter/confirm optional fictional neurological context. Choose save context
  or save and retrieve evidence in one action. If evidence fails, confirmed
  context remains saved, and the evidence-only action can be retried.
- Assessment history: both workflows in one view, search by report/case ID,
  filter by modality, open or delete the selected report using its own route.
  If one history endpoint fails, show the other source with a warning.
- On a saved MRI report the upload form is hidden; New MRI assessment opens
  a clean upload form. Existing MRI-specific history remains accessible.
- Print report: A4 print stylesheet hides navigation, upload, controls, and
  history. Retains sources, warnings, clinical context and model outputs.
  Page count varies with content; use browser print/save as PDF. This is not
  a new PDF engine. Old model-specific limitations are clarified in the UI.

## Windows verification
1. Stop servers and install the incremental Phase 9.3 ZIP over Phase 9.2.
2. From project root:
```powershell
.\.venv\Scripts\python.exe -m unittest discover -s backend/tests -v
.\.venv\Scripts\python.exe -m unittest discover -s ml/tests -q
cd frontend
npm test
npm run build
```
3. Restart backend and frontend using the existing token. Open Assessment
   history, confirm distinct IDs on all old SYN-MRI-001 reports. Filter by
   brain MRI and search one report ID. Open BRATS_009 saved report; verify
   its segmentation, context, citations and mask are unchanged.
4. Edit synthetic context and use Save context and retrieve evidence. Check
   evidence refreshes but report ID remains unchanged; reopen to verify.
5. Export JSON (report_id and assessment_id should both exist). Print to PDF:
   no navigation, upload/history controls, or editing forms; report ID,
   model output, confirmed context, sources and limitations visible.
6. Optionally make a second report using the same case ID and an authorized
   sample. Confirm a new report ID (never overwrite existing report).
7. Breast workflow: create an assessment with the known authorized sample
   and fictional clinical context; complete candidate review; use Verify
   review & run assessment. Check ID, results, evidence, export and print.
   Confirm the shared history opens the correct modality and uses the
   appropriate deletion route. Only delete an expendable test report.
8. Restart servers again and verify IDs stay unchanged.
Software tests are not clinical validation. Actual Windows browser print
and full model-backed acceptance are required; headless Chromium was not
available in the development environment.
