# Phase 9.1 — Neurological clinical context

The user verified Phase 8.6 local tests and the BRATS_009 compatible research
assessment. This phase extends both original and compatible MRI reports with
fictional adult neurological intake. The two-domain research scope is unchanged.
Phase 9.2 RAG and Phase 9.3 unified workflow are intentionally deferred.

## Context and independent review
- Optional adult age 18–120 and presenting concern.
- Neurological symptom vocabulary: headache, seizure, nausea/vomiting,
  vision change, weakness, speech change, cognitive change, balance change,
  sensory change, drowsiness, other (specified label).
- Explicit present, absent, unknown, not assessed. Timing, severity,
  progression, laterality only for present symptoms; source recorded.
  Unlisted symptoms are not assumed absent. Duplicate concepts or contradictory
  duplicate statements must be reconciled before saving.
- Clinical history: prior brain imaging, biopsy, neurological exam, past
  neurological condition, family history, medication, allergy, other;
  status, statement, relative timing, source. Multiple distinct history
  statements per topic allowed. No interpreting free text or generating
  diagnoses, triage decisions, risk scores, treatment, or patient-specific advice.
- Confirm fictional context explicitly; confirmation resets when edited.
  This is simulated review, not clinician verification. Real patient records
  or identifiers are prohibited. Context is unrelated to the research MRI.
- Deterministic inventory counts and present/unresolved lists, not clinical
  findings or inferred symptoms. Retain absence, unknown, and unassessed.
- Token-protected POST /api/v1/mri/assessments/{id}/neurological-context,
  strict bounded JSON, synthetic case binding, explicit review; clear via
  POST .../neurological-context/clear with case and current revision.
- Atomic sidecar neurological_context.json contains assessment ID, base report
  digest, context, summary and revision. Original assessment.json, mask,
  overlay, segmentation, input validation and hybrid review are untouched.
  A stale edit is rejected; damaged context is withheld without hiding original
  MRI output. Report GET/export combines the context into a new schema while
  keeping base report version. Clear removes context only; deletion removes
  the whole report including sidecar. No new model or libraries required.
- Breast assessment route and storage unchanged. No live MedGemma text
  extraction. RAG remains deferred, explicitly indicated in report.

## Windows verification
Apply incremental update from corrected Phase 8.6; no Colab or GPU needed.
From the project root:
```powershell
.\.venv\Scripts\python.exe -m unittest discover -s backend/tests -v
.\.venv\Scripts\python.exe -m unittest discover -s ml/tests -q
cd frontend
npm test
npm run build
```
Restart both servers with the existing operator token or generate a new one.
Open Brain MRI > MRI assessment history > Refresh > Open SYN-MRI-086.
No need to upload BRATS_009.nii.gz again. Scroll to Neurological clinical
context. Test the following fictional scenario:
- Age 45, concern "Fictional recurrent headache."
- Headache present; timing 2 weeks; moderate, worsening; laterality unknown;
  source clinician entered (simulated).
- Seizure absent, vision change unknown, balance change not assessed.
- History: prior brain imaging, present, "Fictional prior imaging.",
  relative timing 6 months ago, source clinician entered (simulated).
- Confirm reviewed fictional context; save. Expect 1 present, 1 absent,
  1 unknown, 1 not assessed, 1 history entry. MRI result unchanged; evidence
  status neurological_rag_deferred_phase9_2. Export and print the report.
- Refresh history and reopen; context persists. Edit one entry and confirm
  again, check new summary. Cancel edit does not save. Remove context only,
  confirm, verify original image/mask remains. Re-enter demo if desired.
- Try two rows with same symptom (opposite presence); API rejects until
  resolved. Verify original approved MRI report also supports context,
  and breast workflow works again unchanged.
Software tests only; clinical validation and Windows user acceptance pending.
