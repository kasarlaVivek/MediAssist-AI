# Phase 9.2 — Neurological evidence retrieval
Separate offline BM25 retrieval over six educational paraphrases from four
NHS/NCI pages, checked 2026-12-28. The corpus has 13 supported structured
topics (10 symptoms and 3 history categories), pinned corpus/source digests,
topic-specific eligibility, source review state and 365-day freshness gate.
Only explicitly present structured entries are searched. Absence, unknown,
not assessed, and unsupported topics are individually identified; no query
is generated from free text, age, imaging, or breast data. Ranking is
retrieval relevance, not probability. No live LLM, no live search, no new
training, GPU, dependencies or Google Drive artifacts. The evidence assembly
is deterministic paraphrase presentation, not a patient-specific synthesis.
Sources:
- https://www.nhs.uk/conditions/brain-tumours/
- https://www.nhs.uk/conditions/malignant-brain-tumour/symptoms/
- https://www.cancer.gov/types/brain/patient/adult-brain-treatment-pdq
- https://www.cancer.gov/types/brain/hp/adult-brain-treatment-pdq

## Persistence and review
POST /api/v1/mri/assessments/{id}/neurological-evidence accepts the synthetic
case ID and confirmed context revision, with the existing operator token.
The separate neurological_evidence.json sidecar binds the report ID and
context revision and is verified by digest and deterministic replay on read.
The merged report includes evidence and source details in JSON/export/print.
Editing or clearing confirmed context invalidates evidence; retrieve again.
Corruption or stale sources withhold evidence. Original MRI assessment, mask
and breast workflow stay unchanged. Source freshness checks do not guarantee
current clinical guidance; clinician review and external validation remain
required. Fictional, unlinked context only; no clinical conclusions.

## Windows verification
From existing Phase 9.1 project root, install the ZIP using the included
dry-run and --apply commands; no model or data changes.
Run:
```powershell
.\.venv\Scripts\python.exe -m unittest discover -s backend/tests -v
.\.venv\Scripts\python.exe -m unittest discover -s ml/tests -q
cd frontend
npm test
npm run build
```
Restart backend and frontend. Open Brain MRI > MRI assessment history >
Refresh > Open the existing BRATS_009 assessment (case SYN-MRI-001 in the
user's example). Keep or re-enter confirmed synthetic context from Phase
9.1. Click Retrieve neurological evidence in Medical evidence.
With headache and prior brain imaging present, seizure absent, vision
unknown, balance not assessed: expect 2 of 2 present topics matched and 3
skipped. Check source titles/links. Refresh and reopen, export JSON and print.
Confirm the segmentation and mask are unchanged. Edit and confirm context:
evidence returns to ready for retrieval; retrieve again. Remove context:
evidence returns to not requested. Confirm the breast workflow is unchanged.
No new MRI upload necessary. Phase 9.3 unified interface remains planned.
