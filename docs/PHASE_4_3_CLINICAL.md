# Phase 4.3 — Clinical intake and symptom analysis

## Scope

This independent research component collects fictional, clinician-entered clinical
history and symptoms, normalizes a limited set of notes into review candidates,
and exports only approved, non-conflicting vocabulary for future evidence retrieval.
It does not train or run EfficientNet or MedGemma, combine probabilities, diagnose,
triage, or recommend investigations or treatment. Do not enter real patient data.
The synthetic flag and closed schema are not a de-identification system.
Review is explicitly simulated; it does not verify a medical professional's identity.
No clinical or extraction accuracy claim is made from synthetic tests.

## Windows execution

From the existing MediAssist-AI project root, merge the new source files without
overwriting your dataset, trained checkpoints, environment files or previous reports.
The existing Python environment with Pydantic 2 is sufficient; no GPU, model download
or new packages are necessary.

```powershell
.\.venv\Scripts\python.exe -m unittest ml.tests.test_clinical -v
.\.venv\Scripts\python.exe -m ml.clinical.run prepare --input examples/phase4_3/synthetic_case.json --output artifacts/reports/phase4_3/draft.json
Get-Content artifacts/reports/phase4_3/draft.json
.\.venv\Scripts\python.exe -m ml.clinical.run confirm --draft artifacts/reports/phase4_3/draft.json --review examples/phase4_3/synthetic_review.json --output artifacts/reports/phase4_3/clinical_context.json
Get-Content artifacts/reports/phase4_3/clinical_context.json
```

The supplied review JSON is a scripted demonstration bound to precisely the supplied
case. Inspect each candidate before simulating review. For a new fictional case,
copy the input and review files to new names, run prepare, copy the exact generated
draft_id into the review, and provide one accept/replace/unresolved/discard decision
for every candidate_id. A replacement includes a complete typed symptom under
replacement. Unparsed text must be replaced manually or marked unresolved/discarded.
A changed input requires a fresh preparation/review. Use fresh output filenames on
reruns (the CLI refuses overwrites). Keep the draft alongside the reviewed output
to preserve the note-to-candidate provenance. The program is local-only and does
not log note text; generated output JSON contains synthetic free text.

## Data contract

See ml/clinical/schemas.py for the full enumerations and examples/phase4_3 for
the runnable input/review pair. Input and review reject extra fields; no names,
contact details, MRNs or real records are permitted. Optional age and concern are
not inferred; values not supplied remain null. Presence is present, absent, unknown,
or not_assessed; absent current symptoms cannot have current duration, severity
or progression. Record past occurrences separately under history. History categories:
past_condition, procedure, family_history, medication, allergy, examination,
prior_investigation, other. A history statement and its source are recorded as
entered; optional controlled history topic is explicitly entered, not inferred.
Modality must be declared, with synthetic_unlinked, no_image or unverified relation;
clinical_context_only requires no_image. No image is read. BreaKHis has no matched
clinical histories in this project; this demonstration is not paired patient data.

## Note extraction

One exact simple clause per note:
```
[no|denies|without|possible|uncertain|unknown] [left|right|bilateral]
[mild|moderate|severe] symptom [for N hours/days/weeks/months/years]
[improving|stable|worsening] [: present/absent/unknown/not assessed]
```
Supported vocabulary: breast lump/mass, breast pain/tenderness, breast swelling,
breast skin change(s), nipple discharge, nipple change(s), axillary/underarm lump,
fever, fatigue, unexplained weight loss. Bare labels become pending present
candidates, not confirmed facts. Structured input allows other_label and explicit
onset. Complex sentences, unsupported language, conflicting status, ambiguous
timing and incompatible details remain unresolved rather than guessed.
No general language model or medical rule is used.

## Outputs and next gate

- draft.json: typed case, source notes, candidate IDs, pending review, deterministic
  SHA-256 binding. The digest checks consistency, not identity or authentication.
- clinical_context.json: reviewed symptoms, history as entered, unresolved and
  discarded IDs, missing fields and conflicts, explicit scope/warning.
- retrieval_context: only controlled present symptom concepts/sites and explicitly
  entered present history topics. Conflicting present/absent records are flagged;
  involved symptoms and conflicting history topics are excluded from retrieval.
  Unknown, not assessed, absent, unreviewed/unresolved, other-label text, identifiers
  and raw history/note text are not retrieval terms. No external retrieval occurs.

The demo has four reviewed symptom records: present breast pain, absent fever,
unknown nipple discharge, absent breast swelling. One complex note stays unresolved.
Its only retrieval symptom is breast pain; the only retrieval history topic is
prior_breast_biopsy. These are fictional inputs, not disease findings.
Phase 4.4 will implement versioned evidence retrieval, citations, abstention and
retrieval evaluation, then Phase 5 will preserve image and clinical evidence as
independent streams. Phase 4.3 does not explain symptoms or propose alternative
diagnoses or tests; an apparently benign image cannot override clinical concerns.

## Files

New: ml/clinical/, ml/tests/test_clinical.py, examples/phase4_3/,
docs/PHASE_4_3_CLINICAL.md. Updated: README.md, PROJECT_PROGRESS.md,
docs/PROJECT_ROADMAP.md. Existing ML model, frontend, backend and prior
phase implementations remain unchanged.
