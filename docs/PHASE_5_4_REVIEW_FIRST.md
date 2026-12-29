# Phase 5.4 — review-first symptom extraction (CPU only)

## Actual source and replay results

User-uploaded Phase 5.3 GPU reports (MedGemma 1.5 4B IT NF4, Tesla T4)
were structurally validated against the original Phase 4.3 draft and all
benchmark fingerprints. All 88 benchmark GPU calls completed. Phase 5.3
automatic proposals had 18/24 expected spans, 0 false positives, precision
100%, recall 75% across three synthetic extraction sets. Five safety cases
passed, but the automatic exact-match gate failed.

Phase 5.4 reuses the exact stored votes; no new GPU calls, no retraining.
All 24 expected spans are available for explicit review, with 0 incorrect
spans in these developer-authored cases (18 higher-agreement and 6 pending
model review). 22/22 review queues match expected spans; all 8 negative
cases resolved without linked candidates and all 5 safety checks passed.
These are **queue coverage** metrics on previously seen synthetic inputs,
not updated model accuracy, clinician-confirmed symptoms or clinical efficacy.
Source Phase 5.3 metrics and decisions remain unchanged.

## Review policy and provenance

- Context passes and source model includes: higher_agreement, still pending.
- Context passes and paired decision disagrees/uncertain: pending_model_review,
  still pending. Preserve the original exact span and both original votes.
- Ambiguous context, failed generation, unsupported note, excessive/overlapping
  candidates: manual context review. Retain full original note; do not append
  isolated misleading phrases (e.g. shared negation). Review original note
  manually, use replacement only after inspecting source context.
- Explicit context-withheld and model-excluded items remain inspectable,
  but not linked as eligible symptom candidates. Withholding does not establish
  symptom absence. A single note can have multiple dispositions.
- No new candidate is auto-accepted, including higher-agreement. Existing
  original-draft decisions may be carried forward only from a valid supplied
  original review, and the entire new review requires explicit confirmation.
- New v5 review proposal wraps the complete original v4 artifact, preserving
  source hash, model metadata, votes, original note ID/offsets and derived
  queue. Import recomputes the entire queue plus source validation; expanded
  draft/review IDs bind to reproducible prepared data. These hashes are
  integrity checks, not authenticated GPU origin or verified clinician identity.
  Prior v1-v4 artifact imports remain supported.
- Existing Phase 4.3 confirmation and RAG restrictions still apply: only
  explicitly accepted/replaced, present, supported, nonconflicting symptoms
  enter retrieval context; narrow RAG corpus may not map fatigue. No image
  score change, fused disease probability, diagnosis, test, triage or treatment.

## A. Update the existing Windows project

Merge only these source files (preserve .venv, .env, data, checkpoints,
reports, authorized sample images and local work):
- ml/integration/review_first.py (new)
- ml/integration/replay_review.py (new)
- ml/integration/run.py (new review-first command)
- ml/integration/symptoms.py (v5 import, review tiers and provenance)
- ml/tests/test_phase54.py (new)
- docs/PHASE_5_4_REVIEW_FIRST.md, docs/PROJECT_ROADMAP.md,
  PROJECT_PROGRESS.md, README.md

```powershell
.\.venv\Scripts\python.exe -m unittest ml.tests.test_phase54 -v
```

15 Phase 5.4 tests expected.

## B. CPU replay: choose one route

**Option 1**: extract the provided validated Phase 5.4 review package into
the project root. It contains only the six pending-review synthetic result
files under artifacts/reports/phase5_4/llm_review. Do not overwrite existing
reports from different cases. No review.json or approved clinical context
is included.

**Option 2**: regenerate it yourself with your existing Phase 5.3 JSONs.
Use a fresh output directory. The following assumes standard local names
(llm_proposals.json, llm_evaluation.json), original phase4_3/draft.json,
and the original synthetic review example; update paths if different.

```powershell
.\.venv\Scripts\python.exe -m ml.integration.run review-first --draft artifacts/reports/phase4_3/draft.json --proposals artifacts/reports/phase5_3/gpu/llm_proposals.json --evaluation artifacts/reports/phase5_3/gpu/llm_evaluation.json --previous-review examples/phase4_3/synthetic_review.json --output artifacts/reports/phase5_4/llm_review
```

Expected queue gate True for the supplied GPU run. All six files:
review_proposals.json (wrapped source), draft.json, review_template.json,
provenance.json, review_queue.json (inspect original text, votes and tiers),
review_queue_evaluation.json (CPU replay). Leave source Phase 5.3 reports intact.

## C. Explicit simulated review

```powershell
Get-Content artifacts/reports/phase5_4/llm_review/review_queue.json -Encoding UTF8
Get-Content artifacts/reports/phase5_4/llm_review/review_queue_evaluation.json -Encoding UTF8
Get-Content artifacts/reports/phase5_4/llm_review/draft.json -Encoding UTF8
Copy-Item artifacts/reports/phase5_4/llm_review/review_template.json artifacts/reports/phase5_4/llm_review/review.json
code artifacts/reports/phase5_4/llm_review/review.json
```

The verified supplied demo has note-005 Breast pain (higher_agreement),
note-006 fatigue (pending_model_review); both default unresolved.
Inspect original note-004, prior note-001 breast pain and all other existing
entries. Do not count a repeated symptom as independent evidence. Decide
accept/replace/discard/unresolved based on the complete fictional note,
and set reviewed_context to true only after inspection. The prior review
cannot be reused as the new review because the draft changed. Preserve
uncertainty or leave unresolved if appropriate. No real patient records.

## D. Final unified assessment

Reuse the same authorized sample image, existing checkpoint, and hash-bound
Phase 5 image VLM bundle. **Pass the v5 review_proposals.json, not the earlier
v4 source proposal**, to reproduce the new reviewed draft. No GPU needed.

```powershell
.\.venv\Scripts\python.exe -m ml.integration.run assess --case-id SYN-DEMO-001 --image phase4_samples/sample_01.png --checkpoint artifacts/models/phase2/run-01/best.pt --vlm artifacts/reports/phase5/gpu/vlm.json --draft artifacts/reports/phase5_4/llm_review/draft.json --review artifacts/reports/phase5_4/llm_review/review.json --original-draft artifacts/reports/phase4_3/draft.json --proposals artifacts/reports/phase5_4/llm_review/review_proposals.json --output artifacts/reports/phase5_4/unified
Get-Content artifacts/reports/phase5_4/unified/assessment.json -Encoding UTF8
```

Use a fresh output directory (or change output path on reruns). Inspect
status independent_branches_available_review_required, the same Epoch 3
experimental image scores, image hash-bound VLM observations, Grad-CAM,
clinical reviewed status, review-tier/action provenance and RAG evidence.
Missing branches are explicit. A benign patch cannot exclude cancer.

## Validation limits

Actual source reports were replayed on CPU. In-memory simulated review tests
using the actual imported draft confirmed review rejection before explicit
review, no fatigue topic while unresolved, and explicit accept permitting
fatigue into reviewed retrieval context (RAG corpus may not map it).
These temporary review actions are test fixtures, not a user review; no
approved review file was saved. The real sample image, model weights and
Phase 5 image VLM bundle are absent from the development workspace, so the
full actual image+clinical unified assessment must be run on Windows.
The Phase 5.4 synthetic queue gate passed; Phase 6 remains gated by the
user's reviewed actual unified assessment.

Workspace regression tests: 15 new Phase 5.4 tests, 126 total ML tests, 5
backend tests, pip check all passed. Verified the actual replay output and
new candidate IDs. No frontend changes; full actual image assessment not
run because user-held sample, checkpoint and VLM bundle are not present.
