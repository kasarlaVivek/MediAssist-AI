# Phase 5 — Unified research report and bounded text-only MedGemma extraction

## Scope and verified status

Phase 4.4 Windows results were user-confirmed: exact evaluation JSON match, 5
retrieved cards, 25/25 citation integrity; pasted retrieval metadata matched.
Phase 5 connects EfficientNet-B0, crop-aligned Grad-CAM, imported image-only
MedGemma observations, reviewed clinical history/symptoms and local RAG.
It adds text-only MedGemma extraction using the existing pinned 1.5 4B model
revision, not a new model. [Model card](https://developers.google.com/health-ai-developer-foundations/medgemma/model-card-v1.5).
Text suggestions are extractive, not medical interpretation: the model selects
exact spans of a fictional note; Python applies the existing Phase 4.3 controlled
symptom schema, then a simulated reviewer approves or rejects each candidate.
The system does not infer clinical diagnoses, treatment, test orders or urgency.
No synthetic history is linked as actual patient ground truth to BreaKHis.
No real patient data; authorized research image only.

The CPU parts are implemented and unit/integration tested. Actual private
trained checkpoint inference must be run on your machine, and actual text-only
and image MedGemma generation must be run on Colab GPU. The synthetic
architecture smoke uses random checkpoint/array fixtures, never medical
findings; test doubles do not count as successful LLM inference.
No new local dependencies, model weights, credentials or patient data included.
No APIs/frontend/database changes; Phase 6/7 remain future.

## A. Merge and test Windows source

Copy ml/integration/, ml/tests/test_integration.py, ml/vlm/adapter.py,
examples/phase5/, notebooks/Phase_5_MedGemma.ipynb, this guide and the updated
README, roadmap and progress. Preserve your .venv, dataset and artifacts.
Use project-root PowerShell:

```powershell
.\.venv\Scripts\python.exe -m unittest ml.tests.test_integration -v
```

### Optional CPU baseline before Colab

The following uses your existing authorized sample_01.png and trained Phase 2
checkpoint. Adjust paths if your files have different names. Keep the synthetic
case id matching the original clinical context. If the model file or image is
missing, review the component statuses; do not treat missing image as benign.

```powershell
.\.venv\Scripts\python.exe -m ml.integration.run assess --case-id SYN-DEMO-001 --image phase4_samples/sample_01.png --checkpoint artifacts/models/phase2/run-01/best.pt --draft artifacts/reports/phase4_3/draft.json --review examples/phase4_3/synthetic_review.json --context artifacts/reports/phase4_3/clinical_context.json --output artifacts/reports/phase5/cpu_baseline
Get-Content artifacts/reports/phase5/cpu_baseline/assessment.json -Encoding UTF8
```

This is a meaningful partial report, not a completed MedGemma run. Omit image
and checkpoint for clinical-only evidence; omit draft/review/context for
image-only assessment. An unsupported image modality is rejected; no fallback
classification. Image branch never receives clinical input. Uses exact checkpoint
preprocessing and original classifier class mapping; compared to existing
standalone predictor and same independent image with and without clinical input
in CPU tests. Grad-CAM must match checkpoint hash, prediction and scores within
1e-5 or be withheld. Score threshold is a heuristic, not calibration. When
Grad-CAM or VLM fails, classifier result remains independently available.

## B. Run MedGemma in Colab GPU (both modes)

Open notebooks/Phase_5_MedGemma.ipynb (also supplied separately).
Reuse your previous Google Drive folder and HF_TOKEN secret; accept access
terms if required. Use a T4 or other suitable GPU, not the local Iris Xe.
Upload to Drive with this structure:

```text
MyDrive/MediAssistAI/
├── MediAssist_AI_Phase_5.zip
├── phase4_samples/
│   └── sample_01.png
└── phase5_inputs/
    └── draft.json
```

draft.json is your existing local artifacts/reports/phase4_3/draft.json,
not a real patient's data. Sample image is the same authorized BreaKHis patch
you will later use in the local integration. Change notebook paths if needed.
The notebook installs GPU dependencies without replacing Colab torch,
loads the existing pinned MedGemma 1.5 4B NF4 model once, and runs:

1. Original image only -> vlm.json (image hash, bounded visual observation status).
2. Synthetic draft unresolved notes only -> llm_proposals.json (literal spans,
   source note IDs, offsets, extracted pending candidates, model revision).
3. Six fixed synthetic text-span cases -> llm_evaluation.json
   (per-case status, expected vs returned spans, exact match, micro precision
   and recall, coverage). A failed/empty GPU call is not successful abstention.

Copy the three files from the printed Drive phase5_runs/run-... directory into
local artifacts/reports/phase5/gpu/. If any is unavailable, run the remaining
components independently and report that unavailable result. No fabricated
generation results. The GPU model is not fine-tuned and is not given classifier
scores, RAG context, patient identifiers or medical decision-making instructions.
The Colab image and text prompts are separate single-turn calls.

## C. Simulated reviewer confirmation (new text extraction)

The text extractor targets at most eight notes unsupported by the deterministic
extractor, max four nonoverlapping unique literal spans per note, max 128
generated tokens per request. It accepts only complete SPAN lines or NONE.
A candidate must literally occur in the original note, with exact offsets, and
pass Phase 4.3 grammar. Any format, hallucinated phrase, overlap, unsupported
phrase or token-cap issue rejects the entire note response. No raw rejected text
is stored. It can split a complex clause such as "Breast pain and fatigue" into
two pending candidates if the actual model selects both exact phrases. This is
bounded LLM-assisted extraction, not arbitrary clinical NLP. The LLM may select
a literal phrase out of context, miss negation scope, miss onset or omit a
symptom; automatic acceptance is forbidden. A clinician must inspect the full
note and all proposals. The reviewer is simulated for this prototype.

```powershell
.\.venv\Scripts\python.exe -m ml.integration.run expand --draft artifacts/reports/phase4_3/draft.json --proposals artifacts/reports/phase5/gpu/llm_proposals.json --previous-review examples/phase4_3/synthetic_review.json --output artifacts/reports/phase5/llm_review
Get-Content artifacts/reports/phase5/llm_review/draft.json -Encoding UTF8
Get-Content artifacts/reports/phase5/llm_review/provenance.json -Encoding UTF8
Copy-Item artifacts/reports/phase5/llm_review/review_template.json artifacts/reports/phase5/llm_review/review.json
code artifacts/reports/phase5/llm_review/review.json
```

Inspect the original note plus the newly appended candidate IDs with
provenance.json. Existing review decisions are copied only after binding
verification; new model-selected candidates default to unresolved. Original
complex notes remain in the expanded draft. You must deliberately select
accept/replace/unresolved/discard for all entries, set reviewed_context to
true only after review, and save review.json as UTF-8. For false positives,
choose discard or unresolved, not accept. Use replacement only for a manually
verified typed symptom. Do not automatically accept every LLM span. Keep
unresolved original note if anything is uncertain. If no valid model proposals
emerge, the expanded draft is effectively the original and no LLM suggestions
are approved. Text output is optional, but record missing/refused results.
The integration verifies the original draft, bundle digest, literal spans,
reconstructed expanded draft and completed review. These checks are not
authentication and cannot prove actual model provenance or clinician identity.

## D. Run unified Phase 5 report

```powershell
.\.venv\Scripts\python.exe -m ml.integration.run assess --case-id SYN-DEMO-001 --image phase4_samples/sample_01.png --checkpoint artifacts/models/phase2/run-01/best.pt --vlm artifacts/reports/phase5/gpu/vlm.json --draft artifacts/reports/phase5/llm_review/draft.json --review artifacts/reports/phase5/llm_review/review.json --original-draft artifacts/reports/phase4_3/draft.json --proposals artifacts/reports/phase5/gpu/llm_proposals.json --output artifacts/reports/phase5/unified
Get-Content artifacts/reports/phase5/unified/assessment.json -Encoding UTF8
```

If GPU text proposal is unavailable, use the original Phase 4.3 draft and
review in the assess command and omit --original-draft and --proposals. If
GPU image result is unavailable, omit --vlm. You can use --context with the
original verified clinical_context.json, but must NOT supply the old context
for an expanded LLM draft; the new reviewed context is recomputed. A malformed
or mismatched clinical review branch is withheld, while image analysis remains
independent. An imported VLM bundle must have the exact image bytes hash,
declared modality, size, prompt version, model revision, contract and validated
observation. Digest binding does not prove GPU execution or visual factuality.
No raw rejected model outputs. Output directories must not exist; choose fresh
directory paths for reruns. See gradcam/comparison.png and overlay.png only
when metadata is linked in the assessment.

## Report contract

- research_case_id: synthetic ID; mismatch with reviewed context rejects that
  branch. pairing_status: no_image, no_clinical_context, unlinked_or_unverified
  or incompatible_declared_context; independent findings only.
- image_analysis: input validity and SHA-256, classifier original scores/
  prediction/checkpoint/heuristic uncertainty, Grad-CAM metadata and paths,
  hash-bound optional MedGemma observation or abstention.
- clinical_analysis: recomputed reviewed record, including history, missing,
  unknown and negated symptoms, source and unresolved notes.
- llm_symptom_analysis: explicit provenance from original note span to expanded
  candidate and review action, model metadata and proposal digest; not_requested,
  no_valid_suggestions, reviewed_suggestions or not_verified.
- medical_evidence: Phase 4.4 local retrieval/grounded report, with citation
  registry and scope/age/no-evidence behavior. No external queries at runtime.
- review: clinical concerns, unresolved/conflicting/missing fields, review flags
  and null clinical interpretation. A benign image score never explains or
  removes symptoms; no fused confidence, no alternate patient diagnosis.
- status: independent_branches_available_review_required, image_only_review,
  clinical_only_review or no_assessment_available. Branch statuses convey
  partial or failed components without fabricating values.

## Verification and gate

Workspace: 14/14 new integration unit/integration tests, 71 total ML tests and
5 backend tests, plus pip check. Real EfficientNet-B0 architecture smoke used
a random synthetic checkpoint and artificial RGB array; tested classifier
score equality against standalone inference and clinical-context invariance,
Grad-CAM export and image rejection. VLM and LLM output validation tests use
explicit test doubles, not actual generation. Real clinical-only run using
Phase 4.3 verified synthetic draft/review/context retrieved five cards and
produced clinical_only_review. Notebook code cells compile; actual CUDA run,
trained checkpoint verification, actual LLM benchmark, review and unified
assessment on Windows await user execution. Phase 6 only after explicit
approval and review of those artifacts. Clinical accuracy/clinical NLP
validation, external model evaluation, and broader medical corpus review remain
outstanding.
