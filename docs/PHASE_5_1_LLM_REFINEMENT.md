# Phase 5.1 — MedGemma text-only symptom extraction refinement

## Verified baseline and scope

User-provided Phase 5 artifacts (24 Dec 2026) showed real image inference and
hash-bound MedGemma image observations on Tesla T4, unchanged Epoch 3 classifier
scores (benign 0.9149651527404785, malignant 0.08503492176532745), and Grad-CAM.
The initial unified report rejected a pending clinical review; later reviewed
JSON had the original draft hash and five original candidates. The GPU symptom
proposal for note-004 and all six benchmark requests reached the token cap.
No valid symptom spans. The original 33.33% exact-match metric was inflated by
two failed empty negative outputs. Rescoring the actual uploaded evaluation
with the revised metric gives 0/6 exact matches, 0/6 completed, 0/8 expected
spans, undefined precision, and 0/2 successful negative abstentions.

This update changes only text generation/validation/benchmark/provenance and
related tests/docs. Classifier, Grad-CAM, image generation function, Phase 4.3
review and RAG corpus are unchanged. Same pinned MedGemma 1.5 4B IT NF4 model,
no new weights/model or local dependency. Real GPU evaluation remains
pending; synthetic tests do NOT establish medical accuracy or successful GPU
generation. No patient data, diagnosis, urgency, test or treatment advice.
Never upload real clinical records.

## Refined generation

- First attempt: concise exact-span prompt, 128 new token cap, greedy generation,
  mild repetition penalty 1.05, END on its own line. Text-only generation has
  explicit EOS IDs (model configuration, tokenizer EOS and recognized Gemma
  end-of-turn token). A custom stopping criterion checks only newly generated
  tokens for the END line; parser rejects incomplete/malformed output.
- At most one retry, 256 token cap, on eligible output failure (not model/
  runtime unavailable). If there are bounded literal candidates, enumerate
  maximal unique Phase 4.3 parseable spans (up to 8, max 4 selected), and ask
  MedGemma to choose numbered IDs or NONE. A prefix token trie restricts retry
  decoding to valid response sequences followed by END. Tokenizer round-trip
  and cap checks fail closed. The model chooses between options; no automatic
  fallback extraction. If no candidates or the list exceeds the bound,
  use a shorter literal retry instead, not a forced NONE response.
- Literal inputs must match original note exactly, be uniquely located,
  nonoverlapping and parse into the same controlled schema. Reject a shorter
  span contained in a longer supported unique span when the latter is available
  in the bounded set (e.g., stripping No from No fever). This is not a general
  negation/experiencer or clinical-meaning detector. The reviewer must inspect
  the entire note; selected spans may omit context or be about another person.
- A complete NONE + END response is a model abstention. Token-cap failures,
  format rejections and missing markers are not abstention. No rejected raw
  output stored. Each attempt logs method, cap, validation, returned model
  indicator, generated token count, termination reason, latency and peak
  allocated GPU memory. Preserve original model revision and note/offset binding.
- New proposal schema phase5.1-llm-spans-v2; legacy Phase 5 bundles still import
  for historical comparison. Expanded draft and every new candidate remain
  pending simulated review. No model-generated item is allowed into RAG before
  explicit review.

## A. Update local files and run tests

Copy the listed new/updated files into your existing project root, preserving
the venv, checkpoint, data, Phase 4.3 draft/review and original Phase 5 reports.

```powershell
.\.venv\Scripts\python.exe -m unittest ml.tests.test_phase51 -v
```

Expected 13 tests pass.

New: ml/vlm/text_constraints.py, ml/integration/text_refinement.py,
ml/tests/test_phase51.py, notebooks/Phase_5_1_MedGemma.ipynb, this guide.
Updated: ml/vlm/adapter.py, ml/integration/symptoms.py, ml/integration/evaluate.py,
ml/tests/test_integration.py, README.md, PROJECT_PROGRESS.md, docs/PROJECT_ROADMAP.md.

## B. Colab GPU text-only rerun

Reuse the existing Drive folder, accepted model access and HF_TOKEN secret.
No need to upload images again or rerun image-mode MedGemma.

```text
MyDrive/MediAssistAI/
├── MediAssist_AI_Phase_5_1.zip
└── phase5_inputs/
    └── draft.json
```

draft.json must be the original local artifacts/reports/phase4_3/draft.json
(not the expanded draft, review or clinical_context.json).
Open Phase_5_1_MedGemma.ipynb, select T4 GPU, run all cells.
Setup prints FOUND/MISSING for both paths. The output folder is printed
under phase5_1_runs/run-... . Copy llm_proposals.json and llm_evaluation.json
from that folder into local artifacts/reports/phase5_1/gpu/.
Keep existing artifacts/reports/phase5/gpu/vlm.json. That original image
artifact can be reused only for the same sample image bytes; hash check
remains active.

## C. Evaluate actual GPU results before approving review

The same six developer-authored synthetic cases and expected spans are used.
Report completion rate separately from returned model calls, exact-match all
cases counts failed responses as incorrect (including negative cases), exact
match among completed outputs, micro precision/recall, successful negative
abstentions, failed negatives, false proposals, retry count and recovered
outputs, per-case attempts/termination. The synthetic_exact_match_gate_passed
flag requires 6/6 completed and exact matches. This is a functional development
target, not a clinical threshold; assess actual model results and limitations.
Additionally inspect note-004 (Breast pain and fatigue) for both correct literal
spans and provenance, and manually review all candidates. If either generation
or review fails, preserve the unresolved note and share results before Phase 6.
Do not claim successful clinical extraction or full integration from fixture
tests. Phase 4.4 RAG excludes unsupported general symptom topics like fatigue
but retains them for professional review.

## D. Expand and review the new proposal bundle (Windows)

Only after checking GPU results:

```powershell
.\.venv\Scripts\python.exe -m ml.integration.run expand --draft artifacts/reports/phase4_3/draft.json --proposals artifacts/reports/phase5_1/gpu/llm_proposals.json --previous-review examples/phase4_3/synthetic_review.json --output artifacts/reports/phase5_1/llm_review
Get-Content artifacts/reports/phase5_1/llm_review/draft.json -Encoding UTF8
Get-Content artifacts/reports/phase5_1/llm_review/provenance.json -Encoding UTF8
Copy-Item artifacts/reports/phase5_1/llm_review/review_template.json artifacts/reports/phase5_1/llm_review/review.json
code artifacts/reports/phase5_1/llm_review/review.json
```

Inspect original note, offsets, new candidate IDs and every decision. A valid
two-span extraction would append note-005 and note-006 (order by offset), but
the actual model outcome may differ. New entries default to unresolved. Select
accept/replace/unresolved/discard after simulated review, and set the JSON
boolean reviewed_context to true only after inspection. Do not overwrite
the earlier review or reuse its old digest. Original complex note remains;
leave unresolved if anything is uncertain.

## E. Run unified assessment (reuse the original GPU image output)

```powershell
.\.venv\Scripts\python.exe -m ml.integration.run assess --case-id SYN-DEMO-001 --image phase4_samples/sample_01.png --checkpoint artifacts/models/phase2/run-01/best.pt --vlm artifacts/reports/phase5/gpu/vlm.json --draft artifacts/reports/phase5_1/llm_review/draft.json --review artifacts/reports/phase5_1/llm_review/review.json --original-draft artifacts/reports/phase4_3/draft.json --proposals artifacts/reports/phase5_1/gpu/llm_proposals.json --output artifacts/reports/phase5_1/unified
Get-Content artifacts/reports/phase5_1/unified/assessment.json -Encoding UTF8
```

Expected if both branches are valid: independent_branches_available_review_required,
unchanged experimental classifier scores, LLM provenance with explicitly
reviewed new spans (if successfully generated), medical evidence partial/
available, unlinked synthetic history noted. Image-only report is not full
integration. Missing clinical context or unverified model selection does not
change classifier scores. Use fresh output directories for reruns.

## Workspace verification

13 new Phase 5.1 tests, 84 total ML tests and 5 backend tests passed, pip
check passed, notebook code cells compile. Verified historical uploaded
Phase 5 proposal binding and rescored uploaded benchmark. Test doubles
exercise bounded recovery, negation/timing preservation, response trie,
invalid selection, token cap, review gate, legacy import and failed negative
metrics. Actual model/tokenizer/GPU execution is not run in the CPU workspace.
Phase 6 requires user verification of actual GPU benchmark and final unified
report. Clinical validation is still future work.

API reference for implementation: [Transformers stopping criteria](https://huggingface.co/docs/transformers/v4.57.1/en/internal/generation_utils).
