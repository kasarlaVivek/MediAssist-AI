# Phase 8.2.1 — Brain MRI MedGemma refinement

## Actual Phase 8.2 baseline
Reported user run BRATS_038: same frozen Phase 8.1 checkpoint and source,
2 axial indices (77,83), FLAIR and T2w, 8 observations and 16 generation
requests. All 16 returned, 4 exact valid votes and 12 rejected; 0 accepted
proposals, 0 consensus abstentions, 8 unresolved. Generation 75.448 s,
peak allocated 5528.6 MiB, no token cap failures. Review template has no
decisions. Exact rejected text not retained. Report SHA-256:
2c87688889d929bc133a9f6a5197f6befb95a2f5e3dc216216c50f628942ec72.

## Changes
- New separate image-conditioned finite-choice decoder on the same pinned
  MedGemma model, with actual image pixel inputs, tokenizer round-trip checks,
  finite token prefix trie, explicit EOS validation, and A/B/U choices.
  No arbitrary answer extraction, substitute responses or synthetic fallback.
- Reversed affirmative/negative mappings retained. U is a permitted choice.
  Two matching non-U votes create a pending proposal, matching U votes abstain,
  conflicting votes remain unresolved. One retry only for each failed or
  malformed call, not to override conflicting or uncertain results.
- Per-attempt status, token termination and timing; rejected output hash/length
  where available, no arbitrary generated clinical text stored. Format-only
  performance does not imply factuality. Restricted decoding can force a
  categorical answer even when the model is unsure; consensus is not confidence.
- Frozen source, same rendered slices and identical question set. Baseline
  provenance, question identity and rendered PNG hashes compared. A difference
  in PNG bytes prevents claiming an exact byte-matched replay. No retraining
  or manipulation of Phase 8.1 test data.
- Review remains explicit and original results preserved. No clinical
  validation. Phase 8.2 files and breast inference are still supported.
- Format gate: every required vote valid, a nonempty review queue, exact
  rendered PNG byte match. These are engineering milestones only; disagreements,
  abstentions and false observations are reported, not hidden. Human review
  of all proposals is necessary before integration and this single case does
  not establish clinical generalization. Independent, authorized image-level
  review benchmark remains future work.

## Colab
Create MyDrive/MediAssist_AI/phase8_2_1 and upload the project ZIP.
Retain phase8_1/Task01_BrainTumour.tar and previous accepted run including
manifest.json, run-01/best.pt, evaluation/evaluation.json and
inference/result.json. Retain phase8_2/results/<timestamp>/vlm_observations.json.
Open the new notebook, select GPU, enable HF_TOKEN secret after accepting
the model terms, and run cells in order. RUN and BASELINE can be explicitly
set if the notebook cannot select a unique exact hash match. It needs only
the same sample and previous outputs; no model retraining or new data.

Outputs: new vlm_observations.json, review_template.json, the same four
unmarked PNG images. Copy the result directory back locally into
artifacts/reports/phase8_2_1/<timestamp>. Review decisions using the existing
phase8.2 review-summary CLI (see Phase 8.2 guide). Do not edit the output
report or PNGs.

Windows: merge source updates without overwriting .env, .venv, data,
artifacts, or storage. Run:
```powershell
.\.venv\Scripts\python.exe -m unittest ml.tests.test_phase821 -v
```
GPU decoding is not verified in the local CPU test environment. Run the
notebook to verify real model behavior.

## Reduced final-year delivery scope
Recommended delivery boundary: breast histopathology classification and
brain glioma whole annotated region MRI segmentation only. Breast Grad-CAM
and both modality-specific VLM observations are distinct from segmentation.
Do not introduce lung CT, skin dermoscopy, colorectal histopathology or
breast mammography adapters in this delivery. Preserve existing disabled
placeholders until the dashboard integration phase, then remove or clearly
label them as out of scope. Neurological symptom vocabulary and evidence
remain separate from breast rules; no probability fusion or patient diagnosis.
Once MRI observations are reviewed, proceed to Phase 8.5, Phase 9, and
Phase 10 without requiring extra cancer modalities.
