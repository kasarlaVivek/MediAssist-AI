# Phase 4.2 — Natural-language MedGemma and Python-structured output

## Motivation and actual prior results
The Phase 4.1 experiment made JSON compliance and latency worse on the original four requests. The model itself ran successfully on the Tesla T4 with NF4; the output gate withheld generated responses.

| Evaluation | Requests | Accepted/answered | Mean generation time per request |
|---|---:|---:|---:|
| Original Phase 4 | 4 | 2 (50%) | 10.141 s |
| Phase 4.1, same four | 4 | 0 (0%) | 51.312 s |
| Phase 4.1, extended VQA | 6 | 5 (83.33%) | 53.827 s |

Phase 4.1 recorded 12 invalid JSON failures, one placeholder failure and one restricted-content failure across 19 generation attempts. The raw rejected text was not retained, so medical correctness cannot be evaluated. The policy question was rejected with zero model calls. These are contract-acceptance results, not medical accuracy.

## Redesigned pipeline
1. Submit the existing authorized RGB patch and a short, observation-only natural-language prompt. The model does not receive labels, classifier scores, or Grad-CAM.
2. Generate one or two sentences for a description (96 tokens), color names for color VQA (32 tokens), or a short answer to another allowed question (48 tokens). Separate PathVQA yes/no-only benchmark uses 12 tokens.
3. Screen the complete response, including normalization of Unicode compatibility characters, restricted medical inference, unsafe encoding/markup, placeholder/prompt echo, empty answers, truncation, excessive text length and missing color names for color VQA. This is a limited heuristic, not a comprehensive safety or factuality system. No arbitrary JSON-fragment extraction or invented content.
4. Construct the same outer JSON fields in Python: status, observations or answer, limitations, source, and diagnostics. A description is one whole validated string in the observations array, rather than artificially splitting claims. Limitations are application-generated and explicitly labeled. Explicit unknown responses are valid abstentions, not answered. The output may still hallucinate; use visual review.
5. At most one fresh short-prompt retry for selected presentation/empty/length failures; never retry restricted or unsafe encoded text, accepted output or valid abstention. If the token cap is reached without an EOS, withhold the possibly truncated output. No rejected raw output is stored.
6. Record per-attempt cap, generated tokens, truncation flag, reason, time, GPU memory. Keep the exact original MedGemma commit, quantization and greedy decoding. Reduced token caps may improve latency but may also cause truncation; actual changes must be measured.

## Run from the previous Phase 4.1 setup
1. Update the project source files listed in the changelog. No existing model checkpoints, data, manifests, Grad-CAM files, local environment or backend/frontend changes are required.
2. Upload MediAssist_AI_Phase_4_2.zip into private Drive MyDrive/MediAssistAI/. Keep sample_01.png and sample_02.png in the existing phase4_samples folder; do not replace them for the matched rerun.
3. Open Phase_4_2_MedGemma.ipynb in a fresh Colab GPU runtime. Reuse your existing gated access and HF_TOKEN in Colab Secrets (enable access for this notebook). Execute cells sequentially.
4. The notebook repeats the four baseline requests, tests the policy refusal, and runs the same six additional VQA questions by default. Optional new authorized validation patches sample_03.png to sample_06.png may be uploaded; their results are reported separately from the original six so the comparison remains interpretable.
5. For the still-pending benchmark, review the PathVQA dataset and image permissions, then set RUN_PATHVQA = True if authorized. It runs 30 test-split yes/no questions. It is a research convenience subset, possible pretraining overlap is unknown, and it is not breast-specific or clinical validation.
6. Find results in MyDrive/MediAssistAI/phase4_2_runs/run-<timestamp>/. Share refinement_summary.json, extended_summary.json, four baseline output JSONs and unsupported_question.json; include pathvqa/metrics.json if run. Complete observation_review.csv by comparing against input images; share no tokens or private images.

## Phase gate
Aim for usable answers or valid evidence-based abstentions on the four matched requests and investigate any remaining failures, especially the two original rejections. Compare answer rate separately from accepted abstention rate, retry count and latency. Do not claim success at actual model generation based on unit tests. The same two images have been used in prompt development, so this is not independent evaluation. Review factuality and benchmark results if permitted, or document the reason for skipping. Phase 5 requires explicit approval after review.
