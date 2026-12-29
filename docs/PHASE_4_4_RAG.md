# Phase 4.4 — Local evidence retrieval and citation-bound assembly

## Scope

MediAssist AI is a research prototype for medical professionals. This is a small,
offline breast-health educational RAG baseline, not a clinical guideline engine,
diagnosis, risk estimator, test-ordering system or treatment recommender. No real
patient information. The existing classifier, Grad-CAM and MedGemma are unchanged.
Phase 4.3 Windows synthetic execution was user-confirmed; Phase 4.4 Linux workspace
verification is complete. Windows verification is pending.

The roadmap allows BM25/TF-IDF before dense indexing. BM25 is implemented in Python
with no new dependencies or GPU. The generation step is deterministic assembly of
source-checked paraphrases with citations, not a free-form language model. FAISS,
Sentence Transformers and MedGemma evidence synthesis are NOT implemented;
evaluate a larger corpus and a meaningful retrieval/grounding dataset before
considering them. This design deliberately avoids sending clinical data to any
external service or asking a VLM to produce unsupported medical assertions.

## Source registry and corpus

Frozen version: nci-breast-2026-12-24-v1. Four NCI educational pages, 14
source-checked paraphrased passages, 11 supported topics. The source check used
public page sections on 2026-12-24. NCI permits reuse of most text with attribution
(see [Reuse of NCI Information](https://www.cancer.gov/policies/copyright-reuse)).
Only original paraphrases, no logos, graphics or copied third-party assets.
The corpus is adapted from the National Cancer Institute, with no endorsement implied.

| Source ID | Original page | Published/updated |
|---|---|---|
| NCI-SYM | [Breast Cancer Signs and Symptoms](https://www.cancer.gov/types/breast/symptoms) | Posted 2025-12-02 |
| NCI-BEN | [Benign and Precancerous Breast Lumps and Conditions](https://www.cancer.gov/types/breast/causes-risk-factors/benign-breast-lumps) | Updated 2025-12-02 |
| NCI-DX | [How Breast Cancer Is Diagnosed](https://www.cancer.gov/types/breast/diagnosis) | Posted 2025-12-02 |
| NCI-RISK | [Breast Cancer Causes and Risk Factors](https://www.cancer.gov/types/breast/causes-risk-factors) | Date unavailable in retrieved page |

U.S. general educational material, not India-specific care guidance or a
professional guideline. MedlinePlus, WHO and clinical guidelines are deferred,
not represented as corpus sources. No independent clinician review. The manifest
contains source titles, URL, exact human-readable section locators (not URL
fragments), scope, publication/retrieval date, reuse decision and source-passage
hashes. Original web-page byte hashes are not claimed: hashes cover this local
curated snapshot of paraphrases. A pinned canonical JSON corpus checksum is
verified at runtime. Any edit requires a new reviewed release (including updated
checksum, benchmark and version). No arbitrary document or URL ingestion.
A 365-day window from source retrieval is a conservative project policy;
expired or future-dated sources are withheld. The program does not check live
source changes. Review actual source pages before expanding or using the corpus.

## Windows instructions (project root)

Merge the new directories and files; preserve the existing .venv, datasets,
artifacts and Phase 4.3 outputs. The same Python environment is sufficient.
If the Phase 4.3 draft or reviewed context is missing, reproduce both using
docs/PHASE_4_3_CLINICAL.md before retrieval.

```powershell
.\.venv\Scripts\python.exe -m unittest ml.tests.test_rag -v
.\.venv\Scripts\python.exe -m ml.rag.run build --output artifacts/reports/phase4_4/index.json
.\.venv\Scripts\python.exe -m ml.rag.run retrieve --context artifacts/reports/phase4_3/clinical_context.json --draft artifacts/reports/phase4_3/draft.json --review examples/phase4_3/synthetic_review.json --index artifacts/reports/phase4_4/index.json --output artifacts/reports/phase4_4/evidence.json
.\.venv\Scripts\python.exe -m ml.rag.run evaluate --index artifacts/reports/phase4_4/index.json --output artifacts/reports/phase4_4/evaluation.json
Get-Content artifacts/reports/phase4_4/evidence.json
Get-Content artifacts/reports/phase4_4/evaluation.json
```

All output paths refuse overwrite; use new filenames for reruns. Optional --k 1–5
sets the number of hits per topic (default 3). The review must be the exact review
used for that draft, not the sample if using a different fictional case. The
review/draft/context are recomputed and matched via canonical digest before
retrieval. Hash binding is consistency, not authentication. Index integrity is
verified against a fresh reconstruction of the pinned corpus. No real PHI; the
synthetic schema is not a de-identification tool.

## Retrieval and assembly

BM25 (k1=1.5, b=0.75), with a positive lexical-score cutoff, stable ID tie-break
and deterministic normalization, scores only headings and paraphrases. Curated
topic labels are an eligibility filter, not ranking tokens. This means no
general free-text search: controlled topic mappings are part of scope, not a
learned semantic model. Site-incompatible terms, fever/fatigue/weight loss
(outside the corpus), unknown/absent/unresolved/conflicting symptoms, and
unconfirmed or unmapped history do not generate medical claims. Unknown and
missing context is counted separately. No case identifier or free text is sent
to retrieval or external services.

Index output identifies the algorithm, corpus checksum, document lengths,
term counts and document frequencies. Evidence JSON has per-topic status,
ranked passage IDs and BM25 scores, deduplicated evidence cards, title, source
URL, section, dates, jurisdiction, content type, paraphrase checksum, and
citation-bound report statements copied exactly from the approved paraphrases.
A source marked disputed is withheld for review, with its source reference
shown; this is explicit catalog policy, not automatic detection of contradictory
claims in medical prose. Source age is checked using the computer's date at
retrieval. No source or scope match means evidence_unavailable, without invented
fallback. Partial evidence and unresolved context mean partial_evidence.

The Phase 4.3 synthetic example retrieves 5 unique passages:
- breast_pain: SYM-01, BEN-01, BEN-02
- prior_breast_biopsy: DX-02, DX-01

It returns partial_evidence because uncertainty and an unresolved note remain.
No cause is assigned to the fictional symptoms. A previously benign image
prediction is neither used nor overridden. Phase 5 will join independently.

## Actual verified synthetic evaluation

The frozen developer-authored set contains 20 synthetic clinician inputs (11
positive controlled-topic queries and 9 no-evidence cases including absent,
unknown, general symptoms, complex note, contradictory note and injection-like
text). Relevance IDs were assigned manually before running the benchmark. The
set tests the designed scope and is NOT independent clinical data, nor proof of
generalization. Compare conventional ungated BM25 against topic-gated BM25 using
the same corpus/query vocabulary, top 3 and fixed snapshot date (2026-12-24).

| Metric | Ungated BM25 | Topic-gated BM25 |
|---|---:|---:|
| Recall@3 | 90.91% | 95.45% |
| Precision@3 | 63.64% | 66.67% |
| Precision among returned hits (macro) | 63.64% | 90.91% |
| MRR@3 | 1.00 | 1.00 |
| No-evidence abstention | 9/9 | 9/9 |

Precision@3 treats unfilled slots as nonrelevant; precision among returned
hits gives equal weight to positive queries; recall/MRR over positives only.
Top-k can limit recall when >3 passages are labeled relevant. The report's
citation metadata/statement integrity check passed 25/25; this checks exact
paraphrase reuse and ID/URL/section/hash agreement, not source accuracy,
independent clinical support or diagnostic performance. The small corpus and
hand-labeled setup favor the controlled topic gate; do not generalize these
metrics. The no-evidence set includes three explicit unsupported symptoms and
six cases excluded by Phase 4.3; no claim of unrestricted out-of-distribution
or prompt injection robustness.

14 new RAG unit/integration tests, 57 total ML tests, 5 backend tests and pip
check passed in the workspace. The benchmark itself is reproducible at a fixed
date; actual retrieval observes staleness. Independent clinician review of
claim-to-source alignment and corpus applicability, stronger held-out
retrieval evaluation with a larger corpus, and clinical validation remain
outstanding. Existing Phase 4.2 factuality/PathVQA evaluation also outstanding.

## New files

- ml/rag/ (corpus validation, retrieval, report assembly, benchmark and CLI)
- ml/tests/test_rag.py
- examples/phase4_4/corpus.json, evaluation_cases.json
- docs/PHASE_4_4_RAG.md

Updated README.md, PROJECT_PROGRESS.md and docs/PROJECT_ROADMAP.md. No trained
weights, runtime output, patient data, API credentials or dependencies shipped.
Phase 5 awaits user verification and approval.
