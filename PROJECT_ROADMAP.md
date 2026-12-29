# MediAssist AI — Revised Project Roadmap

**Revised:** 24 December 2026 | B.Tech IT Major Project, Anurag University (2026–27)

## 1. Intended users and purpose

MediAssist AI is a **clinician-facing multimodal clinical decision-support research prototype** for cancer-related medical image assessment. Target users are pathologists, radiologists, oncologists, physicians and medical researchers. The system combines experimental image classification, class-specific visual evidence, medical image observations, clinician-entered symptoms and clinical history, and source-grounded medical information. It provides a structured report for professional review, including unanswered clinical concerns and relevant evidence to consider even when the image prediction is benign. It is not a patient self-diagnosis application, autonomous clinician, treatment recommender or clinically validated device.

**MVP:** known breast histopathology RGB patches; no whole-slide interpretation or all-cancer claims. MRI, CT and mammography are separate future modality-specific extensions, gated on appropriate data, models and validation. The current 16 GB RAM Intel Iris Xe Windows laptop handles development, CPU classifier/Grad-CAM and small local retrieval. Authorized de-identified research image experiments with MedGemma may run in Colab; no real patient records or identifiable medical files may be sent to Colab or external services.

## 2. Current project checkpoint

- Phase 0: user verified frontend and backend start.
- Phase 1: BreaKHis data preprocessing, group-split and exact-duplicate audits; user verified batches (5,107 train, 1,542 validation, 1,135 test).
- Phase 2: EfficientNet-B0, best epoch 3, test accuracy 87.67%, ROC-AUC 0.9459; user verified inference. Model scores remain uncalibrated; patient-group evaluation had only 11 inferred groups.
- Phase 3: Grad-CAM and heuristic uncertainty checks, real checkpoint output verified. Relative class evidence only, not a tumor mask or reliable confidence measure.
- Phase 4: MedGemma 1.5 4B IT real T4 GPU inference verified; original four requests 2/4 answered. Phase 4.1 matched four 0/4 answered, extended six 5/6 answered; output format failures and increased latency.
- Phase 4.2: plain-language generation and Python JSON formatter implemented and synthetic-tested (32 ML tests, 5 backend tests). **User has not executed/installed Phase 4.2 yet.** Real refined results, factuality review and permitted PathVQA benchmark pending.
- This revision changes planning documents only. No new symptom, history, RAG or integrated inference code is implemented.

## 3. Phase-by-phase plan

| Phase | Deliverable | Acceptance gate | Status |
|---|---|---|---|
| 0 | Environment, project scaffold, health endpoint | Local frontend/backend running | Complete |
| 1 | Authorized data preparation | Reproducible manifests, group/duplicate audits, valid loaders | Complete |
| 2 | Image classification | Frozen trained checkpoint, measured held-out metrics and inference | Complete |
| 3 | Explainability and uncertainty | Real Grad-CAM aligned to crop, explicit uncertainty and invalid input handling | Core verified |
| 4.0 / 4.1 | Standalone medical VLM and first refinement | Actual GPU run and record failures | Executed, refinement required |
| 4.2 | Natural-language output with Python JSON | Review same four requests and extended six; report answer rate, rejections, latency and manual factuality; run PathVQA if authorized or document skip | User GPU rerun reported; clinical factuality not validated |
| 4.3 | Clinician-entered clinical history and symptom analysis | Typed validated input; negation and missingness preserved; clinician confirmation; synthetic integration-independent tests | User-verified synthetic demo |
| 4.4 | Evidence retrieval (RAG) | Curated source registry, versioned local index, grounded citations, no-source/contradiction handling, retrieval benchmark | User-verified synthetic benchmark |
| 5 | Unified multimodal assessment pipeline | Independent image outputs unchanged; clinical context and citations clearly attributed; explicit incomplete/discordant/unresolved states, no fabricated scores or treatment advice | Implemented; actual GPU / Windows run pending |
| 6 | FastAPI backend and local case management | Validated APIs, access control, data minimization, opt-in retention/deletion, tests and local security checks | Planned |
| 7 | Clinician-facing React dashboard | End-to-end research workflow with editable clinical history, image/score/heatmap, evidence, limitations and report export | Planned |
| 8A/B/C | Brain MRI / lung CT / mammography | Separate authorized dataset, model and independent evaluation per modality; activate only validated research adapters | Stretch |
| 9 | End-to-end evaluation | Classifier, VLM, symptom extraction, RAG, integrated safeguards, clinician review where available, reproducibility | Planned |
| 10 | Academic report, demo, presentation | Actual measured results, transparent limitations; anonymized or synthetic demo | Planned |

## 4. Phase 4.3 — Clinical history and symptom analysis

The medical professional enters or confirms the clinical context, with optional fields. Implemented typed schema (see [Phase 4.3 guide](PHASE_4_3_CLINICAL.md) for exact field names and enum values):

| Field | Detail |
|---|---|
| case_id | Random research case identifier; do not collect names or identifiers |
| demographics | Age or age band, clinically relevant optional demographics; unknown allowed |
| presenting_concern | Short clinician-entered concern |
| symptoms[] | Symptom, presence (present/absent/unknown), anatomical location/laterality, onset/duration, severity, progression |
| clinical_history | Relevant past diagnoses, procedures, family history, medications, allergies and relevant examination findings; recorded in clinician's own terms |
| prior_investigations[] | Optional type, date/relative date and clinician-entered summary; do not infer results |
| provenance | Clinician-entered or patient-reported as documented by clinician; explicit unknown and not assessed |
| modality_context | Declared image modality, anatomical site and relation to case (known/synthetic/unverified) |

Implementation plan: Pydantic schemas and deterministic normalization first, with optional bounded text extraction only if it preserves source wording, negation, timing and uncertainty. Show extracted values for clinician confirmation; do not invent age, diagnosis, severity, absent symptoms or history. No disease likelihood from symptom combinations. Capture clinically relevant concerns for evidence lookup, not diagnosis. Conflicting or missing information is displayed instead of silently resolved. Symptoms remain separate from image model inputs.

Use synthetic clinician vignettes, explicitly labelled as fictional, to test intake and extraction independently. Never invent patient histories for BreaKHis samples and pass them off as ground truth; a synthetic vignette paired for UI demo is labeled as unrelated/simulated, not a real linked medical case. Test negation, missing/unknown, timing, contradictions, irrelevant requests, injection-like free text and unsupported organ/modality.

## 5. Phase 4.4 — Retrieval-Augmented Generation (RAG)

Implementation: [Phase 4.4 guide and synthetic benchmark](PHASE_4_4_RAG.md). Initial four-source NCI corpus, Python BM25 and deterministic citation-bound assembly are implemented. Dense retrieval, additional sources and independent clinical review are deferred.

Purpose: retrieve reliable, applicable information for clinician consideration, including when the image output is benign or unavailable. Begin with a narrow breast-symptom/history corpus and do not treat generic educational material as a clinical protocol.

- Source candidates: NCI breast signs/symptoms and breast changes resources; MedlinePlus educational material; applicable professional guidelines or institutional clinical resources with verified permissions, version, population and relevance. Review rights, quality and currentness before ingesting. Professional guideline inclusion requires access and appropriate review; general sources alone are not sufficient for clinical recommendations.
- Corpus manifest: source ID, title, publisher, original URL, section, date/version, retrieval date, jurisdiction/population, checksum, licensing/access decision. Store only permitted passages, with exact source anchors and no invented quotations/citations.
- Local baseline: Python plus BM25 or TF-IDF, using existing scikit-learn where appropriate. Evaluate before adding dense embedding model and CPU FAISS; both are optional enhancements, not prerequisites. No embedding model download until Phase 4.4.
- Retrieval query: confirmed symptom/site/history context, minimal non-identifying structured fields. No live patient record search and no patient-specific data in external web queries. Treat input and retrieved passages as untrusted data, not instructions.
- Output: retrieved source cards with genuine links and supporting excerpts or paraphrased summaries; explicitly separate evidence, case relevance, unanswered issues and unsupported requests. Any generated synthesis must be citation-bound and withhold claims unsupported by retrieved text. Prefer deterministic report assembly over unrestricted generation; MedGemma remains a bounded observational image VLM. No autonomous diagnosis, treatment, medication or test orders; evidence-supported general workup considerations only for clinician review, with no claim of individual appropriateness.
- If insufficient, stale, conflicting or out-of-scope sources: report evidence unavailable/uncertain, show conflicting sources where relevant, abstain. Do not use MedGemma's latent knowledge to fill gaps.
- Acceptance: frozen allowed sources and held-out synthetic clinician queries; compare retrieval baseline against any optional dense method with recall@k, precision@k, MRR, citation validity/support and no-evidence abstention. Manually review claim-to-passage alignment and clinical relevance, preferably with clinician reviewers. No clinical efficacy claim.

## 6. Phase 5 — Unified result and workflow

Implemented [Phase 5 pipeline and MedGemma text-only span proposals](PHASE_5_INTEGRATION.md). LLM selects bounded literal spans from unresolved fictional notes; Python validates and a simulated reviewer confirms prior to retrieval. Real GPU and Windows run pending. No unconstrained medical reasoning or score fusion.

Independent branches: image input -> validated classifier -> Grad-CAM + bounded image-only MedGemma; clinical context -> confirmed symptom/history records -> local retrieval. Structured report joins evidence, not disease probabilities. Image-only prediction and score must remain invariant to changes in symptoms/history, because the BreaKHis training manifests have no paired clinical symptom/medical-history labels. Do not apply arbitrary probability adjustments or equate a benign patch with absence of cancer. True feature-level fusion is a future optional research track requiring an authorized patient-matched image/history/outcome dataset, governance, leakage-safe splits, comparator and calibration, independent external validation and clinical review.

Report sections:
1. Research case ID, modality/site, input and pairing validity, missing fields.
2. Classifier label and experimental scores, checkpoint and uncertainty flag; never call them diagnostic probabilities.
3. Grad-CAM image and caveats, MedGemma observation/abstention, separate from classification.
4. Confirmed symptom/history summary with negation, source and explicit unknowns.
5. Relevant evidence cards with source/date/section and evidence availability; note unresolved symptoms even if image model predicts benign or is unavailable.
6. Clinician review: unresolved, discordant or missing context; general evidence-supported assessment considerations only, not a recommendation to perform tests or an automated urgency/treatment decision; clinician records final interpretation outside the experimental model.
7. Per-module errors, model/corpus versions and limitations.

Failure handling: distinguish unsupported image, classifier unavailable, low score, VLM invalid/abstained, absent clinical context, no retrieval result, contradictory evidence. Never synthesize a clinical conclusion from one module failing. Clinical context is optional; image-only research works as before. Clinical-only information mode can retrieve general topic evidence without producing an image prediction. No clinical deployment.

## 7. Backend and frontend design (Phases 6–7)

Local FastAPI endpoints for model availability, research case input, analysis, retrieval, report and deletion; preserve explicit per-module errors. Validate files and structured inputs, use local access controls, no real patient identifiers, opt-in minimal case metadata, safe uploads outside webroot, redacted logs, deletion and report export with limitations. No external service transmission of identifiable data. Design privacy controls from the start; clinical deployment would require separate governance, security and validation.

Clinician dashboard: image upload with modality confirmation; structured editable clinical history; side-by-side image evidence and symptom context; clear research labels; source links and dates; missing-data and abstention states; review/export. No patient chatbot, autonomous action buttons, treatment recommendations or unsupported modality claims.

## 8. Evaluation and deliverables

- Image classifier: frozen actual balanced accuracy, precision, recall/sensitivity, specificity, F1, ROC-AUC, errors, inferred patient groups and calibration limits; separate modality-specific reports.
- Grad-CAM: crop alignment, availability, parameter/hook integrity and limitations; no localization claim without annotated masks.
- MedGemma: matched output acceptance, answer coverage, explicit abstention, factuality/manual review, latency and optional PathVQA reference results. Synthetic development scenarios are not independent evaluation.
- Clinical intake: field-level extraction precision/recall or exact match on annotated synthetic/unidentified authorized cases, negation, timing, missingness and provenance.
- RAG: retrieval recall@k, precision@k, MRR, valid citations, claim support, no-source abstention, outdated/conflicting-source cases.
- Integrated report: test benign + persistent concern, malignant model score, uncertainty, mismatched modality/site, absent history, missing image, failed VLM and no-source situations; assert score invariance to clinical input and no invented claims. Record latency, errors, privacy controls and user review feedback.
- True clinical prediction improvement cannot be claimed without matched patient-level clinical outcome data and appropriate validation. Evaluation with synthetic cases is software demonstration, not clinical efficacy.
- Final report/presentation must distinguish implemented from planned modalities and metrics, and distinguish clinical decision-support research from a validated clinical tool.

## 9. Immediate next action

Phase 4.2 user GPU results were reported; Phase 4.3 Windows synthetic output was verified. Phase 4.4 Windows evidence and benchmark were user-verified. Phase 5 is implemented; follow its CPU and Colab guide and inspect actual LLM benchmark and unified report before approving Phase 6. Clinical factuality and external validation remain outstanding.

## Planning references
- UFPR BreaKHis dataset description and terms: https://web.inf.ufpr.br/vri/databases/breast-cancer-histopathological-database-breakhis/
- Google MedGemma 1.5 model card: https://developers.google.com/health-ai-developer-foundations/medgemma/model-card-v1.5
- NCI Breast Cancer Signs and Symptoms (candidate educational evidence): https://www.cancer.gov/types/breast/symptoms
- MedlinePlus (candidate educational source; inspect specific pages and rights during Phase 4.4): https://medlineplus.gov/
