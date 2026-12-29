# MediAssist AI — Revised Project Roadmap

**Revised:** 24 December 2026 | B.Tech IT Major Project, Anurag University (2026–27)

## 1. Intended users and purpose

MediAssist AI is a **clinician-facing multimodal clinical decision-support research prototype** for cancer-related medical image assessment. Target users are pathologists, radiologists, oncologists, physicians and medical researchers. The system combines experimental image classification, class-specific visual evidence, medical image observations, clinician-entered symptoms and clinical history, and source-grounded medical information. It provides a structured report for professional review, including unanswered clinical concerns and relevant evidence to consider even when the image prediction is benign. It is not a patient self-diagnosis application, autonomous clinician, treatment recommender or clinically validated device.

**Final-year delivery scope (26 December 2026):** known breast histopathology RGB patches and standardized four-channel brain glioma MRI only. No whole-slide interpretation or all-cancer claims. Lung CT, breast mammography, skin dermoscopy and colorectal histopathology are deferred outside this delivery; MRI is gated on its own evaluation and review. The current 16 GB RAM Intel Iris Xe Windows laptop handles development, CPU classifier/Grad-CAM and small local retrieval. Authorized de-identified research image experiments with MedGemma may run in Colab; no real patient records or identifiable medical files may be sent to Colab or external services.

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
| 5 | Unified multimodal assessment pipeline | Independent image outputs unchanged; clinical context and citations clearly attributed; explicit incomplete/discordant/unresolved states, no fabricated scores or treatment advice | Implemented; image verified, Phase 5.1 text rerun pending |
| 6 | FastAPI backend and local case management | Validated APIs, access control, data minimization, opt-in retention/deletion, tests and local security checks | Planned |
| 7 | Clinician-facing React dashboard | End-to-end research workflow with editable clinical history, image/score/heatmap, evidence, limitations and report export | Planned |
| 8.1 | Brain glioma MRI segmentation | Frozen internal held-out research gate | User-reported pass |
| 8.2 / 8.2.1 | Brain MRI MedGemma visual observations | Actual constrained GPU replay and human review | 8.2 unresolved; 8.2.1 implemented, rerun pending |
| 8.5 | Breast/MRI modality routing and dashboard integration | Strict separate input contracts, checkpoints, reports and regression checks | User-verified local integration |
| 8.6 | Compatible MRI research input generalization | Bounded format validation, frozen model, held-out and unseen evaluation and local demo | User-verified Colab and local integration |
| 9.1 | Neurological context | Typed fictional symptoms/history, confirmation, independent report persistence | User verified |
| 9.2 | Neurological evidence | Separate curated source-linked RAG and context provenance | User verified |
| 9.3 | Unified simplified workflow | Consistent assessment UI, unique report IDs, shared history, independent modality-specific outputs | Implemented; user requested 9.4, full local acceptance unconfirmed |
| 9.4 | Standardized reports and MRI visualization | Clear findings, geometry-based annotation volume, three-plane viewer | User verified |
| 9.5 | Brain tumor classification | Class-labeled dataset audit, train separate classifier and evaluate before integration | Pipeline/UI implemented; real Colab training and acceptance pending |
| 10 | End-to-end evaluation, academic report and demo | Actual measured results, regression tests, transparent limitations, clinician review where available | Planned |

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

Phase 5.1 follows the real Phase 5 token-cap failures. [Refinement guide](PHASE_5_1_LLM_REFINEMENT.md): bounded terminal-line generation, one constrained-selection or literal retry, corrected failure/abstention metrics, review gate. Actual GPU rerun and unified assessment pending; Phase 6 remains gated.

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

Phase 4.2 user GPU results were reported; Phase 4.3 Windows synthetic output was verified. Phase 4.4 Windows evidence and benchmark were user-verified. Phase 5 image branch was user-verified; text extraction failed 6/6 synthetic requests and the demo due to token cap. Phase 5.1 actual GPU output recovered completion but missed two spans (75% recall, 5/6 exact). Phase 5.2 actual GPU benchmark recovered 100% recall but introduced four false positives across both data sets. Actual Phase 5.3 stopped false positives but reduced recall to 75% across the three sets. Phase 5.4 CPU replay passed the review queue development gate using the stored GPU outputs (24/24 expected candidates, 0 incorrect queue entries). No new GPU generation, no clinical accuracy claim. Actual Windows Phase 5.4 unified report was supplied and reconstructed successfully for the clinical/RAG branches; image outputs and hashes match the earlier reported values. Phase 6 local API is implemented; follow the Phase 6 guide for the real trained-image Windows API smoke test before Phase 7. Clinical factuality and external validation remain outstanding.

## Planning references
- UFPR BreaKHis dataset description and terms: https://web.inf.ufpr.br/vri/databases/breast-cancer-histopathological-database-breakhis/
- Google MedGemma 1.5 model card: https://developers.google.com/health-ai-developer-foundations/medgemma/model-card-v1.5
- NCI Breast Cancer Signs and Symptoms (candidate educational evidence): https://www.cancer.gov/types/breast/symptoms
- MedlinePlus (candidate educational source; inspect specific pages and rights during Phase 4.4): https://medlineplus.gov/

### Phase 7 implementation and multi-cancer extension

Phase 6 user result passed the research integration milestone. The Phase 7
React dashboard is implemented, pending the user's real local smoke run.
Breast histopathology and clinical-context-only are enabled; brain MRI,
lung CT, skin dermoscopy and colorectal histopathology are planned disabled
modalities. Phase 8 will verify dataset licenses/labels, splits and train
separate task-specific models. Phase 9 extends symptom vocabularies and
reviewed evidence corpus; Phase 10 integrates and evaluates expanded tasks.
None of these planned modalities is currently analyzed by the breast model.

### Phase 8.1 — Brain MRI
Phase 7 research integration verified by user JSON and printed dashboard.
Phase 8.1 uses MSD Task01 BrainTumour (BraTS 2016/2017) rather than larger raw
BraTS 2021. MRI task is binary voxel segmentation of the complete annotated
region including edema, not benign/malignant classification. Implemented
offline code + Colab notebook; actual GPU training and held-out evaluation
pending. Phase 8.5 will introduce separate modality-aware API contracts and
visualization only after model-specific acceptance, not route MRI through
breast classification. See PHASE_8_1_BRAIN_MRI.md.

### Phase 8.2 — MRI VLM research adapter

Add bounded independent visual observations on source MRI slices, with explicit abstention and manual factuality review. Backend routing remains Phase 8.5; neurological clinical/RAG expansion remains Phase 9.

### Phase 8.2.1 — Reduced-scope delivery

See [Phase 8.2.1](PHASE_8_2_1_MRI_VLM_REFINEMENT.md). The actual Phase 8.2 GPU run returned 16/16 requests but just 4 valid votes and 0 reviewable proposals. Refined constrained image decoding is implemented. Plan phases 8.5, 9 and 10 for just breast histopathology and brain MRI; do not train further cancer-domain models for this delivery. Existing disabled placeholders are preserved for now.

### Phase 8.2.2 — Hybrid MRI audit

[Phase 8.2.2](PHASE_8_2_2_MRI_HYBRID.md): compare frozen VLM observations with measurable display-pixel proxies; flag conflicts and keep uncertain observations review-required. CPU-only; retain breast and brain scope.

### Phase 8.5 — Multimodal routing

[Phase 8.5](PHASE_8_5_MULTIMODAL_INTEGRATION.md) implements separate breast and MRI routes and report histories. User verified Windows inference, export, history and breast regression. No additional cancer domains or neurological context/RAG until Phase 9.

### Phase 8.6 — Compatible MRI research input

[Phase 8.6 guide](PHASE_8_6_MRI_GENERALIZATION.md). Retain exact approved mode, add bounded compatible research mode, separate provenance and unseen same-source evaluation. User Colab evaluation completed, 8/8, mean Dice 0.7736, research gate passed; User verified Windows compatible-input workflow and regression tests.

### Phase 9.1 — Neurological context
[Phase 9.1 guide](PHASE_9_1_NEUROLOGICAL_CONTEXT.md). Typed adult fictional symptoms and history, explicit simulated review, summary, revision-checked persistence independent of MRI. User verified Phase 9.1. Phase 9.2 user verified; Phase 9.3 shared workflow implemented.

### Phase 9.2 — Neurological evidence
[Phase 9.2 guide](PHASE_9_2_NEUROLOGICAL_RAG.md). Pinned neurological source corpus, deterministic BM25 retrieval, separate revision-bound evidence sidecar, source citations and abstention. User verified Windows checks.

### Phase 9.3 — Unified workflow and report management
[Phase 9.3 guide](PHASE_9_3_UNIFIED_WORKFLOW.md). Shared history, stable UUID-derived report identity and simplified actions, print styling. Local verification pending.

### Phase 9.4 — Standardized reports and MRI visualization
[Phase 9.4 guide](PHASE_9_4_STANDARDIZED_REPORTS.md). Separate geometry-based annotation volume, three-plane viewer, exact-source attachment without new model run. User requested subsequent separate brain tumor classification; dataset selection and classification training are deferred.

### Phase 9.5 — Brain tumor classification
[Phase 9.5 guide](PHASE_9_5_BRAIN_TUMOR_CLASSIFICATION.md). Three known-tumor types from original Cheng T1-CE dataset, patient-disjoint training, held-out evaluation and gate, independent local CPU slice classifier and Grad-CAM. Real run pending.

### Phase 10 — Final research integration (reduced scope)
Complete independent classifier context and RAG, common report/history
navigation and evidence status, model evaluation context, artifact checks,
regression testing and a conflict-safe consolidated source release from 9.4.
No new cancer variants or shared diagnostic score. Model-backed Windows
acceptance and print verification are the final user-run milestone, not
clinical validation. See PHASE_10_FINAL_INTEGRATION.md.
