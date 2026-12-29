# Architecture and implementation roadmap

## Logical system

```mermaid
flowchart TD
    UI["React / Vite / Tailwind"] --> API["FastAPI routers and validated schemas"]
    API --> VALIDATE["Input validation and modality routing"]
    VALIDATE --> PIPE["Analysis orchestration"]
    PIPE --> CLF["EfficientNet-B0 classifier"]
    PIPE --> CAM["Grad-CAM"]
    CLF --> CAM
    PIPE --> VLM["MedGemma 1.5 4B inference adapter"]
    CLF --> RESULT["Structured research results / explicit failures"]
    CAM --> RESULT
    VLM --> RESULT
    RESULT --> API
    API --> DB["Local SQLite history (opt-in)"]
    TRAIN["Google Colab training / evaluation"] --> ART["Versioned weights + metadata + evaluation"]
    ART --> CLF
    DATA["Authorized BreaKHis data"] --> TRAIN
```

The Phase 0 UI/API health foundation, Phase 1 dataset preparation/DataLoader, and Phase 2 classifier training/evaluation/inference code exist. Phase 2 real GPU training, evaluation and Windows inference are user-confirmed. Phase 3 real checkpoint explanation and comparison summary are user-confirmed. Phase 4 standalone MedGemma implementation is synthetic-tested; genuinely gated GPU inference is pending. Full analysis and storage remain future implementation.

## Module contracts (planned)

- **Data:** immutable raw data; manifest records sample ID, path relative to data root, patient ID, class, subtype, magnification, split and content hash. Seed and version recorded. Keep all files for a patient together; detect duplicates across patients and splits before training.
- **Classifier:** expected RGB patch input, model-defined 224x224 preprocessing and ImageNet normalization for transfer learning; preserve the original image. Output class map, experimental prediction and score, checkpoint ID and preprocessing version. Scores are not calibrated probabilities unless validated separately. Patient-level evaluation and uncertainty thresholds will use appropriate held-out data.
- **Grad-CAM:** output explanation heatmap overlay and target class; never represent as tumor boundaries or segmentation.
- **VLM:** independent image and question inputs, model ID and generated observation, limitations/abstention. Do not overwrite classifier output. Reject unsupported requests; do not provide treatment or clinical advice. Keep single-turn questions by default because MedGemma has not been optimized for multi-turn use.
- **Orchestration:** reject unsupported modalities and invalid files; return per-module success/unavailable/error instead of substitute output; no invented metrics.
- **Persistence:** SQLite holds minimal research run metadata with explicit deletion. No identifiable patient data. Store uploads outside webroot, enforce type/size limits and use safe generated names; make retention opt-in. Phase 0 has no database or upload endpoints.
- **Future modalities:** separate models and preprocessing for NIfTI brain MRI, DICOM lung CT, and mammography; no reuse of the histopathology classifier for non-histopathology input.

## Technology and dependency strategy

| Module | Selected stack | When installed |
|---|---|---|
| UI | React 19, Vite 7, Tailwind 4 | Phase 0 |
| API | FastAPI, Uvicorn, Pydantic settings, httpx (test) | Phase 0 |
| Data / images | NumPy, Pandas, Pillow, OpenCV, scikit-learn | Phase 1 |
| ML | PyTorch, Torchvision, EfficientNet-B0 | Phase 1/2 (matched versions; CPU locally or compatible CUDA for Colab) |
| Visualizations | Matplotlib, Seaborn | Phase 1/2 |
| Explanations | Grad-CAM implemented with PyTorch hooks or evaluated library | Phase 3 |
| Medical VLM | Transformers, Accelerate; optional compatible quantization backend, MedGemma 1.5 4B | Phase 4 |
| Persistence | Python sqlite3 | Phase 6 |
| Medical volumes | pydicom, NiBabel, modality-specific tools | Phase 8 |

Phase 1 adds data packages and a matched CPU PyTorch/Torchvision pair in separate requirements/setup instructions. Future VLM and modality-specific dependencies remain deferred. Freeze exact versions once their phase is tested. Use the PyTorch installer selector for the actual OS and CUDA support; do not install arbitrary mismatched CUDA versions.

## Compute plan

These are planning estimates, not guaranteed vendor minimum specifications.

| Resource | Local development | GPU research workload |
|---|---|---|
| CPU | 4 logical cores or better | Colab host adequate for routine preprocessing |
| RAM | 8 GB practical baseline, 16 GB recommended | 16 GB or more preferred for data work |
| GPU | Not needed for UI/API; CPU EfficientNet inference possible | Aim for 8–16 GB VRAM for EfficientNet training with adjusted batch size; aim for 16 GB for 4B VLM inference, quantize or adjust context if required |
| Storage | 10 GB free for development; 30 GB or more for MVP data and checkpoint/cache planning | Save authorized data/checkpoints to permitted storage; extra modalities may need much more |
| Runtime | Windows/VS Code | Google Colab for training and initial VLM benchmarking |

MedGemma memory depends on precision, context length, image inputs, framework overhead and KV cache; weights alone are not a complete runtime estimate. A 4B model at 16-bit precision is roughly 8 GB by simple parameter-size estimate, before runtime overhead. Do not promise GPU access: free Colab availability, runtime and hardware vary. If no local GPU, run experiments in Colab and later evaluate a dedicated remote inference adapter or CPU/quantized alternative. A Colab session is not a permanent public API host.

Workspace measured during Phase 0: Linux, Python 3.12.16, Node 24.24.0, npm 11.21.3, Git 2.56.1, 9 logical CPUs, 9.7 GiB RAM, about 19 GiB free workspace storage, no accessible NVIDIA CLI. These are NOT the user's laptop specifications.

## Dataset / model registry (planning only)

| Asset | Official source | Planned use |
|---|---|---|
| BreaKHis | https://web.inf.ufpr.br/vri/databases/breast-cancer-histopathological-database-breakhis/ | MVP patient-level benign vs malignant classification |
| EfficientNet-B0 | https://docs.pytorch.org/vision/stable/models/efficientnet.html | ImageNet transfer learning, phase 2 |
| MedGemma 1.5 4B IT | https://huggingface.co/google/medgemma-1.5-4b-it | Medical observations and single-image VQA, phase 4 |
| BraTS 2021 | https://www.cancerimagingarchive.net/analysis-result/rsna-asnr-miccai-brats-2021/ | Brain MRI, phase 8A |
| LIDC-IDRI | https://www.cancerimagingarchive.net/collection/lidc-idri/ | Lung nodule analysis, phase 8B |
| CBIS-DDSM | https://www.cancerimagingarchive.net/collection/cbis-ddsm/ | Mammography lesion analysis, phase 8C |

BreaKHis official page gives conflicting total counts (9,109 in the opening text; 7,909 in its table). Verify archive inventory by patient, class and magnification in Phase 1. It specifies non-commercial research with citation: Spanhol et al., IEEE TBME 63(7), 1455–1462 (2016). Do not redistribute the dataset without verifying permission. MedGemma is gated; review and accept the Health AI Developer Foundations terms in your own account before access. Later datasets will need their own terms verification. No assets accessed or downloaded in Phase 0; see the Phase 1 guide and progress for actual BreaKHis verification.

## Phase gates

| Phase | Deliverable / must pass before next |
|---|---|
| 0 | Local Git baseline, documented scope, backend health and frontend build/tests |
| 1 | Authorized BreaKHis data inventory, reproducible preprocessing, DataLoader batch, no patient overlap/duplicate leakage |
| 2 | EfficientNet-B0 checkpoint, tested inference and measured untouched-test metrics; baseline if feasible |
| 3 | Verified Grad-CAM overlays, uncertainty and invalid input handling |
| 4 | MedGemma gated access, tested adapter, uncertainty-aware descriptions and VQA; reference evaluation plan |
| 5 | Unified pipeline; explicit module failure states |
| 6 | APIs, input checks, SQLite history, logging, integration tests |
| 7 | Connected dashboard and verified histopathology MVP |
| 8A/B/C | Independent MRI, CT, mammogram implementations only after MVP gate; demonstrate measured modality-specific results |
| 9 | Actual benchmarks, patient/test split audit, model comparisons, VLM factual consistency, latency, robustness |
| 10 | Academic documentation, diagrams, presentation, screenshots, demo and viva |

Future APIs (not implemented): GET /api/models, POST /api/upload, POST /api/analyze, POST /api/describe, POST /api/vqa, GET /api/history, GET /api/metrics, DELETE /api/history/{id}. Phase 0 provides GET /api/health and FastAPI /docs.

## References checked for planning

- Vite requirements: https://vite.dev/guide/
- Tailwind/Vite setup: https://tailwindcss.com/docs/installation/using-vite
- PyTorch installation: https://pytorch.org/get-started/locally/
- Colab availability: https://research.google.com/colaboratory/faq.html
- Google Health AI Developer Foundations FAQ: https://developers.google.com/health-ai-developer-foundations/faqs
- Dataset and model pages above; additional modality links are planned sources supplied in the brief and will be verified individually during their phases.
