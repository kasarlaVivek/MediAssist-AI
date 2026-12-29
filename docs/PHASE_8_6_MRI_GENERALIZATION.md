# Phase 8.6 — Compatible MRI ingestion and unseen-data evaluation

Phase 8.5 local regression checks were reported passed. The earlier Phase 9
draft is intentionally excluded from this update. Breast and existing MRI
reports/model/storage remain unchanged; no model training or new cancer types.

## Two research input modes
- Original approved held-out sample: exact Phase 8.5 file allowlist, identical
  preprocessing and CPU U-Net, historical hybrid attaches only for the exact
  previous source.
- Other compatible research MRI: explicit data declaration; one original or
  prepared de-identified, skull-stripped, co-registered four-sequence
  NIfTI-1 .nii.gz, declared FLAIR / T1w / T1gd / T2w in that order.
  Compatible mode accepts files beyond the original hash allowlist, rejects
  known exact compressed or canonical decoded matches to all frozen train,
  validation and test splits (use original approved mode for eligible test
  files). Exact-hash exclusion does NOT prove independent patient identity.
  No real patient data, DICOM, single slice/sequence, unregistered inputs,
  automatic sequence identification, or multi-file packing in this phase.

## Technical checks
Raw streaming upload cap 128 MiB; bounded single gzip member decompression
to a temporary file <=256 MiB; strict NIfTI-1 header/dimensions/datatype,
no extensions or unexplained trailing bytes; expected payload length. Need
scalar four-channel 4D volume, canonical shape 64–320 x 64–320 x 32–256,
<=64M values, finite nonsingular spatial transforms, consistent qform/sform
when both are declared, near-axis-aligned orthogonal ~1 mm grid (0.8–1.25 mm,
explicit mm declaration when units missing), nonconstant finite channels
with plausible nonzero background fractions (1–90%) and bounded intensity.
These are conservative engineering checks, not clinical image quality
validation; identity, anatomy, skull stripping, channel semantics,
registration and de-identification remain operator declarations.
Fixed CPU model and preprocessing, no resampling to register new sequences.
Input/decompressed data deleted on completion or validation failure; report
records original compressed and decoded hashes and validation metadata,
no patient identifiers, original image or input filename. Mask/preview
remain protected; historical VLM data never transferred to unseen cases.
Existing frozen checkpoint and evaluation gate remain required for both modes.

## Actual benchmark
Run Phase_8_6_Unseen_MRI_Evaluation.ipynb in Colab. Upload the Phase 8.6
incremental ZIP to MyDrive/MediAssist_AI/phase8_6; existing Phase 8.1 archive,
source ZIP, checkpoint and manifest remain in phase8_1. The notebook checks
the originals, uses the original Phase 8.1 code plus just the new ML files,
and selects eight fixed labeled cases outside all 60 original selected IDs
(seed 86). Exact compressed and decoded hash exclusion; no substitutions,
no threshold tuning; case failures reported. Uses actual frozen checkpoint
(no training) and binary reference region (including edema). Reports Dice,
IoU, foreground precision/recall, specificity, empty masks and per-case
metrics. Gate: all eight successful, mean/median Dice >=0.60, mean foreground
recall >=0.50, zero empty predictions. Engineering target, not clinical
threshold. First preselected case copied for local demo if successful,
not chosen by score. Same source MSD dataset: this is additional unseen
evaluation, NOT independent external dataset validation. External
generalization and patient independence remain unverified.

## Local instructions
Apply the source-only patch against verified Phase 8.5. No new Python or
Node dependencies. Run backend and ML tests, frontend test/build. Restart
existing servers using the same token. Keep previous reports. In Brain MRI
select Original approved held-out sample and retest BRATS_038.nii.gz.
Once Colab has completed, download the one preselected BRATS_*.nii.gz
from phase8_6/results/<timestamp>/, choose Other compatible research MRI,
confirm authorization and format declaration, enter SYN-MRI-086, then run.
Expect format checks passed / unvalidated input, local overlay and mask,
historical VLM unavailable, report export and independent history. If a case
fails, share evaluation.json and error; do not weaken checks or change cohort.
Breast regression remains separate. Phase 9 will unify UI and add structured
neurological context and RAG after Phase 8.6 is locally verified.


## Actual Colab result (user-provided, 26 Dec 2026)
The first run stopped due to a mistakenly pinned BreaKHis archive hash.
The correction cell checked frozen MRI metadata and each of the 60
image/mask pairs before pinning the actual MRI archive hash. The subsequent
user-supplied evaluation reports all eight completed, zero failed,
zero empty predictions and research gate passed. Evaluation file SHA-256:
d688a4849a416c5b35f1c517414af1da1bc65255d5cd71b0c51dcd5cd059965e
.
MRI archive SHA-256: d423911308d2ae5396d9c6bf4fad2b68cfde2dd09044269da9c0d639c22753c4.
Mean Dice 0.773627 (vs prior 9-case internal 0.883035), median 0.867873,
minimum 0.381902; mean IoU 0.666631, foreground recall 0.846690,
precision 0.734855, specificity 0.994858. Two examples below Dice 0.60:
BRATS_018 (0.381902), BRATS_438 (0.540577). Results show variability and
same-source generalization only; no clinical validation or external
validation. No tuning on these cases. Use preselected BRATS_009.nii.gz
for the local compatible-mode demo, input SHA-256:
189665efe3f823c35c7ae221667cd045a4fa08eaf02f7a415f2c26d47aa3682d.
Actual Windows verification still pending.
