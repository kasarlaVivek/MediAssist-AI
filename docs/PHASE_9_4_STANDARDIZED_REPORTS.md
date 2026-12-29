# Phase 9.4 — Standardized model findings and MRI visualization

The breast classifier and brain MRI segmentation report have a consistent
experimental model-finding presentation. Brain MRI displays a prominent
predicted annotation result, estimated annotation volume if measurable,
image review, clinical context and medical evidence. Voxel count, canonical
index, dimensions, grid fraction and physical-unit provenance are available
in Advanced segmentation details and the printed report. No invented cancer
probability, malignancy, tumor class, stage or grade. The predicted mask
includes edema and is not a clinically validated tumor boundary.

## Physical volume
Volume (cm³) = count of binary mask foreground voxels × absolute determinant
of the spatial 3×3 NIfTI affine in mm³ / 1000. The mask must be valid, binary,
bounded, canonical and consistent with the original report's shape/count.
The calculation is only displayed if the units are confirmed in a NIfTI
header or explicitly declared on a prior compatible-input software check
with matching stored grid spacing. Unknown units are withheld, not silently
assumed. Reported grid fraction is of the entire array including background,
not brain involvement. No clinical assessment, calibration or new training.

For existing BRATS_009 compatible assessment, if the affine determinant is
1 mm³, 222,605 voxels correspond to 222.605 cm³. Use the actual report value,
not this conditional illustration.

## Interactive viewer
New MRI assessments may retain a bounded, normalized 8-bit canonical FLAIR
cache derived from the authorized input, not the original NIfTI. The cache is
bound by the original input hash, base report digest, mask hash, shape and
internal integrity metadata. The original input is not retained; the
existing mask and fixed preview remain. Only compatible synthetic/authorized
research inputs are accepted. Cache is covered by existing quota and is
deleted with the report. If unavailable or invalid, view the existing mask
and fixed preview; image cache integrity checks are not a clinical guarantee.

- GET /api/v1/mri/assessments/{id}/visualization/{plane}/{index}
  authenticates and returns PNG for axial, coronal or sagittal canonical
  array index, never an arbitrary path or clinical coordinate. The image
  is an 8-bit visual preview, not a calibrated physical ruler.
- Older reports provide mask-only slice navigation without needing the
  original MRI. To enable FLAIR overlays for all planes, choose Explore MRI
  slices, attach the exact original unchanged .nii.gz and explicitly
  confirm authorized synthetic research use. The POST visualization-source
  route checks the saved compressed input SHA, canonical dimensions, and
  affine alignment against the stored mask before atomically storing only
  the reduced display cache. It does not use the model or require a
  checkpoint. Context, evidence, report ID, segmentation and base report
  bytes remain unchanged. Equivalent recompressed input is not accepted.
- If the mask is missing or invalid, interactive visualization and physical
  volume are withheld. Actual MRI scans and cache must not contain real
  patient records. No new dependencies or Google Drive training artifacts.

## Windows verification
Install incremental update over Phase 9.3. If Phase 9.3 wasn't installed,
install it first. Stop both servers before applying.
```powershell
.\.venv\Scripts\python.exe -m unittest discover -s backend/tests -v
.\.venv\Scripts\python.exe -m unittest discover -s ml/tests -q
cd frontend
npm test
npm run build
```
Restart servers with existing token; open shared Assessment history and
select existing BRATS_009. Verify same report ID, region estimate, context
and sourced evidence. Check estimated volume and units source. Expand
Advanced segmentation details and verify old 222,605 / axial 87 / 240 × 240
× 155 values for the corresponding saved report. Click Explore MRI slices,
change axial indices and coronal/sagittal planes. Initially legacy reports
show mask-only. Attach the exact unchanged BRATS_009.nii.gz used for this
assessment; check full FLAIR/overlay/mask. No inference, no new report ID.
Attempt a different authorized file: it must be rejected. Reopen and confirm
viewer, context/evidence and ID persist. Export JSON and print PDF; print
uses fixed preview, retains technical details and suppresses navigation
controls. Recheck breast report. Optional new authorized MRI inference
should retain viewer automatically if quota permits. A4 print rendering
requires Windows inspection (development Chromium unavailable).

## Next requested enhancement — separate brain tumor classification
The user wants brain tumor classification after Phase 9.4. Treat this as a
separate phase: audit genuinely class-labeled datasets and intended MRI input,
define limited supported classes, patient-level splits, training, calibration
and external/held-out validation, abstention and a separate classifier output.
Do not train on inferred segmentation labels or claim benign/malignant
scores from this binary annotation model. Keep existing MRI segmentation
and breast models unchanged. Classifier work has not started in Phase 9.4.
