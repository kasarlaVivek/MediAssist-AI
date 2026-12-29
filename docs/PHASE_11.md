# Phase 11 | College research studio

## Start the application

For an in-person presentation double-click Start-Offline-Demo.cmd. Use
**Open on this computer** in the control window. The normal address is
http://127.0.0.1:8000. This launcher needs the installed environment, staged
release, trained checkpoints and MediAssist-Uploadables on this PC. It does
not need an internet connection for inference. External reference links need
internet access. Only run one launcher at a time.

Start-College-Demo.cmd also tries to share the same app through Cloudflare.
Use the public address only after the control panel enables it. The temporary
address changes, and DNS registration can fail. Local startup remains usable.
End the demo from the control window. Neither launcher provides permanent hosting.

## Presentation walkthrough

1. Choose **Explore sample cases** for temporary access. For persistence,
   expand **Keep my history across visits**. Create a private profile off
   projector and save the generated key privately. Anyone with the key can
   reach that profile. No email, password reset or recovery service is provided.
2. Start with **Analyze breast tissue**. Read the model score and examine
   Grad-CAM. The map shows relative influence. It does not locate a tumor.
3. Return to **Sample cases**. For image A choose **Include fictional symptoms**.
   Review each candidate against its note, leaving uncertain entries unresolved.
   Confirm simulated review and preview the sources. Run the assessment.
   Compare both reports under **Assessment history**. The case context and
   retrieval outputs remain separate from the image score.
4. Run the 3D MRI. Open the viewer and change planes. The displayed region can
   include edema. Add fictional neurological context and retrieve evidence.
   Changing saved context requires a new retrieval.
5. Choose slice C for the known classifier error. Compare its reference label
   with the model output. Discuss why high scores do not ensure correctness.
6. Use **Print report** and select Save as PDF with A4 paper. Disable browser
   headers and footers if they duplicate the report page numbers. Download
   JSON when a machine-readable record is needed.

## Implementation and acceptance

| Area | Delivered |
| --- | --- |
| 11.1 | Responsive research studio, navigation, mobile gallery and entry screens |
| 11.2 | Shared case selection, analysis, result, history and comparison path |
| 11.3 | Six authenticated image previews, including a slice rendered from the real MRI |
| 11.4 | Model score or region summary, attribution views, known-error explanation |
| 11.5 | Guided seven-decision review with evidence preview and neurological revision guidance |
| 11.6 | Explicit scope refinement. Saved MedGemma observations and proposals are validated imports. Inference for the classifiers and segmenter runs locally. |
| 11.7 | A4 print layout with page numbers, report identity, review warnings and evidence |
| 11.8 | Counts and proportions from SQLite history, same-workflow two-report comparison |
| 11.9 | Optional private-key profiles with isolated persistent SQLite history on the host |
| 11.10 | Offline launcher, public tunnel probes and retries, backend, UI and trained-model checks. Public availability is conditional. |

Profiles use independent directories under storage/results/profiles. The
server uses a digest of the random profile key as the directory name. Up to
50 profiles are supported. Storage is unencrypted and intended only for
fictional examples. Profiles share visitor limits of eight assessment attempts
per session and a 30-minute idle timeout. Signing out removes session access
and preserves saved reports. Temporary visitor sessions are separate.

The SQL dashboard counts available records in the active workspace. It
does not estimate population statistics, diagnostic accuracy or changes
in an individual patient. A workflow filter limits the history table.

## Verification

On Windows, 57 backend tests and 32 frontend tests passed, including
the live operator assessment. Staged sample checks exercised all six model
inputs, previews, MRI planes, review and cleanup. Edge tested guided review,
comparison, four PDF outputs and a 390-pixel viewport. The offline self-test
ran on a separate loopback port and exited cleanly. These checks do not
establish clinical validation. Keep the demo host and API tokens private.

Use deploy/stage.py after changes, then deploy/check.py and
deploy/check_examples.py with the new build directory. The launcher selects
the newest staged serve.py on startup. Rebuilds do not update a running process.

## Phase 11 release checks

- 57 backend tests passed.
- 171 ML tests passed.
- 32 frontend tests passed, including the live API assessment.
- Six sample previews and predictions, three-plane MRI, seven candidate
  decisions and profile re-entry passed on the Windows test installation.
- Edge generated four research PDFs and three demonstration screenshots.
- Local deployment verified. A permanent public service is not provisioned.

## Visual guide and optional review before analysis

Open **Visual guide & glossary** in the sidebar, or choose the information
button next to a sample. Compare a tissue patch, a 2D slice and a 3D volume.
The MRI tab uses the same axial index (87) from the original BRATS_009
volume for T1, T1-CE, T2 and FLAIR. Each preview is scaled independently.
The tumor examples use dataset reference labels. The glossary is searchable.

For either brain workflow, choose **Add symptoms before analysis**. For
operator uploads, first select the file and confirm its research declaration.
Add a fictional symptom and set its presence explicitly. Confirm review,
then choose **Analyze with symptoms** or **Analyze and retrieve evidence**.
The app validates the entries before inference and saves them to the new
report separately afterwards. If that second step fails, reopen the report
and check the context before retrying. No image scores depend on symptoms.
The existing image-only buttons and post-analysis editing remain available.

Both breast examples offer **Include fictional symptoms** with the same
independent simulated history. Only sample A has imported image observations.
The operator intake still accepts a custom fictional history.
