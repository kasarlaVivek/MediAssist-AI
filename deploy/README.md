# Public research demo

The public page offers five services. Visitors can use the browser-only symptom
guide or start a sample visit when the sample folder is configured. Each visit
has separate report storage. Keep the operator token private. It grants upload
and deletion privileges in the operator workspace. Use fictional data only.

## Present the Windows demo

Run Start-College-Demo.cmd once and keep its control window and the computer
online. Share only the verified URL displayed there. The current status is also
recorded in artifacts/reports/college-demo-status.txt. A restart can change the
URL. Stop the launcher after the presentation. Start-Offline-Demo.cmd provides
the local fallback at http://127.0.0.1:8000 without public access.

## Local suggestions for fictional breast notes

Choose **Image + symptoms**, then **Choose symptoms or type notes** on a breast sample. Select a symptom or add one fictional note per symptom. Confirm the case is fictional and choose **Review symptoms**. Check the original notes, set a decision for each entry, then confirm the review. The symptom assessment on the homepage keeps its answers in the browser. The combined assessment sends fictional notes to the demo host and saves the reviewed case with the report.

The packaged demo uses a local Qwen2.5 0.5B Instruct CPU model for selected notes that the basic parser leaves unresolved. The model proposes a topic only. Presence starts as unknown. Matching saved image observations and suggestions for the original demo are checked automatically. Advanced imports are optional. If the runtime is unavailable, the review form still opens for manual decisions.

The current Windows environment already has the optional runtime. To reproduce it on another Windows x64 demo host after installing the main environment, run the following before staging the release.

    .\.venv\Scripts\python.exe -m pip install --only-binary=:all: diskcache==5.6.4
    .\.venv\Scripts\python.exe -m pip install --no-deps --only-binary=:all: --index-url https://abetlen.github.io/llama-cpp-python/whl/cpu llama-cpp-python==0.3.18
    .\.venv\Scripts\python.exe scripts/setup_note_model.py

The installer checks a pinned SHA-256 digest before promoting the downloaded model. The model comes from [Qwen on Hugging Face](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF). The staging script includes the verified weights when present. Other hosts need a compatible llama-cpp-python build to enable inference.

## Prepare from the project root on Windows

Run these commands after installing frontend dependencies and the project Python environment.

    .\.venv\Scripts\python.exe deploy/stage.py
    .\.venv\Scripts\python.exe deploy/check.py railway-release/<build-directory>
    .\.venv\Scripts\python.exe deploy/check_frontend.py railway-release/<build-directory>

The frontend check starts the staged API on a temporary loopback port, exercises
the live contract with synthetic fixtures and removes its temporary storage.
Run the suites sequentially on the demo computer to reduce timeout failures.

Replace the placeholder with the directory printed by stage.py. Each build uses
a new private directory. Deploy only that directory. It includes trained weights,
model manifests and the research corpus. Never publish the build as a public repo.
Keep MediAssist-Uploadables and its ZIP on the operator's computer.

## Hosting

Use one Linux CPU container, one replica and the staged Dockerfile. Configure
PHASE6_API_TOKEN as a secret in the hosting service. Use a password manager to
generate a random 48-character alphanumeric token. Never set a VITE token.
The app reads PORT at startup. Use /api/health for the health check.
Serve the UI and API on the same HTTPS domain. Terminate TLS at the host.
The web process runs as researcher. Default storage is ephemeral and can disappear
on redeploy. For persistent demo history mount writable storage at /app/storage/results
and verify permissions for that user. Export any reports you want to keep.
Check host memory, upload limits and request timeouts with the MRI demo.
Use hosting access controls and request limits before sharing the URL widely.

## Verify the live site

Once the Windows launcher confirms the public URL, run the following from the
project root to test the page, health endpoint, guest inference and revocation.

    .\.venv\Scripts\python.exe deploy/check_public_demo.py

Open the public HTTPS address and confirm the service menu loads. Check /api/health
and confirm /api/v1/models returns 401 without authorization. Sign in privately,
run the four upload folders in order, export reports, then lock the workspace.
Do not share the operator token in a link, message, slide or screenshot.

## Visitor mode for the college demo

Start Start-College-Demo.cmd. The launcher points DEMO_SAMPLES_DIR at the
MediAssist-Uploadables folder on this PC. Leave the folder names and files
unchanged. The guests only need a browser and the current demo URL.

Choose Explore sample cases, pick one of the two breast examples, the 3D
MRI or one of the three individual brain slices, then choose Analyze.
Inference runs on the host. Breast A includes the previously generated
image observations. Visitor sessions do not import a pre-approved clinical
review. The glioma slice intentionally demonstrates a real classifier error.
The sample gallery explains why a photograph cannot substitute for a 3D scan.

The browser receives an opaque temporary key automatically. No account
or shared operator credential is required. Each visit uses separate temporary
SQLite stores. Visitors can explore their own reports, edit fictional neurological
context, retrieve evidence and export reports. Operator uploads and visitor
samples use separate access rules. Keep the operator token private.

Use End visit to revoke the key and clean up temporary data. Refreshing loses
the in-memory key. Inactive keys expire after 30 minutes and abandoned directories
are reclaimed on the next session creation or normal process exit. Limits are
16 sessions and 8 sample requests per session, including failed attempts.
Only one inference runs at a time. Share the temporary URL with your audience
during the presentation and stop the demo afterwards. These limits do not
provide public production abuse protection. Do not enter real patient data.

Visitor mode is off on an ordinary backend unless DEMO_SAMPLES_DIR is configured.
To verify an updated build locally, run the following from the project root.

    .\.venv\Scripts\python.exe deploy/check_examples.py railway-release/<build-directory>
