# Run in the project root after preparing the official dataset.
$ErrorActionPreference = "Stop"
$python = ".\.venv\Scripts\python.exe"
& $python -m unittest discover -s ml/tests -v
if ($LASTEXITCODE -ne 0) { throw "Phase 1 unit tests failed" }
& $python -m ml.data.check_loaders
if ($LASTEXITCODE -ne 0) { throw "BreaKHis loader verification failed" }
& $python -m unittest discover -s backend/tests -v
if ($LASTEXITCODE -ne 0) { throw "Phase 0 regression tests failed" }
