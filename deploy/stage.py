"""Stage only required application files in a fresh private deployment directory."""
from pathlib import Path
import shutil
import subprocess
import os
import tempfile

root = Path(__file__).resolve().parents[1]
release = root / "railway-release"
release.mkdir(exist_ok=True)
dest = Path(tempfile.mkdtemp(prefix="build-", dir=release))

def copy(name, target=None):
    src = root / name
    dst = dest / (target or name)
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dst)

for pattern in ("backend/app/**/*.py", "ml/**/*.py", "config/*.json",
                "artifacts/reports/phase8_2_2/20261226_082749_038894/*.json",
                "artifacts/reports/phase8_2_2/20261226_082749_038894/*.png"):
    for src in root.glob(pattern):
        rel = src.relative_to(root)
        if "tests" not in rel.parts:
            copy(rel)
for path in (
    "requirements-lock.txt", "requirements-phase1.txt", "requirements-phase8_1.txt",
    "scripts/phase10_preflight.py", "examples/phase4_4/corpus.json", "examples/phase9_2/corpus.json",
    "artifacts/models/phase2/run-01/best.pt", "artifacts/models/phase8_1/run-01/best.pt",
    "data/manifests/brain-mri-v1/manifest.json", "artifacts/reports/phase8_1/evaluation/evaluation.json",
):
    copy(path)
for name in ("best.pt", "bundle.json", "evaluation.json", "manifest.json"):
    copy("artifacts/models/phase9_5/bundle/" + name)
copy("frontend/src/syntheticCase.json")
copy("frontend/src/guidance.json")
note_model="artifacts/models/note_assistant/qwen2.5-0.5b-instruct-q4_k_m.gguf"
if (root / note_model).is_file():
    copy(note_model)
for name in ("serve.py", "Dockerfile"):
    copy("deploy/" + name, name)
with tempfile.TemporaryDirectory() as tmp:
    subprocess.run([shutil.which("npm.cmd" if os.name == "nt" else "npm"),
                    "run", "build", "--", "--outDir", tmp],
                   cwd=root / "frontend", env={**os.environ, "VITE_HOSTED":"true"}, check=True)
    for file in Path(tmp).rglob("*"):
        if file.is_file() and file.suffix in {".js", ".css", ".html"}:
            copy(file, Path("ui") / file.relative_to(tmp))
print(dest)
