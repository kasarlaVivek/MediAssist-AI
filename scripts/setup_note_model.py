"""Fetch the pinned Qwen CPU model for local, synthetic note suggestions."""
import hashlib
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx

MODEL = "qwen2.5-0.5b-instruct-q4_k_m.gguf"
DIGEST = "74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db"
DEST = Path(__file__).resolve().parents[1] / "artifacts/models/note_assistant" / MODEL


def install():
    DEST.parent.mkdir(parents=True, exist_ok=True)
    if DEST.exists():
        with DEST.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() == DIGEST:
                return
        raise RuntimeError("Unexpected existing model. Inspect before installing.")
    tmp = DEST.with_suffix(".chunks")
    digest = hashlib.sha256()
    url = "https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/" + MODEL
    total = 491400032
    block = 8 * 1024**2
    with httpx.Client(timeout=90, follow_redirects=True) as client:
        def chunk(start):
            end = min(start + block, total) - 1
            for attempt in range(4):
                try:
                    r = client.get(url+"?download=true", headers={"Range": f"bytes={start}-{end}"})
                    if (r.status_code == 206 and r.headers.get("Content-Range") == f"bytes {start}-{end}/{total}"
                            and len(r.content) == end - start + 1):
                        return r.content
                except httpx.HTTPError:
                    pass
                time.sleep(1 + attempt)
            raise RuntimeError(f"Unable to fetch verified chunk {start}")
        with ThreadPoolExecutor(max_workers=5) as pool, tmp.open("wb") as f:
            for data in pool.map(chunk, range(0, total, block)):
                f.write(data)
                digest.update(data)
    if digest.hexdigest() != DIGEST:
        raise ValueError("Model integrity check failed")
    tmp.replace(DEST)


if __name__ == "__main__":
    install()
    print("Verified local model", MODEL)
