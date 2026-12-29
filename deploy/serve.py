"""Single-worker hosted research workspace. Serve only the built UI."""
import os
from pathlib import Path

from fastapi.staticfiles import StaticFiles
import uvicorn

from backend.app.main import app
from scripts.phase10_preflight import inspect

def check_release():
    result = inspect()
    for key in ("model_artifact_checks_ready", "storage_separate", "operator_token_configured"):
        if not result[key]:
            raise RuntimeError(f"Release check failed ({key})")
    if result["models"]["rag"]["status"] != "local_corpus_validated":
        raise RuntimeError("Missing research corpus")

@app.middleware("http")
async def hosted_headers(request, call_next):
    response = await call_next(request)
    response.headers["Content-Security-Policy"] = (
        "default-src 'self'; frame-ancestors 'none'; object-src 'none'; "
        "base-uri 'none'; img-src 'self' blob: data:; style-src 'self' 'unsafe-inline'"
    )
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["X-Content-Type-Options"] = "nosniff"
    return response

app.mount("/", StaticFiles(directory=Path(__file__).parent / "ui", html=True))

if __name__ == "__main__":
    check_release()
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", "8000")),
                workers=1, access_log=False)
