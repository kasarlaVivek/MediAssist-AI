"""Verify a staged release with isolated storage and a disposable token."""
import os
import secrets
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from fastapi.testclient import TestClient

stage = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(stage))
os.chdir(stage)
assert not (stage / ".env").exists()
with TemporaryDirectory() as tmp:
    token = secrets.token_urlsafe(40)
    os.environ.update(APP_ENV="hosted", PHASE6_API_TOKEN=token)
    for number in ("6", "85", "95"):
        os.environ[f"PHASE{number}_STORAGE_DIR"] = str(Path(tmp) / number)
    from serve import app, check_release
    check_release()
    with TestClient(app, base_url="https://demo.example.org") as client:
        assert client.get("/").status_code == 200
        assert client.get("/api/health").json()["environment"] == "hosted"
        for path in ("/docs", "/openapi.json", "/.env", "/artifacts/models/phase2/run-01/best.pt"):
            assert client.get(path).status_code == 404
        assert client.get("/api/v1/models").status_code == 401
        client.headers["Authorization"] = "Bearer " + token
        assert client.get("/api/v1/models").status_code == 200
        for prefix in ("", "mri/", "brain-classifier/"):
            assert client.get("/api/v1/" + prefix + "assessments").status_code == 200
print("Hosted application and model preflight passed")
