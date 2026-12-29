"""Run every frontend test against a staged API on an ephemeral loopback port."""
import os
import secrets
import socket
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import httpx
import uvicorn


def main(stage):
    root = Path(__file__).resolve().parents[1]
    if not (stage / "serve.py").is_file():
        raise SystemExit("Pass the directory printed by deploy/stage.py")
    with tempfile.TemporaryDirectory() as tmp, socket.socket() as sock:
        key = secrets.token_urlsafe(40)
        for phase in ("6", "85", "95"):
            os.environ[f"PHASE{phase}_STORAGE_DIR"] = str(Path(tmp) / phase)
        os.environ.update(APP_ENV="hosted", PHASE6_API_TOKEN=key,
                          DEMO_SAMPLES_DIR=str(root / "MediAssist-Uploadables"),
                          PROFILES_DIR=str(Path(tmp) / "profiles"))
        sys.path.insert(0, str(stage))
        from serve import app, check_release
        check_release()
        sock.bind(("127.0.0.1", 0))
        url = f"http://127.0.0.1:{sock.getsockname()[1]}"
        server = uvicorn.Server(uvicorn.Config(app, log_level="error", access_log=False))
        thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
        thread.start()
        try:
            for _ in range(200):
                if server.started:
                    break
                time.sleep(.1)
            if not server.started:
                raise RuntimeError("Test API failed to start")
            # Check readiness before starting the browser test clock.
            httpx.get(url + "/api/v1/models", headers={"Authorization": "Bearer " + key},
                      trust_env=False, timeout=60).raise_for_status()
            env = dict(os.environ, VITE_API_BASE_URL=url, PHASE7_TEST_TOKEN=key,
                       PHASE7_TEST_IMAGE=str(root / "phase4_samples/sample_01.png"),
                       PHASE7_TEST_VLM=str(root / "artifacts/reports/phase5/gpu/vlm.json"),
                       PHASE7_TEST_PROPOSALS=str(root / "artifacts/reports/phase5_3/gpu/llm_proposals.json"))
            result = subprocess.run(["node", "node_modules/vitest/vitest.mjs", "run"],
                                    cwd=root / "frontend", env=env, stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT, timeout=360)
            sys.stdout.buffer.write(result.stdout.replace(key.encode(), b"[redacted]"))
            return result.returncode
        finally:
            server.should_exit = True
            thread.join(10)


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1]).resolve()))
