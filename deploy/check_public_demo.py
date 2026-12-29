"""Public smoke test. Use a fresh visitor, two bundled images and no operator credentials."""
from pathlib import Path
import re
import httpx

root = Path(__file__).resolve().parents[1]
url = (root / "artifacts/reports/college-demo-status.txt").read_text().strip()
if not re.fullmatch(r"https://[a-z0-9-]+\.trycloudflare\.com", url):
    raise RuntimeError("The college demo has no confirmed public address")
with httpx.Client(base_url=url, timeout=60, trust_env=False) as c:
    html = c.get("/").raise_for_status().text
    assert "MediAssist AI" in html
    for asset in re.findall(r'"/assets/([\w.-]+)"', html):
        assert c.get("/assets/"+asset).raise_for_status().content
    assert c.get("/api/health").raise_for_status().json()["status"] == "ok"
    print("Public home, assets and API passed",flush=True)
    assert c.get("/api/v1/models").status_code == 401
    key = c.post("/api/v1/guest").raise_for_status().json()["token"]
    c.headers["Authorization"] = "Bearer " + key
    try:
        assert c.get("/api/v1/models").raise_for_status().json()["symptom_reports"]
        result = c.post("/api/v1/examples/slice-a").raise_for_status().json()
        path = result["report_url"]
        assert path.startswith("/api/v1/brain-classifier/assessments/")
        report = c.get(path).raise_for_status().json()
        assert report["classifier"]["experimental_prediction"] == "meningioma"
        print("Public guest session, Slice A inference and report passed",flush=True)
        # Only use synthetic inputs. Verify the live path without creating a saved case.
        sample = {
            "fictional": True,
            "case": {
                "data_mode": "synthetic", "case_id": "SYN-BREAST-A",
                "image_case_relation": "synthetic_unlinked",
                "symptom_notes": [{"text": "I feel tired all day", "source": "unknown"}]
            }
        }
        draft = c.post("/api/v1/guided/prepare", json=sample).raise_for_status().json()
        topic = draft["assistant"]["suggestions"]["note-001"]
        assert topic["concept"] == "fatigue" and topic["presence"] == "unknown"
        assert draft["draft"]["candidates"][0]["candidate"] is None
        print("Public note processing passed with unconfirmed fatigue suggestion", flush=True)
        glioma = c.post("/api/v1/examples/slice-c").raise_for_status().json()
        path = glioma["report_url"]
        assert path.startswith("/api/v1/brain-classifier/assessments/")
        report = c.get(path).raise_for_status().json()
        assert report["input_review"]["pixel_sha256"] == "4476d1260b40bd47c01997bb2d5735cd0198b112bbd0067f6474e9a0dfc7d5e7"
        assert report["classifier"]["experimental_prediction"] == "glioma"
        print("Verified public Slice C (1841): glioma", report["classifier"]["model_scores"]["glioma"],flush=True)
    finally:
        c.delete("/api/v1/guest").raise_for_status()
    assert c.get("/api/v1/models").status_code == 401
    print("Guest revocation passed")
