"""Exercise the staged visitor API against all six college fixtures, locally."""
import os
import sys
from pathlib import Path
from fastapi.testclient import TestClient

stage = Path(sys.argv[1]).resolve()
samples = Path(__file__).resolve().parents[1]/"MediAssist-Uploadables"
os.environ.update(APP_ENV="hosted", DEMO_SAMPLES_DIR=str(samples))
sys.path.insert(0,str(stage))
os.chdir(stage)
from serve import app
from backend.app.api.examples import SAMPLES
from backend.app.core import guests

with TestClient(app) as client:
    key = client.post("/api/v1/guest").json()["token"]
    client.headers["Authorization"]="Bearer "+key
    visit = guests.visits[key]
    for sample in SAMPLES:
        preview = client.get("/api/v1/examples/"+sample+"/preview")
        assert preview.status_code==200 and preview.content.startswith(b"\x89PNG"), sample
        r = client.post("/api/v1/examples/"+sample)
        print(sample, r.status_code, flush=True)
        assert r.status_code==201, r.text[:150]
        result = client.get(r.json()["report_url"])
        assert result.status_code==200
        data = result.json()
        if sample == "mri":
            assert data["segmentation"]["predicted_foreground_voxels"]==222605
            for plane in ("axial","sagittal","coronal"):
                assert client.get(r.json()["report_url"]+"/visualization/"+plane+"/60").status_code==200
        if sample == "breast-a":
            assert data["image_analysis"]["vlm"]["status"]=="answered"
        if sample == "slice-c":
            assert data["input_review"]["status"] == "exact_held_out_slice"
            assert data["input_review"]["pixel_sha256"] == "4476d1260b40bd47c01997bb2d5735cd0198b112bbd0067f6474e9a0dfc7d5e7"
            print("Slice C prediction", data["classifier"]["experimental_prediction"], data["classifier"]["model_scores"])
            assert data["classifier"]["experimental_prediction"] == "glioma"
    response=client.get("/api/v1/guided")
    assert response.status_code==200,response.text[:140]
    d=response.json()["draft"]
    body={"review":{"draft_id":d["draft_id"],"reviewed_context":True,"reviewer_mode":"synthetic_demo",
          "decisions":[{"candidate_id":row["candidate_id"],"action":"accept" if row["candidate_id"] in
          ("structured-001","note-001","note-002","note-003") else "unresolved"} for row in d["candidates"]]}}
    for action in ("preview","run"):
        response=client.post("/api/v1/guided/"+action,json=body)
        assert response.status_code==200,(action,response.text[:120])
    report=client.get(response.json()["report_url"]).json()
    assert report["medical_evidence"]["status"]=="partial_evidence"
    print("Guided breast review and evidence passed")
    assert client.delete("/api/v1/guest").status_code==204
    assert not Path(visit.directory.name).exists()
    assert client.get("/api/v1/assessments").status_code==401
    print("Visitor reports, viewer, session cleanup and revocation passed")
