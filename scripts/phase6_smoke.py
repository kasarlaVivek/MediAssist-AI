"""Local Windows/Linux API smoke client for the user's previously reviewed case."""
import argparse
import base64
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import re
from urllib.parse import urlsplit
import httpx
from ml.rag.core import read_json
from backend.app.schemas.research import MAX_IMAGE_BYTES

ARTIFACT_EXT={"gradcam-overlay":".png","gradcam-comparison":".png","gradcam-metadata":".json"}

def run(args):
    url=urlsplit(args.base_url)
    if (url.scheme!="http" or url.hostname not in {"127.0.0.1","localhost"} or url.username is not None
        or url.password is not None or url.path not in ("","/") or url.query or url.fragment):
        raise ValueError("Use a loopback HTTP API only.")
    token=os.environ.get("PHASE6_API_TOKEN","")
    if len(token)<32:raise ValueError("Set the same local operator token as the server.")
    p=Path(args.review_dir)
    clinical={"draft":read_json(p/"draft.json"),"review":read_json(p/"review.json"),
              "original_draft":read_json(args.original_draft),"proposals":read_json(p/"review_proposals.json")}
    if clinical["review"].get("reviewed_context") is not True:
        raise ValueError("Complete explicit simulated review first.")
    with Path(args.image).open("rb") as f:data=f.read(MAX_IMAGE_BYTES+1)
    if not data or len(data)>MAX_IMAGE_BYTES:raise ValueError("Image empty or too large.")
    payload={"data_mode":"synthetic","case_id":clinical["draft"]["case"]["case_id"],
             "modality":"breast_histopathology","image_base64":base64.b64encode(data).decode("ascii"),
             "vlm_bundle":read_json(args.vlm),"clinical":clinical}
    out=Path(args.output) if args.output else Path("artifacts/reports/phase6")/datetime.now(timezone.utc).strftime("api_%Y%m%d_%H%M%S_%f")
    if out.exists():raise ValueError("Use a fresh output directory.")
    with httpx.Client(base_url=args.base_url,headers={"Authorization":"Bearer "+token},
                      timeout=300,trust_env=False,follow_redirects=False) as client:
        def requested(method,path,**kw):
            result=client.request(method,path,**kw)
            if not result.is_success:
                raise ValueError(f"{method} {path} returned HTTP {result.status_code}. Check local API configuration and artifacts.")
            return result
        models=requested("GET","/api/v1/models").json()
        print(json.dumps(models,indent=2))
        if models["classifier"]["checkpoint_status"]!="present_not_loaded":
            raise ValueError("Set PHASE6_CHECKPOINT to the trusted trained checkpoint on the server.")
        verified=requested("POST","/api/v1/clinical/review",json=clinical).json()
        print("Clinical review:",verified["clinical"]["status"])
        created=requested("POST","/api/v1/assessments",json=payload).json()
        aid=created["assessment_id"]
        if re.fullmatch(r"[0-9a-f]{32}",aid) is None:
            raise ValueError("Unexpected assessment ID.")
        report_url=f"/api/v1/assessments/{aid}"
        if created["report_url"]!=report_url:raise ValueError("Unexpected report URL.")
        response=requested("GET",report_url)
        report=response.json()
        out.mkdir(parents=True,exist_ok=False)
        (out/"assessment.json").write_bytes(response.content)
        (out/"api_result.json").write_text(json.dumps(created,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
        for kind,path in created["artifact_urls"].items():
            if kind not in ARTIFACT_EXT or path!=f"{report_url}/artifacts/{kind}":
                raise ValueError("Unexpected artifact URL.")
            (out/(kind+ARTIFACT_EXT[kind])).write_bytes(requested("GET",path).content)
    print("Report:",out/"assessment.json")
    print("Assessment ID:",aid)
    print("Status:",report["status"])
    img=report["image_analysis"]
    print("Image branches:",{k:v["status"] for k,v in img.items()})
    print("Clinical:",report["clinical_analysis"]["status"],"LLM:",report["llm_symptom_analysis"]["status"],
          "Evidence:",report["medical_evidence"]["status"],"Review required:",report["review"]["clinician_review_required"])
    full=report["status"]=="independent_branches_available_review_required" and all(
        img[k]["status"]==v for k,v in {"input":"validated_declared_modality","classifier":"available",
                                        "gradcam":"available","vlm":"answered"}.items())
    if not full:
        print("One or more image components did not produce the expected available result. Inspect report; it was saved.")
    return report

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--review-dir",required=True)
    p.add_argument("--image",default="phase4_samples/sample_01.png")
    p.add_argument("--vlm",default="artifacts/reports/phase5/gpu/vlm.json")
    p.add_argument("--original-draft",default="artifacts/reports/phase4_3/draft.json")
    p.add_argument("--base-url",default="http://127.0.0.1:8000")
    p.add_argument("--output")
    args=p.parse_args()
    try:run(args)
    except (ValueError,OSError,KeyError,httpx.HTTPError) as exc:
        p.exit(2,"Smoke client stopped: "+str(exc)+"\n")
if __name__=="__main__":main()
