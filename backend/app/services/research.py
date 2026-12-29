"""Local synthetic research service. No network/model downloads, no user paths."""
import base64
import hashlib
import binascii
import importlib.util
import json
import os
import re
import shutil
import threading
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from fastapi import HTTPException
from backend.app.core import guests
from backend.app.core.config import ROOT,settings
from backend.app.services.report_identity import identity
from backend.app.services import report_db
from backend.app.schemas.research import MAX_IMAGE_BYTES
from ml.clinical.service import prepare_case,confirm_case
from ml.integration.pipeline import run_pipeline,clinical_analysis
from ml.integration.review_first import create_review_bundle,queue_view,SOURCE_SCHEMA
from ml.integration.symptoms import expand,reviewed_provenance
from ml.rag.core import load_corpus

MAX_REPORTS=20
MAX_RESULT_BYTES=32*1024*1024
MAX_STORAGE_BYTES=256*1024*1024
ID_RE=re.compile(r"[0-9a-f]{32}")
ARTIFACTS={"gradcam-overlay":"gradcam/overlay.png","gradcam-comparison":"gradcam/comparison.png",
           "gradcam-metadata":"gradcam/result.json"}
# Single-worker local service, serialized assessment execution and file access.
_ANALYSIS_LOCK=threading.Lock()
_STORE_LOCK=threading.RLock()

def _admin_path(value):
    p=Path(value).expanduser()
    return (p if p.is_absolute() else ROOT/p).resolve()

def ensure_storage_separation():
    roots=[_admin_path(x) for x in (settings.phase6_storage_dir,settings.phase85_storage_dir,settings.phase95_storage_dir)]
    if any(a==b or a.is_relative_to(b) or b.is_relative_to(a) for i,a in enumerate(roots) for b in roots[i+1:]):
        raise ValueError("Research storage directories must not overlap.")

def storage_root():
    ensure_storage_separation()
    p=guests.storage(_admin_path(settings.phase6_storage_dir), "research")
    p.mkdir(parents=True,exist_ok=True,mode=0o700)
    return p

def checkpoint_path():
    return _admin_path(settings.phase6_checkpoint)

def availability():
    try:
        corpus=load_corpus()
        rag="local_corpus_validated"
    except Exception:
        rag="corpus_unavailable"
    dependencies={k:importlib.util.find_spec(k) is not None for k in ("torch","torchvision","PIL","matplotlib","numpy","cv2")}
    from backend.app.services import mri,brain_classifier
    return {"phase":6,"symptom_reports":True,"release":"10.0","data_mode":"synthetic","supported_image_modality":"breast_histopathology",
            "phase85_mri":mri.availability(),"phase95_classifier":brain_classifier.availability(),
            "clinical_only_supported":True,"classifier":{"architecture":"EfficientNet-B0",
            "checkpoint_status":"present_not_loaded" if checkpoint_path().is_file() else "missing",
            "cpu_dependencies_detected":dependencies},"gradcam":{"status":"requires_valid_image_and_checkpoint"},
            "medgemma_image":{"status":"import_existing_hash_bound_bundle_only"},
            "medgemma_text":{"status":"import_existing_phase5.3_proposals_for_review"},
            "rag":{"status":rag},"clinical_diagnosis_supported":False}

def intake(case):
    draft=prepare_case(case.model_dump(mode="json"))
    return {"draft":draft,"review_template":{"draft_id":draft["draft_id"],"reviewed_context":False,
            "reviewer_mode":"synthetic_demo","decisions":[{"candidate_id":r["candidate_id"],"action":"unresolved"}
                                                         for r in draft["candidates"]]}}

def _fixture(filename, digest):
    directory = settings.demo_samples_dir or ROOT / "MediAssist-Uploadables"
    path = directory / "01-Breast-Full" / filename
    if path.is_symlink() or not path.is_file():
        return None
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() == digest:
        return json.loads(raw)


def assisted_intake(case):
    from backend.app.services.note_assistant import assistance
    from backend.app.schemas.research import ReviewQueueRequest
    result = intake(case)
    draft = result["draft"]
    # The saved model output can only be attached to the exact demo draft.
    try:
        saved = _fixture("llm_proposals.json", "1642f8da4e0f49585f9cfcbc31041a5003b4c86584b73098abb070b862adb8d5")
        if saved and saved.get("original_draft_sha256") == draft["draft_id"]:
            result["automatic_queue"] = make_queue(ReviewQueueRequest(draft=draft, source_proposals=saved))
            return result
    except (OSError, ValueError, HTTPException):
        pass
    result["assistant"] = assistance(draft)
    return result


def make_queue(req):
    if req.source_proposals.get("schema_version")!=SOURCE_SCHEMA:
        raise HTTPException(422,"LLM_QUEUE_WRONG_SCHEMA")
    if req.source_proposals.get("original_draft_sha256")!=req.draft.get("draft_id"):
        raise HTTPException(422,"LLM_QUEUE_DRAFT_MISMATCH")
    b=create_review_bundle(req.draft,req.source_proposals)
    d,review,p=expand(req.draft,b,req.previous_review)
    return {"review_proposals":b,"draft":d,"review_template":review,"provenance":p,
            "review_queue":queue_view(req.draft,b,p)}

def review_context(req):
    c=confirm_case(req.draft,req.review)
    provenance=(reviewed_provenance(req.original_draft,req.proposals,req.draft,req.review)
                if req.original_draft is not None else {"status":"not_requested"})
    return {"clinical":{"status":c["status"],"context":c},"llm":provenance}

def evidence(req):
    return clinical_analysis(req.draft,req.review,req.original_draft,req.proposals)

def _decode(value):
    if value is None:return None
    try:data=base64.b64decode(value,validate=True)
    except (ValueError,binascii.Error):
        raise HTTPException(422,"Invalid base64 image.") from None
    if not data or len(data)>MAX_IMAGE_BYTES:
        raise HTTPException(413,"Image empty or exceeds size limit.")
    # PIL, modality and quality checks run in the existing image branch.
    return data

def _size(path):
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file() and not p.is_symlink())

def _saved(root):
    return [p for p in root.iterdir() if ID_RE.fullmatch(p.name) and p.is_dir() and not p.is_symlink()]

def _directory(root,aid):
    if not ID_RE.fullmatch(aid):
        raise HTTPException(404,"Assessment not found.")
    p=root/aid
    if p.is_symlink() or not p.is_dir():
        raise HTTPException(404,"Assessment not found.")
    return p

def _safe_read(root,path,limit=MAX_RESULT_BYTES):
    # Allow only files inside the chosen result; reject local symlink trees.
    if not path.resolve().is_relative_to(root.resolve()) or any(p.is_symlink() for p in [path,*path.parents] if p!=root and p.is_relative_to(root)):
        raise HTTPException(404,"Artifact not found.")
    try:
        with path.open("rb") as f:data=f.read(limit+1)
    except OSError:
        raise HTTPException(404,"Artifact not found.") from None
    if len(data)>limit:
        raise HTTPException(500,"Stored artifact exceeds limit.")
    return data

def assess(req):
    image_data=_decode(req.image_base64)
    bundle = req.vlm_bundle
    if bundle is None and image_data and hashlib.sha256(image_data).hexdigest() == "17ee1b192eafa481d1123dea703f0f4369bba55201f19eac07ea593c2ca34cf6":
        try:
            bundle = _fixture("vlm.json", "19c9ca90a1c88d44fcd35d190a37fb4aac90a317367ad24fe8d5b9e8e88c8c43")
        except OSError:
            pass
    if not _ANALYSIS_LOCK.acquire(blocking=False):
        raise HTTPException(429,"Another local assessment is running; retry later.")
    try:
        root=storage_root()
        with _STORE_LOCK:
            existing=_saved(root)
            if len(existing)>=MAX_REPORTS or sum(_size(p) for p in existing)>=MAX_STORAGE_BYTES:
                raise HTTPException(507,"Local report storage full; delete an earlier assessment.")
        with TemporaryDirectory(prefix=".phase6-",dir=root) as stage:
            work=Path(stage)
            image=None
            if image_data is not None:
                image=work/"input.bin"
                image.write_bytes(image_data)
            output=work/"result"
            cl=req.clinical
            checkpoint=checkpoint_path() if image is not None else None
            report=run_pipeline(output,req.case_id,req.modality,image,checkpoint,bundle,
                                cl.draft if cl else None,cl.review if cl else None,
                                cl.original_draft if cl else None,cl.proposals if cl else None)
            # Do not serve orphaned or inconsistent Grad-CAM files.
            if report["image_analysis"]["gradcam"]["status"]!="available":
                shutil.rmtree(output/"gradcam",ignore_errors=True)
            else:
                # Retain only report-linked visualization products, not the
                # separately exported raw original, crop or unused intermediates.
                cam_dir=output/"gradcam"
                allowed={Path(v).name for v in ARTIFACTS.values()}
                if cam_dir.is_dir():
                    for child in cam_dir.iterdir():
                        if child.name not in allowed:
                            if child.is_dir() and not child.is_symlink():shutil.rmtree(child)
                            else:child.unlink()
            with (output/"assessment.json").open("x",encoding="utf-8") as f:
                json.dump(report,f,ensure_ascii=False,allow_nan=False,indent=2)
            size=_size(output)
            if size>MAX_RESULT_BYTES:
                raise HTTPException(507,"Generated result exceeds storage limit.")
            aid=uuid4().hex
            with _STORE_LOCK:
                existing=_saved(root)
                if len(existing)>=MAX_REPORTS or sum(_size(p) for p in existing)+size>MAX_STORAGE_BYTES:
                    raise HTTPException(507,"Local report storage full.")
                while (root/aid).exists() or (root/aid).is_symlink():aid=uuid4().hex
                report_db.publish(output,root/aid,"BREAST")
            links={k:f"/api/v1/assessments/{aid}/artifacts/{k}" for k,v in ARTIFACTS.items()
                   if report["image_analysis"]["gradcam"]["status"]=="available" and (root/aid/v).is_file()}
            return {**identity(aid,"BREAST"),"status":report["status"],"report_url":f"/api/v1/assessments/{aid}",
                    "artifact_urls":links,"clinical_review_required":True}
    finally:
        _ANALYSIS_LOCK.release()

def list_reports(q=""):
    with _STORE_LOCK:
        return report_db.history(storage_root(),"BREAST","/api/v1/assessments",q)

def get_report(aid):
    with _STORE_LOCK:
        root=_directory(storage_root(),aid)
        return {**report_db.load(root,"BREAST"),**identity(aid,"BREAST")}

def get_artifact(aid,kind):
    with _STORE_LOCK:
        root=_directory(storage_root(),aid)
        if kind not in ARTIFACTS:
            raise HTTPException(404,"Artifact not found.")
        report=report_db.load(root,"BREAST")
        if report["image_analysis"]["gradcam"]["status"]!="available":
            raise HTTPException(404,"Artifact not available.")
        return _safe_read(root,root/ARTIFACTS[kind]),("application/json" if kind=="gradcam-metadata" else "image/png")

def delete_report(aid):
    with _STORE_LOCK:
        root=_directory(storage_root(),aid)
        report_db.delete(root)
