"""Local, isolated Phase 9.5 slice classifier. Never runs MRI segmentation."""
import base64,json
from tempfile import TemporaryDirectory
from pathlib import Path
from uuid import uuid4
from fastapi import HTTPException
from backend.app.core import guests
from backend.app.core.config import settings
from backend.app.services import research as shared
from backend.app.services.report_identity import identity
from backend.app.services import report_db
from ml.brain_classifier import common,infer

BASE="/api/v1/brain-classifier/assessments"
ARTIFACTS={"preview":"preview.png","gradcam":"gradcam.png"}

def root():
    shared.ensure_storage_separation()
    r=guests.storage(shared._admin_path(settings.phase95_storage_dir), "brain_classifier")
    if r in (shared._admin_path(settings.phase6_storage_dir),shared._admin_path(settings.phase85_storage_dir)):
        raise ValueError("Classifier storage must be separate.")
    r.mkdir(parents=True,exist_ok=True,mode=0o700);return r
def bundle_root():return shared._admin_path(settings.phase95_bundle_dir)
def evaluation_summary(e):
    t=e["test"];p=t["patient_mean_scores"];s=t["slice"];a=t["slice_score_abstention"]
    return {"scope":"held_out_same_source_known_tumor_t1ce","slice_count":s["samples"],"patient_count":p["samples"],
            "slice_accuracy":s["accuracy"],"slice_macro_f1":s["macro_f1"],"patient_accuracy":p["accuracy"],"patient_macro_f1":p["macro_f1"],
            "accepted_slices":a["accepted"],"coverage":a["coverage"],"accuracy_among_accepted":a["accuracy_among_accepted"],
            "clinical_validation":False}

def availability():
    try:
        _,e,b=infer.registry(bundle_root())
        return {"status":"research_bundle_verified","architecture":"EfficientNet-B0","classes":common.CLASSES,
                "patient_test_macro_f1":e["test"]["patient_mean_scores"]["macro_f1"],"evaluation":evaluation_summary(e),"clinical_validation":False}
    except Exception:
        return {"status":"missing_invalid_or_failed_research_bundle","architecture":"EfficientNet-B0","classes":common.CLASSES,"clinical_validation":False}
def assess(req):
    if not shared._ANALYSIS_LOCK.acquire(blocking=False):raise HTTPException(429,"Another assessment is running.")
    try:
        try:validated=infer.registry(bundle_root())
        except Exception:raise HTTPException(503,"Install a verified Phase 9.5 bundle with a passed research gate.") from None
        try:raw=base64.b64decode(req.image_base64,validate=True);common.read_png(raw)
        except Exception:raise HTTPException(422,"Expected bounded normalized 512×512 grayscale PNG.") from None
        storage=root()
        with TemporaryDirectory(prefix=".phase95-",dir=storage) as temp:
            output=Path(temp)/"result"
            report=infer.infer(raw,bundle_root(),req.input_mode,output,validated)
            aid=uuid4().hex
            report.update(research_case_id=req.case_id,data_mode="synthetic_research",image_case_relation="synthetic_unlinked",
                          model_evaluation=evaluation_summary(validated[1]),
                          clinical_context={"status":"not_entered"},
                          segmentation={"status":"not_applied_independent_t1ce_slice_classifier"})
            (output/"assessment.json").write_text(json.dumps(report,allow_nan=False,indent=2),encoding="utf-8")
            size=shared._size(output)
            with shared._STORE_LOCK:
                existing=shared._saved(storage)
                if size>shared.MAX_RESULT_BYTES or len(existing)>=shared.MAX_REPORTS or sum(shared._size(p) for p in existing)+size>shared.MAX_STORAGE_BYTES:raise HTTPException(507,"Classifier storage quota exceeded.")
                while (storage/aid).exists() or (storage/aid).is_symlink():aid=uuid4().hex
                report_db.publish(output,storage/aid,"BRAINCLASS")
            return {**identity(aid,"BRAINCLASS"),"status":report["status"],"report_url":BASE+"/"+aid}
    finally:shared._ANALYSIS_LOCK.release()

def listing(q=""):
    with shared._STORE_LOCK:
        return report_db.history(root(),"BRAINCLASS",BASE,q)

def get_report(aid):
    with shared._STORE_LOCK:
        p=shared._directory(root(),aid)
        from backend.app.services import neurology
        return neurology.attach(p,report_db.load(p,"BRAINCLASS"))
def artifact(aid,kind):
    with shared._STORE_LOCK:
        p=shared._directory(root(),aid)
        if kind not in ARTIFACTS:raise HTTPException(404,"Artifact unavailable.")
        return shared._safe_read(p,p/ARTIFACTS[kind])
def delete(aid):
    with shared._STORE_LOCK:report_db.delete(shared._directory(root(),aid))
