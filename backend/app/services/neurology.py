"""Phase 9.1 revision-checked sidecar; never modifies original MRI assessment."""
import json
import os
from tempfile import NamedTemporaryFile
from uuid import uuid4
from fastapi import HTTPException
from backend.app.services import report_db, research as shared
from backend.app.services.report_identity import identity
from ml.clinical import neurology
from ml.brain_mri.data import digest

FILE="neurological_context.json"
LIMIT=128*1024
SCHEMA="phase9.1-neuro-context-v1"
WARNING="Fictional context is unrelated to the MRI subject. Confirmation is simulated operator review, not clinician verification. Free text is retained without medical interpretation (surrounding whitespace trimmed)."

def read_sidecar(p,base):
    path=p/FILE
    if not path.exists() and not path.is_symlink():
        return None
    raw=json.loads(shared._safe_read(p,path,LIMIT))
    if (raw.get("schema_version")!=SCHEMA or raw.get("assessment_id")!=p.name or
        raw.get("base_report_sha256")!=digest(base) or
        raw.get("revision")!=digest({k:v for k,v in raw.items() if k!="revision"})):
        raise ValueError("Neurological context provenance mismatch.")
    ctx=neurology.NeuroContext.model_validate(raw["clinical_context"]["input"])
    if ctx.case_id!=base["research_case_id"] or ctx.modality!=base["declared_modality"] or raw["clinical_context"]["summary"]!=neurology.summarize(ctx) or raw["clinical_context"]["status"]!="synthetic_context_confirmed":
        raise ValueError("Neurological context content mismatch.")
    return raw

def attach(p,base):
    # Original report remains the source of truth for imaging outputs.
    from backend.app.services import neurological_evidence, mri_visualization
    if base.get("declared_modality")=="brain_t1ce_2d_slice":
        result={**base,**identity(p.name,"BRAINCLASS"),"medical_evidence":{"status":"not_requested_no_confirmed_context"}}
    else:
        result={**base,**identity(p.name,"BRAIN"),"schema_version":"phase9.2-mri-assessment-v1","base_report_schema_version":base["schema_version"],
                "medical_evidence":{"status":"not_requested_no_confirmed_context"},"mri_visualization":mri_visualization.state(p,base)}
    try:
        data=read_sidecar(p,base)
    except (ValueError,KeyError,TypeError,AttributeError,HTTPException):
        result.update(clinical_context={"status":"stored_context_invalid","warning":"Stored context failed integrity checks; no clinical entries shown. Original MRI report remains available."},neurological_revision=None)
        return result
    if data:
        result.update(clinical_context=data["clinical_context"],neurological_revision=data["revision"],medical_evidence=neurological_evidence.state(p,data))
    else:
        result.update(clinical_context={"status":"not_entered"},neurological_revision=None)
    return result

def selected(aid,case_id,scope="brain_mri"):
    from backend.app.services import mri,brain_classifier
    if scope not in ("brain_mri","brain_t1ce_2d_slice"):raise ValueError("Unknown context scope.")
    root=(mri.root() if scope=="brain_mri" else brain_classifier.root());p=shared._directory(root,aid)
    base=report_db.load(p,"BRAIN" if scope=="brain_mri" else "BRAINCLASS")
    if (base.get("declared_modality")!=scope or base.get("image_case_relation")!="synthetic_unlinked" or
        base.get("data_mode")!="synthetic_research" or base.get("research_case_id")!=case_id):
        raise HTTPException(422,"Context must match the selected synthetic MRI case.")
    return root,p,base

def save(aid,ctx,scope="brain_mri"):
    if ctx.modality!=scope:raise HTTPException(422,"Context modality does not match the selected workflow.")
    with shared._STORE_LOCK:
        root,p,base=selected(aid,ctx.case_id,scope)
        old=read_sidecar(p,base)
        if ctx.expected_revision!=(old["revision"] if old else None):
            raise HTTPException(409,"Context changed; reopen report before editing.")
        values=ctx.model_dump(exclude={"expected_revision"})
        content={"schema_version":SCHEMA,"assessment_id":aid,"base_report_sha256":digest(base),
                 "revision_nonce":uuid4().hex,
                 "clinical_context":{"status":"synthetic_context_confirmed","input":values,
                  "summary":neurology.summarize(ctx),"warning":WARNING}}
        content["revision"]=digest(content)
        raw=json.dumps(content,indent=2,allow_nan=False).encode()
        target=p/FILE
        previous=target.stat().st_size if old else 0
        if len(raw)>LIMIT or shared._size(p)-previous+len(raw)>shared.MAX_RESULT_BYTES or sum(shared._size(x) for x in shared._saved(root))-previous+len(raw)>shared.MAX_STORAGE_BYTES:
            raise HTTPException(507,"Report storage limit exceeded.")
        tmp=None
        try:
            with NamedTemporaryFile(dir=p,prefix=".neuro-",delete=False) as f:
                tmp=f.name;f.write(raw);f.flush();os.fsync(f.fileno())
            # Invalidate derived evidence before changing the confirmed context.
            from backend.app.services import neurological_evidence
            with report_db.edit_details(p,base):
                neurological_evidence.discard(p)
                os.replace(tmp,target)
        finally:
            if tmp and os.path.exists(tmp):os.unlink(tmp)
        return attach(p,base)

def clear(aid,req,scope="brain_mri"):
    with shared._STORE_LOCK:
        _,p,base=selected(aid,req.case_id,scope)
        old=read_sidecar(p,base)
        if old is None or req.expected_revision!=old["revision"]:
            raise HTTPException(409,"Context changed; reopen report before removing.")
        from backend.app.services import neurological_evidence
        with report_db.edit_details(p,base):
            neurological_evidence.discard(p)
            (p/FILE).unlink()
        return attach(p,base)
