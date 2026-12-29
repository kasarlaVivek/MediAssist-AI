"""Separate persisted evidence bound to the current confirmed MRI context."""
import json
import os
from datetime import date
from tempfile import NamedTemporaryFile
from fastapi import HTTPException
from backend.app.services import report_db, research as shared, neurology
from ml.clinical.neurology import NeuroContext
from ml.rag import neurological as rag
from ml.brain_mri.data import digest

FILE="neurological_evidence.json"
LIMIT=256*1024
SCHEMA="phase9.2-evidence-sidecar-v1"

def discard(p):
    (p/FILE).unlink(missing_ok=True)

def state(p,context):
    """Return evidence only if source, revision and deterministic content still verify."""
    if context is None:
        return {"status":"not_requested_no_confirmed_context"}
    path=p/FILE
    if not path.exists() and not path.is_symlink():
        return {"status":"ready_for_retrieval"}
    try:
        raw=json.loads(shared._safe_read(p,path,LIMIT))
        if (raw.get("schema_version")!=SCHEMA or raw.get("assessment_id")!=p.name or
            raw.get("sha256")!=digest({k:v for k,v in raw.items() if k!="sha256"})):
            raise ValueError("Evidence integrity mismatch.")
        if raw["context_revision"]!=context["revision"]:
            return {"status":"context_changed_retrieve_again"}
        ev=raw["evidence"]
        if ev["corpus_sha256"]!=rag.CORPUS_SHA:
            return {"status":"source_refresh_required"}
        ctx=NeuroContext.model_validate(context["clinical_context"]["input"])
        original_date=date.fromisoformat(ev["as_of"])
        if original_date>date.today():raise ValueError("Future retrieval date.")
        if rag.retrieve(ctx,original_date)!=ev:
            raise ValueError("Stored evidence does not match deterministic retrieval.")
        now=rag.retrieve(ctx)
        if {k:v for k,v in now.items() if k!="as_of"}!={k:v for k,v in ev.items() if k!="as_of"}:
            return {"status":"source_refresh_required"}
        return {**ev,"context_revision":context["revision"],"evidence_sha256":raw["sha256"]}
    except (ValueError,KeyError,TypeError,AttributeError,HTTPException,OSError):
        return {"status":"stored_evidence_invalid","warning":"Saved evidence could not be verified. Retrieve again; original MRI and context remain available."}

def retrieve(aid,req,scope="brain_mri"):
    with shared._STORE_LOCK:
        root,p,base=neurology.selected(aid,req.case_id,scope)
        context=neurology.read_sidecar(p,base)
        if context is None:
            raise HTTPException(409,"Confirm neurological context first.")
        if context["revision"]!=req.expected_revision:
            raise HTTPException(409,"Context changed; reopen report before retrieving.")
        ctx=NeuroContext.model_validate(context["clinical_context"]["input"])
        ev=rag.retrieve(ctx)
        content={"schema_version":SCHEMA,"assessment_id":aid,"context_revision":context["revision"],"evidence":ev}
        content["sha256"]=digest(content)
        raw=json.dumps(content,indent=2,allow_nan=False).encode()
        target=p/FILE
        previous=target.stat().st_size if target.is_file() and not target.is_symlink() else 0
        if target.is_symlink() or len(raw)>LIMIT or shared._size(p)-previous+len(raw)>shared.MAX_RESULT_BYTES or sum(shared._size(x) for x in shared._saved(root))-previous+len(raw)>shared.MAX_STORAGE_BYTES:
            raise HTTPException(507,"Evidence storage unavailable.")
        tmp=None
        try:
            with NamedTemporaryFile(dir=p,prefix=".evidence-",delete=False) as f:
                tmp=f.name;f.write(raw);f.flush();os.fsync(f.fileno())
            with report_db.edit_details(p,base):
                os.replace(tmp,target)
        finally:
            if tmp and os.path.exists(tmp):os.unlink(tmp)
        return neurology.attach(p,base)
