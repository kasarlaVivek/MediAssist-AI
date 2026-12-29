"""Phase 8.5: isolated, allowlisted local MRI research route."""
import importlib.util
import json
import re
from pathlib import Path
from uuid import uuid4
from types import SimpleNamespace
from fastapi import HTTPException
from backend.app.core import guests
from backend.app.core.config import settings
from backend.app.services import research as shared
from backend.app.services.report_identity import identity
from backend.app.services import report_db
from backend.app.services import mri_visualization
from ml.brain_mri.data import read_json, sha_file, digest, DATASET, PREPROCESS
from ml.brain_mri import run as segmentation, compatible

MAX_UPLOAD=128*1024*1024
# The exact approved research run from the user's Phase 8.1 outputs.
CHECKPOINT_SHA="a4017d64584db2a2eb1177d26d6e37e3d1ee2026ebc5d38c64bab87e75c9188e"
MANIFEST_SHA="994dfc613bc42b59505879922864de993fb6dd436cef9861d208271b6e2d7fe1"
EVALUATION_SHA="c783a6f6b68c9a6dc2ed17df80c922e1c13be382e0f998da1dd19bb620f5c852"
HYBRID_SHA="8d9d6c4198d8b1d79d813f6a3a555f123c320f43103cbac6d5073b4f01bf9960"
OBS_SHA="51343af3d559447c9c32510c7b54f7cf7d44638650e2feac81a3663dc701ae28"
INFERENCE_SHA="da7ae7bb9bca439765228470ec560096c3f1b2671ec2b622d82b2d1a428ef976"
DEMO_INPUT_SHA="31e49032920db4d8510c4278bbedb0a8916b9972b7141fcd851360ef29772568"
ARTIFACTS={"segmentation-preview":("preview.png","image/png"),"segmentation-mask":("prediction.nii.gz","application/gzip")}
BASE="/api/v1/mri/assessments"

def root():
    shared.ensure_storage_separation()
    p=guests.storage(shared._admin_path(settings.phase85_storage_dir), "mri")
    if p==shared._admin_path(settings.phase6_storage_dir):
        raise RuntimeError("MRI and breast storage must be separate.")
    p.mkdir(parents=True,exist_ok=True,mode=0o700)
    return p

def registry():
    cp=shared._admin_path(settings.phase85_checkpoint)
    mp=shared._admin_path(settings.phase85_manifest)
    ep=shared._admin_path(settings.phase85_evaluation)
    if not all(p.is_file() for p in (cp,mp,ep)):
        raise ValueError("Missing research model artifacts.")
    if cp.stat().st_size>64*1024*1024 or mp.stat().st_size>4*1024*1024 or ep.stat().st_size>2*1024*1024:
        raise ValueError("Unexpected artifact size.")
    if sha_file(cp)!=CHECKPOINT_SHA or sha_file(ep)!=EVALUATION_SHA:
        raise ValueError("Checkpoint or evaluation differs from approved run.")
    m,e=read_json(mp),read_json(ep)
    if (m.get("schema_version")!="phase8.1-msd-manifest-v1" or m.get("dataset")!=DATASET or
        m.get("preprocessing")!=PREPROCESS or m.get("manifest_sha256")!=MANIFEST_SHA or
        digest({k:v for k,v in m.items() if k!="manifest_sha256"})!=MANIFEST_SHA or
        e.get("schema_version")!="phase8.1-evaluation-v1" or e.get("dataset")!=DATASET or
        e.get("split")!="internal_held_out_test" or e.get("checkpoint_sha256")!=CHECKPOINT_SHA or
        e.get("manifest_sha256")!=MANIFEST_SHA or e.get("research_gate",{}).get("passed") is not True or
        e.get("research_gate",{}).get("clinical_validation") is not False):
        raise ValueError("Invalid research gate.")
    rows=m["splits"]["test"]
    allowed={r["image_sha256"]:r for r in rows}
    if (len(allowed)!=len(rows) or len(rows)!=e["metrics"]["volumes"] or len(rows)<8 or
        {r["subject_id"] for r in rows}!={r["subject_id"] for r in e["per_volume"]} or
        any(not re.fullmatch(r"BRATS_[0-9]+",r["subject_id"]) or not re.fullmatch(r"[a-f0-9]{64}",r["image_sha256"]) for r in rows)):
        raise ValueError("Unexpected held-out manifest membership.")
    return cp,allowed

def availability():
    deps=all(importlib.util.find_spec(k) is not None for k in ("torch","nibabel","numpy","matplotlib"))
    try:
        if not deps: raise ValueError()
        _,allowed=registry()
        status="approved_artifacts_present";n=len(allowed)
    except Exception:
        status="missing_or_invalid_dependencies_or_artifacts";n=0
    return {"architecture":"2D U-Net","checkpoint_status":status,"allowed_test_volumes":n,
            "task":"binary_whole_annotated_region_segmentation","input_type":"original_msd_nii_gz",
            "max_upload_bytes":MAX_UPLOAD,"device":"cpu","medgemma":"prior_exact_sample_import_only",
            "clinical_validation":False,"compatible_research_upload":status=="approved_artifacts_present","compatible_research_external_validation":False}

def historical_hybrid(seg):
    """Only the pinned original research case; no automatic medical claims."""
    if seg["input_sha256"]!=DEMO_INPUT_SHA:
        return {"status":"not_available_for_this_input","review_required":True}
    if seg["checkpoint_sha256"]!=CHECKPOINT_SHA or seg["manifest_sha256"]!=MANIFEST_SHA:
        return {"status":"provenance_mismatch","review_required":True}
    try:
        from ml.brain_mri import hybrid
        directory=shared._admin_path(settings.phase85_hybrid_dir)
        if not directory.is_dir():raise ValueError()
        candidates=[directory]+[p for p in directory.iterdir() if p.is_dir() and not p.is_symlink()]
        matches=[]
        for p in candidates[:100]:
            file=p/"hybrid_observations.json"
            if file.is_file() and not file.is_symlink() and file.stat().st_size<=2*1024*1024 and sha_file(file)==HYBRID_SHA:
                matches.append(p)
        if len(matches)!=1:raise ValueError("Missing or ambiguous hybrid artifact.")
        p=matches[0]
        obs=p/"source_vlm_observations.json";inf=p/"source_inference.json"
        if (obs.is_symlink() or inf.is_symlink() or obs.stat().st_size>2*1024*1024 or inf.stat().st_size>2*1024*1024 or
            sha_file(obs)!=OBS_SHA or sha_file(inf)!=INFERENCE_SHA):
            raise ValueError("Invalid imported source.")
        original,prior,rows=hybrid.load_inputs(obs,p,inf)
        for k in ("input_sha256","checkpoint_sha256","manifest_sha256","canonical_shape"):
            if prior[k]!=seg[k]:raise ValueError("Wrong MRI provenance.")
        records=[]
        for row,_,metrics in rows:
            records.append({"sequence":row["sequence"],"axial_index":row["axial_index"],
                            "metrics":metrics,"audits":[hybrid.adjudicate(o,metrics) for o in row["observations"]]})
        audits=[a for row in records for a in row["audits"]]
        return {"status":"historical_review_required","review_required":True,"records":records,
                "source_report_sha256":HYBRID_SHA,"source_vlm_sha256":OBS_SHA,
                "proxy_conflicts":sum(a["audit_status"]=="proxy_conflict" for a in audits),
                "human_confirmed_observations":0,"clinical_validation":False,
                "note":"Imported exact-input historical research observations. No live VLM inference; no automatic factual acceptance. Prior GPU preview can differ from current CPU estimate."}
    except Exception:
        return {"status":"historical_artifact_unavailable_or_invalid","review_required":True}

def quota(storage):
    with shared._STORE_LOCK:
        existing=shared._saved(storage)
        if len(existing)>=shared.MAX_REPORTS or sum(shared._size(p) for p in existing)>=shared.MAX_STORAGE_BYTES:
            raise HTTPException(507,"MRI report storage full; delete earlier assessment.")

def assess(input_path,work,case_id,cp,allowed,input_mode="approved_held_out"):
    checksum=sha_file(input_path)
    if input_mode not in ("approved_held_out","compatible_research"):
        raise ValueError("Unknown input mode.")
    if sha_file(cp)!=CHECKPOINT_SHA:
        raise HTTPException(503,"Research checkpoint changed.")
    output=work/"result"
    info=None
    inference_input=input_path
    if input_mode=="approved_held_out":
        if checksum not in allowed:
            raise HTTPException(422,"Only original held-out MSD MRI files in the approved manifest are accepted in this mode.")
    else:
        mp=shared._admin_path(settings.phase85_manifest)
        manifest=read_json(mp)
        if manifest.get("manifest_sha256")!=MANIFEST_SHA or digest({k:v for k,v in manifest.items() if k!="manifest_sha256"})!=MANIFEST_SHA:
            raise ValueError("Frozen manifest changed.")
        try:
            inference_input=work/"validated.nii"
            info=compatible.inspect(input_path,inference_input)
            known=compatible.cohort_identity(manifest,checksum,info["voxel_sha256"])
        except Exception:
            raise HTTPException(422,"MRI is not compatible with the bounded standardized research input contract.") from None
        if known is not None:
            raise HTTPException(422,"Matches the original development cohort. Use original approved held-out mode for eligible files.")
    seg=segmentation.infer(SimpleNamespace(image=str(inference_input),checkpoint=str(cp),output=str(output),
                                           device="cpu",batch_size=4,declare_msd_input=True))
    expected_shape=allowed[checksum]["shape"][:3] if info is None else info["canonical_shape"]
    if (seg["input_sha256"]!=sha_file(inference_input) or seg["checkpoint_sha256"]!=CHECKPOINT_SHA or
        seg["manifest_sha256"]!=MANIFEST_SHA or seg["canonical_shape"]!=expected_shape or sha_file(input_path)!=checksum):
        raise ValueError("Invalid segmentation result provenance.")
    if info is None:
        hybrid=historical_hybrid(seg)
        input_review={"mode":"approved_held_out","status":"exact_approved_file","clinical_validation":False}
    else:
        # Preserve actual input hash as well as verified decoded-file provenance.
        seg["decoded_nifti_sha256"]=seg["input_sha256"]
        seg["input_sha256"]=checksum
        seg["training_dataset"]=seg.pop("dataset")
        seg["input_dataset"]="operator_declared_compatible_research_unknown_source"
        seg["schema_version"]="phase8.6-compatible-inference-v1"
        seg["limitations"]=[*seg["limitations"],*info["limitations"],"No exact match to frozen cohort does not prove independent patient identity or dataset provenance."]
        seg["warning"]="Experimental region estimate for an unvalidated compatible research input. "+seg["warning"]
        input_review={"mode":"compatible_research","status":"format_checks_passed_unvalidated","clinical_validation":False,
                      "exact_frozen_cohort_match":False,"independent_patient_identity_verified":False,"validation":info}
        hybrid={"status":"not_available_for_this_input","review_required":True,"note":"Historical observations cannot be transferred to a new MRI."}
        (output/"result.json").write_text(json.dumps(seg,indent=2,allow_nan=False),encoding="utf-8")
    report={"schema_version":"phase8.6-mri-assessment-v1","status":"research_review_required",
            "research_case_id":case_id,"data_mode":"synthetic_research","declared_modality":"brain_mri",
            "image_case_relation":"synthetic_unlinked","clinical_review_required":True,"clinical_validation":False,
            "input_review":input_review,"segmentation":seg,"hybrid":hybrid,
            "clinical_context":{"status":"neurological_context_deferred_phase9"},
            "medical_evidence":{"status":"neurological_rag_deferred_phase9"},
            "warning":seg["warning"],"limitations":seg["limitations"]}
    (output/"assessment.json").write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")
    # Derived 8-bit display cache only; never retain original MRI or modify source report.
    # Optional cache must fit the existing storage quota. Segmentation remains usable without it.
    try:
        cache=mri_visualization.build_cache(input_path,output,report)
        if shared._size(output)+len(cache)<=shared.MAX_RESULT_BYTES:
            (output/mri_visualization.FILE).write_bytes(cache)
    except Exception:
        (output/mri_visualization.FILE).unlink(missing_ok=True)
    size=shared._size(output)
    if size>shared.MAX_RESULT_BYTES:raise HTTPException(507,"MRI result exceeds storage limit.")
    aid=uuid4().hex;storage=root()
    with shared._STORE_LOCK:
        quota(storage)
        used=sum(shared._size(p) for p in shared._saved(storage))
        if used+size>shared.MAX_STORAGE_BYTES and (output/mri_visualization.FILE).is_file():
            (output/mri_visualization.FILE).unlink()
            size=shared._size(output)
        if used+size>shared.MAX_STORAGE_BYTES:
            raise HTTPException(507,"MRI result storage full.")
        while (storage/aid).exists() or (storage/aid).is_symlink():aid=uuid4().hex
        report_db.publish(output,storage/aid,"BRAIN")
    return {**identity(aid,"BRAIN"),"status":report["status"],"report_url":f"{BASE}/{aid}",
            "artifact_urls":{k:f"{BASE}/{aid}/artifacts/{k}" for k in ARTIFACTS},"clinical_review_required":True}

def list_reports(q=""):
    with shared._STORE_LOCK:
        return report_db.history(root(),"BRAIN",BASE,q)

def get_report(aid):
    with shared._STORE_LOCK:
        p=shared._directory(root(),aid)
        from backend.app.services import neurology
        return neurology.attach(p,report_db.load(p,"BRAIN"))

def get_artifact(aid,kind):
    with shared._STORE_LOCK:
        p=shared._directory(root(),aid)
        if kind not in ARTIFACTS:raise HTTPException(404,"Artifact not found.")
        name,media=ARTIFACTS[kind]
        return shared._safe_read(p,p/name),media

def delete_report(aid):
    with shared._STORE_LOCK:
        report_db.delete(shared._directory(root(),aid))
