"""Assemble independent research outputs, preserving provenance and abstention."""
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import math
from ml.rag.core import load_corpus, build_index, run_assessment, digest
from ml.clinical.service import confirm_case
from ml.integration.symptoms import reviewed_provenance, model_metadata

SCHEMA="phase5-v1"
MODALITY="breast_histopathology"
VLM_SCHEMA="phase5-vlm-v1"

def sha_file(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda:f.read(1024*1024),b""):
            h.update(block)
    return h.hexdigest()

def make_vlm_bundle(adapter,image):
    from ml.vlm.service import analyze
    image=Path(image)
    before=sha_file(image)
    result=analyze(adapter,image,MODALITY,"describe")
    if sha_file(image)!=before:
        raise ValueError("Image changed during analysis.")
    data={"schema_version":VLM_SCHEMA,"image_sha256":before,"result":result}
    return {**data,"bundle_sha256":digest(data)}

def import_vlm(bundle,image_sha,image_size):
    from ml.vlm.service import validate_response, PROMPT_VERSION
    if not isinstance(bundle,dict) or set(bundle)!={"schema_version","image_sha256","result","bundle_sha256"}:
        raise ValueError("Invalid VLM bundle")
    payload={k:v for k,v in bundle.items() if k!="bundle_sha256"}
    if digest(payload)!=bundle["bundle_sha256"] or bundle["schema_version"]!=VLM_SCHEMA or bundle["image_sha256"]!=image_sha:
        raise ValueError("VLM bundle does not match image.")
    r=bundle["result"]
    if (r["task"]!="describe" or r["modality_declared"]!=MODALITY or r["image_size"]!=list(image_size)
            or r["prompt_version"]!=PROMPT_VERSION or r["output_format"]!="python_structured_plain_text"):
        raise ValueError("Unexpected image VLM contract.")
    model=model_metadata(r.get("model"))
    observations=r["observations"]
    state=r["status"]
    if state=="answered":
        if not isinstance(observations,list) or len(observations)!=1:
            raise ValueError("Unexpected observation shape.")
        parsed,reason=validate_response(observations[0],"describe")
        if reason!="accepted" or parsed["status"]!="answered" or parsed["observations"]!=observations:
            raise ValueError("VLM observation failed revalidation.")
    elif state not in {"insufficient_evidence","invalid_or_unsupported_output"} or observations!=[]:
        raise ValueError("Unexpected VLM status.")
    return {"status":state,"observations":observations,"model":model,"image_sha256":image_sha,
            "bundle_sha256":bundle["bundle_sha256"],"prompt_version":PROMPT_VERSION,
            "warning":"Imported hash-bound Colab result, not authenticated or independently checked for visual factuality. Observation only."}

def branch(status,**kwargs):
    return {"status":status,**kwargs}

def error(exc,status="unavailable"):
    # No untrusted raw text or paths in error output.
    return branch(status,error_type=type(exc).__name__)

def validate_scores(r):
    s=r["model_scores"]
    if set(s)!={"benign","malignant"} or any(type(x) not in (int,float) or not math.isfinite(x) or not 0<=x<=1 for x in s.values()) or not math.isclose(sum(s.values()),1,abs_tol=1e-5):
        raise ValueError("Invalid model scores.")
    label=max(("benign","malignant"),key=lambda k:s[k])
    if r["experimental_prediction"]!=label:
        raise ValueError("Inconsistent label.")
    return label,s

def image_analysis(image,checkpoint,output,modality,vlm_bundle=None):
    """Image-only branch: no clinical parameters or information."""
    result={"input":branch("not_supplied"),"classifier":branch("not_run"),
            "gradcam":branch("not_run"),"vlm":branch("not_supplied")}
    if image is None:
        if checkpoint is not None or vlm_bundle is not None:
            result["input"]=branch("missing_image")
        return result
    try:
        from ml.explainability.inputs import load_valid_image, InputRejected
        from ml.explainability.service import POLICY
        policy=json.loads(POLICY.read_text(encoding="utf-8"))
        # Snapshot bytes, capped before decode, to match every module to the same input.
        with Path(image).open("rb") as f:
            data=f.read(policy["max_file_bytes"]+1)
        if not data or len(data)>policy["max_file_bytes"]:
            raise InputRejected("Invalid image size.")
    except Exception as exc:
        result["input"]=error(exc,"invalid_or_unavailable_image")
        return result
    with TemporaryDirectory() as temp:
        local=Path(temp)/"patch.png"
        local.write_bytes(data)
        try:
            validated=load_valid_image(local,policy,modality)
            image_sha=hashlib.sha256(data).hexdigest()
            result["input"]=branch("validated_declared_modality",image_sha256=image_sha,
                                    image_size=list(validated.size),modality_declared=modality,
                                    warning="Quality and declared modality checks only; modality not automatically verified.")
        except Exception as exc:
            result["input"]=error(exc,"rejected")
            return result
        if checkpoint is None:
            result["classifier"]=branch("checkpoint_not_supplied")
        else:
            try:
                from ml.classification.model import load_checkpoint
                from ml.explainability.inputs import prepare_input
                from ml.explainability.service import uncertainty
                import torch
                torch.set_num_threads(4)
                checkpoint_sha=sha_file(checkpoint)
                model,ckpt=load_checkpoint(checkpoint,"cpu")
                if ckpt["preprocessing"]["dataset"]!="BreaKHis v1":
                    raise ValueError("Unsupported checkpoint dataset.")
                tensor,_,_=prepare_input(validated,ckpt["preprocessing"])
                with torch.inference_mode():
                    raw=model(tensor).float().softmax(1).squeeze(0).cpu().tolist()
                if len(raw)!=2:
                    raise ValueError("Unexpected score shape.")
                scores=dict(zip(("benign","malignant"),raw))
                prediction={"experimental_prediction":max(("benign","malignant"),key=lambda k:scores[k]),
                            "model_scores":scores,"checkpoint_epoch":ckpt["epoch"],
                            "input_scope":"declared breast histopathology patch",
                            "warning":"Uncalibrated research model scores, not diagnostic probabilities."}
                label,scores=validate_scores(prediction)
                del model,ckpt,tensor
                if sha_file(checkpoint)!=checkpoint_sha:
                    raise ValueError("Checkpoint changed.")
                review=uncertainty([scores["benign"],scores["malignant"]],policy["minimum_model_score"])
                result["classifier"]=branch("available",**prediction,checkpoint_sha256=checkpoint_sha,
                                            uncertainty=review,review_output=None if review["status"]=="uncertain_abstain" else label)
            except Exception as exc:
                result["classifier"]=error(exc,"classifier_unavailable")
            if result["classifier"]["status"]=="available":
                try:
                    from ml.explainability.service import ExplanationService
                    cam_dir=Path(output)/"gradcam"
                    cam=ExplanationService(checkpoint).explain(local,cam_dir,modality)
                    validate_scores(cam)
                    if (cam["checkpoint_sha256"]!=result["classifier"]["checkpoint_sha256"]
                            or cam["experimental_prediction"]!=label
                            or any(not math.isclose(scores[k],cam["model_scores"][k],abs_tol=1e-5,rel_tol=1e-5) for k in scores)):
                        result["gradcam"]=branch("inconsistent_with_classifier",warning="Visualization not linked as evidence.")
                    else:
                        result["gradcam"]=branch(cam["heatmap_status"],target_class=cam["target_class"],
                            target_layer=cam["target_layer"],native_heatmap_shape=cam["native_heatmap_shape"],
                            crop_geometry=cam["crop_geometry"],metadata_path="gradcam/result.json",
                            comparison_path="gradcam/comparison.png",overlay_path="gradcam/overlay.png",
                            warning=cam["warning"])
                except Exception as exc:
                    result["gradcam"]=error(exc,"gradcam_unavailable")
        if vlm_bundle is not None:
            try:
                result["vlm"]=import_vlm(vlm_bundle,image_sha,validated.size)
            except Exception as exc:
                result["vlm"]=error(exc,"rejected_bundle")
    return result

def clinical_analysis(draft=None,review=None,original=None,proposals=None,context=None):
    if draft is None and review is None and context is None and original is None and proposals is None:
        return {"clinical":branch("not_supplied"),"llm":branch("not_requested"),"rag":branch("not_run")}
    if draft is None or review is None:
        return {"clinical":branch("review_required"),"llm":branch("not_reviewed"),"rag":branch("not_run")}
    try:
        c=confirm_case(draft,review)
        if context is not None and digest(context)!=digest(c):
            raise ValueError("Context differs from review.")
        if (original is None)!=(proposals is None):
            raise ValueError("Both LLM artifacts must be supplied.")
        p=reviewed_provenance(original,proposals,draft,review) if original is not None else branch("not_requested")
    except (ValueError,KeyError,TypeError,AttributeError) as exc:
        return {"clinical":error(exc,"review_rejected"),"llm":branch("not_verified"),"rag":branch("not_run")}
    try:
        corpus=load_corpus()
        rag=run_assessment(c,draft,review,corpus,build_index(corpus))
    except Exception as exc:
        rag=error(exc,"retrieval_unavailable")
    return {"clinical":{"status":c["status"],"context":c},"llm":p,"rag":rag}

def assemble(image,clinical,declared_modality,case_id):
    c=clinical["clinical"].get("context")
    classifier=image["classifier"]
    relation=c["image_case_relation"] if c else "no_clinical_context"
    pairing="no_clinical_context" if not c else ("no_image" if image["input"]["status"]=="not_supplied" else "unlinked_or_unverified")
    if c and image["input"]["status"]=="validated_declared_modality" and (c["modality"]!=declared_modality or relation=="no_image"):
        pairing="incompatible_declared_context"
    concerns=[]
    if c:
        for row in c["symptoms"]:
            s=row["symptom"]
            if s["presence"]!="absent":
                concerns.append({"candidate_id":row["candidate_id"],"concept":s["concept"],"presence":s["presence"],
                                 "site":s["site"],"laterality":s["laterality"],"duration":s["duration"],
                                 "severity":s["severity"],"progression":s["progression"]})
    flags=[]
    if classifier.get("experimental_prediction")=="benign" and (concerns or (c and c["unresolved_candidates"])):
        flags.append("benign_patch_prediction_does_not_resolve_documented_clinical_concerns")
    if pairing=="incompatible_declared_context":
        flags.append("image_and_context_declarations_incompatible")
    elif pairing=="unlinked_or_unverified":
        flags.append("image_and_clinical_context_not_verified_as_same_case")
    if classifier.get("uncertainty",{}).get("status")=="uncertain_abstain":
        flags.append("classifier_review_threshold_not_met")
    if image["classifier"]["status"]!="available" or image["gradcam"]["status"]!="available" or image["vlm"]["status"]!="answered":
        flags.append("one_or_more_image_components_unavailable_or_abstained")
    if clinical["rag"].get("status")!="evidence_retrieved":
        flags.append("medical_evidence_incomplete_or_unavailable")
    if c and (c["unresolved_candidates"] or c["conflicts"] or c["history_conflicts"]):
        flags.append("clinical_context_requires_review")
    # Report states distinguish available branches; no combined disease conclusion.
    has_image=classifier["status"]=="available" or image["vlm"]["status"]=="answered"
    has_clinical=c is not None
    if not has_image and not has_clinical:
        status="no_assessment_available"
    elif has_image and has_clinical:
        status="independent_branches_available_review_required"
    elif has_image:
        status="image_only_review"
    else:
        status="clinical_only_review"
    return {"schema_version":SCHEMA,"status":status,"research_case_id":case_id,"data_mode":"synthetic_research",
            "declared_image_modality":declared_modality,"image_case_relation":relation,
            "pairing_status":pairing,"image_analysis":image,"clinical_analysis":clinical["clinical"],
            "llm_symptom_analysis":clinical["llm"],"medical_evidence":clinical["rag"],
            "review":{"clinical_concerns":concerns,"flags":flags,
                      "unresolved_candidates":c["unresolved_candidates"] if c else [],
                      "symptom_conflicts":c["conflicts"] if c else [],"history_conflicts":c["history_conflicts"] if c else [],
                      "missing_fields":c["missing_fields"] if c else ["clinical_context"],
                      "final_clinical_interpretation":None,"clinician_review_required":True},
            "warning":"Independent research evidence only. No fused disease probability, diagnosis, treatment, triage or test recommendations. Benign patch classification cannot exclude cancer. No real patient records or verified image-history pairing.",
            "limitations":["Image scores are uncalibrated and independent of clinical context.",
                "MedGemma image descriptions and text-extraction suggestions are not clinically validated.",
                "Clinical data is fictional; simulated review is not verified professional review.",
                "RAG is narrow US educational information, not a clinical guideline.",
                "No trained multimodal predictive fusion. Unsupported modalities are not analyzed."]}

def run_pipeline(output,case_id,modality=MODALITY,image=None,checkpoint=None,vlm_bundle=None,
                 draft=None,review=None,original=None,proposals=None,context=None):
    import re
    if not isinstance(case_id,str) or not re.fullmatch(r"SYN-[A-Z0-9-]{1,40}",case_id):
        raise ValueError("Use a synthetic case ID.")
    output=Path(output)
    output.mkdir(parents=True,exist_ok=False)
    # Independent calls; even if one fails, preserve the other.
    img=image_analysis(image,checkpoint,output,modality,vlm_bundle)
    clinical=clinical_analysis(draft,review,original,proposals,context)
    c=clinical["clinical"].get("context")
    if c and c["case_id"]!=case_id:
        clinical={"clinical":branch("case_id_mismatch"),"llm":branch("not_verified"),"rag":branch("not_run")}
    return assemble(img,clinical,modality,case_id)
