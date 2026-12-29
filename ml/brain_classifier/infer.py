"""CPU frozen-checkpoint slice classification and Grad-CAM; research only."""
import math
from pathlib import Path
import numpy as np
from PIL import Image
from .common import *

def registry(root):
    from .train import evaluate_probs,gate
    root=Path(root);b=read_json(root/"bundle.json");m=read_json(root/"manifest.json");e=read_json(root/"evaluation.json")
    if b.get("schema_version")!=SCHEMA or b.get("dataset_doi")!=DOI or b.get("clinical_validation") is not False or b.get("bundle_sha256")!=digest({k:v for k,v in b.items() if k!="bundle_sha256"}):raise ValueError("Invalid bundle.")
    if set(b["files"])!={"best.pt","manifest.json","evaluation.json"}:raise ValueError("Incomplete bundle.")
    for f,h in b["files"].items():
        p=root/f
        if not p.is_file() or p.is_symlink() or p.stat().st_size>80*1024**2 or sha_file(p)!=h:raise ValueError("Bundle file changed.")
    audit_manifest(m)
    if e.get("schema_version")!=SCHEMA or e.get("dataset_doi")!=DOI or e.get("manifest_sha256")!=m["manifest_sha256"] or b.get("manifest_sha256")!=m["manifest_sha256"] or e.get("checkpoint_sha256")!=b["files"]["best.pt"]:
        raise ValueError("Artifact bindings mismatch.")
    T=e["temperature"]
    if not isinstance(T,(float,int)) or not math.isfinite(T) or not .5<=T<=3.:raise ValueError("Invalid temperature.")
    preds=e["test_predictions"];rows=m["splits"]["test"]
    if [r["slice_id"] for r in preds]!=[r["slice_id"] for r in rows]:raise ValueError("Test rows differ.")
    probs=np.asarray([r["scores"] for r in preds],dtype=float)
    if probs.shape!=(len(rows),3) or not np.isfinite(probs).all() or np.any(probs<=0) or not np.allclose(probs.sum(1),1.,atol=1e-6):raise ValueError("Invalid scores.")
    # Recompute all metrics from frozen test rows and scores, not just success flag.
    recalculated=evaluate_probs(rows,probs)
    def same(a,b):
        if isinstance(a,dict):return isinstance(b,dict) and a.keys()==b.keys() and all(same(v,b[k]) for k,v in a.items())
        if isinstance(a,list):return isinstance(b,list) and len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
        if isinstance(a,float):return isinstance(b,(int,float)) and math.isclose(a,b,rel_tol=1e-10,abs_tol=1e-12)
        return a==b
    if not same(recalculated,e["test"]):raise ValueError("Evaluation metrics do not match frozen rows.")
    if e["research_gate"]!={**GATE,"passed":gate(recalculated),"clinical_validation":False} or b.get("research_gate_passed") is not True or not gate(recalculated):
        raise ValueError("Frozen research gate did not pass.")
    return m,e,b

def load_model(root,m,e):
    import torch
    ck=torch.load(Path(root)/"best.pt",map_location="cpu",weights_only=True)
    if (ck.get("schema_version")!=SCHEMA or ck.get("architecture")!=ARCH or ck.get("classes")!=CLASSES or ck.get("preprocess")!=PREPROCESS or
        ck.get("manifest_sha256")!=m["manifest_sha256"] or ck.get("epoch")!=e["checkpoint_epoch"]):raise ValueError("Checkpoint metadata mismatch.")
    model=make_model(False);model.load_state_dict(ck["state_dict"],strict=True);model.eval();return model

def infer(image,root,mode,output,validated=None):
    import torch
    import torch.nn.functional as F
    m,e,b=validated or registry(root)
    a=read_png(image);review=match_input(a,m,mode)
    model=load_model(root,m,e)
    if sha_file(Path(root)/"best.pt")!=b["files"]["best.pt"]:raise ValueError("Checkpoint changed during load.")
    x=tensor(a).unsqueeze(0).requires_grad_(True)
    activation=[];gradient=[]
    def hook(module,args,out):
        activation.append(out)
        out.register_hook(lambda grad:gradient.append(grad))
    handle=model.features[-1].register_forward_hook(hook)
    try:
        logits=model(x);scores=torch.softmax(logits/e["temperature"],dim=1)[0].detach().cpu().numpy()
        if not np.isfinite(scores).all():raise ValueError("Nonfinite scores.")
        top=int(scores.argmax());model.zero_grad();logits[0,top].backward()
        cam=(gradient[0].mean(dim=(2,3),keepdim=True)*activation[0]).sum(1,keepdim=True).relu()
        cam=F.interpolate(cam,size=(512,512),mode="bilinear",align_corners=False)[0,0].detach().numpy()
        if not np.isfinite(cam).all():raise ValueError("Nonfinite explanation.")
    finally:handle.remove()
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    cam_available=float(cam.max())>1e-12
    if cam_available:
        heat=cam/cam.max();rgb=np.repeat(a[:,:,None],3,axis=2).astype(float)
        # A bounded model-evidence visualization, not a segmentation.
        color=np.stack([heat*255,np.zeros_like(heat),np.zeros_like(heat)],axis=-1)
        overlay=(rgb*(1-.5*heat[:,:,None])+color*.5*heat[:,:,None]).clip(0,255).astype(np.uint8)
        Image.fromarray(overlay).save(output/"gradcam.png")
    # Only retain the derived normalized grayscale display, not upload metadata.
    Image.fromarray(a).save(output/"preview.png")
    accepted=float(scores[top])>=THRESHOLD
    return {"schema_version":SCHEMA,"status":"research_review_required","declared_modality":"brain_t1ce_2d_slice",
            "input_review":review,"classifier":{"architecture":"EfficientNet-B0","status":"score_above_review_threshold" if accepted else "abstained_low_score",
              "experimental_prediction":CLASSES[top] if accepted else None,"model_scores":{c:float(v) for c,v in zip(CLASSES,scores)},"top_score_class":CLASSES[top],
              "review_threshold":THRESHOLD,"temperature":e["temperature"],"checkpoint_sha256":b["files"]["best.pt"],"manifest_sha256":m["manifest_sha256"]},
            "explainability":{"status":"available" if cam_available else "no_positive_cam","target_class":CLASSES[top],"warning":"Grad-CAM shows coarse class evidence, not tumor boundaries."},
            "medical_evidence":{"status":"not_linked_to_independent_slice_classifier"},"clinical_validation":False,"clinical_review_required":True,"warning":WARNING}
