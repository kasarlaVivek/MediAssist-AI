"""Phase 8.2.2 CPU-only display-pixel audit of the frozen MRI VLM outputs."""
import argparse
import json
import math
from pathlib import Path
import shutil

import cv2
import numpy as np
from PIL import Image
from .data import CHANNELS, local_file, read_json, sha_file, write_json
from .run import fresh_dir
from .vlm import QUESTIONS
from .vlm_refined import PROTOCOL as SOURCE_PROTOCOL, summary

PROTOCOL="phase8.2.2-mri-hybrid-v1"
# Fixed developer demonstration thresholds, not trained or clinically validated.
POLICY={"foreground_min_intensity":8,"minimum_pixels_per_half":128,
        "minimum_mirrored_pairs":128,"minimum_mirrored_coverage":.65,
        "large_pixel_difference":48,"strong_mean_delta":15,
        "strong_histogram_tv":.20,"strong_pair_mae":20,"strong_large_difference_fraction":.20,
        "low_mean_delta":3,"low_histogram_tv":.10,"low_pair_mae":5}
WARNING=("Research display-pixel audit only. Measurements depend on image windowing, alignment, "
         "background exclusion and heuristic thresholds. No medical interpretation, anatomical side, "
         "disease presence/absence, diagnosis, confidence or clinical validation. Human review required.")

def measure(image):
    """Compare the two DISPLAY halves of a grayscale PNG, not brain anatomy."""
    a=np.asarray(image)
    if a.ndim!=3 or a.shape[2]!=3 or not np.array_equal(a[:,:,0],a[:,:,1]) or not np.array_equal(a[:,:,0],a[:,:,2]):
        raise ValueError("Expected equal grayscale RGB channels.")
    g=a[:,:,0]
    h,w=g.shape
    if not 16<=h<=512 or not 16<=w<=512:
        raise ValueError("Invalid rendered slice dimensions.")
    foreground=(g>=POLICY["foreground_min_intensity"]).astype(np.uint8)
    labels,_,stats,_=cv2.connectedComponentsWithStats(foreground,connectivity=8)
    areas=stats[1:,cv2.CC_STAT_AREA]
    count=int(foreground.sum())
    largest=int(areas.max()) if len(areas) else 0
    # Outer contours are pixel topology only. Do not equate an external contour
    # with a visually clear anatomical boundary or U-Net segmentation.
    contours,_=cv2.findContours(foreground,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    shape={"display_foreground_pixels":count,"component_count":labels-1,
           "largest_component_fraction":largest/count if count else None,
           "external_contour_count":len(contours),
           "outline_interpretation":"not_automatically_adjudicated"}
    n=w//2
    left=g[:,:n].astype(np.float64)
    right=g[:,-n:][:,::-1].astype(np.float64)
    lm=left>=POLICY["foreground_min_intensity"]
    rm=right>=POLICY["foreground_min_intensity"]
    paired=lm&rm
    lcount,rcount,pcount=int(lm.sum()),int(rm.sum()),int(paired.sum())
    union=int((lm|rm).sum())
    coverage=pcount/union if union else 0.
    result={"display_shape":[h,w],"display_left_foreground_pixels":lcount,
            "display_right_foreground_pixels":rcount,"mirrored_pair_count":pcount,
            "mirrored_foreground_coverage":coverage,"outline_metrics":shape,
            "method":"fixed display midpoint; exclude low-intensity pixels, skip odd center column; no spatial registration"}
    if (min(lcount,rcount)<POLICY["minimum_pixels_per_half"] or pcount<POLICY["minimum_mirrored_pairs"]
        or coverage<POLICY["minimum_mirrored_coverage"]):
        return {**result,"proxy":"indeterminate","reason":"insufficient paired display foreground"}
    lvals,rvals=left[lm],right[rm]
    delta=abs(float(lvals.mean()-rvals.mean()))
    hist1=np.histogram(lvals,bins=np.arange(0,257,16))[0]/lcount
    hist2=np.histogram(rvals,bins=np.arange(0,257,16))[0]/rcount
    tv=float(np.abs(hist1-hist2).sum()/2)
    diff=np.abs(left[paired]-right[paired])
    mae=float(diff.mean())
    large=float((diff>=POLICY["large_pixel_difference"]).mean())
    strong=(delta>=POLICY["strong_mean_delta"] and tv>=POLICY["strong_histogram_tv"]) or (
        mae>=POLICY["strong_pair_mae"] and large>=POLICY["strong_large_difference_fraction"])
    weak=delta<=POLICY["low_mean_delta"] and tv<=POLICY["low_histogram_tv"] and mae<=POLICY["low_pair_mae"]
    return {**result,"display_left_mean":float(lvals.mean()),"display_right_mean":float(rvals.mean()),
            "absolute_mean_delta":delta,"histogram_total_variation":tv,"mirrored_pixel_mae":mae,
            "mirrored_large_difference_fraction":large,"proxy":"strong_display_difference" if strong else
            "low_display_difference" if weak else "indeterminate",
            "reason":"fixed developer heuristic; not a medical or visual ground-truth label"}

def adjudicate(observation,metrics):
    """Preserve original proposal; never auto-accept, repair or replace it."""
    q,p=observation["question_id"],observation["proposal"]
    out={"question_id":q,"original_status":observation["status"],"original_proposal":p,
         "human_review_required":True,"verified_observation":None}
    if observation["status"]!="pending_review":
        return {**out,"audit_status":"no_model_proposal","reason":"model abstained or votes unresolved"}
    if q=="outline":
        return {**out,"audit_status":"manual_review_only","reason":"connected-component measurements cannot establish a visually continuous anatomical outline"}
    proxy=metrics["proxy"]
    conflict=(p=="no_clear_visible_difference" and proxy=="strong_display_difference") or (
        p=="visible_difference" and proxy=="low_display_difference")
    if conflict:
        status="proxy_conflict"
    elif proxy=="indeterminate":
        status="indeterminate"
    else:
        status="proxy_consistent_unverified"
    return {**out,"audit_status":status,"proxy":proxy,"reason":"comparison of descriptive claim with a display-pixel proxy only"}

def validate_observation(o):
    q=o["question_id"]
    prompt,yes,no=QUESTIONS[q]
    if o["question"]!=prompt or len(o["votes"])!=2:
        raise ValueError("Unexpected frozen question or vote count.")
    vals=[]
    for i,v in enumerate(o["votes"]):
        mapping={"A":no if i else yes,"B":yes if i else no,"U":"unknown"}
        if v["mapping"]!=mapping or not 1<=len(v["attempts"])<=2:
            raise ValueError("Invalid vote mapping or attempts.")
        accepted=[a for a in v["attempts"] if a["status"]=="accepted"]
        if accepted:
            if len(accepted)!=1 or accepted[0] is not v["attempts"][-1]:
                raise ValueError("Invalid accepted attempt sequence.")
            a=accepted[0]
            meta=a["model"]
            if (a["response"] not in mapping or meta.get("constrained") is not True or
                meta.get("termination_reason")!="choice_eos" or meta.get("token_limit_reached") is not False):
                raise ValueError("Invalid accepted response.")
            value=mapping[a["response"]]
            if v["status"]!="completed" or v["mapped"]!=value:
                raise ValueError("Vote result differs from response.")
        else:
            value=None
            if v["status"]!="unresolved" or v["mapped"] is not None:
                raise ValueError("Invalid unresolved vote.")
        vals.append(value)
    proposal=vals[0] if vals[0] is not None and vals[0]==vals[1] else None
    status="model_abstained" if proposal=="unknown" else "pending_review" if proposal else "unresolved"
    if o["proposal"]!=proposal or o["status"]!=status:
        raise ValueError("Proposal differs from original votes.")

def load_inputs(observations,images,inference):
    report,r=read_json(observations),read_json(inference)
    if report.get("schema_version")!=SOURCE_PROTOCOL or report.get("review_required") is not True or report.get("clinical_validation") is not False:
        raise ValueError("Expected unreviewed Phase 8.2.1 research report.")
    p=report["provenance"]
    if (r.get("schema_version")!="phase8.1-inference-v1" or r.get("declared_modality")!="brain_mri" or
        r.get("channels")!=CHANNELS or p["inference_sha256"]!=sha_file(inference) or
        any(p[k]!=r[l] for k,l in (("image_sha256","input_sha256"),("checkpoint_sha256","checkpoint_sha256"),("manifest_sha256","manifest_sha256")))):
        raise ValueError("Phase 8.1 inference and VLM provenance differ.")
    z=r["preview_axial_index"]
    shape=r["canonical_shape"]
    if len(shape)!=3 or not all(type(x)==int and 0<x<=512 for x in shape) or type(z)!=int or not 0<=z<shape[2]:
        raise ValueError("Invalid MRI grid.")
    expected={(i,c) for i in {shape[2]//2,z} for c in ("FLAIR","T2w")}
    seen=set()
    inputs=[]
    for row in report["records"]:
        key=(row["axial_index"],row["sequence"])
        name=f"axial_{key[0]}_{key[1]}.png"
        if key not in expected or key in seen or row["image"]!=name:
            raise ValueError("Unexpected or duplicate slice.")
        seen.add(key)
        path=local_file(images,name)
        if path.stat().st_size>4*1024*1024 or sha_file(path)!=row["image_sha256"]:
            raise ValueError("Original PNG bytes do not match Phase 8.2.1: "+name)
        with Image.open(path) as im:
            if im.format!="PNG" or im.mode!="RGB" or not all(16<=d<=512 for d in im.size):
                raise ValueError("Invalid original PNG format.")
            metrics=measure(im)
        if len(row["observations"])!=len(QUESTIONS) or {o["question_id"] for o in row["observations"]}!=set(QUESTIONS):
            raise ValueError("Unexpected observation set.")
        for o in row["observations"]: validate_observation(o)
        inputs.append((row,path,metrics))
    if seen!=expected or report["summary"]!=summary(report["records"]):
        raise ValueError("Incomplete slice set or inconsistent source summary.")
    vox=r["predicted_foreground_voxels"]
    if type(vox)!=int or not 0<=vox<=math.prod(shape):
        raise ValueError("Invalid reported segmentation count.")
    return report,r,inputs

def run(observations,images,inference,output):
    report,r,inputs=load_inputs(observations,images,inference)
    output=fresh_dir(output)
    records=[]
    for row,path,metrics in inputs:
        shutil.copyfile(path,output/row["image"])
        records.append({"image":row["image"],"image_sha256":row["image_sha256"],"sequence":row["sequence"],
                        "axial_index":row["axial_index"],"display_window":row["display_window"],
                        "metrics":metrics,"audits":[adjudicate(o,metrics) for o in row["observations"]]})
    audits=[a for row in records for a in row["audits"]]
    statuses=("proxy_conflict","proxy_consistent_unverified","indeterminate","manual_review_only","no_model_proposal")
    counts={s:sum(a["audit_status"]==s for a in audits) for s in statuses}
    result={"schema_version":PROTOCOL,"status":"review_required","review_required":True,"clinical_validation":False,
        "warning":WARNING,"source_observations_sha256":sha_file(observations),"source_inference_sha256":sha_file(inference),
        "provenance":report["provenance"],"policy":POLICY,"records":records,
        "segmentation_context":{"predicted_foreground_voxels_reported":r["predicted_foreground_voxels"],"canonical_shape":r["canonical_shape"],
            "source":"Phase 8.1 inference report; mask not independently measured in this audit","region_includes_edema":True},
        "summary":{"audits":len(audits),**counts,"auto_accepted":0,"factuality_evaluated":False},
        "engineering_gate":{"source_report_and_original_png_hashes_match":True,"every_observation_audited":True,
                            "original_proposals_preserved":True,"clinical_validation":False}}
    write_json(output/"hybrid_observations.json",result)
    shutil.copyfile(observations,output/"source_vlm_observations.json")
    shutil.copyfile(inference,output/"source_inference.json")
    write_json(output/"hybrid_review_template.json",{"schema_version":"phase8.2.2-review-v1",
        "hybrid_observations_sha256":sha_file(output/"hybrid_observations.json"),
        "reviewer_mode":"research_review","decisions":[{"image":row["image"],"question_id":a["question_id"],"decision":"unreviewed"}
              for row in records for a in row["audits"]]})
    return result

def review_summary(folder,review,output):
    folder=Path(folder)
    report_path=folder/"hybrid_observations.json"
    report,decisions=read_json(report_path),read_json(review)
    if (report.get("schema_version")!=PROTOCOL or decisions.get("schema_version")!="phase8.2.2-review-v1" or
        decisions.get("hybrid_observations_sha256")!=sha_file(report_path) or decisions.get("reviewer_mode")!="research_review"):
        raise ValueError("Review does not match hybrid report.")
    expected=set()
    for row in report["records"]:
        name=f"axial_{row['axial_index']}_{row['sequence']}.png"
        if name!=row["image"] or row["sequence"] not in ("FLAIR","T2w") or sha_file(local_file(folder,name))!=row["image_sha256"]:
            raise ValueError("Original PNG altered.")
        expected.update((name,a["question_id"]) for a in row["audits"])
    if (sha_file(folder/"source_vlm_observations.json")!=report["source_observations_sha256"] or
        sha_file(folder/"source_inference.json")!=report["source_inference_sha256"]):
        raise ValueError("Source reports changed.")
    values={}
    labels=("accept","reject","uncertain","unreviewed")
    for d in decisions["decisions"]:
        key=(d["image"],d["question_id"])
        if key not in expected or key in values or d["decision"] not in labels:
            raise ValueError("Invalid or duplicate review decision.")
        values[key]=d["decision"]
    if set(values)!=expected:
        raise ValueError("Review must cover all audited observations.")
    counts={v:list(values.values()).count(v) for v in labels}
    result={"schema_version":"phase8.2.2-review-summary-v1","status":"review_complete" if expected and not counts["unreviewed"] else "review_incomplete",
            "hybrid_observations_sha256":sha_file(report_path),"review_sha256":sha_file(review),
            "counts":counts,"clinical_validation":False,"warning":WARNING}
    with Path(output).open("x",encoding="utf-8") as f:json.dump(result,f,indent=2,allow_nan=False)
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="command",required=True)
    a=sub.add_parser("audit")
    for k in ("observations","images","inference","output"):a.add_argument("--"+k,required=True)
    b=sub.add_parser("review-summary")
    for k in ("folder","review","output"):b.add_argument("--"+k,required=True)
    args=vars(p.parse_args());command=args.pop("command")
    result=run(**args)["summary"] if command=="audit" else review_summary(**args)
    print(json.dumps(result,indent=2))

if __name__=="__main__": main()
