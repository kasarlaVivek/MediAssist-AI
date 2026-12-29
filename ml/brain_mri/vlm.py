"""Phase 8.2: bounded, independent visual observations on authorized MSD slices."""
import argparse
import json
import re
import shutil
import tarfile
from pathlib import Path

import numpy as np
from PIL import Image

from .data import DATASET, CHANNELS, load_manifest, local_file, read_json, read_volume, sha_file, voxel_sha, write_json, ROOT_NAME
from .run import fresh_dir
from ml.vlm.adapter import MedGemma, read_config

WARNING = "Research-only image appearance observations, not diagnosis, anatomical localization, or tumor classification. Human factuality review required."
QUESTIONS = {
    "brightness_pattern": ("Do the visible grayscale intensities differ across the two halves of the image?", "visible_difference", "no_clear_visible_difference"),
    "outline": ("Is a roughly continuous outer outline visible around the central structure?", "outline_visible", "outline_not_clear"),
}
PROTOCOL = "phase8.2-mri-visual-v1"

def source_from_archive(archive, manifest, output):
    """Extract just the original first held-out image and metadata, never labels."""
    m = read_json(manifest)
    row = m["splits"]["test"][0]
    if not re.fullmatch(r"imagesTr/BRATS_[0-9]+\.nii\.gz", row["image"]):
        raise ValueError("Unexpected source path.")
    targets = {"dataset.json": m["metadata_sha256"], row["image"]: row["image_sha256"]}
    output = fresh_dir(output)
    try:
        with tarfile.open(archive, "r:*") as tar:
            for name, expected in targets.items():
                matches = [i for i in tar.getmembers() if i.name == ROOT_NAME+"/"+name]
                if len(matches)!=1 or not matches[0].isfile() or not 0 < matches[0].size <= (2**20*512 if name != "dataset.json" else 2**20*2):
                    raise ValueError("Missing, duplicate or invalid archive member.")
                dest = output/name
                dest.parent.mkdir(exist_ok=True)
                with tar.extractfile(matches[0]) as src, dest.open("xb") as dst:
                    shutil.copyfileobj(src, dst)
                if sha_file(dest)!=expected:
                    raise ValueError("Archive bytes do not match frozen manifest.")
        load_manifest(output, manifest, verify_files=False)
    except BaseException:
        shutil.rmtree(output)
        raise
    return output/row["image"]

def verify_source(root, manifest, checkpoint, evaluation, inference):
    m = load_manifest(root, manifest, verify_files=False)
    row = m["splits"]["test"][0]
    e, r = read_json(evaluation), read_json(inference)
    ck = sha_file(checkpoint)
    # Check the recorded research gate independently; hashes are not authentication.
    score = e["metrics"]
    if (e.get("schema_version")!="phase8.1-evaluation-v1" or
        r.get("schema_version")!="phase8.1-inference-v1" or
        e.get("split")!="internal_held_out_test" or
        e.get("dataset")!=DATASET or r.get("dataset")!=DATASET or
        e.get("research_gate",{}).get("passed") is not True or
        e.get("research_gate",{}).get("clinical_validation") is not False or
        score["volumes"]!=len(m["splits"]["test"]) or score["volumes"]<8 or
        not .6<=score["mean"]["dice"]<=1 or not .6<=score["median_dice"]<=1 or
        not .5<=score["mean"]["foreground_recall"]<=1 or score["empty_predictions"]!=0 or
        e.get("checkpoint_epoch")!=r.get("checkpoint_epoch") or
        any(a.get("checkpoint_sha256")!=ck or a.get("manifest_sha256")!=m["manifest_sha256"] for a in (e,r))):
        raise ValueError("Phase 8.1 research gate or provenance check failed.")
    img=local_file(root,row["image"])
    if sha_file(img)!=row["image_sha256"] or r.get("input_sha256")!=row["image_sha256"]:
        raise ValueError("Inference must belong to the frozen first held-out image.")
    x,_,_=read_volume(img)
    if list(x.shape)!=row["shape"] or voxel_sha(x)!=row["voxel_sha256"]:
        raise ValueError("Decoded input differs from manifest.")
    z=r["preview_axial_index"]
    if (r.get("declared_modality")!="brain_mri" or r.get("channels")!=CHANNELS or
        r.get("canonical_shape")!=list(x.shape[:3]) or type(z)!=int or not 0<=z<x.shape[2] or
        r.get("review_required") is not True):
        raise ValueError("Invalid inference geometry or modality.")
    return x, z, {"subject_id":row["subject_id"],"image_sha256":row["image_sha256"],
        "manifest_sha256":m["manifest_sha256"],"checkpoint_sha256":ck,
        "evaluation_sha256":sha_file(evaluation),"inference_sha256":sha_file(inference)}

def render_slice(x,z,channel):
    """Canonical axial plane; deterministic nonzero 1st–99th percentile window per volume."""
    data=x[:,:,:,channel]
    lo,hi=np.percentile(data[data!=0],[1,99])
    if not hi>lo:
        raise ValueError("Invalid display window.")
    plane=data[:,:,z].T[::-1,:]
    arr=(np.clip((plane-lo)/(hi-lo),0,1)*255).astype(np.uint8)
    arr[plane==0]=0
    image=Image.fromarray(arr).convert("RGB")
    # Preserve aspect ratio and full plane, no crop, no overlay or mask.
    image.thumbnail((512,512))
    return image, [float(lo),float(hi)]

def observe(adapter,image,question):
    prompt,yes,no=QUESTIONS[question]
    votes=[]
    for reverse in (False,True):
        mapping={"A":no if reverse else yes,"B":yes if reverse else no,"U":"unknown"}
        labels={"visible_difference":"visible difference", "no_clear_visible_difference":"no clear visible difference",
                "outline_visible":"outline visible", "outline_not_clear":"outline not clear"}
        query=(f"Look only at the rendered pixels. {prompt} Choose A: {labels[mapping['A']]}; "
               f"B: {labels[mapping['B']]}; U: uncertain. Return exactly A, B, or U. No explanation or clinical interpretation.")
        try:
            raw,meta=adapter.generate(image,query,max_new_tokens=16)
            token=raw.strip() if isinstance(raw,str) and len(raw)<=20 else ""
            value=mapping.get(token) if not meta.get("token_limit_reached",True) else None
            votes.append({"response":token if token in mapping else None,"mapped":value,
                          "status":"completed" if value else "rejected","model":meta})
        except Exception:
            votes.append({"response":None,"mapped":None,"status":"generation_failed"})
    if all(v["status"]=="completed" for v in votes) and votes[0]["mapped"]==votes[1]["mapped"]:
        proposal=votes[0]["mapped"]
        status="pending_review" if proposal!="unknown" else "model_abstained"
    else:
        proposal=None
        status="unresolved"
    return {"question_id":question,"question":prompt,"status":status,"proposal":proposal,"votes":votes}

def run(root,manifest,checkpoint,evaluation,inference,output,adapter=None):
    x,z,provenance=verify_source(root,manifest,checkpoint,evaluation,inference)
    if adapter is None:
        adapter=MedGemma(read_config()).load()
    output=fresh_dir(output)
    rows=[]
    for index in sorted({x.shape[2]//2,z}):
        for c in (0,3):  # FLAIR and T2w, not the overlay or ground truth
            image,window=render_slice(x,index,c)
            name=f"axial_{index}_{CHANNELS[c]}.png"
            path=output/name
            image.save(path)
            rows.append({"axial_index":index,"sequence":CHANNELS[c],"display_window":window,
                         "image":name,"image_sha256":sha_file(path),
                         "observations":[observe(adapter,image,q) for q in QUESTIONS]})
    obs=[o for row in rows for o in row["observations"]]
    report={"schema_version":PROTOCOL,"status":"review_required","provenance":provenance,
            "review_required":True,"clinical_validation":False,"warning":WARNING,
            "selection":"central axial index and Phase 8.1 predicted-area preview index, deduplicated",
            "records":rows,"summary":{"observations":len(obs),"pending_review":sum(o["status"]=="pending_review" for o in obs),
                "abstained":sum(o["status"]=="model_abstained" for o in obs),"unresolved":sum(o["status"]=="unresolved" for o in obs),
                "factuality_evaluated":False}}
    write_json(output/"vlm_observations.json",report)
    write_json(output/"review_template.json",{"schema_version":"phase8.2-review-v1",
        "observations_sha256":sha_file(output/"vlm_observations.json"),"reviewer_mode":"research_review",
        "decisions":[{"image":row["image"],"question_id":o["question_id"],"decision":"unreviewed"}
                     for row in rows for o in row["observations"] if o["status"]=="pending_review"]})
    return report

def review_summary(folder,review,output):
    """Validate explicit human review decisions against the original rendered inputs."""
    folder=Path(folder)
    report_path=folder/"vlm_observations.json"
    report,decision=read_json(report_path),read_json(review)
    if (report.get("schema_version") not in {PROTOCOL,"phase8.2.1-mri-visual-v2"} or
        decision.get("schema_version")!="phase8.2-review-v1" or
        decision.get("observations_sha256")!=sha_file(report_path) or
        decision.get("reviewer_mode")!="research_review"):
        raise ValueError("Review does not match the generated report.")
    expected=set()
    for row in report["records"]:
        name=row["image"]
        if not re.fullmatch(r"axial_[0-9]+_(FLAIR|T2w)\.png",name) or sha_file(local_file(folder,name))!=row["image_sha256"]:
            raise ValueError("Missing or modified observation image.")
        expected.update((name,o["question_id"]) for o in row["observations"] if o["status"]=="pending_review")
    resolved={}
    for d in decision["decisions"]:
        key=(d["image"],d["question_id"])
        if key not in expected or key in resolved or d["decision"] not in {"accept","reject","uncertain","unreviewed"}:
            raise ValueError("Unexpected, duplicate or invalid review decision.")
        resolved[key]=d["decision"]
    if set(resolved)!=expected:
        raise ValueError("Review must cover every pending observation.")
    counts={v:list(resolved.values()).count(v) for v in ("accept","reject","uncertain","unreviewed")}
    result={"schema_version":"phase8.2-reviewed-summary-v1","status":"review_complete" if expected and not counts["unreviewed"] else "review_incomplete",
            "observations_sha256":sha_file(report_path),"review_sha256":sha_file(review),"counts":counts,
            "model_abstained":report["summary"]["abstained"],"unresolved":report["summary"]["unresolved"],
            "review_required":True,"clinical_validation":False,"warning":WARNING}
    with Path(output).open("x",encoding="utf-8") as f:
        json.dump(result,f,indent=2,allow_nan=False)
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="command",required=True)
    extract=sub.add_parser("extract-sample")
    for k in ("archive","manifest","output"): extract.add_argument("--"+k,required=True)
    r=sub.add_parser("observe")
    for k in ("root","manifest","checkpoint","evaluation","inference","output"): r.add_argument("--"+k,required=True)
    v=sub.add_parser("review-summary")
    for k in ("folder","review","output"): v.add_argument("--"+k,required=True)
    args=vars(p.parse_args());command=args.pop("command")
    if command=="extract-sample": print(source_from_archive(**args))
    elif command=="review-summary": print(json.dumps(review_summary(**args),indent=2))
    else: print(json.dumps(run(**args)["summary"],indent=2))
if __name__=="__main__":
    main()
