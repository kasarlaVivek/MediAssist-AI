"""Frozen Phase 8.6 check on extra MSD labeled volumes, not external validation."""
import argparse
import json
import random
import shutil
import tarfile
from pathlib import Path
from tempfile import TemporaryDirectory
from . import compatible as compat, run
from .data import (read_json,sha_file,digest,metadata_cases,read_volume,resized,
                   ROOT_NAME,FILE_RE,DATASET,PREPROCESS,write_json)

# Same frozen user run as Phase 8.5 API.
CHECKPOINT_SHA="a4017d64584db2a2eb1177d26d6e37e3d1ee2026ebc5d38c64bab87e75c9188e"
MANIFEST_SHA="994dfc613bc42b59505879922864de993fb6dd436cef9861d208271b6e2d7fe1"
ARCHIVE_SHA="d423911308d2ae5396d9c6bf4fad2b68cfde2dd09044269da9c0d639c22753c4"
COUNT=8
SEED=86

def select(meta,manifest):
    candidates=metadata_cases(meta)
    known={r["subject_id"]+".nii.gz" for rows in manifest["splits"].values() for r in rows}
    pool=sorted(set(candidates)-known)
    if len(pool)<COUNT:raise ValueError("Not enough unused labeled volumes.")
    return sorted(random.Random(SEED).sample(pool,COUNT))

def evaluate(args):
    from .model import predict,volume_metrics
    m=read_json(args.manifest)
    if m.get("manifest_sha256")!=MANIFEST_SHA or digest({k:v for k,v in m.items() if k!="manifest_sha256"})!=MANIFEST_SHA or m.get("dataset")!=DATASET or m.get("preprocessing")!=PREPROCESS or sha_file(args.checkpoint)!=CHECKPOINT_SHA:
        raise ValueError("Original frozen Phase 8.1 manifest/checkpoint required.")
    if sha_file(args.archive)!=ARCHIVE_SHA:raise ValueError("Original authorized Phase 8.1 dataset archive required.")
    run.set_seed(42);device=run.device_for(args.device)
    model,ck=run.checkpoint(args.checkpoint,device)
    if ck["manifest_sha256"]!=MANIFEST_SHA:raise ValueError("Checkpoint mismatch.")
    out=run.fresh_dir(args.output)
    with tarfile.open(args.archive,"r:*") as tar:
        members={}
        for item in tar.getmembers():
            name=item.name
            parts=name.split("/")
            if name!=ROOT_NAME+"/dataset.json" and not(len(parts)==3 and parts[0]==ROOT_NAME and parts[1] in ("imagesTr","labelsTr") and FILE_RE.fullmatch(parts[2])):
                continue
            if name in members or not item.isfile() or not 0<item.size<=compat.MAX_COMPRESSED:
                raise ValueError("Unexpected archive member.")
            members[name]=item
        meta_member=members[ROOT_NAME+"/dataset.json"]
        if meta_member.size>2*1024*1024:raise ValueError("Metadata too large.")
        meta_raw=tar.extractfile(meta_member).read()
        import hashlib
        if hashlib.sha256(meta_raw).hexdigest()!=m["metadata_sha256"]:raise ValueError("Original dataset metadata required.")
        selected=select(json.loads(meta_raw),m)
        write_json(out/"selection.json",{"seed":SEED,"planned_volumes":selected,"manifest_sha256":MANIFEST_SHA,"checkpoint_sha256":CHECKPOINT_SHA})
        seen=set();rows=[];failed=[]
        for name in selected:
            with TemporaryDirectory() as temp:
                p=Path(temp);im=p/"image.nii.gz";mask=p/"mask.nii.gz";raw=p/"validated.nii"
                try:
                    for folder,dest in (("imagesTr",im),("labelsTr",mask)):
                        with tar.extractfile(members[f"{ROOT_NAME}/{folder}/{name}"]) as src,dest.open("xb") as dst:shutil.copyfileobj(src,dst)
                    info=compat.inspect(im,raw)
                    if compat.cohort_identity(m,info["source_sha256"],info["voxel_sha256"]) or info["voxel_sha256"] in seen:
                        raise ValueError("Exact duplicate encountered.")
                    seen.add(info["voxel_sha256"])
                    x,y,_=read_volume(raw,mask);a,_=resized(x)
                    pred=predict(model,a,y.shape,device,args.batch_size)
                    row={"subject_id":name.removesuffix(".nii.gz"),"image_sha256":info["source_sha256"],"voxel_sha256":info["voxel_sha256"],**volume_metrics(pred,y)}
                    rows.append(row)
                    # Preselected first successful input only for local integration; do not pick by score.
                    if name==selected[0]:
                        shutil.copy2(im,out/name)
                    print(json.dumps(row),flush=True)
                except (ValueError,KeyError,OSError,RuntimeError) as exc:
                    failed.append({"subject_id":name.removesuffix(".nii.gz"),"reason":str(exc)[:200]})
                    print("FAILED",name,flush=True)
        if sha_file(args.checkpoint)!=CHECKPOINT_SHA:raise ValueError("Checkpoint changed.")
        metrics=run.aggregate(rows) if rows else None
        gate=bool(len(rows)==COUNT and not failed and metrics["mean"]["dice"]>=.60 and metrics["median_dice"]>=.60 and metrics["mean"]["foreground_recall"]>=.50 and metrics["empty_predictions"]==0)
        result={"schema_version":"phase8.6-unseen-msd-evaluation-v1","status":"complete" if not failed and len(rows)==COUNT else "incomplete",
                "dataset":DATASET,"scope":"additional_unused_labeled_same_dataset_not_external_validation",
                "checkpoint_sha256":CHECKPOINT_SHA,"archive_sha256":ARCHIVE_SHA,"manifest_sha256":MANIFEST_SHA,"selection_seed":SEED,"planned_volumes":selected,
                "metrics":metrics,"per_volume":rows,"failed":failed,
                "research_gate":{"passed":gate,"minimum_volumes":COUNT,"minimum_mean_dice":.60,"minimum_median_dice":.60,"minimum_mean_foreground_recall":.50,"maximum_empty_predictions":0,"clinical_validation":False},
                "limitations":["No known exact development volume IDs or decoded hashes; not proof of distinct patients.","Same source dataset, not external validation; no healthy control population. No threshold tuning or substitution of failed cases."]}
        write_json(out/"evaluation.json",result)
        print(json.dumps(result,indent=2))
        return result

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("archive","manifest","checkpoint","output"):p.add_argument("--"+k,required=True)
    p.add_argument("--device",choices=["cpu","cuda","auto"],default="auto")
    p.add_argument("--batch-size",type=int,default=4)
    args=p.parse_args()
    if not 1<=args.batch_size<=8: p.error("Batch size 1–8 required.")
    evaluate(args)

if __name__=="__main__":main()
