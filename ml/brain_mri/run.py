"""Phase 8.1 CLI: extract, prepare, train, evaluate, infer. Offline research only."""
import argparse
import json
import os
import random
import time
from pathlib import Path
import numpy as np
from .data import (DATASET,PREPROCESS,extract_subset,prepare,load_manifest,read_volume,
                   resized,training_indices,sha_file,local_file,write_json,read_json)

WARNING=("Research only. Model estimates the binary region annotated by MSD (including edema), "
         "not histological subtype, malignancy, tumor presence/absence, or clinical diagnosis. "
         "Inputs must be authorized standardized MSD-format four-sequence glioma MRI volumes.")
LIMITS=["Slice-wise 2D model; no 3D context or external validation.",
        "Only selected labeled MSD training volumes; internal held-out split, not official challenge test.",
        "Dataset contains glioma cases, not a population of healthy controls; no screening or case-level classification.",
        "Whole annotated region includes edema; not a measured tumor boundary or tumor burden.",
        "Declared input channel semantics and patient identity not independently verified.",
        "No calibration, clinical data, RAG, VLM, treatment, or clinical-grade segmentation."]

def device_for(value):
    import torch
    if value=="auto":return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if value=="cuda" and not torch.cuda.is_available(): raise ValueError("CUDA unavailable; use CPU or Colab GPU.")
    return torch.device(value)

def set_seed(seed):
    import torch
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
    torch.set_num_threads(min(4,os.cpu_count() or 1))

def batch_ranges(length,batch):
    if not 1<=batch<=32:raise ValueError("Batch size must be 1–32.")
    return range(0,length,batch)

def case_arrays(root,row):
    return read_volume(local_file(root,row["image"]),local_file(root,row["mask"]))

def validate_model(model,root,rows,device,batch):
    from .model import predict,volume_metrics
    result=[]
    for row in rows:
        x,y,_=case_arrays(root,row)
        a,_=resized(x)
        p=predict(model,a,y.shape,device,batch)
        result.append({"subject_id":row["subject_id"],**volume_metrics(p,y)})
    return result

def aggregate(rows):
    if not rows:raise ValueError("No evaluated volumes.")
    names=["dice","iou","foreground_recall","foreground_precision","specificity"]
    mean={k:float(np.mean([r[k] for r in rows if r[k] is not None])) if any(r[k] is not None for r in rows) else None for k in names}
    return {"volumes":len(rows),"mean":mean,"median_dice":float(np.median([r["dice"] for r in rows])),
            "min_dice":float(min(r["dice"] for r in rows)),
            "empty_predictions":sum(r["predicted_voxels"]==0 for r in rows)}

def fresh_dir(path):
    p=Path(path);p.mkdir(parents=True,exist_ok=False);return p

def train(args):
    import torch
    from .model import UNet,ARCH,region_loss
    if not 1<=args.epochs<=100 or not 1<=args.patience<=20 or not 1<=args.batch_size<=32 or not 1e-6<=args.lr<=.01:
        raise ValueError("Training hyperparameters out of bounds.")
    m=load_manifest(args.root,args.manifest)
    set_seed(args.seed)
    device=device_for(args.device)
    if args.require_cuda and device.type!="cuda":raise ValueError("GPU required by this command.")
    out=fresh_dir(args.output);model=UNet().to(device);opt=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=1e-4)
    run={"status":"running","dataset":DATASET,"architecture":ARCH,"manifest_sha256":m["manifest_sha256"],
         "seed":args.seed,"epochs":args.epochs,"batch_size":args.batch_size,"lr":args.lr,"patience":args.patience,"device":str(device),
         "torch":str(torch.__version__),"preprocessing":PREPROCESS,"selection_metric":"validation_mean_volume_dice",
         "training_slice_sampling":{"max_positive":24,"max_negative":12},"warning":WARNING}
    write_json(out/"run.json",run)
    best=-1.;best_epoch=None;history=[]
    rng=random.Random(args.seed)
    try:
        for e in range(1,args.epochs+1):
            start=time.time();model.train();order=list(m["splits"]["train"]);rng.shuffle(order)
            loss_sum=0.;n=0
            for row in order:
                x,y,_=case_arrays(args.root,row)
                a,b=resized(x,y);idx=training_indices(y,rng)
                for j in batch_ranges(len(idx),args.batch_size):
                    ids=idx[j:j+args.batch_size];inputs=a[ids].to(device);targets=b[ids].to(device)
                    # Shared geometric transform only; no validation/test augmentation.
                    if rng.random()<.5:inputs=inputs.flip(-1);targets=targets.flip(-1)
                    opt.zero_grad(set_to_none=True);loss=region_loss(model(inputs),targets)
                    if not torch.isfinite(loss):raise ValueError("Nonfinite loss.")
                    loss.backward();opt.step();loss_sum+=float(loss.detach())*len(ids);n+=len(ids)
            val=aggregate(validate_model(model,args.root,m["splits"]["val"],device,args.batch_size))
            score=val["mean"]["dice"]
            rec={"epoch":e,"train_loss":loss_sum/n,"train_slices":n,"validation":val,"seconds":round(time.time()-start,2)}
            history.append(rec);write_json(out/"history.json",history)
            print(json.dumps(rec),flush=True)
            if score>best+1e-5:
                best=score;best_epoch=e
                tmp=out/"best.tmp";torch.save({"schema_version":1,"architecture":ARCH,"dataset":DATASET,
                        "preprocessing":PREPROCESS,"manifest_sha256":m["manifest_sha256"],"epoch":e,
                        "validation_mean_dice":score,"state_dict":model.state_dict()},tmp);os.replace(tmp,out/"best.pt")
            if e-best_epoch>=args.patience:break
        run.update(status="completed",best_epoch=best_epoch,best_validation_mean_dice=best,epochs_completed=len(history),checkpoint_sha256=sha_file(out/"best.pt"))
    except BaseException:
        run["status"]="interrupted_or_failed";raise
    finally:write_json(out/"run.json",run)
    return run

def checkpoint(path,device):
    import torch
    from .model import UNet,ARCH
    ck=torch.load(path,map_location="cpu",weights_only=True)
    if ck.get("schema_version")!=1 or ck.get("architecture")!=ARCH or ck.get("dataset")!=DATASET or ck.get("preprocessing")!=PREPROCESS:
        raise ValueError("Incompatible MRI checkpoint.")
    model=UNet();model.load_state_dict(ck["state_dict"],strict=True)
    return model.to(device).eval(),ck

def evaluate(args):
    set_seed(42);device=device_for(args.device)
    m=load_manifest(args.root,args.manifest)
    before=sha_file(args.checkpoint)
    model,ck=checkpoint(args.checkpoint,device)
    if ck["manifest_sha256"]!=m["manifest_sha256"]:raise ValueError("Checkpoint was not selected with this manifest.")
    rows=validate_model(model,args.root,m["splits"]["test"],device,args.batch_size)
    metrics=aggregate(rows)
    if sha_file(args.checkpoint)!=before:raise ValueError("Checkpoint changed during evaluation.")
    # Predeclared educational engineering target, NOT clinical validation. No automatic API routing.
    gate=(metrics["volumes"]>=8 and metrics["mean"]["dice"]>=.60 and metrics["median_dice"]>=.60
          and metrics["mean"]["foreground_recall"]>=.50 and metrics["empty_predictions"]==0)
    report={"schema_version":"phase8.1-evaluation-v1","dataset":DATASET,"checkpoint_sha256":before,
            "checkpoint_epoch":ck["epoch"],"manifest_sha256":m["manifest_sha256"],"split":"internal_held_out_test",
            "threshold_logit":0.,"metrics":metrics,"per_volume":rows,
            "all_background_baseline":{"mean_dice":0.,"mean_iou":0.,"mean_foreground_recall":0.},
            "research_gate":{"passed":gate,"minimum_volumes":8,"minimum_mean_dice":.60,"minimum_median_dice":.60,
                             "minimum_mean_foreground_recall":.50,"maximum_empty_predictions":0,"clinical_validation":False,
                             "note":"Developer-defined demonstration target only. A failure is reported; never tune to the held-out test."},
            "warning":WARNING,"limitations":LIMITS}
    out=fresh_dir(args.output);write_json(out/"evaluation.json",report)
    print(json.dumps({k:v for k,v in report.items() if k!="per_volume"},indent=2));return report

def preview(x,p,output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    # Predicted-area slice (not ground truth); explicitly display empty mask if applicable.
    count=p.sum(axis=(0,1));z=int(count.argmax()) if count.any() else p.shape[2]//2
    flair=x[:,:,z,0].T
    fig,axes=plt.subplots(1,3,figsize=(12,4.5))
    for ax in axes:ax.axis("off")
    axes[0].imshow(flair,cmap="gray",origin="lower");axes[0].set_title("FLAIR axial")
    axes[1].imshow(flair,cmap="gray",origin="lower");axes[1].imshow(np.ma.masked_where(~p[:,:,z].T,p[:,:,z].T),cmap="autumn",vmin=0,vmax=1,alpha=.45,origin="lower")
    axes[1].set_title("Predicted region overlay")
    axes[2].imshow(p[:,:,z].T,cmap="gray",vmin=0,vmax=1,origin="lower");axes[2].set_title("Binary predicted mask")
    fig.suptitle(f"Canonical axial index {z} | Research-only annotation estimate (includes edema)")
    fig.text(.5,.03,"Not a diagnosis or tumor boundary. Empty prediction cannot exclude disease.",ha="center",fontsize=9)
    fig.tight_layout(rect=(0,.06,1,.91));fig.savefig(output,dpi=150);plt.close(fig)
    return z

def infer(args):
    import nibabel as nib
    from .model import predict
    set_seed(42);device=device_for(args.device)
    # User explicitly declares standardized 4-channel MRI input; never auto-detect modalities.
    if not args.declare_msd_input:raise ValueError("Explicit --declare-msd-input is required.")
    before=sha_file(args.image);ckhash=sha_file(args.checkpoint)
    x,_,affine=read_volume(args.image);a,_=resized(x)
    model,ck=checkpoint(args.checkpoint,device)
    p=predict(model,a,x.shape[:3],device,args.batch_size)
    if sha_file(args.image)!=before or sha_file(args.checkpoint)!=ckhash:raise ValueError("Input or checkpoint changed.")
    out=fresh_dir(args.output)
    nib.save(nib.Nifti1Image(p.astype(np.uint8),affine),out/"prediction.nii.gz")
    z=preview(x,p,out/"preview.png")
    report={"schema_version":"phase8.1-inference-v1","status":"region_estimate_available" if p.any() else "empty_region_estimate_review_required",
            "task":"binary_whole_annotated_region_segmentation","declared_modality":"brain_mri","dataset":DATASET,
            "channels":PREPROCESS["channels"],"canonical_shape":list(p.shape),"input_sha256":before,
            "checkpoint_sha256":ckhash,"checkpoint_epoch":ck["epoch"],"manifest_sha256":ck["manifest_sha256"],
            "predicted_foreground_voxels":int(p.sum()),"preview_axial_index":z,
            "artifacts":{"mask":"prediction.nii.gz","overlay":"preview.png"},"review_required":True,
            "warning":WARNING,"limitations":LIMITS}
    write_json(out/"result.json",report);print(json.dumps(report,indent=2));return report

def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest="command",required=True)
    a=sub.add_parser("extract");a.add_argument("--archive",required=True);a.add_argument("--output",required=True)
    b=sub.add_parser("prepare");b.add_argument("--root",required=True);b.add_argument("--output",required=True)
    for q in (a,b):
        q.add_argument("--max-cases",type=int,default=60);q.add_argument("--seed",type=int,default=42)
    t=sub.add_parser("train");e=sub.add_parser("evaluate");i=sub.add_parser("infer")
    for q in (t,e):
        q.add_argument("--root",required=True);q.add_argument("--manifest",required=True)
    for q in (t,e,i):
        q.add_argument("--output",required=True);q.add_argument("--device",choices=["auto","cpu","cuda"],default="auto");q.add_argument("--batch-size",type=int,default=8)
    t.add_argument("--epochs",type=int,default=15);t.add_argument("--patience",type=int,default=5);t.add_argument("--lr",type=float,default=.001);t.add_argument("--seed",type=int,default=42);t.add_argument("--require-cuda",action="store_true")
    for q in (e,i):q.add_argument("--checkpoint",required=True)
    i.add_argument("--image",required=True);i.add_argument("--declare-msd-input",action="store_true")
    args=p.parse_args()
    try:
        if args.command=="extract":print({k:len(v) for k,v in extract_subset(args.archive,args.output,args.max_cases,args.seed).items()})
        elif args.command=="prepare":print(prepare(args.root,args.output,args.max_cases,args.seed))
        else:
            if not 1<=args.batch_size<=32:raise ValueError("Batch size must be 1–32.")
            {"train":train,"evaluate":evaluate,"infer":infer}[args.command](args)
    except (ValueError,OSError,KeyError,TypeError) as exc:p.exit(2,"Phase 8.1 stopped: "+str(exc)+"\n")
if __name__=="__main__":main()
