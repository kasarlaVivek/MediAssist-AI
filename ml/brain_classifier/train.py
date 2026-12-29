"""Phase 9.5 GPU training; no segmentation or breast artifacts are modified."""
import argparse,random,shutil
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset,DataLoader,WeightedRandomSampler
from .common import *

class Slices(Dataset):
    def __init__(self,work,rows,augment=False):self.work=Path(work);self.rows=rows;self.augment=augment
    def __len__(self):return len(self.rows)
    def __getitem__(self,i):
        r=self.rows[i];a=read_png((self.work/"png"/f"{r['slice_id']}.png").read_bytes())
        if pixel_sha(a)!=r["pixel_sha256"] or pixel_sha(model_pixels(a))!=r["model_pixel_sha256"]:raise ValueError("Input pixels changed.")
        # No mask, tumor position, text, patient IDs or labels as model inputs.
        if self.augment and random.random()<.5:a=np.fliplr(a).copy()
        return tensor(a),r["label"]

def probabilities(logits,T=1.):
    return torch.softmax(torch.as_tensor(logits,dtype=torch.float64)/T,dim=1).numpy()

def patient_rows(rows,probs):
    groups=defaultdict(list);labels={}
    for r,p in zip(rows,probs):
        key=r["patient_sha256"];groups[key].append(p);labels[key]=r["label"]
    keys=sorted(groups)
    return np.array([labels[k] for k in keys]),np.array([np.mean(groups[k],axis=0) for k in keys])

def metrics(labels,probs):
    from sklearn.metrics import accuracy_score,balanced_accuracy_score,precision_recall_fscore_support,confusion_matrix
    labels=np.asarray(labels);pred=probs.argmax(1)
    p,r,f,n=precision_recall_fscore_support(labels,pred,labels=list(range(3)),zero_division=0)
    return {"samples":len(labels),"accuracy":float(accuracy_score(labels,pred)),"balanced_accuracy":float(balanced_accuracy_score(labels,pred)),
            "macro_f1":float(f.mean()),"per_class":{name:{"precision":float(p[i]),"recall":float(r[i]),"f1":float(f[i]),"support":int(n[i])} for i,name in enumerate(CLASSES)},
            "confusion_matrix":confusion_matrix(labels,pred,labels=list(range(3))).tolist()}

def evaluate_rows(rows,logits,T=1.):
    return evaluate_probs(rows,probabilities(logits,T))

def evaluate_probs(rows,probs):
    y=np.array([r["label"] for r in rows]);py,pp=patient_rows(rows,probs)
    accepted=probs.max(1)>=THRESHOLD
    return {"slice":metrics(y,probs),"patient_mean_scores":metrics(py,pp),
            "review_threshold":THRESHOLD,"slice_score_abstention":{"accepted":int(accepted.sum()),"total":len(y),"coverage":float(accepted.mean()),
                "accuracy_among_accepted":float((probs.argmax(1)[accepted]==y[accepted]).mean()) if accepted.any() else None}}

def temperature(rows,logits):
    y=np.array([r["label"] for r in rows])
    candidates=np.linspace(.5,3.,51)
    nll=lambda t:float(-np.log(np.maximum(probabilities(logits,float(t))[np.arange(len(y)),y],1e-12)).mean())
    return float(min(candidates,key=nll))

def gate(metric):
    p=metric["patient_mean_scores"]
    return (p["samples"]>=GATE["minimum_test_patients"] and p["macro_f1"]>=GATE["minimum_patient_macro_f1"]
            and all(p["per_class"][k]["recall"]>=GATE["minimum_patient_per_class_recall"] for k in CLASSES))

@torch.no_grad()
def predict(model,loader,device):
    model.eval();out=[]
    for x,_ in loader:out.append(model(x.to(device)).float().cpu().numpy())
    return np.concatenate(out)

def train(work,out):
    if not torch.cuda.is_available():raise RuntimeError("Enable a Colab GPU; no CPU fallback for the real training run.")
    random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED);torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
    m=read_json(work/"manifest.json");audit_manifest(m)
    out.mkdir(parents=True,exist_ok=False);write_json(out/"manifest.json",m)
    rows=m["splits"];pcounts=Counter(r["patient_sha256"] for r in rows["train"])
    labels={r["patient_sha256"]:r["label"] for r in rows["train"]};class_patients=Counter(labels.values())
    weights=[1/(pcounts[r["patient_sha256"]]*class_patients[r["label"]]) for r in rows["train"]]
    sampler=WeightedRandomSampler(weights,len(weights),replacement=True,generator=torch.Generator().manual_seed(SEED))
    train_loader=DataLoader(Slices(work,rows["train"],True),batch_size=32,sampler=sampler,num_workers=2,pin_memory=True)
    val_loader=DataLoader(Slices(work,rows["val"]),batch_size=32,shuffle=False,num_workers=2,pin_memory=True)
    test_loader=DataLoader(Slices(work,rows["test"]),batch_size=32,shuffle=False,num_workers=2,pin_memory=True)
    device=torch.device("cuda");model=make_model(True).to(device)
    opt=torch.optim.AdamW([{"params":model.features.parameters(),"lr":1e-4},{"params":model.classifier.parameters(),"lr":1e-3}],weight_decay=1e-4)
    loss=torch.nn.CrossEntropyLoss();scaler=torch.amp.GradScaler("cuda")
    best=-1.;bad=0;history=[]
    for epoch in range(1,13):
        model.train();total=0.;n=0
        for x,y in train_loader:
            x,y=x.to(device),y.to(device);opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda",dtype=torch.float16):outlog=model(x);l=loss(outlog,y)
            scaler.scale(l).backward();scaler.step(opt);scaler.update();total+=l.item()*len(y);n+=len(y)
        val=evaluate_rows(rows["val"],predict(model,val_loader,device))
        score=val["patient_mean_scores"]["macro_f1"];history.append({"epoch":epoch,"loss":total/n,"validation":val})
        print("epoch",epoch,"loss",total/n,"validation patient macro-F1",score,flush=True)
        if score>best+1e-4:
            best=score;bad=0
            torch.save({"schema_version":SCHEMA,"architecture":ARCH,"classes":CLASSES,"preprocess":PREPROCESS,"manifest_sha256":m["manifest_sha256"],
                        "epoch":epoch,"state_dict":{k:v.detach().cpu() for k,v in model.state_dict().items()}},out/"best.pt")
        else:bad+=1
        write_json(out/"training_history.json",history)
        if bad>=4:break
    ck=torch.load(out/"best.pt",map_location="cpu",weights_only=True);model.load_state_dict(ck["state_dict"],strict=True)
    val_logits=predict(model,val_loader,device);T=temperature(rows["val"],val_logits)
    # Test is evaluated only after selection and temperature freeze.
    test_logits=predict(model,test_loader,device)
    result=evaluate_rows(rows["test"],test_logits,T)
    report={"schema_version":SCHEMA,"dataset_doi":DOI,"manifest_sha256":m["manifest_sha256"],"checkpoint_sha256":sha_file(out/"best.pt"),
            "checkpoint_epoch":ck["epoch"],"selection_metric":"validation_patient_mean_probability_macro_f1","temperature":T,"temperature_fit":"validation_slice_nll_grid_only",
            "validation":evaluate_rows(rows["val"],val_logits,T),"test":result,
            "research_gate":{**GATE,"passed":gate(result),"clinical_validation":False},"test_predictions":[{"slice_id":r["slice_id"],"scores":p.tolist()} for r,p in zip(rows["test"],probabilities(test_logits,T))],
            "warning":WARNING,"environment":{"torch":str(torch.__version__),"cuda":str(torch.version.cuda),"gpu":torch.cuda.get_device_name(0)}}
    write_json(out/"evaluation.json",report)
    bundle={"schema_version":SCHEMA,"dataset_doi":DOI,"manifest_sha256":m["manifest_sha256"],"files":{f:sha_file(out/f) for f in ("best.pt","manifest.json","evaluation.json")},"research_gate_passed":report["research_gate"]["passed"],"clinical_validation":False}
    bundle["bundle_sha256"]=digest(bundle);write_json(out/"bundle.json",bundle)
    samples=out/"samples";samples.mkdir()
    for label,name in enumerate(CLASSES):
        row=next(r for r in rows["test"] if r["label"]==label)
        shutil.copy2(work/"png"/f"{row['slice_id']}.png",samples/f"heldout_{name}_{row['slice_id']}.png")
    print("FINAL TEST",result,"RESEARCH GATE",report["research_gate"],flush=True)
    return report

def main():
    p=argparse.ArgumentParser();p.add_argument("--work",type=Path,required=True);p.add_argument("--output",type=Path,required=True)
    a=p.parse_args();train(a.work,a.output)
if __name__=="__main__":main()
