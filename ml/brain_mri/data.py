"""MSD Task01 BrainTumour data ingestion: freeze volume splits before slicing."""
import hashlib
import json
import re
import random
import shutil
import tarfile
from pathlib import Path, PurePosixPath
import numpy as np

SCHEMA="phase8.1-msd-manifest-v1"
DATASET="MSD Task01_BrainTumour (BraTS 2016/2017)"
CHANNELS=["FLAIR","T1w","T1gd","T2w"]
FILE_RE=re.compile(r"BRATS_[0-9]+\.nii\.gz")
ROOT_NAME="Task01_BrainTumour"
PREPROCESS={"orientation":"closest_canonical_RAS","channels":CHANNELS,
            "normalization":"each_volume_nonzero_zscore_clip_5","input_size":160,
            "target":"all_nonzero_MSD_annotations_including_edema",
            "mask_resampling":"nearest","image_resampling":"bilinear"}

def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False,separators=(",",":"),allow_nan=False).encode()).hexdigest()

def sha_file(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda:f.read(1024*1024),b""): h.update(block)
    return h.hexdigest()

def read_json(path):
    def unique(pairs):
        d={}
        for k,v in pairs:
            if k in d: raise ValueError("Duplicate JSON key.")
            d[k]=v
        return d
    return json.loads(Path(path).read_text(encoding="utf-8-sig"),object_pairs_hook=unique)

def write_json(path,value):
    Path(path).write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+"\n",encoding="utf-8")

def metadata_cases(meta):
    if not isinstance(meta,dict): raise ValueError("Expected dataset metadata object.")
    mod=meta.get("modality",{})
    if not isinstance(mod,dict) or set(mod)!={"0","1","2","3"} or [str(mod.get(str(i),"")).lower() for i in range(4)]!=[s.lower() for s in CHANNELS]:
        raise ValueError("Expected official MSD channel order FLAIR, T1w, T1gd, T2w.")
    labels=meta.get("labels",{})
    if not isinstance(labels,dict) or set(labels)!={"0","1","2","3"} or str(labels["0"]).lower()!="background" or not all(isinstance(v,str) and v.strip() for v in labels.values()):
        raise ValueError("Expected MSD annotation IDs 0, 1, 2, 3; not raw BraTS 2021 labels.")
    rows=meta.get("training")
    if not isinstance(rows,list) or meta.get("numTraining")!=len(rows): raise ValueError("Incomplete metadata training list.")
    names=[]
    for row in rows:
        if not isinstance(row,dict): raise ValueError("Invalid training record.")
        im,la=(str(row.get(k,"")).removeprefix("./") for k in ("image","label"))
        name=PurePosixPath(im).name
        if not FILE_RE.fullmatch(name) or im!="imagesTr/"+name or la!="labelsTr/"+name:
            raise ValueError("Training records must pair official training image and mask names.")
        names.append(name)
    if len(set(names))!=len(names): raise ValueError("Duplicate volume ID.")
    return sorted(names)

def split_names(names,max_cases=60,seed=42):
    if not isinstance(max_cases,int) or not 12<=max_cases<=484 or max_cases>len(names):
        raise ValueError("Select at least 12 and at most the available labeled cases (484).")
    names=list(names)
    if len(set(names))!=len(names): raise ValueError("Duplicate subjects.")
    random.Random(seed).shuffle(names)
    selected=names[:max_cases]
    n=max(2,round(max_cases*.15))
    return {"train":sorted(selected[:-2*n]),"val":sorted(selected[-2*n:-n]),"test":sorted(selected[-n:])}

def extract_subset(archive,output,max_cases=60,seed=42):
    """Copy only selected training NIfTIs and original metadata; never extract arbitrary members."""
    output=Path(output)
    if output.exists(): raise FileExistsError("Choose a fresh dataset output directory.")
    with tarfile.open(archive,"r:*") as tar:
        indexed={}
        for m in tar.getmembers():
            p=PurePosixPath(m.name)
            if p.is_absolute() or ".." in p.parts: raise ValueError("Unsafe archive path.")
            key=str(p)
            if key!=f"{ROOT_NAME}/dataset.json" and not (len(p.parts)==3 and p.parts[0]==ROOT_NAME and p.parts[1] in {"imagesTr","labelsTr"} and FILE_RE.fullmatch(p.name)):
                continue
            if key in indexed or not m.isfile() or m.size<=0 or m.size>512*1024*1024:
                raise ValueError("Duplicate, invalid or oversized archive member.")
            indexed[key]=m
        meta_member=indexed[f"{ROOT_NAME}/dataset.json"]
        if meta_member.size>2*1024*1024: raise ValueError("Metadata too large.")
        raw=tar.extractfile(meta_member).read()
        meta=json.loads(raw)
        splits=split_names(metadata_cases(meta),max_cases,seed)
        wanted=[f"{folder}/{name}" for group in splits.values() for name in group for folder in ("imagesTr","labelsTr")]
        if any(f"{ROOT_NAME}/{p}" not in indexed for p in wanted): raise ValueError("Archive lacks selected pairs.")
        output.mkdir(parents=True)
        try:
            (output/"dataset.json").write_bytes(raw)
            for p in wanted:
                target=output/p;target.parent.mkdir(exist_ok=True)
                with tar.extractfile(indexed[f"{ROOT_NAME}/{p}"]) as src,target.open("xb") as dst:
                    shutil.copyfileobj(src,dst)
        except BaseException:
            shutil.rmtree(output);raise
    return splits

def local_file(root,rel):
    root=Path(root).resolve()
    p=root/rel
    if not p.is_file() or p.is_symlink() or not p.resolve().is_relative_to(root):
        raise ValueError("Missing or unsafe dataset file.")
    return p

def read_volume(image,mask=None):
    import nibabel as nib
    im=nib.load(str(image))
    if len(im.shape)!=4 or im.shape[-1]!=4 or any(not 16<=d<=512 for d in im.shape[:3]) or np.prod(im.shape)>64_000_000:
        raise ValueError("Expected bounded 4D MSD volume with four channels.")
    if not np.isfinite(im.affine).all() or abs(np.linalg.det(im.affine[:3,:3]))<1e-8: raise ValueError("Invalid affine.")
    lab=None
    if mask is not None:
        lab=nib.load(str(mask))
        if lab.shape!=im.shape[:3] or not np.allclose(lab.affine,im.affine,rtol=0,atol=1e-4):
            raise ValueError("Image/mask grid or affine mismatch.")
    im=nib.as_closest_canonical(im)
    x=np.ascontiguousarray(im.get_fdata(dtype=np.float32))
    if not np.isfinite(x).all(): raise ValueError("Nonfinite MRI intensities.")
    for c in range(4):
        v=x[...,c]; nz=v[v!=0]
        if len(nz)<32 or float(nz.std(dtype=np.float64))<1e-6: raise ValueError("Missing or constant MRI channel.")
    y=None
    if lab is not None:
        vals=nib.as_closest_canonical(lab).get_fdata(dtype=np.float32)
        if not np.isin(vals,[0,1,2,3]).all() or not np.any(vals>0): raise ValueError("Invalid or empty MSD annotated region.")
        y=np.ascontiguousarray(vals>0)
    return x,y,im.affine

def voxel_sha(x):
    # Canonical decoded float values, shape and dtype; detects exact copies even if compression differs.
    h=hashlib.sha256(str(x.shape).encode())
    h.update(memoryview(np.ascontiguousarray(x.astype("<f4",copy=False))).cast("B"))
    return h.hexdigest()

def prepare(root,out,max_cases=60,seed=42):
    root=Path(root);out=Path(out)
    if out.exists(): raise FileExistsError("Use a fresh manifest path.")
    meta=read_json(local_file(root,"dataset.json"))
    splits=split_names(metadata_cases(meta),max_cases,seed)
    records={};seen=set()
    for split,names in splits.items():
        records[split]=[]
        for name in names:
            i=f"imagesTr/{name}";l=f"labelsTr/{name}"
            ip,lp=local_file(root,i),local_file(root,l)
            x,y,_=read_volume(ip,lp)
            h=voxel_sha(x)
            if h in seen: raise ValueError("Exact decoded MRI duplicate in selected cohort.")
            seen.add(h)
            records[split].append({"subject_id":name.removesuffix(".nii.gz"),"image":i,"mask":l,
                "image_sha256":sha_file(ip),"mask_sha256":sha_file(lp),"voxel_sha256":h,
                "shape":list(x.shape),"foreground_voxels":int(y.sum())})
            print(f"Audited {split}: {name}",flush=True)
    payload={"schema_version":SCHEMA,"dataset":DATASET,"seed":seed,"max_cases":max_cases,
             "metadata_sha256":sha_file(root/"dataset.json"),"source_labels":meta["labels"],
             "preprocessing":PREPROCESS,"splits":records,
             "limitations":["Volume IDs used as subject groups; true cross-ID patient identity not independently verified.",
                            "Exact decoded-volume audit only; no near-duplicate or cross-dataset audit."]}
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.open("x",encoding="utf-8") as f: json.dump({**payload,"manifest_sha256":digest(payload)},f,indent=2,allow_nan=False)
    return {k:len(v) for k,v in records.items()}

def load_manifest(root,path,verify_files=True):
    root=Path(root);m=read_json(path)
    if m.get("schema_version")!=SCHEMA or m.get("dataset")!=DATASET or m.get("preprocessing")!=PREPROCESS or digest({k:v for k,v in m.items() if k!="manifest_sha256"})!=m.get("manifest_sha256"):
        raise ValueError("Invalid or modified manifest.")
    meta=read_json(local_file(root,"dataset.json"))
    if sha_file(root/"dataset.json")!=m["metadata_sha256"] or meta["labels"]!=m["source_labels"]: raise ValueError("Metadata changed.")
    expected=split_names(metadata_cases(meta),m["max_cases"],m["seed"])
    if set(m["splits"])!=set(expected): raise ValueError("Manifest split keys changed.")
    seen=set()
    for split,names in expected.items():
        rows=m["splits"][split]
        if [r["subject_id"]+".nii.gz" for r in rows]!=names: raise ValueError("Manifest split membership changed.")
        for name,r in zip(names,rows):
            if r["image"]!="imagesTr/"+name or r["mask"]!="labelsTr/"+name or r["voxel_sha256"] in seen:
                raise ValueError("Unsafe pair or duplicate.")
            seen.add(r["voxel_sha256"])
            if verify_files and (sha_file(local_file(root,r["image"]))!=r["image_sha256"] or sha_file(local_file(root,r["mask"]))!=r["mask_sha256"]):
                raise ValueError("Dataset bytes changed after the audit.")
    return m

def normalized(x):
    out=np.zeros_like(x,dtype=np.float32)
    for c in range(4):
        v=x[...,c];nz=v!=0
        vals=v[nz]
        out[...,c][nz]=np.clip((vals-vals.mean(dtype=np.float64))/vals.std(dtype=np.float64),-5,5)
    return out

def resized(x,y=None):
    import torch
    import torch.nn.functional as F
    size=PREPROCESS["input_size"]
    # Axial slices [Z, C, Y, X]. Entire field of view, no tumor-guided crop.
    a=torch.from_numpy(np.ascontiguousarray(normalized(x).transpose(2,3,1,0)))
    a=F.interpolate(a,size=(size,size),mode="bilinear",align_corners=False)
    if y is None:return a,None
    b=torch.from_numpy(np.ascontiguousarray(y.transpose(2,1,0))).float()[:,None]
    b=F.interpolate(b,size=(size,size),mode="nearest")
    return a,b

def training_indices(y,rng,max_positive=24,max_negative=12):
    # Only training labels control sampling. Inference/evaluation sees every slice.
    positive=np.flatnonzero(y.any(axis=(0,1))).tolist()
    negative=np.flatnonzero(~y.any(axis=(0,1))).tolist()
    picks=rng.sample(positive,min(max_positive,len(positive)))+rng.sample(negative,min(max_negative,len(negative)))
    rng.shuffle(picks)
    return picks
