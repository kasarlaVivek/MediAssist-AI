"""Phase 9.5 frozen research contract shared by Colab and CPU inference."""
import hashlib,json,re
from pathlib import Path
import numpy as np
from PIL import Image
import io

DOI="10.6084/m9.figshare.1512427.v5"
ARCHIVE_NAMES=tuple(f"brainTumorDataPublic_{a}-{b}.zip" for a,b in ((1,766),(767,1532),(1533,2298),(2299,3064)))
LICENSE_URL="https://creativecommons.org/licenses/by/4.0/"
def valid_source_files(source):
    return (isinstance(source,list) and len(source)==4 and {r.get("name") for r in source}==set(ARCHIVE_NAMES) and all(
        HEX.fullmatch(r.get("sha256","")) and re.fullmatch(r"[0-9a-f]{32}",r.get("md5","")) and 0<r.get("size",0)<=2*1024**3 for r in source))
def valid_license_evidence(e,source):
    if not isinstance(e,dict) or e.get("license")!="CC BY 4.0":return False
    if e.get("method")=="figshare_v5":
        return e.get("doi")==DOI and e.get("version")==5
    if e.get("method")=="datacite_v5":
        return e.get("doi")==DOI and e.get("url")==LICENSE_URL
    if e.get("method")=="figshare_identical_licensed_archives":
        return (type(e.get("version"))==int and e["version"]>=5 and e.get("doi")==f"10.6084/m9.figshare.1512427.v{e['version']}" and
                e.get("matched_files")==sorted([{k:r[k] for k in ("name","size","md5")} for r in source],key=lambda r:r["name"]))
    return False
CLASSES=["meningioma","glioma","pituitary_tumor"]
COUNTS=[708,1426,930]
SCHEMA="phase9.5-brain-classifier-v1"
PREPROCESS={"source":"whole_t1ce_slice","source_size":[512,512],"native_sizes":[[256,256],[512,512]],"native_resize":"pillow_bilinear_after_native_intensity_normalization","source_normalization":"nonzero_percentiles_1_99_uint8",
            "model_size":[224,224],"channels":"grayscale_repeated_rgb","resize":"pillow_bilinear",
            "mean":[0.485,0.456,0.406],"std":[0.229,0.224,0.225]}
ARCH="efficientnet_b0"
SEED=42
THRESHOLD=.65
GATE={"minimum_patient_macro_f1":.60,"minimum_patient_per_class_recall":.40,"minimum_test_patients":25}
WARNING="Research only: three known-tumor T1 contrast-enhanced MRI slice classes. No normal/no-tumor class, no malignancy or grade determination, no external clinical validation; model scores are not diagnostic probabilities. No inference on a four-sequence MRI volume or FLAIR."
HEX=re.compile(r"^[0-9a-f]{64}$")
SPLITS=("train","val","test")

def digest(obj):return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()
def sha_file(p):
    h=hashlib.sha256()
    with Path(p).open("rb") as f:
        for block in iter(lambda:f.read(1024*1024),b""):h.update(block)
    return h.hexdigest()
def write_json(p,obj):Path(p).write_text(json.dumps(obj,indent=2,allow_nan=False),encoding="utf-8")
def read_json(p):return json.loads(Path(p).read_text(encoding="utf-8"))
def pixel_sha(a):
    a=np.ascontiguousarray(a,dtype=np.uint8)
    return hashlib.sha256(str(a.shape).encode()+a.tobytes()).hexdigest()
def normalize(a):
    a=np.asarray(a,dtype=np.float32)
    if a.shape not in ((256,256),(512,512)) or not np.isfinite(a).all():raise ValueError("Expected finite original 256×256 or 512×512 MRI slice.")
    nz=a[a!=0]
    if nz.size<128:raise ValueError("Empty slice.")
    lo,hi=np.percentile(nz,[1,99])
    if not hi>lo:raise ValueError("Constant slice.")
    y=np.clip((a-lo)/(hi-lo),0,1);y[a==0]=0
    out=(y*255).astype(np.uint8)
    if out.shape==(256,256):out=np.array(Image.fromarray(out).resize((512,512),Image.Resampling.BILINEAR))
    return out
def model_pixels(a):
    return np.array(Image.fromarray(a).resize((224,224),Image.Resampling.BILINEAR))
def read_png(data):
    if not 0<len(data)<=5*1024*1024:raise ValueError("PNG exceeds bound.")
    try:
        with Image.open(io.BytesIO(data)) as im:
            if im.format!="PNG" or im.size!=(512,512) or im.mode!="L" or getattr(im,"n_frames",1)!=1:
                raise ValueError("Expected a single 512×512 grayscale 8-bit PNG; no JPEG or screenshots.")
            a=np.array(im)
    except (OSError,Image.DecompressionBombError):raise ValueError("Invalid or oversized PNG.") from None
    if np.unique(a).size<16:raise ValueError("Empty or low-information image.")
    return a
def tensor(a):
    import torch
    x=torch.from_numpy(model_pixels(a).copy()).float().div(255).unsqueeze(0).repeat(3,1,1)
    return (x-torch.tensor(PREPROCESS["mean"])[:,None,None])/torch.tensor(PREPROCESS["std"])[:,None,None]
def make_model(pretrained=False):
    from torchvision.models import efficientnet_b0,EfficientNet_B0_Weights
    import torch
    m=efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None)
    m.classifier[1]=torch.nn.Linear(m.classifier[1].in_features,len(CLASSES))
    return m

def audit_manifest(m,strict=True):
    if (m.get("schema_version")!=SCHEMA or m.get("dataset_doi")!=DOI or m.get("classes")!=CLASSES or m.get("preprocess")!=PREPROCESS or m.get("split_seed")!=SEED or
        m.get("manifest_sha256")!=digest({k:v for k,v in m.items() if k!="manifest_sha256"})):
        raise ValueError("Invalid manifest contract.")
    if strict:
        if m.get("dataset_kind")!="original_figshare_v5" or m.get("source_license")!="CC BY 4.0":raise ValueError("Original licensed source required.")
        source=m.get("source_files",[])
        if not valid_source_files(source) or not valid_license_evidence(m.get("license_evidence"),source):
            raise ValueError("Original archive fingerprints required.")
    patients={};hashes={};ids=set();counts=[0,0,0]
    for split in SPLITS:
        rows=m["splits"][split];classes=set()
        for r in rows:
            label=r["label"];pid=r["patient_sha256"];sid=r["slice_id"]
            if type(label)!=int or label not in range(3) or not HEX.fullmatch(pid) or type(sid)!=int or sid in ids or not 1<=sid<=3064:raise ValueError("Invalid row.")
            ids.add(sid);counts[label]+=1;classes.add(label)
            if patients.setdefault(pid,(split,label))!=(split,label):raise ValueError("Patient leakage or conflicting labels.")
            for key in ("pixel_sha256","model_pixel_sha256"):
                h=r[key]
                if not HEX.fullmatch(h) or hashes.setdefault((key,h),(split,label))!=(split,label):raise ValueError("Duplicate leakage or conflicting labels.")
        if classes!=set(range(3)):raise ValueError("All classes required in each split.")
    if strict and (counts!=COUNTS or len(patients)!=233 or ids!=set(range(1,3065))):raise ValueError("Unexpected published cohort counts.")
    return {"patients":len(patients),"class_counts":counts,"slices":len(ids)}

def match_input(a,m,mode):
    p=pixel_sha(a);q=pixel_sha(model_pixels(a))
    hits=[(s,r) for s in SPLITS for r in m["splits"][s] if p==r["pixel_sha256"] or q==r["model_pixel_sha256"]]
    if any(s!="test" for s,_ in hits):raise ValueError("Matches development cohort; use held-out or authorized compatible research input.")
    exact=[r for s,r in hits if r["pixel_sha256"]==p]
    if mode=="approved_held_out" and not exact:raise ValueError("Exact normalized held-out PNG required.")
    if mode not in ("approved_held_out","compatible_research"):raise ValueError("Unknown input mode.")
    return {"status":"exact_held_out_slice" if exact else "compatible_declared_unvalidated","pixel_sha256":p,
            "near_or_modified_duplicate_exclusion_verified":False,"clinical_validation":False}
