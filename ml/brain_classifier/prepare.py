"""Original versioned Figshare download, bounded extraction and grouped split.
Colab only; local API never downloads data or model weights.
"""
import argparse,hashlib,json,random,re,shutil,subprocess,zipfile,urllib.request
from collections import defaultdict
from pathlib import Path
from urllib.parse import urlparse
import numpy as np
from PIL import Image
from .common import *

API="https://api.figshare.com/v2/articles/1512427/versions/5"
MAX_FILE=2*1024**3

def metadata(url):
    with urllib.request.urlopen(url,timeout=60) as r:return json.load(r)

def cc_by(license):
    return isinstance(license,dict) and (str(license.get("name","")).strip().lower()=="cc by 4.0" or
        str(license.get("url","")).lower().replace("http://","https://").rstrip("/")==LICENSE_URL.rstrip("/"))

def archive_metadata(meta):
    files=[f for f in meta["files"] if f["name"] in ARCHIVE_NAMES]
    if len(files)!=4 or {f["name"] for f in files}!=set(ARCHIVE_NAMES):raise ValueError("Expected four exact original range archives.")
    result={}
    for f in files:
        md5=(f.get("computed_md5") or f.get("supplied_md5") or "").lower()
        if not re.fullmatch(r"[0-9a-f]{32}",md5) or not 0<int(f["size"])<=MAX_FILE:raise ValueError("Missing original archive checksum or invalid size.")
        result[f["name"]]={"name":f["name"],"size":int(f["size"]),"md5":md5}
    return result

def source_metadata():
    meta=metadata(API)
    if meta.get("id")!=1512427 or int(meta.get("version",0))!=5 or str(meta.get("doi","")).lower()!=DOI:
        raise ValueError("Expected original Figshare version 5.")
    files=archive_metadata(meta)
    license=meta.get("license",{})
    if cc_by(license):return meta,{"method":"figshare_v5","doi":DOI,"version":5,"license":"CC BY 4.0"}
    if isinstance(license,dict) and any(license.get(k) for k in ("value","name","url")):
        raise ValueError("Unexpected nonempty v5 license; review before training.")
    # Older Figshare versions may expose null license fields. Require explicit
    # rights for the same DOI or an official licensed copy of identical archives.
    try:
        data=metadata("https://api.datacite.org/dois/"+DOI)["data"]["attributes"]
        if str(data.get("doi","")).lower()==DOI and any(
            str(r.get("rightsUri","")).lower().replace("http://","https://").rstrip("/") in (LICENSE_URL.rstrip("/"), LICENSE_URL.rstrip("/")+"/legalcode")
            for r in data.get("rightsList",[])):
            return meta,{"method":"datacite_v5","doi":DOI,"license":"CC BY 4.0","url":LICENSE_URL}
    except (OSError,ValueError,KeyError,TypeError):pass
    latest=metadata("https://api.figshare.com/v2/articles/1512427")
    version=int(latest.get("version",0));doi=f"10.6084/m9.figshare.1512427.v{version}"
    # Latest endpoint can use the unversioned concept DOI; independently
    # retrieve the exact versioned record before trusting it.
    if latest.get("id")!=1512427 or version<5:raise ValueError("Unexpected latest Figshare record.")
    licensed=metadata(f"https://api.figshare.com/v2/articles/1512427/versions/{version}")
    if licensed.get("id")!=1512427 or licensed.get("version")!=version or str(licensed.get("doi","")).lower()!=doi:
        raise ValueError("Unexpected licensed version identity.")
    # The current article endpoint may include license when historical-version
    # endpoints omit it; both records must have the same archive fingerprints.
    if archive_metadata(licensed)!=files or archive_metadata(latest)!=files:
        raise ValueError("Current licensed archive fingerprints differ from v5; do not substitute.")
    if not (cc_by(licensed.get("license")) or cc_by(latest.get("license"))):
        raise ValueError("No explicit CC BY 4.0 license found for the identical official archives.")
    evidence={"method":"figshare_identical_licensed_archives","doi":doi,"version":version,"license":"CC BY 4.0","matched_files":sorted(files.values(),key=lambda r:r["name"])}
    return meta,evidence

def download(out):
    meta,evidence=source_metadata()
    print("License evidence:",evidence,flush=True)
    out.mkdir(parents=True,exist_ok=False)
    records=[]
    for f in meta["files"]:
        name=f["name"]
        if name not in ARCHIVE_NAMES:continue
        url=f.get("download_url") or f.get("downloadUrl")
        if not isinstance(url,str) or not url:raise ValueError("Missing official Figshare download URL for "+name)
        u=urlparse(url)
        if u.scheme!="https" or not u.hostname or not u.hostname.endswith(".figshare.com") or not 0<int(f["size"])<=MAX_FILE:raise ValueError("Unexpected archive metadata.")
        print("Downloading",name, f"({int(f['size'])/1024**2:.1f} MiB)",flush=True)
        target=out/name;h=hashlib.md5();total=0
        with urllib.request.urlopen(url,timeout=120) as r,target.open("xb") as dst:
            for block in iter(lambda:r.read(1024*1024),b""):
                total+=len(block)
                if total>int(f["size"]):raise ValueError("Archive exceeds declared length.")
                h.update(block);dst.write(block)
        expected=f.get("computed_md5") or f.get("supplied_md5")
        if total!=int(f["size"]) or not expected or h.hexdigest().lower()!=expected.lower():raise ValueError("Figshare file checksum mismatch.")
        records.append({"name":name,"size":total,"md5":h.hexdigest(),"sha256":sha_file(target)})
    if len(records)!=4:raise ValueError("Expected exactly four official archive parts.")
    write_json(out/"source.json",{"doi":DOI,"version":5,"license":"CC BY 4.0","license_evidence":evidence,"files":sorted(records,key=lambda r:r["name"])})
    return out

def extract(archives,out):
    out.mkdir(parents=True,exist_ok=False)
    parts=[archives/name for name in ARCHIVE_NAMES]
    if not all(p.is_file() for p in parts):raise ValueError("Need four original parts.")
    def extract_zip(p):
        total=sum(x.stat().st_size for x in out.glob("*.mat"))
        with zipfile.ZipFile(p) as z:
            for item in z.infolist():
                name=Path(item.filename).name
                if not re.fullmatch(r"\d+\.mat",name):continue
                if not 1<=int(Path(name).stem)<=3064 or not 0<item.file_size<=8*1024**2:raise ValueError("Unexpected or oversized MATLAB slice.")
                total+=item.file_size
                if total>8*1024**3:raise ValueError("Decoded dataset exceeds cap.")
                target=out/name
                with z.open(item) as src,target.open("xb") as dst:shutil.copyfileobj(src,dst)
    # Some editions contain four self-contained archives; v5 may be a split ZIP.
    try:
        for p in parts:extract_zip(p)
        if len(list(out.glob("*.mat")))!=3064:raise ValueError("Incomplete archive.")
    except (zipfile.BadZipFile,OSError,ValueError,RuntimeError,NotImplementedError):
        for p in out.glob("*.mat"):p.unlink()
        combined=archives/"combined.zip";fixed=archives/"fixed.zip"
        with combined.open("xb") as dst:
            for p in parts:
                with p.open("rb") as src:shutil.copyfileobj(src,dst)
        subprocess.run(["zip","-FF",str(combined),"--out",str(fixed)],input="y\n",text=True,check=True,timeout=600)
        extract_zip(fixed)
        combined.unlink();fixed.unlink()
    if {int(p.stem) for p in out.glob("*.mat")}!=set(range(1,3065)):raise ValueError("Expected original numbered 3064 MATLAB slices.")

def read_mat(p):
    import h5py
    with h5py.File(p,"r") as f:
        g=f["cjdata"];label=np.asarray(g["label"]).reshape(-1)
        if label.size!=1 or label[0] not in (1,2,3):raise ValueError("Invalid MATLAB label.")
        lab=int(label[0])-1
        raw=np.asarray(g["PID"])
        if raw.dtype.kind in "iu":pid="".join(chr(int(x)) for x in raw.ravel() if int(x)).strip()
        elif raw.dtype.kind in "SU":pid=b"".join(raw.astype("S").ravel()).decode("utf-8").strip()
        else:raise ValueError("Unexpected PID representation.")
        if not pid or len(pid)>128 or lab not in range(3):raise ValueError("Invalid patient or label.")
        # MATLAB v7.3 HDF5 dimension order is reversed.
        a=normalize(np.asarray(g["image"]).T)
    return a,lab,hashlib.sha256(("phase95-published-pid:"+pid).encode()).hexdigest()

def split_rows(rows):
    parent={r["patient_sha256"]:r["patient_sha256"] for r in rows}
    def find(a):
        while parent[a]!=a:parent[a]=parent[parent[a]];a=parent[a]
        return a
    def union(a,b):
        a,b=find(a),find(b)
        if a!=b:parent[max(a,b)]=min(a,b)
    patient_label={};seen={}
    for r in rows:
        pid=r["patient_sha256"];label=r["label"]
        if patient_label.setdefault(pid,label)!=label:raise ValueError("Patient has contradictory labels.")
        for k in ("pixel_sha256","model_pixel_sha256"):
            key=(k,r[k]);prev=seen.setdefault(key,(pid,label))
            if prev[1]!=label:raise ValueError("Cross-class duplicate: stop and audit.")
            union(pid,prev[0])
    groups=defaultdict(list)
    for pid in patient_label:groups[find(pid)].append(pid)
    assign={}
    for label in range(3):
        # Group any exact duplicate patients together before a deterministic patient split.
        selected=sorted(g for g,pids in groups.items() if patient_label[pids[0]]==label)
        random.Random(SEED+label).shuffle(selected)
        n=len(selected);nval=max(1,round(n*.15));ntest=max(1,round(n*.15))
        if n-nval-ntest<1:raise ValueError("Insufficient independent groups.")
        for i,g in enumerate(selected):assign[g]="test" if i<ntest else "val" if i<ntest+nval else "train"
    return {s:sorted([r for r in rows if assign[find(r["patient_sha256"])]==s],key=lambda r:r["slice_id"]) for s in SPLITS}

def prepare(archives,work):
    work.mkdir(parents=True,exist_ok=False)
    receipt=read_json(archives/"source.json")
    if receipt["doi"]!=DOI or receipt["license"]!="CC BY 4.0" or not valid_source_files(receipt["files"]) or not valid_license_evidence(receipt.get("license_evidence"),receipt["files"]):raise ValueError("Invalid source receipt.")
    for r in receipt["files"]:
        if r["name"] not in ARCHIVE_NAMES or sha_file(archives/r["name"])!=r["sha256"]:raise ValueError("Source checksum mismatch.")
    mats=work/"mat";extract(archives,mats)
    png=work/"png";png.mkdir();rows=[]
    for sid in range(1,3065):
        a,label,pid=read_mat(mats/f"{sid}.mat");Image.fromarray(a).save(png/f"{sid}.png")
        rows.append({"slice_id":sid,"label":label,"patient_sha256":pid,"pixel_sha256":pixel_sha(a),"model_pixel_sha256":pixel_sha(model_pixels(a))})
    m={"schema_version":SCHEMA,"dataset_doi":DOI,"source_license":"CC BY 4.0","dataset_kind":"original_figshare_v5","source_files":receipt["files"],"license_evidence":receipt["license_evidence"],"classes":CLASSES,"preprocess":PREPROCESS,"split_seed":SEED,"splits":split_rows(rows)}
    m["manifest_sha256"]=digest(m)
    print(audit_manifest(m));write_json(work/"manifest.json",m)
    for s in SPLITS:
        print(s,len(m["splits"][s]),len({r["patient_sha256"] for r in m["splits"][s]}))
    return m

def main():
    p=argparse.ArgumentParser();p.add_argument("--archives",type=Path,required=True);p.add_argument("--work",type=Path,required=True);p.add_argument("--download",action="store_true")
    a=p.parse_args()
    if a.download:download(a.archives)
    prepare(a.archives,a.work)
if __name__=="__main__":main()
