"""Phase 9.4 bounded derived research visualization, separate from base report.
No model inference, no raw MRI retention and no classification.
"""
import gzip
import hashlib
import io
import json
import os
import struct
from tempfile import NamedTemporaryFile
import numpy as np
from fastapi import HTTPException
from backend.app.services import report_db, research as shared
from ml.brain_mri.data import digest,sha_file

FILE="flair_viewer.bin"
SCHEMA="phase9.4-flair-viewer-v1"
MAX_VOXELS=16_000_000
MAX_CACHE=MAX_VOXELS+65536
PLANES={"sagittal":0,"coronal":1,"axial":2}
WARNING="Experimental annotation region includes edema; not cancer volume, diagnosis, grade or probability. Canonical indices are array positions, not clinical coordinates."

def sha(b):return hashlib.sha256(b).hexdigest()

def bounded_gzip(data,limit):
    with gzip.GzipFile(fileobj=io.BytesIO(data)) as f:
        raw=f.read(limit+1)
    if len(raw)>limit:raise ValueError("Decoded artifact too large.")
    return raw

def mask(p,base):
    import nibabel as nib
    seg=base["segmentation"]
    shape=tuple(seg["canonical_shape"])
    if len(shape)!=3 or any(type(d)!=int or not 16<=d<=512 for d in shape) or np.prod(shape)>MAX_VOXELS:
        raise ValueError("Invalid canonical dimensions.")
    data=shared._safe_read(p,p/"prediction.nii.gz")
    raw=bounded_gzip(data,MAX_VOXELS+65536)
    im=nib.Nifti1Image.from_bytes(raw)
    if im.shape!=shape or im.get_data_dtype()!=np.dtype("uint8") or nib.aff2axcodes(im.affine)!=("R","A","S"):
        raise ValueError("Invalid mask geometry or storage type.")
    a=np.asanyarray(im.dataobj)
    det=abs(float(np.linalg.det(im.affine[:3,:3])))
    if not np.isfinite(im.affine).all() or not np.isfinite(det) or det<=1e-8 or not np.isin(a,[0,1]).all() or int(a.sum())!=seg["predicted_foreground_voxels"]:
        raise ValueError("Mask failed validation.")
    return a.astype(np.uint8,copy=False),im,sha(data)

def units(base,im,source_units=None):
    # Current inference saves a new mask header which may omit spatial units.
    # For legacy compatible inputs use only the explicit checked declaration and matching spacing.
    if source_units=="mm" or im.header.get_xyzt_units()[0]=="mm":
        return "nifti_header_mm"
    review=base.get("input_review",{})
    v=review.get("validation",{})
    if (review.get("mode")=="compatible_research" and v.get("operator_declaration")=="authorized_deidentified_skull_stripped_coregistered_msd_order_mm"
        and v.get("header_spatial_units") in ("mm","unknown") and source_units in (None,"unknown","mm") and
        np.allclose(np.linalg.norm(im.affine[:3,:3],axis=0),v.get("canonical_voxel_spacing_mm",[]),rtol=0,atol=1e-4)):
        return "nifti_header_mm" if v["header_spatial_units"]=="mm" else "operator_declared_mm"
    return None

def read_cache(p,base,mask_hash,shape):
    path=p/FILE
    if not path.exists() and not path.is_symlink():return None,None
    raw=shared._safe_read(p,path,MAX_CACHE)
    n=struct.unpack(">I",raw[:4])[0]
    if not 0<n<=8192:raise ValueError("Invalid cache header.")
    meta=json.loads(raw[4:4+n]);payload=raw[4+n:]
    if (meta.get("schema_version")!=SCHEMA or meta.get("base_sha256")!=digest(base) or
        meta.get("mask_sha256")!=mask_hash or meta.get("input_sha256")!=base["segmentation"]["input_sha256"] or
        meta.get("shape")!=list(shape) or meta.get("flair_sha256")!=sha(payload) or
        meta.get("spatial_units") not in ("mm","unknown","meter","micron") or
        meta.get("metadata_sha256")!=digest({k:v for k,v in meta.items() if k!="metadata_sha256"})):
        raise ValueError("Cache provenance mismatch.")
    decoded=bounded_gzip(payload,int(np.prod(shape)))
    if len(decoded)!=int(np.prod(shape)):raise ValueError("Invalid cache size.")
    return np.frombuffer(decoded,dtype=np.uint8).reshape(shape),meta

def build_cache(source,p,base):
    import nibabel as nib
    if sha_file(source)!=base["segmentation"]["input_sha256"]:raise ValueError("Original MRI checksum mismatch.")
    a,mi,mask_hash=mask(p,base)
    im=nib.load(str(source))
    if len(im.shape)!=4 or im.shape[-1]!=4 or np.prod(im.shape)>4*MAX_VOXELS or any(not 16<=d<=512 for d in im.shape[:3]):
        raise ValueError("Invalid MRI dimensions.")
    source_units=im.header.get_xyzt_units()[0]
    im=nib.as_closest_canonical(im)
    if im.shape[:3]!=a.shape or not np.allclose(im.affine,mi.affine,rtol=0,atol=1e-4):
        raise ValueError("MRI and mask grid mismatch.")
    flair=np.asarray(im.dataobj[...,0],dtype=np.float32)
    if not np.isfinite(flair).all():raise ValueError("Invalid MRI intensity.")
    nz=flair[flair!=0]
    if len(nz)<32:raise ValueError("Missing FLAIR intensity.")
    low,high=np.percentile(nz,[1,99])
    if not np.isfinite([low,high]).all() or high<=low:raise ValueError("Cannot scale FLAIR.")
    display=np.clip((flair-low)/(high-low),0,1)
    display[flair==0]=0
    raw=(display*255).astype(np.uint8).tobytes(order="C")
    payload=gzip.compress(raw,compresslevel=3,mtime=0)
    meta={"schema_version":SCHEMA,"base_sha256":digest(base),"mask_sha256":mask_hash,
          "input_sha256":base["segmentation"]["input_sha256"],"shape":list(a.shape),
          "spatial_units":source_units,"flair_sha256":sha(payload),
          "normalization":"nonzero_global_percentiles_1_99_uint8"}
    meta["metadata_sha256"]=digest(meta)
    header=json.dumps(meta,allow_nan=False,separators=(",",":")).encode()
    packet=struct.pack(">I",len(header))+header+payload
    if len(packet)>MAX_CACHE:raise ValueError("Viewer cache too large.")
    return packet

def state(p,base):
    try:
        a,im,mh=mask(p,base)
    except Exception:
        return {"status":"mask_unavailable","classification_status":"not_performed","warning":WARNING}
    # The mask is useful on old reports even if the image preview was not retained.
    try:
        flair,meta=read_cache(p,base,mh,a.shape)
        status="flair_and_mask_available" if flair is not None else "mask_only"
    except Exception:
        status="mask_only_cache_invalid";meta=None
    try:unit=units(base,im,meta["spatial_units"] if meta else None)
    except (ValueError,TypeError,KeyError):unit=None
    v=abs(float(np.linalg.det(im.affine[:3,:3]))) if unit else None
    return {"status":status,"axes":"canonical_RAS_array_indices","planes":{k:int(a.shape[i]) for k,i in PLANES.items()},
            "measurement":{"annotation_volume_cm3":int(a.sum())*v/1000 if v is not None else None,
                           "voxel_volume_mm3":v,"units_source":unit or "unverified_spatial_units",
                           "annotation_voxels":int(a.sum()),"grid_fraction":int(a.sum())/a.size},
            "classification_status":"not_performed","warning":WARNING}

def render(p,base,plane,index):
    from PIL import Image,ImageDraw
    axis=PLANES[plane]
    a,im,mh=mask(p,base)
    if not 0<=index<a.shape[axis]:raise HTTPException(422,"Slice index outside canonical grid.")
    try:flair,_=read_cache(p,base,mh,a.shape)
    except Exception:flair=None
    def section(x):return np.flipud(np.take(x,index,axis=axis).T)
    m=section(a).astype(bool)
    mask_img=Image.fromarray(m.astype(np.uint8)*255).convert("RGB")
    if flair is None:
        panels=[("Binary predicted mask (image not retained)",mask_img)]
    else:
        gray=section(flair)
        rgb=np.repeat(gray[:,:,None],3,axis=2)
        overlay=rgb.copy()
        overlay[m]=(rgb[m].astype(float)*.55+np.array([255,205,30])*.45).astype(np.uint8)
        panels=[("FLAIR (display only)",Image.fromarray(gray).convert("RGB")),("Predicted region overlay",Image.fromarray(overlay)),("Binary predicted mask",mask_img)]
    h,w=m.shape
    # Display raster is bounded, no clinical measurement from display pixels.
    scale=min(1.5,420/max(h,w));dims=(max(1,int(w*scale)),max(1,int(h*scale)))
    cell=max(dims[0]+12,250)
    out=Image.new("RGB",(cell*len(panels),dims[1]+51),"#10191e");d=ImageDraw.Draw(out)
    d.text((8,5),f"{plane.title()} index {index} - research-only",fill="white")
    for n,(label,img) in enumerate(panels):
        d.text((n*cell+8,23),label,fill="white")
        out.paste(img.resize(dims,Image.Resampling.NEAREST),(n*cell+(cell-dims[0])//2,43))
    b=io.BytesIO();out.save(b,format="PNG");return b.getvalue()

def attach_source(aid,source):
    from backend.app.services import mri,neurology
    with shared._STORE_LOCK:
        root=mri.root();p=shared._directory(root,aid)
        base=report_db.load(p,"BRAIN")
        if base.get("declared_modality")!="brain_mri" or base.get("data_mode")!="synthetic_research":raise HTTPException(422,"Not a supported research MRI report.")
        packet=build_cache(source,p,base)
        target=p/FILE
        if target.is_symlink():raise HTTPException(422,"Unsafe visualization path.")
        previous=target.stat().st_size if target.is_file() else 0
        if shared._size(p)-previous+len(packet)>shared.MAX_RESULT_BYTES or sum(shared._size(x) for x in shared._saved(root))-previous+len(packet)>shared.MAX_STORAGE_BYTES:
            raise HTTPException(507,"Viewer cache exceeds storage quota.")
        tmp=None
        try:
            with NamedTemporaryFile(dir=p,prefix=".viewer-",delete=False) as f:
                tmp=f.name;f.write(packet);f.flush();os.fsync(f.fileno())
            os.replace(tmp,target)
        finally:
            if tmp and os.path.exists(tmp):os.unlink(tmp)
        return neurology.attach(p,base)

def get_slice(aid,plane,index):
    from backend.app.services import mri
    with shared._STORE_LOCK:
        p=shared._directory(mri.root(),aid);base=report_db.load(p,"BRAIN")
        try:return render(p,base,plane,index)
        except HTTPException:raise
        except Exception:raise HTTPException(422,"Stored MRI visualization is unavailable.") from None
