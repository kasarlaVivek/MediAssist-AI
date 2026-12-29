"""Phase 8.6 bounded NIfTI-1 ingestion for declared standardized research MRI.

Not a DICOM reader, registration engine, sequence classifier, or clinical validator.
"""
import struct
import zlib
from pathlib import Path
import numpy as np
from .data import read_volume, voxel_sha, sha_file, CHANNELS

MAX_COMPRESSED=128*1024*1024
MAX_DECODED=256*1024*1024
# Scalar integer/float types only; no complex, RGB, binary or extensions.
TYPES={2:8,4:16,8:32,16:32,64:64,256:8,512:16,768:32}
CHUNK=1024*1024

def header_size(h):
    if len(h)<352:raise ValueError("Truncated NIfTI header.")
    endian="<" if struct.unpack_from("<i",h)[0]==348 else ">"
    if struct.unpack_from(endian+"i",h)[0]!=348 or h[344:348]!=b"n+1\0" or h[348:352]!=b"\0"*4:
        raise ValueError("Expected unextended single-file NIfTI-1.")
    dim=struct.unpack_from(endian+"8h",h,40)
    dt,bits=struct.unpack_from(endian+"2h",h,70)
    offset=struct.unpack_from(endian+"f",h,108)[0]
    if dim[0]!=4 or dim[4]!=4 or any(d not in (0,1) for d in dim[5:]) or any(not 32<=d<=320 for d in dim[1:4]) or int(np.prod(dim[1:5],dtype=np.int64))>64_000_000:
        raise ValueError("Expected bounded four-sequence volume.")
    if dt not in TYPES or TYPES[dt]!=bits or offset!=352:
        raise ValueError("Unsupported NIfTI datatype or offset.")
    size=352+int(np.prod(dim[1:5],dtype=np.int64))*bits//8
    if size>MAX_DECODED:raise ValueError("Decoded NIfTI exceeds limit.")
    return size

def unpack_single(source,destination):
    """Decompress one gzip member with a hard output cap before nibabel opens it."""
    source,destination=Path(source),Path(destination)
    if not 0<source.stat().st_size<=MAX_COMPRESSED:raise ValueError("Compressed file exceeds limit.")
    decoder=zlib.decompressobj(16+zlib.MAX_WBITS)
    total=0;expected=None;head=bytearray()
    try:
        with source.open("rb") as src,destination.open("xb") as dst:
            for block in iter(lambda:src.read(CHUNK),b""):
                if decoder.eof:raise ValueError("Trailing or concatenated gzip data.")
                pending=block
                while pending:
                    out=decoder.decompress(pending,CHUNK)
                    pending=decoder.unconsumed_tail
                    if decoder.unused_data:raise ValueError("Trailing or concatenated gzip data.")
                    total+=len(out)
                    if total>MAX_DECODED:raise ValueError("Decoded NIfTI exceeds limit.")
                    if expected is None:
                        head.extend(out[:352-len(head)])
                        if len(head)==352:expected=header_size(head)
                    if expected is not None and total>expected:raise ValueError("Unexpected decoded length.")
                    dst.write(out)
            if not decoder.eof or expected is None or total!=expected:
                raise ValueError("Truncated or invalid NIfTI gzip stream.")
    except (zlib.error,ValueError) as exc:
        destination.unlink(missing_ok=True)
        raise ValueError("Invalid or unsupported bounded NIfTI-1 gzip.") from exc
    return total

def inspect(source,destination):
    """Return software checks + canonical voxel identity. Semantic declarations unverified."""
    import nibabel as nib
    size=unpack_single(source,destination)
    im=nib.load(str(destination),mmap=False)
    if not isinstance(im,nib.Nifti1Image):raise ValueError("NIfTI-1 required.")
    q,qcode=im.get_qform(coded=True);s,scode=im.get_sform(coded=True)
    if not (qcode or scode):raise ValueError("A declared spatial transform is required.")
    if qcode and scode and not np.allclose(q,s,rtol=0,atol=0.1):
        raise ValueError("Conflicting qform and sform.")
    affine=im.affine
    if not np.isfinite(affine).all():raise ValueError("Invalid affine.")
    steps=np.linalg.norm(affine[:3,:3],axis=0)
    if not np.all((steps>=.8)&(steps<=1.25)):raise ValueError("Expected near-isotropic 1 mm research grid.")
    directions=affine[:3,:3]/steps
    if not np.allclose(directions.T@directions,np.eye(3),atol=.01) or np.min(np.max(np.abs(directions),axis=0))<.995:
        raise ValueError("Oblique or sheared grid; offline standardization required.")
    units=im.header.get_xyzt_units()[0]
    if units not in ("mm","unknown"):raise ValueError("Expected millimetre spatial units or declared mm if missing.")
    x,_,canonical_affine=read_volume(destination)
    if not (64<=x.shape[0]<=320 and 64<=x.shape[1]<=320 and 32<=x.shape[2]<=256):
        raise ValueError("Canonical field of view outside research bounds.")
    ratios=[]
    for c in range(4):
        v=x[...,c]
        ratio=float(np.count_nonzero(v)/v.size)
        if not .01<=ratio<=.90 or float(np.max(np.abs(v)))>1e10:
            raise ValueError("Channel fails background or intensity sanity check.")
        ratios.append(round(ratio,5))
    return {"format":"bounded_single_member_nifti1_gzip","decoded_bytes":size,
            "canonical_shape":list(x.shape[:3]),"declared_channels":CHANNELS,
            "canonical_voxel_spacing_mm":np.linalg.norm(canonical_affine[:3,:3],axis=0).tolist(),
            "header_spatial_units":units,"channel_nonzero_fractions":ratios,
            "voxel_sha256":voxel_sha(x),"source_sha256":sha_file(source),
            "checks":"software_geometry_and_intensity_only",
            "operator_declaration":"authorized_deidentified_skull_stripped_coregistered_msd_order_mm",
            "limitations":["Sequence identity, co-registration, skull stripping, de-identification and anatomical coverage are operator-declared; not independently verified.","Format compatibility does not establish model generalization or clinical suitability."]}

def cohort_identity(manifest,source_sha,voxel_sha_value):
    """Exact decoded and compressed audit against all frozen development splits."""
    for split in ("train","val","test"):
        rows=manifest["splits"][split]
        if not rows:raise ValueError("Missing development split.")
        for r in rows:
            if not all(isinstance(r.get(k),str) and len(r[k])==64 and all(c in "0123456789abcdef" for c in r[k]) for k in ("image_sha256","voxel_sha256")):
                raise ValueError("Missing development identities.")
            if source_sha==r["image_sha256"] or voxel_sha_value==r["voxel_sha256"]:
                return split
    return None
