"""Software input checks using generated nonclinical arrays."""
import gzip
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import nibabel as nib
import numpy as np
from ml.brain_mri import compatible as c, evaluate_unseen as ev
from ml.brain_mri.data import voxel_sha,sha_file

def fixture(path,shape=(64,64,32,4),affine=None,constant=False):
    x=np.zeros(shape,np.float32)
    if len(shape)==4:
        x[8:-8,8:-8,4:-4,:]=np.random.default_rng(86).uniform(1,10,x[8:-8,8:-8,4:-4,:].shape)
        if constant:x[...,0]=1
    im=nib.Nifti1Image(x,np.eye(4) if affine is None else affine)
    im.header.set_xyzt_units("mm")
    nib.save(im,path)
    return x

class Phase86InputTests(unittest.TestCase):
    def setUp(self):
        t=tempfile.TemporaryDirectory();self.addCleanup(t.cleanup);self.p=Path(t.name)
    def test_valid_and_duplicate_identity(self):
        im=self.p/"a.nii.gz";x=fixture(im)
        info=c.inspect(im,self.p/"a.nii")
        self.assertEqual(info["voxel_sha256"],voxel_sha(x));self.assertEqual(info["source_sha256"],sha_file(im))
        rows={k:[{"image_sha256":str(i+1)*64,"voxel_sha256":str(i+4)*64}] for i,k in enumerate(("train","val","test"))}
        manifest={"splits":rows}
        self.assertIsNone(c.cohort_identity(manifest,info["source_sha256"],info["voxel_sha256"]))
        rows["train"][0]["voxel_sha256"]=info["voxel_sha256"]
        self.assertEqual(c.cohort_identity(manifest,"0"*64,info["voxel_sha256"]),"train")
    def test_corrupt_trailing_and_oversize(self):
        im=self.p/"a.nii.gz";fixture(im);b=im.read_bytes()
        for i,data in enumerate((b"random",b[:-3],b+b,b+b"garbage",gzip.compress(b"\x00"*1024))):
            file=self.p/f"bad{i}.nii.gz";file.write_bytes(data)
            with self.subTest(i=i),self.assertRaises(ValueError):c.inspect(file,self.p/f"bad{i}.nii")
        with patch.object(c,"MAX_DECODED",100):
            with self.assertRaises(ValueError):c.inspect(im,self.p/"limited.nii")
    def test_incompatible_geometry_and_channels(self):
        for i,kw in enumerate(({"shape":(64,64,32)},{"shape":(64,64,32,3)},{"affine":np.diag([2,1,1,1])},{"constant":True})):
            im=self.p/f"bad{i}.nii.gz";fixture(im,**kw)
            with self.subTest(i=i),self.assertRaises(ValueError):c.inspect(im,self.p/f"bad{i}.nii")
    def test_unextended_header_and_exact_payload(self):
        im=self.p/"a.nii.gz";fixture(im)
        raw=bytearray(gzip.decompress(im.read_bytes()))
        for i,r in enumerate((raw+b"x",raw[:-1],raw[:348]+b"\x01\x00\x00\x00"+raw[352:])):
            f=self.p/f"invalid{i}.nii.gz";f.write_bytes(gzip.compress(r))
            with self.assertRaises(ValueError):c.unpack_single(f,self.p/f"invalid{i}.nii")
    def test_deterministic_selection_no_dev_ids(self):
        names=[f"BRATS_{i:03}.nii.gz" for i in range(1,30)]
        meta={"modality":{"0":"FLAIR","1":"T1w","2":"T1gd","3":"T2w"},"labels":{"0":"background","1":"a","2":"b","3":"c"},"training":[{"image":"imagesTr/"+n,"label":"labelsTr/"+n} for n in names],"numTraining":len(names)}
        m={"splits":{"train":[{"subject_id":"BRATS_001"}],"val":[{"subject_id":"BRATS_002"}],"test":[{"subject_id":"BRATS_003"}]}}
        picked=ev.select(meta,m)
        self.assertEqual(len(picked),8);self.assertEqual(picked,ev.select(meta,m));self.assertFalse(set(picked)&set(names[:3]))
