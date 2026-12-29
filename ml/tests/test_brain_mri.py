"""Software-contract tests only. All NIfTI fixtures are generated arrays, not patient data."""
import argparse
import json
from pathlib import Path
import tarfile
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from ml.brain_mri import data
from ml.brain_mri.model import UNet,volume_metrics,predict,region_loss
from ml.brain_mri.run import train,evaluate,infer

try:import nibabel as nib
except ImportError:nib=None

class MRIContractTests(unittest.TestCase):
    def test_subject_split(self):
        names=[f"BRATS_{i:03}.nii.gz" for i in range(60)]
        a=data.split_names(names,60,42)
        self.assertEqual({k:len(v) for k,v in a.items()},{"train":42,"val":9,"test":9})
        self.assertEqual(len(set(sum(a.values(),[]))),60)
        self.assertEqual(a,data.split_names(names,60,42))
        self.assertNotEqual(a,data.split_names(names,60,43))
    def test_metrics(self):
        y=np.array([True,True,False,False])
        self.assertEqual(volume_metrics(y,y)["dice"],1.)
        self.assertEqual(volume_metrics(np.zeros_like(y),y)["dice"],0.)
        d=volume_metrics(np.array([True,False,True,False]),y)
        self.assertEqual(d["dice"],.5);self.assertEqual(d["iou"],1/3)
        self.assertEqual(d["foreground_recall"],.5)
    def test_model_native_shape_and_gradient(self):
        import torch
        torch.set_num_threads(2)
        m=UNet()
        x=torch.randn(2,4,160,160);y=torch.zeros(2,1,160,160);y[0,:,20:45,20:45]=1
        output=m(x);self.assertEqual(tuple(output.shape),(2,1,160,160))
        loss=region_loss(output,y);self.assertTrue(torch.isfinite(loss));loss.backward()
        result=predict(m,x,(21,17,2),"cpu",1)
        self.assertEqual(result.shape,(21,17,2));self.assertEqual(result.dtype,np.bool_)
    def test_sampling(self):
        import random
        y=np.zeros((16,16,80),bool);y[:,:,10:50]=True
        idx=data.training_indices(y,random.Random(1))
        self.assertEqual(len(idx),36)
        self.assertEqual(sum(y[:,:,i].any() for i in idx),24)

@unittest.skipIf(nib is None,"Install requirements-phase8_1.txt for NIfTI tests.")
class NiftiTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.base=Path(self.temp.name);self.root=self.base/"Task01_BrainTumour"
        (self.root/"imagesTr").mkdir(parents=True);(self.root/"labelsTr").mkdir()
        rows=[]
        for n in range(12):
            fname=f"BRATS_{n:03}.nii.gz"
            x=np.random.default_rng(n).normal(5,1,(16,20,16,4)).astype(np.float32)
            y=np.zeros(x.shape[:3],np.uint8);y[4:10,6:14,4:12]=1;y[6:9,8:12,5:10]=3
            x[y>0,0]+=8
            nib.save(nib.Nifti1Image(x,np.eye(4)),self.root/"imagesTr"/fname)
            nib.save(nib.Nifti1Image(y,np.eye(4)),self.root/"labelsTr"/fname)
            rows.append({"image":"./imagesTr/"+fname,"label":"./labelsTr/"+fname})
        self.meta={"modality":{"0":"FLAIR","1":"T1w","2":"t1gd","3":"T2w"},"labels":{"0":"background","1":"edema","2":"non-enhancing tumor","3":"enhancing tumor"},"numTraining":12,"training":rows}
        data.write_json(self.root/"dataset.json",self.meta)
    def test_bad_metadata(self):
        m=dict(self.meta);m["modality"]={**m["modality"],"0":"T2"}
        with self.assertRaises(ValueError):data.metadata_cases(m)
        m=dict(self.meta);m["labels"]={"0":"background","1":"edema","2":"non-enhancing","4":"enhancing"}
        with self.assertRaises(ValueError):data.metadata_cases(m)
    def test_bad_geometry_channel_and_label(self):
        im=self.root/"imagesTr/BRATS_000.nii.gz";la=self.root/"labelsTr/BRATS_000.nii.gz"
        x,y,aff=data.read_volume(im,la)
        self.assertEqual(x.shape,(16,20,16,4));self.assertEqual(y.dtype,np.bool_)
        a,mask=data.resized(x,y)
        self.assertEqual(tuple(a.shape),(16,4,160,160));self.assertEqual(tuple(mask.shape),(16,1,160,160))
        self.assertEqual(set(mask.unique().tolist()),{0.,1.})
        bad=self.base/"bad.nii.gz"
        affine=np.eye(4);affine[0,3]=2
        nib.save(nib.Nifti1Image(y.astype(np.uint8),affine),bad)
        with self.assertRaises(ValueError):data.read_volume(im,bad)
        nib.save(nib.Nifti1Image(x[:,:,:,0],np.eye(4)),bad)
        with self.assertRaises(ValueError):data.read_volume(bad)
        nib.save(nib.Nifti1Image(y.astype(np.uint8)*4,np.eye(4)),bad)
        with self.assertRaises(ValueError):data.read_volume(im,bad)
    def test_extract_audit_and_tamper(self):
        arc=self.base/"task.tar"
        with tarfile.open(arc,"w") as t:t.add(self.root,arcname=self.root.name)
        extracted=self.base/"extracted"
        data.extract_subset(arc,extracted,12,42)
        self.assertEqual(len(list((extracted/"imagesTr").glob("*.nii.gz"))),12)
        mf=self.base/"manifest.json";counts=data.prepare(extracted,mf,12,42)
        self.assertEqual(counts,{"train":8,"val":2,"test":2})
        m=data.load_manifest(extracted,mf)
        img=extracted/m["splits"]["train"][0]["image"]
        with img.open("ab") as f:f.write(b"changed")
        with self.assertRaises(ValueError):data.load_manifest(extracted,mf)
    def test_duplicate_and_traversal(self):
        import shutil,io
        shutil.copyfile(self.root/"imagesTr/BRATS_000.nii.gz",self.root/"imagesTr/BRATS_001.nii.gz")
        with self.assertRaisesRegex(ValueError,"duplicate"):data.prepare(self.root,self.base/"dup.json",12,42)
        arc=self.base/"unsafe.tar"
        with tarfile.open(arc,"w") as t:
            bad=tarfile.TarInfo("../escape");bad.size=1;t.addfile(bad,io.BytesIO(b"x"))
        with self.assertRaisesRegex(ValueError,"Unsafe"):data.extract_subset(arc,self.base/"out",12,42)
    def test_complete_fixture_pipeline(self):
        # Small 32px test setting only. Default 160px network is separately exercised.
        with patch.dict(data.PREPROCESS,{"input_size":32}):
            mf=self.base/"manifest.json";data.prepare(self.root,mf,12,42)
            args=argparse.Namespace(root=self.root,manifest=mf,output=self.base/"training",device="cpu",
                         batch_size=4,epochs=1,patience=1,lr=.001,seed=42,require_cuda=False)
            run=train(args);self.assertEqual(run["status"],"completed")
            cp=args.output/"best.pt"
            report=evaluate(argparse.Namespace(root=self.root,manifest=mf,output=self.base/"evaluation",device="cpu",batch_size=4,checkpoint=cp))
            self.assertEqual(report["metrics"]["volumes"],2)
            self.assertFalse(report["research_gate"]["passed"])
            m=data.load_manifest(self.root,mf);im=self.root/m["splits"]["test"][0]["image"]
            opts=argparse.Namespace(image=im,checkpoint=cp,device="cpu",batch_size=4,output=self.base/"inference",declare_msd_input=True)
            result=infer(opts)
            self.assertTrue(result["review_required"]);self.assertEqual(result["canonical_shape"],[16,20,16])
            self.assertEqual(nib.load(str(opts.output/"prediction.nii.gz")).shape,(16,20,16))
            self.assertTrue((opts.output/"preview.png").is_file())
            opts.declare_msd_input=False
            with self.assertRaises(ValueError):infer(opts)
if __name__=="__main__":unittest.main()
