"""Phase 8.5 integration tests on generated NIfTI and software-only model weights."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import nibabel as nib
import torch
from fastapi.testclient import TestClient
from pydantic import SecretStr
from backend.app.main import app
from backend.app.core.config import settings
from backend.app.services import mri,research
from ml.brain_mri.data import DATASET,PREPROCESS,digest,sha_file,write_json
from ml.brain_mri.model import ARCH,UNet
from ml.brain_mri import hybrid, vlm_refined
from ml.tests.test_phase86 import fixture
from ml.brain_mri.data import voxel_sha
from ml.tests.test_phase821 import Fake
from PIL import Image

TOKEN="fixture-token-not-a-real-password-123456"
HEADERS={"Authorization":"Bearer "+TOKEN}
BINARY={**HEADERS,"Content-Type":"application/octet-stream"}
BASE="/api/v1/mri/assessments"
URL=BASE+"?case_id=SYN-MRI-001&data_mode=synthetic&declare_msd_input=yes"

class Phase85Tests(unittest.TestCase):
    def setUp(self):
        temp=tempfile.TemporaryDirectory();self.addCleanup(temp.cleanup);self.dir=Path(temp.name)
        d=self.dir
        for key,val in (("phase6_api_token",SecretStr(TOKEN)),("phase6_storage_dir",str(d/"breast")),
                        ("phase85_storage_dir",str(d/"mri")),("phase85_checkpoint",str(d/"best.pt")),
                        ("phase85_manifest",str(d/"manifest.json")),("phase85_evaluation",str(d/"evaluation.json")),
                        ("phase85_hybrid_dir",str(d/"hybrid"))):
            p=patch.object(settings,key,val);p.start();self.addCleanup(p.stop)
        self.c=TestClient(app);self.addCleanup(self.c.close)
        # Generated software fixture, not a trained clinical or research checkpoint.
        x=np.random.default_rng(4).normal(10,2,(16,18,16,4)).astype("float32")
        self.image=d/"BRATS_001.nii.gz";nib.save(nib.Nifti1Image(x,np.eye(4)),self.image)
        self.imagehash=sha_file(self.image)
        rows=[{"subject_id":f"BRATS_{i:03}","image_sha256":self.imagehash if i==1 else f"{i:064x}","shape":list(x.shape),"voxel_sha256":voxel_sha(x) if i==1 else f"{i+100:064x}"} for i in range(1,9)]
        payload={"schema_version":"phase8.1-msd-manifest-v1","dataset":DATASET,"preprocessing":PREPROCESS,"splits":{"test":rows,"train":[{"image_sha256":"a"*64,"voxel_sha256":"b"*64}],"val":[{"image_sha256":"c"*64,"voxel_sha256":"d"*64}]}}
        manifest=digest(payload);write_json(d/"manifest.json",{**payload,"manifest_sha256":manifest})
        torch.manual_seed(1)
        model=UNet()
        torch.save({"schema_version":1,"architecture":ARCH,"dataset":DATASET,"preprocessing":PREPROCESS,
                    "state_dict":model.state_dict(),"epoch":1,"manifest_sha256":manifest},d/"best.pt")
        cp=sha_file(d/"best.pt")
        e={"schema_version":"phase8.1-evaluation-v1","dataset":DATASET,"split":"internal_held_out_test","checkpoint_sha256":cp,
            "manifest_sha256":manifest,"metrics":{"volumes":8},"per_volume":[{"subject_id":r["subject_id"]} for r in rows],
            "research_gate":{"passed":True,"clinical_validation":False}}
        write_json(d/"evaluation.json",e)
        for key,val in (("CHECKPOINT_SHA",cp),("MANIFEST_SHA",manifest),("EVALUATION_SHA",sha_file(d/"evaluation.json"))):
            p=patch.object(mri,key,val);p.start();self.addCleanup(p.stop)

    def test_registry_and_auth(self):
        self.assertEqual(self.c.get("/api/v1/mri/models").status_code,401)
        r=self.c.get("/api/v1/mri/models",headers=HEADERS)
        self.assertEqual(r.json()["allowed_test_volumes"],8)
        self.assertNotIn(str(self.dir),r.text)
        self.assertEqual(r.headers["cache-control"],"no-store")
        (self.dir/"best.pt").write_bytes(b"tamper")
        self.assertEqual(self.c.get("/api/v1/mri/models",headers=HEADERS).json()["allowed_test_volumes"],0)
        self.assertEqual(self.c.post(URL,headers=BINARY,content=self.image.read_bytes()).status_code,503)
    def test_invalid_declaration_and_file(self):
        self.assertEqual(self.c.post(URL,headers=HEADERS,content=b"bad").status_code,415)
        self.assertEqual(self.c.post(BASE+"?case_id=REAL-1&data_mode=synthetic&declare_msd_input=yes",headers=BINARY,content=b"bad").status_code,422)
        self.assertEqual(self.c.post(URL.replace("declare_msd_input=yes","declare_msd_input=no"),headers=BINARY,content=b"bad").status_code,422)
        self.assertEqual(self.c.post(URL,headers=BINARY,content=b"not nifti").status_code,422)
        self.assertEqual(list((self.dir/"mri").iterdir()),[])
        with patch.object(mri,"MAX_UPLOAD",2):
            self.assertEqual(self.c.post(URL,headers=BINARY,content=b"123").status_code,413)
    def test_busy(self):
        self.assertTrue(research._ANALYSIS_LOCK.acquire(blocking=False))
        try:self.assertEqual(self.c.post(URL,headers=BINARY,content=b"x").status_code,429)
        finally:research._ANALYSIS_LOCK.release()
    def test_cpu_pipeline_history_download_delete(self):
        r=self.c.post(URL,headers=BINARY,content=self.image.read_bytes())
        self.assertEqual(r.status_code,201,r.text)
        created=r.json();path=created["report_url"];aid=created["assessment_id"]
        self.assertEqual(self.c.get(path).status_code,401)
        report=self.c.get(path,headers=HEADERS).json()
        self.assertEqual(report["declared_modality"],"brain_mri")
        self.assertEqual(report["segmentation"]["canonical_shape"],[16,18,16])
        self.assertEqual(report["segmentation"]["input_sha256"],self.imagehash)
        self.assertEqual(report["hybrid"]["status"],"not_available_for_this_input")
        self.assertEqual(report["clinical_context"]["status"],"not_entered")
        self.assertEqual(report["mri_visualization"]["status"],"flair_and_mask_available")
        self.assertIsNone(report["mri_visualization"]["measurement"]["annotation_volume_cm3"])
        self.assertEqual(self.c.get(path+"/visualization/coronal/8",headers=HEADERS).status_code,200)
        self.assertFalse(report["clinical_validation"])
        self.assertFalse((self.dir/"mri"/aid/"input.nii.gz").exists())
        self.assertEqual(self.c.get(created["artifact_urls"]["segmentation-preview"],headers=HEADERS).headers["content-type"],"image/png")
        mask=self.c.get(created["artifact_urls"]["segmentation-mask"],headers=HEADERS)
        self.assertEqual(mask.headers["content-type"],"application/gzip")
        self.assertEqual(mask.content[:2],b"\x1f\x8b")
        self.assertEqual(self.c.get(path+"/artifacts/unknown",headers=HEADERS).status_code,404)
        self.assertEqual(self.c.get("/api/v1/assessments/"+aid,headers=HEADERS).status_code,404)
        self.assertEqual(self.c.get(BASE,headers=HEADERS).json()["count"],1)
        self.assertEqual(self.c.delete(path,headers=HEADERS).status_code,204)
        self.assertEqual(self.c.get(path,headers=HEADERS).status_code,404)
    def test_phase86_compatible_cpu_and_persistence(self):
        new=self.dir/"unseen.nii.gz";fixture(new)
        url=URL+"&input_mode=compatible_research&declare_compatible_input=yes"
        r=self.c.post(url,headers=BINARY,content=new.read_bytes())
        self.assertEqual(r.status_code,201,r.text)
        data=self.c.get(r.json()["report_url"],headers=HEADERS).json()
        self.assertEqual(data["input_review"]["status"],"format_checks_passed_unvalidated")
        self.assertEqual(data["segmentation"]["input_sha256"],sha_file(new))
        self.assertEqual(data["segmentation"]["canonical_shape"],[64,64,32])
        self.assertEqual(data["hybrid"]["status"],"not_available_for_this_input")
        self.assertEqual(data["mri_visualization"]["status"],"flair_and_mask_available")
        self.assertIsNotNone(data["mri_visualization"]["measurement"]["annotation_volume_cm3"])
        self.assertFalse(data["clinical_validation"])
        p=self.dir/"mri"/r.json()["assessment_id"]
        self.assertFalse((p/"validated.nii").exists())
        self.assertFalse((p/"input.nii.gz").exists())
        self.assertEqual(self.c.get(r.json()["artifact_urls"]["segmentation-mask"],headers=HEADERS).status_code,200)
        self.assertEqual(self.c.delete(r.json()["report_url"],headers=HEADERS).status_code,204)
    def test_phase86_mode_and_bad_upload(self):
        url=URL+"&input_mode=compatible_research"
        self.assertEqual(self.c.post(url,headers=BINARY,content=b"bad").status_code,422)
        self.assertEqual(self.c.post(url+"&declare_compatible_input=yes",headers=BINARY,content=b"bad").status_code,422)
        new=self.dir/"unseen.nii.gz";fixture(new)
        self.assertEqual(self.c.post(URL,headers=BINARY,content=new.read_bytes()).status_code,422)
        self.assertEqual(self.c.post(url+"&declare_compatible_input=yes",headers=BINARY,content=new.read_bytes()+b"extra").status_code,422)
        self.assertEqual(list((self.dir/"mri").iterdir()),[])
    def test_phase86_duplicate_rejected(self):
        # A compatible generated image matching frozen decoded identity is rejected.
        new=self.dir/"unseen.nii.gz";x=fixture(new)
        from ml.brain_mri import compatible
        with patch.object(compatible,"cohort_identity",return_value="train"):
            url=URL+"&input_mode=compatible_research&declare_compatible_input=yes"
            self.assertEqual(self.c.post(url,headers=BINARY,content=new.read_bytes()).status_code,422)
    def test_historical_exact_binding_and_conflicts(self):
        # Construct software-fixture historical report with known conflicting display pixels.
        h=self.dir/"hybrid";h.mkdir()
        inf={"schema_version":"phase8.1-inference-v1","declared_modality":"brain_mri","channels":hybrid.CHANNELS,
             "checkpoint_sha256":mri.CHECKPOINT_SHA,"manifest_sha256":mri.MANIFEST_SHA,"input_sha256":self.imagehash,
             "canonical_shape":[16,18,16],"preview_axial_index":8,"predicted_foreground_voxels":0}
        src=self.dir/"source";src.mkdir();write_json(src/"inf.json",inf)
        records=[];a=np.zeros((64,64,3),np.uint8);a[8:56,8:32]=60;a[8:56,32:56]=200
        for c in ("FLAIR","T2w"):
            name=f"axial_8_{c}.png";image=Image.fromarray(a);image.save(src/name)
            records.append({"axial_index":8,"sequence":c,"image":name,"image_sha256":sha_file(src/name),
                            "display_window":[0,255],"observations":[vlm_refined.observe(Fake(["B","A"]),image,"brightness_pattern"),
                            vlm_refined.observe(Fake(["A","B"]),image,"outline")]})
        report={"schema_version":vlm_refined.PROTOCOL,"review_required":True,"clinical_validation":False,
                "provenance":{"image_sha256":self.imagehash,"checkpoint_sha256":mri.CHECKPOINT_SHA,"manifest_sha256":mri.MANIFEST_SHA,
                              "inference_sha256":sha_file(src/"inf.json")},"records":records,"summary":vlm_refined.summary(records)}
        write_json(src/"obs.json",report)
        hybrid.run(src/"obs.json",src,src/"inf.json",h/"run")
        d=h/"run"
        with patch.multiple(mri,DEMO_INPUT_SHA=self.imagehash,HYBRID_SHA=sha_file(d/"hybrid_observations.json"),
                            OBS_SHA=sha_file(d/"source_vlm_observations.json"),INFERENCE_SHA=sha_file(d/"source_inference.json")):
            result=mri.historical_hybrid(inf)
            self.assertEqual(result["status"],"historical_review_required")
            self.assertEqual(result["proxy_conflicts"],2)
            self.assertEqual(result["human_confirmed_observations"],0)
            wrong={**inf,"canonical_shape":[24,24,24]}
            self.assertEqual(mri.historical_hybrid(wrong)["status"],"historical_artifact_unavailable_or_invalid")
            (d/"axial_8_FLAIR.png").write_bytes(b"tamper")
            self.assertEqual(mri.historical_hybrid(inf)["status"],"historical_artifact_unavailable_or_invalid")
