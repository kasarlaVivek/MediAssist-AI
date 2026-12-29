import base64,io,json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
import numpy as np
from PIL import Image
import torch
from fastapi.testclient import TestClient
from pydantic import SecretStr
from backend.app.main import app
from backend.app.core.config import settings
from ml.brain_classifier import common,infer
from ml.tests.test_phase95 import row,manifest,write_bundle

BASE="/api/v1/brain-classifier"
TOKEN="phase95-fixture-token-not-real-123456789"
HEAD={"Authorization":"Bearer "+TOKEN}

class Phase95ApiTests(TestCase):
    def setUp(self):
        t=TemporaryDirectory();self.addCleanup(t.cleanup);p=Path(t.name);self.bundle=p/"bundle";self.bundle.mkdir()
        for k,v in (("phase6_api_token",SecretStr(TOKEN)),("phase95_bundle_dir",str(self.bundle)),("phase95_storage_dir",str(p/"class")),("phase85_storage_dir",str(p/"mri")),("phase6_storage_dir",str(p/"breast"))):
            q=patch.object(settings,k,v);q.start();self.addCleanup(q.stop)
        self.c=TestClient(app);self.addCleanup(self.c.close)
        self.a=np.random.default_rng(900).integers(0,256,(512,512),dtype=np.uint8)
        a=io.BytesIO();Image.fromarray(self.a).save(a,format="PNG")
        self.body={"case_id":"SYN-CLASS-001","data_mode":"synthetic","declare_known_tumor_t1ce":True,"input_mode":"approved_held_out","image_base64":base64.b64encode(a.getvalue()).decode()}
    def test_unavailable_protected_input(self):
        self.assertEqual(self.c.get(BASE+"/models").status_code,401)
        self.assertEqual(self.c.get(BASE+"/models",headers=HEAD).json()["status"],"missing_invalid_or_failed_research_bundle")
        self.assertEqual(self.c.post(BASE+"/assessments",headers=HEAD,json=self.body).status_code,503)
        for v in (False,1,"yes"):
            body={**self.body,"declare_known_tumor_t1ce":v}
            self.assertEqual(self.c.post(BASE+"/assessments",headers=HEAD,json=body).status_code,422)
        self.assertEqual(self.c.post(BASE+"/assessments",headers=HEAD,json={**self.body,"modality":"brain_mri"}).status_code,422)
    def test_fixture_cpu_inference_gradcam_and_history(self):
        # Random weights only in isolated fixture, never shipped or represented as trained.
        torch.set_num_threads(2);torch.manual_seed(7)
        m=manifest({"train":[row(i+1,i,f"tr{i}") for i in range(3)],"val":[row(i+4,i,f"va{i}") for i in range(3)],"test":[row(i+7,i%3,f"te{i}",self.a if i==0 else None) for i in range(30)]})
        model=common.make_model(False)
        with torch.no_grad():model.classifier[1].bias.copy_(torch.tensor([2.,0.,0.]))
        ck={"schema_version":common.SCHEMA,"architecture":common.ARCH,"classes":common.CLASSES,"preprocess":common.PREPROCESS,"manifest_sha256":m["manifest_sha256"],"epoch":1,"state_dict":model.state_dict()}
        buf=io.BytesIO();torch.save(ck,buf)
        p=np.full((30,3),.05);p[np.arange(30),np.arange(30)%3]=.9
        write_bundle(self.bundle,m,p,buf.getvalue())
        with patch.object(infer,"audit_manifest",side_effect=lambda x:common.audit_manifest(x,strict=False)),patch("ml.brain_mri.run.infer",side_effect=AssertionError("Independent classifier")):
            self.assertEqual(self.c.get(BASE+"/models",headers=HEAD).json()["status"],"research_bundle_verified")
            r=self.c.post(BASE+"/assessments",headers=HEAD,json=self.body)
        self.assertEqual(r.status_code,201,r.text)
        id=r.json()["assessment_id"];url=BASE+"/assessments/"+id
        report=self.c.get(url,headers=HEAD).json()
        self.assertTrue(report["report_id"].startswith("MA-BRAINCLASS-"))
        self.assertEqual(report["input_review"]["status"],"exact_held_out_slice")
        self.assertEqual(report["classifier"]["experimental_prediction"],"meningioma")
        self.assertAlmostEqual(sum(report["classifier"]["model_scores"].values()),1.,places=5)
        self.assertFalse(report["clinical_validation"])
        self.assertEqual(self.c.get(url+"/artifacts/preview",headers=HEAD).status_code,200)
        if report["explainability"]["status"]=="available":self.assertEqual(self.c.get(url+"/artifacts/gradcam",headers=HEAD).status_code,200)
        self.assertEqual(self.c.get(BASE+"/assessments",headers=HEAD).json()["count"],1)
        self.assertEqual(self.c.get("/api/v1/mri/assessments/"+id,headers=HEAD).status_code,404)
        self.assertEqual(self.c.delete(url,headers=HEAD).status_code,204)
