"""Local API contract tests. Image tests use random/artificial research fixtures."""
import base64
import copy
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
from pydantic import SecretStr
from backend.app.main import app
from backend.app.core.config import settings
from backend.app.services import research as service
from ml.integration.context_selection import propose_context
from ml.tests.test_phase53 import Fake
from ml.tests.test_integration import demo,fake_vlm
from ml.integration.pipeline import sha_file

TOKEN="test-operator-token-not-real-secret-1234567"
HEADERS={"Authorization":"Bearer "+TOKEN}
BASE="/api/v1"

class Phase6Tests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
        for key,val in (("phase6_api_token",SecretStr(TOKEN)),("phase6_storage_dir",str(self.root/"reports")),
                        ("phase6_checkpoint",str(self.root/"missing.pt"))):
            p=patch.object(settings,key,val);p.start();self.addCleanup(p.stop)
        self.c=TestClient(app)
        self.addCleanup(self.c.close)
        self.draft,self.review=demo()

    def post(self,path,payload):
        return self.c.post(BASE+path,json=payload,headers=HEADERS)
    def get(self,path):
        return self.c.get(BASE+path,headers=HEADERS)
    def clinical(self):
        return {"draft":self.draft,"review":self.review}
    def assessment(self,**kwargs):
        return {"data_mode":"synthetic","case_id":"SYN-DEMO-001","modality":"breast_histopathology",**kwargs}
    def queued(self):
        source=propose_context(Fake(["A","B","B","B"]),self.draft)
        q=self.post("/clinical/review-queue",{"draft":self.draft,"source_proposals":source,"previous_review":self.review})
        self.assertEqual(q.status_code,200,q.text)
        return q.json()
    def report(self,payload):
        r=self.post("/assessments",payload)
        self.assertEqual(r.status_code,201,r.text)
        v=r.json()
        self.assertEqual(self.c.get(v["report_url"]).status_code,401)
        res=self.c.get(v["report_url"],headers=HEADERS)
        self.assertEqual(res.status_code,200)
        return v,res.json()

    def test_token_required_and_disabled(self):
        self.assertEqual(self.c.get(BASE+"/models").status_code,401)
        self.assertEqual(self.c.get(BASE+"/models",headers={"Authorization":"Bearer wrong"}).status_code,401)
        with patch.object(settings,"phase6_api_token",None):
            self.assertEqual(self.get("/models").status_code,503)
        self.assertEqual(self.c.get("/api/health").json()["phase"],0)

    def test_model_availability_no_paths(self):
        r=self.get("/models")
        self.assertEqual(r.status_code,200)
        self.assertEqual(r.json()["classifier"]["checkpoint_status"],"missing")
        self.assertEqual(r.json()["rag"]["status"],"local_corpus_validated")
        self.assertEqual(r.headers["cache-control"],"no-store")
        self.assertNotIn(str(self.root),r.text)

    def test_cors(self):
        r=self.c.options(BASE+"/assessments",headers={"Origin":settings.frontend_origin,
                "Access-Control-Request-Method":"POST","Access-Control-Request-Headers":"authorization,content-type"})
        self.assertEqual(r.status_code,200)
        self.assertEqual(r.headers["access-control-allow-origin"],settings.frontend_origin)
        r=self.c.options(BASE+"/assessments",headers={"Origin":"https://untrusted.example","Access-Control-Request-Method":"POST"})
        self.assertNotIn("access-control-allow-origin",r.headers)

    def test_openapi_request_body(self):
        r=self.c.get("/openapi.json")
        self.assertEqual(r.status_code,200)
        operation=r.json()["paths"][BASE+"/assessments"]["post"]
        self.assertIn("requestBody",operation)
        self.assertIn("security",operation)
        self.assertNotIn("#/$defs/",json.dumps(operation))

    def test_intake_synthetic_only_and_default_review(self):
        r=self.post("/clinical/intake",self.draft["case"])
        self.assertEqual(r.status_code,200)
        self.assertEqual(r.json()["draft"],self.draft)
        self.assertFalse(r.json()["review_template"]["reviewed_context"])
        p=copy.deepcopy(self.draft["case"]);p["data_mode"]="real"
        self.assertEqual(self.post("/clinical/intake",p).status_code,422)
        p=copy.deepcopy(self.draft["case"]);p["patient_name"]="not allowed"
        self.assertEqual(self.post("/clinical/intake",p).status_code,422)

    def test_malformed_oversized_json(self):
        h={**HEADERS,"content-type":"application/json"}
        self.assertEqual(self.c.post(BASE+"/clinical/intake",content=b'{"case_id":"SYN-X","case_id":"SYN-Y"}',headers=h).status_code,400)
        self.assertEqual(self.c.post(BASE+"/clinical/intake",content=b'{"age":1e999}',headers=h).status_code,400)
        self.assertEqual(self.c.post(BASE+"/clinical/intake",content=b'{}',headers={**h,"content-length":"99999999"}).status_code,413)
        self.assertEqual(self.c.post(BASE+"/clinical/intake",content=b'{}',headers=HEADERS).status_code,415)
        self.assertEqual(self.c.post(BASE+"/clinical/intake",content=b'{}',headers={**h,"content-encoding":"gzip"}).status_code,415)
        self.assertEqual(self.c.post(BASE+"/clinical/intake",content=b' '*((2*1024*1024)+1),headers=h).status_code,413)

    def test_review_queue_pending_and_source_binding(self):
        q=self.queued()
        self.assertEqual([x["review_tier"] for x in q["provenance"]["proposal_links"]],
                         ["higher_agreement","pending_model_review"])
        self.assertFalse(q["review_template"]["reviewed_context"])
        request={"draft":q["draft"],"review":q["review_template"],"original_draft":self.draft,"proposals":q["review_proposals"]}
        self.assertEqual(self.post("/clinical/review",request).status_code,422)
        r=self.post("/evidence",request).json()
        self.assertEqual(r["rag"]["status"],"not_run")
        request["review"]["reviewed_context"]=True
        r=self.post("/clinical/review",request)
        self.assertEqual(r.status_code,200)
        self.assertEqual(r.json()["llm"]["linked_review_action_counts"],{"unresolved":2})
        evidence=self.post("/evidence",request).json()
        self.assertNotIn("fatigue",[s["concept"] for s in evidence["clinical"]["context"]["retrieval_context"]["symptom_terms"]])
        request["proposals"]["records"][0]["review_queue"][1]["tier"]="higher_agreement"
        self.assertEqual(self.post("/clinical/review",request).status_code,422)

    def test_review_queue_safe_error_codes(self):
        source=propose_context(Fake(["A","B","B","B"]),self.draft)
        older={**source,"schema_version":"phase5-llm-spans-v1"}
        wrong={**source,"original_draft_sha256":"0"*64}
        for payload,code in ((older,"LLM_QUEUE_WRONG_SCHEMA"),(wrong,"LLM_QUEUE_DRAFT_MISMATCH")):
            r=self.post("/clinical/review-queue",{"draft":self.draft,"source_proposals":payload})
            self.assertEqual(r.status_code,422)
            self.assertEqual(r.json()["detail"],code)
        tampered={**source,"proposal_sha256":"0"*64}
        r=self.post("/clinical/review-queue",{"draft":self.draft,"source_proposals":tampered})
        self.assertEqual(r.status_code,422)
        self.assertEqual(r.json()["detail"],"Artifact or clinical data validation failed.")

    def test_create_retrieve_delete_clinical_only(self):
        a,r=self.report(self.assessment(modality="clinical_context_only",clinical=self.clinical()))
        self.assertEqual(r["status"],"clinical_only_review")
        self.assertEqual(r["medical_evidence"]["status"],"partial_evidence")
        self.assertIsNone(r["review"]["final_clinical_interpretation"])
        self.assertEqual(a["artifact_urls"],{})
        self.assertEqual(self.get("/assessments").json()["count"],1)
        self.assertEqual(self.get("/assessments").json()["assessments"][0]["assessment_id"],a["assessment_id"])
        self.assertEqual(self.get("/assessments/"+a["assessment_id"]+"/artifacts/gradcam-overlay").status_code,404)
        self.assertEqual(self.c.delete(a["report_url"],headers=HEADERS).status_code,204)
        self.assertEqual(self.c.get(a["report_url"],headers=HEADERS).status_code,404)
        self.assertFalse((self.root/"reports"/a["assessment_id"]).exists())
        self.assertEqual(self.get("/assessments").json()["count"],0)

    def test_unsupported_modality_and_client_paths(self):
        self.assertEqual(self.post("/assessments",self.assessment(modality="brain_mri",clinical=self.clinical())).status_code,422)
        self.assertEqual(self.post("/assessments",self.assessment(clinical=self.clinical(),checkpoint="C:/secret")).status_code,422)
        self.assertEqual(self.post("/assessments",self.assessment(case_id="../x",clinical=self.clinical())).status_code,422)
        self.assertEqual(self.get("/assessments/not-an-id").status_code,404)
        self.assertEqual(self.post("/assessments",self.assessment()).status_code,422)
        self.assertEqual(self.post("/assessments",self.assessment(image_base64="invalid///!")).status_code,422)

    def test_case_mismatch_and_invalid_image_preserve_clinical(self):
        a,r=self.report(self.assessment(image_base64=base64.b64encode(b"not image").decode(),clinical=self.clinical()))
        self.assertEqual(r["image_analysis"]["input"]["status"],"rejected")
        self.assertEqual(r["clinical_analysis"]["status"],"reviewed_with_unresolved")
        self.assertEqual(r["status"],"clinical_only_review")
        self.assertEqual(sorted(p.name for p in (self.root/"reports"/a["assessment_id"]).iterdir()),["assessment.json"])
        _,r=self.report(self.assessment(case_id="SYN-OTHER",clinical=self.clinical()))
        self.assertEqual(r["clinical_analysis"]["status"],"case_id_mismatch")
        self.assertEqual(r["medical_evidence"]["status"],"not_run")

    def test_review_with_missing_and_rejected_artifacts(self):
        q=self.queued()
        cl={"draft":q["draft"],"review":q["review_template"],"original_draft":self.draft,"proposals":q["review_proposals"]}
        _,r=self.report(self.assessment(clinical=cl))
        self.assertEqual(r["clinical_analysis"]["status"],"review_rejected")
        self.assertEqual(r["medical_evidence"]["status"],"not_run")
        cl["review"]=None
        _,r=self.report(self.assessment(clinical=cl))
        self.assertEqual(r["clinical_analysis"]["status"],"review_required")

    def test_quota_busy_and_error_cleanup(self):
        with patch.object(service,"MAX_REPORTS",0):
            self.assertEqual(self.post("/assessments",self.assessment(clinical=self.clinical())).status_code,507)
        service._ANALYSIS_LOCK.acquire()
        try:self.assertEqual(self.post("/assessments",self.assessment(clinical=self.clinical())).status_code,429)
        finally:service._ANALYSIS_LOCK.release()
        with patch.object(service,"run_pipeline",side_effect=RuntimeError("private path")):
            r=self.post("/assessments",self.assessment(clinical=self.clinical()))
            self.assertEqual(r.status_code,500)
            self.assertNotIn("private path",r.text)
        self.assertEqual(list((self.root/"reports").iterdir()),[])

    def test_real_cpu_fixture_and_hash_bound_vlm(self):
        # Random-weight model with artificial noise: architecture plumbing, never clinical performance.
        import torch,numpy as np
        from PIL import Image
        from ml.classification.model import build_model
        from ml.classification.common import DATA_CONFIG
        p=self.root/"fixture.png"
        Image.fromarray(np.random.default_rng(8).integers(0,256,(256,300,3),dtype=np.uint8)).save(p)
        # Absent checkpoint still permits VLM and clinical branches.
        img=base64.b64encode(p.read_bytes()).decode()
        _,r=self.report(self.assessment(image_base64=img,vlm_bundle=fake_vlm(sha_file(p)),clinical=self.clinical()))
        self.assertEqual(r["image_analysis"]["classifier"]["status"],"classifier_unavailable")
        self.assertEqual(r["image_analysis"]["vlm"]["status"],"answered")
        torch.set_num_threads(4);torch.manual_seed(4)
        cp=self.root/"fixture.pt"; model=build_model(False)
        # Zero-signal CAM is an acceptable bounded abstention.
        torch.save({"schema_version":1,"architecture":"efficientnet_b0","class_to_index":{"benign":0,"malignant":1},
                    "model_state_dict":model.state_dict(),"preprocessing":json.loads(DATA_CONFIG.read_text()),"epoch":0},cp)
        with patch.object(settings,"phase6_checkpoint",str(cp)):
            a,r=self.report(self.assessment(image_base64=img,vlm_bundle=fake_vlm(sha_file(p)),clinical=self.clinical()))
            _,r2=self.report(self.assessment(image_base64=img,vlm_bundle=fake_vlm("0"*64)))
        self.assertEqual(r["image_analysis"]["classifier"]["status"],"available")
        self.assertEqual(r["image_analysis"]["classifier"],r2["image_analysis"]["classifier"])
        self.assertEqual(r["image_analysis"]["vlm"]["status"],"answered")
        self.assertEqual(r2["image_analysis"]["vlm"]["status"],"rejected_bundle")
        self.assertIn(r["image_analysis"]["gradcam"]["status"],["available","no_positive_or_spatially_varying_signal"])
        if r["image_analysis"]["gradcam"]["status"]=="available":
            for kind,url in a["artifact_urls"].items():
                self.assertEqual(self.c.get(url,headers=HEADERS).status_code,200)
        else:
            self.assertEqual(a["artifact_urls"],{})
        stored=[p.name for p in (self.root/"reports").rglob("*")]
        self.assertNotIn("input.bin",stored)
        self.assertNotIn("original.png",stored)
