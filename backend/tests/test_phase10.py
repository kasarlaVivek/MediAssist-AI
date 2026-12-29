"""Cross-workflow isolation and independent classifier context, synthetic fixtures."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
from fastapi.testclient import TestClient
from pydantic import SecretStr
from backend.app.main import app
from backend.app.core.config import settings
from backend.app.services import brain_classifier,mri,research,report_db

class Phase10Tests(TestCase):
    def test_operator_token_readiness(self):
        for value, expected in [(None, False), ("x"*31, False), ("x"*32, True),
                                (" "+"x"*32, False), ("x"*32+"é", False)]:
            with self.subTest(expected=expected):
                settings.phase6_api_token = SecretStr(value) if value else None
                self.assertEqual(settings.operator_token_configured, expected)

    def setUp(self):
        tmp=TemporaryDirectory();self.addCleanup(tmp.cleanup);self.p=Path(tmp.name)
        for k,v in (("phase6_api_token",SecretStr("synthetic-phase10-token-123456789012345")),("phase6_storage_dir",str(self.p/"breast")),("phase85_storage_dir",str(self.p/"mri")),("phase95_storage_dir",str(self.p/"classifier"))):
            q=patch.object(settings,k,v);q.start();self.addCleanup(q.stop)
        self.h={"Authorization":"Bearer synthetic-phase10-token-123456789012345"}
        self.c=TestClient(app);self.addCleanup(self.c.close)
        self.id="a"*32
        self.url="/api/v1/brain-classifier/assessments/"+self.id
        self.mri_url="/api/v1/mri/assessments/"+self.id
        self.base={"schema_version":"phase9.5-brain-classifier-v1","declared_modality":"brain_t1ce_2d_slice","image_case_relation":"synthetic_unlinked","data_mode":"synthetic_research","research_case_id":"SYN-TEST-001","status":"research_review_required","classifier":{"experimental_prediction":"glioma","model_scores":{"glioma":.8,"meningioma":.1,"pituitary_tumor":.1}},"segmentation":{"status":"not_applied_independent_t1ce_slice_classifier"}}
        self.path=brain_classifier.root()/self.id;self.path.mkdir();(self.path/"assessment.json").write_text(json.dumps(self.base))
        self.original=(self.path/"assessment.json").read_bytes()
        self.mpath=mri.root()/self.id;self.mpath.mkdir();(self.mpath/"assessment.json").write_text(json.dumps({**self.base,"declared_modality":"brain_mri","schema_version":"phase8.6-mri-assessment-v1","segmentation":{"predicted_foreground_voxels":1}}))
        self.ctx={"case_id":"SYN-TEST-001","data_mode":"synthetic","modality":"brain_t1ce_2d_slice","image_case_relation":"synthetic_unlinked","reviewed_context":True,"reviewer_mode":"synthetic_demo","age":45,"symptoms":[{"concept":"headache","presence":"present"},{"concept":"seizure","presence":"absent"}]}
    def post(self,suffix,body):return self.c.post(self.url+suffix,headers=self.h,json=body)
    def test_context_rag_no_score_or_cross_report_change(self):
        with patch("ml.brain_classifier.infer.infer",side_effect=AssertionError("No new inference")),patch("ml.brain_mri.run.infer",side_effect=AssertionError("No segmentation")):
            self.assertEqual(self.post("/neurological-context",{**self.ctx,"modality":"brain_mri"}).status_code,422)
            self.assertEqual(self.c.post(self.mri_url+"/neurological-context",headers=self.h,json=self.ctx).status_code,422)
            r=self.post("/neurological-context",self.ctx);self.assertEqual(r.status_code,200,r.text)
            rev=r.json()["neurological_revision"]
            payload={"case_id":"SYN-TEST-001","expected_revision":rev}
            r=self.post("/neurological-evidence",payload);self.assertEqual(r.status_code,200,r.text)
            result=r.json();self.assertEqual(result["classifier"],self.base["classifier"])
            self.assertEqual(result["segmentation"],self.base["segmentation"])
            self.assertEqual(result["medical_evidence"]["summary"]["present_topics"],1)
            self.assertEqual(result["medical_evidence"]["summary"]["not_queried_count"],1)
            self.assertEqual(self.c.get(self.url,headers=self.h).json(),result)
            self.assertFalse((self.mpath/"neurological_context.json").exists())
            self.assertEqual(self.post("/neurological-context",{**self.ctx,"expected_revision":rev,"age":46}).status_code,200)
            self.assertEqual(self.post("/neurological-evidence",payload).status_code,409)
            self.assertFalse((self.path/"neurological_evidence.json").exists())
            updated=self.c.get(self.url,headers=self.h).json()
            cleared=self.post("/neurological-context/clear",{**payload,"expected_revision":updated["neurological_revision"]})
            self.assertEqual(cleared.status_code,200,cleared.text)
            self.assertEqual(cleared.json()["classifier"],self.base["classifier"])
            self.assertEqual((self.path/"assessment.json").read_bytes(),self.original)
    def test_sql_context_revision_and_evidence_cleanup(self):
        response = self.post("/neurological-context", self.ctx)
        revision = response.json()["neurological_revision"]
        payload = {"case_id":self.ctx["case_id"], "expected_revision":revision}
        self.assertEqual(self.post("/neurological-evidence", payload).status_code, 200)
        with report_db.transaction(self.path.parent) as db:
            self.assertEqual(db.execute("SELECT revision FROM clinical_context").fetchone()[0], revision)
            self.assertEqual(db.execute("SELECT count(*) FROM medical_evidence").fetchone()[0], 1)
        with patch.object(report_db, "_details", side_effect=RuntimeError("rollback")):
            self.assertEqual(self.post("/neurological-context/clear", payload).status_code, 500)
        restored = self.c.get(self.url,headers=self.h).json()
        self.assertEqual(restored["neurological_revision"], revision)
        self.assertIn("evidence_sha256", restored["medical_evidence"])
        self.assertEqual(self.post("/neurological-context/clear", payload).status_code, 200)
        with report_db.transaction(self.path.parent) as db:
            self.assertEqual(db.execute("SELECT count(*) FROM clinical_context").fetchone()[0], 0)
            self.assertEqual(db.execute("SELECT count(*) FROM medical_evidence").fetchone()[0], 0)
            self.assertEqual(db.execute("SELECT count(*) FROM predictions").fetchone()[0], 3)

    def test_auth_timestamp_storage(self):
        self.assertEqual(self.c.post(self.url+"/neurological-context",json=self.ctx).status_code,401)
        rows=self.c.get("/api/v1/brain-classifier/assessments",headers=self.h).json()["assessments"]
        self.assertIsNotNone(rows[0]["saved_at"])
        with patch.object(settings,"phase95_storage_dir",str(self.p/"mri"/"nested")):
            with self.assertRaises(ValueError):research.ensure_storage_separation()
