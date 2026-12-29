"""Phase 9.2 API integration against an isolated synthetic report."""
import json
from unittest import TestCase
from unittest.mock import patch
from tempfile import TemporaryDirectory
from pathlib import Path
from fastapi.testclient import TestClient
from pydantic import SecretStr
from backend.app.main import app
from backend.app.core.config import settings
from backend.app.services import mri

ID="a"*32
BASE="/api/v1/mri/assessments/"+ID
TOKEN="phase92-fixture-token-only-123456789"
HEAD={"Authorization":"Bearer "+TOKEN}
CASE="SYN-MRI-001"
CTX=BASE+"/neurological-context"
EV=BASE+"/neurological-evidence"

class Phase92Tests(TestCase):
    def setUp(self):
        tmp=TemporaryDirectory();self.addCleanup(tmp.cleanup)
        for key,value in (("phase6_api_token",SecretStr(TOKEN)),("phase85_storage_dir",str(Path(tmp.name)/"mri"))):
            p=patch.object(settings,key,value);p.start();self.addCleanup(p.stop)
        self.folder=mri.root()/ID;self.folder.mkdir()
        self.base={"schema_version":"phase8.6-mri-assessment-v1","research_case_id":CASE,"status":"research_review_required","data_mode":"synthetic_research","declared_modality":"brain_mri","image_case_relation":"synthetic_unlinked","clinical_validation":False,"segmentation":{"predicted_foreground_voxels":12},"hybrid":{"status":"not_available_for_this_input"}}
        self.path=self.folder/"assessment.json";self.path.write_text(json.dumps(self.base));self.original=self.path.read_bytes()
        self.saved=self.folder/"neurological_evidence.json"
        self.c=TestClient(app);self.addCleanup(self.c.close)
    def context(self,**kw):
        p=dict(case_id=CASE,data_mode="synthetic",modality="brain_mri",image_case_relation="synthetic_unlinked",reviewed_context=True,reviewer_mode="synthetic_demo",age=45,symptoms=[dict(concept="headache",presence="present"),dict(concept="seizure",presence="absent"),dict(concept="vision_change",presence="unknown"),dict(concept="balance_change",presence="not_assessed")],history=[dict(topic="prior_brain_imaging",status="present",statement="Fictional imaging")])
        r=self.c.post(CTX,headers=HEAD,json={**p,**kw});self.assertEqual(r.status_code,200,r.text);return r.json()
    def retrieve(self,rev,**kw):
        return self.c.post(EV,headers=HEAD,json={"case_id":CASE,"expected_revision":rev,**kw})
    def test_retrieve_persist_and_preserve(self):
        before=self.context();rev=before["neurological_revision"]
        with patch("ml.brain_mri.run.infer",side_effect=AssertionError("No inference")):
            r=self.retrieve(rev)
        self.assertEqual(r.status_code,200,r.text)
        out=r.json();e=out["medical_evidence"]
        self.assertEqual(e["status"],"retrieved")
        self.assertEqual(e["summary"],dict(present_topics=2,topics_with_matches=2,complete_topics=2,not_queried_count=3))
        for k in ("segmentation","clinical_context","neurological_revision","hybrid"):self.assertEqual(out[k],before[k])
        self.assertEqual(self.c.get(BASE,headers=HEAD).json(),out)
        self.assertTrue(self.saved.exists());self.assertEqual(self.path.read_bytes(),self.original)
    def test_require_auth_context_case_revision(self):
        self.assertEqual(self.c.post(EV,json={}).status_code,401)
        self.assertEqual(self.retrieve("a"*64).status_code,409)
        rev=self.context()["neurological_revision"]
        self.assertEqual(self.retrieve("b"*64).status_code,409)
        self.assertEqual(self.retrieve(rev,case_id="SYN-OTHER").status_code,422)
        self.assertFalse(self.saved.exists())
    def test_edit_and_clear_invalidate(self):
        rev=self.context()["neurological_revision"];self.assertEqual(self.retrieve(rev).status_code,200)
        updated=self.context(expected_revision=rev,symptoms=[],history=[])
        self.assertFalse(self.saved.exists())
        self.assertEqual(updated["medical_evidence"]["status"],"ready_for_retrieval")
        self.assertEqual(self.retrieve(rev).status_code,409)
        rev=updated["neurological_revision"];self.assertEqual(self.retrieve(rev).status_code,200)
        r=self.c.post(CTX+"/clear",headers=HEAD,json={"case_id":CASE,"expected_revision":rev})
        self.assertEqual(r.status_code,200,r.text);self.assertFalse(self.saved.exists())
        self.assertEqual(r.json()["medical_evidence"]["status"],"not_requested_no_confirmed_context")
        self.assertEqual(self.path.read_bytes(),self.original)
    def test_tamper_rejected(self):
        rev=self.context()["neurological_revision"];self.assertEqual(self.retrieve(rev).status_code,200)
        obj=json.loads(self.saved.read_text());obj["evidence"]["topics"][0]["matches"][0]["paraphrase"]="changed";self.saved.write_text(json.dumps(obj))
        r=self.c.get(BASE,headers=HEAD).json()
        self.assertEqual(r["medical_evidence"]["status"],"stored_evidence_invalid")
        self.assertEqual(r["neurological_revision"],rev)
        self.assertEqual(r["segmentation"],self.base["segmentation"])
        self.assertEqual(self.retrieve(rev).status_code,200)
