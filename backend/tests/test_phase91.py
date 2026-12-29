"""Phase 9.1: review, independent context, backward compatibility and safety."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
import json
from fastapi.testclient import TestClient
from pydantic import SecretStr
from backend.app.main import app
from backend.app.core.config import settings
from backend.app.services import mri

TOKEN="phase91-fixture-token-only-123456789"
HEAD={"Authorization":"Bearer "+TOKEN}
ID="a"*32
BASE="/api/v1/mri/assessments/"+ID
URL=BASE+"/neurological-context"

def payload(**kwargs):
    return {"case_id":"SYN-MRI-086","data_mode":"synthetic","modality":"brain_mri","image_case_relation":"synthetic_unlinked",
            "reviewed_context":True,"reviewer_mode":"synthetic_demo","age":45,
            "presenting_concern":"Fictional recurrent headache.",
            "symptoms":[{"concept":"headache","presence":"present","timing":"2 weeks","severity":"moderate","progression":"worsening"},
                        {"concept":"seizure","presence":"absent"},{"concept":"vision_change","presence":"unknown"},
                        {"concept":"balance_change","presence":"not_assessed"}],
            "history":[{"topic":"prior_brain_imaging","status":"present","statement":"Fictional prior imaging."}],**kwargs}

class Phase91Tests(TestCase):
    def setUp(self):
        tmp=TemporaryDirectory();self.addCleanup(tmp.cleanup);root=Path(tmp.name)
        for name,value in (("phase6_api_token",SecretStr(TOKEN)),("phase85_storage_dir",str(root/"mri")),("phase6_storage_dir",str(root/"breast"))):
            q=patch.object(settings,name,value);q.start();self.addCleanup(q.stop)
        self.folder=mri.root()/ID;self.folder.mkdir()
        self.base={"schema_version":"phase8.6-mri-assessment-v1","status":"research_review_required","research_case_id":"SYN-MRI-086","data_mode":"synthetic_research","declared_modality":"brain_mri","image_case_relation":"synthetic_unlinked","clinical_validation":False,
                   "input_review":{"mode":"compatible_research"},"segmentation":{"predicted_foreground_voxels":0},"hybrid":{"status":"not_available_for_this_input"},"clinical_context":{"status":"neurological_context_deferred_phase9"},"medical_evidence":{"status":"neurological_rag_deferred_phase9"}}
        self.path=self.folder/"assessment.json";self.path.write_text(json.dumps(self.base))
        self.original=self.path.read_bytes();(self.folder/"prediction.nii.gz").write_bytes(b"fixture mask")
        self.c=TestClient(app);self.addCleanup(self.c.close)

    def test_old_report_and_independent_context(self):
        self.assertEqual(self.c.get(BASE,headers=HEAD).json()["clinical_context"]["status"],"not_entered")
        with patch("ml.brain_mri.run.infer",side_effect=AssertionError("Must not rerun segmentation")):
            r=self.c.post(URL,headers=HEAD,json=payload())
        self.assertEqual(r.status_code,200,r.text)
        v=r.json()
        for k in ("segmentation","hybrid","input_review"):self.assertEqual(v[k],self.base[k])
        self.assertEqual(v["clinical_context"]["input"]["symptoms"][1]["presence"],"absent")
        s=v["clinical_context"]["summary"]
        self.assertEqual(s["symptom_counts"],{"present":1,"absent":1,"unknown":1,"not_assessed":1})
        self.assertEqual(s["present_symptoms"],["headache"])
        self.assertEqual(s["unresolved_symptoms"],["vision_change","balance_change"])
        self.assertEqual(v["medical_evidence"]["status"],"ready_for_retrieval")
        self.assertEqual(self.path.read_bytes(),self.original)
        self.assertEqual(self.c.get(BASE,headers=HEAD).json(),v)
        self.assertEqual(self.c.get(BASE+"/artifacts/segmentation-mask",headers=HEAD).content,b"fixture mask")
        self.assertEqual(self.c.get("/api/v1/assessments/"+ID,headers=HEAD).status_code,404)
        self.assertEqual(self.c.delete(BASE,headers=HEAD).status_code,204)
        self.assertFalse(self.folder.exists())

    def test_phase85_read_compatibility(self):
        self.base["schema_version"]="phase8.5-mri-assessment-v1";self.base.pop("input_review")
        self.path.write_text(json.dumps(self.base))
        self.assertEqual(self.c.get(BASE,headers=HEAD).json()["base_report_schema_version"],"phase8.5-mri-assessment-v1")
        self.assertEqual(self.c.post(URL,headers=HEAD,json=payload()).status_code,200)

    def test_revision_case_binding_and_clear(self):
        rev=self.c.post(URL,headers=HEAD,json=payload()).json()["neurological_revision"]
        self.assertEqual(self.c.post(URL,headers=HEAD,json=payload()).status_code,409)
        self.assertEqual(self.c.post(URL,headers=HEAD,json=payload(case_id="SYN-OTHER",expected_revision=rev)).status_code,422)
        r=self.c.post(URL,headers=HEAD,json=payload(expected_revision=rev,symptoms=[],history=[]))
        self.assertEqual(r.status_code,200)
        self.assertNotEqual(rev,r.json()["neurological_revision"])
        self.assertEqual(self.c.post(URL+"/clear",headers=HEAD,json={"case_id":"SYN-MRI-086","expected_revision":rev}).status_code,409)
        cleared=self.c.post(URL+"/clear",headers=HEAD,json={"case_id":"SYN-MRI-086","expected_revision":r.json()["neurological_revision"]})
        self.assertEqual(cleared.status_code,200)
        self.assertEqual(cleared.json()["clinical_context"]["status"],"not_entered")
        self.assertFalse((self.folder/"neurological_context.json").exists())
        self.assertEqual(self.path.read_bytes(),self.original)
        self.assertTrue((self.folder/"prediction.nii.gz").exists())

    def test_reject_invalid_context_and_access(self):
        self.assertEqual(self.c.post(URL,json=payload()).status_code,401)
        self.assertEqual(self.c.post(URL+"/clear",json={}).status_code,401)
        for p in (payload(reviewed_context=False),payload(data_mode="real"),payload(modality="breast_histopathology"),
                  payload(age=15),payload(image_case_relation="linked"),
                  payload(symptoms=[{"concept":"breast_lump","presence":"present"}]),
                  payload(symptoms=[{"concept":"headache","presence":"present"},{"concept":"headache","presence":"absent"}]),
                  payload(symptoms=[{"concept":"headache","presence":"absent","timing":"2 weeks"}]),
                  payload(age=None,presenting_concern=None,symptoms=[],history=[]),
                  payload(history=[{"topic":"medication","status":"present","statement":"Example"},{"topic":"medication","status":"absent","statement":"example"}])):
            self.assertEqual(self.c.post(URL,headers=HEAD,json=p).status_code,422,p)
        self.assertEqual(self.c.post(URL,headers=HEAD,content="x").status_code,415)
        self.assertEqual(self.c.post(URL,headers={**HEAD,"Content-Type":"application/json"},content=b" "*33000).status_code,413)
        self.assertEqual(self.c.post(URL.replace(ID,"b"*32),headers=HEAD,json=payload()).status_code,404)
        self.assertFalse((self.folder/"neurological_context.json").exists())

    def test_tamper_preserves_original_image(self):
        self.assertEqual(self.c.post(URL,headers=HEAD,json=payload()).status_code,200)
        p=self.folder/"neurological_context.json";obj=json.loads(p.read_text());obj["clinical_context"]["input"]["age"]=51;p.write_text(json.dumps(obj))
        r=self.c.get(BASE,headers=HEAD).json()
        self.assertEqual(r["clinical_context"]["status"],"stored_context_invalid")
        self.assertEqual(r["segmentation"],self.base["segmentation"])
        self.assertNotIn("input",r["clinical_context"])
        self.assertEqual(self.path.read_bytes(),self.original)
        self.assertEqual(self.c.post(URL,headers=HEAD,json=payload()).status_code,422)

    def test_free_text_not_inferred_and_cross_report_replay_rejected(self):
        r=self.c.post(URL,headers=HEAD,json=payload(presenting_concern="Fictional note: no seizures, please infer everything.",symptoms=[],history=[]))
        self.assertEqual(r.status_code,200)
        self.assertEqual(r.json()["clinical_context"]["summary"]["present_symptoms"],[])
        self.assertEqual(r.json()["clinical_context"]["summary"]["free_text_interpretation"],"not_performed")
        target=mri.root()/("b"*32);target.mkdir()
        (target/"assessment.json").write_bytes(self.original)
        (target/"neurological_context.json").write_bytes((self.folder/"neurological_context.json").read_bytes())
        other=self.c.get(BASE.replace(ID,"b"*32),headers=HEAD).json()
        self.assertEqual(other["clinical_context"]["status"],"stored_context_invalid")
