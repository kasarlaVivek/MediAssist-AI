"""Stable report identity for new and legacy independent workflows."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
import json
from fastapi.testclient import TestClient
from pydantic import SecretStr
from backend.app.main import app
from backend.app.core.config import settings
from backend.app.services import mri,research
from backend.app.services.report_identity import identity

TOKEN="phase93-fixture-token-only-123456789"
HEAD={"Authorization":"Bearer "+TOKEN}
A="a"*32
B="b"*32
CASE="SYN-SAME-001"

class Phase93Tests(TestCase):
    def setUp(self):
        tmp=TemporaryDirectory();self.addCleanup(tmp.cleanup);r=Path(tmp.name)
        for name,value in (("phase6_api_token",SecretStr(TOKEN)),("phase85_storage_dir",str(r/"mri")),("phase6_storage_dir",str(r/"breast"))):
            p=patch.object(settings,name,value);p.start();self.addCleanup(p.stop)
        self.c=TestClient(app);self.addCleanup(self.c.close)
        self.original={}
        for folder in (mri.root(),research.storage_root()):
            for aid in (A,B):
                f=folder/aid;f.mkdir()
                base={"schema_version":"phase8.6-mri-assessment-v1","research_case_id":CASE,"status":"research_review_required","data_mode":"synthetic_research","declared_modality":"brain_mri","image_case_relation":"synthetic_unlinked","segmentation":{"predicted_foreground_voxels":12}}
                if folder==research.storage_root():base.update(schema_version="phase5-v1",declared_image_modality="breast_histopathology")
                p=f/"assessment.json";p.write_text(json.dumps(base));self.original[p]=p.read_bytes()

    def test_legacy_unique_ids_and_consistency(self):
        seen=set()
        for path,kind in (("/api/v1/assessments","BREAST"),("/api/v1/mri/assessments","BRAIN")):
            rows=self.c.get(path,headers=HEAD).json()["assessments"]
            self.assertEqual(len(rows),2)
            for row in rows:
                aid=row["assessment_id"]
                self.assertEqual(row["research_case_id"],CASE)
                report=self.c.get(path+"/"+aid,headers=HEAD).json()
                self.assertEqual(report["report_id"],identity(aid,kind)["report_id"])
                self.assertEqual(report["report_id"],row["report_id"])
                self.assertNotIn(report["report_id"],seen);seen.add(report["report_id"])
                with TestClient(app) as reopened:
                    self.assertEqual(reopened.get(path+"/"+aid,headers=HEAD).json()["report_id"],report["report_id"])
        self.assertEqual(len(seen),4)
        for p,b in self.original.items():self.assertEqual(p.read_bytes(),b)

    def test_context_and_evidence_do_not_change_id(self):
        path="/api/v1/mri/assessments/"+A
        before=self.c.get(path,headers=HEAD).json()["report_id"]
        p=dict(case_id=CASE,data_mode="synthetic",modality="brain_mri",image_case_relation="synthetic_unlinked",reviewed_context=True,reviewer_mode="synthetic_demo",age=45,symptoms=[dict(concept="headache",presence="present")])
        r=self.c.post(path+"/neurological-context",headers=HEAD,json=p);self.assertEqual(r.status_code,200,r.text)
        v=r.json();self.assertEqual(v["report_id"],before)
        req={"case_id":CASE,"expected_revision":v["neurological_revision"]}
        ev=self.c.post(path+"/neurological-evidence",headers=HEAD,json=req)
        self.assertEqual(ev.status_code,200,ev.text);self.assertEqual(ev.json()["report_id"],before)
        cleared=self.c.post(path+"/neurological-context/clear",headers=HEAD,json=req)
        self.assertEqual(cleared.status_code,200);self.assertEqual(cleared.json()["report_id"],before)
        for f,b in self.original.items():self.assertEqual(f.read_bytes(),b)
