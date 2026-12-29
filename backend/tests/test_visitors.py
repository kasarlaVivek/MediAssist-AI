from pathlib import Path
from unittest import TestCase
from unittest.mock import patch
from fastapi.testclient import TestClient
from backend.app.main import app
from backend.app.core import guests
from backend.app.core.config import settings
from backend.app.services import research, mri, brain_classifier


class VisitorTests(TestCase):
    def test_isolation_and_permissions(self):
        with patch.object(settings, "demo_samples_dir", Path(".")), patch.object(guests, "visits", {}):
            with TestClient(app) as client:
                def enter():
                    token = client.post("/api/v1/guest").json()["token"]
                    return {"Authorization":"Bearer "+token}
                first, second = enter(), enter()
                for visit in guests.visits.values():
                    self.addCleanup(visit.directory.cleanup)
                path = "/api/v1/assessments"
                self.assertEqual(client.post(path,headers=first,json={}).status_code,403)
                self.assertEqual(client.post("/api/v1/mri/assessments",headers=first).status_code,403)
                self.assertEqual(client.post("/api/v1/examples/other",headers=first).status_code,404)
                self.assertEqual(client.get(path,headers={"Authorization":"Bearer guest-fake"}).status_code,401)
                def fixture(sample):
                    roots = [research.storage_root(),mri.root(),brain_classifier.root()]
                    self.assertEqual(len(set(roots)),3)
                    for root in roots:
                        self.assertEqual(root.parent,Path(next(iter(guests.visits.values())).directory.name))
                    folder = roots[0]/("a"*32)
                    folder.mkdir()
                    (folder/"assessment.json").write_text('{"research_case_id":"SYN-A","status":"example"}')
                    return {"assessment_id":folder.name}
                with patch("backend.app.api.examples.run",side_effect=fixture):
                    self.assertEqual(client.post("/api/v1/examples/mri",headers=first).status_code,201)
                self.assertEqual(client.get(path,headers=first).json()["count"],1)
                self.assertEqual(client.get(path,headers=second).json()["count"],0)
                self.assertEqual(client.delete(path+"/"+"a"*32,headers=second).status_code,404)
                self.assertEqual(client.get(path,headers=first).json()["count"],1)
                next(iter(guests.visits.values())).last -= guests.LIFETIME+1
                self.assertEqual(client.get(path,headers=first).status_code,401)

    def test_disabled_by_default(self):
        with patch.object(settings,"demo_samples_dir",None), TestClient(app) as client:
            self.assertEqual(client.post("/api/v1/guest").status_code,404)


    def test_persistent_profile_and_visitor_isolation(self):
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as tmp, patch.object(settings,"profiles_dir",Path(tmp)), patch.object(settings,"demo_samples_dir",Path(".")), patch.object(guests,"visits",{}), TestClient(app) as c:
            def enter(key):
                r=c.post("/api/v1/profiles/login", json={"key":key})
                self.assertEqual(r.status_code,200,r.text)
                c.headers["Authorization"]="Bearer "+r.json()["token"]
            key=c.post("/api/v1/profiles").json()["key"]
            other=c.post("/api/v1/profiles").json()["key"]
            enter(key)
            def fixture(sample):
                folder=research.storage_root()/("a"*32)
                folder.mkdir()
                (folder/"assessment.json").write_text('{"research_case_id":"SYN-A","status":"example"}')
                return {"assessment_id":folder.name}
            with patch("backend.app.api.examples.run",side_effect=fixture):
                self.assertEqual(c.post("/api/v1/examples/breast-a").status_code,201)
            for account,count in [(other,0),(key,1)]:
                self.assertEqual(c.delete("/api/v1/guest").status_code,204)
                enter(account)
                self.assertEqual(c.get("/api/v1/assessments").json()["count"],count)
            self.assertEqual(c.delete("/api/v1/guest").status_code,204)
            self.assertEqual(c.post("/api/v1/profiles/login",json={"key":"a"*64}).status_code,401)

    def test_pre_analysis_context_is_checked_without_persisting(self):
        with patch.object(settings, "demo_samples_dir", Path(".")), patch.object(guests,"visits",{}), TestClient(app) as client:
            endpoint = "/api/v1/context/check"
            from pydantic import SecretStr
            with patch.object(settings,"phase6_api_token",SecretStr("t"*40)):
                self.assertEqual(client.post(endpoint,json={}).status_code,401)
            key = client.post("/api/v1/guest").json()["token"]
            client.headers["Authorization"]="Bearer "+key
            visit = guests.visits[key]
            self.addCleanup(visit.directory.cleanup)
            for modality in ("brain_mri","brain_t1ce_2d_slice"):
                data = dict(case_id="SYN-A", data_mode="synthetic", modality=modality,
                            reviewed_context=True, reviewer_mode="synthetic_demo",
                            image_case_relation="synthetic_unlinked",
                            symptoms=[dict(concept="headache",presence="present")])
                self.assertEqual(client.post(endpoint,json=data).status_code,200)
                self.assertEqual(client.post(endpoint,json={**data,"reviewed_context":False}).status_code,422)
            self.assertEqual(visit.attempts,0)
            self.assertFalse(list(Path(visit.directory.name).iterdir()))
