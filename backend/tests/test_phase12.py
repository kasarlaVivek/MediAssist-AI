from unittest import TestCase
from unittest.mock import patch
from pathlib import Path
from fastapi.testclient import TestClient
from backend.app.main import app
from backend.app.core import guests
from backend.app.core.config import settings


class SymptomReports(TestCase):
    def test_fictional_only_and_private_history(self):
        with patch.object(settings, "demo_samples_dir", Path(".")), patch.object(guests, "visits", {}), TestClient(app) as client:
            def enter():
                key = client.post("/api/v1/guest").json()["token"]
                self.addCleanup(guests.visits[key].directory.cleanup)
                return {"Authorization": "Bearer " + key}

            one, two = enter(), enter()
            url = "/api/v1/symptoms/assessments"
            body = dict(fictional=True, topic="neuro", selected=["headache","sudden","vomiting"],
                        duration="today", course="same")
            for invalid in [dict(fictional=False), dict(fictional=1), dict(notes="free text"), dict(topic="breast"),
                            dict(selected=["vomiting"]), dict(selected=["unknown"]), dict(selected=["sudden"]*2)]:
                r = client.post(url, headers=one, json={**body, **invalid})
                self.assertEqual(r.status_code, 422, r.text)
            self.assertEqual(client.get(url, headers=one).json()["count"], 0)
            r = client.post(url, headers=one, json=body)
            self.assertEqual(r.status_code, 201, r.text)
            report = r.json()
            self.assertEqual([x["level"] for x in report["guidance"]], ["emergency","urgent","appointment"])
            saved = client.get(url, headers=one).json()["assessments"][0]
            self.assertEqual(saved["report_id"], report["report_id"])
            path = url + "/" + saved["assessment_id"]
            self.assertEqual(client.get(path, headers=one).json()["answers"], body)
            self.assertEqual(client.get(url, headers=two).json()["count"], 0)
            self.assertEqual(client.delete(path, headers=two).status_code, 404)
            self.assertEqual(client.delete(path, headers=one).status_code, 204)
            self.assertEqual(client.get(path, headers=one).status_code, 404)
