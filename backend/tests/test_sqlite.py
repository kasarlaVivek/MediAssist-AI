"""Regression tests for legacy migration, parameterized queries and transaction rollback."""
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from fastapi import HTTPException
from fastapi.testclient import TestClient
from pydantic import SecretStr
from backend.app.core.config import settings
from backend.app.main import app
from backend.app.services import report_db, research


class DatabaseTests(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        token = "synthetic-operator-" + "x"*32
        for key, value in (("phase6_storage_dir", str(self.root)),
                           ("phase6_api_token", SecretStr(token))):
            change = patch.object(settings, key, value)
            change.start()
            self.addCleanup(change.stop)
        self.client = TestClient(app, headers={"Authorization": "Bearer "+token})
        self.addCleanup(self.client.close)
        self.aid = "1"*32
        self.folder = self.root/self.aid
        self.folder.mkdir()
        self.base = {"research_case_id":"SYN-TEST-123", "status":"image_only_review",
                     "image_analysis":{"classifier":{"model_scores":{"benign":0.9,"malignant":0.1}}},
                     "clinical_analysis":{"status":"reviewed"}, "medical_evidence":{"status":"partial_evidence"}}
        self.file = self.folder/"assessment.json"
        self.file.write_text(json.dumps(self.base))
        self.url = "/api/v1/assessments"

    def test_migrate_once_search_and_reopen(self):
        for q in ("syn-test", "MA-BREAST-111", "123"):
            result = self.client.get(self.url, params={"q":q}).json()
            self.assertEqual(result["count"], 1)
        for q in ("%", "' OR 1=1 --", "unrelated"):
            self.assertEqual(self.client.get(self.url, params={"q":q}).json()["count"], 0)
        self.file.unlink()
        self.assertEqual(research.get_report(self.aid)["image_analysis"], self.base["image_analysis"])
        self.assertEqual(research.list_reports()["count"], 1)

    def test_corrupt_legacy_retry_and_cascade(self):
        self.file.write_text("{")
        self.assertEqual(research.list_reports()["assessments"][0]["status"], "stored_report_unavailable")
        self.file.write_text(json.dumps(self.base))
        research.get_report(self.aid)
        with report_db.transaction(self.root) as db:
            self.assertEqual(db.execute("SELECT count(*) FROM predictions").fetchone()[0], 2)
        self.assertEqual(self.client.delete(self.url+"/"+self.aid).status_code, 204)
        self.assertFalse(self.folder.exists())
        with report_db.transaction(self.root) as db:
            for table in ("assessments","predictions","clinical_context","medical_evidence"):
                self.assertEqual(db.execute("SELECT count(*) FROM "+table).fetchone()[0], 0)
            self.assertEqual(db.execute("PRAGMA integrity_check").fetchone()[0], "ok")

    def test_failure_restores_files_and_rolls_back(self):
        output = self.root/"temporary"
        self.folder.rename(output)
        with patch.object(report_db, "_details", side_effect=sqlite3.OperationalError("disk failure")):
            with self.assertRaises(HTTPException) as exc:
                report_db.publish(output, self.folder, "BREAST")
        self.assertEqual(exc.exception.status_code, 503)
        self.assertFalse(self.folder.exists())
        self.assertTrue((output/"assessment.json").exists())
        self.assertEqual(research.list_reports()["count"], 0)

    def test_newer_schema_is_preserved(self):
        with report_db.transaction(self.root) as db:
            db.execute("PRAGMA user_version=99")
        self.assertEqual(self.client.get(self.url).status_code, 503)
        self.assertTrue(self.file.exists())
