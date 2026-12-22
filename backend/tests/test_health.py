import unittest

from fastapi.testclient import TestClient

from backend.app.core.config import settings
from backend.app.main import app


class HealthTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)

    def test_health_response(self):
        response = self.client.get("/api/health")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {
            "status": "ok", "service": settings.app_name,
            "phase": 0, "environment": settings.app_env,
        })

    def test_openapi(self):
        response = self.client.get("/openapi.json")
        self.assertEqual(response.status_code, 200)
        self.assertIn("/api/health", response.json()["paths"])

    def test_cors_configured_origin(self):
        response = self.client.get(
            "/api/health", headers={"Origin": settings.frontend_origin}
        )
        self.assertEqual(response.headers["access-control-allow-origin"], settings.frontend_origin)

    def test_cors_other_origin(self):
        response = self.client.get("/api/health", headers={"Origin": "https://untrusted.example"})
        self.assertNotIn("access-control-allow-origin", response.headers)

    def test_analysis_not_available(self):
        self.assertEqual(self.client.post("/api/analyze").status_code, 404)


if __name__ == "__main__":
    unittest.main()
