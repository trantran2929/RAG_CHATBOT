import importlib
import os
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from modules.server import app as server


class ServerCorsTests(unittest.TestCase):
    def tearDown(self):
        importlib.reload(server)  # trả app về cấu hình CORS mặc định

    def preflight(self, origin):
        client = TestClient(server.app)
        return client.options(
            "/health",
            headers={"Origin": origin, "Access-Control-Request-Method": "GET"},
        )

    def test_regex_allows_vercel_previews_but_not_other_sites(self):
        env = {
            "CORS_ORIGINS": "https://vn30.vercel.app",
            "CORS_ORIGIN_REGEX": r"^https://vn30(-[a-z0-9-]+)?\.vercel\.app$",
        }
        with patch.dict(os.environ, env):
            importlib.reload(server)
        for origin in ("https://vn30.vercel.app", "https://vn30-git-main-tran.vercel.app"):
            r = self.preflight(origin)
            self.assertEqual(r.status_code, 200, origin)
            self.assertEqual(r.headers["access-control-allow-origin"], origin)
        self.assertEqual(self.preflight("https://evil.vercel.app").status_code, 400)

    def test_without_regex_only_listed_origins(self):
        with patch.dict(os.environ, {"CORS_ORIGINS": "https://vn30.vercel.app"}):
            os.environ.pop("CORS_ORIGIN_REGEX", None)
            importlib.reload(server)
        self.assertEqual(self.preflight("https://vn30.vercel.app").status_code, 200)
        self.assertEqual(self.preflight("https://vn30-git-x.vercel.app").status_code, 400)


if __name__ == "__main__":
    unittest.main()
