"""Questionnaire links on the Maruti console: owner-only, with counts and CSV."""
import os, sys, tempfile, unittest

os.environ.setdefault("JEEQGEN_ALLOW_NO_KEY", "1")
os.environ.setdefault("JEEQGEN_DISABLE_RAG", "1")
os.environ.setdefault("JEEQGEN_DATA_DIR", tempfile.mkdtemp())
os.environ.setdefault("JEEQGEN_ADMIN_KEY", "k3y")
KEY = os.environ["JEEQGEN_ADMIN_KEY"]
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fastapi.testclient import TestClient   # noqa: E402
import web.server as S                       # noqa: E402


class MarutiSurveys(unittest.TestCase):
    def setUp(self):
        self.c = TestClient(S.app)

    def test_owner_only(self):
        self.assertEqual(self.c.get("/maruti/api/surveys").status_code, 401)
        self.assertEqual(self.c.get("/maruti/api/surveys.csv").status_code, 401)

    def test_links_counts_and_csv(self):
        self.c.post("/api/survey/aspirants", json={"baseline_pct": 40, "round_p1": {"arm": "B"}})
        self.assertEqual(self.c.post("/maruti/api/login", json={"key": KEY}).status_code, 200)
        d = self.c.get("/maruti/api/surveys").json()["surveys"]
        by = {s["kind"]: s for s in d}
        self.assertTrue(by["aspirants"]["url"].endswith("/survey/aspirants"))
        self.assertTrue(by["iitians"]["url"].endswith("/survey/iitians"))
        self.assertGreaterEqual(by["aspirants"]["count"], 1)
        self.assertEqual(self.c.get(by["aspirants"]["url"].split("testserver")[-1]).status_code, 200)   # link works
        csv = self.c.get("/maruti/api/surveys.csv?kind=aspirants")
        self.assertEqual(csv.status_code, 200)
        self.assertIn("baseline_pct", csv.text.splitlines()[0])
        self.assertEqual(self.c.get("/maruti/api/surveys.csv?kind=nope").status_code, 404)

    def test_public_url_override(self):
        os.environ["JEEQGEN_PUBLIC_URL"] = "https://akshat5922-jeeqgen.hf.space/"
        try:
            self.c.post("/maruti/api/login", json={"key": KEY})
            url = self.c.get("/maruti/api/surveys").json()["surveys"][0]["url"]
            self.assertEqual(url, "https://akshat5922-jeeqgen.hf.space/survey/aspirants")
        finally:
            os.environ.pop("JEEQGEN_PUBLIC_URL", None)


if __name__ == "__main__":
    unittest.main()
