"""End-to-end through the real FastAPI app with a scripted model (no network, no API key)."""
import io, os, re, sys, tempfile, time, unittest
from contextlib import ExitStack
from unittest.mock import patch

_TMP = tempfile.mkdtemp()
os.environ.update(JEEQGEN_DATA_DIR=_TMP, JEEQGEN_ALLOW_NO_KEY="1", JEEQGEN_DISABLE_RAG="1",
                  JEEQGEN_ADMIN_KEY="k3y", JEEQGEN_RATE_GENERATE="50")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from fastapi.testclient import TestClient     # noqa: E402
from PIL import Image                          # noqa: E402
from fakellm import fake_chat_factory          # noqa: E402

MODULES = ["agents.grader", "agents.blueprint", "agents.question_verifier", "agents.question_generator",
           "agents.validator", "agents.latex_renderer", "agents.scorer", "agents.solver", "web.quickcheck"]


def png():
    b = io.BytesIO(); Image.new("RGB", (400, 300), "white").save(b, "PNG"); return b.getvalue()


class E2E(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.state = {"level": "advanced"}
        cls.stack = ExitStack()
        fake = fake_chat_factory(cls.state)

        def validator_aware(messages, **kw):
            sysm = messages[0]["content"]
            if "chief paper-setter" in sysm:
                m = re.search(r"QUESTIONS TO TRANSFORM:\n(.*?)\n\nOUTPUT REQUIREMENT", sysm, re.S)
                return m.group(1) if m else ""
            return fake(messages, **kw)
        for m in MODULES:
            cls.stack.enter_context(patch(f"{m}.chat", side_effect=validator_aware))
        from web.server import app
        cls.c = TestClient(app, follow_redirects=False)
        cls.c.post("/start", data={"nickname": "Asha"})

    @classmethod
    def tearDownClass(cls):
        cls.stack.close()

    def wait(self, job_id, c=None, timeout=20):
        c = c or self.c
        t0 = time.time()
        while time.time() - t0 < timeout:
            j = c.get(f"/api/job/{job_id}").json()
            if j["status"] != "running":
                return j
            time.sleep(0.1)
        self.fail("job timed out")

    def generate(self):
        r = self.c.post("/generate", data={"goal": "JEE Advanced", "subject": "Physics", "topics": "kinematics"})
        self.assertEqual(r.status_code, 303)
        jid = r.headers["location"].rsplit("/", 1)[1]
        self.assertEqual(self.c.get(f"/generating/{jid}").status_code, 200)
        j = self.wait(jid)
        self.assertEqual(j["status"], "done", j)
        return self.c.get("/last-questions")

    def test_01_pages_and_generation(self):
        self.assertEqual(self.c.get("/home").status_code, 200)
        page = self.generate()
        self.assertEqual(page.status_code, 200)
        self.assertEqual(page.text.count("✓ Verified"), 5)
        self.assertIn("Check my working", page.text)

    def test_01b_failed_verification_is_flagged_not_hidden(self):
        self.state["level"] = "mains"                 # wrong level for JEE Advanced → QC rejects every question
        try:
            page = self.generate()
        finally:
            self.state["level"] = "advanced"
        self.assertEqual(page.text.count("✓ Verified"), 0)
        self.assertEqual(page.text.count("Couldn&#39;t fully verify") + page.text.count("Couldn't fully verify"), 5)

    def test_02_hint_and_quickcheck(self):
        self.generate()
        from db import get_last_generation
        user = [u for u in [__import__("web.security", fromlist=["unsign"]).unsign(self.c.cookies["jeeqgen_session"])]][0]
        q = get_last_generation(user)["questions"][0]
        h = self.c.post("/hint", data={"question": q, "level": 1}).json()
        self.assertTrue(h["ok"])
        ok = self.c.post("/quick-check", data={"question": q, "answer": "8 m/s"}).json()
        self.assertTrue(ok["correct"])
        bad = self.c.post("/quick-check", data={"question": q, "answer": "5"}).json()
        self.assertIs(bad["correct"], False)
        self.assertNotIn("reference_answer", bad)                     # no answer leak on a wrong try
        rev = self.c.post("/quick-check", data={"question": q, "answer": "5", "reveal": "1"}).json()
        self.assertEqual(rev["reference_answer"], "8 m/s")

    def submit(self, q, mode):
        self.state["transcript"] = mode
        r = self.c.post("/submit-solution", data={"question": q, "subject": "Physics", "goal": "JEE Advanced", "topics": "kinematics"},
                        files=[("images", ("a.png", png(), "image/png"))])
        self.assertEqual(r.status_code, 200, r.text)
        j = self.wait(r.json()["job_id"])
        self.assertEqual(j["status"], "done", j)
        return j["result"]

    def test_03_grading_profile_loop(self):
        self.generate()
        from db import get_last_generation
        from web.security import unsign
        user = unsign(self.c.cookies["jeeqgen_session"])
        q = get_last_generation(user)["questions"][1]

        res = self.submit(q, "wrong")
        self.assertEqual(res["verdict"], "incorrect")
        page = self.c.get(res["redirect"]).text
        self.assertIn("double-checked", page)
        self.assertIn("v^2 = u^2 + a s", page)
        self.assertIn("dropped factor 2 in kinematic equation", page)

        prof = self.c.get("/character-profile").text
        self.assertIn("dropped factor 2 in kinematic equation", prof)
        self.assertIn("Topic mastery", prof)

        res2 = self.submit(q, "correct")                              # same question, now right
        self.assertEqual(res2["verdict"], "correct")
        prof2 = self.c.get("/character-profile").text
        self.assertIn("Recent Improvements", prof2)

        bad = self.submit(q, "unreadable")
        self.assertEqual(bad["verdict"], "unreadable")

    def test_04_regrade(self):
        self.generate()
        from db import get_last_generation
        from web.security import unsign
        user = unsign(self.c.cookies["jeeqgen_session"])
        q = get_last_generation(user)["questions"][2]
        res = self.submit(q, "wrong")
        self.state["transcript"] = "correct"
        r = self.c.post(f"/regrade/{res['weakness_id']}", data={"transcript": "v^2 = u^2 + 2as\nv^2 = 64\nv = 8 m/s"})
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(r.json()["verdict"], "correct")

    def test_05_isolation_and_security(self):
        other = TestClient(__import__("web.server", fromlist=["app"]).app, follow_redirects=False)
        other.post("/start", data={"nickname": "Eve"})
        self.assertEqual(other.get("/analysis/1").status_code, 404)
        forged = TestClient(__import__("web.server", fromlist=["app"]).app, follow_redirects=False, cookies={"jeeqgen_session": "QXNoYQ.deadbeef"})
        self.assertEqual(forged.get("/home").status_code, 303)       # bad signature → login
        bad_file = self.c.post("/submit-solution", data={"question": "q", "subject": "Physics", "goal": "JEE Mains"},
                               files=[("images", ("x.png", b"not an image", "image/png"))])
        self.assertEqual(bad_file.status_code, 415)

    def test_06_survey_and_health(self):
        r = self.c.post("/api/survey/aspirants", json={"a": 1})
        self.assertTrue(r.json()["ok"])
        self.assertEqual(self.c.get("/survey-results?key=wrong").status_code, 403)
        self.assertEqual(self.c.get("/survey-results?key=k3y").json()["count"], 1)
        self.assertTrue(self.c.get("/healthz").json()["ok"])
        self.assertEqual(self.c.get("/survey/aspirants").status_code, 200) if os.path.exists(
            os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "templates", "survey_aspirants.html")) else None


if __name__ == "__main__":
    unittest.main(verbosity=2)
