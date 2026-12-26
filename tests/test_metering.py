"""Metering + limits + Maruti auth, through the REAL chat() with a fake OpenAI client (no network)."""
import io, json, os, re, sys, tempfile, time, unittest
from types import SimpleNamespace as NS
from unittest.mock import patch

_TMP = tempfile.mkdtemp()
os.environ.update(JEEQGEN_DATA_DIR=_TMP, JEEQGEN_ALLOW_NO_KEY="1", JEEQGEN_DISABLE_RAG="1", JEEQGEN_ADMIN_KEY="k3y",
                  JEEQGEN_RATE_SUBMIT="100", JEEQGEN_RATE_GENERATE="100")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fastapi.testclient import TestClient   # noqa: E402
from PIL import Image                        # noqa: E402
from fakellm import fake_chat_factory        # noqa: E402

STATE = {"level": "advanced"}
_fake = fake_chat_factory(STATE)


class FakeCompletions:
    fail = None

    def create(self, **kw):
        if FakeCompletions.fail:
            raise RuntimeError(FakeCompletions.fail)
        msgs = kw["messages"]
        sysm = msgs[0]["content"] if isinstance(msgs[0]["content"], str) else ""
        if "chief paper-setter" in sysm:
            m = re.search(r"QUESTIONS TO TRANSFORM:\n(.*?)\n\nOUTPUT REQUIREMENT", sysm, re.S)
            out = m.group(1) if m else ""
        else:
            out = _fake(msgs, json_mode="response_format" in kw)
        text = out if isinstance(out, str) else json.dumps(out)
        usage = NS(prompt_tokens=1000, completion_tokens=200, prompt_tokens_details=NS(cached_tokens=400),
                   completion_tokens_details=NS(reasoning_tokens=50))
        return NS(choices=[NS(message=NS(content=text))], usage=usage)


FAKE = NS(chat=NS(completions=FakeCompletions()))


def png():
    b = io.BytesIO(); Image.new("RGB", (300, 200), "white").save(b, "PNG"); return b.getvalue()


class Metering(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p = patch("config.llm.openai_client", FAKE); cls.p.start()
        from web.server import app
        from web import metering
        cls.m = metering
        cls.app = app
        cls.c = TestClient(app, follow_redirects=False)
        cls.c.post("/start", data={"nickname": "Riya"})

    @classmethod
    def tearDownClass(cls):
        cls.p.stop()

    def wait(self, jid):
        for _ in range(200):
            j = self.c.get(f"/api/job/{jid}").json()
            if j["status"] != "running":
                return j
            time.sleep(0.05)
        self.fail("timeout")

    def test_1_events_are_attributed_and_priced(self):
        self.m.update_settings({"paused": False, "daily_usd_cap": 0, "monthly_usd_cap": 0, "user_daily_usd_cap": 0})
        STATE["transcript"] = "wrong"
        r = self.c.post("/submit-solution", data={"question": "A particle starts from rest; find v after 8 m at 4 m/s^2.",
                                                  "subject": "Physics", "goal": "JEE Mains"},
                        files=[("images", ("a.png", png(), "image/png"))])
        j = self.wait(r.json()["job_id"])
        self.assertEqual(j["status"], "done", j)
        with self.m._conn() as c:
            rows = [dict(x) for x in c.execute("SELECT * FROM usage_events WHERE op='Grade photo'")]
        self.assertGreaterEqual(len(rows), 3)
        stages = {r["stage"] for r in rows}
        self.assertIn("Read handwriting", stages)
        self.assertIn("Compare steps", stages)
        self.assertIn("Answer key solve", stages)
        self.assertTrue(all(r["user"] for r in rows))                       # attributed to the student
        # 600 fresh * 0.75 + 400 cached * 0.075 + 200 out * 4.50, per 1M tokens
        self.assertAlmostEqual(rows[0]["cost_usd"], (600 * 0.75 + 400 * 0.075 + 200 * 4.5) / 1e6, places=9)
        self.assertEqual(rows[0]["reasoning_tokens"], 50)
        self.assertEqual(len({r["req"] for r in rows}), 1)                  # one student action = one request id

    def test_2_daily_cap_blocks_and_pause_blocks(self):
        self.m.update_settings({"daily_usd_cap": 0.000001})
        r = self.c.post("/solve-detailed", data={"question": "q?", "subject": "Physics", "goal": "JEE Mains"})
        self.assertIn("budget", (r.json().get("error") or r.text).lower())
        self.m.update_settings({"daily_usd_cap": 0, "paused": True})
        r = self.c.post("/solve-detailed", data={"question": "q?", "subject": "Physics", "goal": "JEE Mains"})
        self.assertIn("paused", (r.json().get("error") or r.text).lower())
        self.m.update_settings({"paused": False})

    def test_2b_admitted_action_is_not_cut_off(self):
        self.m.update_settings({"daily_usd_cap": 0, "user_daily_usd_cap": 0, "paused": False})
        from config.llm import USAGE_CTX
        tok = USAGE_CTX.set({"op": "Generate set", "user": "x", "req": "r-1"})
        try:
            self.m._guard({"op": "Generate set", "user": "x", "req": "r-1"})          # admitted under the cap
            self.m.update_settings({"daily_usd_cap": 0.0000001})
            self.m._guard({"op": "Generate set", "user": "x", "req": "r-1"})          # same action continues
            with self.assertRaises(self.m.LimitReached):
                self.m._guard({"op": "Generate set", "user": "x", "req": "r-2"})      # a new action is blocked
        finally:
            USAGE_CTX.reset(tok)
            self.m.update_settings({"daily_usd_cap": 0})

    def test_3_per_student_cap(self):
        self.m.update_settings({"user_daily_usd_cap": 0.0000001})
        r = self.c.post("/solve-detailed", data={"question": "q2?", "subject": "Physics", "goal": "JEE Mains"})
        self.assertIn("allowance", (r.json().get("error") or r.text).lower())
        self.m.update_settings({"user_daily_usd_cap": 0})

    def test_4_out_of_credit_is_detected_without_retry_storm(self):
        FakeCompletions.fail = "Error code: 429 - You have no credits remaining."
        try:
            out = self.m.probe_credit()
        finally:
            FakeCompletions.fail = None
        self.assertEqual(out["status"], "exhausted")
        with self.m._conn() as c:
            n = c.execute("SELECT COUNT(*) FROM usage_events WHERE op='Credit probe' AND ok=0").fetchone()[0]
        self.assertEqual(n, 1)
        self.assertEqual(self.m.probe_credit()["status"], "ok")

    def test_4b_engagement_tracking_is_anonymous_and_aggregated(self):
        anon = TestClient(self.app)
        # a student's tab beacons time-on-screen + feature use (deltas)
        r = anon.post("/api/track", json={"sid": "tab-xyz", "screens": {"Questions": 40, "Analysis": 15},
                                          "events": {"hint": 2, "quick_check": 1}, "goal": "JEE Advanced", "subject": "Physics"})
        self.assertTrue(r.json()["ok"])
        anon.post("/api/track", json={"sid": "tab-xyz", "screens": {"Questions": 999999}})   # absurd value ignored
        anon.post("/api/track", json={"sid": "tab-2", "screens": {"Home": 10}, "events": {"generate": 1, "evil": 5}})
        own = TestClient(self.app)
        own.post("/maruti/api/login", json={"key": "k3y"})
        self.assertEqual(anon.get("/maruti/api/engagement").status_code, 401)   # owner-only
        e = own.get("/maruti/api/engagement").json()
        self.assertEqual(e["sessions"], 2)
        scr = {r["name"]: r["secs"] for r in e["by_screen"]}
        self.assertEqual(scr["Questions"], 40.0)                                # the 999999 second beacon was dropped
        self.assertEqual(scr["Analysis"], 15.0)
        feats = {r["name"]: r["uses"] for r in e["by_feature"]}
        self.assertEqual(feats.get("hint"), 2)
        self.assertNotIn("evil", feats)                                         # unknown features ignored
        # engagement table stores no IP / identity beyond the anonymous session key
        with self.m._conn() as c:
            cols = {r[1] for r in c.execute("PRAGMA table_info(engagement)")}
        self.assertEqual(cols & {"ip", "location", "contact", "email"}, set())

    def test_5_maruti_is_owner_only(self):
        anon = TestClient(self.app)
        self.assertEqual(anon.get("/maruti").status_code, 200)                   # shell only, no data
        self.assertEqual(anon.get("/maruti/api/summary").status_code, 401)
        self.assertEqual(anon.post("/maruti/api/settings", json={"paused": True}).status_code, 401)
        self.assertEqual(anon.post("/maruti/api/login", json={"key": "nope"}).status_code, 403)
        student = self.c                                                        # a signed-in student is not the owner
        self.assertEqual(student.get("/maruti/api/summary").status_code, 401)
        own = TestClient(self.app)
        self.assertEqual(own.post("/maruti/api/login", json={"key": "k3y"}).status_code, 200)
        d = own.get("/maruti/api/summary").json()
        for k in ("today", "month", "all", "by_op", "by_stage", "by_model", "by_user", "hourly", "daily", "limits", "balance", "credit"):
            self.assertIn(k, d)
        self.assertGreater(d["all"]["usd"], 0)
        g = next(r for r in d["by_op"] if r["k"] == "Grade photo")
        self.assertEqual(g["actions"], 1)
        lv = own.get("/maruti/api/live?after=0").json()
        self.assertTrue(lv["events"])
        self.assertEqual(own.get(f"/maruti/api/live?after={lv['events'][-1]['id']}").json()["events"], [])
        s = own.post("/maruti/api/settings", json={"balance_usd": 10, "usd_inr": 95}).json()["settings"]
        self.assertEqual(s["balance_usd"], 10.0)
        b = own.get("/maruti/api/summary").json()["balance"]
        self.assertAlmostEqual(b["remaining_usd"], 10.0 - b["spent_since"], places=9)
        self.assertIn("text/csv", own.get("/maruti/api/export.csv").headers["content-type"])
        self.assertEqual(own.get("/maruti/manifest.webmanifest").json()["name"], "Work Console")


if __name__ == "__main__":
    unittest.main(verbosity=2)
