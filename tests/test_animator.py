"""Animator: SceneSpec validation, prompts, scene writer repair loop, dataset builder, JEEQGen endpoints,
and (when Blender's bpy module is installed) a real Blender build of every example scene."""
import importlib.util
import json
import os
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

os.environ.setdefault("JEEQGEN_ALLOW_NO_KEY", "1")
os.environ.setdefault("JEEQGEN_DISABLE_RAG", "1")
os.environ.setdefault("JEEQGEN_DATA_DIR", tempfile.mkdtemp())
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from animator import spec as S, prompt as P, tts              # noqa: E402
from animator import pipeline                                   # noqa: E402

EX = os.path.join(ROOT, "animator", "examples")


def example(name):
    d = json.load(open(os.path.join(EX, name + ".json"), encoding="utf-8"))
    d.pop("question", None)
    return d


class FakeOpenAI:
    """Minimal stand-in for openai.OpenAI that replays scripted replies."""
    def __init__(self, replies):
        self.replies, self.calls = list(replies), []
        outer = self

        class _C:
            def create(self, **kw):
                outer.calls.append(kw)
                txt = outer.replies.pop(0)
                msg = type("M", (), {"content": txt})
                return type("R", (), {"choices": [type("Ch", (), {"message": msg})], "usage": None})
        self.chat = type("Chat", (), {"completions": _C()})()


class Spec(unittest.TestCase):
    def test_examples_are_valid(self):
        names = [f[:-5] for f in os.listdir(EX) if f.endswith(".json")]
        self.assertGreaterEqual(len(names), 5)
        subjects = set()
        for n in names:
            d = example(n)
            self.assertEqual(S.validate(d), [], n)
            subjects.add(d["subject"])
            self.assertTrue(json.load(open(os.path.join(EX, n + ".json")))["question"])
        self.assertEqual(subjects, {"physics", "chemistry", "maths"})

    def test_extract_json_tolerates_fences_and_thinking(self):
        d = example("ring_axis")
        raw = "<think>plan the scene {not json}</think>\n```json\n" + json.dumps(d) + "\n```\nDone."
        self.assertEqual(S.extract_json(raw)["title"], d["title"])
        self.assertIsNone(S.extract_json("no json here"))

    def test_catches_broken_scenes(self):
        d = example("ring_axis")
        bad = json.loads(json.dumps(d))
        bad["objects"].append({"id": "w", "type": "wormhole", "pos": [0, 0, 0]})
        bad["objects"].append({"id": "a2", "type": "arrow", "from": [0, 0, 0]})              # missing 'to'
        bad["objects"].append({"id": "c", "type": "curve", "fn": "__import__('os').system('x')"})
        bad["beats"][0]["do"].append({"act": "teleport", "id": "ring"})
        bad["beats"][1]["show"].append("ghost")
        e = " | ".join(S.validate(bad))
        for frag in ("unknown type 'wormhole'", "missing 'to'", "fn", "unknown action", "unknown id 'ghost'"):
            self.assertIn(frag, e)

    def test_timing_and_task_rules(self):
        d = example("ring_axis")
        long = json.loads(json.dumps(d))
        long["beats"][0]["say"] = " ".join(["word"] * 29)
        long["beats"][1]["say"] = " ".join(["word"] * 29)
        self.assertTrue(any("too long" in x for x in S.validate(long)))
        noask = json.loads(json.dumps(d))
        noask["beats"][-1]["say"] = "The force points along the axis."
        self.assertTrue(any("last beat" in x for x in S.validate(noask)))

    def test_answer_leak_is_rejected(self):
        d = example("incline_block")
        self.assertEqual(S.validate(d, answer="v ≈ 5.6 m/s"), [])
        leak = json.loads(json.dumps(d))
        leak["beats"][-1]["say"] = "Find its speed, which comes out as 5.6 metres per second."
        self.assertTrue(any("gives away" in x for x in S.validate(leak, answer="5.6 m/s")))

    def test_bonds_must_join_atoms(self):
        d = example("sn2_reaction")
        d["objects"].append({"id": "bx", "type": "bond", "a": "C", "b": "tag"})
        d["beats"][0]["show"].append("bx")
        self.assertTrue(any("not an atom" in x for x in S.validate(d)))

    def test_normalize_fills_defaults(self):
        n = S.normalize(example("sn2_reaction"))
        self.assertEqual(next(o for o in n["objects"] if o["id"] == "Br")["color"], "brown")
        self.assertTrue(all("camera" in b and "do" in b for b in n["beats"]))


class Voice(unittest.TestCase):
    def test_speakable(self):
        s = tts.speakable("m = 2 kg on a 30° incline, g = 10 m/s², θ and ε₀")
        for frag in ("2 kilograms", "30 degrees", "metres per second squared", "theta", "epsilon naught"):
            self.assertIn(frag, s)

    def test_estimated_timings_fit_the_window(self):
        for n in ("ring_axis", "incline_block", "convex_lens", "sn2_reaction", "line_plane"):
            t = tts.estimate_timings([b["say"] for b in example(n)["beats"]])
            self.assertTrue(all(a[0] < a[1] <= b[0] for a, b in zip(t, t[1:])))
            self.assertLess(t[-1][1], S.MAX_SECONDS + 3.5, n)


class Writer(unittest.TestCase):
    def test_repairs_from_validator_messages(self):
        good = example("ring_axis")
        broken = json.loads(json.dumps(good))
        broken["beats"][-1]["say"] = "That is the set-up."
        fake = FakeOpenAI(["sure! " + json.dumps(broken), json.dumps(good)])
        with patch.object(pipeline, "_client", return_value=fake):
            r = pipeline.write_spec("A thin ring of radius R ... find the force on q.", "physics", log=lambda *a: None)
        self.assertEqual(r["attempts"], 2)
        self.assertIsNotNone(r["spec"])
        self.assertIn("last beat", fake.calls[1]["messages"][-1]["content"])       # the errors were fed back
        self.assertEqual(fake.calls[0]["messages"][0]["content"], P.SYSTEM_SHORT)   # fine-tuned model: short prompt

    def test_long_prompt_has_catalogue_and_examples(self):
        s = P.system_long(2)
        self.assertIn("incline:", s)
        self.assertIn("SCENESPEC:", s)
        self.assertIn("never solve it", s)

    def test_gives_up_cleanly(self):
        fake = FakeOpenAI(["not json"] * 3)
        with patch.object(pipeline, "_client", return_value=fake):
            r = pipeline.write_spec("q" * 40, log=lambda *a: None)
        self.assertIsNone(r["spec"])
        self.assertTrue(r["errors"])


class Dataset(unittest.TestCase):
    def test_write_one_and_chat_format(self):
        from finetune import build_animator_dataset as B
        good = example("convex_lens")
        fake = FakeOpenAI(["{}", json.dumps(good)])
        item = {"question": "An object 2 cm tall is placed 30 cm from a convex lens (f = 20 cm). Find the image.",
                "answer": "60 cm behind, 4 cm, real inverted", "subject": "physics", "topic": "Ray & wave optics",
                "source": "teacher"}
        r = B.write_one(fake, "m", item)
        self.assertTrue(r["ok"])
        self.assertEqual(r["attempts"], 2)
        row = B.to_chat(item, r["spec"])
        roles = [m["role"] for m in row["messages"]]
        self.assertEqual(roles, ["system", "user", "assistant"])
        self.assertEqual(row["messages"][0]["content"], P.SYSTEM_SHORT)
        self.assertEqual(S.validate(json.loads(row["messages"][2]["content"])), [])

    def test_leaky_teacher_output_is_rejected(self):
        from finetune import build_animator_dataset as B
        leak = example("incline_block")
        leak["beats"][-1]["say"] = "Find its speed: it reaches 5.6 metres per second."
        fake = FakeOpenAI([json.dumps(leak)] * 3)
        r = B.write_one(fake, "m", {"question": "x" * 60, "answer": "5.6 m/s", "subject": "physics", "source": "t"})
        self.assertFalse(r["ok"])


class WebEndpoints(unittest.TestCase):
    def setUp(self):
        from fastapi.testclient import TestClient
        import web.server as srv
        import web.animate as A
        self.A = A
        self.c = TestClient(srv.app)

    def test_off_by_default(self):
        with patch.dict(os.environ, {"JEEQGEN_ANIMATOR": "off"}):
            self.assertFalse(self.c.get("/api/animator").json()["enabled"])
            self.assertEqual(self.c.post("/api/animate", json={"question": "x" * 40}).status_code, 404)

    def test_local_render_is_cached_and_served(self):
        calls = []

        def fake_make_clip(question, out, **kw):
            calls.append((question, kw))
            open(out, "wb").write(b"\x00\x00\x00\x18ftypmp42fake")
            return {"spec": {"title": "t"}, "stats": {"host": "laptop", "gpu": "Intel Iris Xe", "t_total": 90}}
        q = "A block of mass 2 kg slides down a rough 30 degree incline of length 5 m. Find its speed at the bottom."
        with patch.dict(os.environ, {"JEEQGEN_ANIMATOR": "local"}), patch("animator.pipeline.make_clip", fake_make_clip):
            self.assertTrue(self.c.get("/api/animator").json()["enabled"])
            r = self.c.post("/api/animate", json={"question": q, "subject": "Physics"}).json()
            key = r["key"]
            for _ in range(50):
                s = self.c.get(f"/api/animate/{key}").json()
                if s["status"] == "done":
                    break
                time.sleep(0.05)
            self.assertEqual(s["status"], "done")
            self.assertEqual(self.c.get(s["url"]).status_code, 200)
            again = self.c.post("/api/animate", json={"question": q}).json()       # cached: no second render
            self.assertEqual(again["status"], "done")
        self.assertEqual(len(calls), 1)
        self.assertEqual(self.c.get("/animations/..%2Fsecret.mp4").status_code, 404)

    def test_button_is_in_the_page(self):
        html = open(os.path.join(ROOT, "templates", "result.html"), encoding="utf-8").read()
        self.assertIn("data-anim=", html)
        self.assertIn("/api/animator", html)


@unittest.skipUnless(importlib.util.find_spec("bpy"), "Blender's bpy module not installed")
class BlenderBuild(unittest.TestCase):
    def test_every_example_builds_in_blender(self):
        for n in sorted(f[:-5] for f in os.listdir(EX) if f.endswith(".json")):
            out = pipeline.run_blender({"spec": S.normalize(example(n)),
                                        "timings": tts.estimate_timings([b["say"] for b in example(n)["beats"]]),
                                        "out": os.devnull, "dry": True}, log=lambda *a: None, timeout=240)
            self.assertIn('"ok": true', out, n)


if __name__ == "__main__":
    unittest.main()


class ClipCosts(unittest.TestCase):
    def test_gpu_cost_model(self):
        from animator import costs
        c = costs.gpu_cost("NVIDIA L4", 3600, "colab")
        self.assertAlmostEqual(c["cu"], 1.71, places=3)
        self.assertAlmostEqual(c["usd"], 0.171, places=3)
        self.assertEqual(costs.gpu_cost("NVIDIA A100-SXM4-40GB", 600, "colab")["rate_cu_h"], 5.40)
        self.assertEqual(costs.gpu_cost("Intel Iris Xe", 600, "laptop")["usd"], 0.0)      # laptop renders are free

    def test_runs_are_recorded_priced_and_shown_in_maruti(self):
        from fastapi.testclient import TestClient
        import web.server as srv
        from web import animate as A, metering
        os.environ.setdefault("JEEQGEN_ADMIN_KEY", "k3y")
        c = TestClient(srv.app)
        stats = {"host": "colab", "gpu": "NVIDIA L4", "engine": "CYCLES", "clip_s": 18.4, "t_spec": 6.0, "t_voice": 9.0,
                 "t_render": 150.0, "t_mux": 1.0, "t_total": 160.0, "s_per_frame": 0.33, "frames": 442,
                 "gpu_cu": 0.076, "gpu_usd": 0.0076, "llm": {"model": "gpt-5.4", "in": 3000, "out": 1500}}
        with patch.dict(os.environ, {"JEEQGEN_ANIMATOR_TOKEN": "tok123"}):
            self.assertEqual(c.post("/api/animator/runs", json={"stats": stats}).status_code, 401)
            r = c.post("/api/animator/runs", json={"stats": stats, "question": "ring on axis", "subject": "physics"},
                       headers={"Authorization": "Bearer tok123"}).json()
        self.assertGreater(r["total_usd"], 0.0076)                      # GPU + priced scene-writing tokens
        self.assertEqual(c.get("/maruti/api/animations").status_code, 401)
        c.post("/maruti/api/login", json={"key": os.environ["JEEQGEN_ADMIN_KEY"]})
        d = c.get("/maruti/api/animations").json()
        self.assertGreaterEqual(d["window"]["ok"], 1)
        self.assertGreater(d["window"]["gpu_usd"], 0)
        self.assertTrue(any(g["k"] == "NVIDIA L4" for g in d["by"]["gpu"]))
        self.assertEqual(d["recent"][0]["gpu"], "NVIDIA L4")
        # budget: once spent, new clips are refused
        metering.update_settings({"anim_month_usd_budget": 0.001})
        try:
            with patch.dict(os.environ, {"JEEQGEN_ANIMATOR": "local"}):
                r = c.post("/api/animate", json={"question": "A brand new question about a pendulum of length L. Find T."})
            self.assertEqual(r.status_code, 429)
            self.assertTrue(c.get("/maruti/api/animations").json()["budget"]["blocked"])
        finally:
            metering.update_settings({"anim_month_usd_budget": 5.0})


class ImportColabLog(unittest.TestCase):
    def test_runs_jsonl_import_is_idempotent(self):
        from fastapi.testclient import TestClient
        import web.server as srv
        os.environ.setdefault("JEEQGEN_ADMIN_KEY", "k3y")
        c = TestClient(srv.app)
        c.post("/maruti/api/login", json={"key": os.environ["JEEQGEN_ADMIN_KEY"]})
        line = json.dumps({"ts": 1798114754.24, "question": "ring_axis example", "subject": "physics", "source": "colab-test",
                           "ok": True, "stats": {"host": "colab", "gpu": "NVIDIA L4", "engine": "CYCLES", "clip_s": 18.43,
                                                 "t_voice": 5.5, "t_render": 112.0, "t_total": 118.7, "gpu_cu": 0.05638, "gpu_usd": 0.00564}})
        r1 = c.post("/maruti/api/animations/import", content=line + "\n").json()
        r2 = c.post("/maruti/api/animations/import", content=line + "\n").json()
        self.assertEqual((r1["added"], r2["added"], r2["skipped"]), (1, 0, 1))
        d = c.get("/maruti/api/animations?days=365").json()
        self.assertTrue(any(r["question"] == "ring_axis example" and abs(r["gpu_cu"] - 0.05638) < 1e-6 for r in d["recent"]))


class PrivateFinetune(unittest.TestCase):
    def test_schema_accepts_examples(self):
        import glob
        import jsonschema
        from animator.schema import scene_schema
        v = jsonschema.Draft7Validator(scene_schema())
        for f in glob.glob(os.path.join(os.path.dirname(__file__), "..", "animator", "examples", "*.json")):
            d = json.load(open(f, encoding="utf-8"))
            d.pop("question", None)
            self.assertEqual(list(v.iter_errors(d)), [], f)

    def test_schema_rejects_unknown_type(self):
        import jsonschema
        from animator.schema import scene_schema
        bad = {"title": "t", "goal": "g", "objects": [{"id": "a", "type": "teapot", "pos": [0, 0, 0]}],
               "beats": [{"say": "one"}, {"say": "two"}]}
        self.assertTrue(list(jsonschema.Draft7Validator(scene_schema()).iter_errors(bad)))

    def test_dedupe_drops_near_copies(self):
        from finetune.build_animator_dataset import dedupe
        q = "A block of mass 2 kg slides down a rough incline of angle 30 degrees with friction coefficient 0.2; find its acceleration."
        rows = [{"question": q}, {"question": q.replace("2 kg", "3 kg")}, {"question": "A charged ring of radius R has charge Q; find the field on its axis at distance x from the centre."}]
        self.assertEqual(len(dedupe(rows)), 2)


class BackgroundClips(unittest.TestCase):
    def test_generated_set_is_animated_in_background_with_eta(self):
        from fastapi.testclient import TestClient
        import web.server as srv
        c = TestClient(srv.app)
        import web.animate as A
        done = []

        def slow_make_clip(question, out, **kw):
            time.sleep(0.3)
            open(out, "wb").write(b"\x00\x00\x00\x18ftypmp42fake")
            done.append(question)
            return {"spec": {"title": "t"}, "stats": {"host": "laptop", "t_total": 120}}
        qs = [f"A ball of mass {m} kg is thrown at 30 degrees with speed 20 m/s from a 10 m tower. Find its range. v{time.time()}"
              for m in (1, 2, 3)]
        with patch.dict(os.environ, {"JEEQGEN_ANIMATOR": "local", "JEEQGEN_ANIMATOR_PARALLEL": "1"}), \
                patch("animator.pipeline.make_clip", slow_make_clip):
            A.enqueue_batch(qs[:2], "Physics", "Projectile")
            d = c.post("/api/animate/batch", json={"questions": qs, "ensure": False}).json()
            self.assertTrue(d["enabled"])
            st = [it["status"] for it in d["items"]]
            self.assertEqual(st[2], "none")                         # not part of the generated set
            self.assertTrue(all(s in ("queued", "working", "done") for s in st[:2]))
            etas = [it.get("eta_s", 0) for it in d["items"][:2] if it["status"] != "done"]
            self.assertTrue(all(e > 0 for e in etas))
            d = c.post("/api/animate/batch", json={"questions": qs, "ensure": True}).json()   # page load queues the rest
            self.assertIn(d["items"][2]["status"], ("queued", "working", "done"))
            for _ in range(100):
                d = c.post("/api/animate/batch", json={"questions": qs}).json()
                if all(it["status"] == "done" for it in d["items"]):
                    break
                time.sleep(0.05)
            self.assertTrue(all(it["status"] == "done" and it["url"].endswith(".mp4") for it in d["items"]))
            self.assertEqual(d["all_ready_in_s"], 0)
        self.assertEqual(len(done), 3)

    def test_auto_can_be_turned_off(self):
        import web.animate as A
        with patch.dict(os.environ, {"JEEQGEN_ANIMATOR": "local", "JEEQGEN_ANIMATOR_AUTO": "0"}):
            self.assertEqual(A.enqueue_batch(["x" * 50]), [])

    def test_page_has_banner_and_states(self):
        html = open(os.path.join(ROOT, "templates", "result.html"), encoding="utf-8").read()
        for s in ("anim-banner", "/api/animate/batch", "classList.add('ready')", "ready in about"):
            self.assertIn(s, html)


class ColabWorkerRouting(unittest.TestCase):
    def test_uses_colab_when_alive_and_falls_back_to_laptop(self):
        import web.animate as A
        made = []

        def fake_make_clip(question, out, **kw):
            open(out, "wb").write(b"\x00\x00\x00\x18ftypmp42fake")
            made.append("laptop")
            return {"spec": {"title": "t"}, "stats": {"host": "laptop", "t_total": 200}}

        def fake_remote(question, subject, topic, answer, out):
            made.append("colab")
            if "fail" in question:
                raise RuntimeError("tunnel down")
            open(out, "wb").write(b"\x00\x00\x00\x18ftypmp42fake")
            return {"host": "colab", "gpu": "NVIDIA L4", "t_total": 140}
        with patch.dict(os.environ, {"JEEQGEN_ANIMATOR": "local"}), patch("animator.pipeline.make_clip", fake_make_clip), \
                patch.object(A, "_remote", fake_remote), patch.object(A, "worker_alive", lambda force=False: True):
            for q in (f"A ring of radius R carries charge Q uniformly; find the axial field ok {time.time()}",
                      f"A ring of radius R carries charge Q uniformly; find the axial field fail {time.time()}"):
                r = A.enqueue(q)
                for _ in range(100):
                    if A._jobs[r["key"]]["status"] in ("done", "error"):
                        break
                    time.sleep(0.03)
                self.assertEqual(A._jobs[r["key"]]["status"], "done")
        self.assertEqual(made, ["colab", "colab", "laptop"])      # 2nd: Colab failed -> laptop made it

    def test_worker_connect_requires_owner_or_token(self):
        from fastapi.testclient import TestClient
        import web.server as srv
        c = TestClient(srv.app)
        with patch.dict(os.environ, {"JEEQGEN_ANIMATOR_TOKEN": ""}):
            r = c.post("/api/animator/worker", json={"connect": "https://x.trycloudflare.com tok"})
            self.assertEqual(r.status_code, 401)
        self.assertIn("connected", c.get("/api/animator/worker").json())


class Visibility(unittest.TestCase):
    def test_rod_pointing_at_camera_and_wrong_axis_are_flagged(self):
        bad = {"title": "t", "goal": "g", "view": "front",
               "objects": [{"id": "rod1", "type": "rod", "from": [0, 0, 1], "to": [0, 1, 1]}],
               "beats": [{"say": "x", "do": [{"act": "rotate", "id": "rod1", "axis": "z", "deg": -90}]}]}
        msgs = S.visibility_problems(bad)
        self.assertTrue(any("points straight at the camera" in m for m in msgs))
        self.assertTrue(any("rotate about y" in m for m in msgs))
        good = dict(bad, objects=[{"id": "rod1", "type": "rod", "from": [0, 0, 1], "to": [1, 0, 1]}],
                    beats=[{"say": "x", "do": [{"act": "rotate", "id": "rod1", "axis": "y", "deg": 90}]}])
        self.assertEqual(S.visibility_problems(good), [])


class WorkerConnect(unittest.TestCase):
    URL = "https://example-test-worker.trycloudflare.com"
    TOK = "TESTTOKEN_aaaaaaaaaaaaaaaaaaaaaa"            # made-up, 32 chars

    def _post(self, text):
        from fastapi.testclient import TestClient
        import web.server as srv
        import web.maruti as mm
        import web.animate as A
        with patch.object(mm, "_is_owner", lambda r: True), patch.object(A, "worker_alive", lambda force=False: False):
            return TestClient(srv.app).post("/maruti/api/animator/worker", json={"connect": text})

    def test_whole_output_block_is_parsed(self):
        import web.metering as M
        r = self._post(f"=== Paste this line ===\n\n {self.URL}  {self.TOK}\n")
        self.assertEqual(r.status_code, 200, r.text)
        st = M.get_settings()
        self.assertEqual(st["animator_worker_url"], self.URL)
        self.assertEqual(st["animator_worker_token"], self.TOK)

    def test_address_without_token_is_refused(self):
        r = self._post(self.URL)
        self.assertEqual(r.status_code, 400)
        self.assertIn("token", r.json()["error"])


class AutoView(unittest.TestCase):
    def test_bad_camera_angle_is_switched_not_retried(self):
        sp = {"title": "t", "goal": "g", "view": "side",
              "objects": [{"id": "rod", "type": "rod", "from": [0, 0, 1], "to": [1, 0, 1]}],
              "beats": [{"say": "x", "do": [{"act": "rotate", "id": "rod", "axis": "y", "deg": 90}]}]}
        self.assertTrue(S.visibility_problems(sp))
        self.assertEqual(S.best_view(sp), "front")
        self.assertEqual(S.visibility_problems(dict(sp, view="front")), [])


@unittest.skipUnless(importlib.util.find_spec("bpy"), "Blender's bpy module not installed")
class SwingRiders(unittest.TestCase):
    SPEC = {"objects": [{"id": "rod", "type": "rod", "from": [0, 1, 0], "to": [0, -1, 0]},
                        {"id": "pivot", "type": "point", "pos": [0, 1, 0]},
                        {"id": "center", "type": "point", "pos": [0, 0, 0]},
                        {"id": "g", "type": "arrow", "from": [0, -1, 0], "to": [0, -1.5, 0]},
                        {"id": "far", "type": "point", "pos": [2, 0, 0]}],
            "beats": [{"say": "x", "do": [{"act": "rotate", "id": "rod", "axis": "z", "deg": -90}]}]}

    def test_things_on_a_swung_rod_ride_along(self):
        from animator import blender_scene as B
        r = B.riders(self.SPEC)
        self.assertEqual(set(r), {"center", "g"})          # the pivot stays put, an object off the rod is left alone
        self.assertEqual(r["center"][0], "rod")

    def test_rod_scene_builds(self):
        out = pipeline.run_blender({"spec": S.normalize(dict(self.SPEC, title="t", goal="g")),
                                    "timings": [[0, 3]], "out": os.devnull, "dry": True}, log=lambda *a: None, timeout=240)
        self.assertIn('"ok": true', out)


class PivotSwing(unittest.TestCase):
    Q = ("A uniform rod of mass 2 kg and length 1 m is pivoted at one end and released from rest in the horizontal "
         "position. Find its angular velocity when it becomes vertical.")

    def test_spun_and_slid_rod_becomes_one_turn_about_its_end(self):
        sp = json.load(open(os.path.join(ROOT, "tests", "data", "rod_spun_and_slid.json"), encoding="utf-8"))
        self.assertTrue(S.fix_pivot_swing(sp, self.Q))
        rod = next(o for o in sp["objects"] if o["id"] == "rod")
        piv = next(o for o in sp["objects"] if o["id"] == "pivot")
        self.assertEqual(piv["pos"], rod["from"])                                  # turns about its end
        self.assertAlmostEqual(rod["from"][1], rod["to"][1])                       # starts horizontal (gravity is -y here)
        acts = [a for b in sp["beats"] for a in b["do"] if a.get("id") == "rod"]
        self.assertEqual(acts, [{"act": "rotate", "id": "rod", "axis": "z", "deg": -90.0}])   # no spin, no slide
        sp["view"] = S.best_view(sp)
        self.assertEqual(sp["view"], "top")
        self.assertEqual(S.validate(S.normalize(sp)), [])

    def test_other_scenes_are_left_alone(self):
        sp = {"objects": [{"id": "b", "type": "block", "pos": [0, 0, 0]}], "beats": []}
        self.assertEqual(S.fix_pivot_swing(sp, "A block slides down an incline."), [])


class MotionRound(unittest.TestCase):
    def test_a_motion_question_needs_something_to_move(self):
        from finetune.build_animator_dataset import motion_problems
        still = {"beats": [{"do": [{"act": "pulse", "id": "a"}]}]}
        moving = {"beats": [{"do": [{"act": "rotate", "id": "rod", "axis": "z", "deg": -90}]}]}
        q = "A pendulum is released from 30 degrees. Find its speed at the bottom."
        self.assertTrue(motion_problems(still, q))
        self.assertEqual(motion_problems(moving, q), [])
        self.assertEqual(motion_problems(still, "Find the capacitance of the arrangement."), [])
