"""Learning-profile logic: label merging, honest resolution, topic mastery."""
import os, sys, tempfile, unittest

_TMP = tempfile.mkdtemp()
os.environ["JEEQGEN_DATA_DIR"] = _TMP
os.environ.setdefault("JEEQGEN_ALLOW_NO_KEY", "1")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import db                                                                # noqa: E402
from db.operations import compute_weakness_journey, aggregate_open_weaknesses, compute_topic_mastery, get_overview  # noqa: E402


def entry(i, q, verdict, weaknesses=(), addressed=(), topics="kinematics", user="u"):
    return {"id": i, "username": user, "goal": "JEE Advanced", "subject": "Physics", "topics": topics,
            "topics_key": db.normalize_topics_key(topics.split(",")), "question_text": q,
            "created_at": f"2026-12-{i:02d}T10:00:00Z",
            "analysis": {"verdict": verdict, "weaknesses": list(weaknesses), "addressed_weaknesses": list(addressed)}}


class Profile(unittest.TestCase):
    def test_near_duplicate_labels_merge(self):
        es = [entry(1, "q1", "incorrect", ["sign error in work done by gas"]),
              entry(2, "q2", "incorrect", ["Sign mistake for work done by gas"]),
              entry(3, "q3", "partially_correct", ["sign error in work done by gas"])]
        agg = aggregate_open_weaknesses(es)
        self.assertEqual(len(agg), 1)
        self.assertEqual(agg[0]["count"], 3)

    def test_partial_attempt_does_not_resolve_weakness_by_omission(self):
        es = [entry(1, "q1", "incorrect", ["dropped factor 2"]), entry(2, "q1", "partially_correct", ["another slip"])]
        self.assertEqual(compute_weakness_journey(es)["improvements"], [])

    def test_correct_reattempt_resolves(self):
        es = [entry(1, "q1", "incorrect", ["dropped factor 2"]), entry(2, "q1", "correct")]
        imp = compute_weakness_journey(es)["improvements"]
        self.assertEqual([i["label"] for i in imp], ["dropped factor 2"])
        self.assertEqual(aggregate_open_weaknesses(es), [])

    def test_targeted_resolution_via_addressed_label(self):
        es = [entry(1, "q1", "incorrect", ["dropped factor 2"]),
              entry(2, "q9", "partially_correct", ["new slip"], addressed=["dropped factor 2"])]
        imp = compute_weakness_journey(es)["improvements"]
        self.assertEqual(imp[0]["resolution_via"], "targeted_attempt")

    def test_uncertain_and_unreadable_do_not_pollute(self):
        es = [entry(1, "q1", "uncertain"), entry(2, "q2", "unreadable")]
        self.assertEqual(aggregate_open_weaknesses(es), [])
        self.assertEqual(compute_topic_mastery(es), [])

    def test_mastery_levels_and_order(self):
        es = [entry(1, "a", "incorrect", topics="thermo"), entry(2, "b", "incorrect", topics="thermo"),
              entry(3, "c", "correct", topics="kinematics"), entry(4, "d", "correct", topics="kinematics")]
        m = compute_topic_mastery(es)
        self.assertEqual([t["topic"] for t in m], ["thermo", "kinematics"])
        self.assertEqual((m[0]["level"], m[1]["level"]), ("weak", "strong"))
        self.assertEqual(get_overview(es)["accuracy"], 0.5)

    def test_guest_profiles_unique(self):
        a, b = db.create_guest("Asha"), db.create_guest("Asha")
        self.assertNotEqual(a, b)
        self.assertTrue(db.user_exists(a))
        self.assertFalse(db.user_exists("nobody-000000"))

    def test_store_roundtrip_and_update(self):
        u = db.create_guest("Rahul")
        wid = db.store_weakness(u, "JEE Mains", "Physics", ["optics"], "q?", {"verdict": "incorrect", "weaknesses": ["x"]})
        db.update_weakness_analysis(wid, u, {"verdict": "correct", "weaknesses": []})
        self.assertEqual(db.get_weakness(wid, u)["analysis"]["verdict"], "correct")


if __name__ == "__main__":
    unittest.main(verbosity=2)
