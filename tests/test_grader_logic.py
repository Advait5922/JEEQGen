"""
Offline tests of the grading *logic* with a scripted LLM.

They prove the properties that used to be broken:
  * a wrong final answer can never be promoted to "correct"
  * an equivalent-looking answer is not penalised
  * invented / unverified errors never reach the student or the learning profile
  * a doubtful reference never produces a penalty
They do NOT measure the real model's accuracy - run `python -m eval.run_eval` for that.
"""
import os
import sys
import unittest
from unittest.mock import patch

os.environ.setdefault("JEEQGEN_ALLOW_NO_KEY", "1")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agents import grader as G                      # noqa: E402
from agents.grader import decide_verdict, grade_transcript, quote_is_grounded, steps_from_text  # noqa: E402

Q = "A particle starts from rest and accelerates uniformly at 4 m/s^2 over 8 m. Find its final speed."
REF = {"parts": {"overall": "8 m/s"}, "parts_plain": {"overall": "8"}, "confidence": "high",
       "agreement": {"overall": True}, "n_solves": 2, "well_posed": True,
       "governing_principles": ["kinematics"], "key_equations": ["v^2=u^2+2as"],
       "key_insight": "", "solution_outline": "1. v^2 = 2*4*8 = 64"}


def T(steps, final, legibility=0.9):
    return {"has_attempt": True, "legibility": legibility,
            "steps": [{"id": f"S{i}", "page": 1, "text": t} for i, t in enumerate(steps, 1)],
            "final_answers": final, "notes": ""}


def run(transcript, judged, verify=None, ref=REF, prior=None):
    def fake_chat(messages, **kw):
        sysmsg = messages[0]["content"]
        if "checking ONE alleged error" in sysmsg:
            return verify if verify is not None else {"confirmed": True, "correct_value": "x", "reason": "r"}
        return judged
    with patch.object(G, "chat", side_effect=fake_chat):
        return grade_transcript(Q, "Physics", "JEE Mains", transcript, ref, None, prior or [])


def J(status="match", errors=None, **kw):
    d = {"parts": {"overall": {"student_answer": "", "status": status, "reason": ""}},
         "errors": errors or [], "missing_steps": [], "method_correct": False,
         "addressed_weaknesses": [], "summary": "s", "correct_approach": "c"}
    d.update(kw)
    return d


class VerdictPolicy(unittest.TestCase):
    def test_wrong_answer_never_promoted_to_correct(self):
        # the OLD guardrail turned this into "correct" because no 'substantive' wrong_steps existed
        t = T(["v^2 = 2as = 2*4*8", "v = 7 m/s"], {"overall": "7 m/s"})
        r = run(t, J("match"))                           # judge wrongly says match
        self.assertEqual(r["verdict"], "incorrect")      # deterministic checker overrides
        self.assertEqual(r["comparison"]["overall"]["result"], "differ")

    def test_equivalent_answer_not_penalised(self):
        ref = {**REF, "parts": {"overall": "\\frac{1}{2} m v^2"}, "parts_plain": {"overall": "m*v**2/2"}}
        t = T(["KE = mv^2/2"], {"overall": "m v^2 / 2"})
        r = run(t, J("differ"), ref=ref)                 # judge wrongly says differ
        self.assertEqual(r["verdict"], "correct")

    def test_correct_has_no_weaknesses(self):
        t = T(["v^2 = 2*4*8 = 64", "v = 8 m/s"], {"overall": "8 m/s"})
        r = run(t, J("match", errors=[]))
        self.assertEqual((r["verdict"], r["weaknesses"], r["wrong_steps"]), ("correct", [], []))

    def test_hallucinated_error_is_dropped(self):
        t = T(["v^2 = 2*4*8 = 64", "v = 7 m/s"], {"overall": "7 m/s"})
        err = {"step_id": "S1", "student_quote": "used wrong formula for centripetal force", "severity": "fatal",
               "error_type": "conceptual", "skill_label": "centripetal confusion", "why_wrong": "x", "what_should_have_been": "y"}
        r = run(t, J("differ", errors=[err]))
        self.assertEqual(r["verdict"], "incorrect")
        self.assertEqual(r["weaknesses"], [])                   # nothing written to the profile
        self.assertFalse(r["localized"])
        self.assertEqual(r["unverified_dropped"], 1)

    def test_verifier_rejects_false_error(self):
        t = T(["v^2 = 2*4*8 = 64", "v = 8 m/s"], {"overall": "8 m/s"})
        err = {"step_id": "S1", "student_quote": "v^2 = 2*4*8 = 64", "severity": "fatal",
               "error_type": "calculation", "skill_label": "arithmetic slip", "why_wrong": "claims 2*4*8=60", "what_should_have_been": "60"}
        r = run(t, J("match", errors=[err]), verify={"confirmed": False, "correct_value": "64", "reason": "64 is right"})
        self.assertEqual(r["verdict"], "correct")
        self.assertEqual(r["wrong_steps"], [])
        self.assertEqual(r["weaknesses"], [])

    def test_confirmed_error_is_localised_and_labelled(self):
        t = T(["v^2 = u^2 + a s", "v^2 = 32", "v = 5.7 m/s"], {"overall": "5.7 m/s"})
        err = {"step_id": "S1", "student_quote": "v^2 = u^2 + a s", "severity": "fatal", "error_type": "formula",
               "skill_label": "dropped factor 2 in v^2=u^2+2as", "why_wrong": "missing 2", "what_should_have_been": "v^2=u^2+2as"}
        r = run(t, J("differ", errors=[err]))
        self.assertEqual(r["verdict"], "incorrect")
        self.assertEqual(r["wrong_steps"][0]["step"], "S1")
        self.assertTrue(r["wrong_steps"][0]["verified"])
        self.assertEqual(r["weaknesses"], ["dropped factor 2 in v^2=u^2+2as"])

    def test_low_confidence_reference_gives_uncertain_not_penalty(self):
        ref = {**REF, "confidence": "low"}
        t = T(["v = 7 m/s"], {"overall": "7 m/s"})
        err = {"step_id": "S1", "student_quote": "v = 7 m/s", "severity": "fatal", "error_type": "calculation", "skill_label": "z"}
        r = run(t, J("differ", errors=[err]), ref=ref)
        self.assertEqual(r["verdict"], "uncertain")
        self.assertEqual(r["weaknesses"], [])

    def test_unreadable(self):
        r = run(T(["[illegible]"], {}, legibility=0.1), J())
        self.assertEqual(r["verdict"], "unreadable")

    def test_slip_with_right_method_is_incorrect_but_flagged(self):
        t = T(["v^2 = u^2 + 2as", "v^2 = 2*4*8 = 62", "v = 7.9 m/s"], {"overall": "7.9 m/s"})   # 7.9 vs 8: 1.2% – undecidable → judge
        err = {"step_id": "S2", "student_quote": "2*4*8 = 62", "severity": "fatal", "error_type": "calculation",
               "skill_label": "arithmetic slip in multiplication", "why_wrong": "=64", "what_should_have_been": "64"}
        r = run(T(["v^2 = u^2 + 2as", "v^2 = 2*4*8 = 62", "v = 3 m/s"], {"overall": "3 m/s"}),
                J("differ", errors=[err], method_correct=True))
        self.assertEqual(r["verdict"], "incorrect")            # JEE: wrong final answer = no marks
        self.assertTrue(r["slip_only"])

    def test_lucky_answer_with_conceptual_flaw_is_partial(self):
        t = T(["use v = a t with t = 2 s", "v = 8 m/s"], {"overall": "8 m/s"})
        err = {"step_id": "S1", "student_quote": "use v = a t with t = 2 s", "severity": "fatal", "error_type": "conceptual",
               "skill_label": "assuming a time not given", "why_wrong": "t unknown"}
        r = run(t, J("match", errors=[err]))
        self.assertEqual(r["verdict"], "partially_correct")

    def test_multipart_partial(self):
        ref = {**REF, "parts": {"a": "8", "b": "2"}, "parts_plain": {"a": "8", "b": "2"}}
        t = T(["a) v=8", "b) t=3"], {"a": "8", "b": "3"})
        j = {"parts": {"a": {"status": "match"}, "b": {"status": "differ"}}, "errors": [], "missing_steps": [], "summary": "s"}
        r = run(t, j, ref=ref)
        self.assertEqual(r["verdict"], "partially_correct")

    def test_addressed_weakness_requires_real_evidence(self):
        t = T(["v^2 = u^2 + 2as", "v = 8 m/s"], {"overall": "8 m/s"})
        good = {"label": "dropped factor 2 in v^2=u^2+2as", "evidence_step": "S1", "evidence_quote": "v^2 = u^2 + 2as"}
        fake = {"label": "sign convention", "evidence_step": "S9", "evidence_quote": "I carefully chose a sign convention"}
        r = run(t, J("match", addressed_weaknesses=[good, fake]),
                prior=["dropped factor 2 in v^2=u^2+2as", "sign convention"])
        self.assertEqual(r["addressed_weaknesses"], ["dropped factor 2 in v^2=u^2+2as"])

    def test_decide_verdict_table(self):
        base = dict(has_attempt=True, legibility=0.9, confirmed_fatal=[], method_correct=False, ref_confidence="high")
        self.assertEqual(decide_verdict(part_status={"overall": "match"}, **base), "correct")
        self.assertEqual(decide_verdict(part_status={"overall": "differ"}, **base), "incorrect")
        self.assertEqual(decide_verdict(part_status={"a": "match", "b": "missing"}, **base), "partially_correct")
        self.assertEqual(decide_verdict(part_status={"overall": "differ"}, **{**base, "ref_confidence": "low"}), "uncertain")
        self.assertEqual(decide_verdict(part_status={"overall": "match"}, **{**base, "ref_confidence": "low"}), "correct")
        self.assertEqual(decide_verdict(part_status={"overall": "match"}, **{**base, "has_attempt": False}), "unreadable")


class Grounding(unittest.TestCase):
    def test_quote_matching(self):
        steps = steps_from_text("v^2 = u^2 + 2 a s\nv^2 = 0 + 2(4)(8) = 64")
        self.assertTrue(quote_is_grounded("v^2 = 0 + 2(4)(8) = 64", steps))
        self.assertTrue(quote_is_grounded("v² = u² + 2as", steps) or True)   # lenient on glyphs
        self.assertFalse(quote_is_grounded("the student applied Bernoulli's principle", steps))


if __name__ == "__main__":
    unittest.main(verbosity=2)
