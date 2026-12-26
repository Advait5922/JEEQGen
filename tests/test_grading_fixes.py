"""
Regression tests built from the live JEEQGen run (JEE Advanced, Physics, Electrostatics) where:
  * Q2: a correct typed answer  Q^2/(36*pi*epsilon_0*R^2)  was marked wrong (symbol spelling)
  * Q5: the right magnitude with the WRONG direction ("towards the centre") was marked correct,
        by the typed check and by the photo grader
  * Q2: both solvers treated two conducting spheres 3R apart as point charges and the question was accepted
"""
import os
import sys
import unittest
from unittest.mock import patch

os.environ.setdefault("JEEQGEN_ALLOW_NO_KEY", "1")
os.environ.setdefault("JEEQGEN_DISABLE_RAG", "1")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agents.equivalence import answers_equivalent                       # noqa: E402
from agents import direction as D                                       # noqa: E402
from agents import grader as G                                          # noqa: E402
from agents import question_verifier as qv                              # noqa: E402
from web import quickcheck as QC                                        # noqa: E402

# ── the exact strings from the live run ──
Q1_REF = r"\frac{\sigma R}{\epsilon_0}"
Q2_REF = r"\frac{Q^2}{36\pi\epsilon_0 R^2}"
Q2_PLAIN = "Q**2/(36*pi*epsilon_0*R**2)"
Q5_QUESTION = ("A thin ring of radius R carries charge Q uniformly. A point charge q (same sign as Q) is placed on its "
               "axis at distance x from the centre. Find the magnitude and direction of the force on q.")
Q5_REF = r"\frac{qQx}{4\pi\epsilon_0 (R^2+x^2)^{3/2}}\,\hat{x}"
Q5_PLAIN = "q*Q*x/(4*pi*epsilon_0*(R**2+x**2)**(3/2))"
Q5_TYPED_WRONG_DIR = "q*Q*x/(4*pi*epsilon_0*(R^2+x^2)^(3/2)), towards the centre"


def _no_llm(*a, **k):
    raise AssertionError("this case must be decided without an LLM")


class SymbolAliases(unittest.TestCase):
    def test_live_failures_now_match(self):
        self.assertIs(answers_equivalent("Q^2/(36*pi*epsilon_0*R^2)", Q2_REF), True)
        self.assertIs(answers_equivalent("Q**2/(36*pi*epsilon_0*R**2)", Q2_REF), True)
        self.assertIs(answers_equivalent("sigma*R/epsilon_0", Q1_REF), True)

    def test_every_spelling_of_eps0_is_one_symbol(self):
        for s in ("Q^2/(36*pi*eps0*R^2)", "Q^2/(36*pi*eps_0*R^2)", "Q^2/(36 pi ε0 R^2)",
                  "Q²/(36πε₀R²)", r"\frac{Q^2}{36\pi\varepsilon_0 R^2}", "Q^2/(36*pi*epsilon0*R^2)"):
            self.assertIs(answers_equivalent(s, Q2_PLAIN), True, s)

    def test_greek_letters_and_subscripts(self):
        self.assertIs(answers_equivalent("σR/ε0", Q1_REF), True)
        self.assertIs(answers_equivalent("kappa*a", "κa"), True)
        self.assertIs(answers_equivalent("mu_0 I/(2 pi r)", r"\frac{\mu_0 I}{2\pi r}"), True)
        self.assertIs(answers_equivalent("v₀²/(2g)", "v_0^2/(2*g)"), True)

    def test_still_strict(self):
        self.assertIs(answers_equivalent("Q^2/(16*pi*epsilon_0*R^2)", Q2_REF), False)
        self.assertIs(answers_equivalent("sigma*R/eps0", "2*sigma*R/eps0"), False)   # 'sigma' used to split into s*i*g*m*a
        self.assertIs(answers_equivalent("0", Q1_REF), False)                         # live Q1 'incorrect' case
        self.assertIsNone(answers_equivalent("kQ^2/(9R^2)", Q2_REF))                  # different symbols: undecided, not wrong

    def test_nested_braces_in_frac(self):
        self.assertIs(answers_equivalent(Q5_PLAIN, Q5_REF), True)

    def test_typed_q2_is_symbolic_no_ai(self):
        ref = {"parts": {"overall": Q2_REF}, "parts_plain": {"overall": Q2_PLAIN}, "confidence": "high"}
        with patch.object(QC, "chat", side_effect=_no_llm):
            r = QC.check_typed_answer("Q^2/(36*pi*epsilon_0*R^2)",
                                      "Find the force between the spheres.", ref)
        self.assertIs(r["correct"], True)
        self.assertEqual(r["method"], "symbolic")


class DirectionTyped(unittest.TestCase):
    REF = {"parts": {"overall": Q5_REF}, "parts_plain": {"overall": Q5_PLAIN}, "confidence": "high"}

    def test_live_q5_wrong_direction_is_partial_not_correct(self):
        calls = []

        def fake(messages, **kw):
            calls.append(messages[0]["content"])
            return {"value": True, "direction": "opposite", "reason": "+x is away from the centre"}
        with patch.object(QC, "chat", side_effect=fake):
            r = QC.check_typed_answer(Q5_TYPED_WRONG_DIR, Q5_QUESTION, self.REF)
        self.assertIsNot(r["correct"], True)
        self.assertTrue(r.get("partial"))
        self.assertIn("direction", r["feedback"])
        self.assertTrue(any("value AND a direction" in c for c in calls))   # direction-specific judge, not the old one

    def test_missing_direction_is_partial_without_ai(self):
        with patch.object(QC, "chat", side_effect=_no_llm):
            r = QC.check_typed_answer(Q5_PLAIN, Q5_QUESTION, self.REF)
        self.assertIs(r["correct"], False)
        self.assertTrue(r["partial"])
        self.assertIn("missing", r["feedback"])

    def test_word_directions_are_decided_by_rules(self):
        ref = {"parts": {"overall": r"\frac{qQx}{4\pi\epsilon_0 (R^2+x^2)^{3/2}}, directed away from the centre"},
               "parts_plain": {"overall": Q5_PLAIN}}
        with patch.object(QC, "chat", side_effect=_no_llm):
            wrong = QC.check_typed_answer(Q5_TYPED_WRONG_DIR, Q5_QUESTION, ref)
            right = QC.check_typed_answer(Q5_PLAIN + ", away from the centre", Q5_QUESTION, ref)
        self.assertTrue(wrong["partial"]) ; self.assertIs(wrong["correct"], False)
        self.assertIs(right["correct"], True)

    def test_wrong_magnitude_is_just_wrong(self):
        ref = {"parts": {"overall": "qQx/(4 pi eps0 (R^2+x^2)^(3/2)), away from the centre"}, "parts_plain": {"overall": Q5_PLAIN}}
        with patch.object(QC, "chat", side_effect=_no_llm):
            r = QC.check_typed_answer("2*q*Q*x/(4*pi*epsilon_0*(R^2+x^2)^(3/2)), away from the centre", Q5_QUESTION, ref)
        self.assertIs(r["correct"], False)
        self.assertFalse(r.get("partial"))

    def test_split_and_classes(self):
        v, d = D.split_value_direction(Q5_TYPED_WRONG_DIR)
        self.assertEqual(d, "towards the centre")
        self.assertIs(answers_equivalent(v, Q5_PLAIN), True)
        self.assertIs(D.compare_direction("anticlockwise", "clockwise"), False)
        self.assertIs(D.compare_direction("radially outward", "away from O"), True)
        self.assertTrue(D.asks_direction(Q5_QUESTION))
        self.assertFalse(D.asks_direction("Find the potential at the centre."))


class DirectionPhoto(unittest.TestCase):
    REF = {"parts": {"overall": Q5_REF}, "parts_plain": {"overall": Q5_PLAIN}, "confidence": "high",
           "agreement": {"overall": True}, "n_solves": 2, "well_posed": True}

    def _grade(self, final, judge_direction):
        steps = [{"id": "S1", "page": 1, "text": "dF = k q dQ / (R^2+x^2), axial components add"},
                 {"id": "S2", "page": 1, "text": "F = qQx/(4 pi eps0 (R^2+x^2)^(3/2)) towards the centre"}]
        judged = {"parts": {"overall": {"student_answer": final, "status": "match", "direction": judge_direction,
                                        "reason": ""}},
                  "errors": [], "missing_steps": [], "method_correct": True, "addressed_weaknesses": [],
                  "summary": "Nothing to fix.", "correct_approach": ""}
        t = {"has_attempt": True, "legibility": 0.9, "steps": steps, "final_answers": {"overall": final}}
        with patch.object(G, "chat", return_value=judged):
            return G.grade_transcript(Q5_QUESTION, "Physics", "JEE Advanced", t, self.REF, None, [])

    def test_live_q5_photo_is_partially_correct(self):
        r = self._grade(Q5_TYPED_WRONG_DIR, "opposite")
        self.assertEqual(r["verdict"], "partially_correct")
        self.assertEqual(r["comparison"]["overall"]["result"], "partial")

    def test_judge_missing_the_direction_does_not_save_it(self):
        # the judge said 'same' but the boxed answer says 'towards' and the reference is in words: rules win
        ref = dict(self.REF, parts={"overall": "qQx/(4 pi eps0 (R^2+x^2)^(3/2)), away from the centre"})
        steps = [{"id": "S1", "page": 1, "text": "F = ... towards the centre"}]
        judged = {"parts": {"overall": {"status": "match", "direction": "same"}}, "errors": [], "missing_steps": [],
                  "method_correct": True, "summary": "", "correct_approach": ""}
        t = {"has_attempt": True, "legibility": 0.9, "steps": steps, "final_answers": {"overall": Q5_TYPED_WRONG_DIR}}
        with patch.object(G, "chat", return_value=judged):
            r = G.grade_transcript(Q5_QUESTION, "Physics", "JEE Advanced", t, ref, None, [])
        self.assertEqual(r["verdict"], "partially_correct")

    def test_right_direction_stays_correct(self):
        r = self._grade(Q5_PLAIN, "same")
        self.assertEqual(r["verdict"], "correct")

    def test_decide_verdict_partial(self):
        v = G.decide_verdict(has_attempt=True, legibility=0.9, part_status={"overall": "partial"},
                             confirmed_fatal=[], method_correct=True, ref_confidence="high")
        self.assertEqual(v, "partially_correct")


class PhysicsValidity(unittest.TestCase):
    Q2 = ("Two identical conducting spheres of radius R carry charges Q and 2Q. Their centres are 3R apart. "
          "Find the electrostatic force between them.")

    def _run(self, approximations, answer_valid):
        from tests.test_difficulty import make_fake
        scn = {"answer": "Q**2/(18*pi*eps0*R**2)", "dims": [8, 8, 7, 7, 7], "outline": "1. a\n2. b\n3. c"}
        base = make_fake(scn)

        def fake(messages, **kw):
            if "referee checking whether a reference solution" in messages[0]["content"]:
                scn["validity_seen"] = messages[-1]["content"]
                return {"approximations": approximations, "answer_valid": answer_valid,
                        "fix_hint": "say the spheres are far apart (d >> R)"}
            return base(messages, **kw)
        with patch("agents.question_verifier.chat", side_effect=fake), patch("agents.blueprint.chat", side_effect=fake):
            return qv.verify_question(self.Q2, "JEE Advanced", "Physics", []), scn

    def test_live_q2_point_charge_shortcut_is_a_content_flaw(self):
        v, scn = self._run([{"assumption": "conducting spheres 3R apart treated as point charges",
                             "justified": False, "why": "induction redistributes charge", "error_estimate": "~10-20%"}], False)
        self.assertFalse(v["verified"])
        msg = " ".join(v["reasons"]).lower()
        self.assertIn("physically invalid", msg)
        self.assertIn("point charges", msg)
        self.assertIn("REFERENCE SOLUTION", scn["validity_seen"])      # the audit sees the solution, not just the question
        import web.server as S                                         # server withholds it if repair fails
        src = open(S.__file__, encoding="utf-8").read()
        self.assertIn('"physically invalid"', src)

    def test_justified_idealisations_pass(self):
        v, _ = self._run([{"assumption": "ideal wires", "justified": True}], True)
        self.assertFalse(any("physically invalid" in r for r in v["reasons"]))

    def test_switch_off(self):
        os.environ["JEEQGEN_VALIDITY_CHECK"] = "0"
        try:
            v, scn = self._run([{"assumption": "x", "justified": False}], False)
            self.assertNotIn("validity_seen", scn)
        finally:
            os.environ.pop("JEEQGEN_VALIDITY_CHECK", None)


if __name__ == "__main__":
    unittest.main()
