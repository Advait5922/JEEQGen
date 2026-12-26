"""Measured difficulty gate (agents/difficulty.py + its use in agents/question_verifier.py), offline."""
import os, sys, unittest
from unittest.mock import patch

os.environ.setdefault("JEEQGEN_ALLOW_NO_KEY", "1")
os.environ.setdefault("JEEQGEN_DISABLE_RAG", "1")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agents import difficulty as diff          # noqa: E402
from agents import question_verifier as qv     # noqa: E402

# The strings web.server uses to WITHHOLD a question as a content flaw; difficulty reasons must avoid them.
FATAL = ("contradictory", "missing data", "not uniquely", "disagreed", "not well-posed", "could not be solved",
         "definite answer", "numerical methods", "inconsistent", "outside the syllabus", "physically invalid")

CAP_Q = ("Two long coaxial conducting cylinders of radii a and b (b > a) have the space between them filled with a "
         "dielectric of constant k. Find the capacitance per unit length in terms of a, b, k and eps0.")
CAP_ANS = "2*pi*eps0*k/log(b/a)"
HARD_Q = "A harder synthetic question used only by this test."
HARD_ANS = "3*sqrt(2)/7"


def make_fake(scn):
    """scn: rubric difficulty dims, standard flag, quick-solver answer, outline, include_difficulty."""
    def fake(messages, *, model=None, temperature=0.0, json_mode=False, **kw):
        sysm = messages[0]["content"]
        scn.setdefault("calls", []).append(sysm[:30])
        ans = scn["answer"]
        if "only 3 minutes" in sysm:                                 # quick solver
            scn["weak_kwargs"] = kw
            w = scn.get("weak_answer", ans)
            return {"well_posed": True, "issues": "", "parts": {"overall": w}, "parts_plain": {"overall": w},
                    "solution_outline": "1. recall formula"}
        if "problem solver" in sysm or "second examiner" in sysm or "tie-breaker" in sysm:
            return {"well_posed": True, "issues": "", "parts": {"overall": ans}, "parts_plain": {"overall": ans},
                    "governing_principles": [], "key_equations": [], "key_insight": "k",
                    "solution_outline": scn.get("outline", "1. a\n2. b")}
        if "quality-control examiner" in sysm:
            r = {"unique_answer": True, "missing_data": [], "self_consistent": True, "in_syllabus": True,
                 "level": scn.get("level", "advanced"), "answer_type": "expression", "exercises_weaknesses": [], "likely_trap": "",
                 "concepts": ["gauss"], "issues": ""}
            if scn.get("include_difficulty", True):
                r["standard_result"] = {"is_standard": scn.get("standard", False), "which": scn.get("which", "")}
                r["difficulty"] = dict(zip(diff.DIMS, scn["dims"]), chapters=["electrostatics"], why="w")
            return r
        if "audit ONE exam question" in sysm:
            return {"checks": [], "contradiction": False, "needs_numerical_methods": False, "explanation": ""}
        if "FINAL answers agree" in sysm:                         # honest semantic stub: exact text match
            u = messages[-1]["content"]
            a1, _, a2 = u.partition("ANSWER 2:")
            norm = lambda t: t.replace("ANSWER 1:", "").replace(" ", "").strip()
            return {"same": norm(a1) == norm(a2), "differences": ""}
        return {}
    return fake


def run(scn, question=CAP_Q, goal="JEE Advanced"):
    fake = make_fake(scn)
    with patch("agents.question_verifier.chat", side_effect=fake), patch("agents.blueprint.chat", side_effect=fake):
        return qv.verify_question(question, goal, "Physics", [])


class DifficultyGate(unittest.TestCase):
    def setUp(self):
        for k in ("JEEQGEN_DIFFICULTY_GATE", "JEEQGEN_WEAK_TRIES", "JEEQGEN_WEAK_SOLVER"):
            os.environ.pop(k, None)

    def test_textbook_capacitor_is_rejected_for_difficulty_not_withheld(self):
        # Mirrors the ChatGPT review of Q1: standard derivation, rubric ~4-5/10, any student recalls the formula.
        r = run({"answer": CAP_ANS, "dims": [5, 4, 5, 3, 5], "standard": True,
                 "which": "capacitance of a cylindrical capacitor", "outline": "1. Gauss law\n2. integrate E\n3. C=lambda/V"})
        self.assertFalse(r["verified"])
        d = r["difficulty"]
        self.assertTrue(d["standard"]["is_standard"])
        self.assertEqual(d["weak"], {"tries": 1, "solved": 1, "available": True})
        txt = " ".join(r["reasons"]).lower()
        self.assertIn("standard textbook result", txt)
        self.assertIn("rushed solver", txt)
        self.assertIn("rated", txt)
        self.assertLess(d["score"], 3)
        for reason in r["reasons"]:                 # difficulty misses must never be withheld as content flaws
            self.assertTrue(reason.startswith("difficulty"), reason)
            self.assertFalse(any(f in reason.lower() for f in FATAL), reason)

    def test_hard_question_passes(self):
        r = run({"answer": HARD_ANS, "weak_answer": "1/2", "dims": [8, 8, 7, 7, 8],
                 "outline": "1. symmetry\n2. polarisation charge\n3. energy balance\n4. limit check\n5. combine"},
                question=HARD_Q)
        self.assertTrue(r["verified"], r["reasons"])
        self.assertEqual(r["difficulty"]["weak"]["solved"], 0)
        self.assertGreaterEqual(r["difficulty"]["score"], 7)

    def test_quick_solver_alone_does_not_block_a_highly_rated_question(self):
        r = run({"answer": HARD_ANS, "dims": [9, 8, 8, 8, 8], "outline": "1. a1111\n2. b2222\n3. c3333\n4. d4444"},
                question=HARD_Q)
        self.assertTrue(r["verified"], r["reasons"])
        self.assertEqual(r["difficulty"]["weak"]["solved"], 1)

    def test_old_style_rubric_without_scores_adds_no_difficulty_reasons(self):
        r = run({"answer": HARD_ANS, "weak_answer": "1/2", "dims": [0] * 5, "include_difficulty": False,
                 "outline": "1. a1111\n2. b2222\n3. c3333"}, question=HARD_Q)
        self.assertFalse([x for x in r["reasons"] if x.startswith("difficulty")], r["reasons"])
        self.assertIsNone(r["difficulty"]["score"])

    def test_jee_main_is_lenient_and_skips_the_probe(self):
        scn = {"answer": CAP_ANS, "dims": [6, 5, 5, 4, 6], "standard": True, "level": "mains"}
        r = run(scn, goal="JEE Mains")
        self.assertFalse([x for x in r["reasons"] if x.startswith("difficulty")], r["reasons"])
        self.assertFalse(any("only 3 minutes" in c for c in scn["calls"]))
        self.assertFalse(r["difficulty"]["weak"]["available"])

    def test_gate_off_reports_but_does_not_reject(self):
        os.environ["JEEQGEN_DIFFICULTY_GATE"] = "0"
        r = run({"answer": CAP_ANS, "dims": [5, 4, 5, 3, 5], "standard": True})
        self.assertTrue(r["verified"], r["reasons"])
        self.assertIsNotNone(r["difficulty"]["score"])

    def test_two_tries_both_must_match(self):
        os.environ["JEEQGEN_WEAK_TRIES"] = "2"
        r = run({"answer": CAP_ANS, "dims": [7, 7, 7, 7, 7], "outline": "1. a1111\n2. b2222\n3. c3333"})
        self.assertEqual(r["difficulty"]["weak"]["tries"], 2)

    def test_reasoning_effort_only_for_reasoning_models(self):
        self.assertEqual(diff._weak_extra("gpt-5.4-mini"), {"reasoning_effort": "low"})
        self.assertEqual(diff._weak_extra("openai:o4-mini"), {"reasoning_effort": "low"})
        self.assertEqual(diff._weak_extra("groq:openai/gpt-oss-20b"), {})
        self.assertEqual(diff._weak_extra("gpt-4.1-mini"), {})

    def test_count_steps(self):
        self.assertEqual(diff.count_steps("1. Apply Gauss's law\n2. Integrate E from a to b\n3. Hence C = 2pi..."), 2)
        self.assertEqual(diff.count_steps("Step 1: Polarisation charge on the shell\nStep 2: Energy stored in field\n"
                                          "- Force from dU/dx at constant charge\nFinal answer: 3 N"), 3)
        self.assertEqual(diff.count_steps(""), 0)


if __name__ == "__main__":
    unittest.main()
