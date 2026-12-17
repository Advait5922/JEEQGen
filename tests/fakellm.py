"""A scripted stand-in for the model so the whole app can be exercised offline."""
import json, re

def fake_chat_factory(state):
    """state: dict collecting calls; behaviour keyed on the system prompt."""
    def fake(messages, *, model=None, temperature=0.0, json_mode=False, **kw):
        sysm = messages[0]["content"]
        user = messages[-1]["content"]
        state.setdefault("calls", []).append(sysm[:40])
        if "transcription engine" in sysm:
            mode = state.get("transcript", "correct")
            if mode == "correct":
                d = {"has_attempt": True, "legibility": 0.9, "steps": [
                    {"id": "S1", "page": 1, "text": "v^2 = u^2 + 2as"}, {"id": "S2", "page": 1, "text": "v^2 = 0 + 2(4)(8) = 64"},
                    {"id": "S3", "page": 1, "text": "v = 8 m/s"}], "final_answers": {"overall": "8 m/s"}}
            elif mode == "wrong":
                d = {"has_attempt": True, "legibility": 0.9, "steps": [
                    {"id": "S1", "page": 1, "text": "v^2 = u^2 + a s"}, {"id": "S2", "page": 1, "text": "v^2 = 32"},
                    {"id": "S3", "page": 1, "text": "v = 5.7 m/s"}], "final_answers": {"overall": "5.7 m/s"}}
            else:
                d = {"has_attempt": False, "legibility": 0.05, "steps": [], "final_answers": {}}
            return d
        if "rigorous but fair JEE examiner" in sysm:
            if state.get("transcript") == "wrong":
                return {"parts": {"overall": {"student_answer": "5.7 m/s", "status": "differ", "reason": "dropped 2"}},
                        "errors": [{"step_id": "S1", "student_quote": "v^2 = u^2 + a s", "error_type": "formula", "severity": "fatal",
                                    "what_student_did": "used v^2=u^2+as", "what_should_have_been": "v^2=u^2+2as",
                                    "why_wrong": "factor 2 missing", "skill_label": "dropped factor 2 in kinematic equation"}],
                        "missing_steps": [], "method_correct": False, "addressed_weaknesses": [],
                        "summary": "Formula for v^2 is missing the factor 2.", "correct_approach": "Use v^2=u^2+2as."}
            return {"parts": {"overall": {"student_answer": "8 m/s", "status": "match", "reason": "same"}}, "errors": [], "missing_steps": [],
                    "method_correct": True, "addressed_weaknesses": [{"label": "dropped factor 2 in kinematic equation", "evidence_step": "S1", "evidence_quote": "v^2 = u^2 + 2as"}],
                    "summary": "Correct.", "correct_approach": ""}
        if "checking ONE alleged error" in sysm:
            return {"confirmed": True, "correct_value": "v^2=u^2+2as", "reason": "factor 2 is required"}
        if "independent second examiner" in sysm or "senior JEE Advanced / IPhO problem solver" in sysm or "tie-breaker" in sysm:
            return {"well_posed": True, "issues": "", "parts": {"overall": "8 m/s"}, "parts_plain": {"overall": "8"},
                    "governing_principles": ["kinematics"], "key_equations": ["v^2=u^2+2as"], "key_insight": "use v^2=u^2+2as",
                    "solution_outline": "1. v^2=2as\n2. v=8"}
        if "quality-control examiner" in sysm:
            return {"unique_answer": True, "missing_data": [], "self_consistent": True, "in_syllabus": True, "level": state.get("level", "mains"),
                    "answer_type": "numeric", "exercises_weaknesses": state.get("exercises", []), "likely_trap": "use v=at", "concepts": ["kinematics"], "issues": ""}
        if "Decide whether a student's typed answer" in sysm:
            return {"equivalent": None}
        if "Grade each generated question" in sysm:
            return {"scores": [{"q": i + 1, "score": 9.5} for i in range(10)]}
        if "senior JEE examiner reconstructing" in sysm or "reconstructing the intended design" in sysm:
            return {"key_insight": "k", "misconception_trap": "t", "concepts_tested": ["c"], "solution_steps": ["Step 1: x"], "expected_answer_form": "numeric"}
        if json_mode:   # generator
            n = 10 if "JEE Main question setter" in sysm else 5
            return {"questions": [{"text": f"A particle starts from rest and accelerates at {i+2} m/s^2 over 8 m. Find its final speed in m/s ({i}).", "workflow": {}} for i in range(n)]}
        if "LaTeX formatting specialist" in sysm:
            return re.sub(r"^Format the following questions with proper LaTeX notation:\n\n", "", user).split("\n\nRemember:")[0]
        if "chief paper-setter" in sysm:
            return user
        if "problem-solver and tutor" in sysm or "tutor" in sysm:
            return "### Restatement\nSolution.\n\n> Final answer: 8 m/s"
        return "ok"
    return fake
