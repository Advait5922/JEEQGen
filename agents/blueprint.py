"""
Blueprint agents.

generate_question_workflow(question_text, goal, subject, topics) → dict
  Reverse-engineers the solution design (key insight, trap, steps).

generate_reference_solution(question, subject, goal, solution_workflow) → dict
  Ground truth for grading. Two independent solves (different routes) are
  compared with a deterministic equivalence checker; disagreement triggers a
  tie-break solve. The result carries an honest ``confidence`` so the grader
  never punishes a student on the strength of a doubtful reference.
"""

import os

from config.llm import ContextPool as ThreadPoolExecutor
from typing import Dict, List, Optional

from config.llm import chat, LLM_REASONING, role_model
from agents.direction import compare_direction, has_direction
from agents.equivalence import answers_equivalent
from prompts.blueprint import (
    build_workflow_system_prompt,
    REFERENCE_SOLVER_A,
    REFERENCE_SOLVER_B,
    REFERENCE_ADJUDICATOR,
)

_EMPTY_REF = {
    "parts": {}, "parts_plain": {}, "governing_principles": [], "key_equations": [],
    "key_insight": "", "solution_outline": "", "confidence": "none",
    "agreement": {}, "n_solves": 0, "well_posed": True, "issues": "",
}


def generate_question_workflow(question_text: str, goal: str, subject: str, topics: list) -> dict:
    """Hidden solution workflow for a question; {} on any error."""
    try:
        return chat(
            [
                {"role": "system", "content": build_workflow_system_prompt(goal)},
                {"role": "user", "content": f"QUESTION:\n{question_text}"},
            ],
            model=LLM_REASONING, temperature=0.2, json_mode=True,
        ) or {}
    except Exception:
        return {}


# ─────────────────────────────────────────────────────────────────────────────
# Independent solves
# ─────────────────────────────────────────────────────────────────────────────

def _solve_once(question: str, subject: str, goal: str, system: str,
                temperature: float, answer_form: str = "", model: str = "") -> Optional[dict]:
    user = f"Subject: {subject}   Exam: {goal}\n\nQUESTION:\n{question}"
    if answer_form:
        user += f"\n\n(Expected answer form, shape only: {answer_form})"
    try:
        d = chat(
            [{"role": "system", "content": system}, {"role": "user", "content": user}],
            model=model or LLM_REASONING, temperature=temperature, json_mode=True,
        )
    except Exception as exc:
        print(f"[blueprint] solve failed: {exc}", flush=True)
        return None
    if not isinstance(d, dict) or not isinstance(d.get("parts"), dict) or not d["parts"]:
        return None
    d["parts"] = {str(k): str(v) for k, v in d["parts"].items() if str(v).strip()}
    pp = d.get("parts_plain") if isinstance(d.get("parts_plain"), dict) else {}
    d["parts_plain"] = {str(k): str(v) for k, v in pp.items() if str(v).strip()}
    d.setdefault("governing_principles", [])
    d.setdefault("key_equations", [])
    d.setdefault("key_insight", "")
    d.setdefault("solution_outline", "")
    d.setdefault("well_posed", True)
    d.setdefault("issues", "")
    return d


_SAME_SYSTEM = (
    "Two examiners solved the same exam question independently. Decide whether their FINAL answers agree, "
    "part by part, allowing for equivalent forms (simplified vs unsimplified, exact vs correctly rounded decimal, "
    "different but equal expressions, same option letters). Ignore wording and working; judge only the results. "
    'Return ONLY JSON: {"same": true, "differences": "empty, or which part differs and how"}'
)


def _semantic_same(x: str, y: str) -> Optional[bool]:
    """Fallback when the deterministic checker can't parse (multi-part, descriptive or option answers)."""
    try:
        d = chat([{"role": "system", "content": _SAME_SYSTEM},
                  {"role": "user", "content": f"ANSWER 1:\n{x}\n\nANSWER 2:\n{y}"}],
                 model=role_model("auditor"), temperature=0.0, json_mode=True, stage="Answer key agreement")
        v = d.get("same") if isinstance(d, dict) else None
        return v if isinstance(v, bool) else None
    except Exception:
        return None


def _cmp_parts(a: dict, b: dict) -> Dict[str, Optional[bool]]:
    """Per-part equivalence of two solves (prefers machine-parsable forms)."""
    out: Dict[str, Optional[bool]] = {}
    for k in sorted(set(a["parts"]) | set(b["parts"])):
        if k not in a["parts"] or k not in b["parts"]:
            out[k] = False
            continue
        r = answers_equivalent(a["parts_plain"].get(k) or a["parts"][k],
                               b["parts_plain"].get(k) or b["parts"][k])
        if r is None:                       # try the human/LaTeX forms as a second chance
            r = answers_equivalent(a["parts"][k], b["parts"][k])
        xa, xb = str(a["parts"][k]), str(b["parts"][k])
        compound = any(len(t) > 40 or "\n" in t or ";" in t or "(b)" in t for t in (xa, xb))
        if r is None or (r is False and compound):   # descriptive / multi-part / option answers: semantic check
            r = _semantic_same(xa, xb)
        if r is True and has_direction(xa) and has_direction(xb) and compare_direction(xa, xb) is False:
            r = False                       # same magnitude, opposite directions: the solvers disagree
        out[k] = r
    return out


def _confidence(agree: Dict[str, Optional[bool]]) -> str:
    vals = list(agree.values())
    if not vals:
        return "low"
    if all(v is True for v in vals):
        return "high"
    if any(v is False for v in vals):
        return "low"
    return "medium"       # some parts agree, the rest could not be machine-checked


def solve_with_consensus(question: str, subject: str, goal: str,
                         answer_form: str = "", setter_answer: str = "") -> dict:
    """Run solver A and B in parallel, tie-break if they disagree."""
    with ThreadPoolExecutor(max_workers=2) as ex:
        fa = ex.submit(_solve_once, question, subject, goal, REFERENCE_SOLVER_A, 0.0, answer_form)
        fb = ex.submit(_solve_once, question, subject, goal, REFERENCE_SOLVER_B, 0.3, answer_form,
                       os.getenv("LLM_SOLVER_B", "").strip())
        a, b = fa.result(), fb.result()

    solves: List[dict] = [s for s in (a, b) if s]
    if not solves:
        return dict(_EMPTY_REF)
    if len(solves) == 1:
        ref = solves[0]
        ref.update(confidence="low", agreement={}, n_solves=1)
        return ref

    agree = _cmp_parts(a, b)
    conf = _confidence(agree)
    chosen = a
    n = 2

    if conf == "low":                                      # disagreement → tie-break
        c = _solve_once(question, subject, goal, REFERENCE_ADJUDICATOR, 0.0, answer_form)
        n = 3
        if c:
            ca, cb = _cmp_parts(c, a), _cmp_parts(c, b)
            a_ok = all(v is True for v in ca.values()) and bool(ca)
            b_ok = all(v is True for v in cb.values()) and bool(cb)
            if a_ok and not b_ok:
                chosen, agree, conf = a, ca, "medium"
            elif b_ok and not a_ok:
                chosen, agree, conf = b, cb, "medium"
            elif a_ok and b_ok:
                chosen, agree, conf = a, ca, "medium"
            else:
                # three different answers: keep the adjudicated one but flag it
                chosen, agree, conf = c, {k: None for k in c["parts"]}, "low"

    ref = dict(chosen)
    ref["well_posed"] = bool(a.get("well_posed", True) and b.get("well_posed", True))
    issues = " ".join(x for x in (a.get("issues"), b.get("issues")) if x)
    ref["issues"] = issues
    ref["confidence"] = conf
    ref["agreement"] = {k: v for k, v in agree.items()}
    ref["n_solves"] = n

    if setter_answer and ref["parts"]:
        main = ref["parts_plain"].get("overall") or ref["parts"].get("overall") or next(iter(ref["parts"].values()))
        sa = answers_equivalent(setter_answer, main)
        ref["setter_agrees"] = sa
        if sa is False and conf == "high":
            ref["confidence"] = "medium"
    return ref


def generate_reference_solution(question: str, subject: str, goal: str,
                                solution_workflow: dict | None = None) -> dict:
    """Authoritative marking scheme. Cache the result in the DB (see server)."""
    wf = solution_workflow if isinstance(solution_workflow, dict) else {}
    ref = solve_with_consensus(
        question, subject, goal,
        answer_form=str(wf.get("expected_answer_form") or ""),
        setter_answer=str(wf.get("intended_answer") or ""),
    )
    for k, v in _EMPTY_REF.items():
        ref.setdefault(k, v)
    return ref
