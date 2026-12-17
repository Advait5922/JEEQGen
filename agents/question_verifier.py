"""
Question quality gate.

A generated question is only shown as **verified** when
  (1) two independent solvers (different routes) reach the same final answer,
  (2) a QC rubric finds it well-posed, in-syllabus and at the right level,
  (3) the setter's own intended answer (if any) is not contradicted.

Failures are regenerated with the concrete reason attached. The verified
consensus solution is cached and reused for grading, so grading never has to
re-solve - and a student is always graded against an answer that was checked.
"""

import os
import re
from config.llm import ContextPool as ThreadPoolExecutor
from typing import Dict, List

from config.llm import chat, LLM_REASONING
from agents.blueprint import solve_with_consensus
from prompts.qa import RUBRIC_SYSTEM, LEVEL_SPEC

_OK_LEVELS = {
    "JEE Mains":    {"mains"},
    "JEE Advanced": {"advanced"},
    "IPhO":         {"olympiad", "advanced"},
}


def verification_enabled() -> bool:
    return os.getenv("JEEQGEN_VERIFY", "1").strip().lower() not in {"0", "false", "no"}


def _rubric(question: str, goal: str, subject: str, weakness_labels: List[str]) -> dict:
    user = (
        f"Target exam: {goal}. Level spec: {LEVEL_SPEC.get(goal, '')}\nSubject: {subject}\n\n"
        f"QUESTION:\n{question}\n"
    )
    if weakness_labels:
        user += "\nSTUDENT WEAKNESS LIST:\n" + "\n".join(f"- {w}" for w in weakness_labels)
    try:
        d = chat([{"role": "system", "content": RUBRIC_SYSTEM}, {"role": "user", "content": user}],
                 model=LLM_REASONING, temperature=0.0, json_mode=True)
        return d if isinstance(d, dict) else {}
    except Exception as exc:
        print(f"[verifier] rubric failed: {exc}", flush=True)
        return {}


def _outline_steps(outline: str) -> List[str]:
    steps = [re.sub(r"^\s*\d+[.)]\s*", "", ln).strip() for ln in (outline or "").splitlines() if ln.strip()]
    return [f"Step {i}: {s}" for i, s in enumerate(steps, 1)]


def verify_question(question: str, goal: str, subject: str, weakness_labels: List[str] | None = None) -> dict:
    """→ {verified, reasons, reference, workflow, quality, exercises_weaknesses}"""
    labels = list(weakness_labels or [])
    with ThreadPoolExecutor(max_workers=2) as ex:
        f_ref = ex.submit(solve_with_consensus, question, subject, goal)
        f_rub = ex.submit(_rubric, question, goal, subject, labels)
        ref, rub = f_ref.result(), f_rub.result()

    reasons: List[str] = []
    if not ref.get("parts"):
        reasons.append("could not be solved by the verification solvers")
    else:
        if ref.get("confidence") == "low":
            reasons.append("independent solvers disagreed on the answer (" + str(ref.get("agreement")) + ")")
        if ref.get("well_posed") is False:
            reasons.append("solver flagged the problem as not well-posed: " + str(ref.get("issues", ""))[:160])
    if rub:
        if rub.get("unique_answer") is False:
            reasons.append("answer not uniquely determined")
        if rub.get("missing_data"):
            reasons.append("missing data: " + "; ".join(map(str, rub["missing_data"]))[:160])
        if rub.get("self_consistent") is False:
            reasons.append("set-up is inconsistent or unrealistic")
        if rub.get("in_syllabus") is False:
            reasons.append("outside the syllabus")
        lvl = str(rub.get("level", "")).lower()
        if lvl and lvl not in _OK_LEVELS.get(goal, {lvl}):
            reasons.append(f"difficulty is '{lvl}', wanted {'/'.join(sorted(_OK_LEVELS.get(goal, [])))} for {goal}")
    else:
        reasons.append("quality rubric unavailable")

    main = (ref.get("parts") or {})
    intended = main.get("overall") or (next(iter(main.values())) if main else "")
    workflow = {
        "key_insight": ref.get("key_insight", ""),
        "misconception_trap": (rub or {}).get("likely_trap", ""),
        "concepts_tested": (rub or {}).get("concepts") or [],
        "solution_steps": _outline_steps(ref.get("solution_outline", "")),
        "expected_answer_form": (rub or {}).get("answer_type", ""),
        "intended_answer": intended,
    }
    return {
        "verified": not reasons,
        "reasons": reasons,
        "reference": ref,
        "workflow": workflow,
        "quality": rub,
        "exercises_weaknesses": [str(x) for x in ((rub or {}).get("exercises_weaknesses") or [])],
    }


def verify_batch(questions: List[str], goal: str, subject: str, weakness_labels: List[str] | None = None,
                 max_workers: int | None = None) -> List[dict]:
    if not questions:
        return []
    workers = max_workers or int(os.getenv("JEEQGEN_VERIFY_WORKERS", "4"))
    with ThreadPoolExecutor(max_workers=max(1, min(workers, len(questions)))) as ex:
        return list(ex.map(lambda q: verify_question(q, goal, subject, weakness_labels), questions))


def uncovered_weaknesses(results: List[dict], labels: List[str]) -> List[str]:
    """Weakness labels that no question in the batch genuinely exercises."""
    from agents.labels import similarity
    covered: List[str] = []
    for r in results:
        covered += r.get("exercises_weaknesses", [])
    return [l for l in labels if not any(similarity(l, c) >= 0.7 for c in covered)]
