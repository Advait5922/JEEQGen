"""
Measured difficulty gate.

The old check trusted ONE label from the rubric ("level": advanced). LLM judges are lenient - anything with
Gauss's law and a dielectric "sounds" like JEE Advanced - so textbook derivations slipped through.
This module combines four independent signals:

  1. standard_result   - the rubric says the core is a known textbook result/derivation        (hard reject)
  2. rubric scores     - 5 dimensions scored 0-10 against real JEE Advanced (depth, insight,
                         integration, novelty, trap potential)                                  (min average + min novelty)
  3. quick-solver probe- a deliberately rushed solver ("3 minutes, recall the formula") is run
                         k times; if it matches the verified answer every time, the question is
                         routine unless the rubric rates it clearly above the bar
  4. solution length   - real steps in the verified (consensus) solution outline

Every failure reason starts with "difficulty:" so web.server treats it as a difficulty-band miss: the question is
regenerated with the reason as feedback, and only shown (with the "couldn't fully verify" note) if repair fails.

Environment (all optional):
  JEEQGEN_DIFFICULTY_GATE=1          0 turns the gate off (scores are still reported)
  JEEQGEN_WEAK_SOLVER=<model>        quick-solver model, "provider:model" allowed; default role_model("fast")
  JEEQGEN_WEAK_TRIES=1               quick-solver attempts per question (2 = more reliable, 1 extra call)
  JEEQGEN_WEAK_EFFORT=low            reasoning effort for o-series / gpt-5 quick solvers ("" = model default)
  JEEQGEN_DIFF_MIN_AVG_ADV=6.5       minimum rubric average for JEE Advanced (IPhO uses +0.5)
  JEEQGEN_DIFF_MIN_NOVELTY_ADV=5     minimum novelty for JEE Advanced
  JEEQGEN_DIFF_MIN_STEPS=3           minimum real steps in the verified solution (JEE Advanced / IPhO)
  JEEQGEN_DIFF_MIN_AVG_MAINS=4       minimum rubric average for JEE Main
"""

import os
import re
from typing import Dict, List, Optional

DIMS = ("conceptual_depth", "insight", "integration", "novelty", "trap_potential")
WEIGHTS = {"conceptual_depth": 0.25, "insight": 0.25, "integration": 0.2, "novelty": 0.15, "trap_potential": 0.15}


def _f(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, "").strip() or default)
    except ValueError:
        return default


def gate_enabled() -> bool:
    return os.getenv("JEEQGEN_DIFFICULTY_GATE", "1").strip().lower() not in {"0", "false", "no", "off"}


def thresholds(goal: str) -> dict:
    adv = {"min_avg": _f("JEEQGEN_DIFF_MIN_AVG_ADV", 6.5), "min_novelty": _f("JEEQGEN_DIFF_MIN_NOVELTY_ADV", 5),
           "min_steps": int(_f("JEEQGEN_DIFF_MIN_STEPS", 3)), "weak_blocks_below": 7.5, "reject_standard": True}
    if goal == "JEE Advanced":
        return adv
    if goal == "IPhO":
        return {**adv, "min_avg": adv["min_avg"] + 0.5, "weak_blocks_below": 8.0}
    # JEE Main: only weed out the trivially easy
    return {"min_avg": _f("JEEQGEN_DIFF_MIN_AVG_MAINS", 4), "min_novelty": 0, "min_steps": 0,
            "weak_blocks_below": 0, "reject_standard": False}


# ─────────────────────────────────────────────────────────────────────────────
# Signals
# ─────────────────────────────────────────────────────────────────────────────

def rubric_scores(rub: dict) -> Optional[Dict[str, float]]:
    d = (rub or {}).get("difficulty")
    if not isinstance(d, dict):
        return None
    out = {}
    for k in DIMS:
        try:
            out[k] = max(0.0, min(10.0, float(d.get(k))))
        except (TypeError, ValueError):
            return None
    return out


def standard_result(rub: dict) -> tuple:
    sr = (rub or {}).get("standard_result")
    if isinstance(sr, dict):
        return bool(sr.get("is_standard")), str(sr.get("which") or "").strip()
    if isinstance(sr, bool):
        return sr, ""
    return False, ""


def count_steps(outline: str) -> int:
    """Real steps in a solution outline: numbered/bulleted lines that do something (not 'state the answer')."""
    lines = [re.sub(r"^\s*(?:step\s*)?\d+[.):]\s*|^\s*[-*]\s*", "", ln, flags=re.I).strip()
             for ln in (outline or "").splitlines()]
    trivial = re.compile(r"^(hence|therefore|so|final answer|answer|thus)\b|^$", re.I)
    return sum(1 for ln in lines if len(ln) > 8 and not trivial.match(ln))


def _weak_extra(model: str) -> dict:
    eff = os.getenv("JEEQGEN_WEAK_EFFORT", "low").strip()
    bare = model.split(":", 1)[-1]
    if eff and re.match(r"^(o\d|gpt-5)", bare, re.I) and not model.startswith(("groq:", "gemini:")):
        return {"reasoning_effort": eff}
    return {}


def weak_solve_once(question: str, subject: str, goal: str) -> Optional[dict]:
    """One rushed attempt. Uses agents.blueprint's chat/normaliser so tests can patch a single place."""
    from agents import blueprint as bp
    from config.llm import role_model
    from prompts.qa import WEAK_SOLVER_SYSTEM
    model = os.getenv("JEEQGEN_WEAK_SOLVER", "").strip() or role_model("fast")
    msgs = [{"role": "system", "content": WEAK_SOLVER_SYSTEM},
            {"role": "user", "content": f"Subject: {subject}   Exam: {goal}\n\nQUESTION:\n{question}"}]
    d = None
    for extra in (_weak_extra(model), {}):
        try:
            d = bp.chat(msgs, model=model, temperature=0.2, json_mode=True, stage="Difficulty probe", **extra)
            break
        except Exception as exc:                      # e.g. model rejects reasoning_effort -> retry plain
            print(f"[difficulty] quick solver failed ({'with' if extra else 'without'} effort): {exc}", flush=True)
            if not extra:
                return None
    if not isinstance(d, dict) or not isinstance(d.get("parts"), dict) or not d["parts"]:
        return None
    d["parts"] = {str(k): str(v) for k, v in d["parts"].items() if str(v).strip()}
    pp = d.get("parts_plain") if isinstance(d.get("parts_plain"), dict) else {}
    d["parts_plain"] = {str(k): str(v) for k, v in pp.items() if str(v).strip()}
    return d if d["parts"] else None


def weak_probe(question: str, subject: str, goal: str, ref: dict, tries: Optional[int] = None,
               attempts: Optional[List[Optional[dict]]] = None) -> dict:
    """→ {"tries": n, "solved": m, "available": bool}. A try counts as solved only if EVERY part matches the
    verified reference (blueprint._cmp_parts: symbolic/numeric first, semantic fallback)."""
    from agents import blueprint as bp
    if not (ref and ref.get("parts")):
        return {"tries": 0, "solved": 0, "available": False}
    if attempts is None:
        n = tries if tries is not None else max(1, int(_f("JEEQGEN_WEAK_TRIES", 1)))
        attempts = [weak_solve_once(question, subject, goal) for _ in range(n)]
    got = [a for a in attempts if a]
    solved = 0
    ref_n = {"parts": ref.get("parts") or {}, "parts_plain": ref.get("parts_plain") or {}}
    for a in got:
        try:
            agree = bp._cmp_parts(ref_n, a)
        except Exception:
            continue
        if agree and all(v is True for v in agree.values()):
            solved += 1
    return {"tries": len(got), "solved": solved, "available": bool(got)}


# ─────────────────────────────────────────────────────────────────────────────
# Decision
# ─────────────────────────────────────────────────────────────────────────────

def assess(goal: str, rub: dict, ref: dict, weak: Optional[dict] = None) -> dict:
    """Combine the signals → {score, dims, standard, weak, steps, reasons, gate}."""
    th = thresholds(goal)
    dims = rubric_scores(rub)
    is_std, which = standard_result(rub)
    steps = count_steps((ref or {}).get("solution_outline", ""))
    weak = weak or {"tries": 0, "solved": 0, "available": False}
    weak_all = weak.get("available") and weak.get("tries", 0) > 0 and weak.get("solved") == weak.get("tries")

    avg = round(sum(dims[k] * WEIGHTS[k] for k in DIMS), 2) if dims else None
    score = avg
    if score is not None:                                 # a single number for dashboards / sorting
        score -= 2.5 if is_std else 0
        score -= 1.5 if weak_all else 0
        score -= 1.0 if (th["min_steps"] and 0 < steps < th["min_steps"]) else 0
        score = round(max(0.0, min(10.0, score)), 1)

    reasons: List[str] = []
    if th["reject_standard"] and is_std:
        reasons.append("difficulty: this is a standard textbook result" + (f" ({which})" if which else "") +
                       " - add a twist that changes the method (non-uniform or partial medium, a second chapter, "
                       "a non-standard quantity to find)")
    if dims is not None:
        if avg < th["min_avg"]:
            weakest = sorted(DIMS, key=lambda k: dims[k])[:2]
            low = ", ".join("%s %g" % (k.replace("_", " "), dims[k]) for k in weakest)
            reasons.append(f"difficulty: rated {avg}/10 against real JEE Advanced, needs {th['min_avg']} "
                           f"(weakest: {low})")
        if th["min_novelty"] and dims["novelty"] < th["min_novelty"]:
            reasons.append(f"difficulty: too close to a known problem (novelty {dims['novelty']:g}/10)")
    if th["weak_blocks_below"] and weak_all and (avg is None or avg < th["weak_blocks_below"]):
        reasons.append("difficulty: a rushed solver with no planning reached the verified answer - "
                       "the question needs a non-obvious step")
    if th["min_steps"] and 0 < steps < th["min_steps"]:
        reasons.append(f"difficulty: the verified solution has only {steps} real step(s), needs {th['min_steps']}")

    return {"score": score, "rubric_avg": avg, "dims": dims, "standard": {"is_standard": is_std, "which": which},
            "weak": weak, "steps": steps, "chapters": ((rub or {}).get("difficulty") or {}).get("chapters") or [],
            "why": ((rub or {}).get("difficulty") or {}).get("why", ""),
            "reasons": reasons if gate_enabled() else [], "gate": gate_enabled()}
