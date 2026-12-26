"""Instant typed-answer check against the verified reference (no photo needed).

When the question asks for a direction (or sense / sign) the value and the direction are graded
separately, so "right magnitude, wrong direction" comes back as partly right instead of a tick.
"""

from typing import Optional

from agents.direction import (
    DIRECTION_JUDGE_SYSTEM, asks_direction, compare_direction, has_direction, split_value_direction,
)
from agents.equivalence import answers_equivalent
from config.llm import chat, LLM_FAST


def _value_equivalent(typed: str, plain: Optional[str], ref_ans: str) -> Optional[bool]:
    res = answers_equivalent(typed, plain or ref_ans)
    if res is None and plain:
        res = answers_equivalent(typed, ref_ans)
    return res


def _ai_equivalent(question: str, ref_ans: str, typed: str) -> Optional[bool]:
    try:
        d = chat([
            {"role": "system", "content": "Decide whether a student's typed answer is equivalent to the reference answer "
             "(same value, allowing equivalent forms, units and reasonable rounding; if the reference states a "
             "direction or sign, the student's must match it too). Return JSON {\"equivalent\": true|false|null} - "
             "null only if you truly cannot tell."},
            {"role": "user", "content": f"QUESTION:\n{question}\n\nREFERENCE: {ref_ans}\nSTUDENT: {typed}"},
        ], model=LLM_FAST, temperature=0.0, json_mode=True)
        v = d.get("equivalent")
        return v if isinstance(v, bool) else None
    except Exception:
        return None


def _ai_direction(question: str, ref_ans: str, typed: str) -> dict:
    try:
        d = chat([
            {"role": "system", "content": DIRECTION_JUDGE_SYSTEM},
            {"role": "user", "content": f"QUESTION:\n{question}\n\nREFERENCE: {ref_ans}\nSTUDENT: {typed}"},
        ], model=LLM_FAST, temperature=0.0, json_mode=True)
        return d if isinstance(d, dict) else {}
    except Exception:
        return {}


def check_typed_answer(typed: str, question: str, reference: dict) -> dict:
    parts = (reference or {}).get("parts") or {}
    if not parts:
        return {"ok": False, "error": "No verified answer is stored for this question yet."}
    if len(parts) > 1:
        return {"ok": False, "error": "This question has several parts - upload a photo of your working to be graded part by part."}
    key, ref_ans = next(iter(parts.items()))
    plain = (reference.get("parts_plain") or {}).get(key)
    base = {"ok": True, "confidence": reference.get("confidence", "unknown"), "reference_answer": ref_ans}

    # ── value + direction questions ──
    if asks_direction(question) and has_direction(ref_ans):
        s_val, s_dir = split_value_direction(typed)
        r_val, r_dir = split_value_direction(ref_ans)
        p_val = split_value_direction(plain)[0] if plain else None
        value = _value_equivalent(s_val, p_val, r_val) if s_val else None
        direction = compare_direction(s_dir, r_dir)
        method = "symbolic"
        if value is None or direction is None:
            method = "ai"
            d = _ai_direction(question, ref_ans, typed)
            if value is None and isinstance(d.get("value"), bool):
                value = d["value"]
            if direction is None:
                direction = {"same": True, "opposite": False, "missing": False}.get(str(d.get("direction")).lower())
        if value is True and direction is True:
            return {**base, "correct": True, "method": method}
        if value is True and direction is False:
            what = "missing" if not s_dir else "wrong"
            return {**base, "correct": False, "partial": True, "method": method,
                    "feedback": f"The value is right but the direction is {what}."}
        if value is True:                       # direction undecidable
            return {**base, "correct": None, "partial": True, "method": method,
                    "feedback": "The value matches, but we couldn't confirm the direction - upload your working to check it."}
        return {**base, "correct": value, "method": method}

    # ── value-only questions ──
    res = _value_equivalent(typed, plain, ref_ans)
    method = "symbolic"
    if res is None:
        method = "ai"
        res = _ai_equivalent(question, ref_ans, typed)
    return {**base, "correct": res, "method": method}
