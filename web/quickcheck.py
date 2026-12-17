"""Instant typed-answer check against the verified reference (no photo needed)."""

from typing import Optional

from agents.equivalence import answers_equivalent
from config.llm import chat, LLM_FAST


def check_typed_answer(typed: str, question: str, reference: dict) -> dict:
    parts = (reference or {}).get("parts") or {}
    if not parts:
        return {"ok": False, "error": "No verified answer is stored for this question yet."}
    if len(parts) > 1:
        return {"ok": False, "error": "This question has several parts - upload a photo of your working to be graded part by part."}
    key, ref_ans = next(iter(parts.items()))
    plain = (reference.get("parts_plain") or {}).get(key)
    res: Optional[bool] = answers_equivalent(typed, plain or ref_ans)
    if res is None:
        res = answers_equivalent(typed, ref_ans)
    method = "symbolic"
    if res is None:
        method = "ai"
        try:
            d = chat([
                {"role": "system", "content": "Decide whether a student's typed answer is equivalent to the reference answer "
                 "(same value, allowing equivalent forms, units and reasonable rounding). Return JSON {\"equivalent\": true|false|null} - "
                 "null only if you truly cannot tell."},
                {"role": "user", "content": f"QUESTION:\n{question}\n\nREFERENCE: {ref_ans}\nSTUDENT: {typed}"},
            ], model=LLM_FAST, temperature=0.0, json_mode=True)
            res = d.get("equivalent")
        except Exception:
            res = None
    return {"ok": True, "correct": res, "method": method,
            "confidence": reference.get("confidence", "unknown"), "reference_answer": ref_ans}
