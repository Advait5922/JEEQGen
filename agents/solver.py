"""
Solver agent — pedagogical solution generator.

solve_question(question, subject, goal, prior_attempt=None) → str
  Cold-start: outlines candidate approaches and delivers a full derivation.
  Diagnostic: reconstructs the student's attempt, pinpoints the error,
              then presents the corrective solution.
"""

import os
import re

from config.llm import chat, LLM_REASONING
from prompts.solving import COLD_START_PROMPT, DIAGNOSTIC_PROMPT


def solve_question(
    question:      str,
    subject:       str,
    goal:          str,
    prior_attempt: dict | None = None,
    reference:     dict | None = None,
) -> str:
    """
    Two modes:
      prior_attempt is None  → cold-start (student hasn't attempted yet)
      prior_attempt is dict  → diagnostic (grader output from analyze_solution_image)
    """
    solver_model = os.getenv("SOLVER_MODEL", "").strip() or LLM_REASONING

    if prior_attempt is None:
        # ── Cold-start ──────────────────────────────────────────────────────
        system_prompt = COLD_START_PROMPT
        user_msg = (
            f"Subject: {subject}\n"
            f"Exam: {goal}\n\n"
            f"QUESTION:\n{question}\n\n"
            "The student has NOT attempted this problem yet. Use COLD-START mode."
        )

    else:
        # ── Diagnostic ──────────────────────────────────────────────────────
        verdict        = prior_attempt.get("verdict", "incorrect")
        summary        = prior_attempt.get("summary", "")
        wrong_steps    = prior_attempt.get("wrong_steps", []) or []
        missing_steps  = prior_attempt.get("missing_steps", []) or []
        correct_approach = prior_attempt.get("correct_approach", "")
        weaknesses     = prior_attempt.get("weaknesses", []) or []

        attempt_lines = [f"VERDICT: {verdict}", f"SUMMARY: {summary}"]
        if wrong_steps:
            attempt_lines.append("WRONG STEPS:")
            for ws in wrong_steps:
                if isinstance(ws, dict):
                    attempt_lines.append(
                        f"  • {ws.get('step','?')}: did=\"{ws.get('what_user_did','')}\" "
                        f"should=\"{ws.get('what_should_have_been','')}\" "
                        f"type={ws.get('error_type','')}"
                    )
                else:
                    attempt_lines.append(f"  • {ws}")
        if missing_steps:
            attempt_lines.append("MISSING STEPS:")
            for ms in missing_steps:
                attempt_lines.append(f"  • {ms}")
        if weaknesses:
            attempt_lines.append("WEAKNESS LABELS: " + ", ".join(map(str, weaknesses)))
        if correct_approach:
            attempt_lines.append(f"GRADER'S OUTLINE OF CORRECT APPROACH:\n{correct_approach}")
        attempt_digest = "\n".join(attempt_lines)

        system_prompt = DIAGNOSTIC_PROMPT
        user_msg = (
            f"Subject: {subject}\n"
            f"Exam: {goal}\n\n"
            f"QUESTION:\n{question}\n\n"
            f"STUDENT'S PRIOR-ATTEMPT DIGEST (from the vision grader):\n"
            f"{attempt_digest}\n\n"
            "Use DIAGNOSTIC mode. First reproduce the student's approach, "
            "then falsify the wrong step, then give the corrective solution."
        )

    ref_parts = (reference or {}).get("parts") or {}
    if ref_parts and (reference or {}).get("confidence") in {"high", "medium"}:
        user_msg += (
            "\n\nVERIFIED REFERENCE (two independent examiners agree - your final answer MUST match it; if your own "
            "derivation disagrees, re-check your algebra before writing):\n"
            + "\n".join(f"  {('Overall' if k == 'overall' else 'Part (' + k + ')')}: {v}" for k, v in ref_parts.items())
            + (f"\n  Key equations: {', '.join(reference.get('key_equations') or [])}" if reference.get("key_equations") else "")
            + (f"\n  Outline:\n{reference.get('solution_outline')}" if reference.get("solution_outline") else "")
        )
    msgs = [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_msg}]
    try:
        return chat(msgs, model=solver_model, temperature=0.2)
    except Exception as e:
        if solver_model.lower() != LLM_REASONING.lower():
            try:
                return chat(msgs, model=LLM_REASONING, temperature=0.2)
            except Exception as e2:
                return f"Error generating solution: {e2}"
        return f"Error generating solution: {e}"
