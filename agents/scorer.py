"""
Scorer and regenerator agents.

score_questions(questions, goal, subject, topics) → list[float]
  Returns per-question relevance scores (0–10).

regenerate_question(old_question, old_score, goal, subject, topics, chunks, avoid)
  → str (replacement question text)
"""

import json
import re
from typing import List

from config.llm import chat, LLM_REASONING, LLM_GENERATOR, role_model
from prompts.scoring import build_scorer_system_prompt, build_regeneration_system_prompt


def score_questions(
    questions: list,
    goal:      str,
    subject:   str,
    topics:    list,
) -> List[float]:
    """Grade each question's relevance 0–10. Falls back to 8.5 on any error."""
    if not questions:
        return []

    topic_str = ", ".join(topics) if topics else "(general)"
    numbered  = "\n".join(f"{i+1}. {q}" for i, q in enumerate(questions))

    user_msg = (
        f"EXAM GOAL: {goal}\nSUBJECT: {subject}\nTOPICS: {topic_str}\n\n"
        f"QUESTIONS TO GRADE:\n{numbered}"
    )

    try:
        data = chat(
            [{"role": "system", "content": build_scorer_system_prompt()},
             {"role": "user",   "content": user_msg}],
            model=LLM_REASONING, temperature=0.1, json_mode=True,
        )
        items = data.get("scores", []) or []

        score_map = {}
        for item in items:
            try:
                idx = int(item.get("q"))
                sc  = float(item.get("score"))
                score_map[idx] = max(0.0, min(10.0, sc))
            except (TypeError, ValueError):
                continue
        return [round(score_map.get(i + 1, 8.5), 1) for i in range(len(questions))]
    except Exception:
        return [8.5] * len(questions)


def regenerate_question(
    old_question: str,
    old_score:    float,
    goal:         str,
    subject:      str,
    topics:       list,
    chunks:       list,
    avoid:        list | None = None,
    feedback:     str = "",
    target_weaknesses: list | None = None,
) -> str:
    """
    Produce a replacement question that should score >= 9.3/10.
    Uses the same retrieved chunks as the original generation pass.
    """
    topic_str    = ", ".join(topics) if topics else "(general)"
    context      = "\n\n".join(c.get("text", "") for c in (chunks or [])[:8])
    avoid_block  = ""
    if avoid:
        joined      = "\n".join(f"- {a}" for a in avoid if a)
        avoid_block = f"\nAVOID DUPLICATING ANY OF THESE (paraphrases included):\n{joined}\n"

    system_prompt = build_regeneration_system_prompt(goal, subject, old_score)
    fb_block = ""
    if feedback:
        fb_block += f"\nQUALITY-CONTROL FEEDBACK ON THE REJECTED QUESTION (fix these specifically):\n{feedback}\n"
    if target_weaknesses:
        fb_block += ("\nTHE NEW QUESTION MUST ALSO FORCE THE STUDENT TO APPLY THESE SKILLS "
                     "(a correct solution cannot avoid them):\n" + "\n".join(f"- {w}" for w in target_weaknesses) + "\n")
    user_msg = (
        f"EXAM GOAL: {goal}\nSUBJECT: {subject}\nTOPICS: {topic_str}\n"
        f"{avoid_block}{fb_block}\n"
        f"REJECTED QUESTION (score {old_score}/10):\n{old_question}\n\n"
        f"REFERENCE MATERIAL (use as inspiration, do not copy verbatim):\n{context[:6000]}"
    )

    try:
        new_q = chat(
            [{"role": "system", "content": system_prompt},
             {"role": "user",   "content": user_msg}],
            model=role_model("generator"), temperature=0.7,
        )
        # Strip any accidental numbering / fences the model added
        new_q = re.sub(r'^\s*(?:Q\d*[\.\):]|Question\s*\d*[\.\):]|\d+[\.\):])\s*', '', new_q, flags=re.IGNORECASE)
        new_q = re.sub(r'^```(?:latex|markdown)?\s*', '', new_q)
        new_q = re.sub(r'\s*```\s*$', '', new_q)
        # Normalize MathJax delimiters
        new_q = new_q.replace('\\\\(', '\\(').replace('\\\\)', '\\)')
        new_q = new_q.replace('\\\\[', '\\[').replace('\\\\]', '\\]')
        new_q = re.sub(r'\\\[', '$$', new_q)
        new_q = re.sub(r'\\\]', '$$', new_q)
        return new_q.strip() or old_question
    except Exception:
        return old_question
