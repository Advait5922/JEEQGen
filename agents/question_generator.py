"""
Question-generator agent.

generate_questions(state) → state
  Calls the LLM with the goal-specific system prompt + retrieved context
  to produce 5 (IPhO/JEE Advanced) or 10 (JEE Mains) original questions,
  each paired with a hidden solution workflow.
"""

import copy
import json
import re
from datetime import datetime
from typing import List, Dict

from config.llm import chat, LLM_REASONING, LLM_GENERATOR, role_model
from prompts.generation import build_generation_prompt


def generate_questions(state: dict) -> dict:
    new_state             = copy.deepcopy(state)
    goal                  = new_state["goal"]
    subject               = new_state["subject"]
    chemistry_subsubject  = new_state.get("chemistry_subsubject", "")
    topics                = new_state["topics"]
    chunks                = new_state["chunks"]
    debug_info            = new_state["debug_info"]

    debug_info.append(f"START: generate_questions at {datetime.utcnow().isoformat()}Z")

    if not chunks:
        debug_info.append("No retrieved chunks - generating from the standard syllabus (no RAG context).")

    context   = "\n\n".join(chunk["text"] for chunk in chunks) if chunks else ""
    topic_str = ", ".join(topics)
    debug_info.append(f"Generating questions for goal={goal}, subject={subject}, topics={topic_str}")

    system_prompt = build_generation_prompt(goal, topic_str, context, subject)

    # Build user message — inject seen questions + weakness targets
    seen = new_state.get("seen_questions", [])
    user_msg = f"Generate questions for {subject} on topics: {topic_str}."
    if seen:
        seen_block = "\n".join(f"- {q}" for q in seen)
        user_msg += (
            f"\n\nIMPORTANT — The following questions have ALREADY been generated for this user. "
            f"Do NOT repeat or closely paraphrase any of them. Generate completely NEW and DIFFERENT questions.\n"
            f"Previously seen questions:\n{seen_block}"
        )

    weaknesses       = new_state.get("weaknesses", [])
    weakness_targets = new_state.get("weakness_targets", []) or []

    if weakness_targets:
        lines = []
        for i, w in enumerate(weakness_targets, 1):
            label = w.get("label", "").strip()
            if not label:
                continue
            count     = w.get("count", 1)
            last_seen = w.get("last_seen", "") or "recent"
            srcs      = w.get("source_questions") or []
            src_excerpt = ""
            if srcs:
                first_src = srcs[0]
                if len(first_src) > 180:
                    first_src = first_src[:177] + "..."
                src_excerpt = f' (e.g. previously failed on: "{first_src}")'
            lines.append(
                f"  {i}. {label} — flagged on {count} prior attempt(s), "
                f"last seen {last_seen}{src_excerpt}"
            )
        wk_profile = "\n".join(lines)
        user_msg += (
            "\n\n────────────────────────────────────────\n"
            "USER WEAKNESS PROFILE (HIGHEST PRIORITY)\n"
            "────────────────────────────────────────\n"
            "Based on this user's prior solution attempts, the following are their "
            "currently UNRESOLVED conceptual / procedural weaknesses, ranked by "
            "frequency × recency:\n"
            f"{wk_profile}\n\n"
            "TARGETING RULES (NON-NEGOTIABLE):\n"
            "1. EVERY weakness above MUST be directly targeted by AT LEAST ONE "
            "   distinct question in this batch. None may be skipped.\n"
            "2. A question 'targets' a weakness only if a correct solution to "
            "   that question REQUIRES the user to apply the very concept / "
            "   technique they previously failed. Surface mentions do not count.\n"
            "3. Do NOT trivially reuse the user's prior question — generate a "
            "   NEW problem in a different surface form that still forces the "
            "   same underlying skill.\n"
            "4. If there are more questions than weaknesses, the extras should "
            "   be solid topic-coverage questions (do NOT pad with duplicates "
            "   of the same weakness).\n"
            "5. The targeting must be substantive: difficulty must match the "
            "   user's stated goal (JEE Main / Advanced level as applicable).\n"
        )
    elif weaknesses:
        wk_block = "\n".join(f"- {w}" for w in weaknesses)
        user_msg += (
            f"\n\nUSER WEAKNESS PROFILE — based on prior solution attempts, this user struggles with the following. "
            f"Each generated question MUST be designed to assess and target at least one of these weaknesses:\n{wk_block}"
        )

    try:
        try:
            data = chat(
                [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_msg}],
                model=role_model("generator"), temperature=0.7, json_mode=True,
            )
            raw = None
        except ValueError as exc:                     # model ignored JSON mode: fall back to plain text parse
            raw = str(exc)
            data = None
        workflows: List[Dict] = []
        try:
            if data is None:
                raise ValueError("model did not return JSON")
            q_items = data.get("questions") or []
            question_texts: List[str] = []
            for i, item in enumerate(q_items, 1):
                text = (item.get("text") or "").strip()
                if text:
                    question_texts.append(f"{i}. {text}")
                    workflows.append({"question_index": i - 1, "workflow": item.get("workflow") or {}})
            if not question_texts:
                raise ValueError("No question items found in JSON")
            new_state["questions"]          = "\n\n".join(question_texts)
            new_state["question_workflows"] = workflows
            debug_info.append(f"Parsed {len(question_texts)} questions with workflows.")
        except Exception as parse_err:
            debug_info.append(f"JSON parse failed ({parse_err}).")
            new_state["questions"]          = f"Error generating questions: {parse_err}"
            new_state["question_workflows"] = []

        debug_info.append("Questions generated successfully.")

    except Exception as e:
        debug_info.append(f"Error generating questions: {str(e)}")
        new_state["questions"]          = f"Error generating questions: {str(e)}"
        new_state["question_workflows"] = []

    debug_info.append(f"END: generate_questions at {datetime.utcnow().isoformat()}Z")
    return new_state
