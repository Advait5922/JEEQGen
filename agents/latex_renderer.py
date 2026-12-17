"""
LaTeX renderer agent — ensures MathJax-compatible delimiters in all questions.

latex_renderer(state) → state
"""

import copy
from datetime import datetime

from config.llm import chat, LLM_FAST
from prompts.latex_render import LATEX_RENDER_SYSTEM_PROMPT, build_latex_user_prompt


def latex_renderer(state: dict) -> dict:
    new_state  = copy.deepcopy(state)
    goal       = new_state["goal"]
    debug_info = new_state["debug_info"]

    debug_info.append(f"START: latex_renderer at {datetime.utcnow().isoformat()}Z")

    # For JEE Mains skip the validation step — render original; otherwise use validated.
    if goal == "JEE Mains":
        questions_to_render = new_state.get("questions", "")
    else:
        questions_to_render = new_state.get("validated_questions", "") or new_state.get("questions", "")

    if not questions_to_render:
        debug_info.append("No questions to render.")
        new_state["rendered_questions"] = "No questions available for rendering."
        debug_info.append(f"END: latex_renderer at {datetime.utcnow().isoformat()}Z")
        return new_state

    user_prompt = build_latex_user_prompt(questions_to_render)

    try:
        rendered = chat(
            [{"role": "system", "content": LATEX_RENDER_SYSTEM_PROMPT},
             {"role": "user",   "content": user_prompt}],
            model=LLM_FAST, temperature=0.1,
        )

        # Collapse any double-escaped backslashes that the model may have emitted.
        rendered = rendered.replace('\\\\(', '\\(').replace('\\\\)', '\\)')
        rendered = rendered.replace('\\\\[', '\\[').replace('\\\\]', '\\]')

        new_state["rendered_questions"] = rendered
        debug_info.append("Questions rendered with proper LaTeX formatting.")
        debug_info.append(f"Sample (first 200 chars): {rendered[:200]}")
    except Exception as e:
        debug_info.append(f"Error rendering LaTeX: {str(e)}")
        new_state["rendered_questions"] = questions_to_render

    debug_info.append(f"END: latex_renderer at {datetime.utcnow().isoformat()}Z")
    return new_state
