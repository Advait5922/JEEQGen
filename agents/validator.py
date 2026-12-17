"""
Validation agent — upgrades draft questions to exam-ready standard.

validate_questions(state) → state
"""

import copy
from datetime import datetime

from config.llm import chat, LLM_REASONING, LLM_GENERATOR, role_model
from prompts.validation import build_validation_prompt


def validate_questions(state: dict) -> dict:
    new_state            = copy.deepcopy(state)
    questions            = new_state["questions"]
    subject              = new_state["subject"]
    chunks               = new_state["chunks"]
    debug_info           = new_state["debug_info"]

    debug_info.append(f"START: validate_questions at {datetime.utcnow().isoformat()}Z")

    if not questions:
        debug_info.append("No questions provided to validate.")
        new_state["validated_questions"] = "No questions generated."
        debug_info.append(f"END: validate_questions at {datetime.utcnow().isoformat()}Z")
        return new_state

    context = "\n\n".join(chunk["text"] for chunk in chunks)
    system_prompt = build_validation_prompt(questions, context, subject)

    try:
        new_state["validated_questions"] = chat(
            [{"role": "system", "content": system_prompt},
             {"role": "user",   "content": "Validate and modify the questions as needed."}],
            model=role_model("generator"), temperature=0.3,
        )
        debug_info.append("Questions validated successfully.")
    except Exception as e:
        debug_info.append(f"Error validating questions: {str(e)}")
        new_state["validated_questions"] = f"Error validating questions: {str(e)}"

    debug_info.append(f"END: validate_questions at {datetime.utcnow().isoformat()}Z")
    return new_state
