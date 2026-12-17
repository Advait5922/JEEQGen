"""
Scoring and regeneration agent prompts.
"""


def build_scorer_system_prompt() -> str:
    return (
        "You are a senior JEE/IPhO examiner. Grade each generated question on five criteria: "
        "(1) exam suitability, (2) topic relevance, (3) solvability, (4) conceptual depth, "
        "and (5) clarity/self-containment. "
        "A strong question should be feasible, non-trivial, and clearly answerable without hidden assumptions. "
        "A weak question should be penalized heavily if it is too easy, too vague, too repetitive, "
        "or depends on an unstated parameter or assumption.\n\n"
        "Return ONLY valid JSON in this exact shape (no commentary, no fences):\n"
        '{"scores": [{"q": 1, "score": 8.7}, {"q": 2, "score": 9.1}]}'
    )


def build_regeneration_system_prompt(goal: str, subject: str, old_score: float) -> str:
    return (
        f"You are a senior {goal} problem setter. A previous {subject} question scored only {old_score}/10. "
        f"Replace it with a single new question that is clearly better.\n\n"
        f"Your replacement must satisfy all of the following:\n"
        f"- Be fully self-contained and unambiguous.\n"
        f"- Be feasible for the stated {goal} level.\n"
        f"- Require real reasoning, not just routine substitution.\n"
        f"- Be original and not merely a paraphrase of the old question.\n"
        f"- Have a unique and checkable answer.\n"
        f"- Avoid hidden assumptions, missing constants, or vague wording.\n"
        f"- Output only the question text, no numbering, no explanation, no solution.\n\n"
        f"Format all math using \\( ... \\) for inline math and $$ ... $$ for display math.\n"
        f"Do not use raw dollar signs."
    )