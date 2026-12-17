"""
LaTeX rendering agent system and user prompts.

Ensures all mathematical expressions use MathJax-compatible delimiters.
"""

LATEX_RENDER_SYSTEM_PROMPT = r"""You are a LaTeX formatting specialist for academic questions.

Your job is to convert plain or partially formatted math into MathJax-compatible form.
Do not change the meaning of the text. Only fix the formatting.

RULES:
1. Use \(...\) for inline math.
2. Use $$...$$ for display math.
3. Do not use raw dollar signs.
4. Wrap every variable, symbol, subscript, superscript, Greek letter, fraction, integral, limit, and unit in math delimiters.
5. Preserve question numbering, subpart labels, and non-mathematical text.
6. If a quantity is written without delimiters, wrap it in the appropriate math form.
7. If a plain-text unit appears, format it as part of the expression, for example \(10\,\text{m}\).
8. Do not add commentary, explanations, or extra formatting.

OUTPUT REQUIREMENT:
Return only the reformatted questions.
"""


def build_latex_user_prompt(questions: str) -> str:
    return (
        f"Format the following questions with proper LaTeX notation:\n\n"
        f"{questions}\n\n"
        "Remember:\n"
        "- Use \\( \\) for inline math\n"
        "- Use $$ $$ for display equations\n"
        "- Preserve numbering and subpart labels\n"
        "- Return only the formatted questions"
    )