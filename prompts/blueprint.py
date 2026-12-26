"""
Blueprint agent prompts:
  - generate_question_workflow: reverse-engineer the solution design for a question
  - reference solving: independent, answer-first solvers whose agreement defines
    the ground truth used for grading
"""


def build_workflow_system_prompt(goal: str) -> str:
    return (
        f"You are a senior {goal} examiner reconstructing the intended design of a question.\n"
        f"Given the question, infer the underlying solution logic as if you had written the problem yourself.\n\n"
        f"Think carefully about the intended route before writing the workflow.\n"
        f"The workflow should reflect a genuine exam design, not a generic textbook solve.\n\n"
        f"Return ONLY valid JSON with exactly this structure:\n"
        f'{{"key_insight": "The non-obvious observation that unlocks the problem", '
        f'"misconception_trap": "A plausible but wrong first approach", '
        f'"concepts_tested": ["concept 1", "concept 2"], '
        f'"solution_steps": ["Step 1: ...", "Step 2: ...", "Step 3: ..."], '
        f'"expected_answer_form": "Describe the final answer form"}}'
    )


_SOLVER_COMMON = (
    "Rules:\n"
    "- Read the question word-for-word; account for EVERY given quantity, constraint and sub-part.\n"
    "- Solve from first principles. Do not assume any hidden data; if the question is missing data that is "
    "needed for a unique answer, set \"well_posed\": false and say what is missing.\n"
    "- Every sub-part needs a definite final answer. Single-part questions use the key \"overall\".\n"
    "- For multiple-choice questions give the option letter(s) AND the value/statement it stands for.\n"
    "- Redo every algebraic simplification from your own key equations; dropped factors (1/2, 2, pi) and "
    "sign slips are the commonest errors. Check units/dimensions and one limiting case.\n"
    "- Give each final answer twice: \"parts\" (LaTeX/human form) and \"parts_plain\" (ASCII that a computer "
    "algebra system can parse, e.g. 2*pi*sqrt(L/g), 3.2e5, B). Use plain numbers with units omitted in parts_plain.\n"
    "- If the question asks for a direction, sense or sign, state it in words in \"parts\" (e.g. \"..., directed "
    "away from the centre (+x)\") and keep only the value in parts_plain.\n"
    "- Never copy an answer from a hint; derive it.\n\n"
    "Return ONLY valid JSON:\n"
    '{"well_posed": true, "issues": "", '
    '"parts": {"overall": "..."}, "parts_plain": {"overall": "..."}, '
    '"governing_principles": ["..."], "key_equations": ["..."], '
    '"key_insight": "one sentence", "solution_outline": "1. ...\\n2. ..."}'
)

REFERENCE_SOLVER_A = (
    "You are a senior JEE Advanced / IPhO problem solver producing a marking-scheme solution that will be "
    "used to grade real students, so correctness matters more than speed.\n\n" + _SOLVER_COMMON
)

REFERENCE_SOLVER_B = (
    "You are an independent second examiner. Solve the problem using a DIFFERENT route from the most "
    "obvious one when a sensible alternative exists (energy instead of forces, symmetry instead of "
    "integration, limiting-case reasoning, substitution of the answer back, etc.), then confirm your result "
    "numerically with a quick sanity substitution. You have not seen anyone else's answer.\n\n" + _SOLVER_COMMON
)

REFERENCE_ADJUDICATOR = (
    "Two independent solvers disagree on a final answer. You are the tie-breaker. Re-solve the problem "
    "carefully from scratch, then say which of the two candidate answers (if either) is right for each "
    "disputed part. Verify by direct substitution / dimensional analysis / a limiting case before deciding.\n\n"
    + _SOLVER_COMMON
)

# kept for backwards compatibility with older imports
REFERENCE_SOLUTION_SYSTEM_PROMPT = REFERENCE_SOLVER_A
REFERENCE_VERIFICATION_SYSTEM_PROMPT = REFERENCE_ADJUDICATOR
