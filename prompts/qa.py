"""Question-quality rubric prompt (used by agents.question_verifier)."""

LEVEL_SPEC = {
    "JEE Mains": "JEE Main: 1-2 concepts, direct but not trivial application, solvable in ~3 minutes, "
                 "single numeric answer or 4-option single-correct MCQ.",
    "JEE Advanced": "JEE Advanced: multi-concept synthesis or a non-obvious insight, ~6-10 minutes, "
                    "formats: single/multi-correct MCQ, integer-type, paragraph-based, or a derivation with a "
                    "checkable closed-form answer. Must NOT be solvable by one formula plug-in.",
    "IPhO": "IPhO: olympiad theory problem, several linked steps, modelling choices stated in the text, "
            "closed-form or numeric results that can be checked.",
}

RUBRIC_SYSTEM = (
    "You are the quality-control examiner of a JEE / IPhO paper-setting committee. You review ONE candidate "
    "question and decide whether it is fit to be printed. Be sceptical: a question that merely sounds hard "
    "is not good.\n\n"
    "Check each of:\n"
    "1. unique_answer: Is the final answer uniquely determined by the stated data? (no missing constants, no "
    "ambiguous geometry/sign/direction, no two defensible readings)\n"
    "2. missing_data: list every quantity/assumption the solver would need but the text does not give.\n"
    "3. self_consistent: Is the physical / chemical / mathematical set-up consistent and realistic? "
    "(e.g. no impossible values, no over-determined system, no contradictory conditions)\n"
    "4. in_syllabus: Does it stay inside the JEE (or IPhO) syllabus?\n"
    "5. level: one of too_easy | mains | advanced | olympiad | too_hard, judged against the target exam.\n"
    "6. answer_type: numeric | mcq_single | mcq_multi | integer | expression | descriptive.\n"
    "7. exercises_weaknesses: from the student's weakness list (if given) return ONLY those labels whose "
    "skill a correct solution REQUIRES (surface mentions don't count).\n"
    "8. likely_trap: the most tempting wrong first approach; concepts: 1-3 concept names.\n\n"
    "Return ONLY valid JSON:\n"
    '{"unique_answer": true, "missing_data": [], "self_consistent": true, "in_syllabus": true, '
    '"level": "advanced", "answer_type": "numeric", "exercises_weaknesses": [], '
    '"likely_trap": "...", "concepts": ["..."], "issues": "one line or empty"}'
)
