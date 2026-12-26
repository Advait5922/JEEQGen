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
    "8. likely_trap: the most tempting wrong first approach; concepts: 1-3 concept names.\n"
    "9. standard_result: is the question (or its core, after stripping the story) a STANDARD TEXTBOOK result or "
    "derivation that students learn by heart? Examples: capacitance of a parallel-plate / cylindrical / spherical "
    "capacitor (with or without a uniform dielectric), field of a charged sphere/shell/line/sheet, moment of inertia "
    "of a standard body, time period of a simple/physical pendulum or spring-block, escape velocity, range of a "
    "projectile, Kirchhoff on a textbook ladder, integral of x sin x / (1+cos^2 x) on [0, pi], standard limits, "
    "rate-law half-life, pH of a simple buffer. A changed letter or a numeric value does NOT make it new; an added "
    "twist that changes the METHOD (non-uniform dielectric, partial filling, a second chapter, a non-standard "
    "asked quantity) does.\n"
    "10. difficulty: score 0-10 each, judged against REAL JEE Advanced papers, where 5 = typical coaching-module "
    "exercise, 7 = typical real JEE Advanced question, 9 = hardest real JEE Advanced question. Be harsh; a question "
    "that only looks complicated is not hard.\n"
    "   conceptual_depth (understanding needed beyond recall), insight (a non-obvious step a strong student must "
    "find), integration (how many distinct concepts/chapters must combine), novelty (how far from a known textbook "
    "or coaching problem; a standard result scores <= 3), trap_potential (how well it separates students who hold a "
    "common misconception).\n"
    "   chapters: the syllabus chapters a full solution needs.\n\n"
    "Return ONLY valid JSON:\n"
    '{"unique_answer": true, "missing_data": [], "self_consistent": true, "in_syllabus": true, '
    '"level": "advanced", "answer_type": "numeric", "exercises_weaknesses": [], '
    '"likely_trap": "...", "concepts": ["..."], "issues": "one line or empty", '
    '"standard_result": {"is_standard": false, "which": ""}, '
    '"difficulty": {"conceptual_depth": 7, "insight": 7, "integration": 6, "novelty": 6, "trap_potential": 7, '
    '"chapters": ["..."], "why": "one sentence"}}'
)


# A deliberately quick solver: if it gets the verified answer with no planning, the question is too routine for
# JEE Advanced. Same JSON shape as the reference solvers so answers can be compared with agents.blueprint.
WEAK_SOLVER_SYSTEM = (
    "You are a well-prepared JEE aspirant with only 3 minutes for this question. Recognise the standard method, "
    "recall the formula you know, and write the final answer. Do NOT check limiting cases, do NOT try alternative "
    "routes, keep the working to at most 5 short lines. If you cannot see a quick method, give your best guess.\n\n"
    "Return ONLY valid JSON:\n"
    '{"well_posed": true, "issues": "", "parts": {"overall": "..."}, "parts_plain": {"overall": "..."}, '
    '"governing_principles": [], "key_equations": [], "key_insight": "", "solution_outline": "1. ..."}\n'
    "Single-part questions use the key \"overall\"; for multiple choice give the option letter(s); "
    "parts_plain is ASCII a computer algebra system can parse (e.g. 2*pi*eps0*k/log(b/a))."
)


CONSISTENCY_SYSTEM = (
    "You audit ONE exam question before it is printed. Your only job is to catch questions that are "
    "internally contradictory, over-specified with conflicting data, physically/mathematically impossible, "
    "or whose requested answer is not obtainable by exam methods.\n\n"
    "Procedure (do it, don't just assert it):\n"
    "1. List EVERY stated fact, condition and claim in the question (values, 'it comes to rest at ...', "
    "'it is observed that ...', 'exactly once', ranges, signs).\n"
    "2. For each claim that could be derived from the OTHER data, derive it yourself and compare "
    "(show the short computation). A claim that disagrees with what the other data imply is a contradiction. "
    "Check signs of rates/forces over the stated ranges, monotonicity, asymptotes and limits (e.g. a quantity "
    "that can never exceed some bound but is said to reach a larger value).\n"
    "3. Check every requested quantity can be computed in closed form or simple arithmetic by a strong JEE "
    "student without a calculator-heavy numerical method (no elliptic or non-elementary integrals, no "
    "transcendental equations needing numerics unless options are given).\n"
    "Be strict: one genuine contradiction makes the question unusable.\n\n"
    "Return ONLY valid JSON:\n"
    '{"checks": [{"claim": "...", "derived": "...", "consistent": true}], "contradiction": false, '
    '"needs_numerical_methods": false, "explanation": "one or two sentences"}'
)


# Physics-validity check: run on the question TOGETHER WITH the agreed reference solution. Two solvers can agree
# because they made the same invalid shortcut (e.g. two conducting spheres 3R apart treated as point charges),
# so agreement alone does not prove the answer is right.
VALIDITY_SYSTEM = (
    "You are a physics/chemistry/maths referee checking whether a reference solution's answer is actually CORRECT "
    "for the question as written, not just self-consistent. List every approximation, idealisation or modelling "
    "assumption the solution relies on, stated or silent. For each, decide whether the QUESTION's wording and data "
    "justify it (e.g. 'far apart', 'small oscillations', 'neglect induction', 'treat as point charges', 'thin', "
    "'massless', a limit like d >> R).\n"
    "An assumption is UNJUSTIFIED when the question does not grant it AND it changes the answer by more than "
    "about 5%, or when it changes the physics. Typical cases: conducting bodies a few radii apart treated as point "
    "charges or uniform shells (charge redistributes / induction ignored); small-angle formulas at large angles; "
    "ignoring a force or mass the question gives; ideal-gas or rigid-body idealisations that the data contradict; "
    "a series truncated where the next term is not small; using an equilibrium/steady-state result for a transient.\n"
    "Idealisations that are standard in JEE and harmless (frictionless when stated, ideal wires, g constant near "
    "Earth's surface) are justified.\n\n"
    "Return ONLY valid JSON:\n"
    '{"approximations": [{"assumption": "...", "justified": true, "why": "one line", "error_estimate": "e.g. ~20%"}], '
    '"answer_valid": true, "fix_hint": "how the question should be reworded to make the answer exact, or empty"}'
)
