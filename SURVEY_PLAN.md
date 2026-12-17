# Validation surveys – design and analysis plan

**Goal:** collect *indirect* evidence on whether JEEQGen improves the quality of a student's preparation – without asking leading "do you like it?" questions.
**Honest limit:** ~30 anonymous respondents can show direction and catch problems; they cannot *prove* causation or learning gains. The forms are built so the result can also be **negative**, which is what makes a positive result meaningful.

Links: `/survey/aspirants` (target ≈ 15 JEE students) and `/survey/iitians` (≈ 15 JEE-Advanced qualifiers). Send them on WhatsApp/Telegram; ~4 and ~5 minutes on a phone. No name, email or phone is collected.

## Form 1 – JEE aspirants (what each block measures)
| Block | Indirect signal | How to read it |
|---|---|---|
| Baseline: % of last-mock mistakes whose cause they could name | Size of the problem JEEQGen claims to solve | Low % = room for diagnostic feedback |
| Mini-task: spot the slip in a classmate's working, **with confidence slider** | Unaided error-detection accuracy and calibration | Confidence − accuracy gap = need for line-level feedback |
| Same task then **randomised feedback**: answer-only (A) vs line-level diagnosis (B), followed by a **twin problem** containing the same trap | Learning transfer per feedback type (within-subject; which problem gets B and the order are randomised) | Compare `transfer_correct` and `transfer_trap` after B vs A |
| Usage block (only if they used JEEQGen): "was the flagged mistake real?", "did it miss one?", "flawed questions?", "re-attempted a similar question?" | Precision of the diagnoses and question quality **as experienced**, with explicit bad options | % "often not a real mistake" is the false-alarm estimate |
| 10-hour allocation, max waiting time | Revealed preference (what they'd actually spend time on) | Share of hours to mistake-driven practice |
| Required "what was wrong?" | Counter-bias | Code themes |

**Caveat to disclose:** the feedback texts in Form 1 are hand-written *examples of the two feedback styles*; they test the **format** of feedback. To test JEEQGen's real output, replace them with grader output (`python -m eval.run_eval` saves results; paste into `surveys_src/aspirants.js`).

## Form 2 – IIT / JEE-Advanced qualifiers (expert panel)
| Block | Indirect signal | How to read it |
|---|---|---|
| **Blind rating** of 4 questions from a pool mixing JEEQGen-generated and human-written (source hidden): solvable as stated? level? could it appear in a real paper? learning value? "who wrote it?" | Question quality vs a human baseline; **discrimination accuracy** (near 50 % ⇒ indistinguishable) | Compare ratings by hidden `source`; % flagged ambiguous / wrong data is the flaw rate |
| **Diagnosis check** of 3 grader diagnoses, **one deliberately wrong (decoy)** | Expert-judged precision of error diagnosis; acquiescence bias | If many accept the decoy, ratings of real diagnoses are inflated – discount them |
| Reveal screen (after answers are locked) | Engagement; no effect on stored data | – |
| Where humans must stay in the loop, biggest risk, required "worst thing you noticed" | Failure modes | Code themes |

Prepare the pool: `python -m eval.export_survey_items --n 6 --human eval/human_items.json` (JEEQGen items come from the real pipeline and only enter the pool if the pipeline itself verified them; put **6 human-written questions you have the right to use** in `human_items.json`) then `python tools/build_surveys.py`. Without human items the blind comparison has no baseline – don't claim it.

## Analysis (copy `/survey-results?...&fmt=csv`, or JSON)
1. Form 1: per respondent, `round_p1`/`round_p2` hold `arm`, `detect_correct`, `confidence`, `transfer_correct`, `transfer_trap`, `helpful`. Pooled across the 15 rounds-pairs: transfer correct under B vs A, McNemar/sign test (n is small – report counts, not just %).
2. Form 2: `ratings[]` (`id`, `solv`, `level`, `real`, `value`, `who`) joined with `items_shown[]` (`id`→`source`). Compare mean `value`, % "Yes – one clear answer", % "Yes/Maybe could appear"; discrimination accuracy = share of non-"Can't tell" guesses that were right. `diagnoses[]` – share of non-decoy rated "Exactly right", decoy accepted rate.
3. Report the **bad news** next to the good: flawed-question rate, false-alarm rate, free-text complaints.
4. Never present synthetic/hand-written items as JEEQGen output; never report unmeasured accuracy.
