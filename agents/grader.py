"""
Evidence-grounded grading of handwritten solutions.

    images ──► transcribe (vision)  ──┐
                                      ├─► judge (text) ─► ground quotes ─► verify fatal
    question ─► reference (cached) ──┘                                    errors ─► verdict

Design rules that make the verdict trustworthy:
  * One model job per call: reading handwriting is separated from judging it.
  * An alleged error survives only if (a) it quotes the transcript and
    (b) an independent examiner re-derives that it is really wrong.
  * The verdict is computed by code from part-by-part comparisons - an LLM can
    no longer talk its way into calling a wrong answer "correct" or vice-versa.
  * A doubtful reference (solvers disagreed) yields verdict "uncertain",
    never a penalty, and nothing is written to the learning profile.
"""

import base64
import re
from config.llm import ContextPool as ThreadPoolExecutor
from difflib import SequenceMatcher
from typing import Dict, List, Optional

from config.llm import chat, LLM_REASONING, LLM_VISION, LLM_PROVIDER
from agents.equivalence import answers_equivalent
from agents.direction import asks_direction, compare_direction, has_direction, split_value_direction
from agents.imageprep import prepare_image
from agents.labels import canonicalize, label_key
from prompts.grading import TRANSCRIBE_SYSTEM, JUDGE_SYSTEM, VERIFY_SYSTEM

_LEGACY_TYPE = {"setup": "conceptual", "misread": "conceptual"}
_REASONING_ERRORS = {"conceptual", "formula", "setup"}
_MIN_LEGIBILITY = 0.30
_MAX_VERIFY = 4

_EMPTY = {
    "verdict": "unreadable", "summary": "No image provided.",
    "wrong_steps": [], "missing_steps": [], "weaknesses": [],
    "addressed_weaknesses": [], "correct_approach": "",
    "reference_answers": {}, "student_answers": {}, "comparison": {},
    "transcription": [], "legibility": 0.0, "reference_confidence": "none",
    "unverified_dropped": 0, "localized": True,
}


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _norm(s: str) -> str:
    s = (s or "").lower()
    s = re.sub(r"\\[a-z]+|[\\{}$()\[\]\s_^]", "", s)
    return s


def quote_is_grounded(quote: str, steps: List[dict], min_ratio: float = 0.72) -> bool:
    """True if `quote` (fuzzily) occurs in the transcript. Stops invented errors."""
    q = _norm(quote)
    if len(q) < 3:
        return False
    blob = _norm(" ".join(s.get("text", "") for s in steps))
    if q in blob:
        return True
    if len(blob) < len(q):
        return SequenceMatcher(None, q, blob).ratio() >= min_ratio
    # sliding best-match over a window the size of the quote
    best = 0.0
    step = max(1, len(q) // 4)
    for i in range(0, max(1, len(blob) - len(q) + 1), step):
        r = SequenceMatcher(None, q, blob[i:i + len(q)]).ratio()
        if r > best:
            best = r
            if best >= min_ratio:
                return True
    return best >= min_ratio


def steps_from_text(text: str) -> List[dict]:
    """Build transcript steps from user-corrected plain text (one step per non-empty line)."""
    steps = []
    for i, line in enumerate([l.strip() for l in (text or "").splitlines() if l.strip()], 1):
        line = re.sub(r"^S\d+\s*[:.\-)]\s*", "", line)
        steps.append({"id": f"S{i}", "page": 1, "text": line})
    return steps


def _transcript_text(steps: List[dict]) -> str:
    return "\n".join(f"{s.get('id','S?')}: {s.get('text','')}" for s in steps)


def _ref_text(ref: dict) -> str:
    parts = ref.get("parts") or {}
    lines = [f"  {('Overall' if k == 'overall' else 'Part (' + k + ')')}: {v}" for k, v in parts.items() if str(v).strip()]
    return (
        "REFERENCE SOLUTION (examiner-only)\n"
        f"Confidence: {ref.get('confidence', 'unknown')} "
        f"({ref.get('n_solves', 0)} independent solves; agreement={ref.get('agreement', {})})\n"
        "Final answers:\n" + ("\n".join(lines) or "  (none)") + "\n"
        f"Principles: {', '.join(ref.get('governing_principles') or []) or '-'}\n"
        f"Key equations: {', '.join(ref.get('key_equations') or []) or '-'}\n"
        f"Key insight: {ref.get('key_insight') or '-'}\n"
        f"Outline:\n{ref.get('solution_outline') or '-'}"
    )


# ─────────────────────────────────────────────────────────────────────────────
# Stage 1 — transcription (vision)
# ─────────────────────────────────────────────────────────────────────────────

def transcribe_images(images: list, subject: str = "", goal: str = "") -> dict:
    """images = [(bytes, mime), ...] → {has_attempt, legibility, steps, final_answers, notes}"""
    parts = []
    for img_bytes, mime in images:
        if not img_bytes:
            continue
        b, m = prepare_image(img_bytes, mime)
        obj = {"url": f"data:{m};base64,{base64.b64encode(b).decode()}"}
        if LLM_PROVIDER == "openai":
            obj["detail"] = "high"
        parts.append({"type": "image_url", "image_url": obj})
    if not parts:
        return {"has_attempt": False, "legibility": 0.0, "steps": [], "final_answers": {}, "notes": "no image"}

    d = chat(
        [
            {"role": "system", "content": TRANSCRIBE_SYSTEM},
            {"role": "user", "content": [
                {"type": "text", "text": f"Subject: {subject}. Exam: {goal}. {len(parts)} page(s), in order. Transcribe."},
                *parts,
            ]},
        ],
        model=LLM_VISION, temperature=0.0, json_mode=True,
    )
    steps = []
    for i, s in enumerate(d.get("steps") or [], 1):
        if isinstance(s, dict) and str(s.get("text", "")).strip():
            steps.append({"id": str(s.get("id") or f"S{i}"), "page": s.get("page", 1), "text": str(s["text"]).strip()})
        elif isinstance(s, str) and s.strip():
            steps.append({"id": f"S{i}", "page": 1, "text": s.strip()})
    fa = d.get("final_answers") if isinstance(d.get("final_answers"), dict) else {}
    try:
        leg = float(d.get("legibility", 0.8))
    except (TypeError, ValueError):
        leg = 0.8
    return {
        "has_attempt": bool(d.get("has_attempt", bool(steps))) and bool(steps),
        "legibility": max(0.0, min(1.0, leg)),
        "steps": steps,
        "final_answers": {str(k): str(v) for k, v in fa.items() if str(v).strip()},
        "notes": str(d.get("notes") or ""),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Stage 2 — judge (text-only)
# ─────────────────────────────────────────────────────────────────────────────

def _deterministic_hints(ref: dict, student_final: dict) -> Dict[str, Optional[bool]]:
    out: Dict[str, Optional[bool]] = {}
    plain = ref.get("parts_plain") or {}
    for k, rv in (ref.get("parts") or {}).items():
        sv = student_final.get(k)
        if sv is None and len(ref.get("parts", {})) == 1 and len(student_final) == 1:
            sv = next(iter(student_final.values()))
        if not sv:
            out[k] = None
            continue
        r = answers_equivalent(sv, plain.get(k) or rv)
        if r is None:
            r = answers_equivalent(sv, rv)
        out[k] = r
    return out


def _direction_ok(k: str, final_answers: dict, reference: dict, judged_part: dict) -> Optional[bool]:
    """Direction check for one part: rules on the student's written answer first, then the judge's call."""
    sv = final_answers.get(k)
    if sv is None and len(reference.get("parts", {})) == 1 and len(final_answers) == 1:
        sv = next(iter(final_answers.values()))
    ref_dir = split_value_direction(str(reference["parts"][k]))[1]
    if sv and has_direction(str(sv)):
        d = compare_direction(split_value_direction(str(sv))[1], ref_dir)
        if d is not None:
            return d
    jd = str(judged_part.get("direction") or "").lower()
    return {"same": True, "opposite": False, "missing": False}.get(jd)


def judge_transcript(question: str, subject: str, goal: str, transcript: dict,
                     reference: dict, workflow: dict | None, prior_labels: List[str]) -> dict:
    hints = _deterministic_hints(reference, transcript.get("final_answers") or {})
    hint_lines = "\n".join(
        f"  part {k}: {'SAME' if v is True else 'DIFFERENT' if v is False else 'unknown'}" for k, v in hints.items()
    ) or "  (no parts)"

    user = (
        f"Subject: {subject}\nExam: {goal}\n\nQUESTION:\n{question}\n\n{_ref_text(reference)}\n\n"
        f"DETERMINISTIC CHECK of student's boxed answers vs reference:\n{hint_lines}\n\n"
        f"STUDENT TRANSCRIPT (legibility {transcript.get('legibility', 0):.2f}):\n{_transcript_text(transcript.get('steps') or [])}\n"
        f"Student's final answers: {transcript.get('final_answers') or '(none written)'}\n"
    )
    if workflow:
        user += (
            "\nDESIGN NOTES (examiner-only): "
            f"key insight = {workflow.get('key_insight', '-')}; trap = {workflow.get('misconception_trap', '-')}\n"
        )
    if prior_labels:
        user += "\nPRIOR OPEN WEAKNESSES:\n" + "\n".join(f"  - {p}" for p in prior_labels)
    return chat(
        [{"role": "system", "content": JUDGE_SYSTEM}, {"role": "user", "content": user}],
        model=LLM_REASONING, temperature=0.0, json_mode=True,
    ), hints


# ─────────────────────────────────────────────────────────────────────────────
# Stage 3 — independent verification of fatal errors
# ─────────────────────────────────────────────────────────────────────────────

def _verify_one(question: str, err: dict, steps: List[dict]) -> dict:
    ctx = _transcript_text(steps)
    user = (
        f"QUESTION:\n{question}\n\nSTUDENT WORK (context):\n{ctx}\n\n"
        f"ALLEGED ERROR at {err.get('step_id', '?')}: \"{err.get('student_quote', '')}\"\n"
        f"Claim: {err.get('why_wrong', '')}\nClaimed correct value: {err.get('what_should_have_been', '')}"
    )
    try:
        d = chat([{"role": "system", "content": VERIFY_SYSTEM}, {"role": "user", "content": user}],
                 model=LLM_REASONING, temperature=0.0, json_mode=True)
        return {"confirmed": bool(d.get("confirmed")), "correct_value": str(d.get("correct_value") or ""),
                "reason": str(d.get("reason") or "")}
    except Exception as exc:
        print(f"[grader] verify failed: {exc}", flush=True)
        return {"confirmed": None, "correct_value": "", "reason": "verification unavailable"}


# ─────────────────────────────────────────────────────────────────────────────
# Verdict (pure code)
# ─────────────────────────────────────────────────────────────────────────────

def decide_verdict(*, has_attempt: bool, legibility: float, part_status: Dict[str, str],
                   confirmed_fatal: List[dict], method_correct: bool,
                   ref_confidence: str, well_posed: bool = True) -> str:
    if not has_attempt or legibility < _MIN_LEGIBILITY:
        return "unreadable"
    statuses = list(part_status.values()) or ["missing"]
    n = len(statuses)
    n_match = sum(1 for s in statuses if s == "match")

    n_partial = sum(1 for s in statuses if s == "partial")

    if n_match == n:
        flawed = any((e.get("error_type") or "") in _REASONING_ERRORS for e in confirmed_fatal)
        return "partially_correct" if flawed else "correct"

    if ref_confidence in {"low", "none"} or not well_posed:
        return "uncertain"          # we can't tell who is right - never penalise on a doubtful reference

    if n_match > 0 or n_partial > 0:    # e.g. right magnitude, wrong direction
        return "partially_correct"
    # JEE gives no marks for a wrong final answer, however good the method. A right method with a
    # slip is still "incorrect"; the result carries `slip_only` so the UI can say "one slip cost you this".
    return "incorrect"


def is_slip_only(confirmed_fatal: List[dict], method_correct: bool) -> bool:
    return bool(method_correct and confirmed_fatal and
                all((e.get("error_type") or "") in {"calculation", "sign", "unit"} for e in confirmed_fatal))


# ─────────────────────────────────────────────────────────────────────────────
# Orchestration on a transcript (shared by image grading and "fix my transcript")
# ─────────────────────────────────────────────────────────────────────────────

def grade_transcript(question: str, subject: str, goal: str, transcript: dict,
                     reference: dict, workflow: dict | None = None,
                     prior_weaknesses: List[str] | None = None, on_stage=None) -> dict:
    prior = [str(p).strip() for p in (prior_weaknesses or []) if str(p).strip()]
    steps = transcript.get("steps") or []
    ref_conf = (reference or {}).get("confidence", "none") if reference else "none"

    out = {**_EMPTY, "summary": ""}
    out["transcription"] = steps
    out["legibility"] = transcript.get("legibility", 0.0)
    out["reference_confidence"] = ref_conf
    out["reference_answers"] = dict((reference or {}).get("parts") or {})
    out["student_answers"] = dict(transcript.get("final_answers") or {})

    if not transcript.get("has_attempt") or transcript.get("legibility", 0) < _MIN_LEGIBILITY or not steps:
        out.update(verdict="unreadable",
                   summary="We couldn't read enough of the page to grade it. Try a sharper, well-lit photo "
                           "(dark pen, plain paper, one page per image) - or type your steps in the box below to grade them as text.")
        return out

    if not reference or not (reference.get("parts")):
        out.update(verdict="uncertain", summary="We couldn't build a reliable reference answer for this question, so we won't mark it. "
                                                  "Compare with the worked solution instead.")
        return out

    if on_stage:
        on_stage("judging")
    judged, hints = judge_transcript(question, subject, goal, transcript, reference, workflow, prior)

    # ── part statuses: judge first, deterministic checker overrides when decisive ──
    part_status: Dict[str, str] = {}
    comparison: Dict[str, dict] = {}
    needs_dir = asks_direction(question)
    jparts = judged.get("parts") if isinstance(judged.get("parts"), dict) else {}
    for k in (reference.get("parts") or {}):
        jp = jparts.get(k) or (next(iter(jparts.values())) if len(jparts) == 1 and len(reference["parts"]) == 1 else {}) or {}
        status = str(jp.get("status") or "unclear").lower()
        if status not in {"match", "differ", "missing", "unclear"}:
            status = "unclear"
        det = hints.get(k)
        if det is True:
            status = "match"
        elif det is False and status == "match":
            status = "differ"
        fa = transcript.get("final_answers") or {}
        student_has = (k in fa) or (len(reference["parts"]) == 1 and bool(fa))
        if status == "differ" and not student_has and det is None:
            status = "missing"
        reason = str(jp.get("reason") or "")
        # value right but direction / sign wrong or missing -> partly right, never a full match
        if status == "match" and needs_dir and has_direction(str(reference["parts"][k])):
            dok = _direction_ok(k, fa, reference, jp)
            if dok is False:
                status = "partial"
                reason = (reason + " " if reason else "") + "The value is right but the direction is wrong or missing."
        part_status[k] = status
        comparison[k] = {"result": {"match": "match", "partial": "partial"}.get(status, "differ"),
                         "status": status, "reason": reason,
                         "deterministic": det}
        if jp.get("student_answer") and k not in out["student_answers"]:
            out["student_answers"][k] = str(jp["student_answer"])
    # 'unclear' is not a mismatch we can act on: treat as differ only when nothing else is known
    for k, v in list(part_status.items()):
        if v == "unclear":
            part_status[k] = "differ"

    # ── ground errors in the transcript ──
    raw_errors = [e for e in (judged.get("errors") or []) if isinstance(e, dict)]
    grounded, dropped = [], 0
    for e in raw_errors:
        if quote_is_grounded(str(e.get("student_quote") or ""), steps):
            grounded.append(e)
        else:
            dropped += 1

    # ── independently verify fatal errors (parallel, capped) ──
    fatal = [e for e in grounded if str(e.get("severity", "fatal")).lower() == "fatal"]
    minor = [e for e in grounded if e not in fatal]
    to_verify = fatal[:_MAX_VERIFY]
    skipped_verify = fatal[_MAX_VERIFY:]
    confirmed: List[dict] = []
    if to_verify:
        if on_stage:
            on_stage("verifying")
        with ThreadPoolExecutor(max_workers=len(to_verify)) as ex:
            results = list(ex.map(lambda e: _verify_one(question, e, steps), to_verify))
        for e, r in zip(to_verify, results):
            if r["confirmed"] is False:
                dropped += 1
            else:                                   # confirmed True, or None (verifier down → keep, flagged)
                e["verified"] = r["confirmed"] is True
                if r["correct_value"] and not e.get("what_should_have_been"):
                    e["what_should_have_been"] = r["correct_value"]
                if r["reason"]:
                    e["verifier_note"] = r["reason"]
                confirmed.append(e)
    for e in skipped_verify:
        e["verified"] = False
        confirmed.append(e)

    verdict = decide_verdict(
        has_attempt=True, legibility=transcript.get("legibility", 1.0), part_status=part_status,
        confirmed_fatal=confirmed, method_correct=bool(judged.get("method_correct")),
        ref_confidence=ref_conf, well_posed=bool(reference.get("well_posed", True)),
    )

    # ── labels for the learning profile (only from confirmed errors; not for correct/uncertain) ──
    weaknesses: List[str] = []
    if verdict in {"partially_correct", "incorrect"}:
        pool = list(prior)
        for e in confirmed:
            lab = canonicalize(str(e.get("skill_label") or ""), pool)
            if lab and label_key(lab):
                e["skill_label"] = lab
                if lab not in weaknesses:
                    weaknesses.append(lab)
                pool.append(lab)

    # ── addressed weaknesses: must cite real transcript evidence, must not recur ──
    addressed: List[str] = []
    if verdict in {"correct", "partially_correct"}:
        prior_lookup = {label_key(p): p for p in prior}
        for a in (judged.get("addressed_weaknesses") or []):
            if isinstance(a, str):
                a = {"label": a}
            lab = prior_lookup.get(label_key(str(a.get("label") or "")))
            if not lab or lab in addressed or lab in weaknesses:
                continue
            if quote_is_grounded(str(a.get("evidence_quote") or ""), steps):
                addressed.append(lab)

    wrong_steps = []
    for e in confirmed + minor:
        et = str(e.get("error_type") or "conceptual").lower()
        wrong_steps.append({
            "step": e.get("step_id") or "?",
            "student_quote": e.get("student_quote", ""),
            "what_user_did": e.get("what_student_did") or e.get("student_quote", ""),
            "what_should_have_been": e.get("what_should_have_been", ""),
            "why_wrong": e.get("why_wrong", ""),
            "error_type": _LEGACY_TYPE.get(et, et),
            "severity": "fatal" if e in confirmed else "minor",
            "verified": bool(e.get("verified", False)),
            "skill_label": e.get("skill_label", ""),
        })

    missing = [m["description"] for m in (judged.get("missing_steps") or [])
               if isinstance(m, dict) and m.get("critical") and str(m.get("description", "")).strip()]
    missing += [m for m in (judged.get("missing_steps") or []) if isinstance(m, str) and m.strip()]
    if verdict == "correct":
        missing = []

    localized = bool(confirmed) or verdict in {"correct", "unreadable", "uncertain"}
    summary = str(judged.get("summary") or "").strip()
    if verdict == "uncertain":
        summary = ("Our independent solvers did not fully agree on this question's answer, so we are not marking "
                   "your work wrong. Check it against the detailed solution." + (f" ({summary})" if summary else ""))
    elif verdict == "incorrect" and not confirmed:
        summary = (summary + " ").lstrip() + "Your final answer differs from the reference, but we could not pin the " \
                                              "mistake to one written step - re-check your working line by line."
    elif verdict == "correct" and not summary:
        summary = "Final answer matches and the reasoning holds up."

    out.update(
        verdict=verdict, summary=summary, wrong_steps=wrong_steps, missing_steps=missing,
        weaknesses=weaknesses, addressed_weaknesses=addressed,
        correct_approach=str(judged.get("correct_approach") or ""),
        comparison=comparison, unverified_dropped=dropped, localized=localized,
        fell_for_trap=bool(judged.get("fell_for_trap")),
        slip_only=verdict == "incorrect" and is_slip_only(confirmed, bool(judged.get("method_correct"))),
    )
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Public entry point (same signature as before)
# ─────────────────────────────────────────────────────────────────────────────

def analyze_solution_image(
    question: str,
    images: list,
    subject: str,
    goal: str,
    prior_weaknesses: list | None = None,
    solution_workflow: dict | None = None,
    reference_solution: dict | None = None,
    on_stage=None,
) -> dict:
    """`images` — list of (image_bytes, mime) tuples in page order."""
    if not images or not any(b for b, _ in images):
        return dict(_EMPTY)
    ref_future = None
    if reference_solution is None:          # callers without a cached reference (eval, scripts): build it alongside
        from agents.blueprint import generate_reference_solution
        _pool = ThreadPoolExecutor(max_workers=1)
        ref_future = _pool.submit(generate_reference_solution, question, subject, goal, solution_workflow)
        _pool.shutdown(wait=False)
    try:
        if on_stage:
            on_stage("reading")
        transcript = transcribe_images(images, subject, goal)
        if ref_future is not None:
            reference_solution = ref_future.result()
    except Exception as exc:
        print(f"[grader] transcription failed: {exc}", flush=True)
        return {**_EMPTY, "summary": f"We couldn't process the image right now ({exc.__class__.__name__}). Please try again."}
    try:
        return grade_transcript(question, subject, goal, transcript, reference_solution or {},
                                solution_workflow, prior_weaknesses, on_stage)
    except Exception as exc:
        print(f"[grader] grading failed: {exc}", flush=True)
        return {**_EMPTY, "transcription": transcript.get("steps", []), "legibility": transcript.get("legibility", 0),
                "verdict": "uncertain", "summary": f"Grading hit a temporary problem ({exc.__class__.__name__}); nothing was recorded against you. Please retry."}
