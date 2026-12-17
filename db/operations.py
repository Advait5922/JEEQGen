import sqlite3
import os
import json
from datetime import datetime
from typing import List, Dict

_ROOT     = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR  = os.environ.get("JEEQGEN_DATA_DIR", "").strip() or os.path.join(_ROOT, "data")
DB_PATH   = os.path.join(DATA_DIR, "jeeqgen_users.db")

# Legacy demo profiles (password == username). Only offered on the login page when
# JEEQGEN_LEGACY_USERS=1 - the public deployment uses guest profiles instead.

USERS = [
    "Maharana1209",
    "QuantumAce42",
    "PhysicsNerd88",
    "MathWizard07",
    "ChemStar365",
]


def get_connection():
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = sqlite3.connect(DB_PATH, timeout=15)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
    except sqlite3.DatabaseError:
        pass
    return conn


def init_db():
    """Create tables if they don't exist."""
    conn = get_connection()
    conn.execute("""
        CREATE TABLE IF NOT EXISTS seen_questions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT NOT NULL,
            goal TEXT NOT NULL,
            subject TEXT NOT NULL,
            question_text TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
    """)
    conn.execute("""
        CREATE INDEX IF NOT EXISTS idx_user_goal_subject
        ON seen_questions (username, goal, subject)
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS user_weaknesses (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT NOT NULL,
            goal TEXT NOT NULL,
            subject TEXT NOT NULL,
            topics_key TEXT NOT NULL,
            topics TEXT NOT NULL,
            question_text TEXT NOT NULL,
            analysis_json TEXT NOT NULL,
            images_json TEXT,
            detailed_solution_html TEXT,
            created_at TEXT NOT NULL
        )
    """)
    # Backwards-compat: add images_json and detailed_solution_html columns if upgrading from an older schema.
    try:
        conn.execute("ALTER TABLE user_weaknesses ADD COLUMN images_json TEXT")
    except sqlite3.OperationalError:
        pass  # column already exists
    try:
        conn.execute("ALTER TABLE user_weaknesses ADD COLUMN detailed_solution_html TEXT")
    except sqlite3.OperationalError:
        pass  # column already exists
    conn.execute("""
        CREATE INDEX IF NOT EXISTS idx_weak_user_goal_topics
        ON user_weaknesses (username, goal, topics_key)
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS last_generation (
            username TEXT PRIMARY KEY,
            goal TEXT NOT NULL,
            subject TEXT NOT NULL,
            topics TEXT NOT NULL,
            questions_json TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS question_workflows (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            question_hash TEXT NOT NULL UNIQUE,
            question_text TEXT NOT NULL,
            workflow_json TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
    """)
    # Reference solutions cache: authoritative solver output generated BEFORE
    # any student image is seen. Keyed by question hash so re-attempts and
    # multiple students reuse the same reference without an extra API call.
    conn.execute("""
        CREATE TABLE IF NOT EXISTS reference_solutions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            question_hash TEXT NOT NULL UNIQUE,
            question_text TEXT NOT NULL,
            reference_json TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS users (
            username TEXT PRIMARY KEY,
            display_name TEXT NOT NULL,
            created_at TEXT NOT NULL,
            last_seen TEXT NOT NULL
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS survey_responses (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            kind TEXT NOT NULL,
            payload_json TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
    """)
    conn.commit()
    conn.close()


import hashlib as _hashlib
import re as _re


def _q_hash(question_text: str) -> str:
    """16-char hex digest of a normalised question string for stable keying."""
    normalised = _re.sub(r'\s+', ' ', (question_text or "").strip().lower())
    return _hashlib.sha256(normalised.encode()).hexdigest()[:16]


def store_reference_solution(question_text: str, reference: dict):
    """Cache the authoritative reference solution for a question (upsert by hash)."""
    conn = get_connection()
    now = datetime.utcnow().isoformat() + "Z"
    h = _q_hash(question_text)
    conn.execute(
        "INSERT OR REPLACE INTO reference_solutions "
        "(question_hash, question_text, reference_json, created_at) VALUES (?, ?, ?, ?)",
        (h, question_text, json.dumps(reference, ensure_ascii=False), now),
    )
    conn.commit()
    conn.close()


def get_reference_solution(question_text: str) -> dict | None:
    """Return the cached reference solution dict for a question, or None if not stored."""
    h = _q_hash(question_text)
    conn = get_connection()
    row = conn.execute(
        "SELECT reference_json FROM reference_solutions WHERE question_hash=?", (h,)
    ).fetchone()
    conn.close()
    if row:
        try:
            return json.loads(row["reference_json"])
        except Exception:
            return None
    return None


def store_question_workflow(question_text: str, workflow: dict):
    """Persist the solution workflow for a generated question (upsert by hash)."""
    conn = get_connection()
    now = datetime.utcnow().isoformat() + "Z"
    h = _q_hash(question_text)
    conn.execute(
        "INSERT OR REPLACE INTO question_workflows "
        "(question_hash, question_text, workflow_json, created_at) VALUES (?, ?, ?, ?)",
        (h, question_text, json.dumps(workflow, ensure_ascii=False), now),
    )
    conn.commit()
    conn.close()


def get_question_workflow(question_text: str) -> dict | None:
    """Return the solution workflow dict for a question, or None if not stored."""
    h = _q_hash(question_text)
    conn = get_connection()
    row = conn.execute(
        "SELECT workflow_json FROM question_workflows WHERE question_hash=?", (h,)
    ).fetchone()
    conn.close()
    if row:
        try:
            return json.loads(row["workflow_json"])
        except Exception:
            return None
    return None


def normalize_topics_key(topics: List[str]) -> str:
    """Stable key for matching same goal+topics combinations regardless of order/case/spacing."""
    return ",".join(sorted(t.strip().lower() for t in topics if t.strip()))


def store_weakness(username: str, goal: str, subject: str, topics: List[str],
                   question_text: str, analysis: dict) -> int:
    """Persist a vision-analyzed weakness profile entry. Returns the new row id."""
    conn = get_connection()
    now = datetime.utcnow().isoformat() + "Z"
    cur = conn.execute(
        "INSERT INTO user_weaknesses (username, goal, subject, topics_key, topics, question_text, analysis_json, created_at) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        (
            username, goal, subject,
            normalize_topics_key(topics),
            ",".join(topics),
            question_text,
            json.dumps(analysis, ensure_ascii=False),
            now,
        ),
    )
    conn.commit()
    new_id = cur.lastrowid
    conn.close()
    return new_id


def get_weakness(weakness_id: int, username: str) -> dict | None:
    """Fetch a single weakness entry, scoped to user."""
    conn = get_connection()
    row = conn.execute(
        "SELECT * FROM user_weaknesses WHERE id=? AND username=?",
        (weakness_id, username),
    ).fetchone()
    conn.close()
    if not row:
        return None
    d = dict(row)
    d["analysis"] = json.loads(d.pop("analysis_json"))
    d["images"] = json.loads(d.get("images_json") or "[]")
    d["detailed_solution_html"] = d.get("detailed_solution_html")
    d.pop("images_json", None)
    return d


def set_weakness_images(weakness_id: int, username: str, image_paths: List[str]):
    """Persist the list of saved solution-image paths for a weakness row."""
    conn = get_connection()
    conn.execute(
        "UPDATE user_weaknesses SET images_json=? WHERE id=? AND username=?",
        (json.dumps(image_paths, ensure_ascii=False), weakness_id, username),
    )
    conn.commit()
    conn.close()


def set_weakness_detailed_solution(weakness_id: int, username: str, solution_html: str):
    """Persist the generated detailed solution HTML for a weakness entry."""
    conn = get_connection()
    conn.execute(
        "UPDATE user_weaknesses SET detailed_solution_html=? WHERE id=? AND username=?",
        (solution_html, weakness_id, username),
    )
    conn.commit()
    conn.close()


def get_weaknesses_for(username: str, goal: str, topics: List[str]) -> List[dict]:
    """Fetch all weakness profile entries for the same user+goal+normalized topic set."""
    conn = get_connection()
    rows = conn.execute(
        "SELECT * FROM user_weaknesses WHERE username=? AND goal=? AND topics_key=? ORDER BY created_at ASC",
        (username, goal, normalize_topics_key(topics)),
    ).fetchall()
    conn.close()
    out = []
    for r in rows:
        d = dict(r)
        d["analysis"] = json.loads(d.pop("analysis_json"))
        d["images"] = json.loads(d.get("images_json") or "[]")
        d["detailed_solution_html"] = d.get("detailed_solution_html")
        d.pop("images_json", None)
        out.append(d)
    return out


def get_weaknesses_by_subject(username: str, subject: str) -> List[dict]:
    """Fetch every weakness entry for a user in a subject, across ALL goals and
    topics. Used when grading a new attempt so the grader sees the user's full
    history to date instead of only the narrow goal+topics bucket of the
    current question — a weakness such as 'sign convention error' identified
    on one topic is just as relevant when it recurs (or is resolved) on a
    completely different topic within the same subject.
    """
    conn = get_connection()
    rows = conn.execute(
        "SELECT * FROM user_weaknesses WHERE username=? AND subject=? ORDER BY created_at ASC",
        (username, subject),
    ).fetchall()
    conn.close()
    out = []
    for r in rows:
        d = dict(r)
        d["analysis"] = json.loads(d.pop("analysis_json"))
        d["images"] = json.loads(d.get("images_json") or "[]")
        d["detailed_solution_html"] = d.get("detailed_solution_html")
        d.pop("images_json", None)
        out.append(d)
    return out


def describe_weakness(entries: List[dict], label: str) -> str:
    """Return a concise, domain-specific explanation of why `label` was flagged,
    drawn from the most recent analysis that raised it — for use as a hover
    tooltip on the learning-profile weakness chip.
    """
    label_norm = (label or "").strip().lower()
    if not label_norm:
        return ""
    for e in sorted(entries, key=lambda x: x.get("created_at", ""), reverse=True):
        analysis = e.get("analysis") or {}
        labels = {(w or "").strip().lower() for w in (analysis.get("weaknesses") or [])}
        if label_norm not in labels:
            continue
        wrong_steps = analysis.get("wrong_steps") or []
        detail = ""
        for step in wrong_steps:
            if not isinstance(step, dict):
                continue
            did, should = (step.get("what_user_did") or "").strip(), (step.get("what_should_have_been") or "").strip()
            if did or should:
                detail = did + (f" — should have been: {should}" if should else "")
                break
        if not detail:
            detail = (analysis.get("summary") or "").strip()
        if not detail:
            continue
        topics = (e.get("topics") or "").strip()
        return f"[{topics}] {detail}" if topics else detail
    return ""


def _norm_q(text: str) -> str:
    """Normalize a question string for fuzzy equality matching."""
    if not text:
        return ""
    # Collapse all whitespace runs to single space, strip ends, lowercase.
    return " ".join(text.split()).strip().lower()


def get_latest_weakness_id_by_question(username: str, question_text: str) -> int | None:
    """Return the most recent weakness entry id for a (user, question_text) pair, or None.
    Uses whitespace/case-insensitive comparison so HTML-form round-trips don't break matching.
    """
    target = _norm_q(question_text)
    if not target:
        return None
    conn = get_connection()
    rows = conn.execute(
        "SELECT id, question_text FROM user_weaknesses WHERE username=? "
        "ORDER BY created_at DESC",
        (username,),
    ).fetchall()
    conn.close()
    for r in rows:
        if _norm_q(r["question_text"]) == target:
            return r["id"]
    return None


def get_all_weaknesses(username: str) -> List[dict]:
    """Return every weakness entry for a user, newest first, with parsed analysis."""
    conn = get_connection()
    rows = conn.execute(
        "SELECT * FROM user_weaknesses WHERE username=? ORDER BY created_at DESC",
        (username,),
    ).fetchall()
    conn.close()
    out = []
    for r in rows:
        d = dict(r)
        d["analysis"] = json.loads(d.pop("analysis_json"))
        d["images"] = json.loads(d.get("images_json") or "[]")
        d["detailed_solution_html"] = d.get("detailed_solution_html")
        d.pop("images_json", None)
        out.append(d)
    return out


_POSITIVE_VERDICTS = {"correct", "partially_correct"}


def _canonicalise_entries(entries: List[dict]) -> List[dict]:
    """Return shallow copies whose analysis labels are merged across near-duplicates
    ("sign error in work done" ~ "sign mistake for work done"), oldest label wins."""
    from agents.labels import canonicalize
    pool: List[str] = []
    out: List[dict] = []
    for e in sorted(entries, key=lambda x: x.get("created_at", "")):
        a = dict(e.get("analysis") or {})
        for field in ("weaknesses", "addressed_weaknesses"):
            new = []
            for lab in (a.get(field) or []):
                lab = (lab or "").strip()
                if not lab:
                    continue
                c = canonicalize(lab, pool)
                if c not in pool:
                    pool.append(c)
                if c not in new:
                    new.append(c)
            a[field] = new
        e2 = dict(e)
        e2["analysis"] = a
        out.append(e2)
    return out


def compute_weakness_journey(entries: List[dict]) -> dict:
    """Derive improvement history from a user's weakness entries.

    A weakness label `L` (under a given goal+subject+topics combo) is
    considered *improved* when EITHER of the following happens on a later
    attempt with a positive verdict (``correct`` or ``partially_correct``):

      A. **Same-question re-attempt**: the user re-attempts the same
         question on which `L` was first flagged, and `L` is no longer in
         the new analysis.

      B. **Targeted resolution credit**: the new attempt explicitly lists
         `L` in its ``analysis.addressed_weaknesses`` field — meaning the
         analyzer judged that this (different) attempt demonstrably applied
         the underlying skill correctly. This is how adaptively-generated
         questions can resolve weaknesses recorded against earlier
         questions.

    Both channels require a positive verdict and no fresh occurrence of `L`
    in the new attempt's weaknesses list.

    Args:
        entries: list of weakness rows as returned by ``get_all_weaknesses``
                 or ``get_weaknesses_for`` (any order — function sorts).

    Returns:
        dict with keys:
          - ``improvements``: list of dicts, each describing a resolved label
            with ``label``, ``goal``, ``subject``, ``topics_key``, ``topics``,
            ``first_failed_at``, ``improved_at``, ``attempts``, ``verdict``,
            ``question_text``, ``resolution_via`` ("same_question" or
            "targeted_attempt").
          - ``improved_keys``: set of ``(goal, subject, topics_key, label,
            question_norm)`` tuples that have been improved.
    """
    # Sort ascending by created_at so we replay history in order.
    entries_asc = _canonicalise_entries(entries)

    # (combo, question_norm) -> { label -> {first_seen, last_failed} }
    by_combo_q: Dict[tuple, Dict[str, dict]] = {}
    # combo -> label -> [(question_norm, question_text, first_seen)]  (all open occurrences)
    by_combo_label: Dict[tuple, Dict[str, list]] = {}
    # combo -> total attempt count (informational)
    attempts_per_combo: Dict[tuple, int] = {}
    improvements: List[dict] = []
    improved_keys: set = set()

    def _emit_improvement(combo, label, q_norm, q_text, first_seen, e, via):
        key = combo + (label, q_norm)
        if key in improved_keys:
            return
        improvements.append({
            "label": label,
            "goal": combo[0],
            "subject": combo[1],
            "topics_key": combo[2],
            "topics": (e.get("topics") or "").strip(),
            "question_text": q_text,
            "first_failed_at": first_seen,
            "improved_at": e.get("created_at"),
            "attempts": attempts_per_combo[combo],
            "verdict": (e.get("analysis") or {}).get("verdict", ""),
            "resolution_via": via,
        })
        improved_keys.add(key)

    for e in entries_asc:
        goal = (e.get("goal") or "").strip()
        subject = (e.get("subject") or "").strip()
        topics_key = (e.get("topics_key") or "").strip()
        q_text = e.get("question_text") or ""
        q_norm = _norm_q(q_text)
        analysis = e.get("analysis") or {}
        verdict = (analysis.get("verdict") or "").strip().lower()
        weaknesses = {
            (w or "").strip()
            for w in (analysis.get("weaknesses") or [])
            if (w or "").strip()
        }
        addressed = {
            (w or "").strip()
            for w in (analysis.get("addressed_weaknesses") or [])
            if (w or "").strip()
        }

        combo = (goal, subject, topics_key)
        attempts_per_combo[combo] = attempts_per_combo.get(combo, 0) + 1

        bucket_key = (combo, q_norm)
        labels_for_question = by_combo_q.setdefault(bucket_key, {})
        labels_for_combo = by_combo_label.setdefault(combo, {})

        # 1. Same-question re-attempt resolution.
        if verdict == "correct" and q_norm:
            for label, info in labels_for_question.items():
                if label in weaknesses:
                    continue
                _emit_improvement(combo, label, q_norm, q_text,
                                  info["first_seen"], e, "same_question")

        # 2. Targeted resolution credit via addressed_weaknesses (any earlier
        #    question in the same combo that flagged the label).
        if verdict in _POSITIVE_VERDICTS and addressed:
            for label in addressed:
                if label in weaknesses:
                    # The same attempt is paradoxically claiming both — skip.
                    continue
                for src_qnorm, src_qtext, src_first_seen in labels_for_combo.get(label, []):
                    _emit_improvement(combo, label, src_qnorm, src_qtext,
                                      src_first_seen, e, "targeted_attempt")

        # 3. Record any current weaknesses for future comparison.
        for label in weaknesses:
            if label not in labels_for_question:
                labels_for_question[label] = {
                    "first_seen": e.get("created_at"),
                    "last_failed": e.get("created_at"),
                }
            else:
                labels_for_question[label]["last_failed"] = e.get("created_at")

            occurrences = labels_for_combo.setdefault(label, [])
            if not any(o[0] == q_norm for o in occurrences):
                occurrences.append((q_norm, q_text, e.get("created_at")))

    # Newest improvement first.
    improvements.sort(key=lambda d: d.get("improved_at") or "", reverse=True)
    return {"improvements": improvements, "improved_keys": improved_keys}


def aggregate_open_weaknesses(entries: List[dict],
                              limit: int = 5) -> List[dict]:
    """Return ranked, deduped *open* (unresolved) weakness labels for adaptive
    targeting.

    A label is considered "open" if it has been flagged on at least one
    attempt and has NOT yet met the strict resolution criterion in
    ``compute_weakness_journey`` (same-question re-attempt that drops the
    label with a positive verdict).

    Ranking score combines:
      • frequency  — how many distinct attempts flagged the label
      • recency    — how recently it was flagged (newer = higher weight)
      • severity   — extra weight if the most-recent attempt on the source
        question was 'incorrect' rather than 'partially_correct'.

    The returned list is sorted highest-priority first and truncated to
    ``limit``. Each element is::

        {
            "label": str,
            "count": int,                 # number of attempts that flagged it
            "last_seen": str,             # ISO timestamp of latest occurrence
            "source_questions": List[str] # distinct questions where flagged
        }
    """
    if not entries:
        return []

    journey = compute_weakness_journey(entries)
    improved_keys = journey["improved_keys"]

    entries_asc = _canonicalise_entries(entries)
    # label -> aggregate info
    open_map: Dict[str, dict] = {}

    for e in entries_asc:
        goal = (e.get("goal") or "").strip()
        subject = (e.get("subject") or "").strip()
        topics_key = (e.get("topics_key") or "").strip()
        q_text = e.get("question_text") or ""
        q_norm = _norm_q(q_text)
        created_at = e.get("created_at") or ""
        analysis = e.get("analysis") or {}
        verdict = (analysis.get("verdict") or "").strip().lower()
        labels = [
            (w or "").strip()
            for w in (analysis.get("weaknesses") or [])
            if (w or "").strip()
        ]
        combo = (goal, subject, topics_key)

        for label in labels:
            # Skip labels already resolved on this specific question.
            if combo + (label, q_norm) in improved_keys:
                continue
            info = open_map.setdefault(label, {
                "label": label,
                "count": 0,
                "last_seen": "",
                "last_verdict": "",
                "source_questions": [],
                "source_questions_norm": set(),
            })
            info["count"] += 1
            if created_at > info["last_seen"]:
                info["last_seen"] = created_at
                info["last_verdict"] = verdict
            if q_norm and q_norm not in info["source_questions_norm"]:
                info["source_questions_norm"].add(q_norm)
                info["source_questions"].append(q_text)

    if not open_map:
        return []

    # Recency rank: most-recent occurrence => highest weight.
    sorted_by_recency = sorted(
        open_map.values(), key=lambda d: d["last_seen"], reverse=True,
    )
    recency_rank = {d["label"]: i for i, d in enumerate(sorted_by_recency)}
    n = len(open_map)

    def _score(d: dict) -> float:
        # Higher is better.
        recency_weight = (n - recency_rank[d["label"]]) / max(n, 1)
        severity_weight = 1.25 if d["last_verdict"] == "incorrect" else 1.0
        return d["count"] * 1.0 + recency_weight * 2.0 * severity_weight

    ranked = sorted(open_map.values(), key=_score, reverse=True)
    out: List[dict] = []
    for d in ranked[:limit]:
        out.append({
            "label": d["label"],
            "count": d["count"],
            "last_seen": d["last_seen"],
            "source_questions": d["source_questions"],
        })
    return out


def delete_weaknesses(username: str, weakness_ids: List[int]):
    """Delete specific weakness entries by ID, scoped to a username."""
    if not weakness_ids:
        return
    conn = get_connection()
    placeholders = ",".join("?" for _ in weakness_ids)
    conn.execute(
        f"DELETE FROM user_weaknesses WHERE username=? AND id IN ({placeholders})",
        [username] + weakness_ids,
    )
    conn.commit()
    conn.close()


def delete_all_weaknesses(username: str):
    """Wipe the entire learning profile for a user."""
    conn = get_connection()
    conn.execute("DELETE FROM user_weaknesses WHERE username=?", (username,))
    conn.commit()
    conn.close()


def save_last_generation(username: str, goal: str, subject: str,
                         topics: List[str], questions: List[str],
                         scores: List[float] | None = None, meta: List[dict] | None = None):
    """Upsert the most recent generated batch so the user can return to it via GET."""
    conn = get_connection()
    now = datetime.utcnow().isoformat() + "Z"
    payload = {"questions": questions, "scores": scores or [], "meta": meta or []}
    conn.execute(
        "INSERT INTO last_generation (username, goal, subject, topics, questions_json, created_at) "
        "VALUES (?, ?, ?, ?, ?, ?) "
        "ON CONFLICT(username) DO UPDATE SET "
        "goal=excluded.goal, subject=excluded.subject, topics=excluded.topics, "
        "questions_json=excluded.questions_json, created_at=excluded.created_at",
        (username, goal, subject, ",".join(topics),
         json.dumps(payload, ensure_ascii=False), now),
    )
    conn.commit()
    conn.close()


def get_last_generation(username: str) -> dict | None:
    """Fetch the most recent generated batch for this user, or None."""
    conn = get_connection()
    row = conn.execute(
        "SELECT * FROM last_generation WHERE username=?", (username,),
    ).fetchone()
    conn.close()
    if not row:
        return None
    d = dict(row)
    raw = json.loads(d.pop("questions_json"))
    # Backward-compat: old rows stored a plain list of question strings.
    if isinstance(raw, list):
        d["questions"] = raw
        d["scores"] = []
    else:
        d["questions"] = raw.get("questions", [])
        d["scores"] = raw.get("scores", [])
        d["meta"] = raw.get("meta", [])
    return d


def get_seen_questions(username: str, goal: str, subject: str) -> List[str]:
    """Return all previously generated question texts for this user+goal+subject."""
    conn = get_connection()
    rows = conn.execute(
        "SELECT question_text FROM seen_questions WHERE username=? AND goal=? AND subject=? "
        "ORDER BY id DESC LIMIT 40",
        (username, goal, subject),
    ).fetchall()
    conn.close()
    return [row["question_text"] for row in rows]


def store_questions(username: str, goal: str, subject: str, questions: List[str]):
    """Store newly generated questions for a user."""
    conn = get_connection()
    now = datetime.utcnow().isoformat() + "Z"
    conn.executemany(
        "INSERT INTO seen_questions (username, goal, subject, question_text, created_at) VALUES (?, ?, ?, ?, ?)",
        [(username, goal, subject, q, now) for q in questions],
    )
    conn.commit()
    conn.close()


def get_user_stats(username: str) -> dict:
    """Return a summary of questions generated per goal+subject for a user."""
    conn = get_connection()
    rows = conn.execute(
        "SELECT goal, subject, COUNT(*) as cnt FROM seen_questions WHERE username=? GROUP BY goal, subject",
        (username,),
    ).fetchall()
    conn.close()
    return {f"{r['goal']} / {r['subject']}": r["cnt"] for r in rows}


def get_user_history(username: str) -> List[dict]:
    """Return all questions for a user, newest first."""
    conn = get_connection()
    rows = conn.execute(
        "SELECT id, goal, subject, question_text, created_at FROM seen_questions WHERE username=? ORDER BY created_at DESC",
        (username,),
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def get_profile_question_number(username: str, question_text: str) -> int:
    """Return this question's 1-based position in the user's generated history."""
    target = _norm_q(question_text)
    conn = get_connection()
    rows = conn.execute(
        "SELECT question_text FROM seen_questions WHERE username=? ORDER BY id",
        (username,),
    ).fetchall()
    conn.close()
    question_number = 0
    for index, row in enumerate(rows, start=1):
        if _norm_q(row["question_text"]) == target:
            question_number = index
    return question_number or len(rows) + 1


def delete_questions(username: str, question_ids: List[int]):
    """Delete specific questions by ID, scoped to a username for safety."""
    if not question_ids:
        return
    conn = get_connection()
    placeholders = ",".join("?" for _ in question_ids)
    conn.execute(
        f"DELETE FROM seen_questions WHERE username=? AND id IN ({placeholders})",
        [username] + question_ids,
    )
    conn.commit()
    conn.close()


# Auto-initialize on import
init_db()



# ═════════════════════════════════════════════════════════════════════════════
# Guest profiles, analysis updates, topic mastery, survey storage
# ═════════════════════════════════════════════════════════════════════════════

import secrets as _secrets


def create_guest(nickname: str = "") -> str:
    """Create a guest profile and return its unique username (e.g. 'Asha-4f9a1c')."""
    nick = _re.sub(r"[^A-Za-z0-9 _-]+", "", (nickname or "").strip())[:20].strip().replace(" ", "_") or "Student"
    now = datetime.utcnow().isoformat() + "Z"
    conn = get_connection()
    for _ in range(5):
        username = f"{nick}-{_secrets.token_hex(3)}"
        try:
            conn.execute("INSERT INTO users (username, display_name, created_at, last_seen) VALUES (?,?,?,?)",
                         (username, nick, now, now))
            conn.commit()
            conn.close()
            return username
        except sqlite3.IntegrityError:
            continue
    conn.close()
    raise RuntimeError("could not allocate a guest profile")


def user_exists(username: str) -> bool:
    if username in USERS:
        return True
    conn = get_connection()
    row = conn.execute("SELECT 1 FROM users WHERE username=?", (username,)).fetchone()
    conn.close()
    return bool(row)


def touch_user(username: str):
    conn = get_connection()
    conn.execute("UPDATE users SET last_seen=? WHERE username=?", (datetime.utcnow().isoformat() + "Z", username))
    conn.commit()
    conn.close()


def update_weakness_analysis(weakness_id: int, username: str, analysis: dict):
    """Replace the stored analysis (used by 'fix my transcription and re-grade')."""
    conn = get_connection()
    conn.execute(
        "UPDATE user_weaknesses SET analysis_json=?, detailed_solution_html=NULL WHERE id=? AND username=?",
        (json.dumps(analysis, ensure_ascii=False), weakness_id, username),
    )
    conn.commit()
    conn.close()


_VERDICT_SCORE = {"correct": 1.0, "partially_correct": 0.5, "incorrect": 0.0}


def compute_topic_mastery(entries: List[dict]) -> List[dict]:
    """Per-topic mastery from graded attempts.

    mastery  = recency-weighted (EWMA, alpha=.5) score; correct=1, partial=.5, incorrect=0.
    'unreadable' / 'uncertain' attempts are ignored - they say nothing about the student.
    """
    from agents.labels import dedupe  # local import: avoids a cycle at module load
    per_topic: Dict[str, dict] = {}
    for e in sorted(entries, key=lambda x: x.get("created_at", "")):
        a = e.get("analysis") or {}
        v = (a.get("verdict") or "").strip().lower()
        if v not in _VERDICT_SCORE:
            continue
        sc = _VERDICT_SCORE[v]
        topics = [t.strip().lower() for t in (e.get("topics") or "").split(",") if t.strip()] or ["(general)"]
        for t in topics:
            d = per_topic.setdefault(t, {"topic": t, "scores": [], "subject": e.get("subject", ""),
                                         "goal": e.get("goal", ""), "last": "", "weaknesses": []})
            d["scores"].append(sc)
            d["last"] = e.get("created_at", "")
            d["weaknesses"] += [w for w in (a.get("weaknesses") or []) if w]
    out = []
    for d in per_topic.values():
        m = None
        for sc in d["scores"]:
            m = sc if m is None else 0.5 * sc + 0.5 * m
        n = len(d["scores"])
        prev = sum(d["scores"][:-3]) / max(len(d["scores"][:-3]), 1) if n > 3 else None
        recent = sum(d["scores"][-3:]) / len(d["scores"][-3:])
        trend = "up" if prev is not None and recent > prev + 0.1 else "down" if prev is not None and recent < prev - 0.1 else "flat"
        level = "new" if n < 2 else "weak" if m < 0.4 else "building" if m < 0.75 else "strong"
        out.append({"topic": d["topic"], "subject": d["subject"], "goal": d["goal"], "attempts": n,
                    "mastery": round(m or 0.0, 2), "level": level, "trend": trend, "last": d["last"],
                    "top_weaknesses": dedupe(d["weaknesses"])[:3]})
    out.sort(key=lambda x: (x["mastery"], -x["attempts"]))
    return out


def get_overview(entries: List[dict]) -> dict:
    graded = [e for e in entries if ((e.get("analysis") or {}).get("verdict") or "") in _VERDICT_SCORE]
    n = len(graded)
    correct = sum(1 for e in graded if e["analysis"]["verdict"] == "correct")
    days = sorted({(e.get("created_at") or "")[:10] for e in entries if e.get("created_at")}, reverse=True)
    streak, prev = 0, None
    for d in days:
        try:
            cur = datetime.fromisoformat(d)
        except ValueError:
            break
        if prev is None or (prev - cur).days == 1:
            streak += 1
            prev = cur
        else:
            break
    return {"graded": n, "correct": correct, "accuracy": round(correct / n, 2) if n else None,
            "attempts": len(entries), "streak_days": streak}


def pick_focus_topics(entries: List[dict], limit: int = 3) -> List[str]:
    """Weakest topics first (needs >=1 graded attempt); used by 'Practise my weak spots'."""
    m = [t for t in compute_topic_mastery(entries) if t["level"] in {"weak", "building", "new"}]
    return [t["topic"] for t in m[:limit]]


def save_survey_response(kind: str, payload: dict) -> int:
    conn = get_connection()
    cur = conn.execute("INSERT INTO survey_responses (kind, payload_json, created_at) VALUES (?,?,?)",
                       (kind, json.dumps(payload, ensure_ascii=False), datetime.utcnow().isoformat() + "Z"))
    conn.commit()
    rid = cur.lastrowid
    conn.close()
    return rid


def get_survey_responses(kind: str | None = None) -> List[dict]:
    conn = get_connection()
    if kind:
        rows = conn.execute("SELECT * FROM survey_responses WHERE kind=? ORDER BY id", (kind,)).fetchall()
    else:
        rows = conn.execute("SELECT * FROM survey_responses ORDER BY id").fetchall()
    conn.close()
    out = []
    for r in rows:
        d = dict(r)
        d["payload"] = json.loads(d.pop("payload_json"))
        out.append(d)
    return out
