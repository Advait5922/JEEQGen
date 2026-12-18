"""
Anonymous engagement analytics: "how much time does a user spend on what, inside JEEQGen".

Privacy by design (this is the ONLY user-monitoring JEEQGen does):
  * No screen/video recording, no location, no contacts, no device fingerprint, no IP stored here.
  * The "session" key is the anonymous guest nickname-id the student already chose, or an ephemeral
    per-tab id - never a real-world identity.
  * The browser sends only aggregates: seconds of *engaged* time per screen (paused when the tab is
    hidden) and counts of feature uses. A short notice + one-tap opt-out is shown on first visit.

Everything lands in the same usage DB and is read by Work Console's Engagement tab.
"""
import json
import time
from collections import defaultdict

from web.metering import _conn        # same SQLite file (usage.db), WAL mode

SCREENS = {"Home", "Questions", "Analysis", "Profile", "History", "Solution", "Surveys", "Other"}
FEATURES = {"hint", "quick_check", "full_solution", "upload", "analyze", "generate", "smart_practice",
            "regrade", "reveal_answer", "practise_weakest"}
_MAX_SECONDS = 6 * 3600       # ignore absurd single-beacon values (left-open tab etc.)


def init():
    with _conn() as c:
        c.execute("""CREATE TABLE IF NOT EXISTS engagement (
            id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL NOT NULL, session TEXT, kind TEXT, name TEXT,
            seconds REAL DEFAULT 0, count INTEGER DEFAULT 0, goal TEXT, subject TEXT)""")
        c.execute("CREATE INDEX IF NOT EXISTS ix_eng_ts ON engagement(ts)")


def record(session: str, payload: dict):
    """payload = {screens:{name:seconds}, events:{feature:count}, goal, subject}. Values are deltas."""
    session = (str(session) or "anon")[:64]
    goal = str(payload.get("goal") or "")[:30]
    subject = str(payload.get("subject") or "")[:30]
    rows = []
    now = time.time()
    screens = payload.get("screens") or {}
    events = payload.get("events") or {}
    if isinstance(screens, dict):
        for name, secs in list(screens.items())[:12]:
            try:
                secs = float(secs)
            except (TypeError, ValueError):
                continue
            if secs <= 0 or secs > _MAX_SECONDS:
                continue
            nm = name if name in SCREENS else "Other"
            rows.append((now, session, "screen", nm, round(secs, 1), 0, goal, subject))
    if isinstance(events, dict):
        for name, n in list(events.items())[:20]:
            try:
                n = int(n)
            except (TypeError, ValueError):
                continue
            if n <= 0 or n > 1000 or name not in FEATURES:
                continue
            rows.append((now, session, "feature", name, 0, n, goal, subject))
    if not rows:
        return 0
    with _conn() as c:
        c.executemany("INSERT INTO engagement(ts,session,kind,name,seconds,count,goal,subject) VALUES(?,?,?,?,?,?,?,?)", rows)
    return len(rows)


def summary(days: int = 30) -> dict:
    since = time.time() - max(1, min(days, 365)) * 86400
    with _conn() as c:
        tot = c.execute("""SELECT COUNT(DISTINCT session) sessions, COALESCE(SUM(seconds),0) secs
            FROM engagement WHERE ts>=? AND kind='screen'""", (since,)).fetchone()
        sessions, secs = tot["sessions"], tot["secs"]
        by_screen = [dict(r) for r in c.execute("""SELECT name, COALESCE(SUM(seconds),0) secs,
            COUNT(DISTINCT session) sessions FROM engagement WHERE ts>=? AND kind='screen'
            GROUP BY name ORDER BY secs DESC""", (since,))]
        by_feature = [dict(r) for r in c.execute("""SELECT name, COALESCE(SUM(count),0) uses,
            COUNT(DISTINCT session) sessions FROM engagement WHERE ts>=? AND kind='feature'
            GROUP BY name ORDER BY uses DESC""", (since,))]
        by_topic = [dict(r) for r in c.execute("""SELECT COALESCE(NULLIF(subject,''),'(unset)') subject,
            COALESCE(SUM(seconds),0) secs FROM engagement WHERE ts>=? AND kind='screen' AND subject<>''
            GROUP BY subject ORDER BY secs DESC LIMIT 8""", (since,))]
        # per-session total engaged time, to report a median that outliers don't distort
        per = [r[0] for r in c.execute("""SELECT SUM(seconds) s FROM engagement WHERE ts>=? AND kind='screen'
            GROUP BY session HAVING s>0 ORDER BY s""", (since,))]
        daily = [dict(r) for r in c.execute("""SELECT strftime('%Y-%m-%d', ts, 'unixepoch') d,
            COUNT(DISTINCT session) sessions, COALESCE(SUM(seconds),0) secs FROM engagement
            WHERE ts>=? AND kind='screen' GROUP BY d ORDER BY d""", (since,))]
    median = per[len(per) // 2] if per else 0
    # a simple practice funnel: of sessions that generated, how many attempted / uploaded / reviewed
    def sess_with(kind, name):
        with _conn() as c:
            return {r[0] for r in c.execute("SELECT DISTINCT session FROM engagement WHERE ts>=? AND kind=? AND name=?",
                                            (since, kind, name))}
    gen = sess_with("feature", "generate") | sess_with("feature", "smart_practice")
    attempt = sess_with("feature", "quick_check") | sess_with("feature", "upload")
    upload = sess_with("feature", "upload")
    review = sess_with("screen", "Analysis")
    funnel = [("Generated a set", len(gen)), ("Tried an answer", len(gen & attempt)),
              ("Uploaded working", len(gen & upload)), ("Read the analysis", len(gen & review))]
    return {
        "sessions": sessions, "total_seconds": secs,
        "avg_session_s": (secs / sessions) if sessions else 0, "median_session_s": median,
        "by_screen": by_screen, "by_feature": by_feature, "by_topic": by_topic,
        "daily": daily, "funnel": funnel,
    }
