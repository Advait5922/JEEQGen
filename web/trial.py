"""
Live-trial gating for JEEQ Gen.

A visitor who arrives from GrowthGap's "try it live" button becomes a *trial*
session with a small budget:
  - up to TRIAL_GEN (2) question-set generations
  - up to TRIAL_ATTEMPT (4) graded attempts (handwritten submit / typed check / re-grade)
  - full step-by-step solutions are off entirely
Anything else that would hit the LLM is gently refused with the owner's email.

State is per guest-username, stored in a tiny SQLite table so it survives across
the request/redirect flow. Non-trial users are never affected.
"""
import os, sqlite3, time, threading

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.environ.get("JEEQGEN_DATA_DIR", "").strip() or os.path.join(_ROOT, "data")
os.makedirs(DATA_DIR, exist_ok=True)
DB_PATH = os.path.join(DATA_DIR, "trial.db")

GEN_CAP = int(os.environ.get("TRIAL_GEN", "2"))
ATTEMPT_CAP = int(os.environ.get("TRIAL_ATTEMPT", "4"))
CONTACT = os.environ.get("TRIAL_CONTACT", "akshatsinghakshat77@gmail.com")

_lock = threading.Lock()


def _con():
    con = sqlite3.connect(DB_PATH, timeout=10)
    con.execute("PRAGMA journal_mode=WAL")
    con.execute("""CREATE TABLE IF NOT EXISTS trial(
        username TEXT PRIMARY KEY, gen INT DEFAULT 0, attempt INT DEFAULT 0, started REAL)""")
    return con


def start(username: str):
    """Mark a username as a trial session (idempotent)."""
    with _lock:
        con = _con()
        con.execute("INSERT OR IGNORE INTO trial(username,gen,attempt,started) VALUES(?,?,?,?)",
                    (username, 0, 0, time.time()))
        con.commit(); con.close()


def is_trial(username: str) -> bool:
    if not username:
        return False
    con = _con()
    row = con.execute("SELECT 1 FROM trial WHERE username=?", (username,)).fetchone()
    con.close()
    return row is not None


def state(username: str):
    con = _con()
    row = con.execute("SELECT gen,attempt FROM trial WHERE username=?", (username,)).fetchone()
    con.close()
    gen, att = (row or (0, 0))
    return {"gen_used": gen, "gen_cap": GEN_CAP, "gen_left": max(0, GEN_CAP - gen),
            "attempt_used": att, "attempt_cap": ATTEMPT_CAP, "attempt_left": max(0, ATTEMPT_CAP - att)}


def _consume(username: str, column: str, cap: int) -> bool:
    """Atomically increment a counter if under the cap. Returns True if allowed."""
    with _lock:
        con = _con()
        row = con.execute(f"SELECT {column} FROM trial WHERE username=?", (username,)).fetchone()
        if row is None:
            con.close(); return True            # not a trial user -> never blocked here
        if row[0] >= cap:
            con.close(); return False
        con.execute(f"UPDATE trial SET {column}={column}+1 WHERE username=?", (username,))
        con.commit(); con.close()
        return True


# ---- messages ----
def _msg_caps():
    return (f"That's the end of your free JEEQ Gen trial \U0001f64f  "
            f"You've used your {GEN_CAP} question sets and {ATTEMPT_CAP} graded attempts. "
            f"If you'd like to keep going with full access, email {CONTACT} and I'll set you up.")

def _msg_solutions():
    return (f"Full step-by-step solutions are part of full JEEQ Gen access \U0001f64f  "
            f"If you'd like them, email {CONTACT} and I'll get you set up.")

def _msg_other():
    return (f"That feature needs full JEEQ Gen access \U0001f64f  "
            f"If you're interested, email {CONTACT} and I'll set you up.")


def check(action: str, username: str):
    """Return (allowed, message). message is set only when blocked.
    action: 'generate' | 'attempt' | 'solve' | 'other'."""
    if not is_trial(username):
        return True, None
    if action == "generate":
        return (True, None) if _consume(username, "gen", GEN_CAP) else (False, _msg_caps())
    if action == "attempt":
        return (True, None) if _consume(username, "attempt", ATTEMPT_CAP) else (False, _msg_caps())
    if action == "solve":
        return False, _msg_solutions()
    return False, _msg_other()
