"""Signed cookies, rate limiting and an in-memory job board for long-running AI work."""

import base64
import hashlib
import hmac
import os
import secrets
import threading
import time
import uuid
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from typing import Callable, Deque, Dict, Optional

from db import DATA_DIR


# ── signing key ──────────────────────────────────────────────────────────────

def _load_secret() -> bytes:
    env = os.environ.get("JEEQGEN_SECRET", "").strip()
    if env:
        return env.encode()
    admin = os.environ.get("JEEQGEN_ADMIN_KEY", "").strip()
    if admin:                                       # stable across restarts of an ephemeral host
        return hashlib.sha256(b"jeeqgen-cookie-v1:" + admin.encode()).hexdigest().encode()
    path = os.path.join(DATA_DIR, ".secret")
    try:
        os.makedirs(DATA_DIR, exist_ok=True)
        if os.path.exists(path):
            return open(path, "rb").read().strip()
        key = secrets.token_hex(32).encode()
        with open(path, "wb") as f:
            f.write(key)
        return key
    except OSError:
        return secrets.token_hex(32).encode()          # ephemeral: sessions reset on restart


_SECRET = _load_secret()


def sign(value: str) -> str:
    raw = base64.urlsafe_b64encode(value.encode()).decode().rstrip("=")
    mac = hmac.new(_SECRET, raw.encode(), hashlib.sha256).hexdigest()[:32]
    return f"{raw}.{mac}"


def unsign(token: str) -> Optional[str]:
    try:
        raw, mac = (token or "").rsplit(".", 1)
        good = hmac.new(_SECRET, raw.encode(), hashlib.sha256).hexdigest()[:32]
        if not hmac.compare_digest(mac, good):
            return None
        return base64.urlsafe_b64decode(raw + "=" * (-len(raw) % 4)).decode()
    except Exception:
        return None


# ── rate limiting ────────────────────────────────────────────────────────────

LIMITS = {   # action -> (max calls, per seconds); override with JEEQGEN_RATE_<ACTION>=n
    "generate": (8, 3600), "submit": (20, 3600), "solve": (30, 3600),
    "quick": (200, 3600), "regrade": (20, 3600), "hint": (200, 3600), "survey": (5, 3600),
}
_hits: Dict[str, Deque[float]] = defaultdict(deque)
_lock = threading.Lock()


def check_rate(action: str, key: str) -> Optional[int]:
    """Return None if allowed, else the number of seconds until the next call is allowed."""
    n, per = LIMITS[action]
    env = os.environ.get(f"JEEQGEN_RATE_{action.upper()}")
    if env and env.isdigit():
        n = int(env)
    now = time.time()
    with _lock:
        q = _hits[f"{action}:{key}"]
        while q and now - q[0] > per:
            q.popleft()
        if len(q) >= n:
            return int(per - (now - q[0])) + 1
        q.append(now)
    return None


# ── job board ────────────────────────────────────────────────────────────────

_pool = ThreadPoolExecutor(max_workers=int(os.environ.get("JEEQGEN_WORKERS", "6")))
_jobs: Dict[str, dict] = {}
_jobs_lock = threading.Lock()


class Job:
    def __init__(self, owner: str, stages: list):
        self.id = uuid.uuid4().hex[:16]
        self.owner = owner
        self.stages = stages            # [(key, label)]
        self.stage = stages[0][0]
        self.status = "running"         # running | done | error
        self.result: dict = {}
        self.error = ""
        self.created = time.time()

    def set_stage(self, key: str):
        self.stage = key

    def public(self) -> dict:
        idx = next((i for i, (k, _) in enumerate(self.stages) if k == self.stage), 0)
        return {
            "id": self.id, "status": self.status, "stage": self.stage,
            "stages": [{"key": k, "label": l} for k, l in self.stages], "stage_index": idx,
            "result": self.result if self.status == "done" else {}, "error": self.error,
            "elapsed": int(time.time() - self.created),
        }


def start_job(owner: str, stages: list, fn: Callable[[Job], dict]) -> Job:
    job = Job(owner, stages)
    with _jobs_lock:
        for jid in [j for j, v in _jobs.items() if time.time() - v["job"].created > 3600]:
            _jobs.pop(jid, None)
        _jobs[job.id] = {"job": job}

    def run():
        try:
            job.result = fn(job) or {}
            job.status = "done"
        except Exception as exc:                          # noqa: BLE001
            import traceback; traceback.print_exc()
            job.status = "error"
            job.error = getattr(exc, "user_message", None) or str(exc) or exc.__class__.__name__
    import contextvars
    _pool.submit(contextvars.copy_context().run, run)     # keep the request's metering context
    return job


def active_jobs() -> int:
    with _jobs_lock:
        return sum(1 for v in _jobs.values() if v["job"].status == "running")


def get_job(job_id: str, owner: str) -> Optional[Job]:
    with _jobs_lock:
        v = _jobs.get(job_id)
    if not v or v["job"].owner != owner:
        return None
    return v["job"]
