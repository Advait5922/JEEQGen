"""
Usage metering, money, limits - the data behind the Work Console monitor.

Every model call (success or failure) becomes one row in usage.db:
    who (user), what (operation, e.g. "Grade photo"), where (stage, e.g. "Read handwriting"),
    model, tokens (input / cached / output / reasoning), cost in USD, latency, error.

Costs are computed from a per-model price table (USD per 1M tokens, editable in Work Console).
Limits (all optional, editable live in Work Console): pause switch, daily $ cap, monthly $ cap,
per-student daily $ cap. They are enforced *before* each call via config.llm.LIMIT_GUARDS.

Honest caveat surfaced in the UI: OpenAI exposes no "remaining credit" endpoint for a normal
API key. Remaining credit = the balance you type in Work Console minus what JEEQGen spent since then;
the real org-wide bill comes from OpenAI's Costs API when an OPENAI_ADMIN_KEY is configured.
"""
import json
import os
import re
import sqlite3
import threading
import time
import urllib.request
from collections import deque
from datetime import datetime, timedelta, timezone

from config.llm import BudgetExceeded, LIMIT_GUARDS, MODEL_ROUTER, USAGE_CTX, USAGE_HOOKS, budget_status, role_model
from db.operations import DATA_DIR

USAGE_DB = os.path.join(DATA_DIR, "usage.db")

# USD per 1M tokens: (input, cached input, output). Standard tier, from OpenAI's pricing page, Dec 2026.
DEFAULT_PRICES = {
    "gpt-5.4-mini": [0.75, 0.075, 4.50],
    "gpt-5.4": [2.50, 0.25, 15.00],
    "gpt-5.5": [5.00, 0.50, 30.00],
    "gpt-4.1": [2.00, 0.50, 8.00],
    "gpt-4o": [2.50, 1.25, 10.00],
    # DeepInfra open models (Dec 2026 list prices); cached == input (no prompt cache on these).
    "Qwen/Qwen2.5-72B-Instruct": [0.36, 0.36, 0.40],
    "Qwen/Qwen2.5-VL-32B-Instruct": [0.20, 0.20, 0.60],
    "Qwen/Qwen2.5-7B-Instruct": [0.04, 0.04, 0.10],
    "deepseek-ai/DeepSeek-V3": [0.32, 0.32, 0.89],   # strong question writer/auditor
}
DEFAULT_SETTINGS = {
    "paused": False,
    "daily_usd_cap": 3.00,          # whole app, per UTC day
    "monthly_usd_cap": 15.00,       # whole app, per calendar month (UTC)
    "user_daily_usd_cap": 1.00,     # one student, per UTC day (a JEE Advanced set costs ~$0.30 with gpt-5.4)
    "alert_pct": 80,                # Work Console turns amber above this share of a cap
    "balance_usd": None,            # prepaid balance you saw on the provider's dashboard ...
    "balance_set_at": None,         # ... and when (ISO). Remaining = balance - spend since then
    "balance_provider": "",         # which provider that balance belongs to (so only its spend is subtracted)
    "balance_label": "",            # display name, e.g. "DeepInfra"
    "usd_inr": 95.0,
    "prices": DEFAULT_PRICES,
    "generator_model": "",          # "" = server default (LLM_GENERATOR); e.g. gpt-5.5 for better JEE Advanced sets
    "auditor_model": "",            # "" = server default (LLM_AUDITOR)
    "anim_month_usd_budget": 5.00,  # "Watch the scenario" clips: GPU + scene writing, per calendar month; 0 = no limit
    "colab_cu_balance": None,       # compute units you saw in Colab ...
    "colab_cu_balance_set_at": None,  # ... and when; Maruti subtracts what clips used since
    "animator_worker_url": "",      # Colab GPU worker (pasted from the Serve notebook); "" = none
    "animator_worker_token": "",
}

OPERATIONS = {   # request path prefix -> operation name shown in Work Console
    "/generate": "Generate set", "/smart-practice": "Smart practice", "/submit-solution": "Grade photo",
    "/regrade": "Re-grade", "/solve-detailed": "Worked solution", "/solve": "Worked solution",
    "/quick-check": "Typed-answer check", "/hint": "Hint", "/maruti/api/probe": "Credit probe",
}

_lock = threading.Lock()
_recent = deque(maxlen=300)          # newest events for the live feed
_state = {"day": None, "month": None, "day_usd": 0.0, "month_usd": 0.0, "user_day": {}, "settings": None,
          "credit": {"status": "unknown", "checked_at": None, "detail": ""}}
_started = time.time()


# ── storage ──────────────────────────────────────────────────────────────────

def _conn():
    os.makedirs(DATA_DIR, exist_ok=True)
    c = sqlite3.connect(USAGE_DB, timeout=15)
    c.row_factory = sqlite3.Row
    c.execute("PRAGMA journal_mode=WAL")
    return c


def init():
    with _conn() as c:
        c.execute("""CREATE TABLE IF NOT EXISTS usage_events (
            id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL NOT NULL, op TEXT, stage TEXT, user TEXT,
            provider TEXT, model TEXT, prompt_tokens INTEGER, cached_tokens INTEGER, completion_tokens INTEGER,
            reasoning_tokens INTEGER, cost_usd REAL, latency_ms INTEGER, ok INTEGER, error TEXT)""")
        c.execute("CREATE INDEX IF NOT EXISTS ix_usage_ts ON usage_events(ts)")
        cols = {r[1] for r in c.execute("PRAGMA table_info(usage_events)")}
        if "req" not in cols:                       # one id per student action (request), to price whole actions
            c.execute("ALTER TABLE usage_events ADD COLUMN req TEXT")
        c.execute("CREATE TABLE IF NOT EXISTS settings (k TEXT PRIMARY KEY, v TEXT NOT NULL)")
    _reload_totals()
    if _hook not in USAGE_HOOKS:
        USAGE_HOOKS.append(_hook)
    if _guard not in LIMIT_GUARDS:
        LIMIT_GUARDS.append(_guard)


def get_settings() -> dict:
    with _lock:
        if _state["settings"] is not None:
            return json.loads(json.dumps(_state["settings"]))
    s = json.loads(json.dumps(DEFAULT_SETTINGS))
    with _conn() as c:
        for r in c.execute("SELECT k, v FROM settings"):
            try:
                s[r["k"]] = json.loads(r["v"])
            except Exception:
                pass
    for m, p in DEFAULT_PRICES.items():           # new default models appear without wiping edits
        s["prices"].setdefault(m, p)
    MODEL_ROUTER["generator"] = s.get("generator_model") or ""
    MODEL_ROUTER["auditor"] = s.get("auditor_model") or ""
    with _lock:
        _state["settings"] = s
    return json.loads(json.dumps(s))


def update_settings(patch: dict) -> dict:
    allowed = set(DEFAULT_SETTINGS)
    clean = {}
    for k, v in (patch or {}).items():
        if k not in allowed:
            continue
        if k == "paused":
            v = bool(v)
        elif k in {"daily_usd_cap", "monthly_usd_cap", "user_daily_usd_cap", "balance_usd", "usd_inr", "alert_pct",
                   "anim_month_usd_budget", "colab_cu_balance"}:
            v = None if v in (None, "") else max(0.0, float(v))
        elif k == "prices":
            v = {str(m)[:60]: [max(0.0, float(x)) for x in list(p)[:3]] for m, p in dict(v).items() if len(list(p)) >= 3}
        elif k in {"balance_set_at", "balance_provider", "balance_label"}:
            v = str(v)[:40] if v else ""
        elif k == "colab_cu_balance_set_at":
            v = str(v)[:40] if v else None
        elif k == "animator_worker_url":
            v = str(v or "").strip().rstrip("/")[:200]
            v = v if v.startswith("https://") else ""
        elif k == "animator_worker_token":
            v = re.sub(r"[^A-Za-z0-9._-]", "", str(v or ""))[:120]
        elif k in {"generator_model", "auditor_model"}:
            v = re.sub(r"[^A-Za-z0-9._:/-]", "", str(v or ""))[:60]
        clean[k] = v
    if "balance_usd" in clean and "balance_set_at" not in clean:
        clean["balance_set_at"] = datetime.now(timezone.utc).isoformat()
        if "balance_provider" not in clean:            # tie the balance to whatever provider is live now
            from config.llm import LLM_PROVIDER
            clean["balance_provider"] = LLM_PROVIDER
        if "balance_label" not in clean:
            from config.llm import LLM_PROVIDER
            clean["balance_label"] = {"custom": "DeepInfra", "lmstudio": "local", "openai": "OpenAI",
                                      "groq": "Groq", "gemini": "Gemini"}.get(LLM_PROVIDER, LLM_PROVIDER)
    if "colab_cu_balance" in clean and "colab_cu_balance_set_at" not in clean:
        clean["colab_cu_balance_set_at"] = datetime.now(timezone.utc).isoformat()
    with _conn() as c:
        for k, v in clean.items():
            c.execute("INSERT INTO settings(k, v) VALUES(?, ?) ON CONFLICT(k) DO UPDATE SET v=excluded.v", (k, json.dumps(v)))
    with _lock:
        _state["settings"] = None
    return get_settings()


# ── cost & recording ─────────────────────────────────────────────────────────

def price_for(model: str, prices: dict):
    if model in prices:
        return prices[model]
    best = max((m for m in prices if model.startswith(m)), key=len, default=None)   # gpt-5.4-mini-2026-... etc.
    return prices.get(best) if best else None


def cost_usd(model: str, pt: int, cached: int, ct: int, prices: dict | None = None) -> float:
    p = price_for(model, prices or get_settings()["prices"])
    if not p:
        return 0.0
    fresh = max(0, pt - cached)
    return (fresh * p[0] + cached * p[1] + ct * p[2]) / 1e6


def _day_month(ts: float):
    d = datetime.fromtimestamp(ts, timezone.utc)
    return d.strftime("%Y-%m-%d"), d.strftime("%Y-%m")


def _reload_totals():
    now = time.time()
    day, month = _day_month(now)
    d0 = datetime.strptime(day, "%Y-%m-%d").replace(tzinfo=timezone.utc).timestamp()
    m0 = datetime.strptime(month + "-01", "%Y-%m-%d").replace(tzinfo=timezone.utc).timestamp()
    with _conn() as c:
        month_usd = c.execute("SELECT COALESCE(SUM(cost_usd),0) FROM usage_events WHERE ts>=?", (m0,)).fetchone()[0]
        day_usd = c.execute("SELECT COALESCE(SUM(cost_usd),0) FROM usage_events WHERE ts>=?", (d0,)).fetchone()[0]
        users = {r[0]: r[1] for r in c.execute("SELECT user, SUM(cost_usd) FROM usage_events WHERE ts>=? GROUP BY user", (d0,))}
        recent = [dict(r) for r in c.execute("SELECT * FROM usage_events ORDER BY id DESC LIMIT 300")]
    with _lock:
        _state.update(day=day, month=month, day_usd=day_usd, month_usd=month_usd, user_day=users)
        _recent.clear()
        _recent.extend(reversed(recent))


def _hook(ev: dict):
    s = get_settings()
    cost = cost_usd(ev["model"], ev["prompt_tokens"], ev["cached_tokens"], ev["completion_tokens"], s["prices"])
    row = dict(ts=time.time(), op=ev.get("op") or "Other", stage=ev.get("stage") or "Other", user=ev.get("user") or "",
               provider=ev.get("provider"), model=ev.get("model"), prompt_tokens=ev["prompt_tokens"],
               cached_tokens=ev["cached_tokens"], completion_tokens=ev["completion_tokens"],
               reasoning_tokens=ev.get("reasoning_tokens", 0), cost_usd=cost, latency_ms=ev.get("latency_ms", 0),
               ok=1 if ev.get("ok") else 0, error=(ev.get("error") or "")[:300], req=ev.get("req") or "")
    with _conn() as c:
        cur = c.execute(f"INSERT INTO usage_events({','.join(row)}) VALUES({','.join('?' * len(row))})", list(row.values()))
        row["id"] = cur.lastrowid
    err = row["error"].lower()
    with _lock:
        day, month = _day_month(row["ts"])
        if day != _state["day"]:
            _state.update(day=day, day_usd=0.0, user_day={})
        if month != _state["month"]:
            _state.update(month=month, month_usd=0.0)
        _state["day_usd"] += cost
        _state["month_usd"] += cost
        _state["user_day"][row["user"]] = _state["user_day"].get(row["user"], 0.0) + cost
        _recent.append(row)
        if row["ok"]:
            _state["credit"] = {"status": "ok", "checked_at": row["ts"], "detail": "last model call succeeded"}
        elif "no credits" in err or "insufficient_quota" in err or "exceeded your current quota" in err:
            _state["credit"] = {"status": "exhausted", "checked_at": row["ts"], "detail": row["error"][:160]}
        elif "invalid_api_key" in err or "incorrect api key" in err:
            _state["credit"] = {"status": "bad_key", "checked_at": row["ts"], "detail": row["error"][:160]}


class LimitReached(BudgetExceeded):
    pass


_admitted = deque(maxlen=2000)       # request ids already let through: never cut an action off half-way


def _guard(ctx: dict):
    s = get_settings()
    op = ctx.get("op") or ""
    if op == "Credit probe":
        return
    req = ctx.get("req")
    if req and req in _admitted and not s.get("paused"):
        return
    with _lock:
        day_usd, month_usd = _state["day_usd"], _state["month_usd"]
        user_usd = _state["user_day"].get(ctx.get("user") or "", 0.0)
    if s.get("paused"):
        raise LimitReached("JEEQGen's AI is paused by the owner for a moment. Please try again later.")
    if s.get("daily_usd_cap") and day_usd >= s["daily_usd_cap"]:
        raise LimitReached("Today's AI budget for JEEQGen is used up. Please come back tomorrow.")
    if s.get("monthly_usd_cap") and month_usd >= s["monthly_usd_cap"]:
        raise LimitReached("This month's AI budget for JEEQGen is used up.")
    if ctx.get("user") and s.get("user_daily_usd_cap") and user_usd >= s["user_daily_usd_cap"]:
        raise LimitReached("You've reached today's free AI allowance. It resets at 05:30 IST.")
    if req:
        _admitted.append(req)


# ── request context (pure ASGI middleware: survives into threads and jobs) ───

class UsageContextMiddleware:
    def __init__(self, app, user_from_scope):
        self.app = app
        self.user_from_scope = user_from_scope

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        path = scope.get("path", "")
        op = next((name for pre, name in OPERATIONS.items() if path.startswith(pre)), None)
        if not op:
            return await self.app(scope, receive, send)
        try:
            user = self.user_from_scope(scope) or ""
        except Exception:
            user = ""
        import uuid
        token = USAGE_CTX.set({"op": op, "user": user, "req": uuid.uuid4().hex[:12]})
        try:
            await self.app(scope, receive, send)
        finally:
            USAGE_CTX.reset(token)


# ── credit probe & OpenAI Costs API ─────────────────────────────────────────

def probe_credit() -> dict:
    """One tiny model call: tells us for sure whether the key still has credit (costs ~$0.00002)."""
    from config.llm import chat, LLM_FAST
    import uuid
    token = USAGE_CTX.set({"op": "Credit probe", "user": "maruti", "req": uuid.uuid4().hex[:12]})
    try:
        chat([{"role": "user", "content": "Reply with: ok"}], model=LLM_FAST, temperature=None, max_retries=1,
             stage="Credit probe")
    except Exception as exc:                      # status is updated by the hook
        with _lock:
            if _state["credit"]["status"] in ("unknown", "ok"):
                _state["credit"] = {"status": "error", "checked_at": time.time(), "detail": str(exc)[:160]}
    finally:
        USAGE_CTX.reset(token)
    with _lock:
        return dict(_state["credit"])


_costs_cache = {"at": 0, "data": None}


def openai_org_costs(days: int = 30) -> dict | None:
    """Real billed spend from OpenAI's Costs API (needs an admin key: OPENAI_ADMIN_KEY). Cached 10 min."""
    key = os.environ.get("OPENAI_ADMIN_KEY", "").strip()
    if not key:
        return None
    if _costs_cache["data"] and time.time() - _costs_cache["at"] < 600:
        return _costs_cache["data"]
    start = int((datetime.now(timezone.utc) - timedelta(days=days)).timestamp())
    url = f"https://api.openai.com/v1/organization/costs?start_time={start}&bucket_width=1d&limit={min(days, 180)}"
    try:
        req = urllib.request.Request(url, headers={"Authorization": f"Bearer {key}"})
        d = json.load(urllib.request.urlopen(req, timeout=15))
        series = []
        for b in d.get("data", []):
            amt = sum(float((r.get("amount") or {}).get("value") or 0) for r in b.get("results", []))
            series.append({"day": datetime.fromtimestamp(b["start_time"], timezone.utc).strftime("%Y-%m-%d"), "usd": amt})
        data = {"ok": True, "days": days, "total_usd": sum(x["usd"] for x in series), "series": series}
    except Exception as exc:
        data = {"ok": False, "error": str(exc)[:200]}
    _costs_cache.update(at=time.time(), data=data)
    return data


# ── read side for Work Console ─────────────────────────────────────────────────────

def _agg(c, where: str, args: tuple) -> dict:
    r = c.execute(f"""SELECT COUNT(*) n, COALESCE(SUM(ok),0) ok, COALESCE(SUM(prompt_tokens),0) pt,
        COALESCE(SUM(cached_tokens),0) cached, COALESCE(SUM(completion_tokens),0) ct,
        COALESCE(SUM(reasoning_tokens),0) rt, COALESCE(SUM(cost_usd),0) usd, COALESCE(AVG(latency_ms),0) lat,
        COUNT(DISTINCT CASE WHEN user NOT IN ('', 'maruti') THEN user END) users FROM usage_events WHERE {where}""", args).fetchone()
    return dict(r)


def _group(c, col: str, since: float, limit: int = 12) -> list:
    extra = "AND user NOT IN ('', 'maruti')" if col == "user" else ""
    return [dict(r) for r in c.execute(f"""SELECT {col} k, COUNT(*) n, COALESCE(SUM(cost_usd),0) usd,
        COALESCE(SUM(prompt_tokens),0) pt, COALESCE(SUM(completion_tokens),0) ct, COALESCE(SUM(1-ok),0) errors,
        COALESCE(AVG(latency_ms),0) lat, COUNT(DISTINCT NULLIF(req,'')) actions FROM usage_events WHERE ts>=? {extra} GROUP BY {col} ORDER BY usd DESC, n DESC LIMIT ?""",
        (since, limit))]


def summary(range_days: int = 30) -> dict:
    now = time.time()
    s = get_settings()
    day, month = _day_month(now)
    d0 = datetime.strptime(day, "%Y-%m-%d").replace(tzinfo=timezone.utc).timestamp()
    m0 = datetime.strptime(month + "-01", "%Y-%m-%d").replace(tzinfo=timezone.utc).timestamp()
    since = now - range_days * 86400
    with _conn() as c:
        out = {
            "now": now, "uptime_s": int(now - _started),
            "today": _agg(c, "ts>=?", (d0,)), "month": _agg(c, "ts>=?", (m0,)),
            "last_hour": _agg(c, "ts>=?", (now - 3600,)), "range": _agg(c, "ts>=?", (since,)),
            "all": _agg(c, "1=1", ()),
            "first_event": c.execute("SELECT MIN(ts) FROM usage_events").fetchone()[0],
            "by_op": _group(c, "op", since), "by_stage": _group(c, "stage", since),
            "by_model": _group(c, "model", since), "by_user": _group(c, "user", since, 10),
            "hourly": [dict(r) for r in c.execute("""SELECT CAST((ts-?)/3600 AS INTEGER) h, COUNT(*) n,
                COALESCE(SUM(cost_usd),0) usd, COALESCE(SUM(prompt_tokens+completion_tokens),0) tok
                FROM usage_events WHERE ts>=? GROUP BY h ORDER BY h""", (now - 48 * 3600, now - 48 * 3600))],
            "daily": [dict(r) for r in c.execute("""SELECT strftime('%Y-%m-%d', ts, 'unixepoch') d, COUNT(*) n,
                COALESCE(SUM(cost_usd),0) usd, COALESCE(SUM(prompt_tokens+completion_tokens),0) tok,
                COALESCE(SUM(1-ok),0) errors FROM usage_events WHERE ts>=? GROUP BY d ORDER BY d""", (since,))],
            "errors": [dict(r) for r in c.execute("""SELECT error, COUNT(*) n, MAX(ts) last FROM usage_events
                WHERE ok=0 AND ts>=? GROUP BY error ORDER BY n DESC LIMIT 5""", (since,))],
        }
        spent_since_balance = daily_burn = None
        bprov = s.get("balance_provider") or ""
        pfilter = (" AND provider=?", (bprov,)) if bprov else ("", ())
        if s.get("balance_usd") is not None and s.get("balance_set_at"):
            try:
                t0 = datetime.fromisoformat(s["balance_set_at"]).timestamp()
                spent_since_balance = c.execute(f"SELECT COALESCE(SUM(cost_usd),0) FROM usage_events WHERE ts>=?{pfilter[0]}",
                                                (t0, *pfilter[1])).fetchone()[0]
                d7 = c.execute(f"SELECT COALESCE(SUM(cost_usd),0) FROM usage_events WHERE ts>=?{pfilter[0]}",
                               (now - 7 * 86400, *pfilter[1])).fetchone()[0]
                daily_burn = d7 / 7 if d7 else 0.0
            except ValueError:
                pass
    with _lock:
        out["credit"] = dict(_state["credit"])
    remaining = None if spent_since_balance is None else s["balance_usd"] - spent_since_balance
    out["balance"] = {
        "set_usd": s.get("balance_usd"), "set_at": s.get("balance_set_at"), "spent_since": spent_since_balance,
        "remaining_usd": remaining, "provider": s.get("balance_provider") or "", "label": s.get("balance_label") or "",
        "daily_burn": daily_burn, "days_left": (remaining / daily_burn) if (remaining and daily_burn) else None,
    }
    out["limits"] = {
        "paused": s["paused"], "daily_usd_cap": s["daily_usd_cap"], "monthly_usd_cap": s["monthly_usd_cap"],
        "user_daily_usd_cap": s["user_daily_usd_cap"], "alert_pct": s["alert_pct"],
        "day_usd": out["today"]["usd"], "month_usd": out["month"]["usd"], "calls": budget_status(),
        "top_user_today": max(_state["user_day"].items(), key=lambda kv: kv[1], default=("", 0.0)),
    }
    out["settings"] = s
    out["models"] = {r: role_model(r) for r in ("generator", "auditor", "reasoning", "vision", "fast")}
    out["org_costs"] = openai_org_costs(range_days)
    out["persistent_storage"] = DATA_DIR.startswith("/data") or os.environ.get("JEEQGEN_PERSISTENT", "") == "1"
    return out


def recent_actions(days: int = 7, limit: int = 60) -> list:
    """One row per student action (a generate / grade / solve request): what it cost, in detail but scannable."""
    since = time.time() - max(1, min(days, 365)) * 86400
    with _conn() as c:
        rows = c.execute("""SELECT req, MIN(ts) ts, MAX(op) op, MAX(user) user,
            COUNT(*) calls, COALESCE(SUM(prompt_tokens),0) pt, COALESCE(SUM(completion_tokens),0) ct,
            COALESCE(SUM(cost_usd),0) usd, COALESCE(SUM(1-ok),0) errors, GROUP_CONCAT(DISTINCT model) models,
            (MAX(ts)-MIN(ts)) secs FROM usage_events
            WHERE ts>=? AND req IS NOT NULL AND req<>'' AND op<>'Credit probe'
            GROUP BY req ORDER BY ts DESC LIMIT ?""", (since, limit)).fetchall()
    out = []
    for r in rows:
        d = dict(r)
        d["models"] = sorted(set((d.pop("models") or "").split(",")))
        out.append(d)
    return out


def live(after_id: int = 0) -> dict:
    with _lock:
        evs = [e for e in _recent if e.get("id", 0) > after_id][-60:]
        day_usd, month_usd = _state["day_usd"], _state["month_usd"]
        credit = dict(_state["credit"])
    now = time.time()
    last5 = [e for e in _recent if e["ts"] >= now - 300]
    return {"events": evs, "day_usd": day_usd, "month_usd": month_usd, "credit": credit, "now": now,
            "calls_5m": len(last5), "usd_5m": sum(e["cost_usd"] for e in last5),
            "users_5m": len({e["user"] for e in last5 if e["user"] and e["user"] != "maruti"})}
