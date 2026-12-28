"""
"Watch the scenario": a 15-20 s narrated 3D clip that shows a question's situation and what to find.

Modes (JEEQGEN_ANIMATOR):
  local   render on this machine: needs Blender (or `pip install bpy`), kokoro-onnx, and a scene writer
          (LM Studio with the fine-tuned model, see animator/pipeline.py for ANIMATOR_LLM_*)
  remote  send the job to an animator worker (python -m uvicorn animator.worker:app, on your laptop or the
          Colab render notebook): JEEQGEN_ANIMATOR_URL + JEEQGEN_ANIMATOR_TOKEN
  off     (default when nothing is configured) the button is hidden
Clips are cached by question text in DATA_DIR/animations, so each question is rendered once for everyone.
"""
import json
import os
import re
import threading
import time
from collections import defaultdict, deque

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse

from db.operations import DATA_DIR, get_reference_solution
from web import metering

router = APIRouter()
ANIM_DIR = os.path.join(DATA_DIR, "animations")
_jobs = {}                      # key -> {"status", "error", "started"}
_lock = threading.Lock()
_render_slot = threading.Semaphore(int(os.getenv("JEEQGEN_ANIMATOR_PARALLEL", "1")))
_hits = defaultdict(deque)


def _worker_cfg():
    """Colab worker address + token: set from Maruti (pasted from the Colab notebook) or from the environment."""
    try:
        st = metering.get_settings()
    except Exception:
        st = {}
    url = (st.get("animator_worker_url") or os.getenv("JEEQGEN_ANIMATOR_URL") or "").strip().rstrip("/")
    tok = (st.get("animator_worker_token") or os.getenv("JEEQGEN_ANIMATOR_TOKEN") or "").strip()
    return url, tok


_alive = {"t": 0.0, "ok": False, "info": {}}


def worker_alive(force: bool = False) -> bool:
    """Is a Colab worker connected right now? (cached 30 s)"""
    url, tok = _worker_cfg()
    if not url:
        return False
    if not force and time.time() - _alive["t"] < 30:
        return _alive["ok"]
    ok, info = False, {}
    try:
        import httpx
        r = httpx.get(url + "/health", headers={"Authorization": "Bearer " + tok}, timeout=6)
        ok = r.status_code == 200
        info = r.json() if ok else {}
    except Exception:
        ok = False
    _alive.update(t=time.time(), ok=ok, info=info)
    return ok


def mode() -> str:
    """off | local (laptop) | remote (Colab worker only). With local, a connected Colab worker is used first."""
    m = os.getenv("JEEQGEN_ANIMATOR", "").strip().lower()
    if m in ("local", "remote", "off"):
        return m
    if _worker_cfg()[0]:
        return "remote"
    return "off"


def _key(question: str) -> str:
    from animator.pipeline import cache_key
    return cache_key(question)


def _path(key: str) -> str:
    return os.path.join(ANIM_DIR, f"{key}.mp4")


def _answer_for(question: str):
    try:
        ref = get_reference_solution(question) or {}
        parts = ref.get("parts") or {}
        return next(iter(parts.values())) if len(parts) == 1 else None
    except Exception:
        return None


def _throttle(request: Request, per_hour: int = 12):
    ip = (request.headers.get("x-forwarded-for") or (request.client.host if request.client else "?")).split(",")[0]
    q = _hits[ip]
    now = time.time()
    while q and now - q[0] > 3600:
        q.popleft()
    if len(q) >= per_hour:
        raise HTTPException(status_code=429, detail="Too many new clips this hour - try again later.")
    q.append(now)


# ── per-clip metering (shown in Maruti → Animations) ─────────────────────────

def init_runs():
    with metering._conn() as c:
        c.execute("""CREATE TABLE IF NOT EXISTS animation_runs (
            id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL NOT NULL, key TEXT, question TEXT, subject TEXT,
            source TEXT, host TEXT, gpu TEXT, engine TEXT, device TEXT, res TEXT, frames INTEGER, clip_s REAL,
            t_spec REAL, t_voice REAL, t_render REAL, t_mux REAL, t_total REAL, s_per_frame REAL,
            llm_model TEXT, tok_in INTEGER, tok_out INTEGER, llm_usd REAL, gpu_cu REAL, gpu_usd REAL,
            total_usd REAL, ok INTEGER, error TEXT)""")
        c.execute("CREATE INDEX IF NOT EXISTS ix_anim_ts ON animation_runs(ts)")


def record_run(stats: dict, *, key: str = "", question: str = "", subject: str = "", source: str = "jeeqgen",
               ok: bool = True, error: str = "") -> dict:
    """Store one clip's time and cost. LLM tokens are priced with Maruti's price table."""
    stats = stats or {}
    llm = stats.get("llm") or {}
    llm_usd = 0.0
    if llm.get("model") and (llm.get("in") or llm.get("out")):
        try:
            llm_usd = metering.cost_usd(llm["model"], int(llm.get("in") or 0), 0, int(llm.get("out") or 0),
                                        metering.get_settings()["prices"])
        except Exception:
            llm_usd = 0.0
    gpu_usd = float(stats.get("gpu_usd") or 0.0)
    row = dict(ts=time.time(), key=key, question=question[:300], subject=subject[:40], source=source[:20],
               host=str(stats.get("host", ""))[:20], gpu=str(stats.get("gpu", ""))[:60], engine=str(stats.get("engine", ""))[:12],
               device=str(stats.get("device", ""))[:60], res=str(stats.get("res", ""))[:12], frames=int(stats.get("frames") or 0),
               clip_s=float(stats.get("clip_s") or 0), t_spec=float(stats.get("t_spec") or 0), t_voice=float(stats.get("t_voice") or 0),
               t_render=float(stats.get("t_render") or 0), t_mux=float(stats.get("t_mux") or 0), t_total=float(stats.get("t_total") or 0),
               s_per_frame=float(stats.get("s_per_frame") or 0), llm_model=str(llm.get("model") or "")[:60],
               tok_in=int(llm.get("in") or 0), tok_out=int(llm.get("out") or 0), llm_usd=round(llm_usd, 6),
               gpu_cu=float(stats.get("gpu_cu") or 0), gpu_usd=round(gpu_usd, 6), total_usd=round(llm_usd + gpu_usd, 6),
               ok=1 if ok else 0, error=error[:300])
    init_runs()
    with metering._conn() as c:
        c.execute(f"INSERT INTO animation_runs ({','.join(row)}) VALUES ({','.join('?' * len(row))})", tuple(row.values()))
    return row


def month_spend() -> float:
    from datetime import datetime, timezone
    now = datetime.now(timezone.utc)
    m0 = datetime(now.year, now.month, 1, tzinfo=timezone.utc).timestamp()
    init_runs()
    with metering._conn() as c:
        return c.execute("SELECT COALESCE(SUM(total_usd),0) FROM animation_runs WHERE ts>=?", (m0,)).fetchone()[0]


def over_budget() -> bool:
    b = metering.get_settings().get("anim_month_usd_budget")
    return bool(b) and month_spend() >= float(b)


def _run(key: str, question: str, subject: str, topic: str):
    os.makedirs(ANIM_DIR, exist_ok=True)
    out = _path(key)
    try:
        with _render_slot:
            _jobs[key]["status"] = "working"
            answer = _answer_for(question)
            use_worker = mode() == "remote" or worker_alive()
            if use_worker:
                try:
                    stats = _remote(question, subject, topic, answer, out)
                    record_run(stats, key=key, question=question, subject=subject, source="worker")
                except Exception as exc:
                    # the laptop runs the same model, so a scene the model could not write would only fail again, slower
                    if mode() != "local" or "could not write a valid scene" in str(exc):
                        raise
                    print(f"[animate] Colab worker failed ({exc}); making it on this machine instead", flush=True)
                    _alive.update(t=time.time(), ok=False)
                    use_worker = False
            if not use_worker:
                from animator.pipeline import make_clip
                info = make_clip(question, out + ".part.mp4", subject=subject, topic=topic, answer=answer,
                                 engine=os.getenv("ANIMATOR_ENGINE", "EEVEE"), log=lambda *a: print(*a, flush=True))
                os.replace(out + ".part.mp4", out)
                json.dump(info.get("spec"), open(out[:-4] + ".json", "w", encoding="utf-8"))
                record_run(info.get("stats"), key=key, question=question, subject=subject, source="local")
        _jobs[key]["status"] = "done"
    except Exception as exc:
        print(f"[animate] {key} failed: {exc}", flush=True)
        _jobs[key].update(status="error", error=str(exc)[-300:])
        try:
            record_run({}, key=key, question=question, subject=subject, source=mode(), ok=False, error=str(exc)[-300:])
        except Exception:
            pass


# ── background queue: every new question set is animated without anyone clicking ─────────────────────────

_queue = deque()                # keys waiting, in order
_args = {}                      # key -> (question, subject, topic)
_workers = []
_avg_cache = {"t": 0.0, "v": None}
_wake = threading.Event()


def auto_enabled() -> bool:
    """Animate every generated question in the background (default on whenever the animator is on)."""
    return mode() != "off" and os.getenv("JEEQGEN_ANIMATOR_AUTO", "1") != "0"


def _worker():
    while True:
        with _lock:
            key = _queue.popleft() if _queue else None
        if key is None:
            _wake.wait(2.0)
            _wake.clear()
            continue
        q, subj, topic = _args.pop(key, ("", "", ""))
        if os.path.exists(_path(key)):
            _jobs[key]["status"] = "done"
            continue
        if over_budget():
            _jobs[key].update(status="error", error="This month's animation budget is used up (set it in Maruti).")
            continue
        _jobs[key]["status"] = "working"
        _jobs[key]["working_since"] = time.time()
        _run(key, q, subj, topic)


def _ensure_workers():
    n = max(1, int(os.getenv("JEEQGEN_ANIMATOR_PARALLEL", "1")))
    with _lock:
        _workers[:] = [t for t in _workers if t.is_alive()]
        while len(_workers) < n:
            t = threading.Thread(target=_worker, daemon=True, name=f"animator-{len(_workers)}")
            t.start()
            _workers.append(t)


def enqueue(question: str, subject: str = "", topic: str = "", retry: bool = False) -> dict:
    """Queue one question (no-op if its clip exists or is already queued/working). Returns its status."""
    q = " ".join(str(question or "").split())
    if len(q) < 20 or len(q) > 4000:
        return {"key": "", "status": "skipped"}
    key = _key(q)
    if os.path.exists(_path(key)):
        return {"key": key, "status": "done", "url": f"/animations/{key}.mp4"}
    with _lock:
        cur = _jobs.get(key)
        if cur and (cur["status"] in ("queued", "working") or (cur["status"] == "error" and not retry)):
            return {"key": key, "status": cur["status"], "error": cur.get("error")}
        _jobs[key] = {"status": "queued", "started": time.time()}
        _args[key] = (q, str(subject or ""), str(topic or ""))
        _queue.append(key)
    _ensure_workers()
    _wake.set()
    return {"key": key, "status": "queued"}


def enqueue_batch(questions, subject: str = "", topic: str = "") -> list:
    """Called right after a question set is generated."""
    if not auto_enabled():
        return []
    cap = int(os.getenv("JEEQGEN_ANIMATOR_AUTO_MAX", "10"))
    return [enqueue(q, subject, topic) for q in list(questions)[:cap]]


def avg_clip_seconds() -> float:
    """Typical wall time of one clip on this setup, from the last 20 successful runs (cached 60 s)."""
    now = time.time()
    if _avg_cache["v"] is not None and now - _avg_cache["t"] < 60:
        return _avg_cache["v"]
    v = None
    try:
        init_runs()
        with metering._conn() as c:
            src = "worker" if (mode() == "remote" or _alive["ok"]) else "local"
            gpu = (_alive.get("info") or {}).get("gpu") or "" if src == "worker" else ""
            row = c.execute("SELECT avg(t_total), count(*) FROM (SELECT t_total FROM animation_runs WHERE ok=1 AND "
                            "t_total>0 AND source=? AND (?='' OR gpu=?) ORDER BY ts DESC LIMIT 20)", (src, gpu, gpu)).fetchone()
        if row and row[1]:
            v = float(row[0]) + (10.0 if src == "worker" else 0.0)       # + download from the worker
    except Exception:
        v = None
    if not v:                                                           # measured defaults per machine
        g = str((_alive.get("info") or {}).get("gpu") or "")
        v = (380.0 if "T4" in g else 150.0) if (mode() == "remote" or _alive["ok"]) else 420.0
    _avg_cache.update(t=now, v=v)
    return v


def etas() -> dict:
    """Seconds until each queued/working key is ready: simulate the free render slots over the queue."""
    import heapq
    avg = avg_clip_seconds()
    n = max(1, int(os.getenv("JEEQGEN_ANIMATOR_PARALLEL", "1")))
    now = time.time()
    out, slots = {}, []
    with _lock:
        working = [(k, j) for k, j in _jobs.items() if j["status"] == "working"]
        queued = list(_queue)
    for k, j in working:
        left = max(10.0, avg - (now - j.get("working_since", j["started"])))
        out[k] = left
        slots.append(left)
    slots = (slots + [0.0] * n)[:max(n, len(slots))]
    heapq.heapify(slots)
    for k in queued:
        t = heapq.heappop(slots) + avg
        out[k] = t
        heapq.heappush(slots, t)
    return out


def _remote(question, subject, topic, answer, out):
    import httpx as requests            # comes with the openai package
    base, tok = _worker_cfg()
    if not base:
        raise RuntimeError("no Colab worker connected")
    hdr = {"Authorization": "Bearer " + tok}
    r = requests.post(base + "/render", json={"question": question, "subject": subject, "topic": topic, "answer": answer},
                      headers=hdr, timeout=30)
    r.raise_for_status()
    job = r.json()["job"]
    t0 = time.time()
    while time.time() - t0 < 1800:
        time.sleep(5)
        s = requests.get(f"{base}/status/{job}", headers=hdr, timeout=30).json()
        if s["status"] == "done":
            with requests.stream("GET", f"{base}/video/{job}", headers=hdr, timeout=120) as v:
                v.raise_for_status()
                with open(out + ".part", "wb") as fh:
                    for chunk in v.iter_bytes(1 << 16):
                        fh.write(chunk)
            os.replace(out + ".part", out)
            if s.get("spec"):                       # keep the scene the model wrote, like local clips do, so a bad clip can be traced
                json.dump(s["spec"], open(out[:-4] + ".json", "w", encoding="utf-8"))
            return s.get("stats") or {}
        if s["status"] == "error":
            raise RuntimeError(s.get("error") or "worker error")
    raise RuntimeError("worker timed out")


@router.get("/api/animator")
async def animator_status():
    return {"enabled": mode() != "off", "mode": mode(), "colab": worker_alive()}


@router.post("/api/animate")
async def animate(request: Request):
    if mode() == "off":
        raise HTTPException(status_code=404, detail="Animations are not enabled on this server.")
    body = await request.json()
    q = " ".join(str(body.get("question") or "").split())
    if len(q) < 20 or len(q) > 4000:
        raise HTTPException(status_code=400, detail="Question text missing or too long.")
    key = _key(q)
    if os.path.exists(_path(key)):
        return {"key": key, "status": "done", "url": f"/animations/{key}.mp4"}
    j = _jobs.get(key)
    if not (j and j["status"] in ("queued", "working")):
        if over_budget():
            raise HTTPException(status_code=429, detail="This month's animation budget is used up (set it in Maruti).")
        _throttle(request)
    r = enqueue(q, str(body.get("subject") or ""), str(body.get("topic") or ""), retry=True)
    r["eta_s"] = int(etas().get(r["key"], 0))
    return r


@router.post("/api/animate/batch")
async def animate_batch(request: Request):
    """Status of a whole question set, for the results page. With ensure=true, questions that have no clip and no
    job yet (e.g. after a server restart) are queued, within the monthly budget."""
    if mode() == "off":
        return {"enabled": False, "items": []}
    body = await request.json()
    qs = [str(x or "") for x in (body.get("questions") or [])][:20]
    ensure = bool(body.get("ensure")) and auto_enabled()
    subject, topic = str(body.get("subject") or ""), str(body.get("topic") or "")
    items = []
    for q in qs:
        qn = " ".join(q.split())
        key = _key(qn) if len(qn) >= 20 else ""
        if key and os.path.exists(_path(key)):
            items.append({"key": key, "status": "done", "url": f"/animations/{key}.mp4"})
            continue
        j = _jobs.get(key) if key else None
        if not j and ensure and key and not over_budget():
            items.append(enqueue(qn, subject, topic))
        elif j:
            items.append({"key": key, "status": j["status"], "error": j.get("error")})
        else:
            items.append({"key": key, "status": "none"})
    eta = etas()
    for it in items:
        if it["status"] in ("queued", "working"):
            it["eta_s"] = int(eta.get(it["key"], avg_clip_seconds()))
    pending = [it["eta_s"] for it in items if "eta_s" in it]
    return {"enabled": True, "auto": auto_enabled(), "items": items, "all_ready_in_s": max(pending) if pending else 0,
            "avg_clip_s": int(avg_clip_seconds()), "over_budget": over_budget()}


@router.get("/api/animate/{key}")
async def animate_status(key: str):
    if not key.isalnum():
        raise HTTPException(status_code=400, detail="bad key")
    if os.path.exists(_path(key)):
        return {"key": key, "status": "done", "url": f"/animations/{key}.mp4"}
    j = _jobs.get(key)
    if not j:
        return JSONResponse({"key": key, "status": "unknown"}, status_code=404)
    return {"key": key, "status": j["status"], "error": j.get("error"), "elapsed": int(time.time() - j["started"]),
            "eta_s": int(etas().get(key, 0)) if j["status"] in ("queued", "working") else 0}


@router.get("/animations/{name}")
async def animation_file(name: str):
    key = name[:-4] if name.endswith(".mp4") else ""
    if not key.isalnum() or not os.path.exists(_path(key)):
        raise HTTPException(status_code=404, detail="not found")
    return FileResponse(_path(key), media_type="video/mp4", headers={"Cache-Control": "public, max-age=604800"})


@router.post("/api/animator/worker")
@router.post("/maruti/api/animator/worker")          # Maruti's owner cookie is scoped to /maruti
async def set_worker(request: Request):
    """Connect / disconnect the Colab worker. Body: {"url": "...", "token": "..."} or {"connect": "<url> <token>"}.
    Allowed from Maruti (owner session) or with the current animator token (the notebook registering itself)."""
    from web.maruti import _is_owner as is_owner
    body = await request.json()
    cur_tok = _worker_cfg()[1] or os.getenv("JEEQGEN_ANIMATOR_TOKEN", "")
    if not (is_owner(request) or (cur_tok and request.headers.get("authorization") == f"Bearer {cur_tok}")):
        raise HTTPException(status_code=401, detail="owner only")
    url, tok = str(body.get("url") or "").strip(), str(body.get("token") or "").strip()
    if body.get("connect"):
        # accept whatever was copied from the notebook (the line, the whole output block, extra spaces/newlines)
        raw = str(body["connect"])
        m = re.search(r"https://[A-Za-z0-9.-]+\.trycloudflare\.com|https://[^\s]+", raw)
        url = m.group(0).rstrip("/.,") if m else ""
        rest = raw.replace(m.group(0), " ") if m else raw
        toks = [t for t in re.findall(r"[A-Za-z0-9_-]{24,}", rest)]
        tok = toks[-1] if toks else ""
        if not url:
            raise HTTPException(status_code=400, detail="No https://… address found. Copy the whole line the notebook printed.")
        if not tok:
            raise HTTPException(status_code=400, detail="The address came through but not the token after it. Use the notebook's Copy button, or copy the whole line.")
    if url and not url.startswith("https://"):
        raise HTTPException(status_code=400, detail="worker URL must start with https://")
    metering.update_settings({"animator_worker_url": url.rstrip("/"), "animator_worker_token": tok})
    ok = worker_alive(force=True) if url else False
    return {"connected": ok, "url": url, "info": _alive["info"] if ok else {}}


@router.get("/api/animator/worker")
@router.get("/maruti/api/animator/worker")
async def worker_status():
    url = _worker_cfg()[0]
    ok = worker_alive()
    info = _alive["info"] if ok else {}
    return {"configured": bool(url), "connected": ok, "gpu": info.get("gpu"), "uptime_s": info.get("uptime_s"),
            "idle_s": info.get("idle_s"), "session_usd": info.get("usd"), "busy": info.get("busy")}


@router.post("/api/animator/runs")
async def ingest_run(request: Request):
    """Colab batch renders report their time and cost here (Bearer JEEQGEN_ANIMATOR_TOKEN), so Maruti sees every
    clip, not only the ones JEEQGen asked for."""
    tok = os.getenv("JEEQGEN_ANIMATOR_TOKEN", "")
    if not tok or request.headers.get("authorization") != f"Bearer {tok}":
        raise HTTPException(status_code=401, detail="bad token")
    body = await request.json()
    row = record_run(body.get("stats") or {}, key=str(body.get("key") or "")[:40], question=str(body.get("question") or ""),
                     subject=str(body.get("subject") or ""), source=str(body.get("source") or "colab-batch"),
                     ok=bool(body.get("ok", True)), error=str(body.get("error") or ""))
    return {"ok": True, "total_usd": row["total_usd"]}
