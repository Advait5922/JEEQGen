"""
Work Console - the owner's private monitor for JEEQGen (installable on a phone as a PWA).

    /maruti            the app (sign-in screen until the admin key is entered once)
    /maruti/api/...    JSON for the app; every endpoint needs the signed owner cookie

Only the holder of JEEQGEN_ADMIN_KEY can get in. The cookie is HMAC-signed, HttpOnly and scoped to /maruti.
"""
import asyncio
import hmac
import os
import time
from collections import defaultdict, deque

from fastapi import APIRouter, Request, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse, Response, FileResponse

from web import metering, backup
from web.security import sign, unsign, active_jobs

router = APIRouter()
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COOKIE = "maruti_owner"
_fails = defaultdict(deque)


def _admin_key() -> str:
    return os.environ.get("JEEQGEN_ADMIN_KEY", "").strip()


def _is_owner(request: Request) -> bool:
    tok = request.cookies.get(COOKIE)
    v = unsign(tok) if tok else None
    if not v or not v.startswith("owner:"):
        return False
    try:
        return time.time() - float(v.split(":", 1)[1]) < 60 * 86400        # 60-day session
    except ValueError:
        return False


def _need_owner(request: Request):
    if not _is_owner(request):
        raise HTTPException(status_code=401, detail="Work Console: sign in with your admin key")


def _https(request: Request) -> bool:
    return request.url.scheme == "https" or request.headers.get("x-forwarded-proto") == "https"


@router.get("/work-console", response_class=HTMLResponse)
@router.get("/work-console/", response_class=HTMLResponse)
@router.get("/maruti", response_class=HTMLResponse)
@router.get("/maruti/", response_class=HTMLResponse)
async def maruti_page():
    html = open(os.path.join(_ROOT, "templates", "maruti.html"), encoding="utf-8").read()
    return HTMLResponse(html, headers={"Cache-Control": "no-store", "X-Robots-Tag": "noindex"})


@router.get("/maruti/manifest.webmanifest")
async def manifest():
    return JSONResponse({
        "name": "Work Console", "short_name": "Work Console", "description": "Live usage & spend monitor for JEEQGen",
        "start_url": "/maruti", "scope": "/maruti", "display": "standalone", "orientation": "portrait",
        "background_color": "#090b12", "theme_color": "#090b12",
        "icons": [{"src": "/static/maruti/icon-192.png", "sizes": "192x192", "type": "image/png", "purpose": "any maskable"},
                  {"src": "/static/maruti/icon-512.png", "sizes": "512x512", "type": "image/png", "purpose": "any maskable"}],
    }, media_type="application/manifest+json")


@router.get("/maruti/sw.js")
async def service_worker():
    return FileResponse(os.path.join(_ROOT, "static", "maruti", "sw.js"), media_type="application/javascript",
                        headers={"Service-Worker-Allowed": "/maruti", "Cache-Control": "no-cache"})


@router.post("/maruti/api/login")
async def login(request: Request):
    ip = (request.headers.get("x-forwarded-for") or (request.client.host if request.client else "?")).split(",")[0]
    q = _fails[ip]
    while q and time.time() - q[0] > 900:
        q.popleft()
    if len(q) >= 6:
        raise HTTPException(status_code=429, detail="Too many attempts. Wait 15 minutes.")
    body = await request.json()
    key, admin = str(body.get("key", "")), _admin_key()
    if not admin:
        raise HTTPException(status_code=503, detail="JEEQGEN_ADMIN_KEY is not set on the server.")
    if not hmac.compare_digest(key.encode(), admin.encode()):
        q.append(time.time())
        await asyncio.sleep(0.8)
        raise HTTPException(status_code=403, detail="Wrong key")
    resp = JSONResponse({"ok": True})
    https = _https(request)
    resp.set_cookie(COOKIE, sign(f"owner:{time.time()}"), max_age=60 * 86400, httponly=True, path="/maruti",
                    samesite="strict" if https else "lax", secure=https)
    return resp


@router.post("/maruti/api/logout")
async def logout():
    resp = JSONResponse({"ok": True})
    resp.delete_cookie(COOKIE, path="/maruti")
    return resp


@router.get("/maruti/api/summary")
async def api_summary(request: Request, days: int = 30):
    _need_owner(request)
    data = await asyncio.to_thread(metering.summary, max(1, min(days, 365)))
    data["jobs_running"] = active_jobs()
    data["backup"] = backup.status()
    try:
        from datetime import datetime, timedelta
        from db.operations import get_connection
        cut = (datetime.utcnow() - timedelta(days=1)).isoformat()
        cut5 = (datetime.utcnow() - timedelta(minutes=10)).isoformat()
        with get_connection() as c:
            data["students"] = {
                "total": c.execute("SELECT COUNT(*) FROM users").fetchone()[0],
                "active_24h": c.execute("SELECT COUNT(*) FROM users WHERE last_seen >= ?", (cut,)).fetchone()[0],
                "online_10m": c.execute("SELECT COUNT(*) FROM users WHERE last_seen >= ?", (cut5,)).fetchone()[0],
            }
    except Exception:
        data["students"] = None
    return JSONResponse(data, headers={"Cache-Control": "no-store"})


@router.get("/maruti/api/actions")
async def api_actions(request: Request, days: int = 7, limit: int = 80):
    _need_owner(request)
    return JSONResponse({"actions": await asyncio.to_thread(metering.recent_actions, max(1, min(days, 365)), max(1, min(limit, 300)))},
                        headers={"Cache-Control": "no-store"})


@router.get("/maruti/api/engagement")
async def api_engagement(request: Request, days: int = 30):
    _need_owner(request)
    from web import engagement
    return JSONResponse(await asyncio.to_thread(engagement.summary, max(1, min(days, 365))),
                        headers={"Cache-Control": "no-store"})


@router.get("/maruti/api/live")
async def api_live(request: Request, after: int = 0):
    _need_owner(request)
    d = metering.live(after)
    d["jobs_running"] = active_jobs()
    return JSONResponse(d, headers={"Cache-Control": "no-store"})


@router.post("/maruti/api/settings")
async def api_settings(request: Request):
    _need_owner(request)
    patch = await request.json()
    try:
        return {"ok": True, "settings": metering.update_settings(patch)}
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=f"Bad value: {exc}")


@router.post("/maruti/api/probe")
async def api_probe(request: Request):
    _need_owner(request)
    return {"ok": True, "credit": await asyncio.to_thread(metering.probe_credit)}


@router.post("/maruti/api/backup")
async def api_backup(request: Request):
    _need_owner(request)
    from db.operations import DATA_DIR
    if not backup.enabled():
        raise HTTPException(status_code=400, detail="Backup is not configured (HF_TOKEN + JEEQGEN_BACKUP_REPO).")
    ok = await asyncio.to_thread(backup.upload_now, DATA_DIR)
    return {"ok": ok, "backup": backup.status()}


@router.get("/maruti/api/export.csv")
async def api_export(request: Request, days: int = 30):
    _need_owner(request)
    import csv, io
    since = time.time() - max(1, min(days, 3650)) * 86400
    with metering._conn() as c:
        rows = c.execute("SELECT * FROM usage_events WHERE ts>=? ORDER BY id", (since,)).fetchall()
    buf = io.StringIO()
    w = csv.writer(buf)
    if rows:
        w.writerow(rows[0].keys())
        for r in rows:
            w.writerow(list(r))
    return Response(buf.getvalue(), media_type="text/csv",
                    headers={"Content-Disposition": f"attachment; filename=jeeqgen_usage_{days}d.csv"})


# ─────────────────────────────────────────────────────────────────────────────
# Questionnaires (validation surveys): links, response counts, CSV - owner only
# ─────────────────────────────────────────────────────────────────────────────

SURVEYS = [
    {"kind": "aspirants", "title": "JEE aspirants", "audience": "JEE students · ~4 min on a phone", "target": 15},
    {"kind": "iitians", "title": "IIT / JEE-Advanced qualifiers", "audience": "Expert panel · ~5 min on a phone", "target": 15},
]


def _public_base(request: Request) -> str:
    base = os.environ.get("JEEQGEN_PUBLIC_URL", "").strip().rstrip("/")
    if base:
        return base
    host = request.headers.get("x-forwarded-host") or request.headers.get("host") or request.url.netloc
    return f"{'https' if _https(request) else request.url.scheme}://{host}"


@router.get("/maruti/api/surveys")
async def api_surveys(request: Request):
    _need_owner(request)
    from db.operations import get_survey_responses
    base = _public_base(request)
    out = []
    for s in SURVEYS:
        try:
            rows = await asyncio.to_thread(get_survey_responses, s["kind"])
        except Exception:
            rows = []
        out.append({**s, "url": f"{base}/survey/{s['kind']}", "count": len(rows),
                    "last_at": rows[-1]["created_at"] if rows else None})
    return JSONResponse({"surveys": out}, headers={"Cache-Control": "no-store"})


@router.get("/maruti/api/surveys.csv")
async def api_surveys_csv(request: Request, kind: str = ""):
    _need_owner(request)
    if kind and kind not in {s["kind"] for s in SURVEYS}:
        raise HTTPException(status_code=404, detail="Unknown survey")
    import csv, io, json
    from db.operations import get_survey_responses
    rows = await asyncio.to_thread(get_survey_responses, kind or None)
    buf = io.StringIO()
    keys = sorted({k for r in rows for k in r["payload"].keys()})
    w = csv.writer(buf)
    w.writerow(["id", "kind", "created_at"] + keys)
    for r in rows:
        p = r["payload"]
        w.writerow([r["id"], r["kind"], r["created_at"]] +
                   [json.dumps(p.get(k), ensure_ascii=False) if isinstance(p.get(k), (dict, list)) else p.get(k, "") for k in keys])
    return Response(buf.getvalue(), media_type="text/csv",
                    headers={"Content-Disposition": f"attachment; filename=jeeqgen_survey_{kind or 'all'}.csv"})


# ─────────────────────────────────────────────────────────────────────────────
# Animations ("Watch the scenario"): GPU time and cost per clip, budget - owner only
# ─────────────────────────────────────────────────────────────────────────────

@router.get("/maruti/api/animations")
async def api_animations(request: Request, days: int = 30):
    _need_owner(request)
    from datetime import datetime, timezone
    from web import animate
    days = max(1, min(days, 365))
    animate.init_runs()
    now = datetime.now(timezone.utc)
    m0 = datetime(now.year, now.month, 1, tzinfo=timezone.utc).timestamp()
    since = time.time() - days * 86400
    s = metering.get_settings()
    with metering._conn() as c:
        def agg(where, args):
            r = c.execute(f"""SELECT COUNT(*) n, COALESCE(SUM(ok),0) ok, COALESCE(SUM(total_usd),0) usd,
                COALESCE(SUM(gpu_usd),0) gpu_usd, COALESCE(SUM(llm_usd),0) llm_usd, COALESCE(SUM(gpu_cu),0) cu,
                COALESCE(SUM(CASE WHEN host IN ('colab','cloud') THEN t_total ELSE 0 END),0) gpu_s,
                COALESCE(SUM(t_total),0) busy_s, COALESCE(AVG(CASE WHEN ok=1 THEN t_total END),0) avg_t,
                COALESCE(AVG(CASE WHEN ok=1 THEN t_render END),0) avg_render, COALESCE(AVG(CASE WHEN ok=1 THEN clip_s END),0) avg_clip,
                COALESCE(SUM(tok_in),0) tin, COALESCE(SUM(tok_out),0) tout
                FROM animation_runs WHERE {where}""", args).fetchone()
            return dict(r)
        window, month, alltime = agg("ts>=?", (since,)), agg("ts>=?", (m0,)), agg("1=1", ())
        week_usd = c.execute("SELECT COALESCE(SUM(total_usd),0) FROM animation_runs WHERE ts>=?", (time.time() - 7 * 86400,)).fetchone()[0]

        def group(col):
            return [dict(r) for r in c.execute(f"""SELECT COALESCE(NULLIF({col},''),'—') k, COUNT(*) n, COALESCE(SUM(total_usd),0) usd,
                COALESCE(SUM(gpu_usd),0) gpu_usd, COALESCE(SUM(llm_usd),0) llm_usd, COALESCE(AVG(t_total),0) avg_t,
                COALESCE(AVG(s_per_frame),0) spf FROM animation_runs WHERE ts>=? GROUP BY 1 ORDER BY usd DESC, n DESC LIMIT 12""", (since,))]
        by = {k: group(k) for k in ("gpu", "source", "subject", "engine")}
        daily = [dict(r) for r in c.execute("""SELECT strftime('%Y-%m-%d', ts, 'unixepoch') day, COUNT(*) n,
            COALESCE(SUM(gpu_usd),0) gpu_usd, COALESCE(SUM(llm_usd),0) llm_usd FROM animation_runs WHERE ts>=?
            GROUP BY 1 ORDER BY 1""", (since,))]
        recent = [dict(r) for r in c.execute("""SELECT id, ts, question, subject, source, host, gpu, engine, device, res, clip_s,
            t_spec, t_voice, t_render, t_mux, t_total, s_per_frame, llm_model, tok_in, tok_out, llm_usd, gpu_cu, gpu_usd,
            total_usd, ok, error FROM animation_runs ORDER BY id DESC LIMIT 60""")]
        cu_left = None
        if s.get("colab_cu_balance") is not None and s.get("colab_cu_balance_set_at"):
            try:
                t0 = datetime.fromisoformat(s["colab_cu_balance_set_at"]).timestamp()
                used = c.execute("SELECT COALESCE(SUM(gpu_cu),0) FROM animation_runs WHERE ts>=?", (t0,)).fetchone()[0]
                cu_left = {"set": s["colab_cu_balance"], "set_at": s["colab_cu_balance_set_at"], "used_by_clips": used,
                           "left": s["colab_cu_balance"] - used}
            except Exception:
                cu_left = None
    dim = (datetime(now.year + (now.month == 12), now.month % 12 + 1, 1, tzinfo=timezone.utc) -
           datetime(now.year, now.month, 1, tzinfo=timezone.utc)).days
    budget = s.get("anim_month_usd_budget")
    worker = None
    if os.getenv("JEEQGEN_ANIMATOR_URL"):
        try:
            import httpx
            r = httpx.get(os.environ["JEEQGEN_ANIMATOR_URL"].rstrip("/") + "/health", timeout=6,
                          headers={"Authorization": "Bearer " + os.getenv("JEEQGEN_ANIMATOR_TOKEN", "")})
            worker = r.json() if r.status_code == 200 else {"error": f"HTTP {r.status_code}"}
        except Exception as exc:
            worker = {"error": str(exc)[:120]}
    from animator import costs
    return JSONResponse({
        "days": days, "window": window, "month": month, "all": alltime, "by": by, "daily": daily, "recent": recent,
        "budget": {"usd": budget, "spent": month["usd"], "left": None if not budget else budget - month["usd"],
                   "projected": week_usd / 7 * dim, "blocked": bool(budget) and month["usd"] >= budget},
        "colab_cu": cu_left, "worker": worker, "mode": animate.mode(),
        "rates": {"usd_per_cu": costs.usd_per_cu(), "cu_per_hour": costs.CU_PER_HOUR},
        "usd_inr": s.get("usd_inr", 95)}, headers={"Cache-Control": "no-store"})


@router.post("/maruti/api/animations/import")
async def api_animations_import(request: Request):
    """Import Colab's render_out/runs.jsonl (clips rendered on Colab while JEEQGen couldn't be reached)."""
    _need_owner(request)
    import json as _json
    from web import animate
    raw = (await request.body()).decode("utf-8", "replace")
    animate.init_runs()
    added = skipped = 0
    with metering._conn() as c:
        seen = {r[0] for r in c.execute("SELECT key FROM animation_runs WHERE key LIKE 'import:%'")}
    for line in raw.splitlines()[:5000]:
        try:
            rec = _json.loads(line)
        except Exception:
            continue
        key = f"import:{rec.get('ts')}"
        if key in seen:
            skipped += 1
            continue
        row = animate.record_run(rec.get("stats") or {}, key=key, question=str(rec.get("question") or ""),
                                 subject=str(rec.get("subject") or ""), source=str(rec.get("source") or "colab"),
                                 ok=bool(rec.get("ok", True)), error=str(rec.get("error") or ""))
        if rec.get("ts"):
            with metering._conn() as c:
                c.execute("UPDATE animation_runs SET ts=? WHERE key=?", (float(rec["ts"]), key))
        seen.add(key)
        added += 1
    return {"ok": True, "added": added, "skipped": skipped}
