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
