"""
Render worker: lets a JEEQGen server without Blender (e.g. the HF Space) get clips from your laptop or Colab.

    set ANIMATOR_WORKER_TOKEN=some-long-secret
    python -m uvicorn animator.worker:app --host 0.0.0.0 --port 8765
    (expose it with `cloudflared tunnel --url http://localhost:8765`, then set JEEQGEN_ANIMATOR_URL/TOKEN)
"""
import os
import tempfile
import threading
import time
import uuid

from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

app = FastAPI(title="JEEQGen animator worker")
OUT = os.path.join(tempfile.gettempdir(), "animator_worker")
os.makedirs(OUT, exist_ok=True)
_jobs = {}
_slot = threading.Semaphore(1)
STARTED = time.time()
LAST = {"t": time.time()}           # last request that did work (for the idle auto-shutdown in the notebook)


class Job(BaseModel):
    question: str
    subject: str = ""
    topic: str = ""
    answer: str | None = None


def _auth(authorization: str | None):
    tok = os.getenv("ANIMATOR_WORKER_TOKEN", "")
    if not tok or authorization != f"Bearer {tok}":
        raise HTTPException(status_code=401, detail="bad token")


def _work(jid: str, job: Job):
    from animator.pipeline import make_clip
    LAST["t"] = time.time()
    try:
        with _slot:
            _jobs[jid]["status"] = "working"
            info = make_clip(job.question, os.path.join(OUT, jid + ".mp4"), subject=job.subject, topic=job.topic,
                             answer=job.answer, engine=os.getenv("ANIMATOR_ENGINE", "EEVEE"))
        _jobs[jid].update(status="done", stats=info.get("stats"), spec=info.get("spec"))
    except Exception as exc:
        _jobs[jid].update(status="error", error=str(exc)[-300:])
    finally:
        LAST["t"] = time.time()


@app.get("/health")
def health(authorization: str | None = Header(default=None)):
    """Session uptime, so JEEQGen can show what the connected Colab runtime has cost so far (busy or idle)."""
    _auth(authorization)
    from animator.pipeline import machine_info
    from animator import costs
    m = machine_info()
    up = time.time() - STARTED
    return {**m, "uptime_s": round(up), **costs.gpu_cost(m["gpu"], up, m["host"]),
            "jobs": len(_jobs), "busy": any(j["status"] in ("queued", "working") for j in _jobs.values()),
            "idle_s": round(time.time() - LAST["t"]), "llm": os.getenv("ANIMATOR_LLM_MODEL", "")}


@app.post("/render")
def render(job: Job, authorization: str | None = Header(default=None)):
    _auth(authorization)
    jid = uuid.uuid4().hex
    _jobs[jid] = {"status": "queued", "t": time.time()}
    threading.Thread(target=_work, args=(jid, job), daemon=True).start()
    return {"job": jid}


@app.get("/status/{jid}")
def status(jid: str, authorization: str | None = Header(default=None)):
    _auth(authorization)
    if jid not in _jobs:
        raise HTTPException(status_code=404, detail="unknown job")
    return _jobs[jid]


@app.get("/video/{jid}")
def video(jid: str, authorization: str | None = Header(default=None)):
    _auth(authorization)
    p = os.path.join(OUT, jid + ".mp4")
    if not jid.isalnum() or not os.path.exists(p):
        raise HTTPException(status_code=404, detail="not ready")
    return FileResponse(p, media_type="video/mp4")
