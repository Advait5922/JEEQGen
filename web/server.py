"""
FastAPI web server - all routes for JEEQGen.

Run via: python run.py  (or uvicorn web.server:app --port 5051)

Long AI work (generation, grading) runs as a *job*: the browser gets an id
immediately and polls /api/job/<id> for live stage updates, so nothing hits a
proxy timeout and the page can show real progress.
"""

import asyncio
import io
import json
import os
import re
import time
from typing import Dict, List

from fastapi import FastAPI, Request, Form, HTTPException, UploadFile, File, BackgroundTasks
from fastapi.responses import HTMLResponse, RedirectResponse, JSONResponse, FileResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from agents import (
    graph, solve_question, analyze_solution_image, grade_transcript, steps_from_text,
    score_questions, regenerate_question, generate_question_workflow, generate_reference_solution,
)
from agents.question_verifier import verify_batch, verification_enabled, uncovered_weaknesses
from agents.imageprep import MAX_BYTES_IN
from config.llm import BudgetExceeded, budget_status, LLM_PROVIDER, LLM_REASONING, LLM_VISION
from db import (
    USERS, DATA_DIR, get_seen_questions, store_questions, get_user_stats, get_user_history,
    get_profile_question_number, delete_questions, store_weakness, get_weakness, get_weaknesses_for,
    get_weaknesses_by_subject, describe_weakness, get_latest_weakness_id_by_question, get_all_weaknesses,
    delete_weaknesses, delete_all_weaknesses, save_last_generation, get_last_generation,
    compute_weakness_journey, set_weakness_images, aggregate_open_weaknesses, store_question_workflow,
    get_question_workflow, set_weakness_detailed_solution, store_reference_solution, get_reference_solution,
    create_guest, user_exists, touch_user, update_weakness_analysis, compute_topic_mastery, get_overview,
    pick_focus_topics, save_survey_response, get_survey_responses,
)
from web.utils import normalize_latex, render_solution_html, ext_for_content_type
from web.solution_archive import archive_solution_markdown, html_solution_to_markdown
from web.security import sign, unsign, check_rate, start_job, get_job
from web.quickcheck import check_typed_answer

# ─────────────────────────────────────────────────────────────────────────────
# App setup
# ─────────────────────────────────────────────────────────────────────────────

app = FastAPI(title="JEEQGen", docs_url=None, redoc_url=None)

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)

_static_dir = os.path.join(_ROOT, "static")
os.makedirs(_static_dir, exist_ok=True)
app.mount("/static", StaticFiles(directory=_static_dir), name="static")

SOLUTION_IMAGES_DIR = os.path.join(DATA_DIR, "solution_images")
os.makedirs(SOLUTION_IMAGES_DIR, exist_ok=True)
SOLUTION_MD_DIR = os.path.join(DATA_DIR, "solution_markdown")

templates = Jinja2Templates(directory=os.path.join(_ROOT, "templates"))
templates.env.cache = {}

LEGACY_USERS = os.environ.get("JEEQGEN_LEGACY_USERS", "").strip().lower() in {"1", "true", "yes"}
ADMIN_KEY = os.environ.get("JEEQGEN_ADMIN_KEY", "").strip()
USER_AVATARS = ["🚀", "⚡", "🔬", "🧮", "🧪"]
MAX_IMAGES = 6
EXPECTED_COUNT = {"JEE Advanced": 5, "JEE Mains": 10, "IPhO": 5}


def _render_template(name: str, context: dict, status_code: int = 200) -> HTMLResponse:
    context.setdefault("legacy_users", LEGACY_USERS)
    return HTMLResponse(templates.env.get_template(name).render(**context), status_code=status_code)


def _display(username: str) -> str:
    return username.rsplit("-", 1)[0] if re.search(r"-[0-9a-f]{6}$", username or "") else username


templates.env.filters["display"] = _display


# ─────────────────────────────────────────────────────────────────────────────
# Auth - signed cookie; guests need no password
# ─────────────────────────────────────────────────────────────────────────────

COOKIE = "jeeqgen_session"

# ── usage metering + Work Console (owner's monitor) ───────────────────────────────
from web import metering, backup, engagement          # noqa: E402
from web import trial as trial_mod                     # noqa: E402  (live-trial gating)
from web.maruti import router as maruti_router        # noqa: E402
from web.animate import router as animate_router

metering.init()
engagement.init()
backup.start(DATA_DIR)
app.include_router(maruti_router)
app.include_router(animate_router)


def _user_from_scope(scope) -> str:
    from http.cookies import SimpleCookie
    raw = next((v.decode("latin-1") for k, v in scope.get("headers", []) if k == b"cookie"), "")
    morsel = SimpleCookie(raw).get(COOKIE)
    return (unsign(morsel.value) or "") if morsel else ""


app.add_middleware(metering.UsageContextMiddleware, user_from_scope=_user_from_scope)

# ── live-trial UX: banner + gentle modal, injected only for trial sessions ───
_TRIAL_SNIPPET = """
<div id="jqTrialBar">🎓 JEEQGen free trial · <b>__GEN__</b> set(s) &amp; <b>__ATT__</b> attempt(s) left</div>
<div id="jqTrialModal"><div class="bx"><div class="hd">🎓 JEEQGen trial</div>
<p id="jqTrialMsg"></p><button onclick="document.getElementById('jqTrialModal').style.display='none'">Got it</button></div></div>
<style>
#jqTrialBar{position:fixed;left:12px;bottom:12px;z-index:9998;background:rgba(18,26,40,.94);
 border:1px solid #2d3c58;color:#cfe0f5;font:600 13px/1.3 system-ui,sans-serif;padding:9px 14px;
 border-radius:11px;box-shadow:0 8px 24px rgba(0,0,0,.4)}
#jqTrialModal{display:none;position:fixed;inset:0;z-index:9999;background:rgba(4,8,14,.68);
 align-items:center;justify-content:center;padding:22px}
#jqTrialModal .bx{max-width:400px;background:#121a28;border:1px solid #2d3c58;border-radius:18px;
 padding:24px;text-align:center;font-family:system-ui,sans-serif}
#jqTrialModal .hd{font-weight:800;font-size:18px;color:#e8eef6;margin-bottom:8px}
#jqTrialModal p{color:#aab8cf;font-size:15px;line-height:1.6;margin:0 0 18px}
#jqTrialModal button{background:linear-gradient(135deg,#818cf8,#22d3ee);color:#06121a;border:none;
 border-radius:11px;padding:12px 26px;font-weight:700;font-size:15px;cursor:pointer}
</style>
<script>(function(){var _f=window.fetch;window.fetch=function(){return _f.apply(this,arguments).then(function(r){
 if(r&&r.status===402){r.clone().json().then(function(d){jqTrial((d&&d.error)||'')}).catch(function(){
   r.clone().text().then(jqTrial).catch(function(){jqTrial('')})});}return r;});};
 window.jqTrial=function(m){var el=document.getElementById('jqTrialMsg');if(!el)return;
  el.textContent=m||'If you\\'d like full access, email akshatsinghakshat77@gmail.com';
  document.getElementById('jqTrialModal').style.display='flex';};})();</script>
"""


@app.middleware("http")
async def _trial_ux(request: Request, call_next):
    resp = await call_next(request)
    try:
        tok = request.cookies.get(COOKIE)
        uname = unsign(tok) if tok else None
        if not uname or not trial_mod.is_trial(uname):
            return resp
        if "text/html" not in (resp.headers.get("content-type") or ""):
            return resp
        from starlette.responses import Response as _Resp
        body = b""
        async for chunk in resp.body_iterator:
            body += chunk
        text = body.decode("utf-8", "ignore")
        headers = dict(resp.headers); headers.pop("content-length", None)
        if "</body>" in text:
            st = trial_mod.state(uname)
            snip = _TRIAL_SNIPPET.replace("__GEN__", str(st["gen_left"])).replace("__ATT__", str(st["attempt_left"]))
            text = text.replace("</body>", snip + "</body>", 1)
        return _Resp(text.encode("utf-8"), status_code=resp.status_code, headers=headers,
                     media_type=resp.headers.get("content-type"))
    except Exception:
        return resp


def _get_username(request: Request) -> str | None:
    tok = request.cookies.get(COOKIE)
    name = unsign(tok) if tok else None
    if name and user_exists(name):
        return name
    return None


def _set_session(response, request: Request, username: str):
    https = request.url.scheme == "https" or request.headers.get("x-forwarded-proto") == "https"
    response.set_cookie(
        key=COOKIE, value=sign(username), max_age=60 * 60 * 24 * 365, httponly=True,
        samesite="none" if https else "lax", secure=https,
    )
    return response


def _client_key(request: Request, username: str | None) -> str:
    ip = (request.headers.get("x-forwarded-for") or (request.client.host if request.client else "?")).split(",")[0].strip()
    return f"{username or 'anon'}@{ip}"


def _limited(action: str, request: Request, username: str | None):
    wait = check_rate(action, _client_key(request, username))
    if wait is not None:
        mins = max(1, wait // 60)
        raise HTTPException(status_code=429, detail=f"You're going fast! This free demo allows a limited number of "
                                                    f"'{action}' actions per hour. Try again in ~{mins} min.")


def _trial(action: str, username: str | None):
    """Enforce the GrowthGap live-trial budget. action: generate|attempt|solve|other.
    Raises a friendly 402 when the trial is spent; a no-op for normal users."""
    ok, msg = trial_mod.check(action, username or "")
    if not ok:
        raise HTTPException(status_code=402, detail=msg)


@app.exception_handler(HTTPException)
async def _http_exc(request: Request, exc: HTTPException):
    wants_json = "application/json" in (request.headers.get("accept") or "") or request.url.path.startswith(("/api/", "/maruti/api/", "/quick-check", "/hint", "/submit-solution", "/regrade", "/solve-detailed"))
    if wants_json:
        return JSONResponse({"error": exc.detail, "ok": False}, status_code=exc.status_code)
    return _render_template("error.html", {"request": request, "message": exc.detail, "code": exc.status_code,
                                           "username": _get_username(request)}, status_code=exc.status_code)


@app.exception_handler(BudgetExceeded)
async def _budget_exc(request: Request, exc: BudgetExceeded):
    return JSONResponse({"error": str(exc), "ok": False}, status_code=503)


# ─────────────────────────────────────────────────────────────────────────────
# Landing / login
# ─────────────────────────────────────────────────────────────────────────────

@app.get("/", response_class=HTMLResponse)
async def login_page(request: Request):
    user_data = []
    if LEGACY_USERS:
        for i, name in enumerate(USERS):
            stats = get_user_stats(name)
            user_data.append({"name": name, "avatar": USER_AVATARS[i], "stats": stats, "total": sum(stats.values())})
    return _render_template("login.html", {"request": request, "users": user_data, "me": _get_username(request)})


@app.post("/start")
async def start(request: Request, nickname: str = Form("")):
    username = create_guest(nickname)
    return _set_session(RedirectResponse(url="/home", status_code=303), request, username)


@app.get("/try")
async def try_live(request: Request):
    """Entry point from GrowthGap: a fresh guest with a small live-trial budget."""
    username = create_guest("Guest")
    trial_mod.start(username)
    return _set_session(RedirectResponse(url="/home?trial=1", status_code=303), request, username)


@app.get("/resume")
async def resume(request: Request, code: str = ""):
    name = unsign(code.strip())
    if not name or not user_exists(name):
        raise HTTPException(status_code=400, detail="That profile code isn't valid.")
    return _set_session(RedirectResponse(url="/home", status_code=303), request, name)


@app.get("/logout")
async def logout():
    r = RedirectResponse(url="/", status_code=303)
    r.delete_cookie(COOKIE)
    return r


@app.post("/select-user")
async def select_user(request: Request, username: str = Form(...), password: str = Form(...)):
    if not LEGACY_USERS or username not in USERS or password != username:
        raise HTTPException(status_code=401, detail="Incorrect login.")
    return _set_session(RedirectResponse(url="/home", status_code=303), request, username)


@app.get("/healthz")
async def healthz():
    return {"ok": True, "provider": LLM_PROVIDER, "budget": budget_status()}


# ─────────────────────────────────────────────────────────────────────────────
# Home
# ─────────────────────────────────────────────────────────────────────────────

@app.get("/home", response_class=HTMLResponse)
async def home(request: Request):
    username = _get_username(request)
    if not username:
        return RedirectResponse(url="/", status_code=303)
    touch_user(username)
    entries = get_all_weaknesses(username)
    mastery = compute_topic_mastery(entries)
    return _render_template("index.html", {
        "request": request, "subjects": ["Physics", "Chemistry", "Maths"], "username": username,
        "overview": get_overview(entries), "focus": mastery[:3],
        "open_weaknesses": [w["label"] for w in aggregate_open_weaknesses(entries, limit=5)],
    })


@app.get("/history", response_class=HTMLResponse)
async def history(request: Request):
    username = _get_username(request)
    if not username:
        return RedirectResponse(url="/", status_code=303)
    questions = get_user_history(username)
    stats = get_user_stats(username)
    q_weakness: Dict[int, int] = {}
    for q in questions:
        wid = get_latest_weakness_id_by_question(username, q["question_text"])
        if wid:
            q_weakness[q["id"]] = wid
    return _render_template("history.html", {
        "request": request, "username": username, "questions": questions, "stats": stats,
        "total": sum(stats.values()), "question_weakness_map": q_weakness,
    })


@app.post("/delete-questions")
async def delete_questions_route(request: Request):
    username = _get_username(request)
    if not username:
        return RedirectResponse(url="/", status_code=303)
    form = await request.form()
    ids = [int(v) for v in form.getlist("question_ids") if str(v).isdigit()]
    if ids:
        delete_questions(username, ids)
    return RedirectResponse(url="/history", status_code=303)


# ─────────────────────────────────────────────────────────────────────────────
# Generation (job) - generate → verify (2 solves + QC) → repair → store
# ─────────────────────────────────────────────────────────────────────────────

_GEN_STAGES = [("retrieve", "Reading the syllabus"), ("generate", "Drafting questions"),
               ("verify", "Solving each one twice, independently"), ("repair", "Fixing anything that doesn't check out"),
               ("save", "Saving to your profile")]


def _parse_block(text: str):
    opening, qlist = "", []
    if not text:
        return opening, qlist
    txt = text.strip()
    first_line = txt.split("\n", 1)[0].strip()
    if first_line.startswith("Hey smartie"):
        opening = first_line
        body = txt[len(first_line):].strip()
    else:
        body = txt
    matches = re.compile(r"(?ms)^\s*(\d+)\.\s*(.+?)(?=(?:\n\s*\d+\.\s)|\Z)").findall(body)
    if matches:
        return opening, [q.strip() for _, q in matches]
    rev = re.compile(r"(?ms)(?:Revised Question[:\-]*\s*)(.+?)(?=(?:\n\s*Revised Question[:\-]*)|\Z)").findall(body)
    if rev:
        return opening, [q.strip() for q in rev]
    parts = [p.strip() for p in re.split(r"\n\s*\n+", body) if p.strip()]
    parts = [p for p in parts if not p.lower().startswith(("validation", "modification", "revised answer"))]
    for p in parts:
        m = re.match(r"^\s*\d+\.\s*(.*)", p, re.S)
        qlist.append(m.group(1).strip() if m else p)
    return opening, qlist


def _is_error_text(t: str) -> bool:
    return bool(re.match(r"^\s*(Error (generating|validating|rendering)|No relevant chunks|No questions)", t or ""))


def _quality_loop(qs: List[str], goal, subject, topics_list, chunks, weakness_labels, job, debug):
    """Verify every question; regenerate failures (with the concrete reason); ensure weakness coverage."""
    if not verification_enabled():
        scores = score_questions(qs, goal, subject, topics_list)
        return qs, [{"verified": None, "reasons": [], "reference": None, "workflow": {}} for _ in qs], scores

    results = verify_batch(qs, goal, subject, weakness_labels)
    max_rounds = int(os.environ.get("JEEQGEN_REPAIR_ROUNDS", "2"))
    for rnd in range(max_rounds):
        bad = [i for i, r in enumerate(results) if not r["verified"]]
        missing = uncovered_weaknesses(results, weakness_labels) if weakness_labels else []
        if not bad and not missing:
            break
        job.set_stage("repair")
        targets: Dict[int, List[str]] = {}
        spare = [i for i in range(len(qs)) if i not in bad and not results[i].get("exercises_weaknesses")]
        for n, lab in enumerate(missing):                      # assign each uncovered weakness to a slot
            pool = bad or spare
            if pool:
                targets.setdefault(pool[n % len(pool)], []).append(lab)
        redo = sorted(set(bad) | set(targets))
        for i in redo:
            fb = "; ".join(results[i]["reasons"]) or "make it more discriminating"
            qs[i] = regenerate_question(qs[i], 0.0, goal, subject, topics_list, chunks,
                                        avoid=[q for j, q in enumerate(qs) if j != i], feedback=fb,
                                        target_weaknesses=targets.get(i))
        new = verify_batch([qs[i] for i in redo], goal, subject, weakness_labels)
        for i, r in zip(redo, new):
            results[i] = r
        debug.append(f"Repair round {rnd + 1}: regenerated {len(redo)} question(s); verified now = "
                     f"{[bool(r['verified']) for r in results]}")
    return qs, results, []


def _run_generation(job, username, goal, subject, chemistry_subsubject, topics_list):
    seen = get_seen_questions(username, goal, subject)
    entries = get_weaknesses_for(username, goal, topics_list)
    open_w = aggregate_open_weaknesses(entries, limit=5)
    weakness_labels = [w["label"] for w in open_w]

    state = {
        "goal": goal, "subject": subject, "chemistry_subsubject": chemistry_subsubject,
        "topics": topics_list, "chunks": [], "questions": "", "validated_questions": "",
        "rendered_questions": "", "debug_info": [], "seen_questions": seen,
        "weaknesses": weakness_labels, "weakness_targets": open_w, "question_workflows": [],
    }
    job.set_stage("generate")
    result = graph.invoke(state)
    debug = result.get("debug_info", [])
    chunks = result.get("chunks", [])

    raw = result.get("rendered_questions", "")
    cand = [raw, result.get("validated_questions", ""), result.get("questions", "")]
    final_text = next((c for c in cand if c and not _is_error_text(c)), "")
    _, final_list = _parse_block(final_text)
    final_list = [q for q in final_list if q and not _is_error_text(q)]
    if not final_list:
        err = next((c for c in cand if c), "") or "The model returned nothing."
        raise RuntimeError("Question generation failed: " + err[:200])
    want = EXPECTED_COUNT.get(goal)
    if want and len(final_list) > want:
        final_list = final_list[:want]

    job.set_stage("verify")
    final_list, ver, scores = _quality_loop(final_list, goal, subject, topics_list, chunks, weakness_labels, job, debug)

    # Never show a question with a CONTENT flaw (contradiction, missing data, ambiguous, no agreed answer).
    # Ones that only missed the difficulty band are kept, with the "couldn't fully verify" note.
    _FATAL = ("contradictory", "missing data", "not uniquely", "disagreed", "not well-posed", "could not be solved",
              "definite answer", "numerical methods", "inconsistent", "outside the syllabus",
              "physically invalid")
    keep = [i for i, v in enumerate(ver) if v.get("verified") is not False or
            not any(f in " ".join(v.get("reasons", [])).lower() for f in _FATAL)]
    withheld = len(final_list) - len(keep)
    if keep and withheld:
        final_list, ver = [final_list[i] for i in keep], [ver[i] for i in keep]
        scores = [scores[i] for i in keep] if scores and len(scores) > max(keep) else scores
        debug.append(f"Withheld {withheld} question(s) that failed content checks after repair.")

    job.set_stage("save")
    meta = []
    for q, v in zip(final_list, ver):
        wf = v.get("workflow") or {}
        ref = v.get("reference")
        if ref and ref.get("parts"):
            store_reference_solution(q, ref)
        if wf:
            store_question_workflow(q, wf)
        meta.append({
            "verified": v.get("verified"), "reasons": v.get("reasons", []),
            "confidence": (ref or {}).get("confidence"), "answer_type": wf.get("expected_answer_form", ""),
            "exercises": v.get("exercises_weaknesses", []),
            "difficulty": (v.get("difficulty") or {}).get("score"),
            "hints": _make_hints(wf),
        })
    store_questions(username, goal, subject, final_list)
    save_last_generation(username, goal, subject, topics_list, final_list, scores, meta)
    try:                                   # start the 3D explainer clips now, so they're ready while the user reads
        from web.animate import enqueue_batch
        enqueue_batch(final_list, subject, ", ".join(topics_list) if isinstance(topics_list, list) else str(topics_list or ""))
    except Exception as exc:
        print(f"[animate] could not queue clips: {exc}", flush=True)
    n_ok = sum(1 for m in meta if m["verified"])
    return {"redirect": "/last-questions", "count": len(final_list), "verified": n_ok, "withheld": withheld}


def _make_hints(wf: dict) -> List[str]:
    """Three progressive hints built from the verified solution notes (no extra AI call)."""
    h = []
    concepts = wf.get("concepts_tested") or []
    if concepts:
        h.append("Think about: " + ", ".join(map(str, concepts)) + ".")
    if wf.get("misconception_trap"):
        h.append("Watch out - a tempting first move is wrong: " + str(wf["misconception_trap"]))
    if wf.get("key_insight"):
        h.append("Key idea: " + str(wf["key_insight"]))
    steps = wf.get("solution_steps") or []
    if steps:
        h.append("First step - " + re.sub(r"^Step \d+:\s*", "", str(steps[0])))
    return h[:4]


@app.post("/generate")
async def generate(request: Request, goal: str = Form(...), subject: str = Form(...),
                   chemistry_subsubject: str = Form(""), topics: str = Form(...)):
    username = _get_username(request)
    if not username:
        return RedirectResponse(url="/", status_code=303)
    if goal not in EXPECTED_COUNT:
        raise HTTPException(status_code=400, detail="Unknown exam goal.")
    if subject not in {"Physics", "Chemistry", "Maths"}:
        raise HTTPException(status_code=400, detail="Unknown subject.")
    topics_list = [t.strip()[:80] for t in topics.split(",") if t.strip()][:8]
    if not topics_list:
        return RedirectResponse(url="/home?err=topics", status_code=303)
    _limited("generate", request, username)
    _trial("generate", username)
    job = start_job(username, _GEN_STAGES,
                    lambda j: _run_generation(j, username, goal, subject, chemistry_subsubject, topics_list))
    return RedirectResponse(url=f"/generating/{job.id}", status_code=303)


@app.post("/smart-practice")
async def smart_practice(request: Request, goal: str = Form("JEE Advanced"), subject: str = Form("Physics")):
    """One tap: practise the weakest topics for this subject."""
    username = _get_username(request)
    if not username:
        return RedirectResponse(url="/", status_code=303)
    entries = [e for e in get_all_weaknesses(username) if e.get("subject") == subject]
    topics_list = pick_focus_topics(entries, limit=3)
    if not topics_list:
        return RedirectResponse(url="/home?err=notopics", status_code=303)
    _limited("generate", request, username)
    _trial("generate", username)
    job = start_job(username, _GEN_STAGES, lambda j: _run_generation(j, username, goal, subject, "", topics_list))
    return RedirectResponse(url=f"/generating/{job.id}", status_code=303)


@app.get("/generating/{job_id}", response_class=HTMLResponse)
async def generating(request: Request, job_id: str):
    username = _get_username(request)
    if not username:
        return RedirectResponse(url="/", status_code=303)
    if not get_job(job_id, username):
        return RedirectResponse(url="/home", status_code=303)
    return _render_template("progress.html", {"request": request, "job_id": job_id, "username": username,
                                              "title": "Building your problem set",
                                              "sub": "Every question is solved twice by independent AI examiners before you see it."})


@app.get("/api/job/{job_id}")
async def api_job(request: Request, job_id: str):
    username = _get_username(request)
    if not username:
        return JSONResponse({"error": "Not signed in"}, status_code=401)
    job = get_job(job_id, username)
    if not job:
        return JSONResponse({"error": "Unknown job"}, status_code=404)
    return job.public()


@app.get("/last-questions", response_class=HTMLResponse)
async def last_questions(request: Request):
    username = _get_username(request)
    if not username:
        return RedirectResponse(url="/", status_code=303)
    last = get_last_generation(username)
    if not last or not last.get("questions"):
        return RedirectResponse(url="/home", status_code=303)
    goal, subject, topics_str = last["goal"], last["subject"], last["topics"]
    final_list = last["questions"]
    meta = last.get("meta") or [{} for _ in final_list]
    weakness_entries = get_weaknesses_for(username, goal, [t.strip() for t in topics_str.split(",") if t.strip()])
    weakness_count = len(aggregate_open_weaknesses(weakness_entries, limit=5))
    q_weakness_map = {}
    for idx, q in enumerate(final_list, start=1):
        wid = get_latest_weakness_id_by_question(username, q)
        if wid:
            q_weakness_map[idx] = wid
    return _render_template("result.html", {
        "request": request, "validated_list": final_list, "meta": meta, "goal": goal, "subject": subject,
        "topics": topics_str, "username": username, "weakness_count": weakness_count,
        "question_weakness_map": q_weakness_map,
    })


# ─────────────────────────────────────────────────────────────────────────────
# Solving, hints, quick check
# ─────────────────────────────────────────────────────────────────────────────

@app.post("/solve", response_class=HTMLResponse)
async def solve(request: Request, question: str = Form(...), subject: str = Form(""), goal: str = Form("")):
    username = _get_username(request)
    if not username:
        return RedirectResponse(url="/", status_code=303)
    _limited("solve", request, username)
    _trial("solve", username)
    ref = get_reference_solution(question)
    raw = await asyncio.to_thread(solve_question, question, subject, goal, None, ref)
    return _render_template("answer.html", {"request": request, "question": question,
                                            "solution": render_solution_html(raw), "username": username,
                                            "verified": bool(ref and ref.get("confidence") in {"high", "medium"})})


@app.post("/hint")
async def hint(request: Request, question: str = Form(...), level: int = Form(1)):
    username = _get_username(request)
    if not username:
        return JSONResponse({"error": "Not signed in"}, status_code=401)
    _limited("hint", request, username)
    hints = _make_hints(get_question_workflow(question) or {})
    if not hints:
        return {"ok": True, "hint": "No hint is stored for this question - try the full solution.", "last": True}
    lvl = max(1, min(level, len(hints)))
    return {"ok": True, "hint": hints[lvl - 1], "level": lvl, "total": len(hints), "last": lvl >= len(hints)}


@app.post("/quick-check")
async def quick_check(request: Request, question: str = Form(...), answer: str = Form(...), reveal: str = Form("")):
    username = _get_username(request)
    if not username:
        return JSONResponse({"error": "Not signed in"}, status_code=401)
    _limited("quick", request, username)
    _trial("attempt", username)
    ref = get_reference_solution(question)
    if not ref:
        return JSONResponse({"ok": False, "error": "No verified answer stored for this question."}, status_code=404)
    res = await asyncio.to_thread(check_typed_answer, answer[:200], question, ref)
    if res.get("ok") and not (reveal == "1" or res.get("correct")):
        res.pop("reference_answer", None)               # don't leak the answer on a wrong try
    return res


# ─────────────────────────────────────────────────────────────────────────────
# Submit handwritten solution (job)
# ─────────────────────────────────────────────────────────────────────────────

_SUBMIT_STAGES = [("prep", "Preparing your pages"), ("reading", "Reading your handwriting"),
                  ("reference", "Checking against the verified answer"), ("judging", "Comparing step by step"),
                  ("verifying", "Double-checking every mistake we found"), ("profile", "Updating your learning profile")]


def _valid_image(data: bytes) -> bool:
    try:
        from PIL import Image
        Image.open(io.BytesIO(data)).verify()
        return True
    except Exception:
        return False


def _ensure_reference(question: str, subject: str, goal: str, workflow):
    ref = get_reference_solution(question)
    if ref is None or not ref.get("parts"):
        ref = generate_reference_solution(question, subject, goal, workflow)
        if ref and ref.get("parts"):
            store_reference_solution(question, ref)
    return ref


def _run_submission(job, username, question, subject, goal, topics_list, image_payload):
    job.set_stage("reading")
    try:
        prior_entries = get_weaknesses_by_subject(username, subject)
        prior_labels = [p["label"] for p in aggregate_open_weaknesses(prior_entries, limit=20)]
    except Exception as exc:
        print(f"[submit] prior weaknesses failed: {exc}")
        prior_labels = []
    workflow = get_question_workflow(question)

    # run reference lookup/generation in parallel with the (slow) handwriting read
    from config.llm import ContextPool as ThreadPoolExecutor
    from agents.grader import transcribe_images
    with ThreadPoolExecutor(max_workers=2) as ex:
        f_ref = ex.submit(_ensure_reference, question, subject, goal, workflow)
        f_tr = ex.submit(transcribe_images, [(b, ct) for (b, ct, _) in image_payload], subject, goal)
        job.set_stage("reference")
        reference = f_ref.result()
        transcript = f_tr.result()
    analysis = grade_transcript(question, subject, goal, transcript, reference or {}, workflow, prior_labels,
                                on_stage=lambda s: job.set_stage(s))
    job.set_stage("profile")
    wid = store_weakness(username, goal, subject, topics_list, question, analysis)
    _save_images(wid, username, image_payload)
    return {"weakness_id": wid, "verdict": analysis.get("verdict"), "summary": analysis.get("summary"),
            "redirect": f"/analysis/{wid}"}


def _save_images(weakness_id: int, username: str, image_payload):
    saved = []
    try:
        entry_dir = os.path.join(SOLUTION_IMAGES_DIR, str(weakness_id))
        os.makedirs(entry_dir, exist_ok=True)
        for idx, (data, ctype, original_name) in enumerate(image_payload, start=1):
            fname = f"page{idx:02d}{ext_for_content_type(ctype, original_name)}"
            with open(os.path.join(entry_dir, fname), "wb") as f:
                f.write(data)
            saved.append(fname)
        if saved:
            set_weakness_images(weakness_id, username, saved)
    except Exception as exc:
        print(f"[submit] image save failed for {weakness_id}: {exc}")


@app.post("/submit-solution")
async def submit_solution(request: Request, background_tasks: BackgroundTasks, question: str = Form(...),
                          subject: str = Form(""), goal: str = Form(""), topics: str = Form(""),
                          images: List[UploadFile] = File(...)):
    username = _get_username(request)
    if not username:
        return JSONResponse({"error": "Please sign in first."}, status_code=401)
    if not images:
        return JSONResponse({"error": "No images provided"}, status_code=400)
    if len(images) > MAX_IMAGES:
        return JSONResponse({"error": f"Please upload at most {MAX_IMAGES} pages."}, status_code=400)
    _limited("submit", request, username)
    _trial("attempt", username)

    image_payload = []
    for img in images:
        data = await img.read()
        if not data:
            continue
        if len(data) > MAX_BYTES_IN:
            return JSONResponse({"error": f"'{img.filename}' is larger than {MAX_BYTES_IN // (1024 * 1024)} MB."}, status_code=413)
        if not _valid_image(data):
            return JSONResponse({"error": f"'{img.filename}' isn't an image we can read (JPG/PNG/WebP, please - convert HEIC first)."}, status_code=415)
        image_payload.append((data, img.content_type or "image/png", img.filename or ""))
    if not image_payload:
        return JSONResponse({"error": "All uploaded files were empty"}, status_code=400)

    topics_list = [t.strip() for t in topics.split(",") if t.strip()]
    job = start_job(username, _SUBMIT_STAGES,
                    lambda j: _run_submission(j, username, question, subject, goal, topics_list, image_payload))
    return {"ok": True, "job_id": job.id, "page_count": len(image_payload)}


@app.post("/regrade/{weakness_id}")
async def regrade(request: Request, weakness_id: int, transcript: str = Form(...)):
    """Student corrects what we read; we re-judge the corrected text (no image call)."""
    username = _get_username(request)
    if not username:
        return JSONResponse({"error": "Not signed in"}, status_code=401)
    entry = get_weakness(weakness_id, username)
    if not entry:
        return JSONResponse({"error": "Not found"}, status_code=404)
    _limited("regrade", request, username)
    _trial("attempt", username)
    steps = steps_from_text(transcript[:6000])
    if not steps:
        return JSONResponse({"error": "The transcription is empty."}, status_code=400)
    old = entry["analysis"]
    # final answer(s): last non-empty line unless the old analysis recorded explicit ones
    fa = dict(old.get("student_answers") or {})
    last_line = steps[-1]["text"]
    m = re.search(r"(?:=|answer|ans)[:\s]*([^=]+)$", last_line, re.IGNORECASE)
    fa = {"overall": (m.group(1).strip() if m else last_line)} if len(entry["analysis"].get("reference_answers") or {1: 1}) <= 1 else fa
    t = {"has_attempt": True, "legibility": 1.0, "steps": steps, "final_answers": fa, "notes": "student-corrected"}
    question = entry["question_text"]
    workflow = get_question_workflow(question)
    prior_entries = [e for e in get_weaknesses_by_subject(username, entry["subject"]) if e["id"] != weakness_id]
    prior_labels = [p["label"] for p in aggregate_open_weaknesses(prior_entries, limit=20)]

    def work():
        ref = _ensure_reference(question, entry["subject"], entry["goal"], workflow)
        return grade_transcript(question, entry["subject"], entry["goal"], t, ref or {}, workflow, prior_labels)

    analysis = await asyncio.to_thread(work)
    analysis["student_corrected"] = True
    update_weakness_analysis(weakness_id, username, analysis)
    return {"ok": True, "verdict": analysis.get("verdict"), "redirect": f"/analysis/{weakness_id}"}


@app.post("/solve-detailed")
async def solve_detailed(request: Request, question: str = Form(...), subject: str = Form(""),
                         goal: str = Form(""), weakness_id: str = Form("")):
    username = _get_username(request)
    if not username:
        return JSONResponse({"error": "Not signed in"}, status_code=401)
    _limited("solve", request, username)
    _trial("solve", username)
    try:
        wid_int = int(weakness_id) if weakness_id else None
    except (TypeError, ValueError):
        wid_int = None
    ref = get_reference_solution(question)
    if wid_int:
        entry = get_weakness(wid_int, username)
        if not entry:
            return JSONResponse({"error": "Analysis not found"}, status_code=404)
        question, subject, goal = entry["question_text"], entry["subject"], entry["goal"]
        ref = get_reference_solution(question)
        cached = (entry.get("detailed_solution_html") or "").strip()
        if cached:
            return JSONResponse({"ok": True, "solution": cached})
        prior = entry.get("analysis") if isinstance(entry.get("analysis"), dict) else None
        try:
            raw = await asyncio.to_thread(solve_question, question, subject, goal, prior, ref)
            html = render_solution_html(raw)
            if not raw.startswith("Error generating solution"):
                set_weakness_detailed_solution(wid_int, username, html)
                _archive_detailed_solution(entry, raw)
            return JSONResponse({"ok": True, "solution": html})
        except Exception as e:
            return JSONResponse({"ok": False, "error": str(e)}, status_code=500)
    try:
        raw = await asyncio.to_thread(solve_question, question, subject, goal, None, ref)
        return JSONResponse({"ok": True, "solution": render_solution_html(raw)})
    except Exception as e:
        return JSONResponse({"ok": False, "error": str(e)}, status_code=500)


@app.get("/analysis/{weakness_id}", response_class=HTMLResponse)
async def view_analysis(request: Request, weakness_id: int):
    username = _get_username(request)
    if not username:
        return RedirectResponse(url="/", status_code=303)
    entry = get_weakness(weakness_id, username)
    if not entry:
        raise HTTPException(status_code=404, detail="Analysis not found")
    image_urls = [f"/solution-image/{weakness_id}/{fname}" for fname in (entry.get("images") or [])]
    transcript_text = "\n".join(s.get("text", "") for s in (entry["analysis"].get("transcription") or []))
    return _render_template("analysis.html", {"request": request, "username": username, "entry": entry,
                                              "analysis": entry["analysis"], "image_urls": image_urls,
                                              "transcript_text": transcript_text})


@app.get("/solution-image/{weakness_id}/{filename}")
async def solution_image(request: Request, weakness_id: int, filename: str):
    username = _get_username(request)
    if not username:
        raise HTTPException(status_code=401, detail="Not signed in")
    entry = get_weakness(weakness_id, username)
    if not entry or filename not in (entry.get("images") or []):
        raise HTTPException(status_code=404, detail="Not found")
    file_path = os.path.join(SOLUTION_IMAGES_DIR, str(weakness_id), filename)
    if not os.path.isfile(file_path):
        raise HTTPException(status_code=404, detail="File missing")
    return FileResponse(file_path)


# ─────────────────────────────────────────────────────────────────────────────
# Learning profile
# ─────────────────────────────────────────────────────────────────────────────

@app.get("/character-profile", response_class=HTMLResponse)
async def character_profile(request: Request):
    username = _get_username(request)
    if not username:
        return RedirectResponse(url="/", status_code=303)
    entries = get_all_weaknesses(username)

    label_counts: Dict[str, int] = {}
    topic_counts: Dict[str, int] = {}
    for e in entries:
        for w in (e.get("analysis", {}).get("weaknesses", []) or []):
            w = (w or "").strip()
            if w:
                label_counts[w] = label_counts.get(w, 0) + 1
        for t in (e.get("topics", "") or "").split(","):
            t = t.strip()
            if t:
                topic_counts[t] = topic_counts.get(t, 0) + 1

    journey = compute_weakness_journey(entries)
    improved_labels = {key[3] for key in journey["improved_keys"]}
    open_w = aggregate_open_weaknesses(entries, limit=50)
    open_labels = {w["label"] for w in open_w}
    weakness_chips = sorted(
        [(label, count, label in improved_labels and label not in open_labels, describe_weakness(entries, label))
         for label, count in label_counts.items()],
        key=lambda t: (t[2], -t[1], t[0]),
    )
    mastery = compute_topic_mastery(entries)
    profile_code = sign(username)
    return _render_template("character_profile.html", {
        "request": request, "username": username, "entries": entries, "weakness_chips": weakness_chips,
        "topic_chips": sorted(topic_counts.items(), key=lambda kv: (-kv[1], kv[0])),
        "improvements": journey["improvements"], "improved_count": len(journey["improvements"]),
        "total_entries": len(entries), "mastery": mastery, "overview": get_overview(entries),
        "open_weaknesses": open_w, "profile_code": profile_code,
        "mastery_json": json.dumps([{"t": m["topic"], "m": m["mastery"], "n": m["attempts"], "l": m["level"]} for m in mastery]),
    })


@app.post("/delete-weaknesses")
async def delete_weaknesses_route(request: Request):
    username = _get_username(request)
    if not username:
        return RedirectResponse(url="/", status_code=303)
    form = await request.form()
    if form.get("delete_all") == "1":
        for e in get_all_weaknesses(username):
            _remove_solution_dir(e.get("id"))
        delete_all_weaknesses(username)
    else:
        ids = [int(v) for k, v in form.multi_items() if k == "wid" and str(v).isdigit()]
        for wid in ids:
            if get_weakness(wid, username):
                _remove_solution_dir(wid)
        if ids:
            delete_weaknesses(username, ids)
    return RedirectResponse(url="/character-profile", status_code=303)


# ─────────────────────────────────────────────────────────────────────────────
# Surveys (validation studies) - public forms, key-protected results
# ─────────────────────────────────────────────────────────────────────────────

_SURVEYS = {"aspirants": "survey_aspirants.html", "iitians": "survey_iitians.html"}


@app.get("/survey/{kind}", response_class=HTMLResponse)
async def survey_page(request: Request, kind: str):
    if kind not in _SURVEYS:
        raise HTTPException(status_code=404, detail="Unknown survey")
    return HTMLResponse(open(os.path.join(_ROOT, "templates", _SURVEYS[kind]), encoding="utf-8").read())


@app.get("/api/survey-items")
async def survey_items():
    path = os.path.join(_ROOT, "static", "survey_items.json")
    if os.path.exists(path):
        raw = json.load(open(path, encoding="utf-8"))
        return JSONResponse(raw if isinstance(raw, dict) else {"items": raw})
    return JSONResponse({"items": []})


@app.post("/api/survey/{kind}")
async def survey_submit(request: Request, kind: str):
    if kind not in _SURVEYS:
        raise HTTPException(status_code=404, detail="Unknown survey")
    _limited("survey", request, None)
    try:
        payload = await request.json()
    except Exception:
        raise HTTPException(status_code=400, detail="Bad JSON")
    if not isinstance(payload, dict) or len(json.dumps(payload)) > 40000:
        raise HTTPException(status_code=400, detail="Invalid response")
    return {"ok": True, "id": save_survey_response(kind, payload)}


@app.post("/api/track")
async def track(request: Request):
    """Anonymous engagement beacon (time per screen, feature counts). No PII; see web/engagement.py."""
    try:
        payload = await request.json()
    except Exception:
        return JSONResponse({"ok": False}, status_code=204)
    if not isinstance(payload, dict) or len(json.dumps(payload)) > 8000:
        return JSONResponse({"ok": False}, status_code=204)
    session = _get_username(request) or str(payload.get("sid") or "anon")[:64]
    try:
        n = engagement.record(session, payload)
    except Exception:
        n = 0
    return JSONResponse({"ok": True, "n": n})


@app.get("/survey-results")
async def survey_results(request: Request, key: str = "", kind: str = "", fmt: str = "json"):
    if not ADMIN_KEY or key != ADMIN_KEY:
        raise HTTPException(status_code=403, detail="Forbidden")
    rows = get_survey_responses(kind or None)
    if fmt == "csv":
        import csv
        buf = io.StringIO()
        keys = sorted({k for r in rows for k in r["payload"].keys()})
        w = csv.writer(buf)
        w.writerow(["id", "kind", "created_at"] + keys)
        for r in rows:
            w.writerow([r["id"], r["kind"], r["created_at"]] + [json.dumps(r["payload"].get(k), ensure_ascii=False) if isinstance(r["payload"].get(k), (dict, list)) else r["payload"].get(k, "") for k in keys])
        return PlainTextResponse(buf.getvalue(), media_type="text/csv")
    return {"count": len(rows), "responses": rows}


# ─────────────────────────────────────────────────────────────────────────────
# Private helpers
# ─────────────────────────────────────────────────────────────────────────────

def _archive_detailed_solution(entry: dict, solution_markdown: str):
    try:
        question_number = get_profile_question_number(entry["username"], entry.get("question_text", ""))
        topics = [t.strip() for t in (entry.get("topics") or "").split(",") if t.strip()]
        archive_solution_markdown(
            username=entry["username"], goal=entry.get("goal", ""), subject=entry.get("subject", ""),
            topics=topics, question=entry.get("question_text", ""), solution_markdown=solution_markdown,
            question_number=question_number, analysis_id=entry["id"], created_at=entry.get("created_at", ""),
            output_root=SOLUTION_MD_DIR,
        )
    except Exception as exc:
        print(f"[solution-archive] failed for analysis {entry.get('id')}: {exc}", flush=True)


def _remove_solution_dir(weakness_id):
    if not weakness_id:
        return
    import shutil
    path = os.path.join(SOLUTION_IMAGES_DIR, str(weakness_id))
    try:
        if os.path.isdir(path):
            shutil.rmtree(path, ignore_errors=True)
    except Exception as exc:
        print(f"[delete] Could not remove {path}: {exc}")
