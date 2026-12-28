"""
Question -> SceneSpec -> voiceover -> Blender render -> MP4.

    python -m animator "A block of mass 2 kg ..." --subject physics -o block.mp4
    python -m animator --spec animator/examples/ring_axis.json -o ring.mp4          # skip the model
    python -m animator --spec spec.json --engine WORKBENCH --res 854x480 -o fast.mp4  # quick preview

The scene writer is any OpenAI-compatible endpoint:
  ANIMATOR_LLM_URL   default http://localhost:1234/v1   (LM Studio; Ollama is http://localhost:11434/v1)
  ANIMATOR_LLM_MODEL default jeeqgen-animator-qwen3-4b  (the fine-tuned GGUF loaded in LM Studio)
  ANIMATOR_LLM_KEY   default "lm-studio"
  ANIMATOR_LLM_SHORT_PROMPT=1 (default) uses the short prompt the fine-tune was trained with; set 0 for a
                     base model, which then gets the full catalogue + examples.
Rendering: ANIMATOR_BLENDER = path to blender(.exe); if unset, uses PATH, the default Windows install
folders, or the `bpy` pip module.
"""
import argparse
import glob
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Optional

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass
from animator import prompt as P
from animator.schema import response_format
from animator.spec import best_view, extract_json, fix_pivot_swing, normalize, validate

HERE = os.path.dirname(os.path.abspath(__file__))
SCENE_SCRIPT = os.path.join(HERE, "blender_scene.py")


# ─────────────────────────────────────────────────────────────────────────────
# Scene writer
# ─────────────────────────────────────────────────────────────────────────────

def _client(url=None, key=None):
    from openai import OpenAI
    return OpenAI(base_url=url or os.getenv("ANIMATOR_LLM_URL", "http://localhost:1234/v1"),
                  api_key=key or os.getenv("ANIMATOR_LLM_KEY", "lm-studio"), timeout=180)


def write_spec(question: str, subject: str = "", topic: str = "", answer: Optional[str] = None,
               model: Optional[str] = None, url: Optional[str] = None, key: Optional[str] = None,
               short_prompt: Optional[bool] = None, tries: int = 3, temperature: float = 0.4, log=print) -> dict:
    """Ask the model for a SceneSpec and repair it from the validator's messages. Returns
    {"spec", "errors", "attempts", "raw"}; spec is None if it never validated."""
    model = model or os.getenv("ANIMATOR_LLM_MODEL", "jeeqgen-animator-qwen3-4b")
    if short_prompt is None:
        short_prompt = os.getenv("ANIMATOR_LLM_SHORT_PROMPT", "1") != "0"
    system = P.SYSTEM_SHORT if short_prompt else P.system_long()
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": P.user_msg(question, subject, topic)}]
    cli = _client(url, key)
    # grammar-constrained decoding (JSON schema) for local/open models: LM Studio, vLLM, llama.cpp server
    # ANIMATOR_LLM_GRAMMAR: 1 = full schema (fast on vLLM), lite = shape only (fast on LM Studio / llama.cpp), 0 = off
    gmode = os.getenv("ANIMATOR_LLM_GRAMMAR", "1").strip().lower()
    grammar = gmode != "0" and not str(model).startswith(("gpt-", "o1", "o3", "o4"))
    raw, errs = "", ["no output"]
    usage = {"model": model, "in": 0, "out": 0, "seconds": 0.0}
    t_all = time.time()
    for attempt in range(1, tries + 1):
        kw = {"model": model, "messages": msgs, "max_tokens": 2600}
        if not str(model).startswith(("gpt-5", "o1", "o3", "o4")):
            kw["temperature"] = temperature
        else:
            kw.pop("max_tokens")
            kw["max_completion_tokens"] = 8000
        if grammar:
            kw["response_format"] = response_format(lite=(gmode == "lite"))
        t = time.time()
        try:
            r = cli.chat.completions.create(**kw)
        except Exception as exc:                       # server without JSON-schema support: retry unconstrained
            if not grammar or "response_format" not in kw:
                raise
            log(f"[animator] server refused the JSON schema ({exc.__class__.__name__}); continuing without it")
            grammar = False
            kw.pop("response_format")
            r = cli.chat.completions.create(**kw)
        u = getattr(r, "usage", None)
        if u is not None:
            usage["in"] += getattr(u, "prompt_tokens", 0) or 0
            usage["out"] += getattr(u, "completion_tokens", 0) or 0
        raw = r.choices[0].message.content or ""
        spec = extract_json(raw)
        if isinstance(spec, dict) and isinstance(spec.get("objects"), list):
            fixed = fix_pivot_swing(spec, question)   # a pivoted rod turns about its end: rebuild a spun or slid swing
            if fixed:
                log("[animator] pivot swing repaired: " + "; ".join(fixed))
            v = best_view(spec)                   # fix a bad camera angle here instead of costing a retry
            if v != spec.get("view", "iso"):
                log(f"[animator] camera view {spec.get('view', 'iso')} -> {v} so nothing points at the lens")
                spec["view"] = v
        errs = validate(spec, answer) if spec is not None else ["output was not valid JSON"]
        log(f"[animator] attempt {attempt}: {len(errs)} problem(s) in {time.time() - t:.1f}s")
        if not errs:
            usage["seconds"] = round(time.time() - t_all, 1)
            return {"spec": normalize(spec), "errors": [], "attempts": attempt, "raw": raw, "usage": usage}
        msgs += [{"role": "assistant", "content": raw[:6000]}, {"role": "user", "content": P.repair_msg(errs)}]
    usage["seconds"] = round(time.time() - t_all, 1)
    return {"spec": None, "errors": errs, "attempts": tries, "raw": raw, "usage": usage}


# ─────────────────────────────────────────────────────────────────────────────
# Rendering
# ─────────────────────────────────────────────────────────────────────────────

def find_blender() -> Optional[list]:
    """Command prefix that runs a script inside Blender, or None."""
    exe = os.getenv("ANIMATOR_BLENDER") or shutil.which("blender")
    if not exe and os.name == "nt":
        hits = sorted(glob.glob(r"C:\Program Files\Blender Foundation\Blender*\blender.exe")) + \
               sorted(glob.glob(os.path.expandvars(r"%LOCALAPPDATA%\Programs\Blender Foundation\Blender*\blender.exe")))
        exe = hits[-1] if hits else None
    if not exe and sys.platform == "darwin" and os.path.exists("/Applications/Blender.app/Contents/MacOS/Blender"):
        exe = "/Applications/Blender.app/Contents/MacOS/Blender"
    if exe:
        return [exe, "-b", "--factory-startup", "-noaudio", "-P", SCENE_SCRIPT, "--"]
    try:
        import importlib.util
        if importlib.util.find_spec("bpy"):
            return [sys.executable, SCENE_SCRIPT]
    except Exception:
        pass
    return None


def run_blender(job: dict, log=print, timeout: int = 1800) -> str:
    """Run the scene script in Blender, printing progress (frame N/M, ETA) as it renders."""
    import re as _re
    cmd = find_blender()
    if not cmd:
        raise RuntimeError("Blender not found. Install Blender 4.2+ (or `pip install bpy`) or set ANIMATOR_BLENDER.")
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as fh:
        json.dump(job, fh)
        path = fh.name
    total = None
    if job.get("timings") and not job.get("dry") and job.get("still") is None:
        total = 1 + int(round((job["timings"][-1][1] + 0.9) * int(job.get("fps", 24))))
    frame_re = _re.compile(r"Video append frame (\d+)|Saved: .*?(\d+)\.png|^Fra:(\d+)")
    out_lines, t0, last_pct = [], time.time(), -1
    try:
        p = subprocess.Popen(cmd + [path], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                             encoding="utf-8", errors="replace")
        for line in p.stdout:
            out_lines.append(line)
            if len(out_lines) > 4000:
                del out_lines[:2000]
            if line.startswith("ANIMATOR_DEVICE"):
                log("[animator] render device: " + line.split(" ", 1)[1].strip())
            m = frame_re.search(line)
            if m and total:
                f = int(next(g for g in m.groups() if g))
                pct = int(100 * f / total)
                if pct // 10 > last_pct // 10:
                    el = time.time() - t0
                    eta = el / max(f, 1) * (total - f)
                    log(f"[animator] render {pct:3d}%  frame {f}/{total}  {el:.0f}s elapsed, ~{eta:.0f}s left")
                    last_pct = pct
            if time.time() - t0 > timeout:
                p.kill()
                raise RuntimeError(f"Blender timed out after {timeout}s")
        p.wait()
        text = "".join(out_lines)
        if p.returncode != 0 or ("Traceback" in text and not job.get("dry")):
            raise RuntimeError("Blender failed:\n" + text[-2500:])
        log(f"[animator] blender done in {time.time() - t0:.0f}s")
        return text
    finally:
        os.unlink(path)


def machine_info() -> dict:
    """Where this render runs: host type and GPU name (nvidia-smi when present)."""
    import platform
    host = "colab" if (os.getenv("COLAB_RELEASE_TAG") or os.path.isdir("/content/sample_data")) else \
        os.getenv("ANIMATOR_HOST", "laptop")
    gpu = os.getenv("ANIMATOR_GPU_NAME", "")
    if not gpu and shutil.which("nvidia-smi"):
        try:
            gpu = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True,
                                 text=True, timeout=10).stdout.strip().splitlines()[0]
        except Exception:
            gpu = ""
    return {"host": host, "gpu": gpu or ("CPU / integrated graphics" if host != "colab" else "CPU"),
            "machine": platform.node()[:40]}


def ffmpeg_exe() -> str:
    exe = os.getenv("ANIMATOR_FFMPEG") or shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        raise RuntimeError("ffmpeg not found: install it or `pip install imageio-ffmpeg`.")


def render(spec: dict, out_mp4: str, engine: str = "EEVEE", res=(1280, 720), fps: int = 24,
           voice: Optional[str] = None, samples: int = 16, keep: bool = False, log=print) -> dict:
    """Voiceover first (it sets the timing), then the picture, then mux. Returns the clip info with
    'stats': where it ran, the GPU, seconds per stage and the GPU cost (see animator/costs.py)."""
    from animator import tts, costs
    spec = normalize(spec)
    if engine == "EEVEE" and machine_info()["host"] == "colab" and os.getenv("ANIMATOR_COLAB_EEVEE") != "1":
        engine = "CYCLES"          # Colab VMs have no GPU OpenGL/EGL: EEVEE falls back to slow software rendering
        log("[animator] Colab: using Cycles on the GPU (EEVEE would run in software here)")
    work = tempfile.mkdtemp(prefix="anim_")
    wav = os.path.join(work, "voice.wav")
    t_start = t = time.time()
    timings = tts.voiceover([b["say"] for b in spec["beats"]], wav, voice=voice)
    t_voice = time.time() - t
    log(f"[animator] voiceover {timings[-1][1]:.1f}s of narration in {t_voice:.0f}s")
    silent = os.path.join(work, "video.mp4")
    t = time.time()
    out = run_blender({"spec": spec, "timings": timings, "out": silent, "engine": engine, "res": list(res),
                       "fps": fps, "samples": samples}, log=log)
    t_render = time.time() - t
    os.makedirs(os.path.dirname(os.path.abspath(out_mp4)) or ".", exist_ok=True)
    t = time.time()
    cmd = [ffmpeg_exe(), "-y", "-loglevel", "error", "-i", silent, "-i", wav, "-map", "0:v:0", "-map", "1:a:0",
           "-c:v", "copy", "-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart", "-shortest", out_mp4]
    subprocess.run(cmd, check=True)
    t_mux = time.time() - t
    if not keep:
        shutil.rmtree(work, ignore_errors=True)
    dur = timings[-1][1] + 0.9
    m = machine_info()
    dev = ""
    for line in out.splitlines():
        if line.startswith("ANIMATOR_DEVICE"):
            dev = line.split(" ", 1)[1].strip()
    total = time.time() - t_start
    gc = costs.gpu_cost(m["gpu"], total, m["host"])
    stats = {**m, "engine": engine, "device": dev, "res": f"{res[0]}x{res[1]}", "fps": fps,
             "frames": 1 + int(round(dur * fps)), "clip_s": round(dur, 2), "t_voice": round(t_voice, 1),
             "t_render": round(t_render, 1), "t_mux": round(t_mux, 1), "t_total": round(total, 1),
             "s_per_frame": round(t_render / max(1, 1 + int(round(dur * fps))), 3),
             "gpu_cu": gc["cu"], "gpu_usd": gc["usd"], "cu_per_hour": gc["rate_cu_h"]}
    log(f"[animator] {stats['clip_s']}s clip in {stats['t_total']:.0f}s on {m['gpu']} ({m['host']}, {engine})"
        + (f" · {gc['cu']:.4f} CU ≈ ${gc['usd']:.4f}" if gc["cu"] else ""))
    return {"out": out_mp4, "seconds": round(dur, 1), "timings": timings, "engine": engine, "stats": stats}


def dry_run(spec: dict, log=print) -> bool:
    """Build the scene in Blender without rendering: catches anything the validator cannot."""
    from animator.tts import estimate_timings
    spec = normalize(spec)
    run_blender({"spec": spec, "timings": estimate_timings([b["say"] for b in spec["beats"]]),
                 "out": os.devnull, "dry": True}, log=log, timeout=180)
    return True


def preview_still(spec: dict, out_png: str, at: Optional[float] = None, res=(640, 360), log=print):
    from animator.tts import estimate_timings
    spec = normalize(spec)
    tm = estimate_timings([b["say"] for b in spec["beats"]])
    run_blender({"spec": spec, "timings": tm, "out": out_png, "still": at if at is not None else tm[-1][0] + 1.5,
                 "res": list(res), "engine": "EEVEE"}, log=log, timeout=300)


def make_clip(question: str, out_mp4: str, subject: str = "", topic: str = "", answer: Optional[str] = None,
              engine: str = "EEVEE", res=(1280, 720), voice: Optional[str] = None, log=print, **llm) -> dict:
    w = write_spec(question, subject, topic, answer=answer, log=log, **llm)
    if not w["spec"]:
        raise RuntimeError("The model could not write a valid scene: " + "; ".join(w["errors"][:5]))
    info = render(w["spec"], out_mp4, engine=engine, res=res, voice=voice, log=log)
    info["spec"] = w["spec"]
    info["stats"]["llm"] = w.get("usage") or {}
    info["stats"]["t_spec"] = (w.get("usage") or {}).get("seconds", 0)
    return info


def cache_key(question: str) -> str:
    return hashlib.sha256(" ".join(question.split()).encode()).hexdigest()[:20]


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m animator", description="JEE question -> 15-20 s narrated 3D explainer")
    ap.add_argument("question", nargs="?", help="question text (or use --spec / --file)")
    ap.add_argument("--file", help="read the question from a text file")
    ap.add_argument("--spec", help="render this SceneSpec JSON instead of asking the model")
    ap.add_argument("--subject", default="")
    ap.add_argument("--answer", help="reference answer: the clip is rejected if it gives this away")
    ap.add_argument("-o", "--out", default="explainer.mp4")
    ap.add_argument("--engine", default=os.getenv("ANIMATOR_ENGINE", "EEVEE"), choices=["EEVEE", "WORKBENCH", "CYCLES"])
    ap.add_argument("--res", default="1280x720")
    ap.add_argument("--voice", default=None, help="Kokoro voice: hf_alpha (default), hf_beta, hm_omega, hm_psi, bf_emma ...")
    ap.add_argument("--model", default=None)
    ap.add_argument("--url", default=None)
    ap.add_argument("--long-prompt", action="store_true", help="give the model the full catalogue (base models)")
    ap.add_argument("--save-spec", help="also write the SceneSpec here")
    ap.add_argument("--still", action="store_true", help="only render a preview PNG (fast)")
    a = ap.parse_args(argv)
    res = tuple(int(x) for x in a.res.lower().split("x"))
    if a.spec:
        spec = json.load(open(a.spec, encoding="utf-8"))
        spec.pop("question", None)
        errs = validate(spec, a.answer)
        if errs:
            print("SceneSpec problems:\n- " + "\n- ".join(errs))
            return 2
    else:
        q = open(a.file, encoding="utf-8").read() if a.file else a.question
        if not q:
            ap.error("give a question, --file or --spec")
        w = write_spec(q, a.subject, answer=a.answer, model=a.model, url=a.url,
                       short_prompt=False if a.long_prompt else None)
        if not w["spec"]:
            print("Could not get a valid scene:\n- " + "\n- ".join(w["errors"]))
            return 2
        spec = w["spec"]
    if a.save_spec:
        json.dump(spec, open(a.save_spec, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    if a.still:
        preview_still(spec, os.path.splitext(a.out)[0] + ".png")
        return 0
    info = render(spec, a.out, engine=a.engine, res=res, voice=a.voice)
    print(json.dumps({k: v for k, v in info.items() if k != "timings"}))
    return 0
