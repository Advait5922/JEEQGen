"""
LLM provider initialisation + a single hardened ``chat()`` entry point.

Provider precedence:
  1. LLM_PROVIDER env var ("openai" | "groq" | "gemini"), if set and its key exists.
  2. Otherwise OpenAI if OPENAI_API_KEY, else Gemini if GEMINI_API_KEY,
     else Groq if GROQ_API_KEY.

Role-based model routing (override any via env / .env):
  LLM_REASONING — heavy reasoning / math / grading agents
  LLM_FAST      — mechanical text tasks (LaTeX formatting)
  LLM_VISION    — handwritten-solution image reading (must be vision-capable)

Every agent should call ``chat()`` instead of ``openai_client.chat.completions``
directly: it adds retries with back-off, provider-correct JSON mode, o-series /
gpt-5 temperature handling, lenient JSON parsing and a daily call budget so a
public deployment cannot silently burn through an API quota.
"""

import contextvars
import json
import os
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

from openai import OpenAI
from dotenv import load_dotenv

# Reduce PyTorch / sentence-transformers memory footprint BEFORE torch import.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("TRANSFORMERS_NO_ADVISORY_WARNINGS", "1")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

load_dotenv()

GROQ_API_KEY   = os.getenv("GROQ_API_KEY")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")

_LLM_TIMEOUT     = float(os.getenv("LLM_TIMEOUT", "90"))
_LLM_MAX_RETRIES = int(os.getenv("LLM_MAX_RETRIES", "2"))

# A local OpenAI-compatible server (LM Studio, llama.cpp, Ollama, vLLM) needs no key - just a reachable URL.
# Point JEEQGEN at it with LLM_PROVIDER=lmstudio (or local) and LMSTUDIO_BASE_URL=http://<host>:1234/v1.
LMSTUDIO_BASE_URL = os.getenv("LMSTUDIO_BASE_URL") or os.getenv("LOCAL_BASE_URL") or "http://localhost:1234/v1"
# Any OpenAI-compatible host (DeepInfra, Together, OpenRouter, Fireworks, your own vLLM/TGI).
CUSTOM_BASE_URL = os.getenv("CUSTOM_BASE_URL", "").strip()
CUSTOM_API_KEY = os.getenv("CUSTOM_API_KEY", "").strip()

_override = (os.getenv("LLM_PROVIDER", "").strip().lower() or None)
if _override == "local":
    _override = "lmstudio"
if _override in {"deepinfra", "together", "openrouter", "fireworks", "nebius", "hosted"}:
    _override = "custom"              # friendly aliases for a hosted open-model endpoint
_have = {"openai": bool(OPENAI_API_KEY), "gemini": bool(GEMINI_API_KEY), "groq": bool(GROQ_API_KEY),
         "lmstudio": True, "custom": bool(CUSTOM_BASE_URL)}

if _override in _have and _have[_override]:
    _use = _override
elif _have["openai"]:
    _use = "openai"
elif _have["gemini"]:
    _use = "gemini"
elif _have["groq"]:
    _use = "groq"
elif os.getenv("JEEQGEN_ALLOW_NO_KEY", "").strip() in {"1", "true", "yes"}:
    _use = "openai"          # offline tests / eval harness with a fake client
else:
    raise RuntimeError(
        "Set OPENAI_API_KEY, GEMINI_API_KEY or GROQ_API_KEY in your environment or .env file."
    )

if _use == "custom":
    openai_client = OpenAI(
        api_key=CUSTOM_API_KEY or "x", base_url=CUSTOM_BASE_URL,
        timeout=float(os.getenv("LLM_TIMEOUT", "180")), max_retries=_LLM_MAX_RETRIES,
    )
    # Defaults target DeepInfra (cheap, OpenAI-compatible); override any via env. Vision model MUST be
    # vision-capable (handwriting grading), e.g. Qwen/Qwen2.5-VL-32B-Instruct.
    LLM_REASONING = os.getenv("LLM_REASONING", "Qwen/Qwen2.5-72B-Instruct")
    LLM_FAST      = os.getenv("LLM_FAST",      LLM_REASONING)
    LLM_VISION    = os.getenv("LLM_VISION",    "Qwen/Qwen2.5-VL-32B-Instruct")
elif _use == "lmstudio":
    openai_client = OpenAI(
        api_key=os.getenv("LMSTUDIO_API_KEY", "lm-studio"), base_url=LMSTUDIO_BASE_URL,
        timeout=float(os.getenv("LLM_TIMEOUT", "600")), max_retries=_LLM_MAX_RETRIES,   # local models are slower
    )
    # These are placeholders; set the exact model ids your LM Studio server reports (GET /v1/models),
    # e.g. LLM_REASONING="qwen2.5-math-7b-instruct". One model for every role is fine to start.
    _lm = os.getenv("LOCAL_MODEL", "local-model")
    LLM_REASONING = os.getenv("LLM_REASONING", _lm)
    LLM_FAST      = os.getenv("LLM_FAST",      _lm)
    LLM_VISION    = os.getenv("LLM_VISION",    os.getenv("LOCAL_VISION_MODEL", _lm))
elif _use == "groq":
    openai_client = OpenAI(
        api_key=GROQ_API_KEY, base_url=os.getenv("GROQ_BASE_URL", "https://api.groq.com/openai/v1"),
        timeout=_LLM_TIMEOUT, max_retries=_LLM_MAX_RETRIES,
    )
    LLM_REASONING = os.getenv("LLM_REASONING", "openai/gpt-oss-120b")
    LLM_FAST      = os.getenv("LLM_FAST",      "openai/gpt-oss-20b")
    LLM_VISION    = os.getenv("LLM_VISION",    "meta-llama/llama-4-scout-17b-16e-instruct")
elif _use == "gemini":
    openai_client = OpenAI(
        api_key=GEMINI_API_KEY,
        base_url=os.getenv("GEMINI_BASE_URL", "https://generativelanguage.googleapis.com/v1beta/openai/"),
        timeout=_LLM_TIMEOUT, max_retries=_LLM_MAX_RETRIES,
    )
    LLM_REASONING = os.getenv("LLM_REASONING", "gemini-2.5-flash")
    LLM_FAST      = os.getenv("LLM_FAST",      "gemini-2.5-flash")
    LLM_VISION    = os.getenv("LLM_VISION",    "gemini-2.5-flash")
else:
    openai_client = OpenAI(
        api_key=OPENAI_API_KEY or "offline", timeout=_LLM_TIMEOUT, max_retries=_LLM_MAX_RETRIES,
    )
    # Benchmarked 2026-12-17 (eval/RESULTS.md): gpt-5.4-mini end-to-end = 23/24 verdicts, 0 false errors,
    # 0 misses, ~6 s per grading; gpt-4.1/4o marked 2/12 correct solutions wrong.
    LLM_REASONING = os.getenv("LLM_REASONING", "gpt-5.4-mini")
    LLM_FAST      = os.getenv("LLM_FAST",      "gpt-5.4-mini")
    LLM_VISION    = os.getenv("LLM_VISION",    "gpt-5.4-mini")
LLM_PROVIDER = _use
# Question writing and question auditing can use a stronger model than grading (see eval/RESULTS.md).
# Writer (eval/gen_eval.py, first-pass pass rate under the strict auditor): gpt-5.4-mini 0-1/9, gpt-5.4 1-3/9,
# gpt-5.5 0-4/9 at ~5x gpt-5.4's cost. gpt-5.4 is the default; switch live in Maruti -> Settings -> AI models.
# On the cheap "custom" (DeepInfra) provider the reasoning default (Qwen2.5-72B) writes weak,
# easy questions. Question WRITING and AUDITING are low-frequency and quality-critical, so there
# they default to DeepSeek-V3 (JSON-capable, ~GPT-4-class, still ~$0.32/$0.89 per 1M) — grading
# and vision stay on the cheaper LLM_REASONING/LLM_VISION. Override live in Maruti -> AI models.
_STRONG_WRITER = "deepseek-ai/DeepSeek-V3" if LLM_PROVIDER == "custom" else LLM_REASONING
LLM_GENERATOR = os.getenv("LLM_GENERATOR", "").strip() or ("gpt-5.4" if LLM_PROVIDER == "openai" else _STRONG_WRITER)
# Auditor (contradiction / impossible-data check, eval/audit_eval.py): gpt-5.4 caught 5/5 broken live questions with
# 0/5 false alarms at ~$0.009 per question (gpt-5.5: same accuracy, 5x the price; gpt-5.4-mini: 4-5/5).
LLM_AUDITOR = os.getenv("LLM_AUDITOR", "").strip() or ("gpt-5.4" if LLM_PROVIDER == "openai" else _STRONG_WRITER)

MODEL_ROUTER: dict = {}       # live overrides set from Maruti: {"generator": "gpt-5.5", "auditor": "gpt-5.4"}


def role_model(role: str) -> str:
    """Model for a pipeline role, honouring the owner's live choice in Maruti."""
    default = {"generator": LLM_GENERATOR, "auditor": LLM_AUDITOR, "reasoning": LLM_REASONING,
               "fast": LLM_FAST, "vision": LLM_VISION}[role]
    return (MODEL_ROUTER.get(role) or "").strip() or default

# ── Mixed providers: any model name may be written "provider:model", e.g.
#    LLM_VISION=openai:gpt-5.4   LLM_REASONING=groq:openai/gpt-oss-120b
# Any model name may be written "provider:model". Besides the hosted providers, "local" points at an
# LM Studio / Ollama / llama.cpp OpenAI-compatible server, and "custom" at any OpenAI-compatible endpoint
# (a cheap host like OpenRouter/Together/DeepInfra/Fireworks, or your own fine-tuned model behind vLLM/TGI).
_BASES = {"openai": None, "groq": os.getenv("GROQ_BASE_URL", "https://api.groq.com/openai/v1"),
          "gemini": os.getenv("GEMINI_BASE_URL", "https://generativelanguage.googleapis.com/v1beta/openai/"),
          "local": LMSTUDIO_BASE_URL, "lmstudio": LMSTUDIO_BASE_URL,
          "custom": CUSTOM_BASE_URL, "deepinfra": CUSTOM_BASE_URL or "https://api.deepinfra.com/v1/openai"}
_KEYS = {"openai": OPENAI_API_KEY, "groq": GROQ_API_KEY, "gemini": GEMINI_API_KEY,
         "local": os.getenv("LMSTUDIO_API_KEY", "lm-studio"),       # LM Studio ignores the key, but the client needs one
         "lmstudio": os.getenv("LMSTUDIO_API_KEY", "lm-studio"),
         "custom": CUSTOM_API_KEY or "x", "deepinfra": CUSTOM_API_KEY or "x"}
_clients = {_use: openai_client}
_clients_lock = threading.Lock()


def _route(model: str):
    """Return (client, provider, bare_model) for a possibly provider-prefixed model name."""
    prov, _, bare = model.partition(":")
    if bare and prov in _BASES:
        with _clients_lock:
            if prov not in _clients:
                if not _KEYS[prov]:
                    raise RuntimeError(f"{prov.upper()}_API_KEY is not set but model {model!r} needs it")
                _clients[prov] = OpenAI(api_key=_KEYS[prov], base_url=_BASES[prov],
                                        timeout=_LLM_TIMEOUT, max_retries=_LLM_MAX_RETRIES)
        return _clients[prov], prov, bare
    return openai_client, _use, model

print(f"[config.llm] provider={LLM_PROVIDER} reasoning={LLM_REASONING}, fast={LLM_FAST}, vision={LLM_VISION}")


# ─────────────────────────────────────────────────────────────────────────────
# Daily call budget (protects a public deployment's API quota)
# ─────────────────────────────────────────────────────────────────────────────

class BudgetExceeded(RuntimeError):
    """Raised when the daily LLM-call budget is used up."""


_DAILY_CAP = int(os.getenv("JEEQGEN_DAILY_CALL_CAP", "0") or 0)   # 0 = unlimited
_budget_lock = threading.Lock()
_budget = {"day": None, "n": 0}
USAGE: dict = {}          # "provider:model" -> [calls, prompt_tokens, completion_tokens] (for cost reports)


def budget_status() -> dict:
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    with _budget_lock:
        if _budget["day"] != today:
            _budget.update(day=today, n=0)
        return {"used": _budget["n"], "cap": _DAILY_CAP, "exhausted": bool(_DAILY_CAP and _budget["n"] >= _DAILY_CAP)}


def _spend_budget():
    if not _DAILY_CAP:
        return
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    with _budget_lock:
        if _budget["day"] != today:
            _budget.update(day=today, n=0)
        if _budget["n"] >= _DAILY_CAP:
            raise BudgetExceeded("Daily AI capacity for this free demo has been reached. Please try again tomorrow.")
        _budget["n"] += 1


# ─────────────────────────────────────────────────────────────────────────────
# Lenient JSON parsing
# ─────────────────────────────────────────────────────────────────────────────

def parse_json_lenient(raw: str):
    """Parse model output as JSON: strips code fences, extracts the outermost
    object/array, removes trailing commas. Raises ValueError if hopeless."""
    if raw is None:
        raise ValueError("empty response")
    txt = raw.strip()
    txt = re.sub(r"^```(?:json)?\s*", "", txt, flags=re.IGNORECASE)
    txt = re.sub(r"\s*```\s*$", "", txt).strip()
    try:
        return json.loads(txt)
    except Exception:
        pass
    m = re.search(r"\{.*\}", txt, re.DOTALL)
    if m:
        cand = m.group(0)
        for attempt in (cand, re.sub(r",\s*([}\]])", r"\1", cand)):
            try:
                return json.loads(attempt)
            except Exception:
                continue
    raise ValueError(f"could not parse JSON from model output: {txt[:200]!r}")


_NO_TEMPERATURE = re.compile(r"^(o1|o3|o4|gpt-5)", re.IGNORECASE)


# ─────────────────────────────────────────────────────────────────────────────
# Usage metering hooks (filled in by web.metering; harmless no-ops otherwise)
# ─────────────────────────────────────────────────────────────────────────────

USAGE_CTX: contextvars.ContextVar = contextvars.ContextVar("jeeqgen_usage_ctx", default={})
USAGE_HOOKS: list = []        # fn(event: dict) called after every model call, success or failure
LIMIT_GUARDS: list = []       # fn(ctx: dict) -> None, raises BudgetExceeded to block a call

_STAGE_NAMES = {
    "transcribe_images": "Read handwriting", "judge_transcript": "Compare steps", "_verify_one": "Double-check error",
    "_solve_once": "Answer key solve", "_semantic_same": "Answer key agreement", "consistency_audit": "Question audit", "generate_question_workflow": "Question workflow", "_rubric": "Question QC",
    "question_generator": "Write questions", "validator": "Polish questions", "latex_renderer": "LaTeX format",
    "scorer": "Repair question", "solve_question": "Worked solution", "check_typed_answer": "Typed-answer check",
}


def _caller_stage() -> str:
    """Name the pipeline stage from the function that called chat() (no call-site changes needed)."""
    f = sys._getframe(2)
    for _ in range(4):
        if f is None:
            break
        fn, mod = f.f_code.co_name, f.f_globals.get("__name__", "").rsplit(".", 1)[-1]
        if fn in _STAGE_NAMES:
            return _STAGE_NAMES[fn]
        if mod in _STAGE_NAMES:
            return _STAGE_NAMES[mod]
        f = f.f_back
    return "Other"


class ContextPool(ThreadPoolExecutor):
    """ThreadPoolExecutor that carries the caller's contextvars (who/what is being metered) into workers."""
    def submit(self, fn, /, *args, **kwargs):
        ctx = contextvars.copy_context()
        return super().submit(ctx.run, fn, *args, **kwargs)


def _emit(ev: dict):
    for h in USAGE_HOOKS:
        try:
            h(ev)
        except Exception as exc:                  # metering must never break a student's request
            print(f"[metering] hook failed: {exc}", flush=True)


def chat(
    messages: list,
    *,
    model: str | None = None,
    temperature: float | None = 0.0,
    json_mode: bool = False,
    max_retries: int = 3,
    **extra,
):
    """
    One hardened chat completion.

    Returns the message text, or - with ``json_mode=True`` - the parsed object.
    Retries on transient errors (rate limits, timeouts, bad JSON) with
    exponential back-off. Raises BudgetExceeded when the daily cap is hit.
    """
    client, prov, model = _route(model or LLM_REASONING)
    if prov in ("local", "custom"):
        extra.setdefault("timeout", float(os.getenv("LOCAL_TIMEOUT", "600")))   # local generation can be slow
    kwargs = {"model": model, "messages": messages, **extra}
    if temperature is not None and not _NO_TEMPERATURE.match(model):
        kwargs["temperature"] = temperature
    if _NO_TEMPERATURE.match(model) and prov == "openai" and "reasoning_effort" not in kwargs:
        eff = os.getenv("LLM_REASONING_EFFORT", "").strip()
        if eff:
            kwargs["reasoning_effort"] = eff
    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}

    ctx = dict(USAGE_CTX.get() or {})
    ctx["stage"] = extra.pop("stage", None) or _caller_stage()
    kwargs.pop("stage", None)
    last: Exception | None = None
    for attempt in range(max_retries):
        _spend_budget()
        for g in LIMIT_GUARDS:
            g(ctx)
        t0 = time.time()
        try:
            resp = client.chat.completions.create(**kwargs)
            u = getattr(resp, "usage", None)
            pt = getattr(u, "prompt_tokens", 0) or 0
            ct = getattr(u, "completion_tokens", 0) or 0
            det = getattr(u, "prompt_tokens_details", None)
            cached = getattr(det, "cached_tokens", 0) or 0
            cdet = getattr(u, "completion_tokens_details", None)
            reasoning = getattr(cdet, "reasoning_tokens", 0) or 0
            with _budget_lock:
                t = USAGE.setdefault(f"{prov}:{model}", [0, 0, 0])
                t[0] += 1; t[1] += pt; t[2] += ct
            _emit({**ctx, "provider": prov, "model": model, "prompt_tokens": pt, "cached_tokens": cached,
                   "completion_tokens": ct, "reasoning_tokens": reasoning, "ok": True, "error": "",
                   "latency_ms": int((time.time() - t0) * 1000), "attempt": attempt + 1})
            text = (resp.choices[0].message.content or "").strip()
            if json_mode:
                return parse_json_lenient(text)
            return text
        except BudgetExceeded:
            raise
        except Exception as exc:          # network / 429 / bad JSON
            last = exc
            msg = str(exc).lower()
            if not isinstance(exc, ValueError):           # ValueError = our JSON parse; the call itself was metered
                _emit({**ctx, "provider": prov, "model": model, "prompt_tokens": 0, "cached_tokens": 0,
                       "completion_tokens": 0, "reasoning_tokens": 0, "ok": False, "error": str(exc)[:300],
                       "latency_ms": int((time.time() - t0) * 1000), "attempt": attempt + 1})
            if "insufficient_quota" in msg or "no credits remaining" in msg or "exceeded your current quota" in msg:
                break                                     # retrying cannot help: the account is out of credit
            # Local/cheap endpoints often reject response_format with a 400 whose body we don't always see.
            if "response_format" in kwargs and ("response_format" in msg or "400" in msg or "unsupported" in msg
                                                 or exc.__class__.__name__ == "BadRequestError"):
                kwargs.pop("response_format", None)      # retry once in plain mode, then parse leniently
                continue
            if "invalid_api_key" in msg or "incorrect api key" in msg or "401" in msg[:40]:
                break
            time.sleep(min(2 ** attempt, 6))
    lm = str(last).lower() if last else ""
    if "insufficient_quota" in lm or "no credits remaining" in lm or "exceeded your current quota" in lm:
        raise BudgetExceeded("JEEQGen's AI is taking a short break (the owner's AI credit ran out). "
                             "Nothing you did is lost - please try again a little later.")
    raise last if last else RuntimeError("chat failed")
