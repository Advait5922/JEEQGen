---
title: JEEQGen
emoji: 🧠
colorFrom: indigo
colorTo: blue
sdk: docker
app_port: 7860
pinned: false
---

# 🧠 JEEQGen

Personalised JEE (Main / Advanced) practice: it **generates verified questions**, **reads a photo of your handwritten working**, tells you **which line is actually wrong and why**, and **keeps a learning profile** that steers your next set.

## What makes the feedback trustworthy

| Problem in a naïve "ask the LLM" grader | What JEEQGen does instead |
|---|---|
| One model solves the question once and is trusted blindly | Two independent solvers + an adjudicator; confidence is **high / medium / low**. Low confidence ⇒ verdict `uncertain` – no penalty, nothing written to your profile |
| Vision model reads *and* judges in one shot (hallucinated "errors") | **Transcribe → judge**: the handwriting is transcribed first (it solves nothing); a separate text-only judge compares it with the reference |
| Any accusation is believed | Every alleged error must **quote your transcript** and survive an **independent re-derivation**; anything else is dropped |
| LLM decides "correct" | Verdict is computed **in code** from part-by-part answer comparison, with a **sympy equivalence check** (`2/3` = `0.666…` = `\frac{2}{3}`). A wrong final answer can never be promoted to correct |
| Questions scored by their own author (self-score 8.5) | Each question is **solved twice and rubric-checked** (unique answer? missing data? right syllabus level? answer type?). Failures are regenerated with the concrete reason; what you see carries a ✓ Verified badge |
| Profile fragments ("sign error", "Sign mistake", …) | Labels are canonicalised; topics have a mastery score; a weakness is "resolved" only by a **correct** re-attempt or grounded evidence |

## Features
Guest profiles (no password, resume code), topic chips, 4-level hint ladder, instant typed-answer check, drag-drop / paste / camera upload with page reordering, live progress, editable transcript + re-grade, smart-practice from your weakest topics, mastery bars, two built-in validation surveys.

## Run locally
```bash
pip install -r requirements.txt
cp .env.example .env      # add OPENAI_API_KEY (recommended, see eval/RESULTS.md) - Groq/Gemini also supported
python run.py             # http://127.0.0.1:5051
```

## Tests
```bash
pip install -r requirements-dev.txt
python -m pytest tests -q          # grading logic, profile logic and full app flow (scripted model, no key needed)
python -m eval.verify_cases        # re-derives the benchmark's gold answers with sympy
```
These prove the *logic* (e.g. a wrong answer is never marked correct, an invented error is dropped). They do **not** measure how accurate a real model is – that is what the benchmark is for:

```bash
python -m eval.run_eval --dry      # inspect the 24 handwriting-style test images
python -m eval.run_eval            # needs your API key; prints verdict accuracy, false-error rate, miss rate, localisation
```
The benchmark pages are synthetic (rendered handwriting-like text), a proxy. For a real number add 20–30 photos of real student work.

## Deploy free
**Hugging Face Spaces (free tier = Gradio SDK on ZeroGPU):** create a *Gradio* Space and add this 3-line `app.py`:
```python
import os, subprocess, sys
subprocess.run("test -d src/.git || git clone --depth 1 -q https://github.com/Advait5922/JEEQGen.git src; git -C src pull -q --ff-only", shell=True)
sys.path.insert(0, os.path.abspath("src")); exec(open("src/hf_space.py").read())
```
The Space pulls the latest code from GitHub on every restart. (Docker Spaces, if your plan has them: create a Space → SDK *Docker* → push this repo → *Settings → Variables and secrets*: add `OPENAI_API_KEY` (secret), `LLM_PROVIDER=openai`, `JEEQGEN_ADMIN_KEY`, `JEEQGEN_DAILY_CALL_CAP`. Public URL: `https://<user>-<space>.hf.space`.)
**Render (free):** New → Blueprint → this repo (`render.yaml`), then set the secrets in the dashboard.

Notes for a public instance
* Free tiers have **ephemeral disks**: profiles reset when the container is rebuilt. For persistence attach a disk and set `JEEQGEN_DATA_DIR`, or use the profile-code export.
* Each handwritten grading makes ~8 model calls (that is the price of double-checking). `JEEQGEN_DAILY_CALL_CAP` stops the quota being drained; per-user rate limits are built in.
* The key is paid usage: keep `JEEQGEN_DAILY_CALL_CAP` low and set a monthly spend limit in your OpenAI billing settings.
* RAG over your own question bank is optional (`requirements-rag.txt`, `CHROMA_DB_PATH`); the public image runs without it (`JEEQGEN_DISABLE_RAG=1`).

## Benchmark results
See [`eval/RESULTS.md`](eval/RESULTS.md): default setup (gpt-5.4-mini) – 23/24 verdicts, 0 correct solutions marked wrong, 0 wrong solutions passed.

## Run it cheap (local / open models)
JEEQGen speaks the OpenAI API, so it also talks to a model you host. Set `LLM_PROVIDER=lmstudio` (LM Studio /
Ollama / vLLM on your own machine) or `LLM_PROVIDER=custom` with a cheap open-model host. See
[`finetune/`](finetune/README.md) to distil JEEQGen's verified pipeline into a small local model and drop the
per-question cost to near zero. Pick the model per role live in Maruti -> Settings -> AI models.

## Maruti – the owner's monitor (`/maruti`)
A private, installable phone app (PWA, "Add to Home screen") that only opens with `JEEQGEN_ADMIN_KEY`.
* **Live:** spend today in $ and ₹, gauges against your caps, every AI call as it happens (feature, pipeline stage, student, model, tokens, cost, latency).
* **Money:** OpenAI credit status (one tiny probe call), tracked remaining balance, 48-hour and 30-day spend, tokens (input / cached / output / reasoning), projected month-end, and the real org-wide bill if you add `OPENAI_ADMIN_KEY` (OpenAI Costs API).
* **Breakdown:** cost by feature, average cost per student action, by stage, model and student; failures.
* **Limits (live, no redeploy):** pause switch, daily / monthly / per-student $ caps, alert threshold. They are checked before every AI call.
* **Settings:** price table, USD→INR rate, CSV export, backup.

OpenAI gives no "remaining credit" number to a normal API key, so Maruti tracks it: type the balance shown on platform.openai.com once and it subtracts every cent JEEQGen spends after that.
**Keep history on a free Space:** add secrets `HF_TOKEN` (a *write* token) and `JEEQGEN_BACKUP_REPO` (e.g. `you/jeeqgen-data`). Both databases (student profiles + usage) are then backed up to that private dataset every 10 minutes and restored on restart.

## Validation surveys
`/survey/aspirants` (JEE students) and `/survey/iitians` (JEE-Advanced qualifiers) – see `SURVEY_PLAN.md`. Responses: `/survey-results?key=$JEEQGEN_ADMIN_KEY&fmt=csv`. Standalone copies for sharing offline live in `surveys/`; rebuild with `python tools/build_surveys.py`.

## Layout
`agents/` grading, equivalence, question verification, generation · `prompts/` · `db/` SQLite + profile logic · `web/` FastAPI app, security, quick-check · `templates/`, `static/` · `eval/` benchmark · `surveys_src/` survey sources · `tests/`
