# Benchmark results – 17 Dec 2026

24 handwriting-style pages (10 problems × variants), **hard** rendering (blur, uneven light, tilt, low contrast).
Gold answers re-derived with sympy (`python -m eval.verify_cases`). Synthetic pages are a proxy for real phone photos.

| Setup (all stages) | Verdict accuracy | Correct work marked wrong | Wrong work passed as correct | Error line found | Avg time |
|---|---|---|---|---|---|
| **gpt-5.4-mini** (default) | **23/24** | **0/12** | **0/11** | 9/11 | 6.2 s |
| gpt-5.5 reasoning + gpt-5.4 vision | 20/24 → **24/24** after the verdict-policy fix below | 0/12 | 0/11 | **10/11** | 14 s |
| gpt-4.1 + gpt-4o (old default) | 20/24 | **2/12** | 0/11 | 10/11 | 5.2 s |
| Groq free tier (gpt-oss-120b, qwen3.8 vision) | not measurable: 10 requests/min, 8k tokens/min limit → most gradings hit 429 | | | | |

Notes
* gpt-5.5's 4 "mismatches" were all *right diagnoses* labelled "partially correct" for a wrong final answer. JEE gives
  no marks for a wrong final answer, so the verdict rule now says **incorrect** and adds a "right method · one slip" tag.
* gpt-5.4-mini's one miss was an `uncertain` (its two solvers disagreed on a multi-part item → it refused to penalise,
  by design); one correct page got a minor (non-fatal) flag.
* gpt-4.1 marked two correct solutions wrong – the failure students hate most – which is why it is no longer the default.
* The question-generation comparison could not be completed: the OpenAI account ran out of credits mid-run.
  Re-run: `LLM_REASONING=openai:gpt-5.5 python -m eval.gen_eval --gen openai:gpt-5.5,openai:gpt-5.4-mini`.
