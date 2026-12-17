# Fine-tuning a local model for JEEQGen (cutting the OpenAI bill to ~zero)

The goal: run JEEQGen on a model **you host**, so there is no per-question API cost. This folder builds the
training data; the training itself runs on a free cloud GPU (Kaggle/Colab) because it needs a GPU.

## The honest constraints (read first)

- **LM Studio runs models; it does not train them.** You fine-tune elsewhere (Kaggle/Colab GPU), get a model
  file, then load it into LM Studio and point JEEQGen at it (`LLM_PROVIDER=lmstudio`).
- **Model size vs. free GPU.** Free Kaggle gives 2×T4 (≈30 GB) ~30 h/week; free Colab gives one T4 (16 GB).
  With 4-bit QLoRA that comfortably fine-tunes a **7B** model, tightly up to ~14B. A **32–40B model cannot be
  QLoRA-fine-tuned on a free tier**, and a 40B won't serve at usable speed on a machine with **no dedicated GPU**
  (JEEQGen makes ~60 model calls per question set; on CPU that is many minutes per set).
- **The base model matters more than the fine-tune.** Start from a model already strong at math/physics and
  cleanly instruction-tuned — e.g. **Qwen2.5-Math-7B-Instruct** or **Qwen2.5-7B-Instruct**. An "uncensored"
  roleplay merge is the wrong starting point for exam problem-setting and grading, however large.
- **"Optimum" = a measured target, not an endless loop.** The stop line is the benchmark already in this repo
  (`eval/run_eval.py`, `eval/gen_eval.py`, `eval/audit_eval.py`). Train → score → if below target, add data or
  epochs → repeat. The loop below automates that; it stops when the scores plateau.

## Realistic routes

- **Route A — fully free, for a single centre box:** QLoRA-fine-tune Qwen2.5-Math-7B on Kaggle, export GGUF,
  serve in LM Studio **on a PC with even a modest GPU** (a used 12 GB card transforms this). Students use it on
  the local network. Marginal cost: electricity.
- **Route B — near-free, fast, many students:** same fine-tuned 7B, but served on a cheap open-model host
  (Together / DeepInfra / Fireworks / OpenRouter). Marginal cost is roughly **cents per student per day** — a
  7B runs around $0.05–0.20 per million tokens versus gpt-5.4's $5 / $30. Set `LLM_PROVIDER=custom` and
  `CUSTOM_BASE_URL` / `CUSTOM_API_KEY`.

With no dedicated GPU, Route B is the practical one until a GPU is added to the centre's server.

## Step 1 — build the data (here)

```bash
python -m finetune.build_dataset --dry                 # offline smoke test
python -m finetune.build_dataset --n 500 --out finetune/data/jee.jsonl
```
Every example is a question the two-solver + auditor pipeline **verified**, plus its reference solution — so the
student model learns from checked, non-contradictory problems. Use a cheap/open teacher for this generation
(set `LLM_GENERATOR`/`LLM_AUDITOR` to a `custom:`/`local:` model) to avoid a large OpenAI bill up front.
Textbook grounding stays as **local retrieval** (RAG) over material you have the right to use — never baked into
the weights.

## Step 2 — fine-tune on a free GPU (Kaggle/Colab)

Use **Unsloth** (fastest, fits free T4). Sketch of the notebook cell:

```python
from unsloth import FastLanguageModel
model, tok = FastLanguageModel.from_pretrained("unsloth/Qwen2.5-Math-7B-Instruct-bnb-4bit",
                                               max_seq_length=4096, load_in_4bit=True)
model = FastLanguageModel.get_peft_model(model, r=16, lora_alpha=16,
          target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"])
# load finetune/data/jee.jsonl (chat format), format with the model's chat template, then SFTTrainer(...).train()
model.save_pretrained_gguf("jeeqgen-qwen7b", tok, quantization_method="q4_k_m")
```
Download the GGUF, drop it in LM Studio's models folder, start the server.

## Step 3 — point JEEQGen at it and measure

```bash
LLM_PROVIDER=lmstudio LOCAL_MODEL="jeeqgen-qwen7b" python -m eval.run_eval      # grading accuracy
LLM_PROVIDER=lmstudio LOCAL_MODEL="jeeqgen-qwen7b" python -m eval.gen_eval --gen local:jeeqgen-qwen7b   # question quality
```
If the local scores are near the gpt-5.4 baseline in `eval/RESULTS.md`, switch JEEQGen to it and the bill ends.
If a stage lags (usually grading on messy handwriting, or hard JEE-Advanced setting), keep that one stage on a
cheap hosted model and run everything else locally — Maruti → Settings → AI models lets you mix per role.
