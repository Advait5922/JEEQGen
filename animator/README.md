# JEEQGen Animator: 15-20 s narrated 3D explainers

The animator turns a JEE question into a short clip. The clip **shows the situation** in the question (the
objects, geometry and motion) and a natural voice **says what has to be found**. It never solves the question.

```
question ──► Qwen3-4B (fine-tuned) ──► SceneSpec JSON ──► validator ──► Kokoro voiceover ──► Blender ──► MP4
                writes the scene         (catalogue of       (rejects bad    (sets the timing)    (EEVEE,
                                          ~40 primitives)     scenes)                          low-poly)
```

**Why a scene script instead of Blender code?** A 4B model writing raw Blender Python breaks often and
renders slowly. Here it only chooses from a fixed catalogue: spheres, inclines, springs, arrows, field
lines, lenses, rays, atoms, bonds, orbitals, planes, curves and so on, with actions such as move, slide
along, rotate, oscillate, grow and pulse. The renderer guarantees the scene is efficient, and the validator
rejects broken scenes before anything renders. That small, fixed output format is also exactly what
fine-tuning teaches well.

## 1. Set up the laptop (once)
```
cd JEEQGen_latest
pip install -r requirements-animator.txt
```
- **Blender 4.2 LTS or newer:** install it from blender.org. It's found automatically in `C:\Program Files\Blender Foundation\`.
  You can also set `ANIMATOR_BLENDER=C:\path\to\blender.exe`.
- The **voice model** (about 350 MB) downloads on first use into `%USERPROFILE%\.cache\jeeqgen-animator`.

Try it without any model:
```
python -m animator --spec animator/examples/ring_axis.json -o ring.mp4
python -m animator --spec animator/examples/incline_block.json --engine WORKBENCH -o quick.mp4   # fast preview
```

## 2. Pick the voice
| Voice | Sound |
|---|---|
| `hf_alpha` (default) | Indian female |
| `hf_beta` | Indian female, softer |
| `hm_omega` | Indian male |
| `hm_psi` | Indian male, deeper |
| `bf_emma` | British female (a fallback if you prefer it) |

Set the voice with `ANIMATOR_VOICE=hm_omega`, or use `--voice` on the command line. Symbols and units are
read the way a teacher says them: "epsilon naught", "metres per second squared", "theta".

## 3. Build the training data (laptop, uses your API key)
```
python -m finetune.build_animator_dataset --n 1500 --from-jeeqgen data/jeeqgen.db
```
- A strong teacher (`openai:gpt-5.4` by default; `--teacher groq:openai/gpt-oss-120b` is cheaper) writes JEE
  questions for every chapter. It mixes in your real JEEQGen questions, then writes a SceneSpec for each one.
- A pair is kept **only if it passes every check**: valid JSON, the SceneSpec validator (fields, ids,
  15-20 s of narration, a last beat that asks what to find, **no answer leak** checked against the answer),
  and a near-duplicate filter. Add `--dry-blender` to also build each scene in Blender.
- **Cost:** roughly 6k input + 3k output tokens per kept pair, so about 9M input + 5M output tokens for 1,500 pairs.
  Your Maruti price table converts that into ₹.
- It can be resumed: run the same command again and it continues where it stopped.
- Output: `finetune/data/train.jsonl` and `val.jsonl`, in chat format with the short system prompt.

## 4. Fine-tune on Colab Pro
```
python -m finetune.make_bundle          # → colab_bundle.zip; put it in Drive: MyDrive/jeeqgen_animator/
```
Open `finetune/JEEQGen_Animator_Finetune.ipynb` in Colab with an L4 or A100 runtime and choose **Run all**.
- It runs LoRA (r=32) on `Qwen3-4B-Instruct-2507`, the same model you have in LM Studio: 2 epochs, loss on the JSON only.
- It then **scores base vs fine-tuned** on held-out questions: the share of valid JSON and the share that
  passes all checks. The scores are saved to `eval.json` in Drive.
- It exports `jeeqgen-animator-qwen3-4b.Q4_K_M.gguf` (about 2.5 GB) to Drive.

## 5. Use the fine-tuned model locally
1. Copy the GGUF to `%USERPROFILE%\.lmstudio\models\jeeqgen\animator\`, load it in LM Studio and start the server.
2. `.env`:
```
ANIMATOR_LLM_URL=http://localhost:1234/v1
ANIMATOR_LLM_MODEL=jeeqgen-animator-qwen3-4b     # the id LM Studio shows
JEEQGEN_ANIMATOR=local                           # shows "▶ Watch the scenario" in JEEQGen
ANIMATOR_ENGINE=EEVEE                            # WORKBENCH = flat-shaded but ~5x faster
```
3. Each question in JEEQGen now has **▶ Watch the scenario**. Clips are cached per question, so every later viewer gets them instantly.
4. On the command line: `python -m animator "A block of mass 2 kg ..." --answer "5.6 m/s" -o clip.mp4`.

Before fine-tuning you can try the plain model with `--long-prompt`. It gets the full catalogue and examples
but fails the checks more often, which is what the fine-tune fixes.

## 6. Render on Colab as well
`finetune/JEEQGen_Animator_Render.ipynb`:
- **Batch:** drop specs (`.json`) or questions (`.txt`) into `MyDrive/jeeqgen_animator/render_in/` and collect the MP4s from `render_out/`.
- **Worker:** it starts `animator.worker` behind a temporary Cloudflare URL. Set `JEEQGEN_ANIMATOR_URL` and
  `JEEQGEN_ANIMATOR_TOKEN` on any JEEQGen server, including the HF Space, which has no Blender. The laptop can run
  the same worker: `set ANIMATOR_WORKER_TOKEN=...` then `python -m uvicorn animator.worker:app --port 8765`.

## Files
| File | What it does |
|---|---|
| `animator/spec.py` | SceneSpec format, catalogue, validator (incl. answer-leak check) |
| `animator/blender_scene.py` | builds and renders the scene inside Blender (EEVEE / Workbench / Cycles) |
| `animator/tts.py` | Kokoro voiceover per beat → timings; fits the clip into 15-20 s |
| `animator/pipeline.py` | question → spec → voice → render → MP4; CLI (`python -m animator`) |
| `animator/prompt.py` | teacher (long) and fine-tuned (short) prompts |
| `animator/examples/*.json` | 5 hand-made scenes (mechanics, electrostatics, optics, SN2, 3D geometry) |
| `animator/worker.py` | remote render worker for Colab or the laptop |
| `web/animate.py` | JEEQGen endpoints + cache; button in `templates/result.html` |
| `finetune/build_animator_dataset.py`, `make_bundle.py`, `*.ipynb` | data, Colab fine-tune, Colab render |
