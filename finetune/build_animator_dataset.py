"""
Build the fine-tuning set: (JEE question -> valid SceneSpec) pairs written by a strong "teacher" model and
kept only if they pass every check.

    python -m finetune.build_animator_dataset --n 1500 --out finetune/data            # teacher = OpenAI gpt-5.4
    python -m finetune.build_animator_dataset --n 300 --teacher groq:openai/gpt-oss-120b
    python -m finetune.build_animator_dataset --from-jeeqgen path/to/jeeqgen.db --n 400  # reuse real JEEQGen questions
    python -m finetune.build_animator_dataset --dry-blender                            # also build each scene in Blender

Questions come from three places, mixed:
  1. JEEQGen's own verified questions (reference_solutions table), with their answers for the leak check
  2. fresh JEE-style questions the teacher writes for every chapter of the syllabus (diverse scenarios)
  3. the hand-made examples in animator/examples (always in the training set)
Checks per pair: valid JSON, SceneSpec validator (geometry fields, ids, 15-20 s narration, last beat asks,
no answer leak), optional Blender dry build, near-duplicate filter. Output: chat-format JSONL with the SHORT
system prompt, so the fine-tuned model doesn't need the catalogue at run time.
Resumable: rerun the same command and it continues.
"""
import argparse
import concurrent.futures as cf
import hashlib
import json
import os
import random
import re
import sqlite3
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
try:
    from dotenv import load_dotenv
    load_dotenv()                                                  # same .env JEEQGen uses (API keys)
except ImportError:
    pass
from animator import prompt as P                                   # noqa: E402
from animator.spec import best_view, extract_json, fix_pivot_swing, normalize, validate   # noqa: E402

SYLLABUS = {
    "physics": ["Kinematics", "Newton's laws & friction", "Work, energy & power", "Rotational motion", "Gravitation",
                "SHM & oscillations", "Waves & sound", "Fluid mechanics", "Thermodynamics", "Kinetic theory",
                "Electrostatics", "Current electricity", "Magnetism & EMI", "AC circuits", "Ray & wave optics",
                "Modern physics"],
    "maths": ["Differentiation & applications", "Definite integration", "Vectors & 3D geometry", "Conic sections",
              "Straight lines & circles", "Trigonometry", "Complex numbers", "Probability", "Differential equations"],
    "chemistry": ["Atomic structure", "Chemical bonding", "GOC & isomerism", "Reaction mechanisms", "Stereochemistry",
                  "Coordination compounds", "Chemical kinetics", "Electrochemistry", "Chemical equilibrium",
                  "Solutions", "Hydrocarbons", "Mole concept"],
}
WEIGHTS = {"physics": 0.55, "maths": 0.2, "chemistry": 0.25}     # physics has the most to show in 3D
LEVELS = ["JEE Main", "JEE Advanced", "JEE Advanced"]

# round 2: the set-ups the first model animated worst (it spun, slid or froze what should swing, roll or oscillate)
MOTION = [
    "rod pivoted at one end released from horizontal", "rod hinged at one end falling from vertical", "simple pendulum released from an angle",
    "physical pendulum (disc or ring on a pivot)", "door or plank rotating about a hinge", "conical pendulum",
    "Atwood machine with two masses over a pulley", "block on a table pulled by a hanging mass over a pulley",
    "block on an incline connected over a pulley to a hanging mass", "cylinder or sphere rolling without slipping down an incline",
    "disc rolling on a floor", "yo-yo or spool unwinding", "mass on a horizontal spring oscillating", "mass hanging on a vertical spring",
    "two blocks connected by a spring", "block sliding on a rough incline", "projectile from a height", "projectile up an incline",
    "ball in a vertical circle on a string", "car on a banked curve", "bead on a rotating ring", "particle on a rotating turntable",
    "elastic collision of two balls on a line", "ball striking and sticking to a pivoted rod", "bullet into a suspended block",
    "charged particle circling in a magnetic field", "rolling ball hitting a spring", "ladder sliding down a wall",
]
MOTION_HINT = ("Each question must involve visible MOTION of the described kind (something swings, rolls, slides, falls, "
               "oscillates, orbits or collides) with the pivot, pulley, spring or surface stated explicitly. ")

QGEN_SYSTEM = (
    "You write original JEE {level} {subject} questions on the topic '{topic}' whose situation can be SHOWN in a "
    "short 3D animation: objects, positions, motion, fields, rays, molecules, graphs or 3D geometry. Vary the set-ups "
    "(avoid the most common textbook figure), give concrete numbers or symbols, and ask for 1-2 unknowns. "
    'Return JSON {{"questions": [{{"question": "...", "answer": "short final answer"}}, ...]}} with {k} questions.'
)


def teacher_client(spec: str):
    """'openai:gpt-5.4' | 'groq:openai/gpt-oss-120b' | 'url=http://..;model=..;key=..'"""
    from openai import OpenAI
    if spec.startswith("groq:"):
        return OpenAI(base_url="https://api.groq.com/openai/v1", api_key=os.environ["GROQ_API_KEY"]), spec[5:]
    if spec.startswith("openai:"):
        return OpenAI(api_key=os.environ["OPENAI_API_KEY"]), spec[7:]
    kv = dict(p.split("=", 1) for p in spec.split(";"))
    return OpenAI(base_url=kv["url"], api_key=kv.get("key", "x")), kv["model"]


def call(cli, model, messages, json_mode=True, temperature=0.7):
    kw = {"model": model, "messages": messages}
    if model.startswith(("gpt-5", "o1", "o3", "o4")):
        kw["max_completion_tokens"] = 12000
        kw["reasoning_effort"] = os.getenv("TEACHER_EFFORT", "low")
    else:
        kw["temperature"] = temperature
        kw["max_tokens"] = 3500
    if json_mode == "schema":
        from animator.schema import response_format
        kw["response_format"] = response_format()          # grammar-constrained (vLLM / LM Studio)
    elif json_mode:
        kw["response_format"] = {"type": "json_object"}
    for i in range(4):
        try:
            r = cli.chat.completions.create(**kw)
            return r.choices[0].message.content or "", getattr(r, "usage", None)
        except Exception as exc:                       # rate limits, timeouts
            wait = 5 * (i + 1)
            print(f"  teacher error ({exc.__class__.__name__}); retry in {wait}s", flush=True)
            time.sleep(wait)
    return "", None


def jeeqgen_questions(db_path, limit):
    out = []
    try:
        con = sqlite3.connect(db_path)
        for qtext, ref in con.execute("SELECT question_text, reference_json FROM reference_solutions ORDER BY id DESC LIMIT ?", (limit,)):
            try:
                r = json.loads(ref)
            except Exception:
                r = {}
            parts = r.get("parts") or {}
            ans = next(iter(parts.values())) if len(parts) == 1 else None
            subj = "physics"
            low = qtext.lower()
            if re.search(r"\b(mol|reaction|compound|acid|ion|bond|orbital|isomer|enthalpy|electrode)\b", low):
                subj = "chemistry"
            elif re.search(r"\b(line|plane|parabola|ellipse|integral|vector|matrix|probability|curve)\b", low) and \
                    not re.search(r"\b(charge|mass|force|velocity|current)\b", low):
                subj = "maths"
            out.append({"question": qtext, "answer": ans, "subject": subj, "topic": "", "source": "jeeqgen"})
    except Exception as exc:
        print(f"[dataset] could not read JEEQGen DB: {exc}")
    return out


def fresh_questions(cli, model, n, seed=7, motion=False):
    rng = random.Random(seed)
    jobs = []
    while sum(j[3] for j in jobs) < n:
        if motion:
            jobs.append(("physics", rng.choice(MOTION), rng.choice(LEVELS), 4))
            continue
        subj = rng.choices(list(WEIGHTS), weights=list(WEIGHTS.values()))[0]
        jobs.append((subj, rng.choice(SYLLABUS[subj]), rng.choice(LEVELS), 5))
    out = []

    def one(job):
        subj, topic, level, k = job
        sysmsg = QGEN_SYSTEM.format(level=level, subject=subj, topic=topic, k=k) + (" " + MOTION_HINT if motion else "")
        txt, usage = call(cli, model, [{"role": "system", "content": sysmsg},
                                   {"role": "user", "content": f"Write {k} varied questions."}], temperature=1.0)
        _count(usage)
        d = extract_json(txt) or {}
        return [{"question": q.get("question", ""), "answer": q.get("answer"), "subject": subj, "topic": topic,
                 "source": "motion" if motion else "teacher"} for q in d.get("questions", []) if isinstance(q, dict) and len(q.get("question", "")) > 40]

    with cf.ThreadPoolExecutor(8) as ex:
        for qs in ex.map(one, jobs):
            out += qs
    return out[:n]


def fingerprint(q):
    return hashlib.md5(re.sub(r"\W+", " ", q.lower()).strip()[:220].encode()).hexdigest()


def _shingles(text, k=4):
    # numbers -> '#': the same set-up with different values is a duplicate for teaching the scene format
    w = re.sub(r"[^a-z# ]+", " ", re.sub(r"\d+(\.\d+)?", " # ", text.lower())).split()
    return {" ".join(w[i:i + k]) for i in range(max(1, len(w) - k + 1))}


def dedupe(pairs, thresh=0.7):
    """Drop near-duplicate questions (word 4-gram Jaccard, numbers ignored). Fewer, more varied examples train as well and cost less."""
    kept, sigs = [], []
    for p in pairs:
        sh = _shingles(p.get("question", ""))
        if any(len(sh & o) / max(1, len(sh | o)) > thresh for o in sigs):
            continue
        kept.append(p)
        sigs.append(sh)
    if len(kept) < len(pairs):
        print(f"[dataset] near-duplicate filter dropped {len(pairs) - len(kept)} pairs", flush=True)
    return kept


TOKENS = {"in": 0, "out": 0}
SCENE_JSON_MODE = "schema" if os.getenv("TEACHER_SCHEMA", "0") == "1" else True
_tok_lock = threading.Lock()


def _count(usage):
    if usage is not None:
        with _tok_lock:
            TOKENS["in"] += getattr(usage, "prompt_tokens", 0) or 0
            TOKENS["out"] += getattr(usage, "completion_tokens", 0) or 0


def write_one(cli, model, item, dry_blender=False):
    sys_long = P.system_long(3)
    msgs = [{"role": "system", "content": sys_long},
            {"role": "user", "content": P.user_msg(item["question"], item["subject"], item.get("topic", ""))}]
    for attempt in range(3):
        txt, usage = call(cli, model, msgs, json_mode=SCENE_JSON_MODE, temperature=0.6)
        _count(usage)
        spec = extract_json(txt)
        if isinstance(spec, dict) and isinstance(spec.get("objects"), list):
            fix_pivot_swing(spec, item["question"])       # same repairs the app makes, so the targets match what ships
            spec["view"] = best_view(spec)
        errs = validate(spec, item.get("answer")) if spec else ["output was not valid JSON"]
        if spec and not errs:
            errs = motion_problems(spec, item["question"])
        if not errs and dry_blender:
            try:
                from animator.pipeline import dry_run
                dry_run(spec, log=lambda *a: None)
            except Exception as exc:
                errs = [f"blender build failed: {str(exc)[-300:]}"]
        if not errs:
            spec = normalize(spec)
            return {"ok": True, "spec": spec, "attempts": attempt + 1}
        msgs += [{"role": "assistant", "content": (txt or "")[:6000]}, {"role": "user", "content": P.repair_msg(errs)}]
    return {"ok": False, "errors": errs}


MOVES = ("move", "along", "rotate", "spin", "oscillate", "orbit", "roll", "swing", "fall", "path")
MOTION_WORDS = re.compile(r"\b(swing|swings|rolls?|rolling|slides?|sliding|falls?|falling|oscillat\w*|released|projected|thrown|"
                          r"collid\w*|strikes?|orbit\w*|revolv\w*|rotat\w*|pendulum|unwind\w*)\b", re.I)


def motion_problems(spec, question):
    """A question about something moving must get a scene where something moves."""
    if not MOTION_WORDS.search(question or ""):
        return []
    acts = [a.get("act", "") for b in spec.get("beats") or [] for a in b.get("do") or [] if isinstance(a, dict)]
    if not any(any(m in str(a) for m in MOVES) for a in acts):
        return ["the question describes motion but no beat moves anything: show it with move/along/rotate/oscillate"]
    return []


def to_chat(item, spec):
    compact = {k: spec[k] for k in ("title", "subject", "view", "objects", "beats", "goal") if k in spec}
    return {"messages": [
        {"role": "system", "content": P.SYSTEM_SHORT},
        {"role": "user", "content": P.user_msg(item["question"], item["subject"], item.get("topic", ""))},
        {"role": "assistant", "content": json.dumps(compact, ensure_ascii=False, separators=(",", ":"))},
    ], "meta": {"source": item["source"], "subject": item["subject"], "topic": item.get("topic", "")}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1500, help="target number of good pairs")
    ap.add_argument("--teacher", default=os.getenv("TEACHER", "openai:gpt-5.4"))
    ap.add_argument("--qgen", default=None, help="model for writing questions (default: same as teacher)")
    ap.add_argument("--from-jeeqgen", default=None, help="path to JEEQGen's SQLite DB (data/jeeqgen.db)")
    ap.add_argument("--jeeqgen-max", type=int, default=600)
    ap.add_argument("--out", default="finetune/data")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--dry-blender", action="store_true")
    ap.add_argument("--val", type=float, default=0.06)
    ap.add_argument("--seed-pairs", default=None, help="already-validated pairs.jsonl files (comma list) to start from")
    ap.add_argument("--split-only", action="store_true", help="only rebuild train/val from pairs.jsonl")
    ap.add_argument("--motion", type=int, default=0, help="add this many motion-focused pairs (round 2) on top of the seeds")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    good_path, bad_path, q_path = (os.path.join(a.out, f) for f in ("pairs.jsonl", "rejected.jsonl", "questions.jsonl"))
    cli, model = teacher_client(a.teacher)
    qcli, qmodel = teacher_client(a.qgen) if a.qgen else (cli, model)

    # 1. questions (cached)
    if os.path.exists(q_path):
        questions = [json.loads(l) for l in open(q_path, encoding="utf-8")]
    elif a.motion:
        questions = []                                     # round 2: the old pairs come in as seeds, only motion is new
    else:
        questions = jeeqgen_questions(a.from_jeeqgen, a.jeeqgen_max) if a.from_jeeqgen else []
        need = int(a.n * 1.35) - len(questions)            # ~25% of pairs fail the checks
        if need > 0:
            print(f"[dataset] asking the teacher for {need} fresh questions...", flush=True)
            questions += fresh_questions(qcli, qmodel, need)
        seen, uniq = set(), []
        for q in questions:
            fp = fingerprint(q["question"])
            if fp not in seen:
                seen.add(fp)
                uniq.append(q)
        questions = uniq
        random.Random(3).shuffle(questions)
        with open(q_path, "w", encoding="utf-8") as fh:
            for q in questions:
                fh.write(json.dumps(q, ensure_ascii=False) + "\n")
    mq_path = os.path.join(a.out, "motion_questions.jsonl")
    if a.motion and not os.path.exists(mq_path):
        print(f"[dataset] asking the teacher for {int(a.motion * 1.5)} motion questions...", flush=True)
        have = {fingerprint(q["question"]) for q in questions}
        mq = [q for q in fresh_questions(qcli, qmodel, int(a.motion * 1.5), seed=29, motion=True) if fingerprint(q["question"]) not in have]
        with open(mq_path, "w", encoding="utf-8") as fh:
            for q in mq:
                fh.write(json.dumps(q, ensure_ascii=False) + "\n")
    if a.motion:
        questions = [json.loads(l) for l in open(mq_path, encoding="utf-8")] + questions   # motion first, so they fill the target
    print(f"[dataset] {len(questions)} questions", flush=True)

    # 2. scenes (resumable)
    if a.seed_pairs:
        have = set()
        if os.path.exists(good_path):
            have = {json.loads(l)["fp"] for l in open(good_path, encoding="utf-8") if l.strip()}
        added = 0
        with open(good_path, "a", encoding="utf-8") as g:
            for sp in a.seed_pairs.split(","):
                if not os.path.exists(sp):
                    continue
                for l in open(sp, encoding="utf-8"):
                    try:
                        r = json.loads(l)
                        r["fp"] = r.get("fp") or fingerprint(r["question"])
                        fix_pivot_swing(r["spec"], r["question"])    # old pairs get today's repairs and camera rules too
                        r["spec"]["view"] = best_view(r["spec"])
                        if r["fp"] in have or validate(r["spec"], r.get("answer")) or motion_problems(r["spec"], r["question"]):
                            continue
                        have.add(r["fp"])
                        g.write(json.dumps(r, ensure_ascii=False) + "\n")
                        added += 1
                    except Exception:
                        pass
        print(f"[dataset] seeded {added} validated pairs", flush=True)
    done = set()
    for p in (good_path, bad_path):
        if os.path.exists(p):
            for l in open(p, encoding="utf-8"):
                try:
                    done.add(json.loads(l)["fp"])
                except Exception:
                    pass
    n_good = sum(1 for _ in open(good_path, encoding="utf-8")) if os.path.exists(good_path) else 0
    if a.motion:
        seeded = sum(1 for l in open(good_path, encoding="utf-8") if '"source": "motion"' not in l) if n_good else 0
        a.n = seeded + a.motion                             # stop once this many NEW motion pairs are in
        print(f"[dataset] target: {seeded} kept old pairs + {a.motion} motion pairs", flush=True)
    todo = [] if a.split_only else [q for q in questions if fingerprint(q["question"]) not in done]
    lock = threading.Lock()
    t0 = time.time()

    def work(q):
        return q, write_one(cli, model, q, a.dry_blender)

    with cf.ThreadPoolExecutor(a.workers) as ex, open(good_path, "a", encoding="utf-8") as g, open(bad_path, "a", encoding="utf-8") as b:
        futs = [ex.submit(work, q) for q in todo]
        for k, f in enumerate(cf.as_completed(futs), 1):
            q, r = f.result()
            with lock:
                rec = {"fp": fingerprint(q["question"]), **q}
                if r["ok"]:
                    n_good += 1
                    g.write(json.dumps({**rec, "spec": r["spec"], "attempts": r["attempts"]}, ensure_ascii=False) + "\n")
                else:
                    b.write(json.dumps({**rec, "errors": r["errors"]}, ensure_ascii=False) + "\n")
                g.flush(), b.flush()
                if k % 10 == 0:
                    rate = k / (time.time() - t0)
                    print(f"[dataset] {n_good} good / {k} done this run | {rate * 60:.0f}/min", flush=True)
                if n_good >= a.n:
                    for x in futs:
                        x.cancel()
                    break

    # 3. train/val split in chat format (+ the hand-made examples, always in train)
    pairs = dedupe([json.loads(l) for l in open(good_path, encoding="utf-8")])
    random.Random(11).shuffle(pairs)
    n_val = min(max(20, int(len(pairs) * a.val)), max(1, len(pairs) // 5))
    val, train = pairs[:n_val], pairs[n_val:]
    ex_dir = os.path.join(os.path.dirname(P.__file__), "examples")
    for name in sorted(os.listdir(ex_dir)):
        d = json.load(open(os.path.join(ex_dir, name), encoding="utf-8"))
        q = d.pop("question")
        for _ in range(3):
            train.append({"question": q, "subject": d.get("subject", "physics"), "topic": "", "source": "example", "spec": normalize(d)})
    for split, rows in (("train", train), ("val", val)):
        with open(os.path.join(a.out, f"{split}.jsonl"), "w", encoding="utf-8") as fh:
            for p in rows:
                fh.write(json.dumps(to_chat(p, p["spec"]), ensure_ascii=False) + "\n")
    by = {}
    for p in train:
        by[p["subject"]] = by.get(p["subject"], 0) + 1
    print(f"[dataset] train {len(train)} ({by}) | val {len(val)} -> {a.out}/train.jsonl, val.jsonl")
    n_bad = sum(1 for _ in open(bad_path, encoding="utf-8")) if os.path.exists(bad_path) else 0
    with open(os.path.join(a.out, "tokens_last_run.json"), "w") as fh:
        json.dump({"teacher": model, **TOKENS, "train": len(train), "val": len(val)}, fh)
    print(f"[dataset] kept {len(pairs)} of {len(pairs) + n_bad} | scene-writing tokens this run: "
          f"{TOKENS['in']:,} in / {TOKENS['out']:,} out")


if __name__ == "__main__":
    main()
