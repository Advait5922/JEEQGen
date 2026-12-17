"""
Grader benchmark. Needs a real API key (GEMINI_API_KEY / GROQ_API_KEY / OPENAI_API_KEY in .env).

    python -m eval.run_eval              # full run (~30 images)
    python -m eval.run_eval --dry        # just render the images to eval/out/ and look at them
    python -m eval.run_eval --only kin1,int1 --repeat 3

Reports what matters for "does it catch REAL errors without inventing fake ones":
  verdict accuracy, false-error rate (marks a correct solution wrong), miss rate (calls a wrong one correct),
  localisation (did a flagged line quote the genuinely wrong line), hallucinated errors on correct solutions.
Images are synthetic handwriting-style renders: a proxy. Put 20-30 real student photos in eval/real/
(+ eval/real/labels.json) to measure the real thing.
"""
import argparse, json, os, sys, time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dotenv import load_dotenv
load_dotenv()
from eval.cases import CASES, BLANKS
from eval.render import render_page, to_jpeg_bytes

OUT = os.environ.get("JEEQGEN_EVAL_OUT") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")


def jobs(only):
    n = 0
    for c in CASES:
        if only and c["id"] not in only:
            continue
        for v in c["variants"]:
            n += 1
            yield dict(case=c, variant=v, name=f'{c["id"]}-{v["kind"]}', lines=v["lines"], seed=n)
    for b in BLANKS:
        if only and b["id"] not in only:
            continue
        yield dict(case=b, variant=dict(kind="blank", verdict="unreadable", bad_line=None, lines=[]), name=b["id"], lines=[], seed=99, blank=True)


def localised(result, lines, bad_line):
    """True if some flagged step quotes (fuzzily) the genuinely wrong line - or any later line that inherits it."""
    if bad_line is None:
        return None
    from agents.grader import _norm
    from difflib import SequenceMatcher
    target = _norm(lines[bad_line])
    for w in result.get("wrong_steps", []):
        q = _norm(w.get("student_quote", "") or w.get("step", ""))
        if q and (q in target or target in q or SequenceMatcher(None, q, target).ratio() > 0.6):
            return True
    return False


def run_one(j, repeat):
    from agents.grader import analyze_solution_image
    img = render_page(j["lines"], seed=j["seed"], blank=j.get("blank", False))
    os.makedirs(OUT, exist_ok=True)
    img.save(os.path.join(OUT, j["name"] + ".jpg"), quality=85)
    data = to_jpeg_bytes(img)
    case, v = j["case"], j["variant"]
    runs = []
    for _ in range(repeat):
        t0 = time.time()
        try:
            r = analyze_solution_image(case["question"], [(data, "image/jpeg")], case["subject"], case["goal"])
        except Exception as e:
            r = {"verdict": "error", "summary": str(e), "wrong_steps": []}
        runs.append(dict(verdict=r.get("verdict"), secs=round(time.time() - t0, 1),
                         n_wrong=len(r.get("wrong_steps", [])), loc=localised(r, v["lines"], v["bad_line"]),
                         conf=r.get("reference_confidence"), dropped=r.get("unverified_dropped", 0),
                         why=(r.get("summary") or "")[:140]))
    return dict(name=j["name"], kind=v["kind"], expected=v["verdict"], runs=runs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry", action="store_true"); ap.add_argument("--only", default="")
    ap.add_argument("--repeat", type=int, default=1); ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    only = set(filter(None, a.only.split(",")))
    js = list(jobs(only))
    if a.dry:
        os.makedirs(OUT, exist_ok=True)
        for j in js:
            render_page(j["lines"], seed=j["seed"], blank=j.get("blank", False)).save(os.path.join(OUT, j["name"] + ".jpg"), quality=85)
        print(f"rendered {len(js)} images to {OUT}"); return
    with ThreadPoolExecutor(a.workers) as ex:
        rows = list(ex.map(lambda j: run_one(j, a.repeat), js))

    tot = ok = fe = miss = 0
    wrong_total = loc_hit = loc_tot = correct_total = halluc = unc = 0
    by_kind = defaultdict(lambda: [0, 0])
    for r in rows:
        for run in r["runs"]:
            tot += 1
            hit = run["verdict"] == r["expected"]
            ok += hit; by_kind[r["kind"]][0] += hit; by_kind[r["kind"]][1] += 1
            unc += run["verdict"] == "uncertain"
            if r["expected"] == "correct":
                correct_total += 1
                fe += run["verdict"] in ("incorrect", "partially_correct")
                halluc += run["n_wrong"] > 0
            if r["expected"] in ("incorrect", "partially_correct"):
                wrong_total += 1
                miss += run["verdict"] == "correct"
                if run["loc"] is not None:
                    loc_tot += 1; loc_hit += bool(run["loc"])
    pct = lambda a_, b_: f"{100 * a_ / b_:.0f}% ({a_}/{b_})" if b_ else "n/a"
    print("\n=== JEEQGen grader benchmark (synthetic handwriting) ===")
    print("verdict accuracy          :", pct(ok, tot))
    print("false-error rate          :", pct(fe, correct_total), " <- correct solution marked wrong (target ~0)")
    print("hallucinated error flags  :", pct(halluc, correct_total), " <- flagged a line on a correct solution")
    print("miss rate                 :", pct(miss, wrong_total), " <- wrong solution passed as correct (target ~0)")
    print("error localisation        :", pct(loc_hit, loc_tot))
    print("'uncertain' verdicts      :", pct(unc, tot))
    for k, (h, n) in sorted(by_kind.items()):
        print(f"  {k:11s} {pct(h, n)}")
    bad = [r for r in rows if any(x["verdict"] != r["expected"] for x in r["runs"])]
    if bad:
        print("\nmismatches:")
        for r in bad:
            for x in r["runs"]:
                if x["verdict"] != r["expected"]:
                    print(f'  {r["name"]:18s} expected {r["expected"]:17s} got {x["verdict"]:17s} {x["why"]}')
    from config.llm import USAGE
    print("\nmodel usage (calls, prompt tokens, completion tokens):")
    for k, (c, pt, ct) in sorted(USAGE.items()):
        print(f"  {k:40s} {c:5d} {pt:9d} {ct:9d}")
    print("avg seconds per grading:", round(sum(x["secs"] for r in rows for x in r["runs"]) / max(1, tot), 1))
    json.dump({"rows": rows, "usage": USAGE}, open(os.path.join(OUT, "results.json"), "w"), indent=1)
    print("\nsaved eval/out/results.json")


if __name__ == "__main__":
    main()
