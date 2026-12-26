"""
Difficulty-gate check: run questions through the full verifier and show what the new difficulty signals say.

    python -m eval.difficulty_eval                        # uses eval/difficulty_cases.json
    python -m eval.difficulty_eval --cases my_cases.json --tries 2

Uses your normal .env models (rubric = auditor model, quick solver = JEEQGEN_WEAK_SOLVER or the "fast" model).
Cost: about 5-6 model calls per question.
"""
import argparse, json, os, sys, time
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dotenv import load_dotenv
load_dotenv(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".env"))

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", default=os.path.join(HERE, "difficulty_cases.json"))
    ap.add_argument("--tries", type=int, default=None, help="quick-solver attempts per question (default env or 1)")
    ap.add_argument("--out", default=os.path.join(HERE, "out", "difficulty_results.json"))
    a = ap.parse_args()
    if a.tries:
        os.environ["JEEQGEN_WEAK_TRIES"] = str(a.tries)

    from agents.question_verifier import verify_question
    from agents.difficulty import DIMS, thresholds
    try:
        from web import metering
        metering.update_settings({"daily_usd_cap": 0, "monthly_usd_cap": 0, "user_daily_usd_cap": 0})
    except Exception:
        pass

    cases = json.load(open(a.cases, encoding="utf-8"))["cases"]
    t0 = time.time()
    with ThreadPoolExecutor(3) as ex:
        results = list(ex.map(lambda c: verify_question(c["question"], c["goal"], c["subject"], []), cases))

    short = {"conceptual_depth": "depth", "insight": "insight", "integration": "integr", "novelty": "novelty",
             "trap_potential": "trap"}
    print(f"\n{'case':<14}{'label':<10}{'score':>6}{'avg':>6}  " + " ".join(f"{short[k]:>7}" for k in DIMS)
          + f"  {'std':>4} {'quick':>6} {'steps':>5}  verdict")
    rows, agree, judged = [], 0, 0
    for c, r in zip(cases, results):
        d = r.get("difficulty") or {}
        dims = d.get("dims") or {}
        w = d.get("weak") or {}
        diff_reasons = [x for x in r.get("reasons", []) if x.startswith("difficulty")]
        other = [x for x in r.get("reasons", []) if not x.startswith("difficulty")]
        verdict = "PASS" if r.get("verified") else ("TOO EASY" if diff_reasons and not other else "FLAWED")
        exp = (c.get("expect") or "").lower()
        if exp:
            judged += 1
            agree += (exp == "pass" and verdict == "PASS") or (exp == "too_easy" and verdict == "TOO EASY")
        print(f"{c['id']:<14}{c.get('label', ''):<10}{str(d.get('score')):>6}{str(d.get('rubric_avg')):>6}  "
              + " ".join(f"{dims.get(k, '-'):>7}" for k in DIMS)
              + f"  {'yes' if (d.get('standard') or {}).get('is_standard') else 'no':>4} "
              f"{str(w.get('solved', '-')) + '/' + str(w.get('tries', '-')):>6} {d.get('steps', '-'):>5}  {verdict}"
              + (f"  (expected {exp})" if exp else ""))
        for x in r.get("reasons", []):
            print(f"{'':<14}- {x}")
        if (d.get("standard") or {}).get("which"):
            print(f"{'':<14}  standard result: {d['standard']['which']}")
        rows.append({"case": c, "verified": r.get("verified"), "reasons": r.get("reasons"), "difficulty": d,
                     "answer": (r.get("reference") or {}).get("parts_plain")})

    th = thresholds("JEE Advanced")
    print(f"\nJEE Advanced thresholds: rubric avg >= {th['min_avg']}, novelty >= {th['min_novelty']}, "
          f"steps >= {th['min_steps']}, no standard result; quick solver blocks below avg {th['weak_blocks_below']}.")
    if judged:
        print(f"Gate agreed with your expectation on {agree}/{judged} labelled case(s).")
    pyq = [x["difficulty"].get("score") for x in rows if x["case"].get("label") == "pyq" and x["difficulty"].get("score") is not None]
    gen = [x["difficulty"].get("score") for x in rows if x["case"].get("label") == "generated" and x["difficulty"].get("score") is not None]
    if pyq:
        print(f"Real past-paper questions: mean score {sum(pyq) / len(pyq):.1f} (n={len(pyq)}); "
              f"generated: {(sum(gen) / len(gen)) if gen else float('nan'):.1f} (n={len(gen)}).")
        if min(pyq) < th["min_avg"] - 1:
            print("  -> some real questions score well below the bar: the rubric is harsher than real papers; "
                  "lower JEEQGEN_DIFF_MIN_AVG_ADV.")
    else:
        print("Tip: add 3-5 real JEE Advanced questions with label 'pyq' to calibrate the thresholds.")
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(rows, open(a.out, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(f"\n{len(cases)} question(s) in {time.time() - t0:.0f}s -> {a.out}")


if __name__ == "__main__":
    main()
