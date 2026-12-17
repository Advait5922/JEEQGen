"""
Question-generation benchmark: which model writes the best JEE questions?

For each GENERATOR model, generate sets for several exam/subject/topic slots, then have a fixed, independent
JUDGE (default openai:gpt-5.5, set LLM_REASONING) verify every question: two independent solves must agree,
plus a rubric (unique answer, missing data, consistency, syllabus, level).

    LLM_REASONING=openai:gpt-5.5 python -m eval.gen_eval --gen openai:gpt-5.5,openai:gpt-5.4-mini,openai:gpt-4.1
"""
import argparse, json, os, sys, time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dotenv import load_dotenv
load_dotenv(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".env"))

SLOTS_ALL = [("JEE Advanced", "Physics", ["rotational mechanics"]), ("JEE Advanced", "Mathematics", ["definite integration"]),
         ("JEE Advanced", "Chemistry", ["chemical equilibrium"]), ("JEE Mains", "Physics", ["current electricity"]),
         ("JEE Mains", "Mathematics", ["complex numbers"]), ("JEE Mains", "Chemistry", ["mole concept"])]


SLOTS = [s for s in SLOTS_ALL if os.environ.get("GEN_EVAL_SLOTS", "all") == "all" or s[0] + "/" + s[1] in os.environ["GEN_EVAL_SLOTS"].split(",")]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--gen", required=True); ap.add_argument("--per", type=int, default=3)
    ap.add_argument("--out", default=os.environ.get("JEEQGEN_EVAL_OUT", "eval/out"))
    a = ap.parse_args()
    import agents.question_generator as qg, agents.validator as va
    from web.server import graph, _parse_block, _is_error_text
    from agents.question_verifier import verify_question
    from web import metering
    metering.update_settings({"daily_usd_cap": 0, "monthly_usd_cap": 0, "user_daily_usd_cap": 0})   # evals are not students
    os.makedirs(a.out, exist_ok=True)
    report, rows = {}, []
    for gen in a.gen.split(","):
        metering.update_settings({"generator_model": gen}); metering.get_settings()
        stats = defaultdict(int); reasons = defaultdict(int); t0 = time.time()

        def one_slot(slot):
            goal, subject, topics = slot
            st = {"goal": goal, "subject": subject, "chemistry_subsubject": "", "topics": topics, "chunks": [],
                  "questions": "", "validated_questions": "", "rendered_questions": "", "debug_info": [],
                  "seen_questions": [], "weaknesses": [], "weakness_targets": [], "question_workflows": []}
            try:
                res = graph.invoke(st)
            except Exception as e:
                return slot, [], str(e)
            txt = next((c for c in [res.get("rendered_questions"), res.get("validated_questions"), res.get("questions")]
                        if c and not _is_error_text(c)), "")
            qs = [q for q in _parse_block(txt)[1] if q and not _is_error_text(q)][: a.per]
            return slot, qs, ""

        with ThreadPoolExecutor(3) as ex:
            gens = list(ex.map(one_slot, SLOTS))
        jobs = [(slot, q) for slot, qs, _ in gens for q in qs]
        with ThreadPoolExecutor(4) as ex:
            ver = list(ex.map(lambda j: verify_question(j[1], j[0][0], j[0][1], []), jobs))
        for (slot, q), v in zip(jobs, ver):
            stats["n"] += 1; stats["verified"] += bool(v.get("verified"))
            stats["high_conf"] += (v.get("reference") or {}).get("confidence") == "high"
            for r in v.get("reasons", []):
                reasons[r.split(":")[0].split("(")[0].strip()[:60]] += 1
            rows.append(dict(gen=gen, goal=slot[0], subject=slot[1], q=q, verified=v.get("verified"), reasons=v.get("reasons"),
                             answer=(v.get("reference") or {}).get("parts_plain")))
        stats["gen_failures"] = sum(1 for _, qs, e in gens if not qs)
        report[gen] = dict(stats=dict(stats), reasons=dict(reasons), secs=round(time.time() - t0))
        print(f"\n== generator {gen}: verified {stats['verified']}/{stats['n']}  (answer confirmed by 2 solvers: {stats['high_conf']}) "
              f"slot failures {stats['gen_failures']}  {report[gen]['secs']}s")
        for r, c in sorted(reasons.items(), key=lambda x: -x[1]):
            print(f"   {c} x {r}")
    from config.llm import USAGE
    print("\nmodel usage:", json.dumps(USAGE))
    json.dump({"report": report, "rows": rows, "usage": USAGE}, open(os.path.join(a.out, "gen_results.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
