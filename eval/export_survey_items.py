"""
Build static/survey_items.json for the IITian survey's BLIND rating block.

    python -m eval.export_survey_items --n 6                    # 6 real JEEQGen questions (verified by the pipeline)
    python -m eval.export_survey_items --n 6 --human eval/human_items.json

Human comparison items: put 6 questions from sources YOU are allowed to reuse (your own coaching sets, questions
you wrote, or ones you have permission to use) in eval/human_items.json as
    [{"text": "...", "level": "JEE Advanced", "subject": "Physics"}, ...]
The form shuffles both groups together and never shows which is which; the source label is only stored in the
response data so the comparison can be analysed afterwards.
It also prints pipeline stats (verification pass rate) which are worth quoting alongside the survey.
"""
import argparse, json, os, random, re, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dotenv import load_dotenv
load_dotenv()


class _Job:
    def set_stage(self, s): print("  stage:", s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--human", default="")
    ap.add_argument("--diagnoses", type=int, default=2, help="how many REAL grader diagnoses to export (0 = skip)")
    ap.add_argument("--goal", default="JEE Advanced")
    ap.add_argument("--subjects", default="Physics,Mathematics,Chemistry")
    a = ap.parse_args()

    from web.server import graph, _quality_loop, _parse_block, _is_error_text
    subs = a.subjects.split(",")
    items, stats = [], dict(asked=0, verified=0)
    i = 0
    while len(items) < a.n and i < a.n * 3:
        subject = subs[i % len(subs)]; i += 1
        state = {"goal": a.goal, "subject": subject, "chemistry_subsubject": "", "topics": [], "chunks": [],
                 "questions": "", "validated_questions": "", "rendered_questions": "", "debug_info": [],
                 "seen_questions": [x["text"] for x in items], "weaknesses": [], "weakness_targets": [], "question_workflows": []}
        res = graph.invoke(state)
        txt = next((c for c in [res.get("rendered_questions"), res.get("validated_questions"), res.get("questions")]
                    if c and not _is_error_text(c)), "")
        _, qs = _parse_block(txt)
        qs = [q for q in qs if q and not _is_error_text(q)][:2]
        qs, ver, _ = _quality_loop(qs, a.goal, subject, [], [], [], _Job(), [])
        for q, v in zip(qs, ver):
            stats["asked"] += 1
            if v.get("verified"):
                stats["verified"] += 1
                if len(items) < a.n:
                    items.append(dict(id=f"g{len(items)+1}", text=q, level=a.goal, subject=subject, source="jeeqgen",
                                      answer=((v.get("reference") or {}).get("parts_plain") or {})))
    if a.human and os.path.exists(a.human):
        for k, h in enumerate(json.load(open(a.human))):
            items.append(dict(id=f"h{k+1}", text=h["text"], level=h.get("level", a.goal), subject=h.get("subject", ""), source="human"))
    random.Random(7).shuffle(items)
    out = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "static", "survey_items.json")
    diags = []
    if a.diagnoses:
        from eval.cases import CASES
        from eval.render import render_page, to_jpeg_bytes
        from agents.grader import analyze_solution_image
        picks = [("kin1", "dropped"), ("alg1", "concept"), ("int1", "sign")][: a.diagnoses]
        for cid, kind in picks:
            c = next(c for c in CASES if c["id"] == cid); v = next(v for v in c["variants"] if v["kind"] == kind)
            r = analyze_solution_image(c["question"], [(to_jpeg_bytes(render_page(v["lines"], seed=5)), "image/jpeg")], c["subject"], c["goal"])
            flagged = "; ".join(f'{w.get("student_quote","")}: {w.get("why_wrong","")}' for w in r.get("wrong_steps", []))
            diags.append(dict(id=f"r{len(diags)+1}", q=c["question"], lines=v["lines"],
                              diag=(r.get("summary", "") + (" " + flagged if flagged else "")).strip(), verdict=r.get("verdict")))
    json.dump({"items": items, "diagnoses": diags}, open(out, "w"), indent=1, ensure_ascii=False)
    print(f"wrote {len(items)} items -> {out}\nverification pass rate on first pass: {stats['verified']}/{stats['asked']}")


if __name__ == "__main__":
    main()
