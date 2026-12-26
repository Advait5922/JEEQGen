"""
Build a fine-tuning dataset for a LOCAL model, from JEEQGen's OWN verified pipeline (distillation).

Every example is produced by the same two-solver + auditor pipeline that guards the live app, and only
VERIFIED questions are kept - so the student model learns from checked, non-contradictory problems and
their reference solutions, not raw model guesses. Output is chat-format JSONL that Unsloth / Axolotl /
LLaMA-Factory accept directly.

    python -m finetune.build_dataset --dry                      # offline smoke test (fake model)
    python -m finetune.build_dataset --n 300 --out finetune/data/jee.jsonl   # real; needs a teacher key

Legitimate data only: this distills the pipeline's own verified output. To add textbook-grounded items,
point JEEQGEN at a RAG store you have the right to use (local retrieval) - never bake copyrighted books
into the weights.
"""
import argparse, json, os, random, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dotenv import load_dotenv
load_dotenv(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".env"))

SUBJECTS = {"Physics": ["kinematics", "rotational mechanics", "electrostatics", "current electricity", "thermodynamics", "SHM and waves", "modern physics"],
            "Mathematics": ["quadratic equations", "definite integration", "complex numbers", "probability", "3D geometry", "sequences and series", "differential equations"],
            "Chemistry": ["mole concept", "chemical equilibrium", "thermodynamics", "electrochemistry", "coordination compounds", "chemical kinetics", "solutions"]}
GOALS = ["JEE Mains", "JEE Advanced"]


def _writer_example(goal, subject, topic, question):
    return {"messages": [
        {"role": "system", "content": f"You are an expert {goal} question setter for {subject}. Write one exam-ready "
         f"question that is self-contained, has a unique answer, states the required answer form, and includes every "
         f"constant it needs. Output only the question."},
        {"role": "user", "content": f"Set one {goal}-level {subject} question on: {topic}."},
        {"role": "assistant", "content": question.strip()}]}


def _solver_example(subject, goal, question, ref):
    from prompts.blueprint import REFERENCE_SOLVER_A
    target = {"parts": ref.get("parts", {}), "parts_plain": ref.get("parts_plain", {}),
              "key_insight": ref.get("key_insight", ""), "solution_outline": ref.get("solution_outline", "")}
    return {"messages": [
        {"role": "system", "content": REFERENCE_SOLVER_A},
        {"role": "user", "content": f"Subject: {subject}   Exam: {goal}\n\nQUESTION:\n{question}"},
        {"role": "assistant", "content": json.dumps(target, ensure_ascii=False)}]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=50, help="target number of VERIFIED questions")
    ap.add_argument("--out", default="finetune/data/jee.jsonl")
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    if a.dry:
        os.environ.setdefault("JEEQGEN_ALLOW_NO_KEY", "1"); os.environ.setdefault("JEEQGEN_DISABLE_RAG", "1")
    os.environ["JEEQGEN_DAILY_CALL_CAP"] = "0"
    from web.server import graph, _parse_block, _is_error_text
    from agents.question_verifier import verify_question
    if a.dry:
        from unittest.mock import patch
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tests"))
        from fakellm import fake_chat_factory
        import re
        st = {"level": "advanced"}; fake = fake_chat_factory(st)
        def vf(m, **k):
            if "chief paper-setter" in m[0]["content"]:
                mt = re.search(r"QUESTIONS TO TRANSFORM:\n(.*?)\n\nOUTPUT REQUIREMENT", m[0]["content"], re.S); return mt.group(1) if mt else ""
            return fake(m, **k)
        patch("agents.question_generator.chat", side_effect=vf).start()
        for mod in ("agents.blueprint", "agents.question_verifier", "agents.validator", "agents.scorer"):
            patch(f"{mod}.chat", side_effect=vf).start()

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    kept = kept_q = asked = 0
    t0 = time.time()
    with open(a.out, "w", encoding="utf-8") as f:
        while kept_q < a.n and asked < a.n * 4:
            goal = random.choice(GOALS); subject = random.choice(list(SUBJECTS)); topic = random.choice(SUBJECTS[subject])
            state = {"goal": goal, "subject": subject, "chemistry_subsubject": "", "topics": [topic], "chunks": [],
                     "questions": "", "validated_questions": "", "rendered_questions": "", "debug_info": [],
                     "seen_questions": [], "weaknesses": [], "weakness_targets": [], "question_workflows": []}
            try:
                res = graph.invoke(state)
            except Exception as e:
                print("gen error:", str(e)[:120]); break
            txt = next((c for c in [res.get("rendered_questions"), res.get("validated_questions"), res.get("questions")] if c and not _is_error_text(c)), "")
            qs = [q for q in _parse_block(txt)[1] if q and not _is_error_text(q)][:4]
            for q in qs:
                asked += 1
                v = verify_question(q, goal, subject, [])
                if not v.get("verified"):
                    continue
                f.write(json.dumps(_writer_example(goal, subject, topic, q), ensure_ascii=False) + "\n")
                kept += 1
                ref = v.get("reference") or {}
                if ref.get("parts"):
                    f.write(json.dumps(_solver_example(subject, goal, q, ref), ensure_ascii=False) + "\n"); kept += 1
                kept_q += 1
                if kept_q >= a.n:
                    break
            print(f"  verified {kept_q}/{a.n} questions, {kept} examples written ({time.time()-t0:.0f}s)", flush=True)
    print(f"\nWrote {kept} training examples from {kept_q} verified questions -> {a.out}")
    print("Next: QLoRA-fine-tune a local base model on this (see finetune/README.md), then load the result in LM Studio.")


if __name__ == "__main__":
    main()
