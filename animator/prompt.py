"""Prompts for writing SceneSpecs. The teacher gets the long version with the catalogue and examples;
the fine-tuned local model gets SYSTEM_SHORT (it has learned the catalogue)."""
import json
import os

from animator.spec import catalogue_text, MIN_SECONDS, MAX_SECONDS

_EX_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "examples")

RULES = f"""You turn a JEE question into a {MIN_SECONDS:.0f}-{MAX_SECONDS:.0f} second 3D explainer: a narrated animation that
SHOWS the situation in the question and SAYS clearly what has to be found. You write a SceneSpec JSON; a
renderer builds it in Blender and a text-to-speech voice reads the "say" lines.

HARD RULES
1. Pose the question, never solve it. No final answer, no result of a calculation, no formula for the
   unknown, no hint of the method's outcome. Givens from the question may appear (labels like "m = 2 kg").
2. 3-5 beats. Narration 38-50 words in total, at most 22 words per beat: short, natural spoken sentences in a
   warm Indian-English classroom voice ("Here we have...", "Notice...", "Now..."). Spell symbols as letters
   (write theta, not θ, inside "say"); labels may use symbols.
3. Beat order: set the scene -> add the key objects / givens -> show what changes or what matters ->
   the LAST beat starts with "Find", "Determine", "Calculate" or "What" and states every unknown asked for.
4. Show only what the question describes, with the right geometry: positions, directions, which object is
   where. Keep coordinates within ±6, z is up, the main object near the origin. Use 3-14 objects.
5. Every object id must be shown in some beat ("show" or an action). Highlight the unknown in the last beat
   with a "?" label and a "pulse" (arrows: "grow" then "pulse").
5b. Keep the screen clean: at most 9 labels in total, each <= 22 characters (e.g. "m = 2 kg", "θ = 30°", "v = ?").
   Put givens on the objects they belong to; don't repeat in labels what the caption already says. Place
   objects with space between them (labels sit just above objects), and keep everything inside about ±5.
6. Use motion when the question has motion (along, move, oscillate, spin) and "flow" for currents / rays.
7. Choose "view" so the whole set-up reads clearly from the start (labels are laid out for that view);
   in beats prefer "hold", "orbit" (a gentle swing) or "zoom" (a gentle push-in) over switching views.
8. Output ONLY the JSON object: keys title, subject (physics|chemistry|maths), view, objects, beats, goal.
   goal = the unknown(s) in <= 10 words.

{catalogue_text()}
"""


def examples(n: int = 2) -> str:
    out = []
    for name in sorted(os.listdir(_EX_DIR))[:n]:
        if name.endswith(".json"):
            d = json.load(open(os.path.join(_EX_DIR, name), encoding="utf-8"))
            q = d.pop("question", "")
            out.append(f"QUESTION:\n{q}\nSCENESPEC:\n{json.dumps(d, ensure_ascii=False)}")
    return "\n\n".join(out)


def system_long(n_examples: int = 3) -> str:
    return RULES + "\nEXAMPLES\n" + examples(n_examples)


SYSTEM_SHORT = ("You are JEEQGen Animator. Turn the JEE question into a SceneSpec v1 JSON for a 15-20 s narrated "
                "3D explainer that shows the situation and says what to find, without solving it. Output only JSON.")


def user_msg(question: str, subject: str = "", topic: str = "") -> str:
    head = f"Subject: {subject}\n" if subject else ""
    head += f"Topic: {topic}\n" if topic else ""
    return f"{head}QUESTION:\n{question.strip()}"


def repair_msg(errors) -> str:
    return ("Your SceneSpec has these problems:\n- " + "\n- ".join(errors[:12]) +
            "\nReturn the corrected full JSON only.")
