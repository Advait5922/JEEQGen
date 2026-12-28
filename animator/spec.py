"""
SceneSpec v1: the small JSON "scene script" the language model writes for a 15-20 s explainer.

The model never writes Blender code. It picks from a fixed catalogue of low-poly primitives and
actions, and the renderer (animator/blender_scene.py) turns the script into an animation. A small model
can learn this format reliably, and a bad script fails validation instead of crashing Blender.

    {
      "title": "Charged ring: force on an axial charge",
      "subject": "physics",
      "view": "iso",                                  # iso | front | side | top
      "objects": [ {"id": "ring", "type": "ring", "pos": [0,0,0], "size": 2, "rot": [0,90,0],
                    "color": "blue", "label": "Q"}, ... ],
      "beats": [ {"say": "A thin ring of radius R carries charge Q.", "show": ["ring"],
                  "do": [{"act": "spin", "id": "ring"}], "camera": "orbit"}, ... ],
      "goal": "Find the force on q: magnitude and direction."
    }

Each beat lasts as long as its narration; the renderer gets the timings from the voiceover.
Pure Python (no Blender, no numpy) so it runs in the web server, the dataset builder and Colab.
"""

import json
import math
import re
from typing import Any, Dict, List, Optional, Tuple

VERSION = 1
MIN_SECONDS, MAX_SECONDS = 15.0, 20.0
MAX_OBJECTS, MAX_BEATS = 24, 7
WORDS_PER_SECOND = 2.6            # Kokoro at speed 1.0 is ~2.5-2.8 words/s; used before audio exists

COLORS = {
    "red": (0.86, 0.20, 0.18), "blue": (0.20, 0.42, 0.90), "green": (0.20, 0.70, 0.35),
    "yellow": (0.98, 0.80, 0.15), "orange": (0.98, 0.55, 0.12), "purple": (0.58, 0.30, 0.85),
    "cyan": (0.15, 0.75, 0.85), "white": (0.92, 0.92, 0.92), "grey": (0.55, 0.57, 0.60),
    "black": (0.08, 0.08, 0.09), "brown": (0.52, 0.33, 0.18), "pink": (0.95, 0.45, 0.65),
    "gold": (0.85, 0.65, 0.20), "silver": (0.75, 0.77, 0.80), "glass": (0.70, 0.85, 0.95),
}

# CPK colours for atoms
ELEMENTS = {"H": "white", "C": "black", "N": "blue", "O": "red", "F": "green", "Cl": "green",
            "Br": "brown", "I": "purple", "S": "yellow", "P": "orange", "Na": "purple", "K": "purple",
            "Mg": "green", "Ca": "grey", "Fe": "orange", "Cu": "orange", "Zn": "grey", "Pt": "silver",
            "Co": "pink", "Ni": "green", "Cr": "grey", "Mn": "purple", "Ag": "silver", "B": "pink",
            "Si": "gold", "Xe": "cyan", "M": "gold"}

# type -> (required fields, optional fields, one-line meaning).  pos = centre, z is up, units ~ metres on screen.
PRIMITIVES: Dict[str, Tuple[Tuple[str, ...], Tuple[str, ...], str]] = {
    # generic solids
    "sphere":    (("pos",), ("size", "color", "label", "opacity"), "ball / particle / planet; size = radius"),
    "box":       (("pos",), ("size", "dims", "rot", "color", "label", "opacity"), "block / crate; dims=[x,y,z] or size"),
    "cylinder":  (("pos",), ("size", "height", "rot", "color", "label", "opacity"), "cylinder / disc (small height) / pipe"),
    "cone":      (("pos",), ("size", "height", "rot", "color", "label"), "cone / funnel"),
    "ring":      (("pos",), ("size", "thickness", "rot", "color", "label"), "thin ring / loop; size = radius; normal is +z before rot"),
    "plane":     (("pos",), ("size", "rot", "color", "label", "opacity"), "flat square sheet / ground / plate"),
    "incline":   (("pos",), ("angle", "size", "color", "label"), "wedge; angle in degrees, slope rises along +x"),
    "rod":       (("from", "to"), ("thickness", "color", "label"), "rigid rod / stick / wire segment"),
    "spring":    (("from", "to"), ("coils", "thickness", "color", "label"), "helical spring between two points"),
    "string":    (("points",), ("color", "label"), "thin string / rope through points"),
    "pulley":    (("pos",), ("size", "rot", "color", "label"), "pulley wheel; axle along y before rot"),
    # vectors, geometry, annotation
    "arrow":     (("from", "to"), ("color", "label", "thickness"), "vector: force, velocity, field, normal..."),
    "axes":      (("pos",), ("size", "labels"), "x-y-z axes; labels default ['x','y','z']"),
    "point":     (("pos",), ("color", "label"), "small marked point"),
    "line":      (("from", "to"), ("color", "label", "dashed"), "straight line / segment (dashed allowed)"),
    "dimension": (("from", "to"), ("label",), "distance marker with end ticks and a label"),
    "angle":     (("at", "from", "to"), ("label", "color"), "angle arc at vertex 'at' between directions to 'from' and 'to'"),
    "path":      (("points",), ("color", "dashed", "label"), "trajectory / ray path through points"),
    "curve":     (("fn",), ("range", "axis_plane", "color", "label", "pos", "scale"), "graph y=fn(x), python syntax, e.g. 'x**2/4'"),
    "plane3d":   (("point", "normal"), ("size", "color", "label", "opacity"), "maths plane through point with normal"),
    "label":     (("pos", "text"), ("color", "size"), "floating text (size 0.25-0.45, default 0.34)"),
    # electricity, magnetism, optics
    "charge":    (("pos",), ("sign", "size", "label"), "point charge; sign '+' or '-'"),
    "field":     (("kind",), ("pos", "size", "color", "count", "dir"), "field lines: kind radial_out|radial_in|uniform|loop"),
    "gauss":     (("pos",), ("size", "shape", "label"), "transparent Gaussian surface: shape sphere|cylinder|box"),
    "plates":    (("pos",), ("size", "gap", "rot", "label"), "parallel-plate capacitor (+ top, - bottom)"),
    "wire":      (("points",), ("current", "color", "label"), "current-carrying wire through points; current arrow if 'current' true"),
    "coil":      (("pos",), ("size", "turns", "length", "rot", "label"), "solenoid / coil, axis along x before rot"),
    "magnet":    (("pos",), ("size", "rot", "label"), "bar magnet N(red)/S(blue), along x before rot"),
    "battery":   (("pos",), ("size", "rot", "label"), "cell / battery"),
    "resistor":  (("pos",), ("size", "rot", "label"), "resistor block"),
    "lens":      (("pos",), ("kind", "size", "rot", "label"), "lens kind convex|concave, optical axis along x"),
    "mirror":    (("pos",), ("kind", "size", "rot", "label"), "mirror kind plane|concave|convex, facing -x"),
    "ray":       (("points",), ("color", "label"), "light ray polyline with arrowheads"),
    # chemistry
    "atom":      (("pos", "element"), ("size", "label", "charge"), "atom coloured by element (CPK)"),
    "bond":      (("a", "b"), ("order",), "bond between two atom ids; order 1|2|3"),
    "orbital":   (("pos", "kind"), ("size", "rot", "color"), "orbital lobes: s|p|d (p along x before rot)"),
    "beaker":    (("pos",), ("size", "fill", "color", "label"), "beaker with liquid; fill 0..1"),
    "flask":     (("pos",), ("size", "fill", "color", "label"), "conical flask"),
    "electron":  (("pos",), ("label",), "small electron"),
    "arrow_curly": (("from", "to"), ("color", "label"), "curly arrow (electron push in mechanisms)"),
}

ACTIONS: Dict[str, Tuple[Tuple[str, ...], Tuple[str, ...], str]] = {
    "appear":    (("id",), (), "fade/scale the object in (show does this too)"),
    "hide":      (("id",), (), "fade the object out"),
    "move":      (("id", "to"), (), "move to a position during the beat"),
    "along":     (("id", "points"), (), "move along a polyline (projectile, slide down incline)"),
    "rotate":    (("id", "axis", "deg"), (), "rotate by deg about x|y|z during the beat"),
    "spin":      (("id",), ("axis", "turns"), "keep spinning (default 1 turn about z)"),
    "oscillate": (("id",), ("axis", "amp", "cycles"), "oscillate about its position (SHM, waves)"),
    "grow":      (("id",), (), "draw an arrow/line/path/curve from its start (vectors, trajectories)"),
    "pulse":     (("id",), (), "briefly enlarge and brighten: draws the eye to the unknown"),
    "color":     (("id", "color"), (), "change colour"),
    "flow":      (("id",), (), "animate current / field / ray flow dots"),
}

CAMERAS = ("orbit", "zoom", "front", "side", "top", "iso", "hold")
VIEWS = ("iso", "front", "side", "top")
# where the camera sits, as a direction from the scene centre (same as the renderer's VIEW_DIRS)
VIEW_DIRS = {"iso": (0.75, -1.15, 0.7), "front": (0.0, -1.0, 0.18), "side": (1.0, -0.05, 0.18), "top": (0.0, -0.12, 1.0)}
LINEAR = ("rod", "arrow", "spring", "dimension", "line")


def _unit(v):
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / n for x in v]


def best_view(spec: dict) -> str:
    """The camera view with no visibility problems: the requested one if it is fine, otherwise the view that
    matches the rotations (rotate about y -> front, x -> side, z -> top), otherwise any clean view."""
    want = spec.get("view") if spec.get("view") in VIEW_DIRS else "iso"
    if not visibility_problems(dict(spec, view=want)):
        return want
    axes = [a.get("axis") for b in spec.get("beats") or [] if isinstance(b, dict)
            for a in (b.get("do") or []) if isinstance(a, dict) and a.get("act") == "rotate"]
    prefer = {"y": "front", "x": "side", "z": "top"}
    order = [prefer[a] for a in axes if a in prefer] + ["front", "side", "iso", "top"]
    for v in order:
        if not visibility_problems(dict(spec, view=v)):
            return v
    return want


def visibility_problems(spec: dict) -> List[str]:
    """Geometry that is valid but would read badly on screen: a rod pointing straight at the camera (a dot), or a
    rod rotated about an axis lying in the screen plane (it swings toward the camera instead of across the screen)."""
    view = spec.get("view", "iso") if spec.get("view") in VIEW_DIRS else "iso"
    cam = _unit(VIEW_DIRS[view])
    out, kinds = [], {}
    for o in spec.get("objects") or []:
        if not isinstance(o, dict):
            continue
        kinds[o.get("id")] = o.get("type")
        if o.get("type") in LINEAR and isinstance(o.get("from"), list) and isinstance(o.get("to"), list):
            try:
                d = [float(b) - float(a) for a, b in zip(o["from"], o["to"])]
            except (TypeError, ValueError):
                continue
            if sum(x * x for x in d) > 1e-9 and abs(sum(a * b for a, b in zip(_unit(d), cam))) > 0.92:
                out.append(f"{o.get('id')} ({o.get('type')}) points straight at the camera in the '{view}' view, so it "
                           f"looks like a dot; lay it across the screen instead")
    if view == "iso":
        return out
    best = "xyz"[max(range(3), key=lambda i: abs(cam[i]))]
    for b in spec.get("beats") or []:
        for a in (b.get("do") or []) if isinstance(b, dict) else []:
            if isinstance(a, dict) and a.get("act") == "rotate" and kinds.get(a.get("id")) in ("rod", "arrow"):
                ax = a.get("axis")
                if ax in ("x", "y", "z") and ax != best:
                    out.append(f"rotating {a.get('id')} about {ax} in the '{view}' view swings it toward the camera; "
                               f"rotate about {best} so it swings across the screen")
    return out
SUBJECTS = ("physics", "chemistry", "maths")

_ID_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_]{0,23}$")
_SAFE_FN = re.compile(r"^[0-9x+\-*/(). ,a-z_]*$")
_FN_NAMES = {"x", "sin", "cos", "tan", "exp", "log", "sqrt", "abs", "pi", "e", "asin", "acos", "atan",
             "sinh", "cosh", "tanh"}


def catalogue_text() -> str:
    """The primitive + action list, for prompts."""
    lines = ["OBJECT TYPES (type: required | optional - meaning):"]
    for t, (req, opt, desc) in PRIMITIVES.items():
        lines.append(f"- {t}: {', '.join(req)} | {', '.join(opt) or '-'} - {desc}")
    lines.append("ACTIONS (act: required | optional - meaning):")
    for a, (req, opt, desc) in ACTIONS.items():
        lines.append(f"- {a}: {', '.join(req)} | {', '.join(opt) or '-'} - {desc}")
    lines.append("COLOURS: " + ", ".join(COLORS))
    lines.append("CAMERA per beat: " + ", ".join(CAMERAS) + "  (zoom needs 'target': object id)")
    return "\n".join(lines)


# ─────────────────────────────────────────────────────────────────────────────
# Parsing
# ─────────────────────────────────────────────────────────────────────────────

def extract_json(text: str) -> Optional[dict]:
    """Pull the first JSON object out of model output (tolerates ```json fences and <think> blocks)."""
    if isinstance(text, dict):
        return text
    t = re.sub(r"<think>.*?</think>", "", str(text or ""), flags=re.S).strip()
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t.strip())
    start = t.find("{")
    if start < 0:
        return None
    depth, in_str, esc = 0, False, False
    for i in range(start, len(t)):
        ch = t[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        elif ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                try:
                    return json.loads(t[start:i + 1])
                except json.JSONDecodeError:
                    return None
    return None


def _vec(v, n=3) -> bool:
    return isinstance(v, (list, tuple)) and len(v) == n and all(isinstance(x, (int, float)) and math.isfinite(x) for x in v)


def _num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def safe_fn(expr: str) -> bool:
    e = str(expr or "").replace("^", "**").strip().lower()
    if not e or len(e) > 80 or not _SAFE_FN.match(e) or "__" in e:
        return False
    return all(w in _FN_NAMES for w in re.findall(r"[a-z_]+", e))


def eval_fn(expr: str, x: float) -> float:
    e = str(expr).replace("^", "**").lower()
    env = {k: getattr(math, k) for k in ("sin", "cos", "tan", "exp", "log", "sqrt", "asin", "acos", "atan",
                                         "sinh", "cosh", "tanh", "pi", "e")}
    env["abs"] = abs
    env["x"] = x
    return float(eval(e, {"__builtins__": {}}, env))      # safe_fn() has already restricted the alphabet


def words(text: str) -> int:
    return len(re.findall(r"[A-Za-z0-9']+", str(text or "")))


def estimate_seconds(spec: dict) -> float:
    return sum(words(b.get("say", "")) / WORDS_PER_SECOND + 0.35 for b in spec.get("beats") or [])


# ─────────────────────────────────────────────────────────────────────────────
# Validation
# ─────────────────────────────────────────────────────────────────────────────

def validate(spec: Any, answer: Optional[str] = None) -> List[str]:
    """Problems that would make a bad or broken clip. Empty list = good to render."""
    errs: List[str] = []
    if not isinstance(spec, dict):
        return ["not a JSON object"]
    for k in ("title", "objects", "beats", "goal"):
        if k not in spec:
            errs.append(f"missing '{k}'")
    if errs:
        return errs
    if spec.get("subject") and spec["subject"] not in SUBJECTS:
        errs.append(f"subject must be one of {SUBJECTS}")
    if spec.get("view", "iso") not in VIEWS:
        errs.append(f"view must be one of {VIEWS}")
    objs = spec["objects"]
    if not isinstance(objs, list) or not objs:
        return errs + ["objects must be a non-empty list"]
    if len(objs) > MAX_OBJECTS:
        errs.append(f"too many objects ({len(objs)} > {MAX_OBJECTS}) - keep it simple")
    ids = {}
    for i, o in enumerate(objs):
        where = f"objects[{i}]"
        if not isinstance(o, dict):
            errs.append(f"{where} is not an object")
            continue
        oid, typ = o.get("id"), o.get("type")
        if not isinstance(oid, str) or not _ID_RE.match(oid):
            errs.append(f"{where}: bad id {oid!r} (letters/digits/_ , start with a letter)")
            continue
        if oid in ids:
            errs.append(f"{where}: duplicate id '{oid}'")
        ids[oid] = typ
        if typ not in PRIMITIVES:
            errs.append(f"{oid}: unknown type {typ!r}")
            continue
        req, opt, _ = PRIMITIVES[typ]
        for f in req:
            if f not in o:
                errs.append(f"{oid} ({typ}): missing '{f}'")
        for f in ("pos", "from", "to", "at", "point", "normal", "rot", "dims"):
            if f in o and not _vec(o[f]):
                errs.append(f"{oid}: '{f}' must be [x,y,z] numbers")
        for f in ("pos", "from", "to", "at", "point"):
            if f in o and _vec(o[f]) and max(abs(c) for c in o[f]) > 25:
                errs.append(f"{oid}: '{f}' is off-screen (keep coordinates within ±25)")
        for f in ("size", "height", "thickness", "angle", "gap", "length", "fill", "opacity", "scale"):
            if f in o and not _num(o[f]):
                errs.append(f"{oid}: '{f}' must be a number")
        if "points" in o:
            pts = o["points"]
            if not isinstance(pts, list) or len(pts) < 2 or not all(_vec(p) for p in pts):
                errs.append(f"{oid}: 'points' must be a list of >=2 [x,y,z]")
            elif len(pts) > 40:
                errs.append(f"{oid}: at most 40 points")
        if "color" in o and o["color"] not in COLORS:
            errs.append(f"{oid}: colour {o['color']!r} not in palette")
        if typ == "curve" and not safe_fn(o.get("fn", "")):
            errs.append(f"{oid}: fn {o.get('fn')!r} must be a simple expression in x (python syntax)")
        if typ == "atom" and o.get("element") not in ELEMENTS:
            errs.append(f"{oid}: unknown element {o.get('element')!r}")
        if typ == "incline" and _num(o.get("angle")) and not (3 <= o["angle"] <= 80):
            errs.append(f"{oid}: incline angle should be 3-80 degrees")
        if typ == "field" and o.get("kind") not in ("radial_out", "radial_in", "uniform", "loop"):
            errs.append(f"{oid}: field kind must be radial_out|radial_in|uniform|loop")
        if typ == "charge" and o.get("sign", "+") not in ("+", "-"):
            errs.append(f"{oid}: sign must be '+' or '-'")
    for o in objs:
        if isinstance(o, dict) and o.get("type") == "bond":
            for end in ("a", "b"):
                if ids.get(o.get(end)) != "atom":
                    errs.append(f"{o.get('id')}: bond end {end}={o.get(end)!r} is not an atom id")

    beats = spec["beats"]
    if not isinstance(beats, list) or not (2 <= len(beats) <= MAX_BEATS):
        return errs + [f"beats must be a list of 2-{MAX_BEATS}"]
    shown = set()
    for j, b in enumerate(beats):
        where = f"beats[{j}]"
        if not isinstance(b, dict):
            errs.append(f"{where} is not an object")
            continue
        say = str(b.get("say") or "").strip()
        if not say:
            errs.append(f"{where}: empty 'say'")
        if words(say) > 30:
            errs.append(f"{where}: narration too long ({words(say)} words, max 30)")
        for sid in b.get("show") or []:
            if sid not in ids:
                errs.append(f"{where}: show unknown id {sid!r}")
            shown.add(sid)
        for a in b.get("do") or []:
            if not isinstance(a, dict) or a.get("act") not in ACTIONS:
                errs.append(f"{where}: unknown action {a!r}"[:120])
                continue
            req, _, _ = ACTIONS[a["act"]]
            for f in req:
                if f not in a:
                    errs.append(f"{where}: {a['act']} needs '{f}'")
            if a.get("id") not in ids:
                errs.append(f"{where}: {a['act']} on unknown id {a.get('id')!r}")
            if "to" in a and not _vec(a["to"]):
                errs.append(f"{where}: {a['act']} 'to' must be [x,y,z]")
            if "points" in a and (not isinstance(a["points"], list) or len(a["points"]) < 2
                                  or not all(_vec(p) for p in a["points"])):
                errs.append(f"{where}: along needs points [[x,y,z],...]")
            if a["act"] == "rotate" and a.get("axis") not in ("x", "y", "z"):
                errs.append(f"{where}: rotate axis must be x|y|z")
            if a["act"] == "color" and a.get("color") not in COLORS:
                errs.append(f"{where}: colour {a.get('color')!r} not in palette")
        cam = b.get("camera", "hold")
        if cam not in CAMERAS:
            errs.append(f"{where}: camera must be one of {CAMERAS}")
        if cam == "zoom" and b.get("target") not in ids:
            errs.append(f"{where}: zoom needs a valid 'target' id")
        if "caption" in b and len(str(b["caption"])) > 60:
            errs.append(f"{where}: caption too long (max 60 chars)")
    n_text = sum(1 for o in objs if isinstance(o, dict) and (o.get("label") or o.get("type") == "label"))
    if n_text > 9:
        errs.append(f"too much text: {n_text} labels (max 9) - label only the givens and the unknown")
    for o in objs:
        if isinstance(o, dict) and o.get("type") == "label" and _num(o.get("size")) and o["size"] > 0.5:
            errs.append(f"{o.get('id')}: label size {o['size']} too big (max 0.5)")
        if isinstance(o, dict) and len(str(o.get("label", "") or o.get("text", ""))) > 22:
            errs.append(f"{o.get('id')}: text too long for the screen (max 22 chars)")
    hidden = [i for i, t in ids.items() if i not in shown and t != "bond"]
    if hidden:
        errs.append(f"objects never shown in any beat: {hidden[:6]}")
    secs = estimate_seconds(spec)
    if secs > MAX_SECONDS + 3:
        errs.append(f"narration too long: ~{secs:.0f}s (target {MIN_SECONDS:.0f}-{MAX_SECONDS:.0f}s, ~{int(MAX_SECONDS*WORDS_PER_SECOND)} words total)")
    if secs < MIN_SECONDS - 4:
        errs.append(f"narration too short: ~{secs:.0f}s (target {MIN_SECONDS:.0f}-{MAX_SECONDS:.0f}s)")
    goal = str(spec.get("goal") or "")
    if not goal.strip():
        errs.append("empty goal")
    last = str(beats[-1].get("say", "") if isinstance(beats[-1], dict) else "").lower()
    if not re.search(r"\b(find|determine|calculate|what|which|how|show|identify|predict|compute|work out|evaluate|prove)\b", last):
        errs.append("last beat must say what has to be found (e.g. 'Find ...')")
    if answer:
        leak = answer_leak(spec, answer)
        if leak:
            errs.append(f"gives away the answer ({leak}) - describe the set-up and the task only")
    errs += visibility_problems(spec)
    return errs


def _norm(s: str) -> str:
    return re.sub(r"[\s$\\{}()*]", "", str(s).lower())


def answer_leak(spec: dict, answer: str) -> Optional[str]:
    """The clip must pose the question, not solve it."""
    a = _norm(answer)
    if len(a) < 2:
        return None
    texts = [str(b.get("say", "")) + " " + str(b.get("caption", "")) for b in spec.get("beats") or [] if isinstance(b, dict)]
    texts += [str(o.get("label", "")) + " " + str(o.get("text", "")) for o in spec.get("objects") or [] if isinstance(o, dict)]
    texts.append(str(spec.get("goal", "")))
    for t in texts:
        if a and a in _norm(t):
            return "the final answer appears in the narration/labels"
    nums = re.findall(r"\d+(?:\.\d+)?", answer)
    if len(nums) == 1 and len(nums[0].replace(".", "")) >= 2:
        allq = " ".join(texts)
        if re.search(r"(?<![\d.])" + re.escape(nums[0]) + r"(?![\d.])", allq) and nums[0] not in json.dumps(spec.get("question", "")):
            return f"the number {nums[0]} from the answer"
    return None


def normalize(spec: dict) -> dict:
    """Fill defaults so the renderer never has to guess."""
    s = json.loads(json.dumps(spec))
    s.setdefault("version", VERSION)
    s.setdefault("subject", "physics")
    s.setdefault("view", "iso")
    for o in s["objects"]:
        o.setdefault("color", {"charge": "red" if o.get("sign", "+") == "+" else "blue", "arrow": "yellow",
                               "field": "cyan", "ray": "yellow", "path": "white", "curve": "orange",
                               "plane3d": "cyan", "wire": "orange", "gauss": "glass", "line": "white",
                               "dimension": "white", "point": "white", "label": "white", "electron": "cyan",
                               "arrow_curly": "pink"}.get(o["type"], "grey"))
        if o["type"] == "atom":
            o["color"] = ELEMENTS.get(o.get("element"), "grey")
    for b in s["beats"]:
        b.setdefault("show", [])
        b.setdefault("do", [])
        b.setdefault("camera", "hold")
    return s


# ── pivoted rods: the model often draws the swing as a spin or a slide; rebuild it as one turn about the pivot ──

_pv_AX = {"x": (1.0, 0.0, 0.0), "y": (0.0, 1.0, 0.0), "z": (0.0, 0.0, 1.0)}


def _pv_v(p):
    return [float(c) for c in p] if isinstance(p, (list, tuple)) and len(p) == 3 else None


def _pv_sub(a, b):
    return [a[i] - b[i] for i in range(3)]


def _pv_add(a, b, k=1.0):
    return [a[i] + k * b[i] for i in range(3)]


def _pv_norm(a):
    n = math.sqrt(sum(c * c for c in a))
    return [c / n for c in a] if n > 1e-9 else None


def _pv_dom(a):
    """The axis a vector mostly lies along, and its sign."""
    i = max(range(3), key=lambda k: abs(a[k]))
    return "xyz"[i], (1.0 if a[i] >= 0 else -1.0)


def fix_pivot_swing(spec, question=""):
    """A rod "pivoted at one end" must turn about that end. Snaps the pivot onto the rod's end, starts the rod
    horizontal when the question says so, swaps any spin/slide of the rod for one 90° turn that ends hanging along
    gravity, and puts the weight arrow at the centre. Returns the list of repairs made (empty when nothing changed)."""
    q = (question or "").lower()
    if not isinstance(spec, dict) or not re.search(r"pivot|hinge", q + json.dumps(spec.get("objects", ""))):
        return []
    objs = [o for o in spec.get("objects") or [] if isinstance(o, dict)]
    rods = [o for o in objs if o.get("type") == "rod" and _pv_v(o.get("from")) and _pv_v(o.get("to"))]
    if len(rods) != 1:
        return []
    rod = rods[0]
    a, b = _pv_v(rod["from"]), _pv_v(rod["to"])
    L = math.dist(a, b)
    if L < 1e-6:
        return []
    done = []
    piv = next((o for o in objs if o.get("type") == "point" and _pv_v(o.get("pos"))
                and re.search(r"pivot|hinge", (str(o.get("id")) + " " + str(o.get("label") or "")).lower())), None)
    # which end is the pivot: the end nearest the pivot marker, else "from"
    if piv and math.dist(_pv_v(piv["pos"]), b) < math.dist(_pv_v(piv["pos"]), a):
        a, b = b, a
        done.append("pivot end made the rod's start")
    if piv and math.dist(_pv_v(piv["pos"]), a) > 1e-3:
        piv["pos"] = list(a)
        done.append("pivot moved onto the rod's end")
    # gravity: the weight arrow's direction if there is one, else down
    wt = next((o for o in objs if o.get("type") == "arrow" and _pv_v(o.get("from")) and _pv_v(o.get("to"))
               and re.search(r"\bmg\b|weight|gravity|^g$", (str(o.get("id")) + " " + " ".join(map(str, o.get("labels") or []))).lower())), None)
    g = _pv_norm(_pv_sub(_pv_v(wt["to"]), _pv_v(wt["from"]))) if wt else None
    if g is None:
        g = [0.0, 0.0, -1.0]
    gax, gs = _pv_dom(g)
    g = [c * gs for c in _pv_AX[gax]]
    d = _pv_norm(_pv_sub(b, a))
    if "horizontal" in q and abs(sum(d[i] * g[i] for i in range(3))) > 0.5:
        h = "x" if gax != "x" else "y"                 # lay it out sideways, at right angles to gravity
        b = _pv_add(a, _pv_AX[h], L)
        d = list(_pv_AX[h])
        done.append("rod laid horizontal, as the question says")
    rod["from"], rod["to"] = list(a), list(b)
    # one turn from where it lies to hanging along gravity
    cross = [d[1] * g[2] - d[2] * g[1], d[2] * g[0] - d[0] * g[2], d[0] * g[1] - d[1] * g[0]]
    swing = None
    if math.sqrt(sum(c * c for c in cross)) > 0.5:
        ax, s = _pv_dom(cross)
        swing = {"act": "rotate", "id": rod.get("id"), "axis": ax, "deg": 90 * s}
    first = None
    for j, beat in enumerate(spec.get("beats") or []):
        acts = beat.get("do") or []
        keep = []
        for act in acts:
            if isinstance(act, dict) and act.get("id") == rod.get("id") and act.get("act") in ("spin", "along", "move", "rotate", "oscillate"):
                if first is None:
                    first = j
                continue
            keep.append(act)
        beat["do"] = keep
    if swing:
        beats = spec.get("beats") or []
        said = next((j for j, bt in enumerate(beats) if re.search(r"fall|swing|rotat|turn", str(bt.get("say", "")).lower())), None)
        if said is not None:     # swing while the narration talks about it
            first = said
        elif first is None:
            first = min(2, len(beats) - 1)
        if beats:
            beats[first].setdefault("do", []).append(swing)
            done.append(f"swing is one {swing['deg']:+.0f}° turn about {swing['axis']}")
    if swing:   # an ω arrow along the axis would point at the lens: show it as the tip's motion at the bottom instead
        for o in objs:
            lab = (str(o.get("id")) + " " + " ".join(map(str, o.get("labels") or []))).lower()
            if o.get("type") == "arrow" and o is not wt and re.search(r"ω|omega|angular|\bv\b|veloc", lab):
                tip = _pv_add(a, g, L)
                o["from"], o["to"] = tip, _pv_add(tip, d, -min(0.8, L * 0.4))
                o.pop("length", None)
                done.append("ω arrow drawn at the tip, in the plane of the swing")
    if wt:   # weight acts at the centre, a short arrow along gravity
        c = _pv_add(a, _pv_sub(b, a), 0.5)
        wt["from"], wt["to"] = c, _pv_add(c, g, min(0.8, L * 0.4))
        wt.pop("length", None)
    return done
