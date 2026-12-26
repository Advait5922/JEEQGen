"""
Direction / sign / sense handling for answers.

Many JEE answers are "a value AND a direction" ("F = ..., directed away from the centre").
The symbolic checker compares values only, so without this module a student who gets the
magnitude right and the direction wrong is marked fully correct. Everything here is
deterministic; when a direction cannot be decided by rules, callers ask an LLM with a prompt
that compares value and direction separately.
"""

import re
from typing import Optional, Tuple

from agents.equivalence import strip_unit_vectors

# Does the question ask for a direction / sense / sign?
_ASKS_RE = re.compile(
    r"\b(direction|directed|sense|which way|orientation|clockwise|anticlockwise|anti-clockwise|counter-?clockwise|"
    r"towards? or away|attractive or repulsive|magnitude and direction|sign of|vector form|"
    r"in vector notation|unit vector|polarity|which (?:plate|end|terminal) is (?:at )?(?:higher|positive))\b",
    re.IGNORECASE,
)

# Word classes. Two answers whose directions fall in OPPOSITE classes are different.
_CLASSES = {
    "out": r"away from|outwards?|radially outwards?|repulsive|repel(?:s|led|ling)?|diverging",
    "in": r"towards?|inwards?|radially inwards?|attractive|attract(?:s|ed|ing)?|converging",
    "cw": r"(?<!anti)(?<!anti-)(?<!counter)(?<!counter-)clockwise",
    "ccw": r"anti-?clockwise|counter-?clockwise",
    "up": r"upwards?|vertically up|\+\s*z|positive z",
    "down": r"downwards?|vertically down|-\s*z|negative z",
    "into": r"into the (?:page|plane|paper)",
    "outof": r"out of the (?:page|plane|paper)",
    "plus": r"positive (?:x|y)[- ]?(?:direction|axis)?|along \+\s*[xy]|in the \+\s*[xy]|\+\s*[xy]-?(?:direction|axis)",
    "minus": r"negative (?:x|y)[- ]?(?:direction|axis)?|along -\s*[xy]|in the -\s*[xy]|-\s*[xy]-?(?:direction|axis)",
}
_OPPOSITE = {"out": "in", "in": "out", "cw": "ccw", "ccw": "cw", "up": "down", "down": "up",
             "into": "outof", "outof": "into", "plus": "minus", "minus": "plus"}
_CLASS_RE = {k: re.compile(r"(?<![A-Za-z])(?:" + v + r")(?![A-Za-z])", re.IGNORECASE) for k, v in _CLASSES.items()}

_HAT_RE = re.compile(r"\\hat\s*\{?\s*[A-Za-z]\s*\}?|[A-Za-z]\u0302|\b[ijk]-?hat\b|\\vec\s*\{?\s*[A-Za-z]\s*\}?")
_DIR_START_RE = re.compile(
    r"(?:[,;]|\s)\s*(?:and\s+|which is\s+|it is\s+|is\s+|pointing\s+|acting\s+|directed\s+|direction\s*[:=]?\s*|along\s+|in the\s+)*"
    r"(?=(?:" + "|".join(_CLASSES.values()) + r"|along|direction|directed)(?![A-Za-z]))",
    re.IGNORECASE,
)


def asks_direction(question: str) -> bool:
    return bool(_ASKS_RE.search(question or ""))


def direction_class(text: str) -> Optional[str]:
    """The single direction class named in `text`, or None (none named, or several conflicting)."""
    t = str(text or "")
    found = {k for k, rx in _CLASS_RE.items() if rx.search(t)}
    # 'anticlockwise' also matches nothing in 'cw' thanks to the look-behinds; 'away from' beats 'towards' only if alone
    if len(found) == 1:
        return found.pop()
    return None


def has_direction(text: str) -> bool:
    t = str(text or "")
    return bool(_HAT_RE.search(t)) or any(rx.search(t) for rx in _CLASS_RE.values())


def split_value_direction(text: str) -> Tuple[str, str]:
    """'qQx/(4πε0(R²+x²)^1.5), towards the centre' -> ('qQx/(...)', 'towards the centre')."""
    t = re.sub(r"\\[,;:! ]|\\quad|\\qquad", " ", str(text or "")).strip()
    hats = " ".join(m.group(0) for m in _HAT_RE.finditer(t))
    m = _DIR_START_RE.search(t)
    if m and m.start() > 0:
        value, words = t[:m.start()], t[m.start():]
    else:
        value, words = t, ""
    value = strip_unit_vectors(_HAT_RE.sub(" ", value)).strip().rstrip(",;. ")
    direction = (words.strip(" ,;.") + (" " + hats if hats else "")).strip()
    return value, direction


def compare_direction(student: str, reference: str) -> Optional[bool]:
    """True same, False opposite / missing, None can't tell by rules (e.g. 'x̂' vs 'away from the centre')."""
    if not has_direction(student):
        return False                       # the question asked for one and the student gave none
    cs, cr = direction_class(student), direction_class(reference)
    if cs and cr:
        if cs == cr:
            return True
        if _OPPOSITE.get(cs) == cr:
            return False
    return None


DIRECTION_JUDGE_SYSTEM = (
    "You compare a student's answer with a reference answer for a physics/maths question that asks for a value "
    "AND a direction (or sense / sign). Judge the two separately.\n"
    "- value: is the magnitude / signed value the same (allow equivalent algebraic forms, units, rounding)?\n"
    "- direction: is the student's direction the same as the reference's? Interpret unit vectors using the "
    "question's geometry (e.g. if the ring is at the origin and the charge on the +x axis, +x̂ means 'away from "
    "the centre'). 'missing' if the student gave no direction.\n"
    'Return ONLY JSON {"value": true|false|null, "direction": "same|opposite|missing|unclear", "reason": "<= 20 words"}'
)
