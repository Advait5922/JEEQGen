"""
Deterministic answer-equivalence checking (no LLM).

``answers_equivalent(a, b)`` → True | False | None
    True   the two final answers are provably / numerically the same
    False  they are provably different
    None   cannot decide (unparseable, units mismatch, free-form text ...)

Used to
  * stop the grader from calling an algebraically-equal answer "different"
    (and the reverse), and
  * cross-check independent solves of the same question.
"""

import math
import random
import re
from typing import Dict, Optional

try:
    import sympy as sp
    from sympy.parsing.sympy_parser import (
        parse_expr, standard_transformations,
        implicit_multiplication_application, convert_xor,
    )
    _TRANSFORMS = standard_transformations + (implicit_multiplication_application, convert_xor)
    _HAVE_SYMPY = True
except Exception:                              # pragma: no cover
    _HAVE_SYMPY = False


# ─────────────────────────────────────────────────────────────────────────────
# Text normalisation
# ─────────────────────────────────────────────────────────────────────────────

_UNIT_WORDS = (
    "m/s^2", "m/s²", "m/s", "ms^-1", "ms⁻¹", "kg", "mol", "joule", "joules", "newton", "newtons",
    "watt", "watts", "volt", "volts", "ohm", "ohms", "tesla", "kelvin", "pascal", "pascals",
    "metre", "metres", "meter", "meters", "second", "seconds", "cm", "mm", "km", "nm",
    "hz", "rad/s", "rad", "deg", "degrees", "degree", "atm", "bar", "litre", "litres", "ev",
)

_UNIT_RE = re.compile(
    r"(?<![A-Za-z])(?:" + "|".join(re.escape(u) for u in sorted(_UNIT_WORDS, key=len, reverse=True)) + r")(?![A-Za-z])",
    re.IGNORECASE,
)
_SIMPLE_UNIT_TAIL = re.compile(r"(?<=[\d\)\s])(?:N|J|W|V|C|K|s|m|g|T|A|F|H|Pa|L)(?:\s*[\^\-0-9²³]*)?\s*$")

_SUPERS = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁻", "0123456789-")


def _strip_latex(s: str) -> str:
    s = s.strip()
    s = re.sub(r"\\left|\\right|\\,|\\;|\\!|\\ ", "", s)
    s = re.sub(r"\\(?:text|mathrm|mathbf|operatorname)\{([^{}]*)\}", r"\1", s)
    s = re.sub(r"\\(?:displaystyle|boxed)\{?", "", s)
    s = s.replace("\\(", "").replace("\\)", "").replace("$$", "").replace("$", "")
    for _ in range(4):
        s = re.sub(r"\\d?frac\{([^{}]*)\}\{([^{}]*)\}", r"((\1)/(\2))", s)
    for _ in range(3):
        s = re.sub(r"\\sqrt\[(\d+)\]\{([^{}]*)\}", r"((\2)**(1/\1))", s)
        s = re.sub(r"\\sqrt\{([^{}]*)\}", r"sqrt(\1)", s)
    s = re.sub(r"\\sqrt\s*(\w+)", r"sqrt(\1)", s)
    s = s.replace("\\cdot", "*").replace("\\times", "*").replace("×", "*").replace("·", "*")
    s = s.replace("\\pi", " pi ").replace("π", " pi ").replace("\\theta", " theta ").replace("θ", " theta ")
    s = s.replace("\\omega", " omega ").replace("\\alpha", " alpha ").replace("\\beta", " beta ")
    s = s.replace("\\mu", " mu ").replace("\\lambda", " lam ").replace("\\epsilon", " eps ")
    s = re.sub(r"\\(sin|cos|tan|ln|log|exp|arcsin|arccos|arctan)", r" \1 ", s)
    s = s.replace("−", "-").replace("–", "-").replace("÷", "/")
    s = s.replace("√", "sqrt")
    s = re.sub(r"\^\{([^{}]*)\}", r"^(\1)", s)
    s = re.sub(r"_\{([^{}]*)\}", r"_\1", s)
    s = s.replace("{", "(").replace("}", ")")
    s = s.translate(_SUPERS) if re.search(r"[⁰¹²³⁴⁵⁶⁷⁸⁹]", s) else s
    return s


def _clean(s: str) -> str:
    s = _strip_latex(str(s))
    s = re.sub(r"^\s*(?:ans(?:wer)?|final answer|overall)\s*[:=]\s*", "", s, flags=re.IGNORECASE)
    # drop a leading "x =" / "v_f =" label but keep full equations like "x^2 = 4"
    m = re.match(r"^\s*[A-Za-z][A-Za-z0-9_]*(?:\([^)]*\))?\s*=\s*(.+)$", s)
    if m and "=" not in m.group(1):
        s = m.group(1)
    s = s.replace("≈", "=").split("=")[-1] if "≈" in s else s
    s = re.sub(r"\s+", " ", s).strip().rstrip(".;,")
    return s


def _split_units(s: str):
    """Return (expr_without_units, unit_signature)."""
    units = [u.lower() for u in _UNIT_RE.findall(s)]
    s2 = _UNIT_RE.sub(" ", s)
    m = _SIMPLE_UNIT_TAIL.search(s2)
    if m and not units:
        units.append(m.group(0).strip().lower())
        s2 = s2[:m.start()]
    return s2.strip(), "".join(units)


# ─────────────────────────────────────────────────────────────────────────────
# Parsing
# ─────────────────────────────────────────────────────────────────────────────

_MCQ_RE = re.compile(r"^\(?\s*([A-Da-d]|[1-4])\s*\)?\.?$")


def _mcq_set(s: str) -> Optional[frozenset]:
    t = re.sub(r"(?i)\b(option|options|answer|ans|choice|and|&)\b", " ", str(s))
    t = t.replace("\\(", "").replace("\\)", "").replace("$", "")
    parts = [p for p in re.split(r"[\s,;/]+", t.strip()) if p]
    if not parts:
        return None
    out = set()
    for p in parts:
        m = _MCQ_RE.match(p)
        if not m:
            return None
        tok = m.group(1).upper()
        out.add({"1": "A", "2": "B", "3": "C", "4": "D"}.get(tok, tok))
    return frozenset(out)


def _parse(expr: str):
    if not _HAVE_SYMPY:
        return None
    e = expr.strip()
    if not e or len(e) > 200:
        return None
    e = e.replace("^", "**")
    e = re.sub(r"(?<=\d),(?=\d{3}\b)", "", e)
    e = re.sub(r"(\d)\s*[eE]\s*([+-]?\d+)", r"\1*10**(\2)", e) if re.search(r"\d\s*[eE]\s*[+-]?\d", e) else e
    e = re.sub(r"\b10\s*\*\*\s*\(?\s*(-?\d+)\s*\)?", r"10**(\1)", e)
    try:
        return parse_expr(e, transformations=_TRANSFORMS, evaluate=True,
                          local_dict={"pi": sp.pi, "e": sp.E, "lam": sp.Symbol("lam"),
                                      "omega": sp.Symbol("omega"), "theta": sp.Symbol("theta")})
    except Exception:
        return None


def _numeric(x) -> Optional[float]:
    try:
        if getattr(x, "free_symbols", None):
            return None
        v = complex(sp.N(x))
        return v.real if abs(v.imag) < 1e-12 else None
    except Exception:
        return None


def _numeric_cmp(a: float, b: float) -> Optional[bool]:
    if math.isclose(a, b, rel_tol=5e-3, abs_tol=1e-9):
        return True
    if abs(a - b) > 0.05 * max(abs(a), abs(b), 1e-12):
        return False
    return None          # within 0.5%-5%: rounding vs real difference – undecidable


def answers_equivalent(a, b) -> Optional[bool]:
    """Best-effort deterministic equivalence of two final answers."""
    try:
        if a is None or b is None:
            return None
        sa, sb = str(a).strip(), str(b).strip()
        if not sa or not sb:
            return None
        if sa.lower() == sb.lower():
            return True

        ma, mb = _mcq_set(sa), _mcq_set(sb)
        if ma is not None and mb is not None:
            return ma == mb

        ca, ua = _split_units(_clean(sa))
        cb, ub = _split_units(_clean(sb))
        if ua and ub and ua != ub:
            return None
        pa, pb = _parse(ca), _parse(cb)
        if pa is None or pb is None:
            return None

        fa, fb = pa.free_symbols, pb.free_symbols
        if not fa and not fb:
            na, nb = _numeric(pa), _numeric(pb)
            if na is None or nb is None:
                return None
            return _numeric_cmp(na, nb)

        if {str(s) for s in fa} != {str(s) for s in fb}:
            return None
        try:
            if sp.simplify(pa - pb) == 0:
                return True
        except Exception:
            pass
        # numeric sampling on positive reals (avoids branch issues)
        syms = sorted(fa | fb, key=str)
        rng = random.Random(7)
        agree = diff = 0
        for _ in range(6):
            sub = {s: sp.Float(rng.uniform(0.6, 3.1)) for s in syms}
            try:
                va, vb = complex(sp.N(pa.subs(sub))), complex(sp.N(pb.subs(sub)))
            except Exception:
                continue
            if math.isclose(va.real, vb.real, rel_tol=1e-6, abs_tol=1e-9) and \
               math.isclose(va.imag, vb.imag, rel_tol=1e-6, abs_tol=1e-9):
                agree += 1
            else:
                diff += 1
        if diff == 0 and agree >= 4:
            return True
        if diff >= 3 and agree == 0:
            return False
        return None
    except Exception:
        return None


def compare_part_answers(a: Dict[str, str], b: Dict[str, str]) -> Dict[str, Optional[bool]]:
    """Per-part deterministic comparison of two answer dicts."""
    out: Dict[str, Optional[bool]] = {}
    for k in sorted(set(a) | set(b)):
        va, vb = a.get(k), b.get(k)
        out[k] = answers_equivalent(va, vb) if (va and vb) else None
    return out
