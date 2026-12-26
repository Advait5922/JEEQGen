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
        implicit_multiplication, implicit_application, function_exponentiation,
        split_symbols_custom, convert_xor,
    )
    from sympy.parsing.sympy_parser import _token_splittable

    def _splittable(name: str) -> bool:
        # never split physics names ("sigma" must not become s*i*g*m*a, "eps0" must not become e*p*s*0)
        if name in _KEEP_WHOLE or "_" in name or any(ch.isdigit() for ch in name):
            return False
        return _token_splittable(name)

    _TRANSFORMS = standard_transformations + (
        split_symbols_custom(_splittable), implicit_multiplication, implicit_application,
        function_exponentiation, convert_xor,
    )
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


# Canonical spellings so "epsilon_0", "\varepsilon_0", "ε₀" and "eps0" are the SAME symbol.
_GREEK = ("alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta", "iota", "kappa",
          "lambda", "mu", "nu", "xi", "rho", "sigma", "tau", "upsilon", "phi", "chi", "psi", "omega")
_UNI_GREEK = {"α": "alpha", "β": "beta", "γ": "gamma", "δ": "delta", "Δ": "Delta", "ζ": "zeta", "η": "eta",
              "θ": "theta", "ϑ": "theta", "ι": "iota", "κ": "kappa", "λ": "lam", "μ": "mu", "µ": "mu", "ν": "nu",
              "ξ": "xi", "ρ": "rho", "σ": "sigma", "τ": "tau", "υ": "upsilon", "φ": "phi", "ϕ": "phi",
              "χ": "chi", "ψ": "psi", "ω": "omega", "Ω": "Omega", "π": "pi", "ε": "epsilon", "ϵ": "epsilon"}
_SUBS = str.maketrans("₀₁₂₃₄₅₆₇₈₉", "0123456789")
_KEEP_WHOLE = set(_GREEK) | {"lam", "eps0", "mu0", "pi", "Delta", "Omega", "sqrt", "sin", "cos", "tan",
                             "ln", "log", "exp", "asin", "acos", "atan", "arcsin", "arccos", "arctan"}
# unit vectors / direction markers are not part of a magnitude: x̂, \hat{x}, \hat x, i-hat ...
_HAT_RE = re.compile(r"\\hat\s*\{\s*([A-Za-z])\s*\}|\\hat\s+([A-Za-z])(?![A-Za-z])|([A-Za-z])\u0302")


def _canon_symbols(s: str) -> str:
    s = s.translate(_SUBS)
    for u, name in _UNI_GREEK.items():
        if u in s:
            s = s.replace(u, f" {name} ")
    s = re.sub(r"\\var(epsilon|phi|theta|rho|sigma)", r"\\\1", s)
    s = re.sub(r"\\(Delta|Omega)(?![A-Za-z])", r" \1 ", s)
    s = re.sub(r"\\lambda(?![A-Za-z])", " lam ", s)
    s = re.sub(r"\\(" + "|".join(_GREEK) + r")(?![A-Za-z])", r" \1 ", s)
    # permittivity / permeability of free space -> eps0 / mu0, however written
    _zero = r"\s*_?\s*(?:\{\s*(?:0|o)\s*\}|0(?![0-9.])|o\b|naught\b)"
    s = re.sub(r"\b(?:epsilon|eps)" + _zero, " eps0 ", s)
    s = re.sub(r"\be_(?:\{0\}|0)(?![A-Za-z0-9])|\be0\b", " eps0 ", s)
    s = re.sub(r"\bmu" + _zero, " mu0 ", s)
    s = re.sub(r"\blambda\b", " lam ", s)
    return s


def strip_unit_vectors(s: str) -> str:
    """Remove unit-vector markers (x̂, \\hat{x}) so a magnitude can be compared on its own."""
    return _HAT_RE.sub(" ", str(s))


def _strip_latex(s: str) -> str:
    s = strip_unit_vectors(_canon_symbols(s.strip()))
    s = re.sub(r"\\left|\\right|\\,|\\;|\\!|\\ ", "", s)
    s = re.sub(r"\\(?:text|mathrm|mathbf|operatorname)\{([^{}]*)\}", r"\1", s)
    s = re.sub(r"\\(?:displaystyle|boxed)\{?", "", s)
    s = s.replace("\\(", "").replace("\\)", "").replace("$$", "").replace("$", "")
    for _ in range(3):                         # exponents/subscripts first so \frac{..}{..^{3/2}} has no inner braces
        s = re.sub(r"\^\{([^{}]*)\}", r"^(\1)", s)
        s = re.sub(r"_\{([^{}]*)\}", r"_\1", s)
    for _ in range(4):
        s = re.sub(r"\\d?frac\{([^{}]*)\}\{([^{}]*)\}", r"((\1)/(\2))", s)
    for _ in range(3):
        s = re.sub(r"\\sqrt\[(\d+)\]\{([^{}]*)\}", r"((\2)**(1/\1))", s)
        s = re.sub(r"\\sqrt\{([^{}]*)\}", r"sqrt(\1)", s)
    s = re.sub(r"\\sqrt\s*(\w+)", r"sqrt(\1)", s)
    s = s.replace("\\cdot", "*").replace("\\times", "*").replace("×", "*").replace("·", "*")
    s = s.replace("\\pi", " pi ")
    s = re.sub(r"\\(sin|cos|tan|ln|log|exp|arcsin|arccos|arctan)", r" \1 ", s)
    s = s.replace("−", "-").replace("–", "-").replace("÷", "/")
    s = s.replace("√", "sqrt")
    s = re.sub(r"\^\{([^{}]*)\}", r"^(\1)", s)
    s = re.sub(r"_\{([^{}]*)\}", r"_\1", s)
    s = s.replace("{", "(").replace("}", ")")
    s = re.sub(r"[⁰¹²³⁴⁵⁶⁷⁸⁹⁻]+", lambda m: "^(" + m.group(0).translate(_SUPERS) + ")", s)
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


_LOCALS = {}
if _HAVE_SYMPY:
    _LOCALS = {n: sp.Symbol(n) for n in _GREEK + ("lam", "eps0", "mu0", "Delta", "Omega")}
    _LOCALS.update({"pi": sp.pi, "e": sp.E})
    _LOCALS.pop("lambda", None)
    # sympy's namespace binds Q, S, N, O, I, E, beta, gamma ... to objects; answers use them as symbols
    _GLOBALS: dict = {}
    exec("from sympy import *", _GLOBALS)
    for _n in ("Q", "S", "N", "O", "C"):      # keep I (imaginary unit) and E as sympy has them
        _GLOBALS.pop(_n, None)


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
        out = parse_expr(e, transformations=_TRANSFORMS, evaluate=True,
                         local_dict=_LOCALS, global_dict=_GLOBALS)
        # v_0, v0 and v₀ are one symbol
        ren = {x: sp.Symbol(x.name.replace("_", "")) for x in getattr(out, "free_symbols", ()) if "_" in x.name}
        return out.xreplace(ren) if ren else out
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


def _varies(expr) -> bool:
    syms = sorted(expr.free_symbols, key=str)
    rng = random.Random(11)
    vals = []
    for _ in range(4):
        try:
            vals.append(complex(sp.N(expr.subs({s: sp.Float(rng.uniform(0.6, 3.1)) for s in syms}))))
        except Exception:
            return False
    return any(not math.isclose(abs(v - vals[0]), 0, abs_tol=1e-9 * max(1.0, abs(vals[0]))) for v in vals[1:])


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
            # a bare number can never equal an expression that changes with its symbols ("0" vs sigma*R/eps0)
            const, expr = (pa, pb) if not fa else (pb, pa) if not fb else (None, None)
            if const is not None and _varies(expr):
                return False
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
