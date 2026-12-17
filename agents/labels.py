"""Weakness-label canonicalisation so the learning profile does not fragment."""

import re
from difflib import SequenceMatcher
from typing import Iterable, Optional

_STOP = {"a", "an", "the", "of", "in", "on", "to", "for", "and", "or", "with", "when", "while", "by", "is", "are", "at"}


def label_key(label: str) -> str:
    s = re.sub(r"[^a-z0-9 ]+", " ", (label or "").lower())
    return " ".join(w for w in s.split() if w not in _STOP)


def _tokens(label: str) -> set:
    return set(label_key(label).split())


def similarity(a: str, b: str) -> float:
    ka, kb = label_key(a), label_key(b)
    if not ka or not kb:
        return 0.0
    if ka == kb:
        return 1.0
    ta, tb = set(ka.split()), set(kb.split())
    jac = len(ta & tb) / max(len(ta | tb), 1)
    seq = SequenceMatcher(None, ka, kb).ratio()
    return max(jac, seq)


def canonicalize(label: str, existing: Iterable[str], threshold: float = 0.72) -> str:
    """Return an existing label if one is similar enough, else the tidied new label."""
    tidy = re.sub(r"\s+", " ", (label or "").strip().strip(".;:,"))
    if len(tidy) > 70:
        tidy = tidy[:67].rstrip() + "..."
    best: Optional[str] = None
    best_s = 0.0
    for e in existing:
        s = similarity(tidy, e)
        if s > best_s:
            best, best_s = e, s
    return best if best is not None and best_s >= threshold else tidy


def dedupe(labels: Iterable[str], threshold: float = 0.72) -> list:
    out: list = []
    for l in labels:
        c = canonicalize(l, out, threshold)
        if c not in out:
            out.append(c)
    return out
