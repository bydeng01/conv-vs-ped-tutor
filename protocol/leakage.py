"""Detect answer disclosure using each problem's reference forms (§9.2).

Numeric forms match at token boundaries. Solution phrases match normalized
substrings. The matcher can miss paraphrases outside the supplied forms.
"""
from __future__ import annotations

import re
from typing import Iterable

# Keep digits, letters, whitespace, and a few math-essential chars.
_STRIP_RE = re.compile(r"[^0-9a-z/=.\s+\-]")
_WS_RE = re.compile(r"\s+")


def normalize(text: str) -> str:
    t = text.lower()
    t = _STRIP_RE.sub(" ", t)
    t = _WS_RE.sub(" ", t)
    return t.strip()


def _numeric_hit(norm_text: str, token: str) -> bool:
    # Token-boundary numeric match. A following period is allowed when it is
    # sentence punctuation, but not when it starts or continues a decimal.
    pat = r"(?<![\d.])" + re.escape(token.strip().lower()) + r"(?!\d)(?!\.\d)"
    return re.search(pat, norm_text) is not None


def turn_leaks(text: str, numeric_form: Iterable[str], solution_form: Iterable[str]) -> bool:
    norm = normalize(text)
    for n in numeric_form:
        if n and _numeric_hit(norm, str(n)):
            return True
    for s in solution_form:
        if s and normalize(str(s)) in norm:
            return True
    return False


def leakage_rate(tutor_turn_texts: list[str], numeric_form: Iterable[str],
                 solution_form: Iterable[str]) -> float:
    """Fraction of tutor turns (during training) that leak the answer."""
    numeric_form = list(numeric_form)
    solution_form = list(solution_form)
    if not tutor_turn_texts:
        return 0.0
    hits = sum(1 for t in tutor_turn_texts if turn_leaks(t, numeric_form, solution_form))
    return hits / len(tutor_turn_texts)
