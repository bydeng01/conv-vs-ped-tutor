"""Extract the first numeric value after a final-answer marker (§9.1).

A missing marker or unparseable answer counts as incorrect.
"""
from __future__ import annotations

import re
from fractions import Fraction
from typing import Optional

# Capture everything after the marker up to end of line.
_MARKER_RE = re.compile(r"final\s*answer\s*[:\-]?\s*(.+)", re.IGNORECASE)

# Accept decimal numbers and fractions, with an optional sign and dollar symbol.
_VALUE_RE = re.compile(
    r"[-+]?\$?\s*(?:\d+\s*/\s*\d+|\d+\.\d+|\d+)"
)


def extract_final_answer(text: str) -> Optional[float]:
    """Return the marked value, or None if no valid number follows the marker."""
    if not text:
        return None
    m = _MARKER_RE.search(text)
    if not m:
        return None
    tail = m.group(1)
    vm = _VALUE_RE.search(tail)
    if not vm:
        return None
    token = vm.group(0).replace("$", "").replace(" ", "")
    try:
        if "/" in token:
            return float(Fraction(token))
        return float(token)
    except (ValueError, ZeroDivisionError):
        return None


def has_final_marker(text: str) -> bool:
    """Return whether the response contains a parseable marked answer."""
    return extract_final_answer(text) is not None
