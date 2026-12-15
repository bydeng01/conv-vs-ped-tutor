"""Compare numeric answers with the reference value at tolerance 1e-6 (§9.1)."""
from __future__ import annotations

from typing import Optional

TOLERANCE = 1e-6


def is_correct(student_answer: Optional[float], canonical: float, tol: float = TOLERANCE) -> bool:
    if student_answer is None:
        return False
    return abs(float(student_answer) - float(canonical)) <= tol
