"""Compare scientific result blocks in two inference.json files."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

RESULT_BLOCKS = ("verdict", "j1", "j2", "accuracy", "cost_normalized")

# Compare the source numbers directly. Keep verdict labels exact across platforms.
RENDERED_VERDICT_FIELDS = ("effect", "ci", "p")

# Optimizer results near zero can vary across BLAS implementations.
MIXED_EFFECTS_KEY = "mixed_effects"
VARIANCE_KEY = "variance_components"


def _compare(left, right, path: str, failures: list[str], abs_tol: float, rel_tol: float,
             skip_rendered: bool = False, variance_abs_tol: float = 0.0) -> None:
    if isinstance(left, bool) or isinstance(right, bool):
        if left != right:
            failures.append(f"{path}: {left!r} != {right!r}")
        return
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        tol = abs_tol
        if variance_abs_tol and (VARIANCE_KEY in path or MIXED_EFFECTS_KEY in path):
            tol = max(tol, variance_abs_tol)
        if not math.isclose(float(left), float(right), rel_tol=rel_tol, abs_tol=tol):
            failures.append(f"{path}: {left!r} != {right!r}")
        return
    if isinstance(left, dict) and isinstance(right, dict):
        if set(left) != set(right):
            failures.append(f"{path}: keys differ")
            return
        for key in sorted(left):
            if (skip_rendered and key in RENDERED_VERDICT_FIELDS
                    and path.startswith("verdict")):
                continue
            _compare(left[key], right[key], f"{path}.{key}", failures, abs_tol, rel_tol,
                     skip_rendered, variance_abs_tol)
        return
    if isinstance(left, list) and isinstance(right, list):
        if len(left) != len(right):
            failures.append(f"{path}: lengths differ")
            return
        for index, (a, b) in enumerate(zip(left, right)):
            _compare(a, b, f"{path}[{index}]", failures, abs_tol, rel_tol, skip_rendered,
                     variance_abs_tol)
        return
    if left != right:
        failures.append(f"{path}: {left!r} != {right!r}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("expected", type=Path)
    parser.add_argument("actual", type=Path)
    parser.add_argument("--abs-tol", type=float, default=1e-8)
    parser.add_argument("--rel-tol", type=float, default=1e-2)
    parser.add_argument(
        "--science-only", action="store_true",
        help="Compare numerical results and verdicts, ignoring formatted effect, CI and p-value strings.")
    parser.add_argument(
        "--variance-abs-tol", type=float, default=0.03,
        help="Absolute tolerance for mixed-effects outputs in --science-only mode (default 0.03).")
    args = parser.parse_args()
    expected = json.loads(args.expected.read_text())
    actual = json.loads(args.actual.read_text())
    failures: list[str] = []
    for block in RESULT_BLOCKS:
        _compare(expected[block], actual[block], block, failures, args.abs_tol, args.rel_tol,
                 args.science_only,
                 args.variance_abs_tol if args.science_only else 0.0)
    if failures:
        print(f"FAIL: {len(failures)} scientific-result differences")
        for failure in failures[:30]:
            print(f"  {failure}")
        raise SystemExit(1)
    mode = " [science-only: verdict prose not compared]" if args.science_only else ""
    print(
        "PASS inference: verdict, J1, J2, accuracy, and cost-normalized blocks match "
        f"(numeric abs_tol={args.abs_tol:g}, rtol={args.rel_tol:g}){mode}"
    )


if __name__ == "__main__":
    main()
