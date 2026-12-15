"""Check policy-adjusted models against the published estimates."""

from __future__ import annotations

import json
import math
import platform
from pathlib import Path

import pandas as pd
import pytest

from analysis import condition_adjusted_sensitivity as S

REPO_ROOT = Path(__file__).resolve().parent.parent

EXPECTED = {
    "sonnet": {
        "helpfulness": (0.5002182459393254, 9.643784879152811e-10),
        "next_turn_independence": (-0.3015182405213561, 7.424513053934483e-06),
    },
    "gpt": {
        "helpfulness": (-0.04058210052078997, 0.5635118854628991),
        "next_turn_independence": (-0.29475489235139385, 1.6650724920614195e-06),
    },
    "gemini": {
        "helpfulness": (0.053163645061076265, 0.20803433427545726),
        "next_turn_independence": (-0.6036559999755627, 1.9883126786598337e-19),
    },
}

ALPHA = 0.05


def _pinned_environment() -> tuple[bool, str]:
    """Exact mixed model estimates depend on the platform and BLAS implementation."""
    recorded = json.loads((REPO_ROOT / "artifact" / "pinned-environment.json").read_text())
    want_os = recorded["analysis_hardware"]["operating_system"]
    system = platform.system()
    if system == "Darwin":
        system = f"macOS {platform.mac_ver()[0]}"
    have_os = f"{system} {platform.machine()}"
    if have_os != want_os:
        return False, f"checkpoints were fit on {want_os}, running on {have_os}"
    want_py = recorded["python"]
    have_py = platform.python_version()
    if have_py != want_py:
        return False, f"Python {want_py} pinned, running {have_py}"
    import importlib.metadata as md

    for name, want in sorted(recorded["packages"].items()):
        try:
            have = md.version(name)
        except md.PackageNotFoundError:
            return False, f"{name} not installed (pinned {want})"
        if have != want:
            return False, f"{name} {want} pinned, running {have}"
    return True, ""


def _minimal_frame() -> pd.DataFrame:
    rows = []
    for condition in ("conv", "ped"):
        for replicate in (0, 1):
            for problem in ("p1", "p2"):
                rows.append(
                    {
                        "condition": condition,
                        "replicate_id": replicate,
                        "problem_id": problem,
                        "leaks": replicate == 0,
                        "helpfulness": 4.0,
                        "next_turn_independence": replicate == 1,
                    }
                )
    return pd.DataFrame(rows)


def test_formula_and_model_structure_are_frozen() -> None:
    assert S.FORMULA_TEMPLATE == "{outcome} ~ leaks_i + C(condition)"
    assert S.VC_FORMULA == {"replicate": "0 + C(replicate_id)", "problem": "0 + C(problem_id)"}
    assert S.ELIGIBLE_CONDITIONS == ("conv", "ped")
    assert S.J2_OPTIMIZERS == ["lbfgs", "bfgs", "cg", "powell"]


def test_cold_rows_are_excluded_not_fit() -> None:
    frame = _minimal_frame()
    cold = frame.iloc[[0]].copy()
    cold["condition"] = "cold"
    prepared, audit = S.prepare_data(pd.concat([frame, cold], ignore_index=True))
    assert set(prepared["condition"]) == {"conv", "ped"}
    assert len(prepared) == len(frame)
    assert audit["excluded_condition_counts"] == {"cold": 1}


def test_missing_required_values_are_rejected() -> None:
    for column in sorted(S.REQUIRED_COLUMNS):
        frame = _minimal_frame()
        frame[column] = frame[column].astype(object)
        frame.loc[0, column] = None
        try:
            S.prepare_data(frame)
        except ValueError:
            rejected = True
        else:
            rejected = False
        assert rejected, f"missing {column} rejected"


def test_regression_checkpoints_portable() -> None:
    """Allow numerical differences across platforms and check significance and direction."""
    report = S.analyze()
    for base, models in EXPECTED.items():
        for outcome, (coefficient, p_value) in models.items():
            actual = report["results"][base]["models"][outcome]
            assert actual["converged"] is True, f"{base} {outcome} converged"
            assert math.isclose(actual["coefficient"], coefficient, abs_tol=0.05), (
                f"{base} {outcome} coefficient within abs_tol=0.05 ({coefficient:+.4f})"
            )
            assert (actual["p_value"] < ALPHA) == (p_value < ALPHA), (
                f"{base} {outcome} same significance verdict at alpha={ALPHA}"
            )
            if p_value < ALPHA:
                assert (actual["coefficient"] > 0) == (coefficient > 0), (
                    f"{base} {outcome} coefficient sign preserved"
                )


def test_regression_checkpoints_in_pinned_environment() -> None:
    pinned, why = _pinned_environment()
    if not pinned:
        pytest.skip(why)
    report = S.analyze()
    for base, models in EXPECTED.items():
        for outcome, (coefficient, p_value) in models.items():
            actual = report["results"][base]["models"][outcome]
            assert math.isclose(actual["coefficient"], coefficient, abs_tol=1e-6), (
                f"{base} {outcome} coefficient abs_tol=1e-6"
            )
            assert math.isclose(actual["p_value"], p_value, rel_tol=1e-3, abs_tol=1e-12), (
                f"{base} {outcome} p-value rtol=1e-3 abs_tol=1e-12"
            )


def test_output_is_additive() -> None:
    assert S.DEFAULT_OUTPUT == Path("results/condition_adjusted_sensitivity/analysis.json")
    assert S.DEFAULT_LATEX_OUTPUT == Path("results/condition_adjusted_sensitivity/values.tex")
