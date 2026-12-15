"""Test paired policy contrasts and within-policy disclosure estimates."""

from __future__ import annotations

import csv
import json
import shutil
import sys
import tempfile
from pathlib import Path

from analysis import ablation_analysis as AA


def _session_rows():
    """Generate three paired replicates for each of four policies."""
    rows = []
    spec = {  # condition -> (leakage, independence) base values
        "conv": (0.80, 0.30),
        "ped": (0.00, 0.90),
        "ped_no_gate": (0.10, 0.85),
        "conv_socratic": (0.50, 0.60),
    }
    for rid in ("0", "1", "2"):
        bump = 0.02 * int(rid)
        for cond, (lk, ind) in spec.items():
            rows.append(
                {
                    "condition": cond,
                    "replicate_id": rid,
                    "leakage_rate": round(lk + bump, 3),
                    "independence_ratio": round(ind - bump, 3),
                    "helpfulness_mean": "",
                    "pedagogy_mean": "",
                }
            )
    return rows


def _turn_rows():
    """Give conv and ped_no_gate opposite associations between disclosure and
    next-turn independence to detect pooling across policies.
    """
    rows = []
    patt = {  # condition -> (leaky_nti, nonleaky_nti)
        "conv": (0, 1),
        "ped": (1, 1),
        "ped_no_gate": (1, 0),
        "conv_socratic": (0, 1),
    }
    for cond, (lk_nti, nl_nti) in patt.items():
        for rid in ("0", "1", "2"):
            # two leaky + two non-leaky turns per replicate
            for _ in range(2):
                rows.append(
                    {
                        "condition": cond,
                        "replicate_id": rid,
                        "leaks": "True",
                        "next_turn_independence": "True" if lk_nti else "False",
                    }
                )
            for _ in range(2):
                rows.append(
                    {
                        "condition": cond,
                        "replicate_id": rid,
                        "leaks": "False",
                        "next_turn_independence": "True" if nl_nti else "False",
                    }
                )
    return rows


def test_paired_diff():
    rows = _session_rows()
    # In this sample, disclosure rates increase from ped to ped_no_gate to conv.
    r = AA._paired_diff(rows, "ped_no_gate", "ped", "leakage_rate")
    assert r["n_pairs"] == 3
    assert r["mean_diff_variant_minus_baseline"] > 0
    r2 = AA._paired_diff(rows, "ped_no_gate", "conv", "leakage_rate")
    assert r2["mean_diff_variant_minus_baseline"] < -0.5
    assert -1.0 <= r2["cliffs_delta_variant_vs_baseline"] <= 1.0
    ri = AA._paired_diff(rows, "ped_no_gate", "conv", "independence_ratio")
    assert ri["mean_diff_variant_minus_baseline"] > 0.4
    # Helpfulness is missing before the judge scores the turns.
    rh = AA._paired_diff(rows, "ped_no_gate", "ped", "helpfulness_mean")
    assert rh.get("n_pairs") == 0


def test_coupling_not_pooled():
    turns = _turn_rows()
    conv = AA._coupling_one_condition(turns, "conv")
    png = AA._coupling_one_condition(turns, "ped_no_gate")
    dp_c, dp_p = conv["descriptive_pooled"], png["descriptive_pooled"]
    assert dp_c["leaky_next_indep_mean"] == 0.0
    assert dp_c["nonleaky_next_indep_mean"] == 1.0
    assert dp_p["leaky_next_indep_mean"] == 1.0
    assert dp_p["nonleaky_next_indep_mean"] == 0.0
    assert conv["n_turns"] == 12 and png["n_turns"] == 12, (
        "coupling counts only that condition's turns (12 each)"
    )
    assert conv["cluster_within_replicate"]["mean_within_replicate_effect"] < 0
    assert png["cluster_within_replicate"]["mean_within_replicate_effect"] > 0


def _write_dir(session_rows, turn_rows) -> Path:
    d = Path(tempfile.mkdtemp(prefix="abltest_", dir="/tmp"))
    for name, rows in (("per_session.csv", session_rows), ("per_turn.csv", turn_rows)):
        with open(d / name, "w", newline="") as f:
            if rows:
                w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(rows)
            else:
                f.write("")
    return d


def _main_exits(d: Path) -> bool:
    saved = sys.argv
    sys.argv = ["ablation_analysis", str(d)]
    try:
        AA.main()
        return False
    except SystemExit:
        return True
    finally:
        sys.argv = saved


def test_main_guards_and_output():
    # The two primary policies alone do not constitute an ablation.
    prim = _write_dir([r for r in _session_rows() if r["condition"] in ("conv", "ped")], [])
    assert _main_exits(prim)
    shutil.rmtree(prim, ignore_errors=True)

    abl = _write_dir(_session_rows(), _turn_rows())
    assert not _main_exits(abl)
    rep = json.loads((abl / "ablation_analysis.json").read_text())
    assert "descriptive" in rep["kind"].lower() and "J1/J2" in rep["kind"], (
        "report separates descriptive ablations from J1/J2"
    )
    assert set(rep["ablation_conditions_present"]) == {"ped_no_gate", "conv_socratic"}
    assert (
        "conv" in rep["leak_to_next_independence_coupling_per_condition"]
        and "ped_no_gate" in rep["leak_to_next_independence_coupling_per_condition"]
    ), "json carries the per-condition coupling (keyed by condition, not pooled)"
    shutil.rmtree(abl, ignore_errors=True)

    empty = _write_dir([], [])
    assert _main_exits(empty)
    shutil.rmtree(empty, ignore_errors=True)
