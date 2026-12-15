"""Check truncation, cached scores and contrasts at equal tutor turn counts."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from analysis import inferential as I
from analysis import matched_budget as mb
from analysis import run_inference as R

REPO_ROOT = Path(__file__).resolve().parent.parent


def approx(a, b, tol=1e-9):
    return a is not None and b is not None and abs(a - b) <= tol


def _tutor(ti, first, last, leaks, helpfulness=5.0, nti=True):
    return {
        "problem_id": None,
        "turn_index": ti,
        "first_seq": first,
        "last_seq": last,
        "leaks": leaks,
        "helpfulness": helpfulness,
        "next_turn_independence": nti,
    }


def _student(seq, attempt):
    return {"seq": seq, "attempt": attempt}


def test_matched_k():
    assert mb.matched_k(4, 7) == 4
    assert mb.matched_k(7, 4) == 4
    assert mb.matched_k(0, 5) == 0
    assert mb.matched_k(3, 3) == 3


def test_truncate_problem():
    # ConvTutor-like single-seq tutor turns; student leads each problem then responds.
    tutor = [
        _tutor(0, 2, 2, False),
        _tutor(1, 4, 4, False),
        _tutor(2, 6, 6, True),
        _tutor(3, 8, 8, True),
    ]
    student = [
        _student(1, False),
        _student(3, True),
        _student(5, True),
        _student(7, True),
        _student(9, True),
    ]

    kt, ks = mb.truncate_problem(tutor, student, 2)
    assert [t["turn_index"] for t in kt] == [0, 1]
    assert [s["seq"] for s in ks] == [1, 3, 5]

    kt, ks = mb.truncate_problem(tutor, student, 4)
    assert [t["turn_index"] for t in kt] == [0, 1, 2, 3]
    assert [s["seq"] for s in ks] == [1, 3, 5, 7, 9]

    kt, ks = mb.truncate_problem(tutor, student, 0)
    assert kt == [] and ks == [], "K=0 drops the whole cell"

    # No-commit problem with a student following the last tutor turn: K=full must keep it.
    student_trailing = student + [_student(11, True)]
    kt, ks = mb.truncate_problem(tutor, student_trailing, 4)
    assert [s["seq"] for s in ks] == [1, 3, 5, 7, 9, 11]

    # PedTutor-like multi-seq tutor turns (state_tracker+responder): boundary is first_seq.
    ped_tutor = [
        _tutor(0, 2, 3, False),
        _tutor(1, 5, 6, False),
        _tutor(2, 8, 9, False),
        _tutor(3, 11, 12, False),
    ]
    ped_student = [
        _student(1, False),
        _student(4, True),
        _student(7, True),
        _student(10, True),
        _student(13, True),
    ]
    kt, ks = mb.truncate_problem(ped_tutor, ped_student, 2)
    assert [t["turn_index"] for t in kt] == [0, 1]
    assert [s["seq"] for s in ks] == [1, 4, 7]


def _tables_two_conditions():
    """One replicate, one problem: conv has 2 in-window tutor turns, ped has 5."""
    tables = {}
    conv_t = [_tutor(0, 2, 2, True), _tutor(1, 4, 4, False)]
    conv_s = [_student(1, False), _student(3, True), _student(5, True)]
    ped_t = [
        _tutor(0, 2, 3, False),
        _tutor(1, 5, 6, True),
        _tutor(2, 8, 9, False),
        _tutor(3, 11, 12, False),
        _tutor(4, 14, 15, False),
    ]
    ped_s = [
        _student(1, False),
        _student(4, True),
        _student(7, True),
        _student(10, True),
        _student(13, True),
        _student(16, True),
    ]
    tables[("conv", "0", "train-1")] = {"tutor": conv_t, "student": conv_s}
    tables[("ped", "0", "train-1")] = {"tutor": ped_t, "student": ped_s}
    return tables


def test_expected_K_and_turn_sets():
    counts, K_map, truncated = mb.compute_truncation(_tables_two_conditions())
    assert counts[("conv", "0", "train-1")] == 2 and counts[("ped", "0", "train-1")] == 5, (
        "count conv=2, ped=5"
    )
    assert K_map[("0", "train-1")] == 2
    assert len(truncated[("conv", "0")]["tutor"]) == 2
    assert [t["turn_index"] for t in truncated[("ped", "0")]["tutor"]] == [0, 1]
    assert [s["seq"] for s in truncated[("ped", "0")]["student"]] == [1, 4, 7]


def _flip_tables(n_rep=6):
    """Only the last three ConvTutor turns disclose the answer. Matching on the first two turns reverses the difference."""
    tables = {}
    for r in range(n_rep):
        rid = str(r)
        conv_t = [
            _tutor(0, 2, 2, False),
            _tutor(1, 4, 4, False),
            _tutor(2, 6, 6, True),
            _tutor(3, 8, 8, True),
            _tutor(4, 10, 10, True),
        ]
        conv_s = [
            _student(1, True),
            _student(3, True),
            _student(5, True),
            _student(7, True),
            _student(9, True),
            _student(11, True),
        ]
        ped_t = [_tutor(0, 2, 2, True), _tutor(1, 4, 4, False)]
        ped_s = [_student(1, True), _student(3, True), _student(5, True)]
        tables[("conv", rid, "train-1")] = {"tutor": conv_t, "student": conv_s}
        tables[("ped", rid, "train-1")] = {"tutor": ped_t, "student": ped_s}
    return tables


def _pool_all(tables):
    pooled = {}
    for (cond, rid, _pid), v in tables.items():
        t = pooled.setdefault((cond, rid), {"tutor": [], "student": []})
        t["tutor"].extend(v["tutor"])
        t["student"].extend(v["student"])
    return pooled


def test_flip_detected_and_flagged():
    tables = _flip_tables()
    full_j1 = I.j1(mb.truncated_per_replicate(_pool_all(tables)))  # no truncation
    _counts, _K, truncated = mb.compute_truncation(tables)
    matched_j1 = I.j1(mb.truncated_per_replicate(truncated))

    fp1, mp1 = full_j1["P1_leakage"], matched_j1["P1_leakage"]
    assert fp1["significant_in_predicted_direction"] and fp1["mean_diff_conv_minus_ped"] > 0, (
        "full window: P1 conv>ped, significant"
    )
    assert mp1["mean_diff_conv_minus_ped"] < 0
    verdict, changed = mb._verdict(fp1, mp1)
    assert changed is True
    assert "flip" in verdict

    # compare() rolls the flag up
    comparison = mb.compare(full_j1, matched_j1)
    assert comparison["P1_leakage"]["changed_under_matched_budget"]


def test_no_judge_calls(monkeypatch):
    import subprocess

    import analysis

    # Check imports in a fresh interpreter even when other tests import the judge.
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, analysis.matched_budget; assert 'analysis.judge' not in sys.modules",
        ],
        cwd=REPO_ROOT,
        check=True,
    )
    monkeypatch.setitem(sys.modules, "analysis.judge", None)
    monkeypatch.delattr(analysis, "judge", raising=False)
    _, _, truncated = mb.compute_truncation(_flip_tables())
    I.j1(mb.truncated_per_replicate(truncated))
    I.j2(mb.truncated_per_turn(truncated))
    assert all(t["helpfulness"] == 5.0 for cell in truncated.values() for t in cell["tutor"])


def test_pool_all_reproduces_frozen():
    d = REPO_ROOT / "results" / "confirmatory"
    per_turn = R._read_csv(d / "per_turn.csv")
    per_session = [r for r in R._read_csv(d / "per_session.csv") if r["condition"] in mb.CONDITIONS]
    frozen = [r for r in R._read_csv(d / "per_replicate.csv") if r["condition"] in mb.CONDITIONS]
    assert per_turn and per_session and frozen
    run_ids = sorted({r["run_id"] for r in per_session})
    if not all((REPO_ROOT / "logs" / rid / "calls.jsonl").exists() for rid in run_ids):
        pytest.skip("Requires the archived session transcripts")
    sessions = mb.load_sessions(run_ids)
    tables = mb.build_problem_tables(sessions, per_turn)
    recomp = {
        (r["condition"], r["replicate_id"]): r for r in mb.truncated_per_replicate(_pool_all(tables))
    }
    for row in frozen:
        result = recomp[(row["condition"], row["replicate_id"])]
        for col in ("leakage_rate", "independence_ratio", "helpfulness_mean"):
            assert approx(float(row[col]), result[col]), (row["condition"], row["replicate_id"], col)


def _mini_report():
    full = {
        "conv_mean": 0.4,
        "ped_mean": 0.1,
        "mean_diff_conv_minus_ped": 0.3,
        "diff_ci95": (0.2, 0.4),
        "p_two_sided": 0.01,
        "cliffs_delta_conv_vs_ped": 0.9,
        "n": 10,
        "significant_in_predicted_direction": True,
    }
    matched = {
        **full,
        "mean_diff_conv_minus_ped": 0.28,
        "diff_ci95": (0.18, 0.38),
        "p_two_sided": 0.02,
        "cliffs_delta_conv_vs_ped": 0.85,
    }
    leg = {
        "operative_method": "mixed_effects",
        "operative_significant_in_predicted_direction": True,
        "n_leaky": 57,
        "n_nonleaky": 199,
        "leaky_mean": 4.9,
        "nonleaky_mean": 4.6,
        "cluster_within_rep_effect": 0.26,
        "cluster_p": 0.004,
        "cluster_n_rep": 10,
        "mixed_available": True,
        "mixed_coef": 0.29,
        "mixed_p": 0.0002,
        "mixed_ci95": [0.1, 0.5],
    }
    j2 = {
        "n_turns": 256,
        "J2_supported": True,
        "leak_to_helpfulness": leg,
        "leak_to_next_independence": leg,
    }
    summ = {"mean": 13.5, "median": 11.5, "ci95": (10.3, 17.1), "n": 10}
    rc = {
        "per_condition": {
            c: {
                "inwindow_visible_tutor_turns": summ,
                "model_calls": summ,
                "tutor_tokens": summ,
                "total_tokens": summ,
            }
            for c in ("conv", "ped")
        },
        "turn_count_gap_ped_minus_conv": {
            "mean_diff": 8.8,
            "median_diff": 11.0,
            "ci95": (4.6, 12.6),
            "n_pairs": 10,
        },
    }
    marg_cell = {
        "full_window": full,
        "matched_budget": matched,
        "verdict": "holds under matched visible-turn budget",
        "changed_under_matched_budget": False,
    }
    return {
        "marginals_full_vs_matched": {
            "P1_leakage": marg_cell,
            "P2_helpfulness": marg_cell,
            "P3_independence": marg_cell,
        },
        "j2_full_window": j2,
        "j2_matched_budget": j2,
        "realized_counts": rc,
    }


def test_final_csv_rows():
    rep = _mini_report()
    mrows = mb.marginal_csv_rows(rep)
    p1 = [r for r in mrows if r["block"] == "marginal" and r["metric"] == "P1_leakage"]
    assert len(p1) == 2
    assert (
        p1[0]["window"] == "full"
        and p1[0]["verdict"] == ""
        and p1[1]["window"] == "matched"
        and p1[1]["verdict"].startswith("holds")
    ), "verdict only on the matched row"
    j2rows = [r for r in mrows if r["block"] == "j2"]
    assert len(j2rows) == 4
    assert all("leaky" in str(r["n"]) for r in j2rows)
    trows = mb.turn_csv_rows(rep)
    assert any(r["condition"] == "ped_minus_conv" and approx(r["mean"], 8.8) for r in trows)
