"""Test agreement, paired comparisons and alignment of ratings across judges."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import tempfile
from pathlib import Path

import pytest

import analysis.compare_judges as C
from artifact import verify_artifact as V

SOURCE_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(autouse=True)
def comparison_files(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "REPO_ROOT", tmp_path)


def _detail(turns, mean_key):
    by_run = {}
    for t in turns:
        by_run.setdefault(t["run_id"], []).append(t)
    runs = []
    for run_id, ts in by_run.items():
        means = [t["overall_mean"] for t in ts]
        runs.append(
            {
                "run_id": run_id,
                "condition": ts[0]["condition"],
                "replicate_id": ts[0]["replicate_id"],
                mean_key: sum(means) / len(means),
                "n_turns": len(ts),
                "turns": ts,
            }
        )
    return {"runs": runs}


def _dialogue_hash(run_id, pid, ti) -> str:
    """Use a stable digest for each synthetic turn."""
    return hashlib.sha256(f"{run_id}|{pid}|{ti}".encode()).hexdigest()


def _turn(run_id, cond, rep, pid, ti, values):
    import statistics

    return {
        "run_id": run_id,
        "condition": cond,
        "replicate_id": str(rep),
        "problem_id": pid,
        "turn_index": ti,
        "overall_mean": sum(values) / len(values),
        "overall_var": statistics.variance(values) if len(values) > 1 else 0,
        "overall_values": values,
        "n_valid": len(values),
        "dialogue_sha256": _dialogue_hash(run_id, pid, ti),
    }


def write_run_state(gpt_dir: Path, stamps: dict, *, state="complete", complete=True):
    """Mark a fixture as a completed scoring run."""
    (gpt_dir / "run_state.json").write_text(
        json.dumps(
            {"state": state, "complete": complete, "reps": 3, "cache_stamps": stamps, "backend": "live"}
        )
    )


def write_input_manifest(gpt_dir: Path, grid, base: str, overrides: dict | None = None):
    """Mirror the runner's frozen input_manifest.jsonl. `overrides` maps
    (run_id, problem_id, turn_index) -> replacement dialogue_sha256."""
    overrides = overrides or {}
    lines = []
    for cond, rep, pid, ti in grid:
        rid = f"{base}-{cond}-r{rep}"
        key = (rid, pid, ti)
        lines.append(
            json.dumps(
                {
                    "run_id": rid,
                    "condition": cond,
                    "replicate_id": str(rep),
                    "problem_id": pid,
                    "turn_index": ti,
                    "dialogue_sha256": overrides.get(key, _dialogue_hash(rid, pid, ti)),
                }
            )
        )
    (gpt_dir / "input_manifest.jsonl").write_text("\n".join(lines) + "\n")


def build_base(root: Path, base: str, opus_fn, gpt_fn, leak_fn):
    """Write opus + gpt {helpfulness,pedagogy}_detail.json and per_turn.csv for a base.
    opus_fn/gpt_fn(cond, rep, pid, ti) -> list of 3 int rep values; leak_fn -> bool."""
    opus_dir = root / f"opus_{base}"
    gpt_dir = root / f"gpt_{base}"
    opus_dir.mkdir(parents=True, exist_ok=True)
    gpt_dir.mkdir(parents=True, exist_ok=True)
    grid = [
        (cond, rep, pid, ti)
        for cond in ("conv", "ped")
        for rep in range(4)
        for pid in ("p1", "p2", "p3")
        for ti in (0,)
    ]
    stamps = {}
    for inst, mean_key in (("helpfulness", "helpfulness_mean"), ("pedagogy", "pedagogy_mean")):
        opus_turns, gpt_turns = [], []
        for cond, rep, pid, ti in grid:
            rid = f"{base}-{cond}-r{rep}"
            opus_turns.append(_turn(rid, cond, rep, pid, ti, opus_fn(inst, cond, rep, pid, ti)))
            gpt_turns.append(_turn(rid, cond, rep, pid, ti, gpt_fn(inst, cond, rep, pid, ti)))
        (opus_dir / f"{inst}_detail.json").write_text(json.dumps(_detail(opus_turns, mean_key)))
        stamps[inst] = {
            "instrument": inst,
            "backend": "live",
            "reps": 3,
            "returned_model": "gpt-5.6-sol",
            "seed_policy": "unseeded",
            "plan_freeze": f"stand-in-{base}",
        }
        (gpt_dir / f"{inst}_detail.json").write_text(
            json.dumps({**_detail(gpt_turns, mean_key), "stamp": stamps[inst]})
        )
    write_run_state(gpt_dir, stamps)
    write_input_manifest(gpt_dir, grid, base)
    with open(opus_dir / "per_turn.csv", "w", newline="") as f:
        w = csv.DictWriter(
            f, fieldnames=["condition", "replicate_id", "problem_id", "turn_index", "leaks"]
        )
        w.writeheader()
        for cond, rep, pid, ti in grid:
            w.writerow(
                {
                    "condition": cond,
                    "replicate_id": rep,
                    "problem_id": pid,
                    "turn_index": ti,
                    "leaks": leak_fn(cond, rep, pid, ti),
                }
            )
    return str(opus_dir.relative_to(C.REPO_ROOT)), str(gpt_dir.relative_to(C.REPO_ROOT))


def opus_ratings(inst, cond, rep, pid, ti):
    return [4, 4, 4] if cond == "conv" else [3, 3, 3]


def gpt_ratings(inst, cond, rep, pid, ti):
    # Vary scores across replicate and problem so the mixed model has residual variance.
    wobble = (rep + {"p1": 0, "p2": 1, "p3": 2}[pid]) % 3 == 0
    if cond == "conv":
        return [3, 4, 4] if wobble else [3, 4, 3]  # median 4 or 3
    return [4, 5, 5] if wobble else [4, 4, 5]  # median 5 or 4


def test_quadratic_weighted_kappa():
    assert abs(C.quadratic_weighted_kappa([1, 2, 3, 4, 5], [1, 2, 3, 4, 5]) - 1.0) < 1e-9
    k = C.quadratic_weighted_kappa([1, 2, 4, 5], [5, 4, 2, 1])
    assert k < -0.5
    k2 = C.quadratic_weighted_kappa([1, 2, 3, 4, 5, 5, 4, 3, 2, 1], [1, 2, 3, 4, 5, 4, 5, 3, 1, 2])
    assert 0.7 < k2 <= 1.0


def test_holm():
    rows = C.holm([("a", 0.01), ("b", 0.04), ("c", 0.03)])
    adj = {r["label"]: round(r["p_holm"], 4) for r in rows}
    assert math.isclose(adj["a"], 0.03, abs_tol=1e-9)
    assert math.isclose(adj["c"], 0.06, abs_tol=1e-9)
    assert math.isclose(adj["b"], 0.06, abs_tol=1e-9)
    assert [r["label"] for r in rows] == ["a", "b", "c"]
    assert C.holm([("a", 0.05 / 3), ("b", 0.9), ("c", 0.9)])[0]["significant_holm_0.05"] is True


@pytest.mark.parametrize(
    "p_values",
    [
        (0.04, None, None),
        (0.04, float("nan"), 0.5),
        (0.04, float("inf"), 0.5),
        (0.01, 0.02),
        (0.01, 0.02, 0.03, 0.04),
    ],
)
def test_holm_rejects_invalid_families(p_values):
    with pytest.raises(SystemExit):
        C.holm(list(zip("abcd", p_values)))


def test_holm_family_size_is_fixed_at_three():
    rows = C.holm([("a", 0.01), ("b", 0.9), ("c", 0.9)])
    assert math.isclose(rows[0]["p_holm"], 0.03, abs_tol=1e-12)
    assert all(r["family_size"] == 3 for r in rows)


def test_median_and_rep_order_invariance():
    assert C._median_int([5, 3, 4]) == 4
    assert C._median_int([5, 3, 4]) == C._median_int([3, 4, 5]) == C._median_int([4, 5, 3])


def test_agreement_on_fixture():
    # records where GPT = Opus + 1 (constant scale shift): perfect rank corr, signed diff +1
    recs = [
        {
            "run_id": "r",
            "condition": "conv",
            "replicate_id": "0",
            "problem_id": "p",
            "turn_index": i,
            "leaks_i": 0.0,
            "opus_mean": float(m),
            "gpt_mean": float(m + 1 if m < 5 else 5),
            "opus_median": float(m),
            "gpt_median": float(min(5, m + 1)),
            "opus_var": 0.0,
            "gpt_var": 0.0,
            "opus_n_valid": 3,
            "gpt_n_valid": 3,
            "opus_values": [m, m, m],
            "gpt_values": [min(5, m + 1)] * 3,
        }
        for i, m in enumerate([1, 2, 3, 4, 1, 2, 3, 4])
    ]
    a = C.agreement_metrics(recs, "helpfulness")
    assert a["spearman_of_per_turn_means"] > 0.99
    assert math.isclose(a["mean_signed_diff_gpt_minus_opus"], 1.0)
    assert a["exact_agreement_on_medians"] == 0.0
    assert a["within_one_agreement_on_medians"] == 1.0
    assert a["valid_rep_rate_opus"] == 1.0 and a["valid_rep_rate_gpt"] == 1.0, (
        "valid-rep rate reported for both judges"
    )


def test_load_aligned_and_rep_order_invariance():
    with tempfile.TemporaryDirectory(dir=C.REPO_ROOT) as td:
        root = Path(td)

        def opus_fn(inst, cond, rep, pid, ti):
            base = 4 if cond == "conv" else 3
            return [base, base, min(5, base + (rep % 2))]

        def gpt_fn(inst, cond, rep, pid, ti):
            base = 3 if cond == "conv" else 4
            return [base, base, base + 1]

        odir, gdir = build_base(root, "sonnet", opus_fn, gpt_fn, lambda c, r, p, t: r % 2 == 0)
        recs = C.load_aligned("sonnet", odir, gdir, "helpfulness")
        assert len(recs) == 24
        assert all(r["leaks_i"] in (0.0, 1.0) for r in recs)
        m1 = C.agreement_metrics(recs, "helpfulness")

        # Change only the order of the GPT repetitions.
        gpt_path = C.REPO_ROOT / gdir / "helpfulness_detail.json"
        blob = json.loads(gpt_path.read_text())
        for run in blob["runs"]:
            for t in run["turns"]:
                t["overall_values"].reverse()
        gpt_path.write_text(json.dumps(blob))
        recs2 = C.load_aligned("sonnet", odir, gdir, "helpfulness")
        m2 = C.agreement_metrics(recs2, "helpfulness")
        assert m1["quadratic_weighted_kappa_on_medians"] == m2["quadratic_weighted_kappa_on_medians"]
        assert m1["spearman_of_per_turn_means"] == m2["spearman_of_per_turn_means"]


def test_interaction_and_dod_and_formula():
    with tempfile.TemporaryDirectory(dir=C.REPO_ROOT) as td:
        root = Path(td)

        def gpt_fn(inst, cond, rep, pid, ti):
            leak = rep % 2 == 0
            bump = 1 if leak else 0
            base = 3 if cond == "conv" else 4
            # Add residual variation without changing the one-point leakage effect.
            wob = -1 if (rep + {"p1": 0, "p2": 1, "p3": 2}[pid]) % 3 == 0 else 0
            m = max(1, base + bump + wob)
            return [m, m, m]

        odir, gdir = build_base(root, "sonnet", opus_ratings, gpt_fn, lambda c, r, p, t: r % 2 == 0)
        recs = C.load_aligned("sonnet", odir, gdir, "helpfulness")
        inter = C.interaction_models(recs, "helpfulness")
        assert inter["raw"].get("formula") == "score_difference ~ leaks_i + C(condition)"
        assert inter["raw"].get("available") and inter["raw"].get("converged"), (
            "raw interaction fit is available and converged"
        )
        assert set(("coef", "se", "p", "ci95")) <= set(inter["raw"]["judge_x_leakage_leaks_i"])
        assert "coef" in inter["raw"]["judge_x_policy_condition_ped"]
        assert inter["standardized_within_judge_and_base"].get("available")
        dod = C.difference_of_differences(recs, "helpfulness")
        assert dod["n_replicates"] == 4
        assert "mean_dod" in dod and "dod_ci95" in dod and "p_two_sided" in dod, (
            "DoD reports mean, CI, and signed-rank p"
        )


def test_compare_end_to_end_and_same_family():
    with tempfile.TemporaryDirectory(dir=C.REPO_ROOT) as td:
        root = Path(td)

        of, gf = opus_ratings, gpt_ratings

        pairs = []
        for base in ("sonnet", "gpt", "gemini"):
            odir, gdir = build_base(root, base, of, gf, lambda c, r, p, t: r % 2 == 0)
            (C.REPO_ROOT / gdir / "policy_adjusted.json").write_text(
                json.dumps(
                    {
                        "models": {
                            "helpfulness": {"p_value": 0.2 if base != "gpt" else 0.9, "converged": True}
                        }
                    }
                )
            )
            pairs.append((base, odir, gdir))
        import shutil

        out = Path(C.REPO_ROOT) / "results/judge_robustness/gpt-5.6-sol/_test_cmp/comparison"
        if out.parent.exists():
            shutil.rmtree(out.parent)
        report = C.compare(pairs, out, seed=0)
        assert (out / "comparison.json").is_file()
        assert report["epistemic_status"] == "post hoc judge robustness"
        assert (
            report["per_base"]["gpt"]["same_family"] is True
            and report["per_base"]["gpt"]["same_family_robustness_judge"] is True
        ), "gpt base flagged same-family (robustness judge)"
        assert report["per_base"]["sonnet"]["same_family"] is False
        assert report["per_base"]["sonnet"]["same_family_primary_judge"] is True
        assert (
            report["same_family_flag"]["robustness_judge"]["base"] == "gpt"
            and report["same_family_flag"]["primary_judge"]["base"] == "sonnet"
        ), "judge family overlaps match the tutor models"
        n = report["same_family_sensitivity_sonnet_gemini_only"]["helpfulness"]["agreement"]["n_turns"]
        assert n == 48
        overall_n = report["overall_pooled_descriptive"]["helpfulness"]["agreement"]["n_turns"]
        assert overall_n == 72
        fams = report["holm_families"]
        assert set(k for k in fams if k not in ("note", "declared_family_size")) == {
            "family_A_policy_adjusted_leakage_slopes_helpfulness",
            "family_B_judge_x_leakage_interactions_helpfulness",
            "family_C_judge_x_condition_interactions_helpfulness",
        }
        assert all(
            "p_raw" in r and "p_holm" in r
            for r in fams["family_A_policy_adjusted_leakage_slopes_helpfulness"]
        )
        assert fams["declared_family_size"] == 3 and all(
            r["family_size"] == 3
            for fam in (
                "family_A_policy_adjusted_leakage_slopes_helpfulness",
                "family_B_judge_x_leakage_interactions_helpfulness",
                "family_C_judge_x_condition_interactions_helpfulness",
            )
            for r in fams[fam]
        ), "every family is corrected against the declared size of three"
        shutil.rmtree(out.parent)


def test_guards_namespace_and_provenance():
    for canonical in ("results/confirmatory", "results/ablation", "results/anything"):
        with pytest.raises(SystemExit):
            C._enforce_namespace(C.REPO_ROOT / canonical)
    C._enforce_namespace(C.REPO_ROOT / "results/judge_robustness/gpt-5.6-sol/comparison")

    with tempfile.TemporaryDirectory(dir=C.REPO_ROOT) as td:
        root = Path(td)
        of = lambda i, c, r, p, t: [4, 4, 4]
        gf = lambda i, c, r, p, t: [3, 4, 3]
        odir, gdir = build_base(root, "sonnet", of, gf, lambda c, r, p, t: r % 2 == 0)
        gpath = C.REPO_ROOT / gdir / "helpfulness_detail.json"
        blob = json.loads(gpath.read_text())
        blob["backend"] = "mock"
        blob["score_source"] = "MOCK synthetic -- DO NOT REPORT"
        gpath.write_text(json.dumps(blob))
        with pytest.raises(SystemExit):
            C.load_aligned("sonnet", odir, gdir, "helpfulness")


_FIXTURE_GRID = [
    (cond, rep, pid, ti)
    for cond in ("conv", "ped")
    for rep in range(4)
    for pid in ("p1", "p2", "p3")
    for ti in (0,)
]


def _rewrite_manifest(gpt_dir: Path, base: str, overrides: dict):
    write_input_manifest(gpt_dir, _FIXTURE_GRID, base, overrides)


def test_dialogue_manifest_binding_is_mandatory():
    of = lambda i, c, r, p, t: [4, 4, 4]
    gf = lambda i, c, r, p, t: [3, 4, 3]
    fresh = lambda root: build_base(root, "sonnet", of, gf, lambda c, r, p, t: r % 2 == 0)

    with tempfile.TemporaryDirectory(dir=C.REPO_ROOT) as td:
        odir, gdir = fresh(Path(td))
        (C.REPO_ROOT / gdir / "input_manifest.jsonl").unlink()
        with pytest.raises(SystemExit):
            C.load_aligned("sonnet", odir, gdir, "helpfulness")

    with tempfile.TemporaryDirectory(dir=C.REPO_ROOT) as td:
        odir, gdir = fresh(Path(td))
        gpath = C.REPO_ROOT / gdir / "helpfulness_detail.json"
        blob = json.loads(gpath.read_text())
        for run in blob["runs"]:
            for t in run["turns"]:
                t.pop("dialogue_sha256", None)
        gpath.write_text(json.dumps(blob))
        with pytest.raises(SystemExit):
            C.load_aligned("sonnet", odir, gdir, "helpfulness")

    with tempfile.TemporaryDirectory(dir=C.REPO_ROOT) as td:
        odir, gdir = fresh(Path(td))
        man = C.REPO_ROOT / gdir / "input_manifest.jsonl"
        man.write_text("\n".join(man.read_text().splitlines()[:5]) + "\n")
        with pytest.raises(SystemExit):
            C.load_aligned("sonnet", odir, gdir, "helpfulness")

    with tempfile.TemporaryDirectory(dir=C.REPO_ROOT) as td:
        odir, gdir = fresh(Path(td))
        first = _FIXTURE_GRID[0]
        rid = f"sonnet-{first[0]}-r{first[1]}"
        _rewrite_manifest(C.REPO_ROOT / gdir, "sonnet", {(rid, first[2], first[3]): ""})
        with pytest.raises(SystemExit):
            C.load_aligned("sonnet", odir, gdir, "helpfulness")

    assert "gpt/input_manifest.jsonl" in C.REQUIRED_INPUT_LABELS
    with tempfile.TemporaryDirectory(dir=C.REPO_ROOT) as td:
        odir, gdir = fresh(Path(td))
        labels = C._consumed_input_paths("sonnet", odir, gdir)
        assert "gpt/input_manifest.jsonl" in labels
    assert "gpt/input_manifest.jsonl" in V.REQUIRED_COMPARISON_INPUTS


def test_alignment_guards():
    of = lambda i, c, r, p, t: [4, 4, 4]
    gf = lambda i, c, r, p, t: [3, 4, 3]

    def fresh(root):
        return build_base(root, "sonnet", of, gf, lambda c, r, p, t: r % 2 == 0)

    with tempfile.TemporaryDirectory(dir=C.REPO_ROOT) as td:
        odir, gdir = fresh(Path(td))
        gpath = C.REPO_ROOT / gdir / "helpfulness_detail.json"
        blob = json.loads(gpath.read_text())
        blob["runs"][0]["turns"][0]["condition"] = "ped"  # mislabel one GPT turn
        gpath.write_text(json.dumps(blob))
        try:
            C.load_aligned("sonnet", odir, gdir, "helpfulness")
            ok = False
        except SystemExit:
            ok = True
        assert ok, "condition/replicate mismatch between judges aborts"

    with tempfile.TemporaryDirectory(dir=C.REPO_ROOT) as td:
        odir, gdir = fresh(Path(td))
        gpath = C.REPO_ROOT / gdir / "helpfulness_detail.json"
        blob = json.loads(gpath.read_text())
        t0 = blob["runs"][0]["turns"][0]
        t0["dialogue_sha256"] = "a" * 64
        gpath.write_text(json.dumps(blob))
        # Keep coverage unchanged and replace only one digest.
        _rewrite_manifest(
            C.REPO_ROOT / gdir, "sonnet", {(t0["run_id"], t0["problem_id"], t0["turn_index"]): "b" * 64}
        )
        try:
            C.load_aligned("sonnet", odir, gdir, "helpfulness")
            ok = False
        except SystemExit:
            ok = True
        assert ok, "GPT dialogue hash disagreeing with the input manifest aborts"

    with tempfile.TemporaryDirectory(dir=C.REPO_ROOT) as td:
        odir, gdir = fresh(Path(td))
        pt = C.REPO_ROOT / odir / "per_turn.csv"
        rows = pt.read_text().splitlines()
        pt.write_text("\n".join([rows[0]] + rows[2:]) + "\n")  # drop one leakage row
        try:
            C.load_aligned("sonnet", odir, gdir, "helpfulness")
            ok = False
        except SystemExit:
            ok = True
        assert ok, "missing leakage join aborts (never silently dropped)"


def test_degraded_analysis_blocks_the_comparison():
    import shutil

    of, gf = opus_ratings, gpt_ratings
    out = C.REPO_ROOT / "results/judge_robustness/gpt-5.6-sol/_test_degraded/comparison"

    def run(mutate=None, drop_policy_for=None):
        if out.parent.exists():
            shutil.rmtree(out.parent)
        with tempfile.TemporaryDirectory(dir=C.REPO_ROOT) as td:
            pairs = []
            for base in ("sonnet", "gpt", "gemini"):
                odir, gdir = build_base(Path(td), base, of, gf, lambda c, r, p, t: r % 2 == 0)
                if base != drop_policy_for:
                    (C.REPO_ROOT / gdir / "policy_adjusted.json").write_text(
                        json.dumps({"models": {"helpfulness": {"p_value": 0.2, "converged": True}}})
                    )
                if mutate:
                    mutate(base, C.REPO_ROOT / gdir)
                pairs.append((base, odir, gdir))
            try:
                C.compare(pairs, out, seed=0)
                return True
            except SystemExit:
                return False
            finally:
                if out.parent.exists():
                    shutil.rmtree(out.parent)

    assert run()
    assert not run(drop_policy_for="gemini")

    def null_p(base, gdir):
        if base == "gpt":
            (gdir / "policy_adjusted.json").write_text(
                json.dumps({"models": {"helpfulness": {"p_value": None, "converged": True}}})
            )

    assert not run(null_p)

    def nan_p(base, gdir):
        if base == "sonnet":
            (gdir / "policy_adjusted.json").write_text(
                '{"models": {"helpfulness": {"p_value": NaN, "converged": true}}}'
            )

    assert not run(nan_p)

    # A failed fit can still return a small, finite p-value.
    def not_converged(base, gdir):
        if base == "gemini":
            (gdir / "policy_adjusted.json").write_text(
                json.dumps({"models": {"helpfulness": {"p_value": 0.012, "converged": False}}})
            )

    assert not run(not_converged)

    def no_converged_key(base, gdir):
        if base == "gpt":
            (gdir / "policy_adjusted.json").write_text(
                json.dumps({"models": {"helpfulness": {"p_value": 0.2}}})
            )

    assert not run(no_converged_key)

    def fit_error(base, gdir):
        if base == "sonnet":
            (gdir / "policy_adjusted.json").write_text(
                json.dumps({"models": {"helpfulness": {"error": "fit failed: LinAlgError"}}})
            )

    assert not run(fit_error)


@pytest.mark.parametrize(
    "raw",
    [
        {"available": True, "converged": False, "judge_x_leakage_leaks_i": {"p": 0.04}},
        {"available": True, "error": "fit failed: LinAlgError"},
        {"available": False, "error": "statsmodels import failed"},
    ],
)
def test_interaction_requires_valid_fit(raw):
    report = {"sonnet": {"instruments": {"helpfulness": {"interaction": {"raw": raw}}}}}
    with pytest.raises(SystemExit):
        C._interaction_p("sonnet", report, "judge_x_leakage_leaks_i", "family_B")


def test_requires_current_complete_promoted_outputs():
    of = lambda i, c, r, p, t: [4, 4, 4]  # noqa: E731
    gf = lambda i, c, r, p, t: [3, 4, 3]  # noqa: E731

    def aligned_ok(mutate):
        with tempfile.TemporaryDirectory(dir=C.REPO_ROOT) as td:
            odir, gdir = build_base(Path(td), "sonnet", of, gf, lambda c, r, p, t: r % 2 == 0)
            mutate(C.REPO_ROOT / gdir)
            try:
                C.load_aligned("sonnet", odir, gdir, "helpfulness")
                return True
            except SystemExit:
                return False

    assert aligned_ok(lambda d: None)
    assert not aligned_ok(lambda d: (d / "run_state.json").unlink())

    def half_promoted(d):
        blob = json.loads((d / "run_state.json").read_text())
        blob.update(state="scoring", complete=False)
        (d / "run_state.json").write_text(json.dumps(blob))

    assert not aligned_ok(half_promoted)

    def stamp_drift(d):
        blob = json.loads((d / "helpfulness_detail.json").read_text())
        blob["stamp"] = {**blob["stamp"], "returned_model": "gpt-5.6-sol-OTHER"}
        (d / "helpfulness_detail.json").write_text(json.dumps(blob))

    assert not aligned_ok(stamp_drift)

    def cache_rescored(d):
        (d / "cache").mkdir(exist_ok=True)
        (d / "cache" / "helpfulness_cache.json").write_text(
            json.dumps(
                {
                    "stamp": {"instrument": "helpfulness", "returned_model": "gpt-5.6-sol-LATER"},
                    "entries": {},
                }
            )
        )

    assert not aligned_ok(cache_rescored)

    def cache_matching(d):
        stamp = json.loads((d / "helpfulness_detail.json").read_text())["stamp"]
        (d / "cache").mkdir(exist_ok=True)
        (d / "cache" / "helpfulness_cache.json").write_text(json.dumps({"stamp": stamp, "entries": {}}))

    assert aligned_ok(cache_matching)


def test_failed_comparison_leaves_no_publishable_report(monkeypatch):
    import shutil

    of, gf = opus_ratings, gpt_ratings
    out = C.REPO_ROOT / "results/judge_robustness/gpt-5.6-sol/_t_cmp_tx/comparison"
    if out.parent.exists():
        shutil.rmtree(out.parent)

    def build(td, degrade=None):
        pairs = []
        for base in ("sonnet", "gpt", "gemini"):
            odir, gdir = build_base(Path(td), base, of, gf, lambda c, r, p, t: r % 2 == 0)
            (C.REPO_ROOT / gdir / "policy_adjusted.json").write_text(
                json.dumps({"models": {"helpfulness": {"p_value": 0.2, "converged": True}}})
            )
            if degrade:
                degrade(base, C.REPO_ROOT / gdir)
            pairs.append((base, odir, gdir))
        return pairs

    with tempfile.TemporaryDirectory(dir=C.REPO_ROOT) as td:
        C.compare(build(td), out, seed=0)
        assert (out / "comparison.json").is_file()
        state = json.loads((out / "run_state.json").read_text())
        assert state["state"] == "complete" and state["complete"] is True, (
            "comparison run_state is marked complete"
        )
        assert state["comparison_sha256"] == C._sha256_file(out / "comparison.json")
        assert set(state["inputs"]) == {"sonnet", "gpt", "gemini"}
        assert all(set(C.REQUIRED_INPUT_LABELS) <= set(v["files"]) for v in state["inputs"].values())
        assert not any(out.glob("tmp.staging.*"))
        first = (out / "comparison.json").read_text()

    def non_converged(base, gdir):
        if base == "gemini":
            (gdir / "policy_adjusted.json").write_text(
                json.dumps({"models": {"helpfulness": {"p_value": 0.012, "converged": False}}})
            )

    with tempfile.TemporaryDirectory(dir=C.REPO_ROOT) as td:
        try:
            C.compare(build(td, degrade=non_converged), out, seed=0)
            failed = False
        except SystemExit:
            failed = True
        assert failed, "the degraded recomputation is refused"
        assert not (out / "comparison.json").is_file()
        state2 = json.loads((out / "run_state.json").read_text())
        assert state2["state"] == "failed" and state2["complete"] is False, (
            "comparison run_state reports the failure"
        )
        assert not any(out.glob("tmp.staging.*"))

    monkeypatch.setattr(V, "ROOT", C.REPO_ROOT)
    with tempfile.TemporaryDirectory(dir=C.REPO_ROOT) as td:
        C.compare(build(td), out, seed=0)
        root = out.parent
        assert V.comparison_failures(root) == []
        (out / "run_state.json").unlink()
        assert V.comparison_failures(root) != []
        C.compare(build(td), out, seed=0)
        (out / "comparison.json").write_text(first + "\n")  # tamper after publication
        assert V.comparison_failures(root) != []
    shutil.rmtree(out.parent)


def test_source_mutation_during_comparison_blocks_publication(monkeypatch):
    import shutil

    of, gf = opus_ratings, gpt_ratings
    out = C.REPO_ROOT / "results/judge_robustness/gpt-5.6-sol/_t_mutate/comparison"
    shutil.rmtree(out.parent, ignore_errors=True)

    with tempfile.TemporaryDirectory(dir=C.REPO_ROOT) as td:
        pairs = []
        for base in ("sonnet", "gpt", "gemini"):
            odir, gdir = build_base(Path(td), base, of, gf, lambda c, r, p, t: r % 2 == 0)
            (C.REPO_ROOT / gdir / "policy_adjusted.json").write_text(
                json.dumps({"models": {"helpfulness": {"p_value": 0.2, "converged": True}}})
            )
            pairs.append((base, odir, gdir))

        assert set(C.REQUIRED_INPUT_LABELS) <= set(C._consumed_input_paths(*pairs[0]))

        C.compare(pairs, out, seed=0)
        assert (out / "comparison.json").is_file()

        # Preserve the CSV line endings when restoring the fixture.
        opus_pt = C.REPO_ROOT / pairs[0][1] / "per_turn.csv"
        original = opus_pt.read_bytes()
        before = C._input_bindings(pairs)
        opus_pt.write_bytes(original + b"conv,0,p1,0,False\r\n")
        after = C._input_bindings(pairs)
        with pytest.raises(SystemExit):
            C._assert_inputs_unchanged(before, after)
        opus_pt.write_bytes(original)
        assert C._assert_inputs_unchanged(before, C._input_bindings(pairs)) is None

        # Simulate a concurrent edit between the two input snapshots.
        real_bindings = C._input_bindings
        seen = {"n": 0}

        def drifting(prs):
            seen["n"] += 1
            b = real_bindings(prs)
            if seen["n"] > 1:  # the re-hash before promotion sees a change
                b["sonnet"]["files"]["opus/per_turn.csv"] = "0" * 64
            return b

        with monkeypatch.context() as patch:
            patch.setattr(C, "_input_bindings", drifting)
            with pytest.raises(SystemExit):
                C.compare(pairs, out, seed=0)
        assert not (out / "comparison.json").is_file()
        assert C.compare(pairs, out, seed=0) is not None and (out / "comparison.json").is_file(), (
            "a re-run over settled inputs publishes again"
        )
    shutil.rmtree(out.parent, ignore_errors=True)


def test_comparison_verification_does_not_fail_open(monkeypatch):
    import shutil

    assert V.comparison_failures(SOURCE_ROOT / "results/judge_robustness/gpt-5.6-sol") == []
    monkeypatch.setattr(V, "ROOT", C.REPO_ROOT)
    root = C.REPO_ROOT / "results/judge_robustness/gpt-5.6-sol/_t_failopen"
    shutil.rmtree(root, ignore_errors=True)
    cdir = root / "comparison"
    cdir.mkdir(parents=True)

    assert V.comparison_failures(root) == []

    (cdir / "run_state.json").write_text(
        json.dumps({"state": "complete", "complete": True, "comparison_sha256": "abc", "inputs": {}})
    )
    assert V.comparison_failures(root) != []

    (cdir / "comparison.json").write_text("{}")
    (cdir / "run_state.json").write_text(json.dumps({"state": "complete", "complete": True}))
    assert V.comparison_failures(root) != []

    sha = V.sha256(cdir / "comparison.json")
    (cdir / "run_state.json").write_text(
        json.dumps(
            {
                "state": "complete",
                "complete": True,
                "comparison_sha256": sha,
                "inputs": {"sonnet": {"gpt_dir": "x", "opus_dir": "y", "files": {}}},
            }
        )
    )
    assert V.comparison_failures(root) != []

    shutil.rmtree(root, ignore_errors=True)
