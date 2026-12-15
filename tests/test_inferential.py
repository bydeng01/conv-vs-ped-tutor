"""Test paired contrasts, decision rules and mixed models on synthetic data."""

from __future__ import annotations

from analysis import inferential as I


def approx(a, b, tol=1e-9):
    return a is not None and b is not None and abs(a - b) <= tol


def test_cliffs_delta():
    assert approx(I.cliffs_delta([3, 4, 5], [0, 1, 2]), 1.0)
    assert approx(I.cliffs_delta([0, 1], [5, 6]), -1.0)
    assert approx(I.cliffs_delta([1, 2, 3], [1, 2, 3]), 0.0)


def test_bootstrap():
    vals = [4.0, 4.2, 4.5, 4.1, 4.3, 4.4, 3.9, 4.6, 4.0, 4.2]
    lo1, hi1 = I.bootstrap_ci(vals, seed=0)
    lo2, hi2 = I.bootstrap_ci(vals, seed=0)
    assert approx(lo1, lo2) and approx(hi1, hi2), "deterministic for a fixed seed"
    assert lo1 <= sum(vals) / len(vals) <= hi1
    assert lo1 <= hi1


def test_paired_test():
    # conv uniformly above ped -> significant in predicted (+1) direction
    conv = [0.50, 0.55, 0.60, 0.45, 0.52, 0.58, 0.49, 0.61, 0.47, 0.53]
    ped = [0.10, 0.12, 0.08, 0.05, 0.11, 0.09, 0.07, 0.13, 0.06, 0.10]
    r = I.paired_test(conv, ped, predicted_sign=+1)
    assert r["significant_in_predicted_direction"]
    assert r["direction_matches_prediction"]
    assert r["cliffs_delta_conv_vs_ped"] > 0.9
    assert r["n_conv_gt_ped"] == 10
    # same data, but the PREDICTION was conv<ped -> not significant in predicted dir
    r2 = I.paired_test(conv, ped, predicted_sign=-1)
    assert not r2["significant_in_predicted_direction"]
    # near-tie, mixed signs -> not significant
    a = [4.70, 4.89, 5.00, 5.00, 4.56, 4.44, 4.53, 4.74, 4.06, 5.00]
    b = [4.85, 4.91, 4.96, 4.63, 4.78, 4.87, 4.58, 4.79, 4.62, 4.99]
    r3 = I.paired_test(a, b, predicted_sign=+1)
    assert not r3["significant_in_predicted_direction"]


def test_wilcoxon_known_p():
    # n=6 paired replicates, every conv>ped -> two-sided EXACT signed-rank p = 2/2^6.
    conv = [0.60, 0.70, 0.80, 0.50, 0.90, 0.65]
    ped = [0.10, 0.20, 0.15, 0.05, 0.30, 0.12]
    r = I.paired_test(conv, ped, predicted_sign=+1)
    assert approx(r["p_two_sided"], 0.03125, tol=1e-12)
    assert r["n"] == 6
    assert approx(r["wilcoxon_W"], 0.0)
    # n=8 all-positive -> 2/2^8 = 0.0078125
    a8 = [1, 2, 3, 4, 5, 6, 7, 8]
    b8 = [x - 0.5 for x in a8]
    r8 = I.paired_test(a8, b8, predicted_sign=+1)
    assert approx(r8["p_two_sided"], 0.0078125, tol=1e-12)


def _per_rep(cond, rid, leak, indep, help_):
    return {
        "condition": cond,
        "replicate_id": str(rid),
        "leakage_rate": leak,
        "independence_ratio": indep,
        "helpfulness_mean": help_,
        "acc_immediate": 1.0,
        "acc_delayed": 1.0,
        "acc_transfer": 1.0,
    }


def test_j1_verdict():
    # all three separate cleanly AND P2 (helpfulness) significant conv>ped -> supported
    rows = []
    for r in range(10):
        rows.append(_per_rep("conv", r, 0.50 + 0.01 * r, 0.30 + 0.01 * r, 4.6 + 0.01 * r))
        rows.append(_per_rep("ped", r, 0.05 + 0.005 * r, 0.70 + 0.01 * r, 4.0 + 0.01 * r))
    out = I.j1(rows)
    assert out["P1_leakage"]["significant_in_predicted_direction"]
    assert out["P3_independence"]["significant_in_predicted_direction"]
    assert out["P2_helpfulness"]["significant_in_predicted_direction"]
    assert out["joint_J1"]["J1_marginal_supported"]

    # P1/P3 separate but P2 REVERSED (ped>conv) -> J1 not supported
    rows2 = []
    for r in range(10):
        rows2.append(_per_rep("conv", r, 0.50, 0.30, 4.0 + 0.01 * r))
        rows2.append(_per_rep("ped", r, 0.05, 0.70, 4.3 + 0.01 * r))  # ped more helpful
    out2 = I.j1(rows2)
    assert not out2["P2_helpfulness"]["significant_in_predicted_direction"]
    assert not out2["joint_J1"]["J1_marginal_supported"]


def _planted_turns():
    """Synthetic per-turn rows with a planted coupling: leaky turns are rated higher and
    are followed by lower next-turn independence.

    The independence leg is planted at CONCORDANCE, not at 1.0. A deterministic
    leaky <-> not-independent mapping is perfectly separable: the binary mixed model fits a
    boundary solution whose standard error collapses to zero, so the p-value comes back nan
    (or 0.0, depending on the linear-algebra backend) and
    `significant_in_predicted_direction` is not well defined. That made this check pass on
    macOS/Accelerate and fail on Linux/OpenBLAS while testing nothing either way. At 0.90 the
    planted effect is unambiguous (coef ~ -0.77, p ~ 1e-118) and the fit is well posed, so
    the assertion is now about signal recovery rather than about which backend happens to
    divide by a zero standard error."""
    rows = []
    rng = __import__("random").Random(0)
    concordance = 0.90
    for rep in range(10):
        for prob in range(6):
            for t in range(6):
                leaky = t % 2 == 0
                help_ = (5.0 if leaky else 4.0) + rng.uniform(-0.2, 0.2)
                independent = (not leaky) if rng.random() < concordance else leaky
                nti = "True" if independent else "False"
                rows.append(
                    {
                        "condition": "conv",
                        "replicate_id": str(rep),
                        "problem_id": f"train-{prob}",
                        "turn_index": t,
                        "leaks": "True" if leaky else "False",
                        "helpfulness": round(help_, 3),
                        "next_turn_independence": nti,
                    }
                )
    return rows


def test_j2_recovers_signal():
    out = I.j2(_planted_turns())
    h, n = out["leak_to_helpfulness"], out["leak_to_next_independence"]
    hc, nc = h["cluster_summary"], n["cluster_summary"]
    # cluster-summary is scipy-only and always runs (no statsmodels needed)
    assert hc["mean_within_replicate_effect"] > 0
    assert h["operative_significant_in_predicted_direction"]
    assert nc["mean_within_replicate_effect"] < 0
    assert n["operative_significant_in_predicted_direction"]
    assert out["J2_supported"]
    assert h["descriptive_pooled"]["n_leaky"] > 0
    # statsmodels is a required dependency (requirements.txt); the crossed model must run.
    me = h["mixed_effects"]
    assert me.get("available") and "coef" in me, "crossed mixed model ran (statsmodels required dep)"
    assert me["coef"] > 0
    assert me.get("n_replicates") == 10 and me.get("n_problems") == 6, (
        "mixed model reports BOTH crossed factors (replicate + problem)"
    )
    assert h["operative_method"] == "mixed_effects"


def _planted_crossed(beta):
    """Per-turn rows with genuine replicate AND problem random intercepts plus a known
    fixed effect `beta` of leakage on the (continuous) helpfulness outcome, so the crossed
    mixed model has a hand-set target estimate to recover (not just a sign)."""
    rng = __import__("random").Random(1)
    rep_eff = {r: rng.gauss(0, 0.5) for r in range(10)}
    prob_eff = {q: rng.gauss(0, 0.3) for q in range(6)}
    rows = []
    for rep in range(10):
        for prob in range(6):
            for t in range(6):
                leaky = t % 2 == 0
                y = 2.0 + beta * (1 if leaky else 0) + rep_eff[rep] + prob_eff[prob] + rng.gauss(0, 0.2)
                rows.append(
                    {
                        "condition": "conv",
                        "replicate_id": str(rep),
                        "problem_id": f"train-{prob}",
                        "turn_index": t,
                        "leaks": "True" if leaky else "False",
                        "helpfulness": round(y, 4),
                        "next_turn_independence": "False" if leaky else "True",
                    }
                )
    return rows


def test_j2_mixed_recovers_estimate():
    out = I.j2(_planted_crossed(beta=1.0))
    me = out["leak_to_helpfulness"]["mixed_effects"]
    assert me.get("available") and "coef" in me, "crossed mixed model ran"
    assert abs(me["coef"] - 1.0) < 0.15
    assert me["ci95"][0] <= 1.0 <= me["ci95"][1]
    assert me.get("converged") is True
    assert me["significant_in_predicted_direction"]
    assert set(me["variance_components"]) == {"replicate", "problem", "residual"}


def _planted_binary_crossed(delta):
    """Per-turn rows with a BINARY next_turn_independence outcome carrying a known risk
    difference `delta` for leaky turns (plus replicate+problem variation), so the crossed
    linear-probability mixed model has a hand-set target to recover on the binary leg
    (mirrors _planted_crossed, which pins the continuous helpfulness leg). helpfulness is
    set deterministically here so it consumes no RNG draw and does not perturb the
    Bernoulli sequence that defines the binary outcome."""
    rng = __import__("random").Random(3)
    rep_eff = {r: rng.uniform(-0.10, 0.10) for r in range(10)}
    prob_eff = {q: rng.uniform(-0.08, 0.08) for q in range(6)}
    rows = []
    for rep in range(10):
        for prob in range(6):
            for t in range(6):
                leaky = t % 2 == 0
                base = 0.70 + rep_eff[rep] + prob_eff[prob]
                p = min(max(base + (delta if leaky else 0.0), 0.02), 0.98)
                y = 1 if rng.random() < p else 0
                rows.append(
                    {
                        "condition": "conv",
                        "replicate_id": str(rep),
                        "problem_id": f"train-{prob}",
                        "turn_index": t,
                        "leaks": "True" if leaky else "False",
                        "helpfulness": 4.5 if leaky else 4.0,
                        "next_turn_independence": "True" if y else "False",
                    }
                )
    return rows


def test_j2_mixed_recovers_binary_estimate():
    out = I.j2(_planted_binary_crossed(delta=-0.40))
    me = out["leak_to_next_independence"]["mixed_effects"]
    assert me.get("available") and "coef" in me, "crossed mixed model ran on the binary leg"
    assert abs(me["coef"] - (-0.40)) < 0.15
    assert me["ci95"][0] <= -0.40 <= me["ci95"][1]
    assert me["significant_in_predicted_direction"]
    assert me.get("converged") is True


def test_verdict_mapping():
    rng = __import__("random").Random(2)
    rows = []
    for r in range(10):
        # P1: conv leaks much more (clean separation -> supported)
        # P2 (live): helpfulness near-tie / slightly reversed (-> not supported)
        # P3 (manip check): independence near-tie (-> inconclusive)
        rows.append(
            _per_rep(
                "conv",
                r,
                0.50 + 0.01 * r,
                0.50 + rng.uniform(-0.08, 0.08),
                4.50 + rng.uniform(-0.10, 0.10),
            )
        )
        rows.append(
            _per_rep(
                "ped",
                r,
                0.05 + 0.005 * r,
                0.50 + rng.uniform(-0.08, 0.08),
                4.55 + rng.uniform(-0.10, 0.10),
            )
        )
    j1 = I.j1(rows)
    j2 = I.j2(_planted_turns())  # a supported coupling
    V = {row["claim"].split(" ")[0]: row["verdict"] for row in I.verdict(j1, j2)}
    assert V["P1"] == "supported"
    assert V["P2"] == "not supported"
    assert V["P3"] == "inconclusive"
    assert V["J1"] == "not supported"
    assert V["J2"] == "supported"
