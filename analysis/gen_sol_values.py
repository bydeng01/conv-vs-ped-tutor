#!/usr/bin/env python3
"""Export LaTeX macros for judge comparisons and paired pedagogy contrasts."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
SOL = R / "judge_robustness/gpt-5.6-sol"

BASES = [
    ("sonnet", "confirmatory", "Sonnet"),
    ("gpt", "confirmatory_gpt", "GPT"),
    ("gemini", "confirmatory_gemini", "Gemini"),
]


def load(p):
    return json.loads(Path(p).read_text())


def num(x, dp=3):
    """Signed fixed-decimal in LaTeX math braces, real minus: {+}0.115 / {-}1.240."""
    s = f"{abs(x):.{dp}f}"
    return ("{+}" if x >= 0 else "{-}") + s


def dlt(x):
    """Cliff's delta: signed, leading zero stripped, |d|=1 -> 1.00."""
    s = f"{abs(x):.2f}"
    if not math.isclose(abs(x), 1.0):
        s = s.lstrip("0")
    return ("{+}" if x >= 0 else "{-}") + s


def pv(p):
    if p < 1e-3:
        e = int(math.floor(math.log10(p)))
        m = p / (10**e)
        return f"{m:.1f}{{\\times}}10^{{{e}}}"
    if p >= 1.0:
        return "1.0"
    s = f"{p:.4f}" if p < 0.1 else f"{p:.3f}"
    return s.lstrip("0")


def cliffs_delta(a, b):
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    gt = int(np.sum(a[:, None] > b[None, :]))
    lt = int(np.sum(a[:, None] < b[None, :]))
    return (gt - lt) / (a.size * b.size)


def holm(pvals):
    """Holm step-down adjusted p-values for a dict {key: p}."""
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    out = {}
    running = 0.0
    for i, (k, p) in enumerate(items):
        adj = min(1.0, (m - i) * p)
        running = max(running, adj)
        out[k] = running
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "reproduced/values_sol.tex",
        help="destination for the manuscript value macros",
    )
    args = parser.parse_args()

    macros = {}

    def put(name, body):
        macros[name] = body

    raw_int = {}
    for key, cdir, suffix in BASES:
        inf = load(R / cdir / "inference.json")
        ji = load(SOL / key / "judge_inference.json")
        pa = load(SOL / key / "policy_adjusted.json")

        # Opus session helpfulness contrast (conv - ped)
        p2 = inf["j1"]["P2_helpfulness"]
        put(f"OpusHelp{suffix}", num(p2["mean_diff_conv_minus_ped"]))
        put(f"OpusHelp{suffix}D", dlt(p2["cliffs_delta_conv_vs_ped"]))
        put(f"OpusHelp{suffix}P", pv(p2["p_two_sided"]))

        # Opus session pedagogy contrast: recompute from per_replicate.csv
        df = pd.read_csv(R / cdir / "per_replicate.csv")
        conv = df[df.condition == "conv"].sort_values("replicate_id")
        ped = df[df.condition == "ped"].sort_values("replicate_id")
        cv = conv["pedagogy_mean"].to_numpy(float)
        pv_ = ped["pedagogy_mean"].to_numpy(float)
        diff = cv - pv_
        W, pW = wilcoxon(cv, pv_, alternative="two-sided", zero_method="wilcox", mode="exact")
        d_ped = cliffs_delta(cv, pv_)
        put(f"OpusPed{suffix}", num(float(diff.mean())))
        put(f"OpusPed{suffix}D", dlt(d_ped))
        put(f"OpusPed{suffix}P", pv(float(pW)))
        put(f"OpusPedConv{suffix}", f"{cv.mean():.3f}")
        put(f"OpusPedPed{suffix}", f"{pv_.mean():.3f}")

        # Opus turn-level associations
        j2 = inf["j2"]
        ph = j2["leak_to_helpfulness"]["mixed_effects"]
        pi = j2["leak_to_next_independence"]["mixed_effects"]
        put(f"OpusPoolHelp{suffix}", num(ph["coef"]))
        put(f"OpusPoolHelp{suffix}P", pv(ph["p"]))
        put(f"DetIndep{suffix}", num(pi["coef"]))
        put(f"DetIndep{suffix}P", pv(pi["p"]))
        # Answer disclosure
        p1 = inf["j1"]["P1_leakage"]
        put(f"DetLeakConv{suffix}", f"{p1['conv_mean']:.3f}")
        put(f"DetLeakPed{suffix}", f"{p1['ped_mean']:.3f}")
        put(f"DetLeak{suffix}D", dlt(p1["cliffs_delta_conv_vs_ped"]))
        put(f"DetLeak{suffix}P", pv(p1["p_two_sided"]))
        put(f"Nturn{suffix}", str(int(j2["n_turns"])))

        # Sol session contrasts
        sh = ji["session_helpfulness_contrast"]
        sp = ji["session_pedagogy_contrast_manipulation_check"]
        put(f"SolHelp{suffix}", num(sh["mean_diff_conv_minus_ped"]))
        put(f"SolHelp{suffix}D", dlt(sh["cliffs_delta_conv_vs_ped"]))
        put(f"SolHelp{suffix}P", pv(sh["p_two_sided"]))
        put(f"SolPed{suffix}", num(sp["mean_diff_conv_minus_ped"]))
        put(f"SolPed{suffix}D", dlt(sp["cliffs_delta_conv_vs_ped"]))
        put(f"SolPed{suffix}P", pv(sp["p_two_sided"]))
        put(f"SolPedConv{suffix}", f"{sh['conv_mean']:.3f}")  # placeholder overwritten below
        put(f"SolPedConv{suffix}", f"{sp['conv_mean']:.3f}")
        put(f"SolPedPed{suffix}", f"{sp['ped_mean']:.3f}")

        # Sol helpfulness estimates with and without policy adjustment
        tlh = ji["turn_leak_to_helpfulness"]
        put(f"SolPoolHelp{suffix}", num(tlh["coef"]))
        put(f"SolPoolHelp{suffix}P", pv(tlh["p"]))
        adj = pa["models"]["helpfulness"]
        put(f"SolAdjHelp{suffix}", num(adj["coefficient"]))
        put(f"SolAdjHelp{suffix}P", pv(adj["p_value"]))

    comp = load(SOL / "comparison/comparison.json")
    for key, cdir, suffix in BASES:
        raw_int[key] = comp["per_base"][key]["instruments"]["helpfulness"]["interaction"]["raw"][
            "judge_x_policy_condition_ped"
        ]["p"]
    holm_int = holm(raw_int)
    for key, cdir, suffix in BASES:
        put(f"HolmHelp{suffix}", pv(holm_int[key]))
        put(f"RawIntHelp{suffix}", pv(raw_int[key]))

    opd = comp["overall_pooled_descriptive"]
    put(
        "AgreeHelpRho",
        f"{opd['helpfulness']['agreement']['spearman_of_per_turn_means']:.3f}".lstrip("0"),
    )
    put(
        "AgreeHelpKappa",
        f"{opd['helpfulness']['agreement']['quadratic_weighted_kappa_on_medians']:.3f}".lstrip("0"),
    )
    put("AgreePedRho", f"{opd['pedagogy']['agreement']['spearman_of_per_turn_means']:.3f}".lstrip("0"))
    put(
        "AgreePedKappa",
        f"{opd['pedagogy']['agreement']['quadratic_weighted_kappa_on_medians']:.3f}".lstrip("0"),
    )
    put("CeilOpus", str(int(opd["helpfulness"]["agreement"]["opus_median_distribution"]["5"])))
    put("CeilSol", str(int(opd["helpfulness"]["agreement"]["gpt_median_distribution"]["5"])))
    NT = int(opd["helpfulness"]["agreement"]["n_turns"])
    put("NturnTotal", str(NT))
    put("NratingTotal", str(NT * 2 * 3))

    for key, cdir, suffix in BASES:
        ag_h = comp["per_base"][key]["instruments"]["helpfulness"]["agreement"]
        ag_p = comp["per_base"][key]["instruments"]["pedagogy"]["agreement"]
        put(f"AgreeHelpRho{suffix}", f"{ag_h['spearman_of_per_turn_means']:.3f}".lstrip("0"))
        put(f"AgreePedRho{suffix}", f"{ag_p['spearman_of_per_turn_means']:.3f}".lstrip("0"))
    put("AgreePedExact", f"{opd['pedagogy']['agreement']['exact_agreement_on_medians'] * 100:.1f}")

    _acc = load(R / "confirmatory/inference.json")["accuracy"]
    _cells = [v["mean"] for c, d in _acc.items() if c != "note" for v in d.values()]
    put("AccMinSonnet", f"{min(_cells):.2f}")
    put("AccMaxSonnet", f"{max(_cells):.2f}")

    lines = ["% Generated by analysis/gen_sol_values.py", ""]
    for name in sorted(macros):
        body = macros[name]
        lines.append(f"\\newcommand{{\\{name}}}{{\\ensuremath{{{body}}}}}")
    out = args.output
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n")

    print(f"wrote {out} with {len(macros)} macros")


if __name__ == "__main__":
    main()
