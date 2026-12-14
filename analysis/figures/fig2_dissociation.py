#!/usr/bin/env python3
"""Plot cross-judge policy contrasts and the seven-policy Sonnet ablation.

The Opus pedagogy contrast uses paired replicate differences and the exact
two-sided Wilcoxon signed-rank test. Other contrasts come from the inference
tables. Faded markers indicate p >= .05.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplconfig-fig2")

import numpy as np
import pandas as pd
import matplotlib as mpl
from scipy.stats import wilcoxon

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.legend_handler import HandlerTuple

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans", "sans-serif"],
    "svg.fonttype": "none",
    "svg.hashsalt": "fig2_dissociation",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.size": 8.5,
    "axes.linewidth": 0.7,
    "xtick.major.width": 0.7,
    "ytick.major.width": 0.7,
    "lines.solid_capstyle": "round",
})

BLUE = "#4477AA"      # ConvTutor family
ORANGE = "#EE7733"    # PedTutor family
OPUS = "#332288"      # primary judge
SOL = "#CC3311"       # robustness judge
C_TEXT = "#202020"
MINUS = "−"

STEM = "fig2_dissociation"
FIG_W_IN = 3.3125
FIG_H_IN = 3.55

ALPHA = 0.05
N_REPLICATES = 10
SCALE = (1.0, 5.0)                  # judged rubrics are 1-5
SOL_MODEL = "openai/gpt-5.6-sol"
FADE = 0.58                         # blend fraction toward white for undetected gaps

XLIM = {"help": (-0.47, 0.22), "ped": (-2.55, 0.35)}
XLIM_ABL = (2.0, 5.1)
XTICKS_ABL = (2, 3, 4, 5)

# key, results dir, long label (QA), row label (figure), row y
BASES = [("sonnet", "confirmatory", "Sonnet 4.6", "Sonnet", 2.0),
         ("gpt", "confirmatory_gpt", "GPT-5.5", "GPT-5.5", 1.0),
         ("gemini", "confirmatory_gemini", "Gemini 3.1", "Gemini", 0.0)]

ORDER = ["conv", "conv_no_final_answer", "conv_socratic",
         "ped", "ped_no_cascade", "ped_no_gate", "ped_no_tracker"]
FAMILY = {"conv": "conv", "conv_no_final_answer": "conv", "conv_socratic": "conv",
          "ped": "ped", "ped_no_gate": "ped", "ped_no_cascade": "ped",
          "ped_no_tracker": "ped"}
POLICY_LABEL = {"conv": "ConvTutor", "conv_no_final_answer": "No final answer",
                "conv_socratic": "Socratic", "ped": "PedTutor (full)",
                "ped_no_gate": "No gate", "ped_no_cascade": "No cascade",
                "ped_no_tracker": "No tracker"}
IS_HEADER = {"conv": True, "ped": True}
LABEL_X = -0.04          # right-aligned variant labels, axes fraction
HEADER_X = -0.415        # left-aligned family labels, hanging left as in Figure 3
FAMILY_COLOR = {"conv": BLUE, "ped": ORANGE}
FAMILY_MARKER = {"conv": "o", "ped": "s"}       # shape carries family (greyscale-safe)
FAMILY_MS = {"o": 6.2, "s": 5.6}                # visually matched areas


def default_repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


class Fig2Data:
    pass


def _tint(hex_color: str, frac: float = FADE) -> str:
    """Blend a colour toward white for gaps with p >= .05."""
    h = hex_color.lstrip("#")
    rgb = [int(h[i:i + 2], 16) for i in (0, 2, 4)]
    out = [round(c + (255 - c) * frac) for c in rgb]
    return "#%02X%02X%02X" % tuple(out)


def _signed_rank_p(a: np.ndarray, b: np.ndarray) -> float:
    """Exact two-sided Wilcoxon signed-rank p, as gen_sol_values.py computes it."""
    try:
        return float(wilcoxon(a, b, alternative="two-sided", zero_method="wilcox",
                              method="exact").pvalue)
    except TypeError:                                    # older scipy keyword
        return float(wilcoxon(a, b, alternative="two-sided", zero_method="wilcox",
                              mode="exact")[1])


def _clean_pair(df: pd.DataFrame, where: str) -> tuple[np.ndarray, np.ndarray,
                                                       np.ndarray, np.ndarray]:
    """Return paired helpfulness and pedagogy scores in replicate order."""
    need = {"condition", "replicate_id", "helpfulness_mean", "pedagogy_mean"}
    missing = need - set(df.columns)
    if missing:
        raise ValueError(f"{where}: per_replicate.csv missing {sorted(missing)}")
    out = []
    ids = {}
    for cond in ("conv", "ped"):
        sub = df[df.condition == cond].sort_values("replicate_id")
        if len(sub) != N_REPLICATES:
            raise ValueError(f"{where}/{cond}: expected {N_REPLICATES} replicates, "
                             f"got {len(sub)}")
        if sub.replicate_id.duplicated().any():
            raise ValueError(f"{where}/{cond}: duplicate replicate_id rows")
        vals = sub[["helpfulness_mean", "pedagogy_mean"]].to_numpy(float)
        if not np.isfinite(vals).all():
            raise ValueError(f"{where}/{cond}: non-finite or missing judged score")
        if vals.min() < SCALE[0] or vals.max() > SCALE[1]:
            raise ValueError(f"{where}/{cond}: judged score outside {SCALE}")
        ids[cond] = set(sub.replicate_id)
        out.append(vals)
    if ids["conv"] != ids["ped"]:
        raise ValueError(f"{where}: conv/ped replicate_id sets differ, cannot pair")
    (ch, cp), (ph, pp) = out[0].T, out[1].T
    return ch, ph, cp, pp


def _cell(value: float, p: float) -> dict:
    if not 0 <= p <= 1:
        raise ValueError(f"invalid p-value: {p}")
    return {"value": float(value), "p": float(p), "sig": bool(p < ALPHA)}


def _connect(ax, x0, x1, y, color, lw, shrink, alpha=1.0, zorder=2):
    """Stop the connector at the marker edges, omitting it if they touch."""
    px0 = ax.transData.transform((x0, y))[0]
    px1 = ax.transData.transform((x1, y))[0]
    span_pt = abs(px1 - px0) * 72.0 / ax.figure.dpi
    if span_pt <= 2 * shrink + 0.5:
        return
    ax.annotate("", xy=(x1, y), xytext=(x0, y), xycoords="data", textcoords="data",
                annotation_clip=False, zorder=zorder,
                arrowprops=dict(arrowstyle="-", color=color, lw=lw, alpha=alpha,
                                shrinkA=shrink, shrinkB=shrink))


def load_and_validate(repo_root: Path) -> Fig2Data:
    V = Fig2Data()
    sol_root = repo_root / "results/judge_robustness/gpt-5.6-sol"

    # Panel (a) compares the same transcripts across judges.
    V.bases = []
    for key, cdir, label, row_label, y in BASES:
        inf = json.loads((repo_root / "results" / cdir / "inference.json").read_text())
        ji = json.loads((sol_root / key / "judge_inference.json").read_text())

        if ji.get("base") != key:
            raise ValueError(f"{key}: judge_inference base is {ji.get('base')!r}")
        if ji.get("returned_model") != SOL_MODEL:
            raise ValueError(f"{key}: robustness judge is {ji.get('returned_model')!r}, "
                             f"expected {SOL_MODEL!r}")
        if ji.get("backend") != "live":
            raise ValueError(f"{key}: Sol backend is {ji.get('backend')!r}, not live")
        frozen = list(ji["original_transcript_freeze"].values())
        if len(frozen) != 1 or frozen[0] != inf["provenance"]["freeze_commit"]:
            raise ValueError(f"{key}: Sol scored freeze {frozen} but the Opus "
                             f"inference is on {inf['provenance']['freeze_commit']}")

        rep = pd.read_csv(repo_root / "results" / cdir / "per_replicate.csv")
        _, _, conv_ped, ped_ped = _clean_pair(rep, f"{cdir}")

        opus_h = inf["j1"]["P2_helpfulness"]
        sol_h = ji["session_helpfulness_contrast"]
        sol_p = ji["session_pedagogy_contrast_manipulation_check"]
        cells = {
            "opus_help": _cell(opus_h["mean_diff_conv_minus_ped"], opus_h["p_two_sided"]),
            "sol_help": _cell(sol_h["mean_diff_conv_minus_ped"], sol_h["p_two_sided"]),
            "opus_ped": _cell(np.mean(conv_ped - ped_ped),
                              _signed_rank_p(conv_ped, ped_ped)),
            "sol_ped": _cell(sol_p["mean_diff_conv_minus_ped"], sol_p["p_two_sided"]),
        }
        for which, (lo, hi) in XLIM.items():
            for judge in ("opus", "sol"):
                value = cells[f"{judge}_{which}"]["value"]
                if not lo < value < hi:
                    raise ValueError(f"{key} {judge}_{which}={value:+.3f} would clip "
                                     f"on the {which} axis {XLIM[which]}")
        V.bases.append(dict(key=key, label=label, row_label=row_label, y=y, **cells))

    # Panel (b) shows Opus scores for the seven policies.
    abl = pd.read_csv(repo_root / "results/ablation/per_replicate.csv")
    need = {"condition", "replicate_id", "helpfulness_mean", "pedagogy_mean"}
    missing = need - set(abl.columns)
    if missing:
        raise ValueError(f"ablation per_replicate.csv missing {sorted(missing)}")
    V.help_mean, V.ped_mean = {}, {}
    for c in ORDER:
        sub = abl[abl.condition == c]
        if len(sub) != N_REPLICATES:
            raise ValueError(f"ablation policy {c}: expected {N_REPLICATES} "
                             f"replicates, got {len(sub)}")
        if sub.replicate_id.duplicated().any():
            raise ValueError(f"ablation policy {c}: duplicate replicate_id rows")
        vals = sub[["helpfulness_mean", "pedagogy_mean"]].to_numpy(float)
        if not np.isfinite(vals).all():
            raise ValueError(f"ablation policy {c}: non-finite or missing judged score")
        if vals.min() < SCALE[0] or vals.max() > SCALE[1]:
            raise ValueError(f"ablation policy {c}: judged score outside {SCALE}")
        V.help_mean[c] = float(vals[:, 0].mean())
        V.ped_mean[c] = float(vals[:, 1].mean())
        for v in (V.help_mean[c], V.ped_mean[c]):
            if not XLIM_ABL[0] < v < XLIM_ABL[1]:
                raise ValueError(f"ablation policy {c}: mean {v:.3f} falls outside "
                                 f"the panel (b) axis {XLIM_ABL} and would clip")
    hmeans = np.array([V.help_mean[c] for c in ORDER])
    pmeans = np.array([V.ped_mean[c] for c in ORDER])
    V.help_range = float(hmeans.max() - hmeans.min())
    V.ped_range = float(pmeans.max() - pmeans.min())

    # The ablation reuses the Sonnet baseline replicates from panel (a).
    son = next(b for b in V.bases if b["key"] == "sonnet")
    for which, mean_map in (("help", V.help_mean), ("ped", V.ped_mean)):
        gap = mean_map["conv"] - mean_map["ped"]
        if abs(gap - son[f"opus_{which}"]["value"]) > 1e-9:
            raise ValueError(f"panel (b) {which} conv-ped gap {gap:+.9f} does not "
                             f"match panel (a) Sonnet {son[f'opus_{which}']['value']:+.9f}")
    return V


def build_figure(V: Fig2Data, width=FIG_W_IN, height=FIG_H_IN):
    W, H = width, height

    def rect(x0, y0, x1, y1):
        return [x0 / W, y0 / H, (x1 - x0) / W, (y1 - y0) / H]

    fig = plt.figure(figsize=(W, H))
    ax_h = fig.add_axes(rect(0.62, 2.34, 1.78, 3.24))   # (a) helpfulness gaps
    ax_p = fig.add_axes(rect(2.16, 2.34, 3.26, 3.24))   # (a) pedagogy gaps
    ax_b = fig.add_axes(rect(1.02, 0.50, 3.22, 1.92))   # (b) ablation dumbbell

    _panel_a(ax_h, V, "help", "Helpfulness", show_y=True)
    _panel_a(ax_p, V, "ped", "Pedagogy", show_y=False)
    _panel_b(ax_b, V)

    # legend for panel (a): Opus filled square, Sol open circle, faded = undetected
    faded = (Line2D([0], [0], marker="s", ls="none", ms=4.6, mfc=_tint(OPUS),
                    mec=OPUS, mew=0.6),
             Line2D([0], [0], marker="o", ls="none", ms=4.8, mfc="none",
                    mec=_tint(SOL), mew=1.2))
    handles = [Line2D([0], [0], marker="s", color=OPUS, ls="none", ms=4.8,
                      label="Opus 4.8"),
               Line2D([0], [0], marker="o", mfc="none", mec=SOL, mew=1.3,
                      color=SOL, ls="none", ms=4.8, label="GPT-5.6 Sol"),
               faded]
    # The exact signed-rank p-value for ten pairs cannot equal .05.
    fig.legend(handles=handles,
               labels=["Opus 4.8", "GPT-5.6 Sol",
                       "faded: p > %s" % ("%.2f" % ALPHA).lstrip("0")],
               handler_map={tuple: HandlerTuple(ndivide=None, pad=0.3)},
               loc="upper center", bbox_to_anchor=(0.53, 1.005), ncol=3,
               frameon=False, fontsize=6.6, handletextpad=0.32, columnspacing=0.85)

    fig.text(0.012, 3.41 / H, "(a)", fontsize=8.0, fontweight="semibold",
             color=C_TEXT, ha="left", va="top")
    fig.text(0.012, 2.03 / H, "(b)", fontsize=8.0, fontweight="semibold",
             color=C_TEXT, ha="left", va="top")
    return fig


def _panel_a(ax, V, which, title, show_y):
    ax.set_xlim(*XLIM[which])
    ax.set_ylim(-0.6, 2.6)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_linewidth(0.7)
    ax.axvline(0, color="#888888", lw=0.9, zorder=1)
    for b in V.bases:
        y = b["y"]
        o, s = b["opus_" + which], b["sol_" + which]
        _connect(ax, o["value"], s["value"], y, "#B0B0B0", 1.1, shrink=2.8)
        # Opus: filled square, faded face + coloured edge when undetected
        ax.plot(o["value"], y, "s", ms=5.2, zorder=5,
                mfc=OPUS if o["sig"] else _tint(OPUS),
                mec="white" if o["sig"] else OPUS, mew=0.6)
        # Open markers keep overlapping estimates visible.
        ax.plot(s["value"], y, "o", ms=5.4, zorder=6, mfc="none",
                mec=SOL if s["sig"] else _tint(SOL), mew=1.4)
    ax.set_yticks([b["y"] for b in V.bases])
    ax.set_yticklabels([b["row_label"] for b in V.bases] if show_y else [],
                       fontsize=7.0)
    ax.tick_params(axis="y", length=0, pad=2)
    ax.tick_params(axis="x", length=2.3, labelsize=6.6, pad=1.5)
    ax.set_title(title, fontsize=7.6, pad=3)
    ax.set_xlabel(f"Conv {MINUS} Ped", fontsize=6.8, labelpad=1)


def _panel_b(ax, V):
    ypos, y = {}, 0.0
    for c in ORDER:
        if c == "ped":
            y += 0.5
        ypos[c] = -y
        y += 1.0
    ys = np.array([ypos[c] for c in ORDER])
    ax.set_xlim(*XLIM_ABL)
    ax.set_ylim(ys.min() - 0.8, ys.max() + 0.8)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_linewidth(0.7)
    for xv in XTICKS_ABL:
        ax.axvline(xv, color="#EFEFEF", lw=0.6, zorder=0)
    ax.set_xticks(XTICKS_ABL)
    ax.tick_params(axis="x", length=2.5, labelsize=7.2, pad=1.5)
    ax.set_yticks([])
    ax.set_xlabel("Opus judged score", fontsize=7.6, labelpad=2)

    for c in ORDER:
        fam = FAMILY[c]
        col, mk = FAMILY_COLOR[fam], FAMILY_MARKER[fam]
        ms = FAMILY_MS[mk]
        h, p, yy = V.help_mean[c], V.ped_mean[c], ypos[c]
        _connect(ax, h, p, yy, col, 1.3, shrink=ms / 2 + 0.2, alpha=0.55)
        ax.plot(p, yy, mk, ms=ms, color=col, mec="white", mew=0.6, zorder=5)
        ax.plot(h, yy, mk, ms=ms, mfc="none", mec=col, mew=1.5, zorder=6)
    trans = ax.get_yaxis_transform()
    for c in ORDER:
        header = bool(IS_HEADER.get(c))
        ax.text(HEADER_X if header else LABEL_X, ypos[c], POLICY_LABEL[c],
                transform=trans, ha="left" if header else "right",
                va="center", clip_on=False, fontsize=7.0,
                color=FAMILY_COLOR[FAMILY[c]] if header else C_TEXT,
                fontweight="bold" if header else "normal")

    def pair(filled):
        return tuple(
            Line2D([0], [0], marker=FAMILY_MARKER[f], ms=FAMILY_MS[FAMILY_MARKER[f]] - 1.2,
                   lw=0, mec=FAMILY_COLOR[f], mew=1.0 if filled else 1.3,
                   mfc=FAMILY_COLOR[f] if filled else "none")
            for f in ("conv", "ped"))

    ax.legend([pair(False), pair(True)], ["helpfulness", "pedagogy"],
              handler_map={tuple: HandlerTuple(ndivide=None, pad=0.25)},
              loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2,
              frameon=False, fontsize=7.0, handletextpad=0.4, columnspacing=1.0,
              borderpad=0.0)


def export(fig, out_dir: Path, stem: str = STEM) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {"pdf": out_dir / f"{stem}.pdf", "svg": out_dir / f"{stem}.svg",
             "png": out_dir / f"{stem}.png", "tiff": out_dir / f"{stem}.tiff"}
    fig.savefig(paths["pdf"], metadata={"CreationDate": None})
    fig.savefig(paths["svg"], metadata={"Date": None})
    fig.savefig(paths["png"], dpi=400)
    fig.savefig(paths["tiff"], dpi=600, pil_kwargs={"compression": "tiff_lzw"})
    return paths


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Render Figure 2 (evaluator dependence).")
    ap.add_argument("--repo-root", type=Path, default=default_repo_root())
    ap.add_argument("--output-dir", type=Path, default=None)
    ap.add_argument("--sync-manuscript", action="store_true")
    args = ap.parse_args(argv)
    repo_root = args.repo_root.resolve()
    out_dir = (args.output_dir or (repo_root / "analysis/figures")).resolve()
    V = load_and_validate(repo_root)
    fig = build_figure(V)
    paths = export(fig, out_dir)
    plt.close(fig)
    for kind in ("pdf", "svg", "png", "tiff"):
        print("wrote %-5s %s" % (kind, paths[kind]))
    if args.sync_manuscript:
        dst = repo_root / "manuscript/Figures" / f"{STEM}.pdf"
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(paths["pdf"], dst)
        print("synced manuscript PDF -> %s" % dst)
    return 0


if __name__ == "__main__":
    sys.exit(main())
