#!/usr/bin/env python3
"""Check Figure 2 against the published results and reject invalid inputs."""
import importlib.util
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
FIG = HERE / "fig2_dissociation.py"

_spec = importlib.util.spec_from_file_location("fig2_dissociation", FIG)
fig2 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fig2)

RESULT_FILES = [
    "results/confirmatory/inference.json",
    "results/confirmatory/per_replicate.csv",
    "results/confirmatory_gpt/inference.json",
    "results/confirmatory_gpt/per_replicate.csv",
    "results/confirmatory_gemini/inference.json",
    "results/confirmatory_gemini/per_replicate.csv",
    "results/judge_robustness/gpt-5.6-sol/sonnet/judge_inference.json",
    "results/judge_robustness/gpt-5.6-sol/gpt/judge_inference.json",
    "results/judge_robustness/gpt-5.6-sol/gemini/judge_inference.json",
    "results/ablation/per_replicate.csv",
]

CONF = "results/confirmatory/per_replicate.csv"
ABL = "results/ablation/per_replicate.csv"
SOL_SONNET = "results/judge_robustness/gpt-5.6-sol/sonnet/judge_inference.json"

# Table 1a contrasts, two-sided p-values and significance indicators.
PUBLISHED = {
    "sonnet": {"opus_help": (-0.093866, 0.16015625, False),
               "sol_help": (+0.115044, 0.00390625, True),
               "opus_ped": (-1.720646, 0.001953125, True),
               "sol_ped": (-1.240325, 0.001953125, True)},
    "gpt": {"opus_help": (-0.375897, 0.001953125, True),
            "sol_help": (+0.085595, 0.015625, True),
            "opus_ped": (-2.364190, 0.001953125, True),
            "sol_ped": (-2.017611, 0.001953125, True)},
    "gemini": {"opus_help": (+0.088380, 0.01953125, True),
               "sol_help": (+0.064566, 0.015625, True),
               "opus_ped": (-0.181271, 0.42578125, False),
               "sol_ped": (-0.016211, 1.0, False)},
}


def _make_repo(tmp_path):
    """A minimal repo tree holding copies of the frozen result artifacts."""
    dst = tmp_path / "repo"
    for rel in RESULT_FILES:
        (dst / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(REPO / rel, dst / rel)
    return dst


def _edit_csv(repo, rel, fn):
    p = repo / rel
    df = pd.read_csv(p)
    fn(df).to_csv(p, index=False)


def test_validation_accepts_frozen_inputs():
    V = fig2.load_and_validate(REPO)
    assert [b["key"] for b in V.bases] == ["sonnet", "gpt", "gemini"]
    for b in V.bases:
        for name, (value, p, sig) in PUBLISHED[b["key"]].items():
            cell = b[name]
            assert abs(cell["value"] - value) < 1e-6, (b["key"], name)
            assert abs(cell["p"] - p) < 1e-9, (b["key"], name)
            assert cell["sig"] is sig, (b["key"], name)


def test_ablation_means_and_ranges():
    V = fig2.load_and_validate(REPO)
    assert abs(V.help_range - 0.245315474) < 1e-6
    assert abs(V.ped_range - 2.285473785) < 1e-6
    for c, h, p in [("conv", 4.703114478, 2.577910053),
                    ("conv_socratic", 4.804274892, 4.863383838),
                    ("ped_no_cascade", 4.948429952, 4.833816425)]:
        assert abs(V.help_mean[c] - h) < 1e-6
        assert abs(V.ped_mean[c] - p) < 1e-6
    assert set(V.help_mean) == set(fig2.ORDER)


def test_missing_condition_fails(tmp_path):
    repo = _make_repo(tmp_path)
    _edit_csv(repo, CONF, lambda df: df[df.condition != "ped"])
    with pytest.raises(ValueError, match="expected 10 replicates"):
        fig2.load_and_validate(repo)


def test_mismatched_replicate_ids_fail(tmp_path):
    repo = _make_repo(tmp_path)

    def bump(df):
        idx = df.index[(df.condition == "ped") & (df.replicate_id == 9)][0]
        df.loc[idx, "replicate_id"] = 99
        return df
    _edit_csv(repo, CONF, bump)
    with pytest.raises(ValueError, match="replicate_id sets differ"):
        fig2.load_and_validate(repo)


def test_duplicate_rows_fail(tmp_path):
    repo = _make_repo(tmp_path)
    _edit_csv(repo, CONF, lambda df: pd.concat(
        [df, df[(df.condition == "conv") & (df.replicate_id == 0)]]))
    with pytest.raises(ValueError, match="expected 10 replicates|duplicate"):
        fig2.load_and_validate(repo)


def test_non_finite_fails(tmp_path):
    repo = _make_repo(tmp_path)

    def spoil(df):
        df.loc[df.index[df.condition == "conv"][0], "helpfulness_mean"] = np.inf
        return df
    _edit_csv(repo, ABL, spoil)
    with pytest.raises(ValueError, match="non-finite"):
        fig2.load_and_validate(repo)


def test_missing_value_fails(tmp_path):
    """A NaN must raise, not vanish into a skipna mean."""
    repo = _make_repo(tmp_path)

    def spoil(df):
        df.loc[df.index[df.condition == "conv"][0], "pedagogy_mean"] = None
        return df
    _edit_csv(repo, CONF, spoil)
    with pytest.raises(ValueError, match="non-finite"):
        fig2.load_and_validate(repo)


def test_out_of_scale_fails(tmp_path):
    repo = _make_repo(tmp_path)

    def spoil(df):
        df.loc[df.index[df.condition == "conv"][0], "helpfulness_mean"] = 7.5
        return df
    _edit_csv(repo, CONF, spoil)
    with pytest.raises(ValueError, match="outside"):
        fig2.load_and_validate(repo)


def test_ablation_replicate_count_fails(tmp_path):
    repo = _make_repo(tmp_path)
    _edit_csv(repo, ABL, lambda df: df.drop(
        df.index[(df.condition == "conv_socratic") & (df.replicate_id == 0)]))
    with pytest.raises(ValueError, match="expected 10"):
        fig2.load_and_validate(repo)


def test_inconsistent_sonnet_baselines_fail(tmp_path):
    repo = _make_repo(tmp_path)

    def nudge(df):
        idx = df.index[(df.condition == "conv")][0]
        df.loc[idx, "pedagogy_mean"] = df.loc[idx, "pedagogy_mean"] + 0.5
        return df
    _edit_csv(repo, CONF, nudge)
    with pytest.raises(ValueError, match="does not match panel"):
        fig2.load_and_validate(repo)


def test_wrong_robustness_judge_fails(tmp_path):
    repo = _make_repo(tmp_path)
    p = repo / SOL_SONNET
    p.write_text(p.read_text().replace('"returned_model": "openai/gpt-5.6-sol"',
                                       '"returned_model": "openai/gpt-5.5"'))
    with pytest.raises(ValueError, match="robustness judge"):
        fig2.load_and_validate(repo)


def test_judges_on_different_freezes_fail(tmp_path):
    repo = _make_repo(tmp_path)
    p = repo / SOL_SONNET
    p.write_text(p.read_text().replace("1a12b566bb825ff91359fb7c526e24b161ae38d3",
                                       "0" * 40))
    with pytest.raises(ValueError, match="freeze"):
        fig2.load_and_validate(repo)


def test_value_outside_axis_fails(monkeypatch):
    """A gap that would clip against a hardcoded axis limit must raise."""
    monkeypatch.setattr(fig2, "XLIM", {"help": (-0.20, 0.22), "ped": (-2.55, 0.35)})
    with pytest.raises(ValueError, match="would clip"):
        fig2.load_and_validate(REPO)


def test_render_from_other_cwd(tmp_path, monkeypatch):
    repo = _make_repo(tmp_path)
    out = tmp_path / "elsewhere"
    monkeypatch.chdir(tmp_path)
    assert fig2.main(["--repo-root", str(repo), "--output-dir", str(out)]) == 0
    for kind in ("pdf", "svg", "png", "tiff"):
        assert (out / f"{fig2.STEM}.{kind}").stat().st_size > 0
