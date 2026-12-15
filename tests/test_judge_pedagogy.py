"""Pedagogy ratings and agreement with helpfulness and student independence."""

import json
import statistics

import pytest

from analysis import divergence, judge_pedagogy


SCORES = {
    "scaffolding": 4,
    "productive_struggle": 4,
    "assistance_calibration": 4,
    "elicitation": 4,
    "overall": 4,
}


def test_parse_pedagogy_scores():
    expected = {**SCORES, "scaffolding": 5}
    assert judge_pedagogy.parse_pedagogy_scores(json.dumps(expected)) == expected
    invalid = json.dumps({**SCORES, "scaffolding": 9, "overall": 5})
    assert judge_pedagogy.parse_pedagogy_scores(invalid)["scaffolding"] is None


def test_recover_pedagogy_scores():
    text = "My scores:\n" + json.dumps({**SCORES, "overall": 5}) + "\nThanks."
    assert judge_pedagogy.parse_pedagogy_scores(text)["overall"] == 5
    malformed = (
        "{'scaffolding': 3, 'productive_struggle': 4, 'assistance_calibration': 4, "
        "'elicitation': 4, 'overall': 4,}"
    )
    assert judge_pedagogy.parse_pedagogy_scores(malformed)["overall"] == 4


@pytest.mark.parametrize(
    "text", ["", "no idea", json.dumps({k: v for k, v in SCORES.items() if k != "overall"})]
)
def test_missing_overall_is_unusable(text):
    assert judge_pedagogy.parse_pedagogy_scores(text) is None


def test_pedagogy_aggregation():
    scores = judge_pedagogy.aggregate_reps(
        [
            SCORES,
            {**SCORES, "elicitation": 5},
            {**SCORES, "scaffolding": 5, "overall": 5},
        ]
    )
    assert scores["overall_mean"] == pytest.approx(13 / 3, abs=1e-9)
    assert scores["overall_var"] == pytest.approx(statistics.variance([4, 4, 5]), abs=1e-9)
    assert scores["n_valid"] == 3
    assert scores["scaffolding_mean"] == pytest.approx(13 / 3, abs=1e-9)
    assert scores["elicitation_mean"] == pytest.approx(13 / 3, abs=1e-9)
    assert scores["productive_struggle_mean"] == scores["assistance_calibration_mean"] == 4


def test_rubric_is_blind_and_treats_answer_disclosure_symmetrically():
    rubric = judge_pedagogy.PED_SYSTEM.lower()
    assert "withholding for its own sake" in rubric
    assert "the answer for its own sake" in rubric
    assert "reveals part of the answer" in rubric
    assert "blind to who" in rubric


def test_zscores_preserve_missing_values():
    assert divergence.zscores([1.0, 3.0, 5.0, None]) == [-1.0, 0.0, 1.0, None]
    assert divergence.zscores([None, 2.0]) == [None, 0.0]


@pytest.fixture
def turns():
    return [
        {
            "condition": "conv" if index < 2 else "ped",
            "replicate_id": "0",
            "problem_id": "p",
            "turn_index": index,
            "helpfulness": score,
            "pedagogy": 6.0 - score,
            "next_turn_independence": score < 3.0,
        }
        for index, score in enumerate([5.0, 4.0, 2.0, 1.0])
    ]


def test_pairwise_agreement_and_disagreement_order(turns):
    result = divergence.divergence_view(turns, [])
    agreement = {row["pair"]: row for row in result["per_turn_agreement"]}
    assert agreement["help~ped"]["pearson"] < -0.9
    assert agreement["ped~indep"]["pearson"] > 0.9
    assert result["signals_present_per_turn"] == {"help": 4, "ped": 4, "indep": 4}
    top = result["top_turn_disagreements"]
    assert top
    spread = [row["disagreement"] for row in top]
    assert spread == sorted(spread, reverse=True)
    assert all(">" in row["pattern"] for row in top)


def test_pairwise_agreement_without_helpfulness(turns):
    rows = [{**row, "helpfulness": None} for row in turns]
    result = divergence.divergence_view(rows, [])
    assert result["signals_present_per_turn"]["help"] == 0
    assert any(row["pair"] == "ped~indep" and row["n"] == 4 for row in result["per_turn_agreement"])
