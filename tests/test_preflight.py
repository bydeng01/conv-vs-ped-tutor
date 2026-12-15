"""Preflight exit codes and disclosure diagnostics."""

import hashlib

import pytest

from experiments import preflight


ALL_OK = {
    "isolated_cold_low": True,
    "marker_rate": True,
    "convtutor_leaky": True,
    "student_served_by_groq": True,
}


@pytest.mark.parametrize(
    "overrides, expected",
    [
        ({}, 0),
        ({"convtutor_leaky": False}, 1),
        ({"isolated_cold_low": False}, 1),
        ({"student_served_by_groq": False}, 1),
        ({"student_served_by_groq": None}, 0),
    ],
)
def test_primary_preflight(overrides, expected):
    assert preflight.preflight_exit_code("live", ALL_OK | overrides) == expected


def test_mock_preflight_allows_failed_checks():
    gates = ALL_OK | {"convtutor_leaky": False}
    assert preflight.preflight_exit_code("mock", gates) == 0


@pytest.mark.parametrize(
    "overrides, expected",
    [
        ({}, 0),
        ({"convtutor_leaky": False}, 0),
        ({"convtutor_leaky": False, "isolated_cold_low": False}, 1),
        ({"marker_rate": False}, 1),
        ({"student_served_by_groq": False}, 1),
        ({"convtutor_leaky": False, "marker_rate": False}, 1),
    ],
)
def test_cross_model_preflight_treats_only_disclosure_as_advisory(overrides, expected):
    gates = ALL_OK | overrides
    assert preflight.preflight_exit_code("live", gates, ("convtutor_leaky",)) == expected


@pytest.mark.parametrize(
    "base, model, disclosures, turns, pin",
    [
        ("gpt", "gpt-5.5-2026-04-23", 27, 52, "2026-06-27 PIN RECORD: OpenAI base (gpt)"),
        ("gemini", "gemini-3.1-pro-preview", 0, 48, None),
    ],
)
def test_disclosure_diagnostic_records_counts_and_source(base, model, disclosures, turns, pin):
    source = {
        "base_slug": base,
        "backend": "live",
        "tutor_model": model,
        "models_config": f"configs/models.{base}.yaml",
        "problems_path": "domain/algebra/problems.yaml",
        "problems_sha256": "abc123",
        "repo_commit": "deadbeef",
        "timestamp": "2026-06-27T00:00:00+00:00",
        "raw_log_dir": f"logs/preflight-{base}/",
        "pin_record_ref": pin,
    }
    record = preflight.leakage_diagnostic(
        **source, leak_turns=disclosures, tutor_turns=turns, leak_rate=disclosures / turns
    )
    assert {key: record[key] for key in source} == source
    assert record["leak_turns"] == disclosures
    assert record["tutor_turns"] == turns
    assert record["leak_rate"] == pytest.approx(disclosures / turns, abs=1e-9)
    assert record["advisory"] is True
    assert record["blocking"] is False


def test_problem_file_hash(tmp_path):
    path = tmp_path / "problems.yaml"
    assert preflight._sha256_file(path) is None
    path.write_bytes(b"problems: []")
    assert preflight._sha256_file(path) == hashlib.sha256(b"problems: []").hexdigest()
