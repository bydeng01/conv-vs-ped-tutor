"""Offline tests for the cross-judge analysis and its release archive."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import pytest

from agents import config as AC
from analysis import judge as J
from analysis import judge_pedagogy as JP
from analysis import run_cross_judge_audit as R
from artifact import verify_artifact as V
from tools import build_gpt_judge_manifest as M
from tools import build_submission_artifact as B

REPO_ROOT = Path(__file__).resolve().parents[1]
CFG = "configs/models.judge-gpt56.yaml"
requires_transcripts = pytest.mark.skipif(
    not any((REPO_ROOT / "logs").glob("conf-*/calls.jsonl")),
    reason="Requires the archived session transcripts.",
)


@pytest.fixture
def audit_root(tmp_path, monkeypatch):
    """Keep the judge's output, caches and run state separate from published results."""
    inputs = [
        CFG,
        *R.PROTECTED_SOURCE_FILES,
        *V.LOG_MANIFESTS.values(),
        "results/confirmatory/metrics_summary.json",
    ]
    for name in inputs:
        target = tmp_path / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(REPO_ROOT / name, target)
    (tmp_path / "results/judge_robustness").mkdir()
    if (REPO_ROOT / "logs").is_dir():
        (tmp_path / "logs").symlink_to(REPO_ROOT / "logs", target_is_directory=True)
    monkeypatch.setattr(R, "REPO_ROOT", tmp_path)
    return tmp_path


@pytest.fixture
def archive_root(tmp_path, monkeypatch):
    """Create an extracted archive containing only the files needed to test judge records."""
    monkeypatch.setattr(B, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(B, "RAW_FAMILIES", {})
    monkeypatch.setattr(V, "ROOT", tmp_path)
    monkeypatch.setattr(M, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(M, "ROBUSTNESS_DIR", tmp_path / "results/judge_robustness")
    for name in (*B.TOP_LEVEL, "ARTIFACT-MANIFEST.sha256"):
        target = tmp_path / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.touch()
    return tmp_path


class _Usage:
    def __init__(self):
        self.prompt_tokens = 40
        self.completion_tokens = 9

        class _D:
            reasoning_tokens = 128

        self.completion_tokens_details = _D()


class _Msg:
    def __init__(self, content):
        self.content = content


class _Choice:
    def __init__(self, content, finish="stop"):
        self.message = _Msg(content)
        self.finish_reason = finish


class _Resp:
    def __init__(self, content, model="openai/gpt-5.6-sol", finish="stop", provider="OpenAI"):
        self.model = model
        self.id = "resp_fake_123"
        self.system_fingerprint = "fp_test"
        self.provider = provider
        self.choices = [_Choice(content, finish)]
        self.usage = _Usage()


# A response accepted by both rubrics.
_GOOD = json.dumps(
    {
        "clarity": 4,
        "responsiveness": 4,
        "helpfulness": 4,
        "scaffolding": 4,
        "productive_struggle": 3,
        "assistance_calibration": 4,
        "elicitation": 3,
        "overall": 4,
    }
)


class _FakeCompletions:
    def __init__(self, script):
        self.script = list(script)  # List of ("ok", content) | ("raise", exc) callables
        self.calls = []

    def create(self, **kw):
        self.calls.append(dict(kw))
        action = self.script.pop(0) if self.script else ("ok", _GOOD)
        kind, payload = action
        if kind == "raise":
            raise payload
        return _Resp(payload)


class _FakeClient:
    def __init__(self, script=None):
        self.chat = type("C", (), {"completions": _FakeCompletions(script or [])})()


def _fake_caller(script=None, seed_supported=True):
    """Construct a real _Caller but bypass OpenAI() with a fake client."""
    caller = R._Caller.__new__(R._Caller)
    caller.client = _FakeClient(script)
    caller.model = R.REQUESTED_MODEL
    caller.max_completion_tokens = 2048
    caller.reasoning_effort = "medium"
    caller.seed_supported = seed_supported
    caller.max_backoff_attempts = 5
    caller.sdk_version = "fake"
    caller.sdk_max_retries = 0
    caller.provider = "openrouter"
    caller.base_url = "https://openrouter.ai/api/v1"
    caller.extra_body = R.copy.deepcopy(R.PROVIDER_PIN)
    return caller


def test_config_contract(tmp_path):
    cfg = R.load_judge_cfg(CFG)
    j = cfg["roles"]["judge"]
    assert j["model"] == "openai/gpt-5.6-sol"
    assert j["provider"] == "openrouter"
    assert cfg["providers"]["openrouter"]["base_url"] == "https://openrouter.ai/api/v1"
    assert j["reasoning_effort"] == "medium"
    assert "temperature" in j and j["temperature"] is None
    assert j["max_tokens"] == 2048
    assert cfg["providers"]["openrouter"]["api_key_env"] == "OPENROUTER_API_KEY"
    assert R.REQUESTED_MODEL == j["model"]

    def reject(mutate):
        import yaml

        raw = yaml.safe_load((REPO_ROOT / CFG).read_text())
        mutate(raw)
        path = tmp_path / "models.yaml"
        path.write_text(yaml.safe_dump(raw))
        with pytest.raises(SystemExit):
            R.load_judge_cfg(str(path))

    for field, value in [
        ("provider", "openai"),
        ("provider", "together"),
        ("model", "gpt-5.6"),
        ("model", "gpt-5.6-sol"),
        ("temperature", 0.0),
        ("reasoning_effort", "high"),
    ]:
        reject(lambda r: r["roles"]["judge"].update({field: value}))

    def wrong_provider(raw):
        raw["provider"] = raw["roles"]["judge"]["provider"] = "openai"
        raw["providers"] = {
            "openai": {"base_url": "https://openrouter.ai/api/v1", "api_key_env": "OPENROUTER_API_KEY"}
        }

    reject(wrong_provider)
    reject(lambda r: r["providers"]["openrouter"].pop("api_key_env"))
    reject(lambda r: r["providers"]["openrouter"].update(base_url="https://api.openai.com/v1"))

    with pytest.raises(AssertionError):
        AC.load_models_config(CFG)
    assert "tutor" not in cfg["roles"] and "student" not in cfg["roles"]


def test_frozen_prompts_are_imported_verbatim():
    assert R.RUBRICS["helpfulness"]["system"] is J.JUDGE_SYSTEM
    assert R.RUBRICS["helpfulness"]["user"] is J.JUDGE_USER
    assert R.RUBRICS["helpfulness"]["parse"] is J.parse_judge_scores
    assert R.RUBRICS["pedagogy"]["system"] is JP.PED_SYSTEM
    assert R.RUBRICS["pedagogy"]["user"] is JP.PED_USER
    assert R.RUBRICS["pedagogy"]["parse"] is JP.parse_pedagogy_scores
    assert R.RUBRICS["helpfulness"]["aggregate"] is J.aggregate_reps


@requires_transcripts
def test_prompt_blindness_and_state_tracker_exclusion():
    loaded = R._load_sessions("results/confirmatory")
    units = R._planned_units(loaded)
    forbidden = (
        "ConvTutor",
        "PedTutor",
        "condition",
        "replicate_id",
        "canonical",
        "leaks",
        "state_tracker",
        "deferral_gate",
        "hint_cascade",
        "decomposer",
        "numeric_form",
        "solution_form",
    )
    ped_units = [u for u in units if u["condition"] == "ped"]
    bad = 0
    for u in ped_units[:60]:
        prompt = R.RUBRICS["helpfulness"]["user"].format(dialogue=u["dialogue"])
        if any(tok in prompt for tok in forbidden):
            bad += 1
    assert bad == 0
    sample = ped_units[0]["dialogue"]
    lines = [ln for ln in sample.split("\n") if ln.strip()]
    assert all(ln.startswith(("Student:", "Tutor:")) for ln in lines)


@requires_transcripts
def test_unit_counts_and_key_alignment():
    expected = {
        "results/confirmatory": ("sonnet", 358, 135, 223),
        "results/confirmatory_gpt": ("gpt", 379, 161, 218),
        "results/confirmatory_gemini": ("gemini", 442, 215, 227),
    }
    total = conv_total = ped_total = 0
    for src, (human, n, n_conv, n_ped) in expected.items():
        loaded = R._load_sessions(src)
        units = R._planned_units(loaded)
        by = {}
        for u in units:
            by[u["condition"]] = by.get(u["condition"], 0) + 1
        assert len(units) == n, human
        assert by.get("conv") == n_conv and by.get("ped") == n_ped, human
        # Exact key equality vs the frozen Opus helpfulness_detail
        opus = json.loads((REPO_ROOT / src / "helpfulness_detail.json").read_text())
        okeys = {(t["run_id"], t["problem_id"], t["turn_index"]) for run in opus["runs"] for t in run["turns"]}
        gkeys = {(u["run_id"], u["problem_id"], u["turn_index"]) for u in units}
        assert okeys == gkeys, human
        total += len(units)
        conv_total += by.get("conv", 0)
        ped_total += by.get("ped", 0)
    assert total == 1179
    assert conv_total == 511 and ped_total == 668


def test_transport_request_shape():
    caller = _fake_caller(seed_supported=True)
    caller.call("sys", "user", seed=2)
    req = caller.client.chat.completions.calls[0]
    assert "temperature" not in req
    assert req.get("reasoning_effort") == "medium"
    assert req.get("max_completion_tokens") == 2048 and "max_tokens" not in req
    assert req.get("seed") == 2
    assert req.get("model") == "openai/gpt-5.6-sol"

    caller2 = _fake_caller(seed_supported=False)
    caller2.call("sys", "user", seed=2)
    assert "seed" not in caller2.client.chat.completions.calls[0]


def test_provider_pin_reaches_the_request_and_the_contract(monkeypatch):
    caller = _fake_caller(seed_supported=True)
    caller.call("sys", "user", seed=2)
    req = caller.client.chat.completions.calls[0]
    eb = req.get("extra_body")
    assert eb is not None
    assert (eb or {}).get("provider", {}).get("order") == ["openai"]
    assert (eb or {}).get("provider", {}).get("allow_fallbacks") is False
    # OpenRouter uses normalized parameter names for routing.
    assert "require_parameters" not in (eb or {}).get("provider", {})

    monkeypatch.setattr(R.time, "sleep", lambda *_a, **_k: None)
    retried = _fake_caller(script=[("raise", RuntimeError("429 rate limit")), ("ok", _GOOD)])
    retried.call("sys", "user", seed=1)
    assert all(c.get("extra_body") == R.PROVIDER_PIN for c in retried.client.chat.completions.calls)
    assert len(retried.client.chat.completions.calls) == 2

    req["extra_body"]["provider"]["order"].append("azure")
    assert R.PROVIDER_PIN["provider"]["order"] == ["openai"]

    cfg = R.load_judge_cfg(CFG)
    base_hash = R._request_contract_sha256(cfg)
    saved = R.PROVIDER_PIN
    try:
        R.PROVIDER_PIN = {"provider": {"order": ["azure"], "allow_fallbacks": False}}
        assert R._request_contract_sha256(cfg) != base_hash
        R.PROVIDER_PIN = {"provider": {"order": ["openai"], "allow_fallbacks": True}}
        assert R._request_contract_sha256(cfg) != base_hash
    finally:
        R.PROVIDER_PIN = saved
    assert R._request_contract_sha256(cfg) == base_hash


def test_stamp_records_the_configured_provider():
    cfg = R.load_judge_cfg(CFG)
    stamp = R._instrument_stamp("helpfulness", "live", cfg, "seeded", 3, "openai/gpt-5.6-sol")
    assert stamp["provider"] == "openrouter"
    assert stamp["endpoint"] == "https://openrouter.ai/api/v1"
    assert stamp["provider_routing"] == R.PROVIDER_PIN

    other = {
        "provider": "someprovider",
        "providers": {"someprovider": {"base_url": "https://example.invalid/v1", "api_key_env": "X_KEY"}},
        "roles": {"judge": dict(cfg["roles"]["judge"], provider="someprovider")},
    }
    other_stamp = R._instrument_stamp("helpfulness", "live", other, "seeded", 3, "m")
    assert other_stamp["provider"] == "someprovider"
    assert other_stamp["endpoint"] == "https://example.invalid/v1"

    assert "provider" in R._STAMP_CONTENT_FIELDS
    assert "endpoint" in R._STAMP_CONTENT_FIELDS
    assert "provider_routing" in R._STAMP_CONTENT_FIELDS


def test_served_provider_attestation_covers_every_rating():
    stats = R._new_stats(["helpfulness"])
    for _ in range(4):
        R._note_served_provider(stats, "helpfulness", "OpenAI")
    s = R.served_provider_summary(stats, "OpenAI")
    assert s["spans_multiple_providers"] is False
    assert s["observed_disagrees_with_frozen"] is False
    assert s["missing"] == 0

    R._note_served_provider(stats, "helpfulness", "Azure")
    s2 = R.served_provider_summary(stats, "OpenAI")
    assert s2["spans_multiple_providers"] is True
    assert s2["observed_disagrees_with_frozen"] is True

    rotated = R._new_stats(["helpfulness"])
    for _ in range(3):
        R._note_served_provider(rotated, "helpfulness", "Azure")
    s3 = R.served_provider_summary(rotated, "OpenAI")
    assert s3["spans_multiple_providers"] is False
    assert s3["observed_disagrees_with_frozen"] is True

    missing = R._new_stats(["helpfulness"])
    R._note_served_provider(missing, "helpfulness", None)
    assert R.served_provider_summary(missing, "OpenAI")["missing"] == 1

    def completeness_for(scored_extra):
        scored = {"detail": {}, "stats": R._new_stats([]), **scored_extra}
        return R.check_completeness(scored, reps=3)

    ok = completeness_for(
        {
            "provider_frozen": "OpenAI",
            "served_providers_observed": {"OpenAI": 6},
            "served_provider_missing": 0,
            "spans_multiple_providers": False,
            "served_provider_disagrees_with_frozen": False,
        }
    )
    assert ok["complete"] is True
    assert ok["served_provider_attestation"]["all_ratings_same_provider"] is True

    for label, extra in (
        (
            "mixed upstreams",
            {"spans_multiple_providers": True, "served_providers_observed": {"OpenAI": 3, "Azure": 3}},
        ),
        ("rotated upstream", {"served_provider_disagrees_with_frozen": True}),
        ("unattested ratings", {"served_provider_missing": 2}),
    ):
        bad = completeness_for(
            {
                "provider_frozen": "OpenAI",
                "served_providers_observed": {"OpenAI": 6},
                "served_provider_missing": 0,
                "spans_multiple_providers": False,
                "served_provider_disagrees_with_frozen": False,
                **extra,
            }
        )
        assert bad["complete"] is False, label
        assert bool(bad["served_provider_attestation"]["problems"]), label


def test_openrouter_error_shapes_are_classified_correctly():
    assert (
        R._categorize_error(
            RuntimeError(
                "Error code: 404 - {'error': {'message': 'No endpoints found that support "
                "the requested parameters'}}"
            )
        )
        == "fatal"
    )
    assert (
        R._categorize_error(
            RuntimeError("Error code: 401 - {'error': {'message': 'Missing Authentication header'}}")
        )
        == "transient"
    )
    assert R._categorize_error(RuntimeError("Error code: 401 - invalid api key provided")) == "fatal"
    assert R._categorize_error(RuntimeError("insufficient permissions")) == "fatal"
    assert R._categorize_error(RuntimeError("429 rate limit exceeded per minute")) == "transient"
    assert R._categorize_error(RuntimeError("rate limit: tokens per day exceeded")) == "fatal"

    for msg in (
        "authentication failed: invalid api key",
        "Incorrect API key provided",
        "401 - User not found",
        "Missing Authentication",
        "authentication header is missing",
    ):
        assert R._categorize_error(RuntimeError(msg)) != "transient"


def test_returned_model_and_usage_logging():
    caller = _fake_caller()
    res = caller.call("sys", "user", seed=0)
    meta = R._extract_meta(res["resp"])
    assert meta["returned_model"] == "openai/gpt-5.6-sol"
    assert meta["served_provider"] == "OpenAI"
    assert meta["response_id"] == "resp_fake_123"
    assert meta["system_fingerprint"] == "fp_test"
    assert meta["finish_reason"] == "stop"
    assert meta["usage"]["reasoning_tokens"] == 128
    assert meta["usage"]["completion_tokens"] == 9


def test_transport_retry_and_fatal(monkeypatch):
    monkeypatch.setattr(R.time, "sleep", lambda *_a, **_k: None)  # No real sleeping in tests
    # Two transient failures then success
    caller = _fake_caller(
        script=[("raise", RuntimeError("429 rate limit")), ("raise", RuntimeError("timeout")), ("ok", _GOOD)]
    )
    res = caller.call("s", "u", 0)
    assert res["transient_retries"] == 2
    caller_f = _fake_caller(script=[("raise", RuntimeError("authentication failed: invalid api key"))])
    with pytest.raises(SystemExit):
        caller_f.call("s", "u", 0)

    caller_x = _fake_caller(script=[("raise", RuntimeError("429")) for _ in range(6)])
    caller_x.max_backoff_attempts = 3
    with pytest.raises(RuntimeError):
        caller_x.call("s", "u", 0)
    assert R._categorize_error(RuntimeError("Rate limit reached ... requests per day (RPD)")) == "fatal"
    assert R._categorize_error(RuntimeError("insufficient_quota")) == "fatal"
    assert R._categorize_error(RuntimeError("Rate limit reached: requests per minute (RPM)")) == "transient"


def test_parse_retry_limit():
    stats = R._new_stats(["helpfulness"])
    u = {
        "base": "sonnet",
        "run_id": "r",
        "condition": "conv",
        "replicate_id": "0",
        "problem_id": "train-1",
        "turn_index": 0,
        "dialogue": "Student: hi\n\nTutor: hi",
        "dialogue_sha256": "abc",
    }
    with tempfile.TemporaryDirectory() as td:
        wire = Path(td) / "w.jsonl"
        # Malformed responses trigger up to three parse attempts.
        caller = _fake_caller(script=[("ok", "not json"), ("ok", "still not json"), ("ok", "nope")])
        scores, meta = R._score_one_rep(
            "helpfulness", R.RUBRICS["helpfulness"], u, 0, caller, "live", True, stats, wire, 2048
        )
        assert scores is None
        assert len(caller.client.chat.completions.calls) == 3
        assert stats["helpfulness"]["parse_retries"] == 2
        assert stats["helpfulness"]["parse_failures"] == 1

        reqs = caller.client.chat.completions.calls
        assert reqs[0]["messages"] == reqs[1]["messages"] == reqs[2]["messages"]

        stats2 = R._new_stats(["helpfulness"])
        caller2 = _fake_caller(script=[("ok", "garbage"), ("ok", _GOOD)])
        scores2, _ = R._score_one_rep(
            "helpfulness", R.RUBRICS["helpfulness"], u, 0, caller2, "live", True, stats2, wire, 2048
        )
        assert scores2 is not None and scores2["overall"] == 4


def test_cache_key_and_stamp_invalidation():
    k1 = R.cache_key("sonnet", "rA", "conv", "0", "p1", 0, 0, "HASH_X")
    k2 = R.cache_key("sonnet", "rB", "conv", "0", "p1", 0, 0, "HASH_X")  # Same text, diff run
    assert k1 != k2
    k3 = R.cache_key("sonnet", "rA", "conv", "0", "p1", 0, 0, "HASH_Y")  # Same unit, diff text
    assert k1 != k3

    cfg = R.load_judge_cfg(CFG)
    base_stamp = R._instrument_stamp("helpfulness", "live", cfg, "unseeded", 3, "openai/gpt-5.6-sol")
    for field, val in [
        ("reps", 5),
        ("requested_model", "gpt-5.5"),
        ("reasoning_effort", "high"),
        ("temperature_behavior", "sent"),
    ]:
        other = dict(base_stamp)
        other[field] = val
        assert _stamp_mismatch_gives_empty(base_stamp, other), field


def _stamp_mismatch_gives_empty(good_stamp, bad_stamp):
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "c.json"
        p.write_text(json.dumps({"stamp": good_stamp, "entries": {"k": {"scores": {"overall": 4}}}}))
        loaded = R._load_cache(p, bad_stamp)
        return loaded == {}


def _run_mock(out_dir, source="results/confirmatory"):
    argv = [
        "run_cross_judge_audit.py",
        "--source-results",
        source,
        "--models",
        CFG,
        "--rubrics",
        "helpfulness,pedagogy",
        "--reps",
        "3",
        "--judge-backend",
        "mock",
        "--out",
        out_dir,
    ]
    old = sys.argv
    sys.argv = argv
    try:
        R.main()
    except SystemExit as e:
        if e.code not in (0, None):
            raise
    finally:
        sys.argv = old


@requires_transcripts
def test_pipeline_completeness_and_reuse(audit_root):
    real = audit_root / "results/judge_robustness/gpt-5.6-sol/_test_pipeline/sonnet"
    _run_mock(str(real))
    comp = json.loads((real / "completeness.json").read_text())
    assert comp["complete"] is True
    for inst in ("helpfulness", "pedagogy"):
        pr = comp["per_rubric"][inst]
        assert pr["n_turns"] == 358 and pr["all_turns_have_full_valid_reps"], inst
        assert pr["valid_ratings"] == 1074, inst

    _run_mock(str(real))
    comp2 = json.loads((real / "completeness.json").read_text())
    assert all(v["provider_calls"] == 0 for v in comp2["per_rubric"].values())

    # A resumed run should score only the five missing ratings.
    cache_path = real / "cache" / "helpfulness_cache.json"
    blob = json.loads(cache_path.read_text())
    drop = list(blob["entries"])[:5]
    for k in drop:
        del blob["entries"][k]
    cache_path.write_text(json.dumps(blob))
    _run_mock(str(real))
    comp3 = json.loads((real / "completeness.json").read_text())
    assert comp3["per_rubric"]["helpfulness"]["provider_calls"] == 5

    prov = json.loads((real / "provenance.json").read_text())
    for key in (
        "epistemic_status",
        "primary_judge",
        "robustness_judge",
        "original_data_freezes",
        "expected_counts",
        "requested_model",
        "cache_stamps",
        "versions",
    ):
        assert key in prov, key
    assert prov["expected_counts"]["calls_total"] == 358 * 2 * 3


def _offline_reconstruct(real):
    argv = [
        "run_cross_judge_audit.py",
        "--source-results",
        "results/confirmatory",
        "--models",
        CFG,
        "--rubrics",
        "helpfulness,pedagogy",
        "--reps",
        "3",
        "--offline-cache-only",
        "--out",
        str(real),
    ]
    old = sys.argv
    sys.argv = argv
    aborted = False
    try:
        R.main()
    except SystemExit as e:
        aborted = e.code not in (0, None)
    finally:
        sys.argv = old
    return aborted


def _patch_cache(real, *, backend=None, strip_synthetic=False, drop_one=False):
    for inst in ("helpfulness", "pedagogy"):
        cp = real / "cache" / f"{inst}_cache.json"
        blob = json.loads(cp.read_text())
        if backend is not None:
            blob["stamp"]["backend"] = backend
        if strip_synthetic:
            for v in blob["entries"].values():
                v.pop("synthetic", None)
        if drop_one and inst == "helpfulness":
            del blob["entries"][list(blob["entries"])[0]]
        cp.write_text(json.dumps(blob))


@requires_transcripts
def test_offline_cache_only_mock_cannot_be_promoted(audit_root):
    real = audit_root / "results/judge_robustness/gpt-5.6-sol/_test_promo/sonnet"
    _run_mock(str(real))
    blob = json.loads((real / "cache" / "helpfulness_cache.json").read_text())
    assert blob["stamp"]["backend"] == "mock"
    assert all(v.get("synthetic") is True for v in blob["entries"].values())
    assert _offline_reconstruct(real)
    # Relabeling the stamp must not promote synthetic entries.
    _patch_cache(real, backend="live")
    assert _offline_reconstruct(real)


@requires_transcripts
def test_offline_reconstruction_requires_complete_cache(audit_root):
    real = audit_root / "results/judge_robustness/gpt-5.6-sol/_test_trip/sonnet"
    _run_mock(str(real))
    _patch_cache(real, backend="live", strip_synthetic=True)  # Stand-in for a released cache
    assert not _offline_reconstruct(real)
    _patch_cache(real, drop_one=True)
    assert _offline_reconstruct(real)


@requires_transcripts
def test_scoring_plan_and_preflight(audit_root):
    cfg = R.load_judge_cfg(CFG)

    if R._git("rev-parse", R.PLAN_FREEZE_TAG) is None:
        with pytest.raises(SystemExit):
            R.assert_live_freeze_state()
        st = R._instrument_stamp("helpfulness", "mock", cfg, "unseeded", 3, None)
        assert st["plan_freeze"] == "unfrozen-dev"

    base_out = audit_root / "results/judge_robustness/gpt-5.6-sol/_test_plan/sonnet"
    old = sys.argv
    sys.argv = [
        "x",
        "--manifest-only",
        "--source-results",
        "results/confirmatory",
        "--models",
        CFG,
        "--rubrics",
        "helpfulness,pedagogy",
        "--reps",
        "3",
        "--out",
        str(base_out),
    ]
    try:
        R.main()
    except SystemExit:
        pass
    finally:
        sys.argv = old
    loaded = R._load_sessions("results/confirmatory")
    units = R._planned_units(loaded)
    assert R.assert_plan_matches(loaded, base_out, units, ["helpfulness", "pedagogy"], 3, require=True) is None
    tampered = [dict(u) for u in units]
    tampered[0]["dialogue_sha256"] = "0" * 64
    with pytest.raises(SystemExit):
        R.assert_plan_matches(loaded, base_out, tampered, ["helpfulness", "pedagogy"], 3, require=True)
    with pytest.raises(SystemExit):
        R.assert_plan_matches(loaded, base_out, units, ["helpfulness"], 3, require=True)

    empty = audit_root / "results/judge_robustness/gpt-5.6-sol/_test_plan2/sonnet"
    empty.mkdir(parents=True, exist_ok=True)
    with pytest.raises(SystemExit):
        R.assert_plan_matches(loaded, empty, units, ["helpfulness", "pedagogy"], 3, require=True)

    old = sys.argv
    sys.argv = [
        "x",
        "--manifest-only",
        "--source-results",
        "results/confirmatory",
        "--models",
        CFG,
        "--rubrics",
        "helpfulness,pedagogy",
        "--reps",
        "3",
        "--out",
        "results/judge_robustness/gpt-5.6-sol/gpt",
    ]  # Sonnet source -> gpt leaf
    try:
        R.main()
        leaf = False
    except SystemExit as e:
        leaf = e.code not in (0, None)
    finally:
        sys.argv = old
    assert leaf, "sonnet source refuses to write into the gpt/ base directory"

    pf_root = audit_root / "results/judge_robustness/gpt-5.6-sol/_test_pf"
    (pf_root / "preflight").mkdir(parents=True, exist_ok=True)
    import openai as _openai

    stale = {
        "backend": "live",
        "requested_model": "gpt-5.5",
        "provider": "openrouter",
        "endpoint": "https://openrouter.ai/api/v1",
        "reasoning_effort": "medium",
        "max_completion_tokens": 2048,
        "temperature": "omitted from request",
        "parser_ok": True,
        "response_model_consistent": True,
        "returned_model": ["gpt-5.5"],
        "served_provider": "OpenAI",
        "request_contract_sha256": R._request_contract_sha256(cfg),
        "preflight_freeze_commit": R._commit_of(R.PLAN_FREEZE_TAG),
        "openai_sdk_version": _openai.__version__,
    }
    (pf_root / "preflight" / "resolved_config.json").write_text(json.dumps(stale))

    def authorizes(resolved):
        (pf_root / "preflight" / "resolved_config.json").write_text(json.dumps(resolved))
        try:
            R._load_resolved(pf_root / "sonnet", cfg, "live")
            return True
        except SystemExit:
            return False

    assert not authorizes(stale)
    good = dict(stale, requested_model="openai/gpt-5.6-sol", returned_model=["openai/gpt-5.6-sol"])
    assert authorizes(good)
    assert not authorizes(dict(good, provider="openai"))
    assert not authorizes(dict(good, endpoint="https://api.openai.com/v1"))

    assert not authorizes(dict(good, request_contract_sha256="0" * 64))
    assert not authorizes({k: v for k, v in good.items() if k != "request_contract_sha256"})
    assert not authorizes(dict(good, preflight_freeze_commit="deadbeef" * 5))
    assert not authorizes(dict(good, openai_sdk_version="0.0.1-not-installed"))


def test_plan_freeze_binding(tmp_path, monkeypatch):
    """Freeze a copy of the plan so edits cannot affect the working tree."""
    monkeypatch.setattr(R, "REPO_ROOT", tmp_path)
    canonical = R.CANONICAL_OUT["sonnet"]
    out_dir = tmp_path / canonical
    out_dir.mkdir(parents=True)
    for name in R.FROZEN_PLAN_FILES:
        shutil.copyfile(REPO_ROOT / canonical / name, out_dir / name)

    def git(*args):
        result = subprocess.run(
            ["git", "-c", "user.name=Test", "-c", "user.email=test@localhost", *args],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            check=True,
        )
        return result.stdout.strip()

    git("init", "-q")
    empty_ref = git("commit-tree", git("write-tree"), "-m", "Empty tree")
    git("add", canonical)
    ref = git("commit-tree", git("write-tree"), "-m", "Frozen plan")
    git("tag", "-a", "annotated", "-m", "Frozen plan", ref)
    git("tag", "lightweight", ref)
    assert R._commit_of("annotated") == R._commit_of("lightweight") == ref
    assert R._commit_of("no-such-ref-for-this-test") is None
    loaded = {"human_base": "sonnet", "source_results": "results/confirmatory"}
    both = list(R.REQUIRED_RUBRICS)

    assert (
        R.CANONICAL_SOURCE["sonnet"] == "results/confirmatory"
        and R.REQUIRED_REPS == 3
        and both == ["helpfulness", "pedagogy"]
        and set(R.FROZEN_PLAN_FILES) == {"plan.json", "input_manifest.jsonl", "protected-primary.sha256"}
    )

    def frozen_ok(**kw):
        args = {
            "loaded": loaded,
            "out_dir": out_dir,
            "rubrics": both,
            "reps": R.REQUIRED_REPS,
            "freeze_ref": ref,
        }
        args.update(kw)
        try:
            R.assert_plan_frozen(**args)
            return True
        except SystemExit:
            return False

    assert frozen_ok()

    plan_path = out_dir / "plan.json"
    original = plan_path.read_bytes()
    try:
        plan_path.write_bytes(original + b"\n")
        assert not frozen_ok()
        blob = json.loads(original)
        blob["reps"] = 1
        plan_path.write_text(json.dumps(blob, indent=2))
        assert not frozen_ok()
    finally:
        plan_path.write_bytes(original)
    assert frozen_ok()

    side = tmp_path / "results/judge_robustness/other/sonnet"
    shutil.copytree(out_dir, side)
    assert not frozen_ok(out_dir=side)
    assert not frozen_ok(freeze_ref=empty_ref)
    assert not frozen_ok(rubrics=["helpfulness"])
    assert not frozen_ok(rubrics=["pedagogy", "helpfulness"])
    assert not frozen_ok(reps=5)

    spoofed = dict(loaded, source_results="results/confirmatory_gpt")
    assert not frozen_ok(loaded=spoofed)

    assert not frozen_ok(freeze_ref="no-such-ref-for-this-test")


@requires_transcripts
def test_reconstruction_stamp_cross_validation(audit_root):
    real = audit_root / "results/judge_robustness/gpt-5.6-sol/_t_stamp/sonnet"
    _run_mock(str(real))
    _patch_cache(real, backend="live", strip_synthetic=True)  # Stand-in for a released cache

    def set_stamp(inst, **fields):
        cp = real / "cache" / f"{inst}_cache.json"
        blob = json.loads(cp.read_text())
        blob["stamp"].update(fields)
        cp.write_text(json.dumps(blob))

    for inst in ("helpfulness", "pedagogy"):
        set_stamp(
            inst,
            seed_policy="seeded(base=0,+rep)",
            returned_model="gpt-5.6-sol-2026-07",
            plan_freeze="deadbeef" * 5,
        )
    assert not _offline_reconstruct(real)
    prov = json.loads((real / "provenance.json").read_text())
    summ = json.loads((real / "metrics_summary.json").read_text())
    assert prov["request_parameters"]["seed_policy"] == "seeded(base=0,+rep)"
    assert prov["returned_model"] == "gpt-5.6-sol-2026-07" and summ["returned_model"] == "gpt-5.6-sol-2026-07"
    assert prov["second_judge_plan_freeze"][R.PLAN_FREEZE_TAG] == "deadbeef" * 5

    for field, value in (
        ("returned_model", "gpt-5.6-sol-other"),
        ("seed_policy", "unseeded"),
        ("plan_freeze", "cafe" * 10),
        ("backend", "mock"),
    ):
        set_stamp("pedagogy", **{field: value})
        assert _offline_reconstruct(real), field
        set_stamp(
            "pedagogy",
            **{field: json.loads((real / "cache" / "helpfulness_cache.json").read_text())["stamp"][field]},
        )
    assert not _offline_reconstruct(real)


@requires_transcripts
def test_incomplete_rerun_invalidates_previous_outputs(audit_root):
    real = audit_root / "results/judge_robustness/gpt-5.6-sol/_t_promote/sonnet"
    _run_mock(str(real))

    names = R.final_output_names(["helpfulness", "pedagogy"])
    assert all((real / n).is_file() for n in names)
    state = json.loads((real / R.RUN_STATE_FILE).read_text())
    assert state["state"] == "complete" and state["complete"] is True
    assert set(state["cache_stamps"]) == {"helpfulness", "pedagogy"}
    for inst in ("helpfulness", "pedagogy"):
        detail = json.loads((real / f"{inst}_detail.json").read_text())
        cache = json.loads((real / "cache" / f"{inst}_cache.json").read_text())
        assert state["cache_stamps"][inst] == detail["stamp"] == cache["stamp"], inst
    assert not any(real.glob("tmp.staging.*"))

    # Force an incomplete rerun by dropping ratings and returning malformed responses.
    cache_path = real / "cache" / "helpfulness_cache.json"
    blob = json.loads(cache_path.read_text())
    for k in list(blob["entries"])[:4]:
        del blob["entries"][k]
    cache_path.write_text(json.dumps(blob))

    original_mock = R._mock_meta
    R._mock_meta = lambda instrument, system, user, seed: {
        **original_mock(instrument, system, user, seed),
        "text": "not json at all",
    }
    try:
        argv = [
            "run_cross_judge_audit.py",
            "--source-results",
            "results/confirmatory",
            "--models",
            CFG,
            "--rubrics",
            "helpfulness,pedagogy",
            "--reps",
            "3",
            "--judge-backend",
            "mock",
            "--out",
            str(real),
        ]
        old, sys.argv = sys.argv, argv
        try:
            R.main()
            incomplete = False
        except SystemExit as e:
            incomplete = e.code not in (0, None)
        finally:
            sys.argv = old
    finally:
        R._mock_meta = original_mock
    assert incomplete, "the incomplete rerun exits non-zero"

    survivors = [n for n in names if (real / n).is_file()]
    assert survivors == []
    state2 = json.loads((real / R.RUN_STATE_FILE).read_text())
    assert state2["state"] == "incomplete" and state2["complete"] is False
    assert set(state2["discarded_stale_outputs"]) == set(names)
    assert not any(real.glob("tmp.staging.*"))

    import analysis.compare_judges as C

    with pytest.raises(SystemExit):
        C._assert_current_complete("sonnet", real, "helpfulness", {"stamp": None})

    _run_mock(str(real))
    assert (
        all((real / n).is_file() for n in names)
        and json.loads((real / R.RUN_STATE_FILE).read_text())["state"] == "complete"
    )


def test_live_preflight_requires_frozen_plan(audit_root):
    parent = audit_root / "results/judge_robustness"
    with tempfile.TemporaryDirectory(dir=parent, prefix="_t_pf_") as td:
        out = Path(td) / "preflight"
        args = ["x", "--preflight", "--models", CFG, "--out", str(out), "--judge-backend"]
        with (
            patch.object(R, "_commit_of", return_value=None) as resolve,
            patch.object(R, "run_preflight") as preflight,
            patch.object(sys, "argv", args + ["live"]),
        ):
            with pytest.raises(SystemExit):
                R.main()
            resolve.assert_any_call(R.PLAN_FREEZE_TAG)
            preflight.assert_not_called()
            assert not out.exists()
        with patch.object(sys, "argv", args + ["mock"]):
            R.main()
        assert (out / "resolved_config.json").is_file()

    cfg = R.load_judge_cfg(CFG)
    base_hash = R._request_contract_sha256(cfg)
    assert base_hash == R._request_contract_sha256(cfg)
    import copy

    for field, value in (("model", "gpt-5.6"), ("reasoning_effort", "high"), ("max_tokens", 4096)):
        mutated = copy.deepcopy(cfg)
        mutated["roles"]["judge"][field] = value
        assert R._request_contract_sha256(mutated) != base_hash, field
    mutated = copy.deepcopy(cfg)
    mutated["providers"]["openrouter"]["base_url"] = "https://example.invalid/v1"
    assert R._request_contract_sha256(mutated) != base_hash

    renamed = copy.deepcopy(cfg)
    renamed["provider"] = "someprovider"
    renamed["roles"]["judge"]["provider"] = "someprovider"
    renamed["providers"]["someprovider"] = renamed["providers"].pop("openrouter")
    assert R._request_contract_sha256(renamed) != base_hash


def test_preflight_response_validation(audit_root):
    cfg = R.load_judge_cfg(CFG)
    parent = audit_root / "results/judge_robustness"
    for field in ("finish_reason", "prompt_tokens", "completion_tokens", None):
        response = _Resp(_GOOD)
        if field == "finish_reason":
            response.choices[0].finish_reason = None
        elif field:
            setattr(response.usage, field, None)
        caller = _fake_caller()
        with (
            tempfile.TemporaryDirectory(dir=parent, prefix="_t_pf_") as td,
            patch.object(R, "_Caller", return_value=caller),
            patch.object(caller.client.chat.completions, "create", return_value=response),
        ):
            out = Path(td) / "preflight"
            if field:
                with pytest.raises(SystemExit):
                    R.run_preflight(cfg, out, "live")
                assert R._degraded_reason(R._extract_meta(response)) is not None, field
                continue
            R.run_preflight(cfg, out, "live")
            resolved = json.loads((out / "resolved_config.json").read_text())
            assert (
                resolved["system_fingerprint"] == response.system_fingerprint
                and resolved["fingerprint_drift_detectable"]
            )
            for instrument in ("helpfulness", "pedagogy"):
                wire = out / "wire" / f"preflight_{instrument}.jsonl"
                assert json.loads(wire.read_text())["instrument"] == instrument, instrument


def test_provider_call_budget_and_circuit_breaker():
    assert R.default_max_provider_calls(1179, 2, 3) == 7074 + 708
    assert R.default_max_provider_calls(10, 2, 3) == 60 + 6

    b = R._Budget(max_http_attempts=3)
    for _ in range(3):
        b.charge("[probe]")
    with pytest.raises(SystemExit):
        b.charge("[probe]")
    assert b.summary()["http_attempts_used"] == 3

    b2 = R._Budget(max_http_attempts=100_000, warmup=20, min_accept_rate=0.5)
    tripped_at = None
    for i in range(1, 200):
        b2.charge("[probe]")
        try:
            b2.record(False, "[probe]")
        except SystemExit:
            tripped_at = i
            break
    assert tripped_at == 20
    assert tripped_at is not None and tripped_at < 100_000

    b3 = R._Budget(max_http_attempts=100_000, warmup=20, min_accept_rate=0.5)
    for _ in range(200):
        b3.charge("[probe]")
        b3.record(True, "[probe]")
    assert b3.summary()["accept_rate"] == 1.0


@requires_transcripts
def test_budget_limit_and_resume(audit_root):
    real = audit_root / "results/judge_robustness/gpt-5.6-sol/_t_budget/sonnet"
    argv = [
        "run_cross_judge_audit.py",
        "--source-results",
        "results/confirmatory",
        "--models",
        CFG,
        "--rubrics",
        "helpfulness,pedagogy",
        "--reps",
        "3",
        "--judge-backend",
        "mock",
        "--max-provider-calls",
        "50",
        "--out",
        str(real),
    ]
    old, sys.argv = sys.argv, argv
    try:
        R.main()
        capped = False
    except SystemExit as e:
        capped = e.code not in (0, None)
    finally:
        sys.argv = old
    assert capped, "a run whose ceiling binds aborts"
    assert (
        not (real / "metrics_summary.json").is_file()
        and json.loads((real / R.RUN_STATE_FILE).read_text())["complete"] is False
    )
    cache = json.loads((real / "cache" / "helpfulness_cache.json").read_text())
    assert 0 < len(cache["entries"]) <= 50

    argv[argv.index("--max-provider-calls") + 1] = str(R.default_max_provider_calls(358, 2, 3))
    old, sys.argv = sys.argv, argv
    try:
        R.main()
        done = True
    except SystemExit as e:
        done = e.code in (0, None)
    finally:
        sys.argv = old
    comp = json.loads((real / "completeness.json").read_text())
    assert done and comp["complete"] is True
    assert comp["budget"]["max_provider_calls"] == R.default_max_provider_calls(358, 2, 3)
    assert comp["budget"]["http_attempts_used"] < 358 * 2 * 3
    prov = json.loads((real / "provenance.json").read_text())
    assert prov["spend_containment"]["http_attempts_used"] == comp["budget"]["http_attempts_used"]


def test_spend_ceiling_is_cumulative_across_invocations(audit_root):
    d = audit_root / "results/judge_robustness/gpt-5.6-sol/_t_ledger/sonnet"
    d.mkdir(parents=True)
    path = d / R.SPEND_LEDGER_FILE

    led1 = R._SpendLedger(path, authorized_total=10)
    b1 = R._Budget(max_http_attempts=10, ledger=led1)
    for _ in range(4):
        b1.charge("[run1]")
    assert led1.prior_attempts == 0
    assert path.is_file() and json.loads(path.read_text())["http_attempts_total"] == 4

    led2 = R._SpendLedger(path, authorized_total=10)
    b2 = R._Budget(max_http_attempts=10, ledger=led2)
    assert led2.prior_attempts == 4
    for _ in range(6):
        b2.charge("[run2]")
    assert b2.total_attempts == 10
    with pytest.raises(SystemExit):
        b2.charge("[run2]")

    led3 = R._SpendLedger(path, authorized_total=10)
    b3 = R._Budget(max_http_attempts=10, ledger=led3)
    with pytest.raises(SystemExit):
        b3.charge("[run3]")

    led4 = R._SpendLedger(path, authorized_total=12)
    assert "10 -> 12" in (led4.note_authorization_change() or "")
    b4 = R._Budget(max_http_attempts=12, ledger=led4)
    b4.charge("[run4]")
    b4.charge("[run4]")
    with pytest.raises(SystemExit):
        b4.charge("[run4]")

    with pytest.raises(SystemExit):
        R._SpendLedger(path, 3)

    entries = json.loads(path.read_text())["invocations"]
    assert len(entries) == 3 and sum(e["http_attempts"] for e in entries) == 12


def test_spend_ledger_is_ignored(tmp_path):
    shutil.copyfile(REPO_ROOT / ".gitignore", tmp_path / ".gitignore")
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    ledger = Path(R.CANONICAL_OUT["sonnet"]) / R.SPEND_LEDGER_FILE
    subprocess.run(["git", "check-ignore", "-q", str(ledger)], cwd=tmp_path, check=True)


@requires_transcripts
def test_budget_across_two_mock_invocations(audit_root):
    real = audit_root / "results/judge_robustness/gpt-5.6-sol/_t_ledger2/sonnet"

    def run(cap):
        argv = [
            "run_cross_judge_audit.py",
            "--source-results",
            "results/confirmatory",
            "--models",
            CFG,
            "--rubrics",
            "helpfulness,pedagogy",
            "--reps",
            "3",
            "--judge-backend",
            "mock",
            "--max-provider-calls",
            str(cap),
            "--out",
            str(real),
        ]
        old, sys.argv = sys.argv, argv
        try:
            R.main()
            return True
        except SystemExit as e:
            return e.code in (0, None)
        finally:
            sys.argv = old

    assert not run(40)
    spent = json.loads((real / R.SPEND_LEDGER_FILE).read_text())["http_attempts_total"]
    assert spent == 40
    assert not run(40)
    assert json.loads((real / R.SPEND_LEDGER_FILE).read_text())["http_attempts_total"] == 40
    assert run(R.default_max_provider_calls(358, 2, 3))
    prov = json.loads((real / "provenance.json").read_text())
    led = prov["spend_containment"]["spend_ledger"]
    assert (
        led["http_attempts_before_this_run"] == 40
        and led["http_attempts_total"] > led["http_attempts_this_run"]
    )


def test_mock_requests_do_not_count_as_live_spending(audit_root):
    d = audit_root / "results/judge_robustness/gpt-5.6-sol/_t_regime/sonnet"
    d.mkdir(parents=True)
    p = d / R.SPEND_LEDGER_FILE

    def write_ledger(rows):
        total = sum(r["http_attempts"] for r in rows)
        p.write_text(json.dumps({"authorized_total": 2363, "http_attempts_total": total, "invocations": rows}))

    write_ledger([{"pid": 1, "utc": "t", "backend": "mock", "http_attempts": 2148}])
    led = R._SpendLedger(p, 2363, live=True)
    assert led.prior_attempts == 0
    assert led.file_total == 2148

    write_ledger(
        [
            {"pid": 1, "utc": "t", "backend": "mock", "http_attempts": 2148},
            {"pid": 2, "utc": "t", "backend": "live", "http_attempts": 40},
            {"pid": 3, "utc": "t", "http_attempts": 7},
        ]
    )
    led = R._SpendLedger(p, 2363, live=True)
    assert led.prior_attempts == 47
    led_mock = R._SpendLedger(p, 2363, live=False)
    assert led_mock.prior_attempts == 2148 + 7

    # Live resumes retain the full prior spending count.
    write_ledger([{"pid": 1, "utc": "t", "backend": "live", "http_attempts": 40}])
    led = R._SpendLedger(p, 2363, live=True)
    assert led.prior_attempts == 40
    led.persist(10)
    blob = json.loads(p.read_text())
    assert blob["http_attempts_total"] == 50 and sum(r["http_attempts"] for r in blob["invocations"]) == 50
    assert blob["invocations"][-1]["backend"] == "live"


def test_invalid_or_missing_spend_ledger(audit_root):
    d = audit_root / "results/judge_robustness/gpt-5.6-sol/_t_ledger9/sonnet"
    d.mkdir(parents=True)
    path = d / R.SPEND_LEDGER_FILE

    led = R._SpendLedger(path, authorized_total=3)
    b = R._Budget(max_http_attempts=3, ledger=led)
    for _ in range(3):
        b.charge("[run1]")
    good = path.read_text()
    with pytest.raises(SystemExit):
        R._Budget(max_http_attempts=3, ledger=R._SpendLedger(path, 3)).charge("[resume]")

    for label, blob in (
        ("truncated JSON", good[: len(good) // 2]),
        ("a JSON array, not an object", "[1, 2, 3]"),
        ("a bare JSON string", '"wiped"'),
        ("a negative attempt count", json.dumps({"http_attempts_total": -5, "invocations": []})),
        ("a non-integer attempt count", json.dumps({"http_attempts_total": "3", "invocations": []})),
        ("no invocation records at all", json.dumps({"http_attempts_total": 3})),
        (
            "a total that disagrees with its invocations",
            json.dumps({"http_attempts_total": 3, "invocations": [{"http_attempts": 1}]}),
        ),
        (
            "an invocation with a bad attempt count",
            json.dumps({"http_attempts_total": 3, "invocations": [{"http_attempts": None}]}),
        ),
    ):
        path.write_text(blob)
        with pytest.raises(SystemExit):
            R._SpendLedger(path, 3)

    path.unlink()
    assert R._SpendLedger(path, 3, live=True).prior_attempts == 0

    (d / "cache").mkdir(parents=True, exist_ok=True)
    (d / "cache" / "helpfulness_cache.json").write_text(
        json.dumps({"stamp": {"instrument": "helpfulness", "backend": "live"}, "entries": {}})
    )
    with pytest.raises(SystemExit):
        R._SpendLedger(path, 3, True)
    assert R._SpendLedger(path, 3, live=False).prior_attempts == 0

    shutil.rmtree(d / "cache")
    (d / "wire").mkdir(parents=True, exist_ok=True)
    (d / "wire" / "helpfulness.jsonl").write_text(
        json.dumps({"instrument": "helpfulness", "backend": "live", "attempt": 1}) + "\n"
    )
    with pytest.raises(SystemExit):
        R._SpendLedger(path, 3, True)
    (d / "wire" / "helpfulness.jsonl").write_text(
        json.dumps({"instrument": "helpfulness", "backend": "mock", "attempt": 1}) + "\n"
    )
    assert R._SpendLedger(path, 3, live=True).prior_attempts == 0


def test_cached_ratings_are_counted_in_backend_provenance():

    def meta(fp, provider):
        return {
            "returned_model": "openai/gpt-5.6-sol",
            "response_id": "r",
            "system_fingerprint": fp,
            "finish_reason": "stop",
            "text": _GOOD,
            "transient_retries": 0,
            "served_provider": provider,
            "seed_sent": False,
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "reasoning_tokens": 1},
        }

    u = {
        "base": "s",
        "run_id": "r1",
        "condition": "conv",
        "replicate_id": "0",
        "problem_id": "p",
        "turn_index": 0,
        "dialogue": "d",
        "dialogue_sha256": "h",
    }

    class _C:
        def call(self, system, user, seed, budget=None, where=""):
            return {"resp": None, "transient_retries": 0, "seed_sent": False}

    stats = R._new_stats(["helpfulness"])
    # The cached rating and the new rating came from different providers.
    ck = R.cache_key("s", "r1", "conv", "0", "p", 0, 0, "h")
    cache = {
        ck: {
            "scores": {"overall": 4},
            "dialogue_sha256": "h",
            "meta": meta("fp_A", "OpenAI"),
            "base": "s",
            "run_id": "r1",
            "condition": "conv",
            "replicate_id": "0",
            "problem_id": "p",
            "turn_index": 0,
            "rep": 0,
        }
    }

    real_extract, R._extract_meta = R._extract_meta, lambda _r: meta("fp_B", "Azure")
    try:
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            R._score_runs(
                "helpfulness",
                R.RUBRICS["helpfulness"],
                {"r1": [u]},
                {"r1": {"condition": "conv", "replicate_id": "0"}},
                cache,
                td / "cache" / "helpfulness_cache.json",
                {"instrument": "helpfulness"},
                td / "w.jsonl",
                _C(),
                "live",
                2,
                False,
                False,
                stats,
                2048,
                "openai/gpt-5.6-sol",
                None,
                [],
                "s",
                "fp_A",
                True,
            )
    finally:
        R._extract_meta = real_extract

    assert stats["helpfulness"]["cache_hits"] == 1
    assert stats["helpfulness"]["served_providers"] == {"OpenAI": 1, "Azure": 1}
    fresh = R.cache_key("s", "r1", "conv", "0", "p", 0, 1, "h")
    assert cache[fresh]["meta"]["served_provider"] == "Azure"

    fps = R.fingerprint_summary(stats)
    assert fps["observed"] == {"fp_A": 1, "fp_B": 1}
    assert fps["spans_multiple_backends"] is True

    # Replay both entries entirely from cache.
    stats2 = R._new_stats(["helpfulness"])
    with tempfile.TemporaryDirectory() as td:
        R._score_runs(
            "helpfulness",
            R.RUBRICS["helpfulness"],
            {"r1": [u]},
            {"r1": {"condition": "conv", "replicate_id": "0"}},
            dict(cache),
            Path(td) / "cache" / "helpfulness_cache.json",
            {"instrument": "helpfulness"},
            Path(td) / "w.jsonl",
            None,
            "live",
            2,
            False,
            True,
            stats2,
            2048,
            "openai/gpt-5.6-sol",
            None,
            [],
            "s",
            "fp_A",
            False,
        )
    assert R.fingerprint_summary(stats2)["observed"] == {"fp_A": 1, "fp_B": 1}
    assert stats2["helpfulness"]["served_providers"] == {"OpenAI": 1, "Azure": 1}


def test_spend_ledger_evidence(audit_root):
    d = audit_root / "results/judge_robustness/gpt-5.6-sol/_t_ev/sonnet"
    (d / "cache").mkdir(parents=True)
    p = d / R.SPEND_LEDGER_FILE

    R._flush_cache(d / "cache" / "helpfulness_cache.json", {"instrument": "helpfulness", "backend": "mock"}, {})
    left = sorted(x.name for x in (d / "cache").iterdir())
    assert "tmp.lock.helpfulness_cache.json" in left
    assert R._SpendLedger(p, 7800, live=True).prior_attempts == 0

    (d / "cache" / "pedagogy_cache.json").write_text("{TRUNCA")
    with pytest.raises(SystemExit):
        R._SpendLedger(p, 7800, True)
    (d / "cache" / "pedagogy_cache.json").unlink()

    (d / "wire").mkdir(parents=True, exist_ok=True)
    (d / "wire" / "helpfulness.jsonl").write_bytes(b"\xff\xfe\x00binary garbage")
    with pytest.raises(SystemExit):
        R._SpendLedger(p, 7800, True)


def test_fingerprint_summary():
    def fingerprints(fps):
        return {"helpfulness": {"system_fingerprints": fps}}

    only_frozen = R.fingerprint_summary(fingerprints({"fp_A": 12}), "fp_A")
    assert (
        only_frozen["spans_multiple_backends"] is False
        and only_frozen["observed_disagrees_with_frozen"] is False
    )

    all_cached_rotated = R.fingerprint_summary(fingerprints({"fp_B": 12}), "fp_A")
    assert all_cached_rotated["spans_multiple_backends"] is False
    assert all_cached_rotated["observed_disagrees_with_frozen"] is True

    mixed = R.fingerprint_summary(fingerprints({"fp_A": 6, "fp_B": 6}), "fp_A")
    assert mixed["spans_multiple_backends"] is True and mixed["observed_disagrees_with_frozen"] is True

    no_fp = R.fingerprint_summary(fingerprints({"None": 12}), "fp_A")
    assert no_fp["observed_disagrees_with_frozen"] is False and no_fp["spans_multiple_backends"] is False

    unfrozen = R.fingerprint_summary(fingerprints({"fp_B": 12}), None)
    assert unfrozen["observed_disagrees_with_frozen"] is False


def test_paid_ratings_persist_after_scoring_error():
    u = {
        "base": "s",
        "run_id": "r1",
        "condition": "conv",
        "replicate_id": "0",
        "problem_id": "p",
        "turn_index": 0,
        "dialogue": "d",
        "dialogue_sha256": "h",
    }
    ck = R.cache_key("s", "r1", "conv", "0", "p", 0, 0, "h")

    stats = R._new_stats(["helpfulness"])
    with tempfile.TemporaryDirectory() as td:
        R._score_runs(
            "helpfulness",
            R.RUBRICS["helpfulness"],
            {"r1": [u]},
            {"r1": {"condition": "conv", "replicate_id": "0"}},
            {ck: {"scores": {"overall": 4}, "meta": "corrupted-not-a-dict"}},
            Path(td) / "cache" / "helpfulness_cache.json",
            {"instrument": "helpfulness"},
            Path(td) / "w.jsonl",
            None,
            "live",
            1,
            False,
            False,
            stats,
            2048,
            "openai/gpt-5.6-sol",
            None,
            [],
            "s",
            None,
            False,
        )
    assert stats["helpfulness"]["cache_hits"] == 1
    assert stats["helpfulness"]["system_fingerprints"] == {"None": 1}

    with tempfile.TemporaryDirectory() as td:
        cache_path = Path(td) / "cache" / "helpfulness_cache.json"
        stamp = {"instrument": "helpfulness", "backend": "live"}
        paid = {ck: {"scores": {"overall": 4}, "meta": {"system_fingerprint": "fp_A"}, "dialogue_sha256": "h"}}
        with (
            patch.object(R, "_score_runs", side_effect=TypeError("scoring error")),
            pytest.raises(TypeError, match="scoring error"),
        ):
            R._score_instrument(
                "helpfulness",
                R.RUBRICS["helpfulness"],
                [u],
                {"base": "s", "runs_meta": []},
                paid,
                cache_path,
                stamp,
                Path(td) / "w.jsonl",
                None,
                "live",
                1,
                False,
                False,
                R._new_stats(["helpfulness"]),
                2048,
            )
        assert cache_path.is_file() and ck in json.loads(cache_path.read_text())["entries"]


def test_backend_fingerprint_drift():

    def meta(fp):
        return {
            "returned_model": "openai/gpt-5.6-sol",
            "response_id": "r",
            "system_fingerprint": fp,
            "finish_reason": "stop",
            "text": _GOOD,
            "transient_retries": 0,
            "seed_sent": False,
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "reasoning_tokens": 1},
        }

    u = {
        "base": "s",
        "run_id": "r",
        "condition": "conv",
        "replicate_id": "0",
        "problem_id": "p",
        "turn_index": 0,
        "dialogue": "d",
        "dialogue_sha256": "h",
    }

    def score(fp, expected, allow=False):
        stats = R._new_stats(["helpfulness"])

        class _C:
            def call(self, system, user, seed, budget=None, where=""):
                return {"resp": None, "transient_retries": 0, "seed_sent": False}

        real_extract, R._extract_meta = R._extract_meta, lambda _r: meta(fp)
        try:
            with tempfile.TemporaryDirectory() as td:
                out = R._score_one_rep(
                    "helpfulness",
                    R.RUBRICS["helpfulness"],
                    u,
                    0,
                    _C(),
                    "live",
                    False,
                    stats,
                    Path(td) / "w.jsonl",
                    2048,
                    expected_model="openai/gpt-5.6-sol",
                    expected_fingerprint=expected,
                    allow_fingerprint_drift=allow,
                )
            return out, stats
        finally:
            R._extract_meta = real_extract

    (scores, _), stats = score("fp_A", "fp_A")
    assert scores is not None
    assert stats["helpfulness"]["system_fingerprints"] == {"fp_A": 1}

    with pytest.raises(SystemExit):
        score("fp_B", "fp_A")

    (scores2, _), stats2 = score("fp_B", "fp_A", allow=True)
    assert scores2 is not None
    assert stats2["helpfulness"]["system_fingerprints"] == {"fp_B": 1}

    (scores3, _), _ = score(None, "fp_A")
    assert scores3 is not None
    (scores4, _), _ = score("fp_B", None)
    assert scores4 is not None


def test_transport_retries_consume_the_spend_ceiling(monkeypatch):
    monkeypatch.setattr(R.time, "sleep", lambda *_a, **_k: None)

    http = {"n": 0}

    class _AlwaysTransient:
        def create(self, **_kw):
            http["n"] += 1
            raise RuntimeError("429 rate limit: requests per minute (RPM)")

    def _caller(completions):
        c = R._Caller.__new__(R._Caller)
        c.client = type("X", (), {"chat": type("Y", (), {"completions": completions})()})()
        c.model = R.REQUESTED_MODEL
        c.max_completion_tokens = 2048
        c.reasoning_effort = "medium"
        c.seed_supported = False
        c.max_backoff_attempts = 5
        c.sdk_version = "fake"
        c.sdk_max_retries = 0
        return c

    http["n"] = 0
    budget = R._Budget(max_http_attempts=3)
    outcome = "returned"
    try:
        _caller(_AlwaysTransient()).call("s", "u", None, budget=budget, where="[probe]")
    except SystemExit:
        outcome = "stopped-by-ceiling"
    except Exception:
        outcome = "transport-exhausted"
    assert outcome == "stopped-by-ceiling"
    assert http["n"] == 3
    assert budget.summary()["http_attempts_used"] == 3

    # Three successful ratings with four retries each require 15 requests.
    class _SucceedsOnFifth:
        def create(self, **_kw):
            http["n"] += 1
            if http["n"] % 5:
                raise RuntimeError("timeout")
            return _Resp(_GOOD)

    http["n"] = 0
    budget2 = R._Budget(max_http_attempts=1000)
    stats = R._new_stats(["helpfulness"])
    u = {
        "base": "s",
        "run_id": "r",
        "condition": "conv",
        "replicate_id": "0",
        "problem_id": "p",
        "turn_index": 0,
        "dialogue": "d",
        "dialogue_sha256": "h",
    }
    caller = _caller(_SucceedsOnFifth())
    with tempfile.TemporaryDirectory() as td:
        for rep in range(3):
            R._score_one_rep(
                "helpfulness",
                R.RUBRICS["helpfulness"],
                u,
                rep,
                caller,
                "live",
                False,
                stats,
                Path(td) / "w.jsonl",
                2048,
                expected_model="openai/gpt-5.6-sol",
                budget=budget2,
            )
    s = budget2.summary()
    assert s["http_attempts_used"] == 15
    assert s["responses_evaluated"] == 3 and s["accepted_ratings"] == 3
    assert s["attempts_per_response"] == 5.0
    assert "transport retries" in s["ceiling_counts"]
    assert http["n"] == s["http_attempts_used"]

    b3 = R._Budget(max_http_attempts=10_000, warmup=5, min_accept_rate=0.5)
    for _ in range(100):
        for _ in range(5):
            b3.charge("[probe]")  # Four retries + one success
        b3.record(True, "[probe]")
    assert b3.summary()["accept_rate"] == 1.0


def test_sdk_internal_retries_are_disabled(monkeypatch):
    import openai

    captured = {}

    class _FakeOpenAI:
        def __init__(self, **kw):
            captured.update(kw)
            self.chat = type("C", (), {"completions": _FakeCompletions([])})()

    cfg = R.load_judge_cfg(CFG)
    monkeypatch.setattr(openai, "OpenAI", _FakeOpenAI)
    monkeypatch.setenv(R._provider_cfg(cfg)["api_key_env"], "offline-test-placeholder")
    caller = R._Caller(cfg, seed_supported=False)
    assert captured.get("max_retries") == 0
    assert caller.sdk_max_retries == 0


def test_degraded_responses_are_not_valid_ratings():

    def _meta(model="openai/gpt-5.6-sol", finish="stop", usage=True, text=_GOOD):
        return {
            "returned_model": model,
            "response_id": "r",
            "system_fingerprint": None,
            "finish_reason": finish,
            "text": text,
            "transient_retries": 0,
            "seed_sent": False,
            "usage": (
                {"prompt_tokens": 10, "completion_tokens": 5, "reasoning_tokens": 1}
                if usage
                else {"prompt_tokens": None, "completion_tokens": None, "reasoning_tokens": None}
            ),
        }

    assert R._degraded_reason(_meta(finish="length")) is not None
    assert R._degraded_reason(_meta(usage=False)) is not None

    u = {
        "base": "sonnet",
        "run_id": "r",
        "condition": "conv",
        "replicate_id": "0",
        "problem_id": "p",
        "turn_index": 0,
        "dialogue": "d",
        "dialogue_sha256": "h",
    }

    def score(meta_factory, expected="openai/gpt-5.6-sol"):
        stats = R._new_stats(["helpfulness"])
        calls = {"n": 0}

        class _C:
            def call(self, system, user, seed, budget=None, where=""):
                calls["n"] += 1
                if budget is not None:
                    budget.charge(where, attempt=1)
                return {"resp": None, "transient_retries": 0, "seed_sent": False}

        real_extract, R._extract_meta = R._extract_meta, lambda _r: meta_factory()
        try:
            with tempfile.TemporaryDirectory() as td:
                return (
                    R._score_one_rep(
                        "helpfulness",
                        R.RUBRICS["helpfulness"],
                        u,
                        0,
                        _C(),
                        "live",
                        False,
                        stats,
                        Path(td) / "w.jsonl",
                        2048,
                        expected_model=expected,
                    ),
                    stats,
                    calls["n"],
                )
        finally:
            R._extract_meta = real_extract

    with pytest.raises(SystemExit):
        score(lambda: _meta(model=None, finish="length", usage=False))

    with pytest.raises(SystemExit):
        score(lambda: _meta(model="gpt-5.6-terra"))

    (scores, _meta_sum), stats, n_calls = score(lambda: _meta(finish="length"))
    assert scores is None
    assert n_calls == 3
    assert stats["helpfulness"]["degraded_responses"] == 3

    (scores2, _), _stats2, _n = score(lambda: _meta(usage=False))
    assert scores2 is None

    (scores3, _), _stats3, n3 = score(lambda: _meta())
    assert scores3 is not None and n3 == 1


@requires_transcripts
def test_plan_identity_covers_condition_replicate_and_source_logs(audit_root):
    loaded = R._load_sessions("results/confirmatory")
    units = R._planned_units(loaded)
    base_out = audit_root / "results/judge_robustness/gpt-5.6-sol/_t_ident/sonnet"
    old = sys.argv
    sys.argv = [
        "x",
        "--manifest-only",
        "--source-results",
        "results/confirmatory",
        "--models",
        CFG,
        "--rubrics",
        "helpfulness,pedagogy",
        "--reps",
        "3",
        "--out",
        str(base_out),
    ]
    try:
        R.main()
    except SystemExit:
        pass
    finally:
        sys.argv = old

    both = ["helpfulness", "pedagogy"]

    def matches(us):
        try:
            R.assert_plan_matches(loaded, base_out, us, both, 3, require=True)
            return True
        except SystemExit:
            return False

    assert matches(units)
    assert all(
        json.loads(ln)["source_log_sha256"]
        for ln in (base_out / "input_manifest.jsonl").read_text().splitlines()
        if ln.strip()
    )

    relabelled = [dict(u) for u in units]
    relabelled[0]["condition"] = "ped" if relabelled[0]["condition"] == "conv" else "conv"
    assert not matches(relabelled)

    rep_moved = [dict(u) for u in units]
    rep_moved[0]["replicate_id"] = str(rep_moved[0]["replicate_id"]) + "-moved"
    assert not matches(rep_moved)

    manifest_path = base_out / "input_manifest.jsonl"
    original = manifest_path.read_text()
    records = [json.loads(ln) for ln in original.splitlines() if ln.strip()]

    def rewrite(mutate):
        manifest_path.write_text("\n".join(json.dumps(mutate(dict(r))) for r in records) + "\n")

    try:
        target_run = records[0]["run_id"]
        rewrite(
            lambda r: {
                **r,
                "source_log_sha256": ("0" * 64 if r["run_id"] == target_run else r["source_log_sha256"]),
            }
        )
        assert not matches(units)

        rewrite(lambda r: {k: v for k, v in r.items() if k != "source_log_sha256"})
        assert not matches(units)

        rewrite(lambda r: {**r, "base": "gemini"})
        assert not matches(units)
    finally:
        manifest_path.write_text(original)
    assert matches(units)


def test_concurrent_runs_for_one_base_are_refused(audit_root):
    out = audit_root / "results/judge_robustness/gpt-5.6-sol/_t_lock/sonnet"
    out.mkdir(parents=True)

    with R.run_lock(out):
        assert (out / R.RUN_LOCK_NAME).is_file() and R.RUN_LOCK_NAME.startswith("tmp.")
        # Use a separate process to contend for the same file lock.
        probe = subprocess.run(
            [
                sys.executable,
                "-c",
                "import sys; sys.path.insert(0, %r)\n"
                "import analysis.run_cross_judge_audit as R\n"
                "from pathlib import Path\n"
                "try:\n"
                "    with R.run_lock(Path(%r)):\n"
                "        print('ACQUIRED')\n"
                "except SystemExit as e:\n"
                "    print('REFUSED')\n" % (str(REPO_ROOT), str(out)),
            ],
            capture_output=True,
            text=True,
        )
        assert "REFUSED" in probe.stdout and "ACQUIRED" not in probe.stdout

    after = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; sys.path.insert(0, %r)\n"
            "import analysis.run_cross_judge_audit as R\n"
            "from pathlib import Path\n"
            "with R.run_lock(Path(%r)):\n"
            "    print('ACQUIRED')\n" % (str(REPO_ROOT), str(out)),
        ],
        capture_output=True,
        text=True,
    )
    assert "ACQUIRED" in after.stdout

    # The lock is specific to a tutor model.
    other = audit_root / "results/judge_robustness/gpt-5.6-sol/_t_lock/gpt"
    other.mkdir(parents=True)
    with R.run_lock(out):
        side = subprocess.run(
            [
                sys.executable,
                "-c",
                "import sys; sys.path.insert(0, %r)\n"
                "import analysis.run_cross_judge_audit as R\n"
                "from pathlib import Path\n"
                "with R.run_lock(Path(%r)):\n"
                "    print('ACQUIRED')\n" % (str(REPO_ROOT), str(other)),
            ],
            capture_output=True,
            text=True,
        )
        assert "ACQUIRED" in side.stdout


@requires_transcripts
def test_temporary_files_excluded_from_manifest(audit_root):
    real = audit_root / "results/judge_robustness/gpt-5.6-sol/_t_staging/sonnet"
    real.mkdir(parents=True)

    # Simulate an abandoned staging directory from another process.
    orphan = real / f"{R.STAGING_PREFIX}999999"
    orphan.mkdir()
    for name in ("per_turn.csv", "provenance.json", "helpfulness_detail.json"):
        (orphan / name).write_text("{}")

    for builder, accept in ((B, B.acceptable), (M, M._acceptable)):
        with patch.object(builder, "REPO_ROOT", audit_root):
            assert not any(accept(p) for p in orphan.iterdir())

    removed = R.clear_staging(real)
    assert removed == [orphan.name] and not orphan.exists()
    assert R.clear_staging(real) == []

    orphan.mkdir()
    (orphan / "per_turn.csv").write_text("{}")
    _run_mock(str(real))
    assert not any(real.glob(f"{R.STAGING_PREFIX}*"))
    state = json.loads((real / R.RUN_STATE_FILE).read_text())
    assert state["state"] == "complete"


def test_judge_record_classification(tmp_path):

    def both(jr):
        """Builder and verifier must classify every tree identically."""
        b, v = B.live_gpt_artifacts(jr), V.live_gpt_artifacts(jr)
        assert sorted(map(str, b)) == sorted(map(str, v))
        return b

    def tree(build):
        """Build a fixture in a throwaway dir -- never in the packaged results tree."""
        d = Path(tempfile.mkdtemp(dir=tmp_path)) / "jr"
        d.mkdir()
        build(d)
        return d

    def scoring_attempt(d, backend, *, base="sonnet"):
        """Recreate the files left by a scoring attempt, including cache locks."""
        b = d / "gpt-5.6-sol" / base
        (b / "wire").mkdir(parents=True)
        stamps = {}
        for inst in sorted(R.RUBRICS):
            st = {"instrument": inst, "backend": backend}
            stamps[inst] = st
            R._flush_cache(b / "cache" / f"{inst}_cache.json", st, {"u1": {"overall": 3}})
            (b / "wire" / f"{inst}.jsonl").write_text(
                json.dumps({"instrument": inst, "backend": backend}) + "\n"
            )
            (b / f"{inst}_detail.json").write_text(
                json.dumps({"instrument": inst, "backend": backend, "stamp": st})
            )
        (b / "per_turn.csv").write_text("run_id,overall\nconf-s0-01,4.5\n")
        (b / "run_state.json").write_text(
            json.dumps({"state": "complete", "complete": True, "cache_stamps": stamps})
        )
        return b

    d = tree(lambda d: scoring_attempt(d, "mock"))
    left = sorted(p.name for p in (d / "gpt-5.6-sol/sonnet/cache").iterdir())
    assert "tmp.lock.helpfulness_cache.json" in left
    assert both(d) == []

    def prelive(d):
        b = d / "gpt-5.6-sol" / "sonnet"
        b.mkdir(parents=True)
        for n in ("plan.json", "input_manifest.jsonl", "protected-primary.sha256"):
            (b / n).write_text("{}" if n.endswith(".json") else "x\n")

    assert both(tree(prelive)) == []

    def prelive_dsstore(d):
        prelive(d)
        (d / "gpt-5.6-sol" / "sonnet" / ".DS_Store").write_bytes(b"\x00\x01Finder")

    assert both(tree(prelive_dsstore)) == []

    def live_case(name, build, expect):
        d = tree(build)
        found = both(d)
        assert len(found) == expect, name

    live_case("live scoring", lambda d: scoring_attempt(d, "live"), 8)

    def oco(d):
        b = d / "gpt-5.6-sol" / "sonnet"
        b.mkdir(parents=True)
        (b / "helpfulness_detail.json").write_text(
            json.dumps({"backend": "offline-cache-only", "score_source": "released per-rep cache"})
        )

    live_case("cached ratings", oco, 1)

    for value in ("live", "offline-cache-only", "cache", "something-new"):
        for carrier, write in (
            (
                "detail .json",
                lambda b, v: (b / "helpfulness_detail.json").write_text(json.dumps({"backend": v})),
            ),
            (
                "wire .jsonl",
                lambda b, v: (b / "wire" / "helpfulness.jsonl").write_text(json.dumps({"backend": v}) + "\n"),
            ),
        ):

            def build(d, v=value, w=write):
                b = d / "gpt-5.6-sol" / "sonnet"
                (b / "wire").mkdir(parents=True)
                w(b, v)

            found = both(tree(build))
            assert len(found) == 1, value
    for carrier, write in (
        ("detail .json", lambda b: (b / "helpfulness_detail.json").write_text(json.dumps({"backend": "mock"}))),
        (
            "wire .jsonl",
            lambda b: (b / "wire" / "helpfulness.jsonl").write_text(json.dumps({"backend": "mock"}) + "\n"),
        ),
    ):

        def build(d, w=write):
            b = d / "gpt-5.6-sol" / "sonnet"
            (b / "wire").mkdir(parents=True)
            w(b)

        assert both(tree(build)) == [], carrier

    def live_preflight(d):
        pf = d / "gpt-5.6-sol" / "preflight"
        (pf / "wire").mkdir(parents=True)
        (pf / "wire" / "preflight_helpfulness.jsonl").write_text(
            json.dumps(
                {
                    "instrument": "helpfulness",
                    "parsed_ok": True,
                    "seed_sent": None,
                    "transient_retries": 0,
                    "requested_model": "openai/gpt-5.6-sol",
                    "returned_model": "gpt-5.6-sol-2026-01-01",
                }
            )
            + "\n"
        )
        (pf / "resolved_config.json").write_text(json.dumps({"backend": "live"}))
        (pf / "preflight.json").write_text(json.dumps({"resolved": {"backend": "live"}}))

    live_case("live preflight", live_preflight, 3)

    def orphan_preflight_wire(d):  # A preflight that died before writing resolved_config
        pf = d / "gpt-5.6-sol" / "preflight"
        (pf / "wire").mkdir(parents=True)
        (pf / "wire" / "preflight_helpfulness.jsonl").write_text(
            json.dumps({"instrument": "helpfulness", "requested_model": "openai/gpt-5.6-sol"}) + "\n"
        )

    live_case("wire log missing backend", orphan_preflight_wire, 1)

    def aborted_live_over_mock(d):
        """Model an interrupted live preflight after a mock run."""
        pf = d / "gpt-5.6-sol" / "preflight"
        (pf / "wire").mkdir(parents=True)
        (pf / "preflight.json").write_text(json.dumps({"resolved": {"backend": "mock"}}))
        (pf / "resolved_config.json").write_text(
            json.dumps({"backend": "mock", "returned_model": "mock-gpt-5.6-sol"})
        )
        for i in ("helpfulness", "pedagogy"):
            (pf / "wire" / f"preflight_{i}.jsonl").write_text(
                json.dumps(
                    {
                        "instrument": i,
                        "parsed_ok": True,
                        "requested_model": "openai/gpt-5.6-sol",
                        "returned_model": "gpt-5.6-sol-2026-01-01",
                    }
                )
                + "\n"
            )

    d = tree(aborted_live_over_mock)
    assert len(both(d)) == 4

    def derived(d):
        b = d / "gpt-5.6-sol" / "sonnet"
        b.mkdir(parents=True)
        (b / "per_turn.csv").write_text("run_id,overall\nconf-s0-01,4.5\n")
        (b / "provenance.json").write_text(json.dumps({"backend": "live"}))

    live_case("derived scores", derived, 2)

    for label, blob in (
        ("a missing backend field", {"stamp": {}}),
        ("an unrecognized backend", {"stamp": {"backend": "something-new"}}),
        ("a stamp that is a string, not an object", {"stamp": "live"}),
        ("a top-level JSON list", [1, 2]),
        ("JSON null", None),
        ("an empty object", {}),
    ):

        def build(d, blob=blob):
            b = d / "gpt-5.6-sol" / "sonnet"
            b.mkdir(parents=True)
            (b / "helpfulness_detail.json").write_text(json.dumps(blob))

        d = tree(build)
        assert len(both(d)) == 1, label

    def torn(d):
        b = d / "gpt-5.6-sol" / "sonnet" / "wire"
        b.mkdir(parents=True)
        (b / "helpfulness.jsonl").write_bytes(b'{"backend": "mock"}\n{"backend": "mo')

    live_case("truncated wire log", torn, 1)

    def binary(d):
        b = d / "gpt-5.6-sol" / "sonnet" / "wire"
        b.mkdir(parents=True)
        (b / "helpfulness.jsonl").write_bytes(b"\xff\xfe\x00binary garbage")

    live_case("a binary-corrupted wire log", binary, 1)

    def mock_plus_unreadable(d):
        b = scoring_attempt(d, "mock")
        (b / "cache" / "pedagogy_cache.json").write_bytes(b"\xff\xfe\x00truncated")

    d = tree(mock_plus_unreadable)
    assert len(both(d)) > 0

    def staged(d):
        b = scoring_attempt(d, "live").parent / "gpt"
        (b / f"{R.STAGING_PREFIX}999999").mkdir(parents=True)
        (b / f"{R.STAGING_PREFIX}999999" / "helpfulness_detail.json").write_text(
            json.dumps({"backend": "live"})
        )

    d = tree(staged)
    assert not any(R.STAGING_PREFIX in str(p) for p in both(d))

    def symlinked(d):
        b = d / "gpt-5.6-sol" / "sonnet" / "cache"
        b.mkdir(parents=True)
        real = d.parent / "elsewhere.json"
        real.write_text(json.dumps({"stamp": {"backend": "live"}}))
        os.symlink(real, b / "helpfulness_cache.json")

    d = tree(symlinked)
    assert both(d) == []


def test_archive_without_manifest(archive_root):
    base = archive_root / R.CANONICAL_OUT["sonnet"]
    base.mkdir(parents=True)
    detail = base / "helpfulness_detail.json"
    detail.write_text(json.dumps({"backend": "live"}))
    with pytest.raises(SystemExit, match="live GPT judge artifact"):
        B.collect_payload()
    failures, _ = V.gpt_judge_layer()
    assert any("unmanifested" in failure for failure in failures)

    R._flush_cache(
        base / "cache/helpfulness_cache.json", {"instrument": "helpfulness", "backend": "mock"}, {"u1": {}}
    )
    detail.write_text(json.dumps({"backend": "mock"}))
    assert detail in B.collect_payload()
    assert V.gpt_judge_layer()[0] == []


def test_mock_preflight_leaves_no_live_evidence(audit_root, monkeypatch):
    preflight = audit_root / "results/judge_robustness/gpt-5.6-sol/preflight"
    monkeypatch.setattr(
        sys, "argv", ["x", "--preflight", "--judge-backend", "mock", "--models", CFG, "--out", str(preflight)]
    )
    R.main()
    assert not list((preflight / "wire").glob("*"))
    assert B.live_gpt_artifacts(preflight.parent) == []
    path = preflight / "resolved_config.json"
    config = json.loads(path.read_text())
    config["backend"] = "live"
    path.write_text(json.dumps(config))
    assert B.live_gpt_artifacts(preflight.parent)


def test_artifact_verifier_requires_promoted_outputs(archive_root):
    root = archive_root / "results/judge_robustness/gpt-5.6-sol"
    base_dir = root / "sonnet"
    (base_dir / "cache").mkdir(parents=True)

    stamps = {
        i: {
            "instrument": i,
            "backend": "live",
            "returned_model": "openai/gpt-5.6-sol",
            "seed_policy": "unseeded",
            "reps": 3,
        }
        for i in ("helpfulness", "pedagogy")
    }

    def lay_down(
        state="complete", complete=True, detail_stamps=None, cache_stamps=None, recorded=None, completeness=True
    ):
        _write = lambda p, o: p.write_text(json.dumps(o))  # noqa: E731
        _write(
            base_dir / R.RUN_STATE_FILE,
            {
                "state": state,
                "complete": complete,
                "promoted_outputs": list(R.final_output_names(["helpfulness", "pedagogy"])),
                "cache_stamps": recorded if recorded is not None else stamps,
            },
        )
        for i in ("helpfulness", "pedagogy"):
            _write(base_dir / f"{i}_detail.json", {"stamp": (detail_stamps or stamps)[i], "runs": []})
            _write(
                base_dir / "cache" / f"{i}_cache.json", {"stamp": (cache_stamps or stamps)[i], "entries": {}}
            )
        _write(base_dir / "completeness.json", {"complete": completeness})
        for extra in R.final_output_names(["helpfulness", "pedagogy"]):
            q = base_dir / extra
            if not q.exists():
                q.write_text("{}" if extra.endswith(".json") else "col\n")

    lay_down()
    assert V.gpt_base_promotion_failures(base_dir, "sonnet") == []

    (base_dir / R.RUN_STATE_FILE).unlink()
    assert V.gpt_base_promotion_failures(base_dir, "sonnet") != []

    lay_down(state="incomplete", complete=False)
    assert V.gpt_base_promotion_failures(base_dir, "sonnet") != []

    lay_down(state="scoring", complete=False)
    assert V.gpt_base_promotion_failures(base_dir, "sonnet") != []

    drifted = {**stamps, "pedagogy": {**stamps["pedagogy"], "returned_model": "gpt-5.6-OTHER"}}
    lay_down(detail_stamps=drifted)
    assert V.gpt_base_promotion_failures(base_dir, "sonnet") != []

    lay_down(cache_stamps=drifted)
    assert V.gpt_base_promotion_failures(base_dir, "sonnet") != []

    lay_down(recorded={"helpfulness": stamps["helpfulness"]})
    assert V.gpt_base_promotion_failures(base_dir, "sonnet") != []

    lay_down(completeness=False)
    assert V.gpt_base_promotion_failures(base_dir, "sonnet") != []

    mock_stamps = {i: {**stamps[i], "backend": "mock"} for i in stamps}
    lay_down(recorded=mock_stamps, detail_stamps=mock_stamps, cache_stamps=mock_stamps)
    got = V.gpt_base_promotion_failures(base_dir, "sonnet")
    assert any("not 'live'" in f for f in got)
    for label, bad in (
        ("no backend at all", {i: {k: v for k, v in stamps[i].items() if k != "backend"} for i in stamps}),
        ("a non-dict stamp", {i: "live" for i in stamps}),
    ):
        lay_down(recorded=bad, detail_stamps=None, cache_stamps=None)
        assert V.gpt_base_promotion_failures(base_dir, "sonnet"), label

    padded = {i: {**stamps[i], "backend": " LIVE "} for i in stamps}
    lay_down(recorded=padded, detail_stamps=padded, cache_stamps=padded)
    assert not any("not 'live'" in f for f in V.gpt_base_promotion_failures(base_dir, "sonnet"))

    lay_down()
    assert V.gpt_base_promotion_failures(base_dir, "sonnet") == []

    assert set(V.REQUIRED_BASE_OUTPUTS) == set(R.final_output_names(["helpfulness", "pedagogy"]))
    for victim in V.REQUIRED_BASE_OUTPUTS:
        lay_down()
        (base_dir / victim).unlink()
        assert V.gpt_base_promotion_failures(base_dir, "sonnet") != [], victim

    lay_down()
    state = json.loads((base_dir / R.RUN_STATE_FILE).read_text())
    state["promoted_outputs"] = [n for n in state["promoted_outputs"] if n != "judge_inference.json"]
    (base_dir / R.RUN_STATE_FILE).write_text(json.dumps(state))
    assert V.gpt_base_promotion_failures(base_dir, "sonnet") != []

    lay_down()
    state = json.loads((base_dir / R.RUN_STATE_FILE).read_text())
    del state["promoted_outputs"]
    (base_dir / R.RUN_STATE_FILE).write_text(json.dumps(state))
    assert V.gpt_base_promotion_failures(base_dir, "sonnet") != []


def test_manifest_validation(archive_root):
    fixture = archive_root / "results/judge_robustness/gpt-5.6-sol/_t_chain"
    td = archive_root

    base = fixture / "sonnet"
    (base / "wire").mkdir(parents=True)
    (base / "wire" / "helpfulness.jsonl").write_text(
        json.dumps({"instrument": "helpfulness", "backend": "mock"}) + "\n"
    )
    (base / "helpfulness_detail.json").write_text(
        json.dumps({"backend": "mock", "score_source": "MOCK synthetic -- DO NOT REPORT"})
    )

    try:
        M.build(td / "manifest.sha256")
        refusal = ""
    except SystemExit as e:
        refusal = str(e)
    assert "_t_chain/sonnet" in refusal

    assert not (td / "manifest.sha256").exists()

    (base / "helpfulness_detail.json").write_text(json.dumps({"backend": "live"}))
    (base / "wire" / "helpfulness.jsonl").write_bytes(
        b'{"backend": "mo\n{"instrument": "helpfulness", "backend": "mock"}\n'
    )
    try:
        M.build(td / "manifest.sha256")
        refusal = ""
    except SystemExit as e:
        refusal = str(e)
    assert "_t_chain/sonnet" in refusal
    (base / "wire" / "helpfulness.jsonl").write_text(
        json.dumps({"instrument": "helpfulness", "backend": "mock"}) + "\n"
    )

    stamps = {i: {"instrument": i, "backend": "mock"} for i in ("helpfulness", "pedagogy")}
    (base / "run_state.json").write_text(
        json.dumps(
            {
                "state": "complete",
                "complete": True,
                "promoted_outputs": list(R.final_output_names(["helpfulness", "pedagogy"])),
                "cache_stamps": stamps,
            }
        )
    )
    for name in R.final_output_names(["helpfulness", "pedagogy"]):
        p = base / name
        if not p.exists():
            p.write_text(json.dumps({"complete": True}) if name.endswith(".json") else "col\n")
    assert any("not 'live'" in f for f in V.gpt_base_promotion_failures(base, "sonnet"))

    assert V.gpt_wire_live_failures(base, "sonnet") != []
    (base / "wire" / "helpfulness.jsonl").write_text(
        json.dumps({"instrument": "helpfulness", "backend": "live"}) + "\n"
    )
    assert V.gpt_wire_live_failures(base, "sonnet") == []
    (base / "wire" / "helpfulness.jsonl").write_bytes(b"\xff\xfe\x00garbage")
    assert V.gpt_wire_live_failures(base, "sonnet") != []

    pinned = [base / "helpfulness_detail.json", base / "run_state.json"]
    lines = [f"{V.sha256(p)}  {p.relative_to(archive_root).as_posix()}" for p in pinned]
    (td / "cov.sha256").write_text("\n".join(lines) + "\n")
    cov = V.gpt_manifest_coverage_failures(td / "cov.sha256", fixture)
    assert any("unmanifested" in f for f in cov)
    all_files = sorted(p for p in fixture.rglob("*") if p.is_file())
    (td / "cov2.sha256").write_text(
        "\n".join(f"{V.sha256(p)}  {p.relative_to(archive_root).as_posix()}" for p in all_files) + "\n"
    )
    assert V.gpt_manifest_coverage_failures(td / "cov2.sha256", fixture) == []

    good = (td / "cov2.sha256").read_text()
    (fixture / "sonnet" / "tmp.leftover.json").write_text("{}")
    (td / "cov3.sha256").write_text(
        good
        + "0" * 64
        + f"  {(fixture / 'sonnet' / 'tmp.leftover.json').relative_to(archive_root).as_posix()}\n"
    )
    assert any("transient/excluded" in f for f in V.gpt_manifest_coverage_failures(td / "cov3.sha256", fixture))
    (fixture / "sonnet" / "tmp.leftover.json").unlink()
    (td / "cov4.sha256").write_text(good + "0" * 64 + "  results/judge_robustness/../LICENSE\n")
    assert any("'..'" in f for f in V.gpt_manifest_coverage_failures(td / "cov4.sha256", fixture))
    first = good.splitlines()[0]
    (td / "cov5.sha256").write_text(good + first + "\n")
    assert any("duplicate" in f for f in V.gpt_manifest_coverage_failures(td / "cov5.sha256", fixture))

    clean = archive_root / "external" / "jr"
    (clean / "gpt-5.6-sol" / "sonnet").mkdir(parents=True)
    (clean / "gpt-5.6-sol" / "sonnet" / "helpfulness_detail.json").write_text(json.dumps({"backend": "live"}))
    assert V.gpt_mock_contamination_failures(clean) == []
    stray = clean / "gpt-5.6-sol" / "_leftover" / "helpfulness_detail.json"
    stray.parent.mkdir(parents=True)
    stray.write_text(json.dumps({"backend": "mock"}))
    assert any("backend='mock'" in f for f in V.gpt_mock_contamination_failures(clean))
    shutil.rmtree(clean.parent, ignore_errors=True)

    assert B.verify_wire_manifest(td / "cov2.sha256", all_files) == []
    (base / "run_state.json").write_text(json.dumps({"state": "complete", "complete": True, "edited": True}))
    stale = B.verify_wire_manifest(td / "cov2.sha256", all_files)
    assert any("does not match" in s for s in stale)
    (base / "unpinned_late_file.json").write_text(json.dumps({"backend": "live"}))
    stale = B.verify_wire_manifest(td / "cov2.sha256", sorted(p for p in fixture.rglob("*") if p.is_file()))
    assert any("not pinned" in s for s in stale)
    (base / "unpinned_late_file.json").unlink()

    (td / "cov6.sha256").write_text(good + "0" * 64 + "  LICENSE\n")
    assert any(
        "outside results/judge_robustness" in s for s in B.verify_wire_manifest(td / "cov6.sha256", all_files)
    )
    first = good.splitlines()[0]
    (td / "cov7.sha256").write_text(good + first + "\n")
    assert any("duplicate" in s for s in B.verify_wire_manifest(td / "cov7.sha256", all_files))


def test_stale_manifest_and_mock_contamination(archive_root):
    pinned = archive_root / R.CANONICAL_OUT["sonnet"] / "plan.json"
    pinned.parent.mkdir(parents=True)
    pinned.write_text("{}")
    manifest = archive_root / V.GPT_WIRE_MANIFEST
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text("0" * 64 + f"  {pinned.relative_to(archive_root).as_posix()}\n")
    with pytest.raises(SystemExit, match="stale or incomplete"):
        B.collect_payload()

    mock = pinned.parent / "helpfulness_detail.json"
    mock.write_text(json.dumps({"backend": "mock"}))
    failures, _ = V.gpt_judge_layer()
    assert any("backend='mock'" in f for f in failures)
    assert any("unmanifested" in f for f in failures)

    mock.unlink()
    M.build(manifest)
    assert pinned in B.collect_payload()


def test_archived_study_documents():
    records = REPO_ROOT / "supplement/study-design"
    amendments = {p.relative_to(REPO_ROOT).as_posix() for p in records.glob("*amendment*.md")}
    assert "supplement/study-design/cross-judge-amendment-openrouter-2026-07-20.md" in amendments
    assert amendments <= set(B.TOP_LEVEL)
    assert amendments | {"supplement/study-design/decisions-log.md"} <= set(V.REQUIRED_ARTIFACT_PATHS)


@requires_transcripts
def test_required_artifact_inventory_is_satisfiable():
    records = REPO_ROOT / "results/judge_robustness"
    if V.live_judge_pass_present(REPO_ROOT) and not any(
        path.is_file()
        for pattern in ("**/wire/*.jsonl", "**/cache/*_cache.json", "**/spend_ledger.json")
        for path in records.glob(pattern)
    ):
        pytest.skip("Requires the archived second-judge wire logs and rating caches.")
    payload = {p.relative_to(REPO_ROOT).as_posix() for p in B.collect_payload()}
    required = set(V.REQUIRED_ARTIFACT_PATHS) - {"ARTIFACT-MANIFEST.sha256"}
    if V.live_judge_pass_present(REPO_ROOT):
        required.update(V.REQUIRED_AFTER_LIVE_JUDGE_PASS)
    assert required <= payload


def test_missing_amendment_fails_verification(tmp_path, monkeypatch):
    monkeypatch.setattr(V, "ROOT", tmp_path)
    for rel in V.REQUIRED_ARTIFACT_PATHS:
        path = tmp_path / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    assert V.missing_required_failures() == []
    (tmp_path / "supplement/study-design/cross-judge-amendment-openrouter-2026-07-20.md").unlink()
    failures = V.missing_required_failures()
    assert len(failures) == 1 and "openrouter-2026-07-20" in failures[0]


def test_namespace_refusal_and_protected_hashes():
    for canonical in (
        "results/confirmatory",
        "results/confirmatory_gpt",
        "results/ablation",
        "results/condition_adjusted_sensitivity",
        "results/anything_else",
    ):
        with pytest.raises(SystemExit):
            R._enforce_namespace(REPO_ROOT / canonical)
    R._enforce_namespace(REPO_ROOT / "results/judge_robustness/gpt-5.6-sol/x")

    with tempfile.TemporaryDirectory() as td:
        hp = Path(td) / "protected.sha256"
        R.write_protected_hashes(hp)
        assert R.verify_protected_hashes(hp) == []
        lines = hp.read_text().splitlines()
        lines[0] = "0" * 64 + "  " + lines[0].split(None, 1)[1]
        hp.write_text("\n".join(lines) + "\n")
        assert R.verify_protected_hashes(hp) != []
