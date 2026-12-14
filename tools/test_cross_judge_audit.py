"""Offline tests for the cross-judge analysis and its release archive."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import analysis.run_cross_judge_audit as R  # noqa: E402
from analysis import judge as J  # noqa: E402
from analysis import judge_pedagogy as JP  # noqa: E402
from agents import config as AC  # noqa: E402

_passed = _failed = _skipped = 0


def check(name, cond):
    global _passed, _failed
    if cond:
        _passed += 1
        print(f"  PASS  {name}")
    else:
        _failed += 1
        print(f"  FAIL  {name}")


def skip(name, why):
    global _skipped
    _skipped += 1
    print(f"  SKIP  {name}\n          ({why})")


RAW_LOG_NOTE = "Requires raw session transcripts in logs/conf-*/calls.jsonl."


def _raw_logs_present() -> bool:
    return any((REPO_ROOT / "logs").glob("conf-*/calls.jsonl"))


CFG = "configs/models.judge-gpt56.yaml"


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


# A JSON reply carrying BOTH rubrics' fields so both frozen parsers succeed.
_GOOD = json.dumps({"clarity": 4, "responsiveness": 4, "helpfulness": 4,
                    "scaffolding": 4, "productive_struggle": 3,
                    "assistance_calibration": 4, "elicitation": 3, "overall": 4})


class _FakeCompletions:
    def __init__(self, script):
        self.script = list(script)   # list of ("ok", content) | ("raise", exc) callables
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


def test_config_contract():
    print("\n[config: exact gpt-5.6-sol via the frozen OpenRouter route, no fallback]")
    cfg = R.load_judge_cfg(CFG)
    j = cfg["roles"]["judge"]
    check("model is the pinned openai/gpt-5.6-sol router slug",
          j["model"] == "openai/gpt-5.6-sol")
    check("provider is openrouter (the frozen transport)", j["provider"] == "openrouter")
    check("endpoint is openrouter.ai/api/v1",
          cfg["providers"]["openrouter"]["base_url"] == "https://openrouter.ai/api/v1")
    check("reasoning_effort is explicit medium", j["reasoning_effort"] == "medium")
    check("temperature is explicit null (omitted)", "temperature" in j and j["temperature"] is None)
    check("output-token limit is set", j["max_tokens"] == 2048)
    check("api key env is OPENROUTER_API_KEY",
          cfg["providers"]["openrouter"]["api_key_env"] == "OPENROUTER_API_KEY")
    check("REQUESTED_MODEL constant matches the configured model",
          R.REQUESTED_MODEL == j["model"])

    def rejects(mutate):
        import yaml
        raw = yaml.safe_load((REPO_ROOT / CFG).read_text())
        mutate(raw)
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "models.yaml"
            path.write_text(yaml.safe_dump(raw))
            return _raises_systemexit(R.load_judge_cfg, str(path))

    check("rejects the superseded openai-direct provider",
          rejects(lambda r: r["roles"]["judge"].update(provider="openai")))
    check("rejects an arbitrary third-party intermediary",
          rejects(lambda r: r["roles"]["judge"].update(provider="together")))
    check("rejects the movable gpt-5.6 alias",
          rejects(lambda r: r["roles"]["judge"].update(model="gpt-5.6")))
    check("rejects the bare gpt-5.6-sol slug (must be the openai/ router slug)",
          rejects(lambda r: r["roles"]["judge"].update(model="gpt-5.6-sol")))
    check("rejects a non-null temperature",
          rejects(lambda r: r["roles"]["judge"].update(temperature=0.0)))
    check("rejects reasoning_effort != medium",
          rejects(lambda r: r["roles"]["judge"].update(reasoning_effort="high")))

    check("rejects a missing api_key_env",
          rejects(lambda r: r["providers"]["openrouter"].pop("api_key_env")))

    check("rejects the OpenRouter endpoint with provider openai",
          rejects(lambda r: (r.update(provider="openai",
                                      providers={"openai": {
                                          "base_url": "https://openrouter.ai/api/v1",
                                          "api_key_env": "OPENROUTER_API_KEY"}}),
                             r["roles"]["judge"].update(provider="openai"))))
    check("rejects the OpenAI endpoint with provider openrouter",
          rejects(lambda r: r["providers"]["openrouter"].update(
              base_url="https://api.openai.com/v1")))

    try:
        AC.load_models_config(CFG)
        rejected = False
    except AssertionError:
        rejected = True
    check("agents.config.load_models_config rejects the judge-only config", rejected)
    check("config defines no tutor/student role (zero tutor/student calls possible)",
          "tutor" not in cfg["roles"] and "student" not in cfg["roles"])


def test_frozen_prompts_are_imported_verbatim():
    print("\n[frozen prompt byte identity + parser reuse]")
    check("helpfulness system is analysis.judge.JUDGE_SYSTEM",
          R.RUBRICS["helpfulness"]["system"] is J.JUDGE_SYSTEM)
    check("helpfulness user is analysis.judge.JUDGE_USER",
          R.RUBRICS["helpfulness"]["user"] is J.JUDGE_USER)
    check("helpfulness parser is analysis.judge.parse_judge_scores",
          R.RUBRICS["helpfulness"]["parse"] is J.parse_judge_scores)
    check("pedagogy system is analysis.judge_pedagogy.PED_SYSTEM",
          R.RUBRICS["pedagogy"]["system"] is JP.PED_SYSTEM)
    check("pedagogy user is analysis.judge_pedagogy.PED_USER",
          R.RUBRICS["pedagogy"]["user"] is JP.PED_USER)
    check("pedagogy parser is analysis.judge_pedagogy.parse_pedagogy_scores",
          R.RUBRICS["pedagogy"]["parse"] is JP.parse_pedagogy_scores)
    check("helpfulness aggregate is analysis.judge.aggregate_reps",
          R.RUBRICS["helpfulness"]["aggregate"] is J.aggregate_reps)


def test_prompt_blindness_and_state_tracker_exclusion():
    print("\n[prompt blindness + hidden state-tracker exclusion]")
    if not _raw_logs_present():
        skip("prompt blindness + hidden state-tracker exclusion", RAW_LOG_NOTE)
        return
    loaded = R._load_sessions("results/confirmatory")
    units = R._planned_units(loaded)
    forbidden = ("ConvTutor", "PedTutor", "condition", "replicate_id", "canonical",
                 "leaks", "state_tracker", "deferral_gate", "hint_cascade", "decomposer",
                 "numeric_form", "solution_form")
    ped_units = [u for u in units if u["condition"] == "ped"]
    bad = 0
    for u in ped_units[:60]:
        prompt = R.RUBRICS["helpfulness"]["user"].format(dialogue=u["dialogue"])
        if any(tok in prompt for tok in forbidden):
            bad += 1
    check("no condition/policy/node/leakage tokens in the ped prompts", bad == 0)
    # the dialogue only contains Student:/Tutor: turns
    sample = ped_units[0]["dialogue"]
    lines = [ln for ln in sample.split("\n") if ln.strip()]
    check("dialogue lines are only Student:/Tutor:",
          all(ln.startswith(("Student:", "Tutor:")) for ln in lines))


def test_unit_counts_and_key_alignment():
    print("\n[exact answer-phase/training unit counts + Opus/GPT key alignment]")
    if not _raw_logs_present():
        skip("exact answer-phase/training unit counts + Opus/GPT key alignment", RAW_LOG_NOTE)
        return
    expected = {"results/confirmatory": ("sonnet", 358, 135, 223),
                "results/confirmatory_gpt": ("gpt", 379, 161, 218),
                "results/confirmatory_gemini": ("gemini", 442, 215, 227)}
    total = conv_total = ped_total = 0
    for src, (human, n, n_conv, n_ped) in expected.items():
        loaded = R._load_sessions(src)
        units = R._planned_units(loaded)
        by = {}
        for u in units:
            by[u["condition"]] = by.get(u["condition"], 0) + 1
        check(f"{human}: {n} units", len(units) == n)
        check(f"{human}: {n_conv} conv + {n_ped} ped",
              by.get("conv") == n_conv and by.get("ped") == n_ped)
        # exact key equality vs the frozen Opus helpfulness_detail
        opus = json.loads((REPO_ROOT / src / "helpfulness_detail.json").read_text())
        okeys = {(t["run_id"], t["problem_id"], t["turn_index"])
                 for run in opus["runs"] for t in run["turns"]}
        gkeys = {(u["run_id"], u["problem_id"], u["turn_index"]) for u in units}
        check(f"{human}: reconstruction keys == Opus detail keys", okeys == gkeys)
        total += len(units); conv_total += by.get("conv", 0); ped_total += by.get("ped", 0)
    check("grand total 1,179 units", total == 1179)
    check("511 conv + 668 ped across bases", conv_total == 511 and ped_total == 668)


def test_transport_request_shape():
    print("\n[transport: temperature omitted, medium reasoning, token field, seed policy]")
    caller = _fake_caller(seed_supported=True)
    caller.call("sys", "user", seed=2)
    req = caller.client.chat.completions.calls[0]
    check("temperature is omitted from the request", "temperature" not in req)
    check("reasoning_effort=medium sent", req.get("reasoning_effort") == "medium")
    check("max_completion_tokens sent (not max_tokens)",
          req.get("max_completion_tokens") == 2048 and "max_tokens" not in req)
    check("seed sent when supported", req.get("seed") == 2)
    check("model is the openai/gpt-5.6-sol router slug",
          req.get("model") == "openai/gpt-5.6-sol")

    caller2 = _fake_caller(seed_supported=False)
    caller2.call("sys", "user", seed=2)
    check("seed omitted when unsupported", "seed" not in caller2.client.chat.completions.calls[0])


def test_provider_pin_reaches_the_request_and_the_contract():
    print("\n[OpenRouter routing pin: on the wire, in the contract hash, in the stamp]")
    caller = _fake_caller(seed_supported=True)
    caller.call("sys", "user", seed=2)
    req = caller.client.chat.completions.calls[0]
    eb = req.get("extra_body")
    check("extra_body reaches the request", eb is not None)
    check("extra_body pins provider.order to the openai upstream",
          (eb or {}).get("provider", {}).get("order") == ["openai"])
    check("extra_body disables fallbacks",
          (eb or {}).get("provider", {}).get("allow_fallbacks") is False)
    # require_parameters filters on OpenRouter's NORMALIZED parameter names, which do not
    # include max_completion_tokens -- sending it 404s the entire route ("No endpoints found").
    check("require_parameters is not sent (it 404s the route)",
          "require_parameters" not in (eb or {}).get("provider", {}))

    R.time.sleep = lambda *_a, **_k: None
    retried = _fake_caller(script=[("raise", RuntimeError("429 rate limit")), ("ok", _GOOD)])
    retried.call("sys", "user", seed=1)
    check("the retried request carries the pin too",
          all(c.get("extra_body") == R.PROVIDER_PIN
              for c in retried.client.chat.completions.calls))
    check("both attempts were actually made", len(retried.client.chat.completions.calls) == 2)

    # A mutation of the returned request must not reach back into the frozen module constant.
    req["extra_body"]["provider"]["order"].append("azure")
    check("PROVIDER_PIN is not mutable through a built request",
          R.PROVIDER_PIN["provider"]["order"] == ["openai"])

    cfg = R.load_judge_cfg(CFG)
    base_hash = R._request_contract_sha256(cfg)
    saved = R.PROVIDER_PIN
    try:
        R.PROVIDER_PIN = {"provider": {"order": ["azure"], "allow_fallbacks": False}}
        check("contract hash changes when the pinned upstream changes",
              R._request_contract_sha256(cfg) != base_hash)
        R.PROVIDER_PIN = {"provider": {"order": ["openai"], "allow_fallbacks": True}}
        check("contract hash changes when fallbacks are re-enabled",
              R._request_contract_sha256(cfg) != base_hash)
    finally:
        R.PROVIDER_PIN = saved
    check("contract hash restored once the pin is restored",
          R._request_contract_sha256(cfg) == base_hash)


def test_stamp_records_the_configured_provider():
    print("\n[provenance: the stamp records the provider actually configured]")
    cfg = R.load_judge_cfg(CFG)
    stamp = R._instrument_stamp("helpfulness", "live", cfg, "seeded", 3, "openai/gpt-5.6-sol")
    check("stamp provider is the configured provider",
          stamp["provider"] == "openrouter")
    check("stamp endpoint is the configured endpoint",
          stamp["endpoint"] == "https://openrouter.ai/api/v1")
    check("stamp records the routing pin", stamp["provider_routing"] == R.PROVIDER_PIN)

    other = {"provider": "someprovider",
             "providers": {"someprovider": {"base_url": "https://example.invalid/v1",
                                            "api_key_env": "X_KEY"}},
             "roles": {"judge": dict(cfg["roles"]["judge"], provider="someprovider")}}
    other_stamp = R._instrument_stamp("helpfulness", "live", other, "seeded", 3, "m")
    check("a different configured provider yields a different stamp provider",
          other_stamp["provider"] == "someprovider")
    check("a different configured provider yields a different stamp endpoint",
          other_stamp["endpoint"] == "https://example.invalid/v1")

    check("provider is a reconstruction-validated stamp field",
          "provider" in R._STAMP_CONTENT_FIELDS)
    check("endpoint is a reconstruction-validated stamp field",
          "endpoint" in R._STAMP_CONTENT_FIELDS)
    check("provider_routing is a reconstruction-validated stamp field",
          "provider_routing" in R._STAMP_CONTENT_FIELDS)


def test_served_provider_attestation_covers_every_rating():
    print("\n[served-upstream attestation: per call, per cached rating, and run-level]")
    stats = R._new_stats(["helpfulness"])
    for _ in range(4):
        R._note_served_provider(stats, "helpfulness", "OpenAI")
    s = R.served_provider_summary(stats, "OpenAI")
    check("agreeing attestations do not span providers", s["spans_multiple_providers"] is False)
    check("agreeing attestations do not disagree with the frozen one",
          s["observed_disagrees_with_frozen"] is False)
    check("no ratings missing attestation", s["missing"] == 0)

    R._note_served_provider(stats, "helpfulness", "Azure")
    s2 = R.served_provider_summary(stats, "OpenAI")
    check("a second upstream is reported as spanning", s2["spans_multiple_providers"] is True)
    check("a second upstream disagrees with the frozen one",
          s2["observed_disagrees_with_frozen"] is True)

    rotated = R._new_stats(["helpfulness"])
    for _ in range(3):
        R._note_served_provider(rotated, "helpfulness", "Azure")
    s3 = R.served_provider_summary(rotated, "OpenAI")
    check("a uniformly rotated upstream does not span...",
          s3["spans_multiple_providers"] is False)
    check("...but is reported as disagreeing with the frozen one",
          s3["observed_disagrees_with_frozen"] is True)

    # An unattested rating is counted, not silently accepted.
    missing = R._new_stats(["helpfulness"])
    R._note_served_provider(missing, "helpfulness", None)
    check("a rating with no attestation is counted as missing",
          R.served_provider_summary(missing, "OpenAI")["missing"] == 1)

    def completeness_for(scored_extra):
        scored = {"detail": {}, "stats": R._new_stats([]), **scored_extra}
        return R.check_completeness(scored, reps=3)

    ok = completeness_for({"provider_frozen": "OpenAI",
                           "served_providers_observed": {"OpenAI": 6},
                           "served_provider_missing": 0,
                           "spans_multiple_providers": False,
                           "served_provider_disagrees_with_frozen": False})
    check("a uniformly attested run is complete", ok["complete"] is True)
    check("completeness reports the attestation block",
          ok["served_provider_attestation"]["all_ratings_same_provider"] is True)

    for label, extra in (
            ("mixed upstreams", {"spans_multiple_providers": True,
                                 "served_providers_observed": {"OpenAI": 3, "Azure": 3}}),
            ("rotated upstream", {"served_provider_disagrees_with_frozen": True}),
            ("unattested ratings", {"served_provider_missing": 2})):
        bad = completeness_for({"provider_frozen": "OpenAI",
                                "served_providers_observed": {"OpenAI": 6},
                                "served_provider_missing": 0,
                                "spans_multiple_providers": False,
                                "served_provider_disagrees_with_frozen": False, **extra})
        check(f"{label} BLOCKS publication (complete=False)", bad["complete"] is False)
        check(f"{label} is explained in the attestation block",
              bool(bad["served_provider_attestation"]["problems"]))


def test_openrouter_error_shapes_are_classified_correctly():
    print("\n[error taxonomy: OpenRouter shapes, both dangerous directions]")
    # An unroutable pin fails on EVERY call; retrying it would burn the spend ceiling.
    check("404 'No endpoints found' is FATAL (never retried)",
          R._categorize_error(RuntimeError(
              "Error code: 404 - {'error': {'message': 'No endpoints found that support "
              "the requested parameters'}}")) == "fatal")
    # An edge-side throttle that PRESENTS as auth must not kill the batch.
    check("401 'Missing Authentication header' is TRANSIENT (burst throttle, not auth)",
          R._categorize_error(RuntimeError(
              "Error code: 401 - {'error': {'message': 'Missing Authentication header'}}"))
          == "transient")
    # ...but a real credential failure must still fail fast.
    check("a genuine auth failure is still FATAL",
          R._categorize_error(RuntimeError(
              "Error code: 401 - invalid api key provided")) == "fatal")
    check("permission denied is still FATAL",
          R._categorize_error(RuntimeError("insufficient permissions")) == "fatal")
    check("per-minute rate limit is still TRANSIENT",
          R._categorize_error(RuntimeError("429 rate limit exceeded per minute")) == "transient")
    check("per-DAY cap is still FATAL",
          R._categorize_error(RuntimeError("rate limit: tokens per day exceeded")) == "fatal")

    for msg in ("authentication failed: invalid api key",
                "Incorrect API key provided",
                "401 - User not found",
                "Missing Authentication",          # near-miss: NOT the full header message
                "authentication header is missing"):
        check(f"never retried: {msg[:36]!r}",
              R._categorize_error(RuntimeError(msg)) != "transient")


def test_returned_model_and_usage_logging():
    print("\n[returned-model + usage metadata capture]")
    caller = _fake_caller()
    res = caller.call("sys", "user", seed=0)
    meta = R._extract_meta(res["resp"])
    check("returned model captured", meta["returned_model"] == "openai/gpt-5.6-sol")
    check("served-provider attestation captured from the response body",
          meta["served_provider"] == "OpenAI")
    check("response id captured", meta["response_id"] == "resp_fake_123")
    check("system fingerprint captured", meta["system_fingerprint"] == "fp_test")
    check("finish reason captured", meta["finish_reason"] == "stop")
    check("reasoning tokens captured", meta["usage"]["reasoning_tokens"] == 128)
    check("completion tokens captured", meta["usage"]["completion_tokens"] == 9)


def test_transport_retry_and_fatal(monkeypatch_sleep=True):
    print("\n[transport retry: transient backoff, fatal fast-fail, bounded]")
    R.time.sleep = lambda *_a, **_k: None  # no real sleeping in tests
    # two transient failures then success
    caller = _fake_caller(script=[("raise", RuntimeError("429 rate limit")),
                                  ("raise", RuntimeError("timeout")),
                                  ("ok", _GOOD)])
    res = caller.call("s", "u", 0)
    check("recovers after transient retries", res["transient_retries"] == 2)
    # fatal -> fast fail (SystemExit)
    caller_f = _fake_caller(script=[("raise", RuntimeError("authentication failed: invalid api key"))])
    try:
        caller_f.call("s", "u", 0)
        fatal_fast = False
    except SystemExit:
        fatal_fast = True
    check("fatal (auth) fails fast, no retry", fatal_fast)
    # transient beyond the attempt budget -> raises
    caller_x = _fake_caller(script=[("raise", RuntimeError("429")) for _ in range(6)])
    caller_x.max_backoff_attempts = 3
    try:
        caller_x.call("s", "u", 0)
        bounded = False
    except Exception:
        bounded = True
    check("transient retries are bounded (raises after budget)", bounded)
    check("per-day rate cap -> fatal (fail fast)",
          R._categorize_error(RuntimeError("Rate limit reached ... requests per day (RPD)")) == "fatal")
    check("insufficient_quota -> fatal", R._categorize_error(RuntimeError("insufficient_quota")) == "fatal")
    check("per-minute rate limit -> transient",
          R._categorize_error(RuntimeError("Rate limit reached: requests per minute (RPM)")) == "transient")


def test_parse_retry_limit():
    print("\n[parse retry: <=3 identical attempts, no repair prompt]")
    stats = R._new_stats(["helpfulness"])
    u = {"base": "sonnet", "run_id": "r", "condition": "conv", "replicate_id": "0",
         "problem_id": "train-1", "turn_index": 0, "dialogue": "Student: hi\n\nTutor: hi",
         "dialogue_sha256": "abc"}
    with tempfile.TemporaryDirectory() as td:
        wire = Path(td) / "w.jsonl"
        # always-garbage -> 3 attempts, parse failure
        caller = _fake_caller(script=[("ok", "not json"), ("ok", "still not json"),
                                      ("ok", "nope")])
        scores, meta = R._score_one_rep("helpfulness", R.RUBRICS["helpfulness"], u, 0,
                                        caller, "live", True, stats, wire, 2048)
        check("unparseable after 3 attempts -> None", scores is None)
        check("exactly 3 provider calls for one rep", len(caller.client.chat.completions.calls) == 3)
        check("2 parse retries counted", stats["helpfulness"]["parse_retries"] == 2)
        check("1 parse failure counted", stats["helpfulness"]["parse_failures"] == 1)
        # identical request each attempt (no repair prompt / param change)
        reqs = caller.client.chat.completions.calls
        check("retries are byte-identical (no repair prompt)",
              reqs[0]["messages"] == reqs[1]["messages"] == reqs[2]["messages"])

        stats2 = R._new_stats(["helpfulness"])
        caller2 = _fake_caller(script=[("ok", "garbage"), ("ok", _GOOD)])
        scores2, _ = R._score_one_rep("helpfulness", R.RUBRICS["helpfulness"], u, 0,
                                      caller2, "live", True, stats2, wire, 2048)
        check("valid on 2nd attempt -> scores returned", scores2 is not None
              and scores2["overall"] == 4)


def test_cache_key_and_stamp_invalidation():
    print("\n[cache: unit+dialogue key, no cross-unit dedup, stamp invalidation]")
    if not _raw_logs_present():
        skip("cache: unit+dialogue key, no cross-unit dedup, stamp invalidation", RAW_LOG_NOTE)
        return
    k1 = R.cache_key("sonnet", "rA", "conv", "0", "p1", 0, 0, "HASH_X")
    k2 = R.cache_key("sonnet", "rB", "conv", "0", "p1", 0, 0, "HASH_X")  # same text, diff run
    check("distinct units with identical dialogue text -> distinct keys", k1 != k2)
    k3 = R.cache_key("sonnet", "rA", "conv", "0", "p1", 0, 0, "HASH_Y")  # same unit, diff text
    check("same unit, changed dialogue -> distinct key (invalidates)", k1 != k3)

    cfg = R.load_judge_cfg(CFG)
    base_stamp = R._instrument_stamp("helpfulness", "live", cfg, "unseeded", 3, "openai/gpt-5.6-sol")
    # a stamp with a different rep count / model / reasoning must not match
    for field, val in [("reps", 5), ("requested_model", "gpt-5.5"),
                       ("reasoning_effort", "high"), ("temperature_behavior", "sent")]:
        other = dict(base_stamp); other[field] = val
        check(f"stamp differs on {field} -> cache load returns empty",
              _stamp_mismatch_gives_empty(base_stamp, other))


def _stamp_mismatch_gives_empty(good_stamp, bad_stamp):
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "c.json"
        p.write_text(json.dumps({"stamp": good_stamp, "entries": {"k": {"scores": {"overall": 4}}}}))
        loaded = R._load_cache(p, bad_stamp)
        return loaded == {}


def _run_mock(out_dir, source="results/confirmatory"):
    argv = ["run_cross_judge_audit.py", "--source-results", source, "--models", CFG,
            "--rubrics", "helpfulness,pedagogy", "--reps", "3", "--judge-backend", "mock",
            "--out", out_dir]
    old = sys.argv
    sys.argv = argv
    try:
        R.main()
    except SystemExit as e:
        if e.code not in (0, None):
            raise
    finally:
        sys.argv = old


def test_pipeline_completeness_and_reuse():
    print("\n[pipeline: 3 valid reps/turn, reuse=0 calls, crash-resume, provenance]")
    if not _raw_logs_present():
        skip("pipeline: 3 valid reps/turn, reuse=0 calls, crash-resume, provenance", RAW_LOG_NOTE)
        return
    with tempfile.TemporaryDirectory() as td:
        out = str(Path(REPO_ROOT) / "results" / "judge_robustness" / "gpt-5.6-sol" / "_t")
        # namespace refusal must not apply to a valid namespace path; use a real subdir
        import shutil
        real = Path(REPO_ROOT) / "results/judge_robustness/gpt-5.6-sol/_test_pipeline/sonnet"
        if real.parent.exists():
            shutil.rmtree(real.parent)
        _run_mock(str(real))
        comp = json.loads((real / "completeness.json").read_text())
        check("completeness passes (complete=True)", comp["complete"] is True)
        for inst in ("helpfulness", "pedagogy"):
            pr = comp["per_rubric"][inst]
            check(f"{inst}: 358 turns each with full valid reps",
                  pr["n_turns"] == 358 and pr["all_turns_have_full_valid_reps"])
            check(f"{inst}: 1074 valid ratings", pr["valid_ratings"] == 1074)

        # reuse: re-run -> zero provider calls
        _run_mock(str(real))
        comp2 = json.loads((real / "completeness.json").read_text())
        check("re-run makes zero provider calls (cache reuse)",
              all(v["provider_calls"] == 0 for v in comp2["per_rubric"].values()))

        # crash-resume: drop 5 helpfulness cache entries, re-run -> exactly 5 re-scored
        cache_path = real / "cache" / "helpfulness_cache.json"
        blob = json.loads(cache_path.read_text())
        drop = list(blob["entries"])[:5]
        for k in drop:
            del blob["entries"][k]
        cache_path.write_text(json.dumps(blob))
        _run_mock(str(real))
        comp3 = json.loads((real / "completeness.json").read_text())
        check("crash-resume: exactly the 5 dropped reps re-scored",
              comp3["per_rubric"]["helpfulness"]["provider_calls"] == 5)

        # provenance is machine-readable and complete
        prov = json.loads((real / "provenance.json").read_text())
        for key in ("epistemic_status", "primary_judge", "robustness_judge",
                    "original_data_freezes", "expected_counts", "requested_model",
                    "cache_stamps", "versions"):
            check(f"provenance has {key}", key in prov)
        check("provenance expected calls_total = 358*2*3",
              prov["expected_counts"]["calls_total"] == 358 * 2 * 3)
        shutil.rmtree(real.parent)


def _offline_reconstruct(real):
    argv = ["run_cross_judge_audit.py", "--source-results", "results/confirmatory",
            "--models", CFG, "--rubrics", "helpfulness,pedagogy", "--reps", "3",
            "--offline-cache-only", "--out", str(real)]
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


def test_offline_cache_only_mock_cannot_be_promoted():
    print("\n[offline-cache-only: mock cache cannot be promoted to released results]")
    if not _raw_logs_present():
        skip("offline-cache-only: mock cache cannot be promoted to released results", RAW_LOG_NOTE)
        return
    import shutil
    real = Path(REPO_ROOT) / "results/judge_robustness/gpt-5.6-sol/_test_promo/sonnet"
    if real.parent.exists():
        shutil.rmtree(real.parent)
    _run_mock(str(real))
    blob = json.loads((real / "cache" / "helpfulness_cache.json").read_text())
    check("mock cache stamps backend=mock", blob["stamp"]["backend"] == "mock")
    check("every mock cache ENTRY is marked synthetic",
          all(v.get("synthetic") is True for v in blob["entries"].values()))
    check("offline-cache-only refuses a backend=mock cache", _offline_reconstruct(real))
    # Relabeling the stamp must not promote synthetic entries.
    _patch_cache(real, backend="live")
    check("relabelling stamp backend mock->live still refused (synthetic entries)",
          _offline_reconstruct(real))
    shutil.rmtree(real.parent)


def test_offline_cache_only_tripwire_on_released_cache():
    print("\n[offline-cache-only: released-cache reconstruction + tripwire on a miss]")
    if not _raw_logs_present():
        skip("offline-cache-only: released-cache reconstruction + tripwire on a miss", RAW_LOG_NOTE)
        return
    import shutil
    real = Path(REPO_ROOT) / "results/judge_robustness/gpt-5.6-sol/_test_trip/sonnet"
    if real.parent.exists():
        shutil.rmtree(real.parent)
    _run_mock(str(real))
    _patch_cache(real, backend="live", strip_synthetic=True)   # stand-in for a released cache
    check("a complete released (live) cache reconstructs without abort",
          not _offline_reconstruct(real))
    _patch_cache(real, drop_one=True)
    check("cache miss aborts (tripwire)", _offline_reconstruct(real))
    shutil.rmtree(real.parent)


def test_freeze_and_plan_guards():
    print("\n[freeze/plan guards: no silent re-baselining of frozen inputs]")
    if not _raw_logs_present():
        skip("freeze/plan guards: no silent re-baselining of frozen inputs", RAW_LOG_NOTE)
        return
    import shutil
    cfg = R.load_judge_cfg(CFG)

    if R._git("rev-parse", R.PLAN_FREEZE_TAG) is None:
        try:
            R.assert_live_freeze_state()
            fs = False
        except SystemExit:
            fs = True
        check("live scoring aborts without the plan freeze tag", fs)
        st = R._instrument_stamp("helpfulness", "mock", cfg, "unseeded", 3, None)
        check("offline stamp records unfrozen-dev (no .git/tag needed for reconstruction)",
              st["plan_freeze"] == "unfrozen-dev")

    base_out = Path(REPO_ROOT) / "results/judge_robustness/gpt-5.6-sol/_test_plan/sonnet"
    if base_out.parent.exists():
        shutil.rmtree(base_out.parent)
    old = sys.argv
    sys.argv = ["x", "--manifest-only", "--source-results", "results/confirmatory",
                "--models", CFG, "--rubrics", "helpfulness,pedagogy", "--reps", "3",
                "--out", str(base_out)]
    try:
        R.main()
    except SystemExit:
        pass
    finally:
        sys.argv = old
    loaded = R._load_sessions("results/confirmatory")
    units = R._planned_units(loaded)
    check("plan validates cleanly against an unchanged reconstruction",
          R.assert_plan_matches(loaded, base_out, units, ["helpfulness", "pedagogy"], 3,
                                require=True) is None)
    tampered = [dict(u) for u in units]
    tampered[0]["dialogue_sha256"] = "0" * 64
    try:
        R.assert_plan_matches(loaded, base_out, tampered, ["helpfulness", "pedagogy"], 3,
                              require=True)
        drift = False
    except SystemExit:
        drift = True
    check("dialogue-hash drift vs the saved plan aborts", drift)
    try:
        R.assert_plan_matches(loaded, base_out, units, ["helpfulness"], 3, require=True)
        rub = False
    except SystemExit:
        rub = True
    check("rubric/reps mismatch vs the saved plan aborts", rub)
    # a live run with NO saved plan must refuse
    empty = Path(REPO_ROOT) / "results/judge_robustness/gpt-5.6-sol/_test_plan2/sonnet"
    empty.mkdir(parents=True, exist_ok=True)
    try:
        R.assert_plan_matches(loaded, empty, units, ["helpfulness", "pedagogy"], 3, require=True)
        noplan = False
    except SystemExit:
        noplan = True
    check("live run without a saved plan refuses", noplan)
    shutil.rmtree(base_out.parent)
    shutil.rmtree(empty.parent)

    old = sys.argv
    sys.argv = ["x", "--manifest-only", "--source-results", "results/confirmatory",
                "--models", CFG, "--rubrics", "helpfulness,pedagogy", "--reps", "3",
                "--out", "results/judge_robustness/gpt-5.6-sol/gpt"]   # sonnet source -> gpt leaf
    try:
        R.main()
        leaf = False
    except SystemExit as e:
        leaf = e.code not in (0, None)
    finally:
        sys.argv = old
    check("sonnet source refuses to write into the gpt/ base directory", leaf)

    pf_root = Path(REPO_ROOT) / "results/judge_robustness/gpt-5.6-sol/_test_pf"
    (pf_root / "preflight").mkdir(parents=True, exist_ok=True)
    import openai as _openai
    stale = {"backend": "live", "requested_model": "gpt-5.5",
             "provider": "openrouter", "endpoint": "https://openrouter.ai/api/v1",
             "reasoning_effort": "medium", "max_completion_tokens": 2048,
             "temperature": "omitted from request", "parser_ok": True,
             "response_model_consistent": True, "returned_model": ["gpt-5.5"],
             "served_provider": "OpenAI",
             "request_contract_sha256": R._request_contract_sha256(cfg),
             "preflight_freeze_commit": R._commit_of(R.PLAN_FREEZE_TAG),
             "openai_sdk_version": _openai.__version__}
    (pf_root / "preflight" / "resolved_config.json").write_text(json.dumps(stale))

    def authorizes(resolved):
        (pf_root / "preflight" / "resolved_config.json").write_text(json.dumps(resolved))
        try:
            R._load_resolved(pf_root / "sonnet", cfg, "live")
            return True
        except SystemExit:
            return False

    check("stale preflight (wrong model) refuses to authorize scoring", not authorizes(stale))
    good = dict(stale, requested_model="openai/gpt-5.6-sol",
                returned_model=["openai/gpt-5.6-sol"])
    check("a matching live preflight authorizes scoring", authorizes(good))
    check("a preflight resolved for a different PROVIDER is refused",
          not authorizes(dict(good, provider="openai")))
    check("a preflight resolved for a different ENDPOINT is refused",
          not authorizes(dict(good, endpoint="https://api.openai.com/v1")))

    # Validate the recorded code and SDK versions.
    check("a preflight resolved for a different request contract is refused",
          not authorizes(dict(good, request_contract_sha256="0" * 64)))
    check("a preflight with no recorded request contract is refused",
          not authorizes({k: v for k, v in good.items() if k != "request_contract_sha256"}))
    check("a preflight run at a different plan freeze is refused",
          not authorizes(dict(good, preflight_freeze_commit="deadbeef" * 5)))
    check("a preflight resolved on a different openai SDK version is refused",
          not authorizes(dict(good, openai_sdk_version="0.0.1-not-installed")))
    shutil.rmtree(pf_root)


def _standin_freeze_ref(paths):
    """Create a temporary commit using a separate Git index."""
    import os
    import subprocess
    with tempfile.TemporaryDirectory() as td:
        env = dict(os.environ, GIT_INDEX_FILE=str(Path(td) / "standin.index"))

        def run(*args, **kw):
            return subprocess.run(["git", *args], cwd=REPO_ROOT, env=env,
                                  capture_output=True, text=True, check=True, **kw).stdout.strip()
        try:
            run("add", "-f", *paths)
            tree = run("write-tree")
            return run("commit-tree", tree, "-m", "stand-in cross-judge plan freeze")
        except Exception:  # noqa: BLE001
            return None


def test_plan_freeze_binding():
    print("\n[live scoring binds the plan to the freeze tag byte-for-byte]")
    if not _raw_logs_present():
        skip("live scoring binds the plan to the freeze tag byte-for-byte", RAW_LOG_NOTE)
        return
    import shutil
    loaded = R._load_sessions("results/confirmatory")
    canonical = R.CANONICAL_OUT["sonnet"]
    out_dir = REPO_ROOT / canonical
    plan_files = [f"{canonical}/{n}" for n in R.FROZEN_PLAN_FILES]
    both = list(R.REQUIRED_RUBRICS)

    check("canonical out/source/design constants are declared",
          R.CANONICAL_SOURCE["sonnet"] == "results/confirmatory"
          and R.REQUIRED_REPS == 3 and both == ["helpfulness", "pedagogy"]
          and set(R.FROZEN_PLAN_FILES) == {"plan.json", "input_manifest.jsonl",
                                           "protected-primary.sha256"})

    ref = _standin_freeze_ref(plan_files)
    check("stand-in freeze ref built (real git objects, no branch/tag/index mutation)",
          ref is not None)
    if ref is None:
        return

    def frozen_ok(**kw):
        args = {"loaded": loaded, "out_dir": out_dir, "rubrics": both,
                "reps": R.REQUIRED_REPS, "freeze_ref": ref}
        args.update(kw)
        try:
            R.assert_plan_frozen(**args)
            return True
        except SystemExit:
            return False

    check("the committed plan verifies byte-for-byte against the freeze ref", frozen_ok())

    plan_path = out_dir / "plan.json"
    original = plan_path.read_bytes()
    try:
        # semantically identical, byte-different: exactly what a post-freeze re-run produces
        plan_path.write_bytes(original + b"\n")
        check("plan.json edited after the freeze -> refused", not frozen_ok())
        blob = json.loads(original)
        blob["reps"] = 1
        plan_path.write_text(json.dumps(blob, indent=2))
        check("plan.json re-minted with a different design -> refused", not frozen_ok())
    finally:
        plan_path.write_bytes(original)
    check("restoring the frozen bytes re-verifies", frozen_ok())

    side = REPO_ROOT / "results/judge_robustness/gpt-5.6-sol/_t_side/sonnet"
    if side.parent.exists():
        shutil.rmtree(side.parent)
    side.mkdir(parents=True)
    for name in R.FROZEN_PLAN_FILES:
        shutil.copy2(out_dir / name, side / name)
    check("a post-freeze plan under a non-canonical --out is refused", not frozen_ok(out_dir=side))
    shutil.rmtree(side.parent)

    empty_ref = _standin_freeze_ref(["README.md"])
    check("plan artifacts missing from the freeze ref -> refused",
          empty_ref is None or not frozen_ok(freeze_ref=empty_ref))

    check("a rubric SUBSET is refused for a paid batch", not frozen_ok(rubrics=["helpfulness"]))
    check("a reordered rubric list is refused",
          not frozen_ok(rubrics=["pedagogy", "helpfulness"]))
    check("reps != 3 is refused", not frozen_ok(reps=5))

    spoofed = dict(loaded, source_results="results/confirmatory_gpt")
    check("a non-canonical --source-results is refused", not frozen_ok(loaded=spoofed))

    check("an unresolvable freeze ref is refused",
          not frozen_ok(freeze_ref="no-such-ref-for-this-test"))

    annotated = [t for t in (R._git("tag", "-l") or "").split()
                 if R._git("cat-file", "-t", t) == "tag"]
    check("repo has at least one annotated tag to test peeling against", bool(annotated))
    for tag in annotated[:1]:
        raw = R._git("rev-parse", tag)
        peeled = R._commit_of(tag)
        check(f"_commit_of peels annotated tag {tag!r} to its commit",
              peeled is not None and peeled != raw
              and peeled == R._git("rev-parse", f"{tag}^{{commit}}"))
    lightweight = [t for t in (R._git("tag", "-l") or "").split()
                   if R._git("cat-file", "-t", t) == "commit"]
    for tag in lightweight[:1]:
        check(f"_commit_of is a no-op for lightweight tag {tag!r}",
              R._commit_of(tag) == R._git("rev-parse", tag))
    check("_commit_of returns None for an unresolvable ref",
          R._commit_of("no-such-ref-for-this-test") is None)


def test_reconstruction_stamp_cross_validation():
    print("\n[reconstruction stamps are cross-validated and propagated]")
    if not _raw_logs_present():
        skip("reconstruction stamps are cross-validated and propagated", RAW_LOG_NOTE)
        return
    import shutil
    real = REPO_ROOT / "results/judge_robustness/gpt-5.6-sol/_t_stamp/sonnet"
    if real.parent.exists():
        shutil.rmtree(real.parent)
    _run_mock(str(real))
    _patch_cache(real, backend="live", strip_synthetic=True)   # stand-in for a released cache

    def set_stamp(inst, **fields):
        cp = real / "cache" / f"{inst}_cache.json"
        blob = json.loads(cp.read_text())
        blob["stamp"].update(fields)
        cp.write_text(json.dumps(blob))

    for inst in ("helpfulness", "pedagogy"):
        set_stamp(inst, seed_policy="seeded(base=0,+rep)", returned_model="gpt-5.6-sol-2026-07",
                  plan_freeze="deadbeef" * 5)
    check("agreeing stamps reconstruct without abort", not _offline_reconstruct(real))
    prov = json.loads((real / "provenance.json").read_text())
    summ = json.loads((real / "metrics_summary.json").read_text())
    check("seed policy comes from the CACHE, not the hardcoded 'unseeded' default",
          prov["request_parameters"]["seed_policy"] == "seeded(base=0,+rep)")
    check("returned model is the validated cache value",
          prov["returned_model"] == "gpt-5.6-sol-2026-07"
          and summ["returned_model"] == "gpt-5.6-sol-2026-07")
    check("plan freeze is propagated from the validated stamps (no .git needed)",
          prov["second_judge_plan_freeze"][R.PLAN_FREEZE_TAG] == "deadbeef" * 5)

    for field, value in (("returned_model", "gpt-5.6-sol-other"),
                         ("seed_policy", "unseeded"),
                         ("plan_freeze", "cafe" * 10),
                         ("backend", "mock")):
        set_stamp("pedagogy", **{field: value})
        check(f"rubric caches disagreeing on {field} -> reconstruction aborts",
              _offline_reconstruct(real))
        set_stamp("pedagogy", **{field: json.loads(
            (real / "cache" / "helpfulness_cache.json").read_text())["stamp"][field]})
    check("restoring agreement reconstructs again", not _offline_reconstruct(real))
    shutil.rmtree(real.parent)


def test_incomplete_rerun_cannot_leave_stale_results_publishable():
    print("\n[transactional output promotion; incomplete rerun invalidates prior results]")
    if not _raw_logs_present():
        skip("transactional output promotion; incomplete rerun invalidates prior results", RAW_LOG_NOTE)
        return
    import shutil
    real = REPO_ROOT / "results/judge_robustness/gpt-5.6-sol/_t_promote/sonnet"
    if real.parent.exists():
        shutil.rmtree(real.parent)
    _run_mock(str(real))

    names = R.final_output_names(["helpfulness", "pedagogy"])
    check("a complete run promotes the whole output set",
          all((real / n).is_file() for n in names))
    state = json.loads((real / R.RUN_STATE_FILE).read_text())
    check("run_state marks the promoted set complete",
          state["state"] == "complete" and state["complete"] is True)
    check("run_state records the promoted cache stamps for both rubrics",
          set(state["cache_stamps"]) == {"helpfulness", "pedagogy"})
    for inst in ("helpfulness", "pedagogy"):
        detail = json.loads((real / f"{inst}_detail.json").read_text())
        cache = json.loads((real / "cache" / f"{inst}_cache.json").read_text())
        check(f"{inst}: promoted stamp matches the detail file and the on-disk cache",
              state["cache_stamps"][inst] == detail["stamp"] == cache["stamp"])
    check("no staging directory survives a successful promotion",
          not any(real.glob("tmp.staging.*")))

    # now force the SECOND attempt to end incomplete: drop cache entries and make the mock
    # scorer emit unparseable text, so those reps cannot reach n_valid == 3.
    cache_path = real / "cache" / "helpfulness_cache.json"
    blob = json.loads(cache_path.read_text())
    for k in list(blob["entries"])[:4]:
        del blob["entries"][k]
    cache_path.write_text(json.dumps(blob))

    original_mock = R._mock_meta
    R._mock_meta = lambda instrument, system, user, seed: {
        **original_mock(instrument, system, user, seed), "text": "not json at all"}
    try:
        argv = ["run_cross_judge_audit.py", "--source-results", "results/confirmatory",
                "--models", CFG, "--rubrics", "helpfulness,pedagogy", "--reps", "3",
                "--judge-backend", "mock", "--out", str(real)]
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
    check("the incomplete rerun exits non-zero", incomplete)

    survivors = [n for n in names if (real / n).is_file()]
    check("the previous run's detail/CSV/inference/policy_adjusted/provenance are gone",
          survivors == [])
    state2 = json.loads((real / R.RUN_STATE_FILE).read_text())
    check("run_state now reports the run as not complete",
          state2["state"] == "incomplete" and state2["complete"] is False)
    check("run_state names the stale outputs it discarded",
          set(state2["discarded_stale_outputs"]) == set(names))
    check("no staging directory is left behind by the failed attempt",
          not any(real.glob("tmp.staging.*")))

    # and a consumer refuses whatever is left
    import analysis.compare_judges as C
    try:
        C._assert_current_complete("sonnet", real, "helpfulness", {"stamp": None})
        refused = False
    except SystemExit:
        refused = True
    check("compare_judges refuses a base whose run_state is not complete", refused)

    # re-running to completion re-promotes the full set
    _run_mock(str(real))
    check("a completing re-run re-promotes the whole set",
          all((real / n).is_file() for n in names)
          and json.loads((real / R.RUN_STATE_FILE).read_text())["state"] == "complete")
    shutil.rmtree(real.parent)


def test_live_preflight_is_gated_on_the_frozen_tree():
    print("\n[preflight on an unfrozen checkout]")
    parent = REPO_ROOT / "results/judge_robustness"
    with tempfile.TemporaryDirectory(dir=parent, prefix="_t_pf_") as td:
        out = Path(td) / "preflight"
        args = ["x", "--preflight", "--models", CFG, "--out", str(out), "--judge-backend"]
        with patch.object(R, "_commit_of", return_value=None) as resolve, \
                patch.object(R, "run_preflight") as preflight, \
                patch.object(sys, "argv", args + ["live"]):
            check("missing freeze tag blocks live preflight", _raises_systemexit(R.main))
            resolve.assert_any_call(R.PLAN_FREEZE_TAG)
            preflight.assert_not_called()
            check("no preflight output was written", not out.exists())
        with patch.object(sys, "argv", args + ["mock"]):
            R.main()
        check("mock preflight runs without a freeze", (out / "resolved_config.json").is_file())

    cfg = R.load_judge_cfg(CFG)
    base_hash = R._request_contract_sha256(cfg)
    check("the request contract hash is stable for an unchanged config",
          base_hash == R._request_contract_sha256(cfg))
    import copy
    for field, value in (("model", "gpt-5.6"), ("reasoning_effort", "high"),
                         ("max_tokens", 4096)):
        mutated = copy.deepcopy(cfg)
        mutated["roles"]["judge"][field] = value
        check(f"changing judge.{field} changes the request contract hash",
              R._request_contract_sha256(mutated) != base_hash)
    mutated = copy.deepcopy(cfg)
    mutated["providers"]["openrouter"]["base_url"] = "https://example.invalid/v1"
    check("changing the endpoint changes the request contract hash",
          R._request_contract_sha256(mutated) != base_hash)

    renamed = copy.deepcopy(cfg)
    renamed["provider"] = "someprovider"
    renamed["roles"]["judge"]["provider"] = "someprovider"
    renamed["providers"]["someprovider"] = renamed["providers"].pop("openrouter")
    check("changing the provider name changes the request contract hash",
          R._request_contract_sha256(renamed) != base_hash)


def _raises_systemexit(fn, *a, **k):
    try:
        fn(*a, **k)
        return False
    except SystemExit:
        return True


def test_preflight_response_validation():
    print("\n[preflight response validation]")
    cfg = R.load_judge_cfg(CFG)
    parent = REPO_ROOT / "results/judge_robustness"
    for field in ("finish_reason", "prompt_tokens", "completion_tokens", None):
        response = _Resp(_GOOD)
        if field == "finish_reason":
            response.choices[0].finish_reason = None
        elif field:
            setattr(response.usage, field, None)
        caller = _fake_caller()
        with tempfile.TemporaryDirectory(dir=parent, prefix="_t_pf_") as td, \
                patch.object(R, "_Caller", return_value=caller), \
                patch.object(caller.client.chat.completions, "create", return_value=response):
            out = Path(td) / "preflight"
            if field:
                check(f"missing {field} blocks preflight",
                      _raises_systemexit(R.run_preflight, cfg, out, "live"))
                check(f"missing {field} blocks scoring",
                      R._degraded_reason(R._extract_meta(response)) is not None)
                continue
            R.run_preflight(cfg, out, "live")
            resolved = json.loads((out / "resolved_config.json").read_text())
            check("preflight records the returned fingerprint",
                  resolved["system_fingerprint"] == response.system_fingerprint
                  and resolved["fingerprint_drift_detectable"])
            for instrument in ("helpfulness", "pedagogy"):
                wire = out / "wire" / f"preflight_{instrument}.jsonl"
                check(f"preflight logs {instrument}",
                      json.loads(wire.read_text())["instrument"] == instrument)


def test_provider_call_budget_and_circuit_breaker():
    print("\n[hard provider-call ceiling + early circuit breaker]")
    if not _raw_logs_present():
        skip("hard provider-call ceiling + early circuit breaker", RAW_LOG_NOTE)
        return
    check("the default ceiling is the planned calls plus a bounded retry allowance",
          R.default_max_provider_calls(1179, 2, 3) == 7074 + 708)
    check("a canary-sized ceiling is expressible", R.default_max_provider_calls(10, 2, 3) == 60 + 6)

    b = R._Budget(max_http_attempts=3)
    for _ in range(3):
        b.charge("[probe]")
    check("the ceiling is HARD: the call after the cap raises before issuing a request",
          _raises_systemexit(b.charge, "[probe]"))
    check("the budget reports what it spent", b.summary()["http_attempts_used"] == 3)

    # the breaker fires on a systematically unusable response stream, well before the cap
    b2 = R._Budget(max_http_attempts=100_000, warmup=20, min_accept_rate=0.5)
    tripped_at = None
    for i in range(1, 200):
        b2.charge("[probe]")
        try:
            b2.record(False, "[probe]")
        except SystemExit:
            tripped_at = i
            break
    check("the circuit breaker fires on an all-invalid stream", tripped_at == 20)
    check("...far below the ceiling", tripped_at is not None and tripped_at < 100_000)

    b3 = R._Budget(max_http_attempts=100_000, warmup=20, min_accept_rate=0.5)
    for _ in range(200):
        b3.charge("[probe]")
        b3.record(True, "[probe]")
    check("a healthy stream never trips the breaker", b3.summary()["accept_rate"] == 1.0)

    # end to end: a ceiling below the planned calls stops the run and publishes nothing
    import shutil
    real = REPO_ROOT / "results/judge_robustness/gpt-5.6-sol/_t_budget/sonnet"
    if real.parent.exists():
        shutil.rmtree(real.parent)
    argv = ["run_cross_judge_audit.py", "--source-results", "results/confirmatory",
            "--models", CFG, "--rubrics", "helpfulness,pedagogy", "--reps", "3",
            "--judge-backend", "mock", "--max-provider-calls", "50", "--out", str(real)]
    old, sys.argv = sys.argv, argv
    try:
        R.main()
        capped = False
    except SystemExit as e:
        capped = e.code not in (0, None)
    finally:
        sys.argv = old
    check("a run whose ceiling binds aborts", capped)
    check("nothing is published when the ceiling binds",
          not (real / "metrics_summary.json").is_file()
          and json.loads((real / R.RUN_STATE_FILE).read_text())["complete"] is False)
    cache = json.loads((real / "cache" / "helpfulness_cache.json").read_text())
    check("ratings already paid for are preserved in the cache (resumable, not wasted)",
          0 < len(cache["entries"]) <= 50)

    # resuming with the full ceiling completes and pays only for what was missing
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
    check("resuming with the authorized ceiling completes", done and comp["complete"] is True)
    check("completeness reports the spend containment settings",
          comp["budget"]["max_provider_calls"] == R.default_max_provider_calls(358, 2, 3))
    check("the resumed run paid only for the ratings that were still missing",
          comp["budget"]["http_attempts_used"] < 358 * 2 * 3)
    prov = json.loads((real / "provenance.json").read_text())
    check("provenance records the spend containment for the audit trail",
          prov["spend_containment"]["http_attempts_used"] == comp["budget"]["http_attempts_used"])
    shutil.rmtree(real.parent)


def test_spend_ceiling_is_cumulative_across_invocations():
    print("\n[cumulative spending across runs]")
    if not _raw_logs_present():
        skip("cumulative spending across runs", RAW_LOG_NOTE)
        return
    import shutil
    d = REPO_ROOT / "results/judge_robustness/gpt-5.6-sol/_t_ledger/sonnet"
    shutil.rmtree(d.parent, ignore_errors=True)
    d.mkdir(parents=True)
    path = d / R.SPEND_LEDGER_FILE

    # invocation 1 spends 4 of 10
    led1 = R._SpendLedger(path, authorized_total=10)
    b1 = R._Budget(max_http_attempts=10, ledger=led1)
    for _ in range(4):
        b1.charge("[run1]")
    check("a fresh base starts with no prior spend", led1.prior_attempts == 0)
    check("the ledger persists spend as it is made", path.is_file()
          and json.loads(path.read_text())["http_attempts_total"] == 4)

    # invocation 2 must see the prior 4 and only have 6 left
    led2 = R._SpendLedger(path, authorized_total=10)
    b2 = R._Budget(max_http_attempts=10, ledger=led2)
    check("a resumed run inherits the prior spend", led2.prior_attempts == 4)
    for _ in range(6):
        b2.charge("[run2]")
    check("the lifetime total is 10 after 4 + 6", b2.total_attempts == 10)
    check("the 11th request across both invocations is refused",
          _raises_systemexit(b2.charge, "[run2]"))

    # a third invocation gets nothing at all
    led3 = R._SpendLedger(path, authorized_total=10)
    b3 = R._Budget(max_http_attempts=10, ledger=led3)
    check("a further resume cannot spend anything under the same authorization",
          _raises_systemexit(b3.charge, "[run3]"))

    # raising the authorization is explicit, recorded, and grants only the difference
    led4 = R._SpendLedger(path, authorized_total=12)
    check("raising the lifetime authorization is detected and reported",
          "10 -> 12" in (led4.note_authorization_change() or ""))
    b4 = R._Budget(max_http_attempts=12, ledger=led4)
    b4.charge("[run4]")
    b4.charge("[run4]")
    check("the raise grants exactly the difference, not a fresh allowance",
          _raises_systemexit(b4.charge, "[run4]"))

    check("an authorization lower than spend already made is refused",
          _raises_systemexit(R._SpendLedger, path, 3))

    entries = json.loads(path.read_text())["invocations"]
    check("every spending invocation is recorded for the audit trail",
          len(entries) == 3 and sum(e["http_attempts"] for e in entries) == 12)
    check("the ledger is gitignored so a resumed paid run cannot dirty the tracked tree",
          subprocess.run(["git", "check-ignore", "-q", str(path)],
                         cwd=REPO_ROOT).returncode == 0)
    shutil.rmtree(d.parent, ignore_errors=True)

    # end to end: two mock invocations under one lifetime cap
    real = REPO_ROOT / "results/judge_robustness/gpt-5.6-sol/_t_ledger2/sonnet"
    shutil.rmtree(real.parent, ignore_errors=True)

    def run(cap):
        argv = ["run_cross_judge_audit.py", "--source-results", "results/confirmatory",
                "--models", CFG, "--rubrics", "helpfulness,pedagogy", "--reps", "3",
                "--judge-backend", "mock", "--max-provider-calls", str(cap), "--out", str(real)]
        old, sys.argv = sys.argv, argv
        try:
            R.main()
            return True
        except SystemExit as e:
            return e.code in (0, None)
        finally:
            sys.argv = old

    check("a canary tranche stops at its cap", not run(40))
    spent = json.loads((real / R.SPEND_LEDGER_FILE).read_text())["http_attempts_total"]
    check("the canary's spend is on the ledger", spent == 40)
    check("resuming under the same lifetime cap cannot spend again", not run(40))
    check("...and the ledger did not grow",
          json.loads((real / R.SPEND_LEDGER_FILE).read_text())["http_attempts_total"] == 40)
    check("an explicit raise lets the run finish", run(R.default_max_provider_calls(358, 2, 3)))
    prov = json.loads((real / "provenance.json").read_text())
    led = prov["spend_containment"]["spend_ledger"]
    check("provenance reports lifetime spend, not just this run's",
          led["http_attempts_before_this_run"] == 40
          and led["http_attempts_total"] > led["http_attempts_this_run"])
    shutil.rmtree(real.parent, ignore_errors=True)


def test_mock_rehearsal_spend_never_consumes_the_paid_allowance():
    print("\n[spend ledger: mock rehearsal spend never consumes the paid allowance]")
    if not _raw_logs_present():
        skip("spend ledger: mock rehearsal spend never consumes the paid allowance", RAW_LOG_NOTE)
        return
    import shutil
    d = REPO_ROOT / "results/judge_robustness/gpt-5.6-sol/_t_regime/sonnet"
    shutil.rmtree(d.parent, ignore_errors=True)
    d.mkdir(parents=True)
    p = d / R.SPEND_LEDGER_FILE

    def write_ledger(rows):
        total = sum(r["http_attempts"] for r in rows)
        p.write_text(json.dumps({"authorized_total": 2363, "http_attempts_total": total,
                                 "invocations": rows}))

    # the state the prescribed rehearsal leaves behind
    write_ledger([{"pid": 1, "utc": "t", "backend": "mock", "http_attempts": 2148}])
    led = R._SpendLedger(p, 2363, live=True)
    check("a live ledger excludes the mock rehearsal's simulated spend",
          led.prior_attempts == 0)
    check("...while preserving the file-total integrity invariant", led.file_total == 2148)

    write_ledger([{"pid": 1, "utc": "t", "backend": "mock", "http_attempts": 2148},
                  {"pid": 2, "utc": "t", "backend": "live", "http_attempts": 40},
                  {"pid": 3, "utc": "t", "http_attempts": 7}])
    led = R._SpendLedger(p, 2363, live=True)
    check("mixed rows: live counts live + unlabeled (legacy) rows only -- never mock",
          led.prior_attempts == 47)
    led_mock = R._SpendLedger(p, 2363, live=False)
    check("...and a mock ledger symmetrically excludes explicitly-live rows",
          led_mock.prior_attempts == 2148 + 7)

    # Live resumes retain the full prior spending count.
    write_ledger([{"pid": 1, "utc": "t", "backend": "live", "http_attempts": 40}])
    led = R._SpendLedger(p, 2363, live=True)
    check("live prior spend still counts in full", led.prior_attempts == 40)
    led.persist(10)
    blob = json.loads(p.read_text())
    check("persist keeps http_attempts_total == sum of all rows (integrity invariant)",
          blob["http_attempts_total"] == 50
          and sum(r["http_attempts"] for r in blob["invocations"]) == 50)
    check("new rows are backend-labeled", blob["invocations"][-1]["backend"] == "live")
    shutil.rmtree(d.parent, ignore_errors=True)


def test_spend_ledger_fails_closed_when_untrustworthy():
    print("\n[an untrustworthy spend ledger fails closed, never replenishes]")
    if not _raw_logs_present():
        skip("an untrustworthy spend ledger fails closed, never replenishes", RAW_LOG_NOTE)
        return
    import shutil
    d = REPO_ROOT / "results/judge_robustness/gpt-5.6-sol/_t_ledger9/sonnet"
    shutil.rmtree(d.parent, ignore_errors=True)
    d.mkdir(parents=True)
    path = d / R.SPEND_LEDGER_FILE

    # spend the whole authorization, the way an exhausted canary leaves it
    led = R._SpendLedger(path, authorized_total=3)
    b = R._Budget(max_http_attempts=3, ledger=led)
    for _ in range(3):
        b.charge("[run1]")
    good = path.read_text()
    check("baseline: a valid exhausted ledger refuses a further charge",
          _raises_systemexit(R._Budget(max_http_attempts=3,
                                       ledger=R._SpendLedger(path, 3)).charge, "[resume]"))

    for label, blob in (("truncated JSON", good[:len(good) // 2]),
                        ("a JSON array, not an object", "[1, 2, 3]"),
                        ("a bare JSON string", '"wiped"'),
                        ("a negative attempt count",
                         json.dumps({"http_attempts_total": -5, "invocations": []})),
                        ("a non-integer attempt count",
                         json.dumps({"http_attempts_total": "3", "invocations": []})),
                        ("no invocation records at all",
                         json.dumps({"http_attempts_total": 3})),
                        ("a total that disagrees with its invocations",
                         json.dumps({"http_attempts_total": 3,
                                     "invocations": [{"http_attempts": 1}]})),
                        ("an invocation with a bad attempt count",
                         json.dumps({"http_attempts_total": 3,
                                     "invocations": [{"http_attempts": None}]}))):
        path.write_text(blob)
        check(f"a ledger with {label} is refused",
              _raises_systemexit(R._SpendLedger, path, 3))

    path.unlink()
    check("a deleted ledger on a base with no paid traces is a legitimate fresh start",
          R._SpendLedger(path, 3, live=True).prior_attempts == 0)

    (d / "cache").mkdir(parents=True, exist_ok=True)
    (d / "cache" / "helpfulness_cache.json").write_text(
        json.dumps({"stamp": {"instrument": "helpfulness", "backend": "live"}, "entries": {}}))
    check("a deleted ledger beside a live-stamped cache is refused",
          _raises_systemexit(R._SpendLedger, path, 3, True))
    check("...but a mock/reconstruction run is not blocked by it (no billable spend to lose)",
          R._SpendLedger(path, 3, live=False).prior_attempts == 0)

    shutil.rmtree(d / "cache")
    (d / "wire").mkdir(parents=True, exist_ok=True)
    (d / "wire" / "helpfulness.jsonl").write_text(
        json.dumps({"instrument": "helpfulness", "backend": "live", "attempt": 1}) + "\n")
    check("a deleted ledger beside a live wire log is refused",
          _raises_systemexit(R._SpendLedger, path, 3, True))
    (d / "wire" / "helpfulness.jsonl").write_text(
        json.dumps({"instrument": "helpfulness", "backend": "mock", "attempt": 1}) + "\n")
    check("a mock-only wire log is not mistaken for paid spend",
          R._SpendLedger(path, 3, live=True).prior_attempts == 0)

    shutil.rmtree(d.parent, ignore_errors=True)


def test_cached_ratings_are_counted_in_backend_provenance():
    print("\n[resumed cache hits are counted in run-level backend provenance]")

    def meta(fp, provider):
        return {"returned_model": "openai/gpt-5.6-sol", "response_id": "r", "system_fingerprint": fp,
                "finish_reason": "stop", "text": _GOOD, "transient_retries": 0,
                "served_provider": provider,
                "seed_sent": False,
                "usage": {"prompt_tokens": 10, "completion_tokens": 5, "reasoning_tokens": 1}}

    u = {"base": "s", "run_id": "r1", "condition": "conv", "replicate_id": "0",
         "problem_id": "p", "turn_index": 0, "dialogue": "d", "dialogue_sha256": "h"}

    class _C:
        def call(self, system, user, seed, budget=None, where=""):
            return {"resp": None, "transient_retries": 0, "seed_sent": False}

    stats = R._new_stats(["helpfulness"])
    # The cached rating and the new rating came from different providers.
    ck = R.cache_key("s", "r1", "conv", "0", "p", 0, 0, "h")
    cache = {ck: {"scores": {"overall": 4}, "dialogue_sha256": "h",
                  "meta": meta("fp_A", "OpenAI"),
                  "base": "s", "run_id": "r1", "condition": "conv", "replicate_id": "0",
                  "problem_id": "p", "turn_index": 0, "rep": 0}}

    real_extract, R._extract_meta = R._extract_meta, lambda _r: meta("fp_B", "Azure")
    try:
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            R._score_runs("helpfulness", R.RUBRICS["helpfulness"], {"r1": [u]},
                          {"r1": {"condition": "conv", "replicate_id": "0"}}, cache,
                          td / "cache" / "helpfulness_cache.json", {"instrument": "helpfulness"},
                          td / "w.jsonl", _C(), "live", 2, False, False, stats, 2048,
                          "openai/gpt-5.6-sol", None, [], "s", "fp_A", True)
    finally:
        R._extract_meta = real_extract

    check("the resumed run did reuse the earlier rating", stats["helpfulness"]["cache_hits"] == 1)
    check("cached and fresh ratings retain their providers",
          stats["helpfulness"]["served_providers"] == {"OpenAI": 1, "Azure": 1})
    fresh = R.cache_key("s", "r1", "conv", "0", "p", 0, 1, "h")
    check("the cached result includes the serving provider",
          cache[fresh]["meta"]["served_provider"] == "Azure")

    fps = R.fingerprint_summary(stats)
    check("run-level provenance reports both backends",
          fps["observed"] == {"fp_A": 1, "fp_B": 1})
    check("...and the run is marked as spanning multiple backends",
          fps["spans_multiple_backends"] is True)

    # Replay both entries entirely from cache.
    stats2 = R._new_stats(["helpfulness"])
    with tempfile.TemporaryDirectory() as td:
        R._score_runs("helpfulness", R.RUBRICS["helpfulness"], {"r1": [u]},
                      {"r1": {"condition": "conv", "replicate_id": "0"}}, dict(cache),
                      Path(td) / "cache" / "helpfulness_cache.json",
                      {"instrument": "helpfulness"}, Path(td) / "w.jsonl", None, "live", 2,
                      False, True, stats2, 2048, "openai/gpt-5.6-sol", None, [], "s", "fp_A", False)
    check("replaying cached ratings preserves both fingerprints",
          R.fingerprint_summary(stats2)["observed"] == {"fp_A": 1, "fp_B": 1})
    check("replaying cached ratings preserves both providers",
          stats2["helpfulness"]["served_providers"] == {"OpenAI": 1, "Azure": 1})


def test_spend_ledger_evidence():
    print("\n[spend ledger evidence]")
    import shutil
    d = REPO_ROOT / "results/judge_robustness/gpt-5.6-sol/_t_ev/sonnet"
    shutil.rmtree(d.parent, ignore_errors=True)
    (d / "cache").mkdir(parents=True)
    p = d / R.SPEND_LEDGER_FILE

    # exactly what the prescribed mock rehearsal leaves behind
    R._flush_cache(d / "cache" / "helpfulness_cache.json",
                   {"instrument": "helpfulness", "backend": "mock"}, {})
    left = sorted(x.name for x in (d / "cache").iterdir())
    check("the mock rehearsal really does leave a tmp.lock file in cache/",
          "tmp.lock.helpfulness_cache.json" in left)
    try:
        first_live_ok = R._SpendLedger(p, 7800, live=True).prior_attempts == 0
    except SystemExit:
        first_live_ok = False
    check("a mock rehearsal does not block the first live run",
          first_live_ok)

    (d / "cache" / "pedagogy_cache.json").write_text("{TRUNCA")
    check("an unreadable real per-rep cache is still treated as paid-spend evidence",
          _raises_systemexit(R._SpendLedger, p, 7800, True))
    (d / "cache" / "pedagogy_cache.json").unlink()

    (d / "wire").mkdir(parents=True, exist_ok=True)
    (d / "wire" / "helpfulness.jsonl").write_bytes(b"\xff\xfe\x00binary garbage")
    check("invalid wire-log encoding blocks scoring",
          _raises_systemexit(R._SpendLedger, p, 7800, True))
    shutil.rmtree(d.parent, ignore_errors=True)


def test_fingerprint_divergence_is_reported_without_spanning():
    print("\n[divergence from the frozen backend is reported even without spanning]")
    S = lambda fps: {"helpfulness": {"system_fingerprints": fps}}

    only_frozen = R.fingerprint_summary(S({"fp_A": 12}), "fp_A")
    check("a clean run spans nothing and diverges from nothing",
          only_frozen["spans_multiple_backends"] is False
          and only_frozen["observed_disagrees_with_frozen"] is False)

    all_cached_rotated = R.fingerprint_summary(S({"fp_B": 12}), "fp_A")
    check("a fully-cached run on a rotated backend still reports no spanning (correct)",
          all_cached_rotated["spans_multiple_backends"] is False)
    check("...but is flagged as diverging from the frozen backend",
          all_cached_rotated["observed_disagrees_with_frozen"] is True)

    mixed = R.fingerprint_summary(S({"fp_A": 6, "fp_B": 6}), "fp_A")
    check("a mixed run reports both spanning and divergence",
          mixed["spans_multiple_backends"] is True
          and mixed["observed_disagrees_with_frozen"] is True)

    no_fp = R.fingerprint_summary(S({"None": 12}), "fp_A")
    check("absent fingerprints are not mistaken for divergence",
          no_fp["observed_disagrees_with_frozen"] is False
          and no_fp["spans_multiple_backends"] is False)

    unfrozen = R.fingerprint_summary(S({"fp_B": 12}), None)
    check("with nothing frozen, divergence is undetectable rather than asserted",
          unfrozen["observed_disagrees_with_frozen"] is False)


def test_paid_ratings_survive_a_disorderly_crash():
    print("\n[paid ratings survive a disorderly crash, not just an orderly abort]")
    u = {"base": "s", "run_id": "r1", "condition": "conv", "replicate_id": "0",
         "problem_id": "p", "turn_index": 0, "dialogue": "d", "dialogue_sha256": "h"}
    ck = R.cache_key("s", "r1", "conv", "0", "p", 0, 0, "h")

    stats = R._new_stats(["helpfulness"])
    try:
        with tempfile.TemporaryDirectory() as td:
            R._score_runs("helpfulness", R.RUBRICS["helpfulness"], {"r1": [u]},
                          {"r1": {"condition": "conv", "replicate_id": "0"}},
                          {ck: {"scores": {"overall": 4}, "meta": "corrupted-not-a-dict"}},
                          Path(td) / "cache" / "helpfulness_cache.json",
                          {"instrument": "helpfulness"}, Path(td) / "w.jsonl", None, "live", 1,
                          False, False, stats, 2048, "openai/gpt-5.6-sol", None, [], "s", None, False)
        tolerated = (stats["helpfulness"]["cache_hits"] == 1
                     and stats["helpfulness"]["system_fingerprints"] == {"None": 1})
    except Exception:  # noqa: BLE001 - the defect under test raised AttributeError here
        tolerated = False
    check("a non-dict cached meta is tolerated",
          tolerated)

    with tempfile.TemporaryDirectory() as td:
        cache_path = Path(td) / "cache" / "helpfulness_cache.json"
        stamp = {"instrument": "helpfulness", "backend": "live"}
        paid = {ck: {"scores": {"overall": 4}, "meta": {"system_fingerprint": "fp_A"},
                     "dialogue_sha256": "h"}}
        boom = lambda *a, **k: (_ for _ in ()).throw(TypeError("disorderly"))
        real, R._score_runs = R._score_runs, boom
        try:
            R._score_instrument("helpfulness", R.RUBRICS["helpfulness"], [u],
                                {"base": "s", "runs_meta": []}, paid, cache_path, stamp,
                                Path(td) / "w.jsonl", None, "live", 1, False, False,
                                R._new_stats(["helpfulness"]), 2048)
            raised = None
        except TypeError as e:
            raised = e
        finally:
            R._score_runs = real
        check("the disorderly exception is re-raised, never swallowed", raised is not None)
        check("...and the already-paid rating was flushed to the cache",
              cache_path.is_file() and ck in json.loads(cache_path.read_text())["entries"])


def test_backend_fingerprint_drift_is_detected():
    print("\n[system_fingerprint is frozen at preflight and checked on every call]")

    def meta(fp):
        return {"returned_model": "openai/gpt-5.6-sol", "response_id": "r", "system_fingerprint": fp,
                "finish_reason": "stop", "text": _GOOD, "transient_retries": 0, "seed_sent": False,
                "usage": {"prompt_tokens": 10, "completion_tokens": 5, "reasoning_tokens": 1}}

    u = {"base": "s", "run_id": "r", "condition": "conv", "replicate_id": "0",
         "problem_id": "p", "turn_index": 0, "dialogue": "d", "dialogue_sha256": "h"}

    def score(fp, expected, allow=False):
        stats = R._new_stats(["helpfulness"])

        class _C:
            def call(self, system, user, seed, budget=None, where=""):
                return {"resp": None, "transient_retries": 0, "seed_sent": False}

        real_extract, R._extract_meta = R._extract_meta, lambda _r: meta(fp)
        try:
            with tempfile.TemporaryDirectory() as td:
                out = R._score_one_rep("helpfulness", R.RUBRICS["helpfulness"], u, 0, _C(),
                                       "live", False, stats, Path(td) / "w.jsonl", 2048,
                                       expected_model="openai/gpt-5.6-sol",
                                       expected_fingerprint=expected,
                                       allow_fingerprint_drift=allow)
            return out, stats
        finally:
            R._extract_meta = real_extract

    (scores, _), stats = score("fp_A", "fp_A")
    check("a matching fingerprint scores normally", scores is not None)
    check("every observed fingerprint is counted for disclosure",
          stats["helpfulness"]["system_fingerprints"] == {"fp_A": 1})

    check("a changed fingerprint under the same model ID aborts",
          _raises_systemexit(score, "fp_B", "fp_A"))

    (scores2, _), stats2 = score("fp_B", "fp_A", allow=True)
    check("--allow-fingerprint-drift continues deliberately", scores2 is not None)
    check("...and still records the divergent fingerprint",
          stats2["helpfulness"]["system_fingerprints"] == {"fp_B": 1})

    (scores3, _), _ = score(None, "fp_A")
    check("a response with no fingerprint does not abort (nothing to compare)",
          scores3 is not None)
    (scores4, _), _ = score("fp_B", None)
    check("no frozen fingerprint means drift is undetectable, not fatal", scores4 is not None)


def test_transport_retries_consume_the_spend_ceiling():
    print("\n[every HTTP request, including transport retries, consumes the ceiling]")
    R.time.sleep = lambda *_a, **_k: None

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

    # a cap of 3 must stop the transport loop after exactly 3 HTTP requests
    http["n"] = 0
    budget = R._Budget(max_http_attempts=3)
    outcome = "returned"
    try:
        _caller(_AlwaysTransient()).call("s", "u", None, budget=budget, where="[probe]")
    except SystemExit:
        outcome = "stopped-by-ceiling"
    except Exception:                      # noqa: BLE001 - retries exhausted, i.e. NO ceiling
        outcome = "transport-exhausted"
    check("the transport retry loop is stopped by the ceiling, not by exhausting retries",
          outcome == "stopped-by-ceiling")
    check("exactly the capped number of HTTP requests were issued", http["n"] == 3)
    check("the budget counted every HTTP attempt", budget.summary()["http_attempts_used"] == 3)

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
    u = {"base": "s", "run_id": "r", "condition": "conv", "replicate_id": "0",
         "problem_id": "p", "turn_index": 0, "dialogue": "d", "dialogue_sha256": "h"}
    caller = _caller(_SucceedsOnFifth())
    with tempfile.TemporaryDirectory() as td:
        for rep in range(3):
            R._score_one_rep("helpfulness", R.RUBRICS["helpfulness"], u, rep, caller, "live",
                             False, stats, Path(td) / "w.jsonl", 2048,
                             expected_model="openai/gpt-5.6-sol", budget=budget2)
    s = budget2.summary()
    check("3 ratings x 5 transport attempts charge 15, not 3", s["http_attempts_used"] == 15)
    check("HTTP attempts and responses are counted separately",
          s["responses_evaluated"] == 3 and s["accepted_ratings"] == 3)
    check("the summary surfaces the retry amplification for the operator",
          s["attempts_per_response"] == 5.0)
    check("the summary states what the ceiling actually counts",
          "transport retries" in s["ceiling_counts"])
    check("HTTP attempts issued == HTTP attempts charged", http["n"] == s["http_attempts_used"])

    b3 = R._Budget(max_http_attempts=10_000, warmup=5, min_accept_rate=0.5)
    for _ in range(100):
        for _ in range(5):
            b3.charge("[probe]")        # four retries + one success
        b3.record(True, "[probe]")
    check("a retry storm with healthy responses does not trip the quality breaker",
          b3.summary()["accept_rate"] == 1.0)


def test_sdk_internal_retries_are_disabled():
    print("\n[SDK retry configuration]")
    import openai

    captured = {}

    class _FakeOpenAI:
        def __init__(self, **kw):
            captured.update(kw)
            self.chat = type("C", (), {"completions": _FakeCompletions([])})()

    real, openai.OpenAI = openai.OpenAI, _FakeOpenAI
    _cfg = R.load_judge_cfg(CFG)
    key_env = R._provider_cfg(_cfg)["api_key_env"]
    old_key = os.environ.get(key_env)

    os.environ[key_env] = "offline-test-placeholder"
    try:
        caller = R._Caller(_cfg, seed_supported=False)
    finally:
        openai.OpenAI = real
        if old_key is None:
            os.environ.pop(key_env, None)
        else:
            os.environ[key_env] = old_key
    check("OpenAI client is constructed with max_retries=0",
          captured.get("max_retries") == 0)
    check("the caller records the SDK retry bound for the audit trail",
          caller.sdk_max_retries == 0)


def test_degraded_responses_are_not_valid_ratings():
    print("\n[degraded/unattributed responses are refused, not rated]")

    def _meta(model="openai/gpt-5.6-sol", finish="stop", usage=True, text=_GOOD):
        return {"returned_model": model, "response_id": "r", "system_fingerprint": None,
                "finish_reason": finish, "text": text, "transient_retries": 0,
                "seed_sent": False,
                "usage": ({"prompt_tokens": 10, "completion_tokens": 5, "reasoning_tokens": 1}
                          if usage else {"prompt_tokens": None, "completion_tokens": None,
                                         "reasoning_tokens": None})}

    check("truncated responses are rejected",
          R._degraded_reason(_meta(finish="length")) is not None)
    check("missing usage is rejected", R._degraded_reason(_meta(usage=False)) is not None)

    u = {"base": "sonnet", "run_id": "r", "condition": "conv", "replicate_id": "0",
         "problem_id": "p", "turn_index": 0, "dialogue": "d", "dialogue_sha256": "h"}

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
                return R._score_one_rep("helpfulness", R.RUBRICS["helpfulness"], u, 0, _C(),
                                        "live", False, stats, Path(td) / "w.jsonl", 2048,
                                        expected_model=expected), stats, calls["n"]
        finally:
            R._extract_meta = real_extract

    try:
        score(lambda: _meta(model=None, finish="length", usage=False))
        fatal = False
    except SystemExit:
        fatal = True
    check("a response with no returned-model identity aborts the batch", fatal)

    try:
        score(lambda: _meta(model="gpt-5.6-terra"))
        drift = False
    except SystemExit:
        drift = True
    check("a changed returned model still aborts the batch", drift)

    (scores, _meta_sum), stats, n_calls = score(lambda: _meta(finish="length"))
    check("a truncated but parseable reply is not accepted as a rating", scores is None)
    check("it is retried under the frozen <=3-attempt policy", n_calls == 3)
    check("degraded responses are counted for the completeness report",
          stats["helpfulness"]["degraded_responses"] == 3)

    (scores2, _), _stats2, _n = score(lambda: _meta(usage=False))
    check("a reply with no usage accounting is not accepted as a rating", scores2 is None)

    (scores3, _), _stats3, n3 = score(lambda: _meta())
    check("a clean, attributed, complete reply is accepted", scores3 is not None and n3 == 1)


def test_plan_identity_covers_condition_replicate_and_source_logs():
    print("\n[full unit identity + frozen source-log hashes are verified]")
    if not _raw_logs_present():
        skip("full unit identity + frozen source-log hashes are verified", RAW_LOG_NOTE)
        return
    import shutil
    loaded = R._load_sessions("results/confirmatory")
    units = R._planned_units(loaded)
    base_out = REPO_ROOT / "results/judge_robustness/gpt-5.6-sol/_t_ident/sonnet"
    if base_out.parent.exists():
        shutil.rmtree(base_out.parent)
    old = sys.argv
    sys.argv = ["x", "--manifest-only", "--source-results", "results/confirmatory",
                "--models", CFG, "--rubrics", "helpfulness,pedagogy", "--reps", "3",
                "--out", str(base_out)]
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

    check("an unchanged reconstruction validates against the frozen manifest", matches(units))
    check("the manifest records source_log_sha256 for every unit",
          all(json.loads(ln)["source_log_sha256"]
              for ln in (base_out / "input_manifest.jsonl").read_text().splitlines() if ln.strip()))

    relabelled = [dict(u) for u in units]
    relabelled[0]["condition"] = "ped" if relabelled[0]["condition"] == "conv" else "conv"
    check("a unit relabelled conv<->ped (same dialogue hash) aborts", not matches(relabelled))

    rep_moved = [dict(u) for u in units]
    rep_moved[0]["replicate_id"] = str(rep_moved[0]["replicate_id"]) + "-moved"
    check("a unit moved to a different replicate aborts", not matches(rep_moved))

    manifest_path = base_out / "input_manifest.jsonl"
    original = manifest_path.read_text()
    records = [json.loads(ln) for ln in original.splitlines() if ln.strip()]

    def rewrite(mutate):
        manifest_path.write_text(
            "\n".join(json.dumps(mutate(dict(r))) for r in records) + "\n")

    try:
        # every unit of ONE run claims a source log that no longer hashes to what is on disk
        target_run = records[0]["run_id"]
        rewrite(lambda r: {**r, "source_log_sha256": ("0" * 64
                                                      if r["run_id"] == target_run
                                                      else r["source_log_sha256"])})
        check("a source raw-log whose hash no longer matches the plan aborts", not matches(units))

        # a manifest that records no source hash at all cannot verify the frozen transcripts
        rewrite(lambda r: {k: v for k, v in r.items() if k != "source_log_sha256"})
        check("a manifest with no source_log_sha256 is refused", not matches(units))

        # a manifest belonging to a different base must not drive this base's paid batch
        rewrite(lambda r: {**r, "base": "gemini"})
        check("a manifest declaring another base is refused", not matches(units))
    finally:
        manifest_path.write_text(original)
    check("restoring the frozen manifest validates again", matches(units))
    shutil.rmtree(base_out.parent)


def test_concurrent_runs_for_one_base_are_refused():
    print("\n[per-base run lock refuses a second concurrent run]")
    if not _raw_logs_present():
        skip("per-base run lock refuses a second concurrent run", RAW_LOG_NOTE)
        return
    import shutil
    out = REPO_ROOT / "results/judge_robustness/gpt-5.6-sol/_t_lock/sonnet"
    if out.parent.exists():
        shutil.rmtree(out.parent)
    out.mkdir(parents=True)

    with R.run_lock(out):
        check("the lock file lives under the gitignored tmp.* namespace",
              (out / R.RUN_LOCK_NAME).is_file() and R.RUN_LOCK_NAME.startswith("tmp."))
        # Use a separate process to contend for the same file lock.
        probe = subprocess.run(
            [sys.executable, "-c",
             "import sys; sys.path.insert(0, %r)\n"
             "import analysis.run_cross_judge_audit as R\n"
             "from pathlib import Path\n"
             "try:\n"
             "    with R.run_lock(Path(%r)):\n"
             "        print('ACQUIRED')\n"
             "except SystemExit as e:\n"
             "    print('REFUSED')\n" % (str(REPO_ROOT), str(out))],
            capture_output=True, text=True)
        check("a concurrent run for the same base is refused, not queued",
              "REFUSED" in probe.stdout and "ACQUIRED" not in probe.stdout)

    after = subprocess.run(
        [sys.executable, "-c",
         "import sys; sys.path.insert(0, %r)\n"
         "import analysis.run_cross_judge_audit as R\n"
         "from pathlib import Path\n"
         "with R.run_lock(Path(%r)):\n"
         "    print('ACQUIRED')\n" % (str(REPO_ROOT), str(out))],
        capture_output=True, text=True)
    check("the lock is released when the run finishes", "ACQUIRED" in after.stdout)

    # a different base must not be blocked by this base's lock
    other = REPO_ROOT / "results/judge_robustness/gpt-5.6-sol/_t_lock/gpt"
    other.mkdir(parents=True)
    with R.run_lock(out):
        side = subprocess.run(
            [sys.executable, "-c",
             "import sys; sys.path.insert(0, %r)\n"
             "import analysis.run_cross_judge_audit as R\n"
             "from pathlib import Path\n"
             "with R.run_lock(Path(%r)):\n"
             "    print('ACQUIRED')\n" % (str(REPO_ROOT), str(other))],
            capture_output=True, text=True)
        check("a different base is not blocked by this base's lock", "ACQUIRED" in side.stdout)
    shutil.rmtree(out.parent)


def test_staging_never_survives_for_a_manifest_to_pin():
    print("\n[staging dirs: swept from any pid; both collectors skip tmp.* directories]")
    if not _raw_logs_present():
        skip("staging dirs: swept from any pid; both collectors skip tmp.* directories", RAW_LOG_NOTE)
        return
    import importlib.util
    import shutil
    real = REPO_ROOT / "results/judge_robustness/gpt-5.6-sol/_t_staging/sonnet"
    if real.parent.exists():
        shutil.rmtree(real.parent)
    real.mkdir(parents=True)

    # Simulate an abandoned staging directory from another process.
    orphan = real / f"{R.STAGING_PREFIX}999999"
    orphan.mkdir()
    for name in ("per_turn.csv", "provenance.json", "helpfulness_detail.json"):
        (orphan / name).write_text("{}")

    def collector_pins(module_path, name):
        spec = importlib.util.spec_from_file_location(name, REPO_ROOT / module_path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        fn = getattr(mod, "_acceptable", None) or getattr(mod, "acceptable")
        return [p for p in orphan.iterdir() if p.is_file() and fn(p)]

    check("the artifact builder skips files inside a staging directory",
          collector_pins("tools/build_submission_artifact.py", "_bsa_under_test") == [])
    check("the GPT wire manifest builder skips them too (collectors must agree)",
          collector_pins("tools/build_gpt_judge_manifest.py", "_bgjm_under_test") == [])

    removed = R.clear_staging(real)
    check("clear_staging removes a staging dir left by another pid",
          removed == [orphan.name] and not orphan.exists())
    check("clear_staging is idempotent and safe on a clean dir", R.clear_staging(real) == [])

    # a full mock run must leave no staging dir behind even though one existed at entry
    orphan.mkdir()
    (orphan / "per_turn.csv").write_text("{}")
    _run_mock(str(real))
    check("a scoring attempt sweeps pre-existing staging dirs and leaves none",
          not any(real.glob(f"{R.STAGING_PREFIX}*")))
    state = json.loads((real / R.RUN_STATE_FILE).read_text())
    check("run_state records the promoted set after the sweep", state["state"] == "complete")
    shutil.rmtree(real.parent)


def _load_script(module_path, name):
    """Load a standalone script (not a package module) by path."""
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / module_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


FIXTURE_PREFIXES = ("_t", "_test")


def _is_fixture_path(p) -> bool:
    """True if `p` lives inside one of THIS suite's scratch namespaces."""
    try:
        rel = p.relative_to(REPO_ROOT)
    except ValueError:
        return False
    return any(part.startswith(FIXTURE_PREFIXES) for part in rel.parts)


def _genuine_live_layer_present() -> bool:
    """Ignore test fixtures when selecting the appropriate packaging checks."""
    if (REPO_ROOT / "gpt-judge-wire-log-manifest.sha256").is_file():
        return True
    B = _load_script("tools/build_submission_artifact.py", "_live_probe")
    return any(not _is_fixture_path(p)
               for p in B.live_gpt_artifacts(REPO_ROOT / "results" / "judge_robustness"))


def check_prelive(name, cond_fn):
    """Run this check only when the repository has no live judge results."""
    if _genuine_live_layer_present():
        skip(name, "a genuine live second-judge layer is present on this checkout; this "
                   "assertion describes the pre-live state only. Exercise it on a fresh clone.")
        return
    check(name, cond_fn())


def test_mock_rehearsal_does_not_trip_the_live_gpt_artifact_gate():
    print("\n[packaging: mock rehearsal is not a live run; live provenance always is]")
    if not _raw_logs_present():
        skip("packaging: mock rehearsal is not a live run; live provenance always is", RAW_LOG_NOTE)
        return
    import shutil
    import tempfile
    B = _load_script("tools/build_submission_artifact.py", "_bsa_live_gate")
    V = _load_verifier()

    def both(jr):
        """Builder and verifier must classify every tree identically."""
        b, v = B.live_gpt_artifacts(jr), V.live_gpt_artifacts(jr)
        check(f"  builder and verifier agree ({len(b)} evidence file(s))",
              sorted(map(str, b)) == sorted(map(str, v)))
        return b

    def tree(build):
        """Build a fixture in a throwaway dir -- never in the packaged results tree."""
        d = Path(tempfile.mkdtemp()) / "jr"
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
                json.dumps({"instrument": inst, "backend": backend}) + "\n")
            (b / f"{inst}_detail.json").write_text(
                json.dumps({"instrument": inst, "backend": backend, "stamp": st}))
        (b / "per_turn.csv").write_text("run_id,overall\nconf-s0-01,4.5\n")
        (b / "run_state.json").write_text(json.dumps(
            {"state": "complete", "complete": True, "cache_stamps": stamps}))
        return b

    # ---- the prescribed mock rehearsal must package cleanly ------------------------------
    d = tree(lambda d: scoring_attempt(d, "mock"))
    left = sorted(p.name for p in (d / "gpt-5.6-sol/sonnet/cache").iterdir())
    check("the mock rehearsal really does leave a tmp.lock file in cache/ (hazard is live)",
          "tmp.lock.helpfulness_cache.json" in left)
    check("a mock rehearsal is not live evidence",
          both(d) == [])

    # ---- a real pre-live base (plan + input manifest + protected hashes) -----------------
    def prelive(d):
        b = d / "gpt-5.6-sol" / "sonnet"
        b.mkdir(parents=True)
        for n in ("plan.json", "input_manifest.jsonl", "protected-primary.sha256"):
            (b / n).write_text("{}" if n.endswith(".json") else "x\n")
    check("a pre-live base (plan/manifest/hashes only) is not evidence", both(tree(prelive)) == [])

    def prelive_dsstore(d):
        prelive(d)
        (d / "gpt-5.6-sol" / "sonnet" / ".DS_Store").write_bytes(b"\x00\x01Finder")
    check("the package excludes Finder metadata", both(tree(prelive_dsstore)) == [])

    # ---- every live-provenance shape must be caught -------------------------------------
    def live_case(name, build, expect):
        d = tree(build)
        found = both(d)
        check(f"{name} -> {expect} evidence file(s)", len(found) == expect)

    live_case("a fully LIVE scoring attempt", lambda d: scoring_attempt(d, "live"), 8)

    def oco(d):                      # reconstructed FROM paid caches; caches are gitignored
        b = d / "gpt-5.6-sol" / "sonnet"
        b.mkdir(parents=True)
        (b / "helpfulness_detail.json").write_text(json.dumps(
            {"backend": "offline-cache-only", "score_source": "released per-rep cache"}))
    live_case("an --offline-cache-only detail file ALONE", oco, 1)

    for value in ("live", "offline-cache-only", "cache", "something-new"):
        for carrier, write in (("detail .json", lambda b, v: (b / "helpfulness_detail.json")
                                .write_text(json.dumps({"backend": v}))),
                               ("wire .jsonl", lambda b, v: (b / "wire" / "helpfulness.jsonl")
                                .write_text(json.dumps({"backend": v}) + "\n"))):
            def build(d, v=value, w=write):
                b = d / "gpt-5.6-sol" / "sonnet"
                (b / "wire").mkdir(parents=True)
                w(b, v)
            found = both(tree(build))
            check(f"backend={value!r} in a {carrier} is PAID evidence (only 'mock' is not)",
                  len(found) == 1)
    for carrier, write in (("detail .json", lambda b: (b / "helpfulness_detail.json")
                            .write_text(json.dumps({"backend": "mock"}))),
                           ("wire .jsonl", lambda b: (b / "wire" / "helpfulness.jsonl")
                            .write_text(json.dumps({"backend": "mock"}) + "\n"))):
        def build(d, w=write):
            b = d / "gpt-5.6-sol" / "sonnet"
            (b / "wire").mkdir(parents=True)
            w(b)
        check(f"backend='mock' in a {carrier} is NOT evidence", both(tree(build)) == [])

    def live_preflight(d):           # the FIRST paid call of the whole audit
        pf = d / "gpt-5.6-sol" / "preflight"
        (pf / "wire").mkdir(parents=True)
        (pf / "wire" / "preflight_helpfulness.jsonl").write_text(json.dumps(
            {"instrument": "helpfulness", "parsed_ok": True, "seed_sent": None,
             "transient_retries": 0, "requested_model": "openai/gpt-5.6-sol",
             "returned_model": "gpt-5.6-sol-2026-01-01"}) + "\n")
        (pf / "resolved_config.json").write_text(json.dumps({"backend": "live"}))
        (pf / "preflight.json").write_text(json.dumps({"resolved": {"backend": "live"}}))
    live_case("a LIVE preflight (wire + resolved_config + preflight.json)", live_preflight, 3)

    def orphan_preflight_wire(d):    # a preflight that died before writing resolved_config
        pf = d / "gpt-5.6-sol" / "preflight"
        (pf / "wire").mkdir(parents=True)
        (pf / "wire" / "preflight_helpfulness.jsonl").write_text(json.dumps(
            {"instrument": "helpfulness", "requested_model": "openai/gpt-5.6-sol"}) + "\n")
    live_case("a preflight wire log with NO backend marker anywhere", orphan_preflight_wire, 1)

    def aborted_live_over_mock(d):
        """Model an interrupted live preflight after a mock run."""
        pf = d / "gpt-5.6-sol" / "preflight"
        (pf / "wire").mkdir(parents=True)
        (pf / "preflight.json").write_text(json.dumps({"resolved": {"backend": "mock"}}))
        (pf / "resolved_config.json").write_text(json.dumps(
            {"backend": "mock", "returned_model": "mock-gpt-5.6-sol"}))
        for i in ("helpfulness", "pedagogy"):
            (pf / "wire" / f"preflight_{i}.jsonl").write_text(json.dumps(
                {"instrument": i, "parsed_ok": True, "requested_model": "openai/gpt-5.6-sol",
                 "returned_model": "gpt-5.6-sol-2026-01-01"}) + "\n")
    d = tree(aborted_live_over_mock)
    check("an aborted live preflight over a stale mock one is evidence "
          "(paid wire records; mock siblings must not vouch)", len(both(d)) == 4)

    def derived(d):                  # paid scores with none of the three old file classes
        b = d / "gpt-5.6-sol" / "sonnet"
        b.mkdir(parents=True)
        (b / "per_turn.csv").write_text("run_id,overall\nconf-s0-01,4.5\n")
        (b / "provenance.json").write_text(json.dumps({"backend": "live"}))
    live_case("paid DERIVED outputs only (per_turn.csv + provenance.json)", derived, 2)

    for label, blob in (("a missing backend field", {"stamp": {}}),
                        ("an unrecognized backend", {"stamp": {"backend": "something-new"}}),
                        ("a stamp that is a string, not an object", {"stamp": "live"}),
                        ("a top-level JSON list", [1, 2]),
                        ("JSON null", None),
                        ("an empty object", {})):
        def build(d, blob=blob):
            b = d / "gpt-5.6-sol" / "sonnet"
            b.mkdir(parents=True)
            (b / "helpfulness_detail.json").write_text(json.dumps(blob))
        d = tree(build)
        try:
            found, raised = both(d), None
        except Exception as e:  # noqa: BLE001
            found, raised = [], type(e).__name__
        check(f"{label} fails CLOSED without raising",
              raised is None and len(found) == 1)

    def torn(d):
        b = d / "gpt-5.6-sol" / "sonnet" / "wire"
        b.mkdir(parents=True)
        (b / "helpfulness.jsonl").write_bytes(b'{"backend": "mock"}\n{"backend": "mo')
    live_case("a wire log with a TRUNCATED tail", torn, 1)

    def binary(d):
        b = d / "gpt-5.6-sol" / "sonnet" / "wire"
        b.mkdir(parents=True)
        (b / "helpfulness.jsonl").write_bytes(b"\xff\xfe\x00binary garbage")
    live_case("a binary-corrupted wire log", binary, 1)

    def mock_plus_unreadable(d):
        b = scoring_attempt(d, "mock")
        (b / "cache" / "pedagogy_cache.json").write_bytes(b"\xff\xfe\x00truncated")
    d = tree(mock_plus_unreadable)
    check("a mock directory containing one unreadable file fails closed "
          "(unreadable is UNKNOWN, not 'no backend')", len(both(d)) > 0)

    # ---- transient and unpackageable files are never evidence ---------------------------
    def staged(d):
        b = scoring_attempt(d, "live").parent / "gpt"
        (b / f"{R.STAGING_PREFIX}999999").mkdir(parents=True)
        (b / f"{R.STAGING_PREFIX}999999" / "helpfulness_detail.json").write_text(
            json.dumps({"backend": "live"}))
    d = tree(staged)
    check("an unpromoted tmp.* staging dir is never evidence (it is never packaged)",
          not any(R.STAGING_PREFIX in str(p) for p in both(d)))

    def symlinked(d):
        b = d / "gpt-5.6-sol" / "sonnet" / "cache"
        b.mkdir(parents=True)
        real = d.parent / "elsewhere.json"     # OUTSIDE the scanned tree, or it counts itself
        real.write_text(json.dumps({"stamp": {"backend": "live"}}))
        os.symlink(real, b / "helpfulness_cache.json")
    d = tree(symlinked)
    check("a symlink is not evidence -- acceptable() would never package it", both(d) == [])

    # ---- a tree outside the repo must not raise (extracted artifact, fixture) ------------
    d = tree(lambda d: scoring_attempt(d, "live"))
    try:
        B.live_gpt_artifacts(d), V.live_gpt_artifacts(d)
        raised = None
    except Exception as e:  # noqa: BLE001
        raised = type(e).__name__
    check(f"a tree outside the repo root does not raise", raised is None)

    real = REPO_ROOT / "results/judge_robustness/gpt-5.6-sol/_t_livegate"
    manifest = REPO_ROOT / "gpt-judge-wire-log-manifest.sha256"
    check_prelive("precondition: no wire manifest exists (pre-live checkout)",
                  lambda: not manifest.is_file())
    try:
        shutil.rmtree(real, ignore_errors=True)
        (real / "sonnet").mkdir(parents=True)
        (real / "sonnet" / "helpfulness_detail.json").write_text(
            json.dumps({"backend": "live"}))
        try:
            B.collect_payload()
            refused = ""
        except SystemExit as e:
            refused = str(e)
        check_prelive("collect_payload refuses to package a live artifact with no manifest",
                      lambda: "live GPT judge artifact" in refused)
        failures, summary = V.gpt_judge_layer()
        check("gpt_judge_layer reports the same unmanifested state",
              any("unmanifested" in f or "MISSING" in f for f in failures))

        shutil.rmtree(real, ignore_errors=True)
        (real / "sonnet" / "wire").mkdir(parents=True)
        R._flush_cache(real / "sonnet" / "cache" / "helpfulness_cache.json",
                       {"instrument": "helpfulness", "backend": "mock"}, {"u1": {}})
        (real / "sonnet" / "helpfulness_detail.json").write_text(
            json.dumps({"backend": "mock"}))
        try:
            B.collect_payload()
            refused = ""
        except SystemExit as e:
            refused = str(e)
        check("collect_payload packages a mock rehearsal (the prescribed pre-pay workflow)",
              "live GPT judge artifact" not in refused)
        failures, summary = V.gpt_judge_layer()
        check_prelive("gpt_judge_layer still reports the pre-live state for a mock rehearsal",
                      lambda: not failures)

        shutil.rmtree(real, ignore_errors=True)
        pf_out = real / "preflight"
        old_argv = sys.argv
        sys.argv = ["x", "--preflight", "--judge-backend", "mock", "--models", CFG,
                    "--out", str(pf_out)]
        try:
            R.main()
            pf_rc = 0
        except SystemExit as e:
            pf_rc = e.code
        finally:
            sys.argv = old_argv

        check("precondition: the real mock preflight ran", pf_rc in (0, None))
        if pf_rc not in (0, None):
            skip("the mock-preflight evidence checks",
                 "the mock preflight did not run, so its outputs do not exist to be read")
        else:

            check("precondition: a mock preflight writes no wire log at all",
                  not (pf_out / "wire").exists() or not any((pf_out / "wire").iterdir()))

            check("a real mock preflight is not live evidence",
                  B.live_gpt_artifacts(real) == [])
            # ...and flipping only the recorded backend to live makes the same tree evidence.
            rc = json.loads((pf_out / "resolved_config.json").read_text())
            rc["backend"] = "live"
            (pf_out / "resolved_config.json").write_text(json.dumps(rc))
            check("the same tree with backend='live' in resolved_config.json is evidence",
                  len(B.live_gpt_artifacts(real)) > 0)
    finally:
        shutil.rmtree(real, ignore_errors=True)
    check("no fixture residue survives in the packaged results tree", not real.exists())


def _load_verifier():
    """artifact/verify_artifact.py is a standalone script, not a package module."""
    return _load_script("artifact/verify_artifact.py", "_verify_artifact_under_test")


def test_artifact_verifier_requires_promoted_outputs():
    print("\n[artifact verification requires a current complete promoted set per base]")
    if not _raw_logs_present():
        skip("artifact verification requires a current complete promoted set per base", RAW_LOG_NOTE)
        return
    import shutil
    V = _load_verifier()
    root = REPO_ROOT / "results/judge_robustness/gpt-5.6-sol/_t_verify"
    if root.exists():
        shutil.rmtree(root)
    base_dir = root / "sonnet"
    (base_dir / "cache").mkdir(parents=True)

    stamps = {i: {"instrument": i, "backend": "live", "returned_model": "openai/gpt-5.6-sol",
                  "seed_policy": "unseeded", "reps": 3} for i in ("helpfulness", "pedagogy")}

    def lay_down(state="complete", complete=True, detail_stamps=None, cache_stamps=None,
                 recorded=None, completeness=True):
        _write = lambda p, o: p.write_text(json.dumps(o))          # noqa: E731
        _write(base_dir / R.RUN_STATE_FILE,
               {"state": state, "complete": complete,
                "promoted_outputs": list(R.final_output_names(["helpfulness", "pedagogy"])),
                "cache_stamps": recorded if recorded is not None else stamps})
        for i in ("helpfulness", "pedagogy"):
            _write(base_dir / f"{i}_detail.json",
                   {"stamp": (detail_stamps or stamps)[i], "runs": []})
            _write(base_dir / "cache" / f"{i}_cache.json",
                   {"stamp": (cache_stamps or stamps)[i], "entries": {}})
        _write(base_dir / "completeness.json", {"complete": completeness})
        for extra in R.final_output_names(["helpfulness", "pedagogy"]):
            q = base_dir / extra
            if not q.exists():
                q.write_text("{}" if extra.endswith(".json") else "col\n")

    lay_down()
    check("a current complete promoted base verifies clean",
          V.gpt_base_promotion_failures(base_dir, "sonnet") == [])

    (base_dir / R.RUN_STATE_FILE).unlink()
    check("a base with no run_state.json fails verification",
          V.gpt_base_promotion_failures(base_dir, "sonnet") != [])

    lay_down(state="incomplete", complete=False)
    check("a base invalidated by a later incomplete attempt fails verification",
          V.gpt_base_promotion_failures(base_dir, "sonnet") != [])

    lay_down(state="scoring", complete=False)
    check("a base packaged mid-attempt fails verification",
          V.gpt_base_promotion_failures(base_dir, "sonnet") != [])

    drifted = {**stamps, "pedagogy": {**stamps["pedagogy"], "returned_model": "gpt-5.6-OTHER"}}
    lay_down(detail_stamps=drifted)
    check("a detail file whose stamp differs from the promoted run fails verification",
          V.gpt_base_promotion_failures(base_dir, "sonnet") != [])

    lay_down(cache_stamps=drifted)
    check("a packaged cache re-scored after promotion fails verification",
          V.gpt_base_promotion_failures(base_dir, "sonnet") != [])

    lay_down(recorded={"helpfulness": stamps["helpfulness"]})
    check("a promoted set missing a rubric's recorded stamp fails verification",
          V.gpt_base_promotion_failures(base_dir, "sonnet") != [])

    lay_down(completeness=False)
    check("completeness.json reporting complete=false fails verification",
          V.gpt_base_promotion_failures(base_dir, "sonnet") != [])

    mock_stamps = {i: {**stamps[i], "backend": "mock"} for i in stamps}
    lay_down(recorded=mock_stamps, detail_stamps=mock_stamps, cache_stamps=mock_stamps)
    got = V.gpt_base_promotion_failures(base_dir, "sonnet")
    check("an all-mock complete promoted base fails verification",
          any("not 'live'" in f for f in got))
    for label, bad in (("no backend at all", {i: {k: v for k, v in stamps[i].items()
                                                  if k != "backend"} for i in stamps}),
                       ("a non-dict stamp", {i: "live" for i in stamps})):
        lay_down(recorded=bad, detail_stamps=None, cache_stamps=None)
        try:
            failed = V.gpt_base_promotion_failures(base_dir, "sonnet") != []
        except Exception:  # noqa: BLE001
            failed = False
        check(f"a promoted stamp with {label} fails verification without raising", failed)

    padded = {i: {**stamps[i], "backend": " LIVE "} for i in stamps}
    lay_down(recorded=padded, detail_stamps=padded, cache_stamps=padded)
    check("a padded ' live ' backend passes promotion exactly as it passes the wire check",
          not any("not 'live'" in f
                  for f in V.gpt_base_promotion_failures(base_dir, "sonnet")))

    lay_down()
    check("restoring a consistent promoted set verifies clean again",
          V.gpt_base_promotion_failures(base_dir, "sonnet") == [])

    check("the verifier's required set equals the runner's own promoted set",
          set(V.REQUIRED_BASE_OUTPUTS) == set(R.final_output_names(["helpfulness", "pedagogy"])))
    for victim in V.REQUIRED_BASE_OUTPUTS:
        lay_down()
        (base_dir / victim).unlink()
        check(f"deleting {victim} fails verification",
              V.gpt_base_promotion_failures(base_dir, "sonnet") != [])

    lay_down()
    state = json.loads((base_dir / R.RUN_STATE_FILE).read_text())
    state["promoted_outputs"] = [n for n in state["promoted_outputs"]
                                 if n != "judge_inference.json"]
    (base_dir / R.RUN_STATE_FILE).write_text(json.dumps(state))
    check("a run_state whose promoted_outputs disagrees with the required set fails",
          V.gpt_base_promotion_failures(base_dir, "sonnet") != [])

    lay_down()
    state = json.loads((base_dir / R.RUN_STATE_FILE).read_text())
    del state["promoted_outputs"]
    (base_dir / R.RUN_STATE_FILE).write_text(json.dumps(state))
    check("a run_state with no promoted_outputs list at all fails",
          V.gpt_base_promotion_failures(base_dir, "sonnet") != [])
    shutil.rmtree(root)


def test_mock_layer_cannot_be_certified_post_live():
    print("\n[post-live: a mock layer cannot be certified, at any link of the chain]")
    if not _raw_logs_present():
        skip("post-live: a mock layer cannot be certified, at any link of the chain", RAW_LOG_NOTE)
        return
    import shutil
    import tempfile
    B = _load_script("tools/build_submission_artifact.py", "_bsa_chain")
    M = _load_script("tools/build_gpt_judge_manifest.py", "_bgjm_chain")
    V = _load_verifier()

    fixture = REPO_ROOT / "results/judge_robustness/gpt-5.6-sol/_t_chain"
    td = Path(tempfile.mkdtemp())
    try:
        # a mock scoring attempt, as the rehearsal leaves it
        base = fixture / "sonnet"
        (base / "wire").mkdir(parents=True)
        (base / "wire" / "helpfulness.jsonl").write_text(
            json.dumps({"instrument": "helpfulness", "backend": "mock"}) + "\n")
        (base / "helpfulness_detail.json").write_text(
            json.dumps({"backend": "mock", "score_source": "MOCK synthetic -- DO NOT REPORT"}))

        try:
            M.build(td / "manifest.sha256")
            refusal = ""
        except SystemExit as e:
            refusal = str(e)
        check("build_gpt_judge_manifest refuses while mock output exists",
              "_t_chain/sonnet" in refusal)

        check("...and no manifest file was left behind", not (td / "manifest.sha256").exists())


        (base / "helpfulness_detail.json").write_text(json.dumps({"backend": "live"}))
        (base / "wire" / "helpfulness.jsonl").write_bytes(
            b'{"backend": "mo\n{"instrument": "helpfulness", "backend": "mock"}\n')
        try:
            M.build(td / "manifest.sha256")
            refusal = ""
        except SystemExit as e:
            refusal = str(e)
        check("a malformed line cannot hide mock ratings", "_t_chain/sonnet" in refusal)
        (base / "wire" / "helpfulness.jsonl").write_text(
            json.dumps({"instrument": "helpfulness", "backend": "mock"}) + "\n")

        stamps = {i: {"instrument": i, "backend": "mock"} for i in ("helpfulness", "pedagogy")}
        (base / "run_state.json").write_text(json.dumps(
            {"state": "complete", "complete": True,
             "promoted_outputs": list(R.final_output_names(["helpfulness", "pedagogy"])),
             "cache_stamps": stamps}))
        for name in R.final_output_names(["helpfulness", "pedagogy"]):
            p = base / name
            if not p.exists():
                p.write_text(json.dumps({"complete": True}) if name.endswith(".json")
                             else "col\n")
        check("an all-mock complete base fails the promotion check",
              any("not 'live'" in f for f in V.gpt_base_promotion_failures(base, "sonnet")))

        check("a mock-only wire log fails the live-request check",
              V.gpt_wire_live_failures(base, "sonnet") != [])
        (base / "wire" / "helpfulness.jsonl").write_text(
            json.dumps({"instrument": "helpfulness", "backend": "live"}) + "\n")
        check("a wire log recording a live request passes it",
              V.gpt_wire_live_failures(base, "sonnet") == [])
        (base / "wire" / "helpfulness.jsonl").write_bytes(b"\xff\xfe\x00garbage")
        check("an unreadable wire log fails it (never passes silently)",
              V.gpt_wire_live_failures(base, "sonnet") != [])

        pinned = [base / "helpfulness_detail.json", base / "run_state.json"]
        lines = [f"{V.sha256(p)}  {p.relative_to(REPO_ROOT).as_posix()}" for p in pinned]
        (td / "cov.sha256").write_text("\n".join(lines) + "\n")
        cov = V.gpt_manifest_coverage_failures(td / "cov.sha256", fixture)
        check("files present but not pinned by the manifest fail coverage",
              any("unmanifested" in f for f in cov))
        all_files = sorted(p for p in fixture.rglob("*") if p.is_file())
        (td / "cov2.sha256").write_text("\n".join(
            f"{V.sha256(p)}  {p.relative_to(REPO_ROOT).as_posix()}" for p in all_files) + "\n")
        check("a manifest pinning every file passes coverage",
              V.gpt_manifest_coverage_failures(td / "cov2.sha256", fixture) == [])


        good = (td / "cov2.sha256").read_text()
        (fixture / "sonnet" / "tmp.leftover.json").write_text("{}")
        (td / "cov3.sha256").write_text(
            good + "0" * 64
            + f"  {(fixture / 'sonnet' / 'tmp.leftover.json').relative_to(REPO_ROOT).as_posix()}\n")
        check("a manifest entry pinning a transient file fails coverage",
              any("transient/excluded" in f
                  for f in V.gpt_manifest_coverage_failures(td / "cov3.sha256", fixture)))
        (fixture / "sonnet" / "tmp.leftover.json").unlink()
        (td / "cov4.sha256").write_text(
            good + "0" * 64 + "  results/judge_robustness/../LICENSE\n")
        check("a manifest entry with a '..' segment fails coverage",
              any("'..'" in f
                  for f in V.gpt_manifest_coverage_failures(td / "cov4.sha256", fixture)))
        first = good.splitlines()[0]
        (td / "cov5.sha256").write_text(good + first + "\n")
        check("a duplicate manifest line fails coverage (dicts are last-wins; shasum -c "
              "fails the same manifest)",
              any("duplicate" in f
                  for f in V.gpt_manifest_coverage_failures(td / "cov5.sha256", fixture)))


        clean = Path(tempfile.mkdtemp()) / "jr"
        (clean / "gpt-5.6-sol" / "sonnet").mkdir(parents=True)
        (clean / "gpt-5.6-sol" / "sonnet" / "helpfulness_detail.json").write_text(
            json.dumps({"backend": "live"}))
        check("a clean live tree has no mock contamination",
              V.gpt_mock_contamination_failures(clean) == [])
        stray = clean / "gpt-5.6-sol" / "_leftover" / "helpfulness_detail.json"
        stray.parent.mkdir(parents=True)
        stray.write_text(json.dumps({"backend": "mock"}))
        check("a mock file outside the three bases is contamination",
              any("backend='mock'" in f for f in V.gpt_mock_contamination_failures(clean)))
        shutil.rmtree(clean.parent, ignore_errors=True)

        check("a current, complete manifest licenses packaging",
              B.verify_wire_manifest(td / "cov2.sha256", all_files) == [])
        (base / "run_state.json").write_text(json.dumps({"state": "complete",
                                                         "complete": True, "edited": True}))
        stale = B.verify_wire_manifest(td / "cov2.sha256", all_files)
        check("a hash gone stale after the manifest was built refuses packaging",
              any("does not match" in s for s in stale))
        (base / "unpinned_late_file.json").write_text(json.dumps({"backend": "live"}))
        stale = B.verify_wire_manifest(td / "cov2.sha256",
                                       sorted(p for p in fixture.rglob("*") if p.is_file()))
        check("a payload file the manifest omits refuses packaging",
              any("not pinned" in s for s in stale))
        (base / "unpinned_late_file.json").unlink()

        (td / "cov6.sha256").write_text(good + "0" * 64 + "  LICENSE\n")
        check("the builder rejects a manifest entry outside results/judge_robustness",
              any("outside results/judge_robustness" in s
                  for s in B.verify_wire_manifest(td / "cov6.sha256", all_files)))
        first = good.splitlines()[0]
        (td / "cov7.sha256").write_text(good + first + "\n")
        check("the builder rejects duplicate manifest lines",
              any("duplicate" in s
                  for s in B.verify_wire_manifest(td / "cov7.sha256", all_files)))
    finally:
        shutil.rmtree(fixture, ignore_errors=True)
        shutil.rmtree(td, ignore_errors=True)
    check("no chain-test residue survives in the packaged results tree", not fixture.exists())

    real_manifest = REPO_ROOT / "gpt-judge-wire-log-manifest.sha256"
    # Preserve the original manifest while testing a stale replacement.
    _preexisting = real_manifest.read_bytes() if real_manifest.is_file() else None
    if _preexisting is not None:
        print("      (a real wire manifest exists; it will be restored after this test)")
    stray_dir = REPO_ROOT / "results/judge_robustness/gpt-5.6-sol/_t_chain_contam"
    try:
        pinned = REPO_ROOT / "results/judge_robustness/gpt-5.6-sol/sonnet/plan.json"
        real_manifest.write_text("0" * 64 + f"  {pinned.relative_to(REPO_ROOT).as_posix()}\n")
        try:
            B.collect_payload()
            refusal = ""
        except SystemExit as e:
            refusal = str(e)
        check("collect_payload itself refuses on a stale/incomplete manifest "
              "(presence no longer licenses packaging)",
              "stale or incomplete" in refusal)


        stray_dir.mkdir(parents=True)
        (stray_dir / "helpfulness_detail.json").write_text(json.dumps({"backend": "mock"}))
        failures, _ = V.gpt_judge_layer()
        check("gpt_judge_layer (post-live) surfaces mock contamination through its call site",
              any("backend='mock'" in f for f in failures))
        check("gpt_judge_layer (post-live) surfaces manifest coverage through its call site",
              any("unmanifested" in f for f in failures))
    finally:
        shutil.rmtree(stray_dir, ignore_errors=True)
        if _preexisting is None:
            real_manifest.unlink(missing_ok=True)
        else:
            real_manifest.write_bytes(_preexisting)
    check("the test's temporary manifest no longer stands",
          (real_manifest.read_bytes() == _preexisting) if _preexisting is not None
          else not real_manifest.is_file())

    check("no contamination fixture survives in the packaged results tree",
          not stray_dir.exists())

    td2 = Path(tempfile.mkdtemp())
    try:
        M.build(td2 / "manifest.sha256")
        check("after the sweep, a pre-live manifest builds cleanly",
              (td2 / "manifest.sha256").is_file())
    except SystemExit as e:
        check(f"after the sweep, a pre-live manifest builds cleanly (refused: {e})", False)
    finally:
        shutil.rmtree(td2, ignore_errors=True)


def test_packaged_docs_do_not_dangle():
    print("\n[packaging: no packaged doc cites a top-level doc the archive omits]")
    B = _load_script("tools/build_submission_artifact.py", "_bsa_dangle")
    top = set(B.TOP_LEVEL) | set(getattr(B, "OPTIONAL_TOP_LEVEL", ()))

    check("the OpenRouter transport amendment is packaged",
          "cross-judge-amendment-openrouter-2026-07-20.md" in top)

    # Every *-amendment-*.md at the repo root that a packaged doc references must be packaged.
    root_amendments = {p.name for p in Path(REPO_ROOT).glob("*amendment*.md")}
    cited_by_packaged = set()
    for name in sorted(top):
        p = Path(REPO_ROOT) / name
        if not p.is_file() or p.suffix != ".md":
            continue
        text = p.read_text()
        for other in root_amendments:
            if other != name and other in text:
                cited_by_packaged.add((name, other))
    dangling = sorted((src, tgt) for src, tgt in cited_by_packaged if tgt not in top)
    check(f"no packaged doc cites an omitted amendment (found {dangling})", not dangling)

    # And the supplement travels wholesale, so its cross-references count too.
    disc = Path(REPO_ROOT) / "supplement/second-judge-transport-disclosure.md"
    if disc.is_file():
        cited = {a for a in root_amendments if a in disc.read_text()}
        check(f"the transport disclosure's cited amendments are all packaged ({sorted(cited - top)})",
              not (cited - top))


def test_required_artifact_inventory_is_satisfiable():
    print("\n[packaging: every required-inventory entry is actually packaged]")
    if not _raw_logs_present():
        skip("packaging: every required-inventory entry is actually packaged", RAW_LOG_NOTE)
        return
    B = _load_script("tools/build_submission_artifact.py", "_req_inv_builder")
    V = _load_verifier()
    BUILD_TIME_ONLY = {"ARTIFACT-MANIFEST.sha256"}
    payload = {p.relative_to(REPO_ROOT).as_posix() for p in B.collect_payload()}
    required = [r for r in V.REQUIRED_ARTIFACT_PATHS if r not in BUILD_TIME_ONLY]
    if V.live_judge_pass_present(REPO_ROOT):
        required += list(V.REQUIRED_AFTER_LIVE_JUDGE_PASS)
    else:
        skip("post-live required surfaces are packaged",
             "no paid second-judge layer on this checkout; they cannot exist yet")
    missing = [r for r in required if r not in payload]
    check(f"every required artifact path is in the builder's payload (checked {len(required)}, "
          f"missing {len(missing)}: {missing[:5]})", not missing)
    check("the inventory requires the amendment governing the shipped ratings",
          "cross-judge-amendment-openrouter-2026-07-20.md" in V.REQUIRED_ARTIFACT_PATHS)
    check("the inventory requires the deviation record its documents cite",
          "decisions-log.md" in V.REQUIRED_ARTIFACT_PATHS)

    import tempfile
    with tempfile.TemporaryDirectory() as td:
        scratch = Path(td)
        for rel in V.REQUIRED_ARTIFACT_PATHS:
            f = scratch / rel
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text("x")
        old_root = V.ROOT
        try:
            V.ROOT = scratch
            check("presence check passes when every required file is present",
                  V.missing_required_failures() == [])
            (scratch / "cross-judge-amendment-openrouter-2026-07-20.md").unlink()
            fails = V.missing_required_failures()
            check("presence check fails when the governing amendment is omitted",
                  len(fails) == 1 and "openrouter-2026-07-20" in fails[0])
        finally:
            V.ROOT = old_root


def test_namespace_refusal_and_protected_hashes():
    print("\n[namespace refusal + protected-primary hash preservation]")
    for canonical in ("results/confirmatory", "results/confirmatory_gpt",
                      "results/ablation", "results/condition_adjusted_sensitivity",
                      "results/anything_else"):
        try:
            R._enforce_namespace(REPO_ROOT / canonical)
            refused = False
        except SystemExit:
            refused = True
        check(f"refuses to write under {canonical}", refused)
    try:
        R._enforce_namespace(REPO_ROOT / "results/judge_robustness/gpt-5.6-sol/x")
        allowed = True
    except SystemExit:
        allowed = False
    check("allows results/judge_robustness/...", allowed)

    with tempfile.TemporaryDirectory() as td:
        hp = Path(td) / "protected.sha256"
        R.write_protected_hashes(hp)
        check("fresh protected hashes verify clean", R.verify_protected_hashes(hp) == [])
        # tamper one line -> detected
        lines = hp.read_text().splitlines()
        lines[0] = "0" * 64 + "  " + lines[0].split(None, 1)[1]
        hp.write_text("\n".join(lines) + "\n")
        check("a changed protected file is detected", R.verify_protected_hashes(hp) != [])


def main():
    test_config_contract()
    test_frozen_prompts_are_imported_verbatim()
    test_prompt_blindness_and_state_tracker_exclusion()
    test_unit_counts_and_key_alignment()
    test_transport_request_shape()
    test_provider_pin_reaches_the_request_and_the_contract()
    test_stamp_records_the_configured_provider()
    test_served_provider_attestation_covers_every_rating()
    test_openrouter_error_shapes_are_classified_correctly()
    test_returned_model_and_usage_logging()
    test_transport_retry_and_fatal()
    test_parse_retry_limit()
    test_cache_key_and_stamp_invalidation()
    test_pipeline_completeness_and_reuse()
    test_offline_cache_only_mock_cannot_be_promoted()
    test_offline_cache_only_tripwire_on_released_cache()
    test_freeze_and_plan_guards()
    test_live_preflight_is_gated_on_the_frozen_tree()
    test_preflight_response_validation()
    test_provider_call_budget_and_circuit_breaker()
    test_spend_ceiling_is_cumulative_across_invocations()
    test_mock_rehearsal_spend_never_consumes_the_paid_allowance()
    test_spend_ledger_fails_closed_when_untrustworthy()
    test_cached_ratings_are_counted_in_backend_provenance()
    test_spend_ledger_evidence()
    test_fingerprint_divergence_is_reported_without_spanning()
    test_paid_ratings_survive_a_disorderly_crash()
    test_backend_fingerprint_drift_is_detected()
    test_transport_retries_consume_the_spend_ceiling()
    test_sdk_internal_retries_are_disabled()
    test_degraded_responses_are_not_valid_ratings()
    test_plan_identity_covers_condition_replicate_and_source_logs()
    test_concurrent_runs_for_one_base_are_refused()
    test_plan_freeze_binding()
    test_reconstruction_stamp_cross_validation()
    test_incomplete_rerun_cannot_leave_stale_results_publishable()
    test_staging_never_survives_for_a_manifest_to_pin()
    test_mock_rehearsal_does_not_trip_the_live_gpt_artifact_gate()
    test_artifact_verifier_requires_promoted_outputs()
    test_mock_layer_cannot_be_certified_post_live()
    test_packaged_docs_do_not_dangle()
    test_required_artifact_inventory_is_satisfiable()
    test_namespace_refusal_and_protected_hashes()
    print(f"\n{_passed} passed, {_failed} failed, {_skipped} skipped")
    raise SystemExit(1 if _failed else 0)


if __name__ == "__main__":
    main()
