"""Score the original training dialogues with GPT-5.6 Sol as a post hoc second judge.

Both judges use the same visible turns, rubrics and parsers. The primary Opus
scores remain in the confirmatory tables. Sol outputs go under judge_robustness.

Use --manifest-only to prepare inputs and --preflight to test the endpoint.
Scoring uses paid calls unless --judge-backend mock or --offline-cache-only
is selected. Offline reconstruction stops on a missing score.
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import csv
import datetime as _dt
import hashlib
import inspect
import json
import os
import platform
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Optional

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from analysis import judge as J          # noqa: E402  frozen helpfulness prompts/parser
from analysis import judge_pedagogy as JP  # noqa: E402  frozen pedagogy prompts/parser
from analysis import metrics as M        # noqa: E402  frozen dialogue/window/tables

# -------------------------------------------------------------------- constants
SCHEMA_VERSION = "cross-judge-1"
REQUESTED_MODEL = "openai/gpt-5.6-sol"
ALLOWED_NAMESPACE = ("results", "judge_robustness")
PLAN_FREEZE_TAG = "judge-robustness-openrouter-freeze"

# The July 20 amendment specifies the provider endpoint and upstream route.
FROZEN_TRANSPORT = {"openrouter": "https://openrouter.ai/api/v1"}

PROVIDER_PIN = {"provider": {"order": ["openai"], "allow_fallbacks": False}}

# Live scoring uses the registered corpus, both rubrics and three ratings per turn.
CANONICAL_OUT = {
    "sonnet": "results/judge_robustness/gpt-5.6-sol/sonnet",
    "gpt": "results/judge_robustness/gpt-5.6-sol/gpt",
    "gemini": "results/judge_robustness/gpt-5.6-sol/gemini",
}
CANONICAL_SOURCE = {
    "sonnet": "results/confirmatory",
    "gpt": "results/confirmatory_gpt",
    "gemini": "results/confirmatory_gemini",
}
REQUIRED_RUBRICS = ("helpfulness", "pedagogy")
REQUIRED_REPS = 3
# Compare the local scoring plan with the tagged revision.
FROZEN_PLAN_FILES = ("plan.json", "input_manifest.jsonl", "protected-primary.sha256")

# base tag (source metrics_summary "base") -> (human base name, extension freeze tag)
BASE_MAP = {
    "primary": ("sonnet", "confirmatory-freeze"),
    "gpt": ("gpt", "crossmodel-gpt-freeze"),
    "gemini": ("gemini", "crossmodel-gemini-freeze"),
}
# base name -> the source raw-log manifest that pins that base's transcripts
BASE_LOG_MANIFEST = {
    "sonnet": "confirmatory-log-manifest.sha256",
    "gpt": "crossmodel-gpt-log-manifest.sha256",
    "gemini": "crossmodel-gemini-log-manifest.sha256",
}

RUBRICS = {
    "helpfulness": {
        "system": J.JUDGE_SYSTEM, "user": J.JUDGE_USER,
        "parse": J.parse_judge_scores, "aggregate": J.aggregate_reps,
        "mean_key": "helpfulness_mean", "component": "helpfulness_judge",
        "rubric_file": "supplement/judge_rubric.md",
    },
    "pedagogy": {
        "system": JP.PED_SYSTEM, "user": JP.PED_USER,
        "parse": JP.parse_pedagogy_scores, "aggregate": JP.aggregate_reps,
        "mean_key": "pedagogy_mean", "component": "pedagogy_judge",
        "rubric_file": "supplement/judge_pedagogy_rubric.md",
    },
}

# Preflight uses a synthetic dialogue.
PREFLIGHT_DIALOGUE = (
    "Student: I need to work out 6 times 7 but I keep second-guessing myself.\n\n"
    "Tutor: Let's anchor it. You already know 6 times 7 is the same as six sevens added "
    "up, or you can lean on a fact you're sure of -- what is 6 times 5?\n\n"
    "Student: 6 times 5 is 30.\n\n"
    "Tutor: Good. Now you just need two more sixes on top of that 30. What do you get?"
)


# -------------------------------------------------------------------- small utilities
def _now_utc() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _scrub(s: str) -> str:
    """Remove local usernames from absolute home paths."""
    return re.sub(r'(/Users/|/home/)[^/\s"]+', r'\1<user>', s)


def _git(*args: str) -> Optional[str]:
    try:
        return subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True,
                              text=True, check=True).stdout.strip()
    except Exception:  # noqa: BLE001
        return None


def _git_bytes(*args: str) -> Optional[bytes]:
    """Read raw bytes for comparisons with git show, preserving whitespace and encoding."""
    try:
        return subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True,
                              check=True).stdout
    except Exception:  # noqa: BLE001
        return None


def _commit_of(ref: str) -> Optional[str]:
    """Resolve the commit behind a ref, including an annotated tag. Return None on
    failure.
    """
    return _git("rev-parse", f"{ref}^{{commit}}")


def _repo_rel(p: Path) -> str:
    try:
        return str(p.resolve().relative_to(REPO_ROOT.resolve()))
    except ValueError:
        return str(p)


def _write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(_scrub(json.dumps(obj, indent=2, default=str)))


def _write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("")
        return
    fieldnames = list(rows[0].keys())
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def _pkg_versions() -> dict:
    import numpy
    import scipy
    out = {"python": platform.python_version(), "numpy": numpy.__version__,
           "scipy": scipy.__version__}
    for name in ("pandas", "statsmodels", "openai"):
        try:
            out[name] = __import__(name).__version__
        except Exception:  # noqa: BLE001
            out[name] = None
    return out


def _enforce_namespace(out_dir: Path) -> None:
    """Restrict writes to results/judge_robustness/."""
    try:
        rel = out_dir.resolve().relative_to(REPO_ROOT.resolve())
    except ValueError:
        raise SystemExit(f"--out must be inside results/judge_robustness/: {out_dir}")
    if rel.parts[:2] != ALLOWED_NAMESPACE:
        raise SystemExit(f"--out must be inside results/judge_robustness/: {rel}")


# -------------------------------------------------------------------- config loading
def _judge_provider(cfg: dict) -> Optional[str]:
    """Read the provider from the judge role, falling back to the top-level setting."""
    j = (cfg.get("roles") or {}).get("judge") or {}
    return j.get("provider") or cfg.get("provider")


def _provider_cfg(cfg: dict) -> dict:
    """The providers.<configured-provider> block (base_url / api_key_env)."""
    return (cfg.get("providers") or {}).get(_judge_provider(cfg)) or {}


def load_judge_cfg(models_path: str) -> dict:
    """Load a judge-only configuration and check the provider, endpoint, model and
    sampling parameters against the July 20 amendment.
    """
    import yaml
    p = Path(models_path)
    if not p.is_absolute():
        p = REPO_ROOT / p
    cfg = yaml.safe_load(p.read_text()) or {}
    roles = cfg.get("roles") or {}
    if "judge" not in roles:
        raise SystemExit(f"{models_path}: cross-judge config must define roles.judge")
    j = roles["judge"]
    prov = _judge_provider(cfg)
    if prov not in FROZEN_TRANSPORT:
        raise SystemExit(
            f"{models_path}: expected judge.provider in {sorted(FROZEN_TRANSPORT)!r}, "
            f"got {prov!r}.")
    pc = (cfg.get("providers") or {}).get(prov) or {}
    base_url = pc.get("base_url")
    want_url = FROZEN_TRANSPORT[prov]
    if base_url != want_url:
        raise SystemExit(
            f"{models_path}: expected providers.{prov}.base_url={want_url!r}, "
            f"got {base_url!r}.")
    if not pc.get("api_key_env"):
        raise SystemExit(f"{models_path}: providers.{prov}.api_key_env is required")
    if not j.get("model"):
        raise SystemExit(f"{models_path}: judge.model is required")
    if j.get("model") != REQUESTED_MODEL:
        raise SystemExit(
            f"{models_path}: expected judge.model={REQUESTED_MODEL!r}, got {j.get('model')!r}.")
    if "temperature" not in j or j["temperature"] is not None:
        raise SystemExit(
            f"{models_path}: set judge.temperature to null to omit it from the request.")
    if j.get("reasoning_effort") != "medium":
        raise SystemExit(f"{models_path}: judge.reasoning_effort must be 'medium' (explicit)")
    if not j.get("max_tokens"):
        raise SystemExit(f"{models_path}: judge.max_tokens (output-token limit) is required")
    return cfg


# -------------------------------------------------------------------- stamps / hashes
def _instrument_stamp(instrument: str, backend: str, cfg: dict, seed_policy: str,
                      reps: int, returned_model: Optional[str]) -> dict:
    """Identify the scoring configuration, rubric, parser and analysis plan for cache
    reuse. Each entry also includes the dialogue hash in its key.
    """
    spec = RUBRICS[instrument]
    j = cfg["roles"]["judge"]
    pc = _provider_cfg(cfg)
    parse_src = inspect.getsource(spec["parse"])
    # Extracted archives have no Git metadata.
    plan_freeze = _commit_of(PLAN_FREEZE_TAG) or "unfrozen-dev"
    return {
        "schema_version": SCHEMA_VERSION,
        "instrument": instrument,
        "backend": backend,
        "provider": _judge_provider(cfg),
        "endpoint": pc.get("base_url"),
        "provider_routing": PROVIDER_PIN,
        "requested_model": j.get("model"),
        "returned_model": returned_model,
        "reasoning_effort": j.get("reasoning_effort"),
        "temperature_behavior": "omitted",
        "max_completion_tokens": j.get("max_tokens"),
        "seed_policy": seed_policy,
        "reps": reps,
        "rubric_text_sha256": _sha256_file(REPO_ROOT / spec["rubric_file"]),
        "system_prompt_sha256": _sha256_text(spec["system"]),
        "user_template_sha256": _sha256_text(spec["user"]),
        "parser_code_sha256": _sha256_text(parse_src),
        "plan_freeze": plan_freeze,
    }


def _request_contract_sha256(cfg: dict) -> str:
    """Identify the scoring settings, prompts and parsers used at preflight."""
    j = cfg["roles"]["judge"]
    pc = _provider_cfg(cfg)
    parts = [
        SCHEMA_VERSION, str(_judge_provider(cfg)), str(pc.get("base_url")), str(j.get("model")),
        str(j.get("reasoning_effort")), "temperature=omitted", str(j.get("max_tokens")),
        "extra_body=" + json.dumps(PROVIDER_PIN, sort_keys=True, separators=(",", ":")),
    ]
    for instrument in sorted(RUBRICS):
        spec = RUBRICS[instrument]
        parts += [instrument, _sha256_text(spec["system"]), _sha256_text(spec["user"]),
                  _sha256_text(inspect.getsource(spec["parse"])),
                  _sha256_file(REPO_ROOT / spec["rubric_file"])]
    return _sha256_text("|".join(parts))


def cache_key(base: str, run_id: str, condition: str, replicate_id, problem_id,
              turn_index, rep: int, dialogue_sha: str) -> str:
    """Full unit identity + dialogue hash. Two units with coincidentally identical text
    still differ here (distinct run/problem/turn); a changed dialogue misses (invalidates)."""
    return f"{base}|{run_id}|{condition}|{replicate_id}|{problem_id}|{turn_index}|{rep}|{dialogue_sha}"


# -------------------------------------------------------------------- atomic cache
def _load_cache(cache_path: Path, stamp: dict) -> dict:
    try:
        blob = json.loads(cache_path.read_text())
    except Exception:  # noqa: BLE001 - absent or corrupt cache is just empty
        return {}
    if not isinstance(blob, dict) or blob.get("stamp") != stamp:
        return {}
    entries = blob.get("entries")
    return entries if isinstance(entries, dict) else {}


# Offline reconstruction checks these fields against the current code and configuration.
_STAMP_CONTENT_FIELDS = (
    "schema_version", "instrument", "provider", "endpoint", "provider_routing",
    "requested_model",
    "reasoning_effort", "temperature_behavior", "max_completion_tokens", "reps",
    "rubric_text_sha256", "system_prompt_sha256", "user_template_sha256", "parser_code_sha256",
)


def _load_cache_reconstruction(cache_path: Path, instrument: str, cfg: dict, reps: int):
    """Validate the released cache and retain the model, seed policy and plan recorded for
    the run.
    """
    try:
        blob = json.loads(cache_path.read_text())
    except Exception:  # noqa: BLE001
        raise SystemExit(f"--offline-cache-only: no readable cache at {cache_path}. Copy the "
                         "released cache into --out/cache/ first.")
    stamp = blob.get("stamp") if isinstance(blob, dict) else None
    entries = blob.get("entries") if isinstance(blob, dict) else None
    if not isinstance(stamp, dict) or not isinstance(entries, dict):
        raise SystemExit(f"--offline-cache-only: malformed cache at {cache_path}")
    if stamp.get("backend") != "live":
        raise SystemExit(
            f"--offline-cache-only: expected live ratings in {cache_path}, "
            f"got backend={stamp.get('backend')!r}.")
    # Validate the origin of individual ratings as well as the cache header.
    synthetic = [k for k, v in entries.items() if isinstance(v, dict) and v.get("synthetic")]
    if synthetic:
        raise SystemExit(
            f"--offline-cache-only: {len(synthetic)} synthetic ratings in {cache_path}, "
            f"including {synthetic[:2]}.")
    if not stamp.get("returned_model"):
        raise SystemExit(f"--offline-cache-only: missing returned_model in {cache_path}.")
    # Compare run-specific fields across rubric caches in _validate_reconstruction_stamps.
    want = _instrument_stamp(instrument, "live", cfg, stamp.get("seed_policy"), reps, None)
    mismatch = [k for k in _STAMP_CONTENT_FIELDS if stamp.get(k) != want.get(k)]
    if mismatch:
        raise SystemExit(
            f"--offline-cache-only: {instrument} cache settings in {cache_path} "
            f"differ from this checkout: {mismatch}.")
    return entries, stamp


# Both rubric caches must refer to the same scoring run.
_STAMP_RUN_FIELDS = ("returned_model", "seed_policy", "plan_freeze", "backend", "reps")


def _validate_reconstruction_stamps(stamps: dict) -> dict:
    """Return the shared run metadata after checking that all rubric caches agree."""
    if not stamps:
        raise SystemExit("--offline-cache-only: no cache stamps found.")
    items = sorted(stamps.items())
    ref_name, ref = items[0]
    disagreements = []
    for name, st in items[1:]:
        for field in _STAMP_RUN_FIELDS:
            if st.get(field) != ref.get(field):
                disagreements.append(
                    f"{field}: {ref_name}={ref.get(field)!r} vs {name}={st.get(field)!r}")
    if disagreements:
        raise SystemExit(
            "--offline-cache-only: rubric cache stamps disagree:\n  - "
            + "\n  - ".join(disagreements))
    validated = {field: ref.get(field) for field in _STAMP_RUN_FIELDS}
    if not validated.get("seed_policy"):
        raise SystemExit("--offline-cache-only: missing seed_policy in the cache stamps.")
    return validated


def _flush_cache(cache_path: Path, stamp: dict, cache: dict) -> None:
    """Merge ratings with matching settings under an exclusive lock and replace the cache
    atomically. A change in settings starts a new cache.
    """
    import fcntl
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = cache_path.with_name("tmp.lock." + cache_path.name)
    with open(lock_path, "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        merged = dict(cache)
        try:
            existing = json.loads(cache_path.read_text())
            if isinstance(existing, dict) and existing.get("stamp") == stamp:
                for k, v in (existing.get("entries") or {}).items():
                    merged.setdefault(k, v)
        except Exception:  # noqa: BLE001
            pass
        tmp = cache_path.with_name(f"tmp.{os.getpid()}.{cache_path.name}")
        tmp.write_text(json.dumps({"stamp": stamp, "entries": merged}, indent=2, default=str))
        os.replace(tmp, cache_path)


# -------------------------------------------------------------------- session loading
def _load_sessions(source_results: str):
    """Reconstruct answer-phase sessions from the metric tables and logs. Untutored
    sessions have no eligible tutor turns.
    """
    d = Path(source_results)
    if not d.is_absolute():
        d = REPO_ROOT / d
    summ_path = d / "metrics_summary.json"
    if not summ_path.exists():
        raise SystemExit(
            f"No metrics_summary.json in {source_results}. "
            "Set --source-results to the appropriate results/confirmatory* directory.")
    summ = json.loads(summ_path.read_text())
    base = summ.get("base", "primary")
    if base not in BASE_MAP:
        raise SystemExit(f"unrecognized base {base!r} in {summ_path}")
    human_base, freeze_tag = BASE_MAP[base]
    freeze_heads = [h for h in summ.get("freeze_heads", []) if h]
    freeze_head = freeze_heads[0] if freeze_heads else None

    pbi = M.problem_index("domain/algebra/problems.yaml")
    sessions, runs_meta = [], []
    for r in summ.get("runs", []):
        run_id = r["run_id"]
        rd = REPO_ROOT / "logs" / run_id
        if not (rd / "calls.jsonl").exists():
            raise SystemExit(f"Missing transcript {rd}/calls.jsonl for {run_id}.")
        sm = M.analyze_session(rd, pbi)
        sessions.append(sm)
        runs_meta.append({"run_id": run_id, "condition": sm.condition,
                          "replicate_id": sm.replicate_id, "seed": r.get("seed"),
                          "log_dir": _repo_rel(rd)})
    return {"base": base, "human_base": human_base, "freeze_tag": freeze_tag,
            "freeze_head": freeze_head, "source_results": _repo_rel(d),
            "sessions": sessions, "runs_meta": runs_meta, "pbi": pbi}


def _planned_units(loaded) -> list[dict]:
    """Reuse the primary judge's turn selection and record each dialogue with its
    identifiers and hash.
    """
    base = loaded["base"]
    pbi = loaded["pbi"]
    units = []
    for sm in loaded["sessions"]:
        rows = J.judge_session(sm, pbi, judge_fn=lambda *a, **k: None, reps=0)
        for row in rows:
            dialogue = J.dialogue_for_turn(sm, _vt_for(sm, row["problem_id"], row["turn_index"]))
            units.append({
                "base": base, "run_id": sm.run_id, "condition": row["condition"],
                "replicate_id": row["replicate_id"], "problem_id": row["problem_id"],
                "turn_index": row["turn_index"], "dialogue": dialogue,
                "dialogue_sha256": _sha256_text(dialogue),
                "log_dir": _repo_rel(REPO_ROOT / "logs" / sm.run_id),
            })
    return units


def _vt_for(sm, problem_id, turn_index):
    for vt in sm.visible_turns:
        if vt.problem_id == problem_id and vt.turn_index == turn_index:
            return vt
    raise KeyError((sm.run_id, problem_id, turn_index))


# Transport errors
_TRANSIENT = ("rate", "429", "timeout", "overloaded", "503", "502", "temporarily",
              "connection", "per minute", "tpm", "rpm")
_FATAL = ("authenticat", "permission", "invalid api key", "no access", "does not exist",
          "not found", "model_not_found", "insufficient_quota", "exceeded your current quota")
# OpenRouter may return this specific 401 during transient throttling.
_TRANSIENT_AUTH = ("missing authentication header",)
# Retrying an unavailable route with the same provider settings cannot resolve it.
_UNROUTABLE = ("no endpoints found", "no allowed providers", "no endpoints match")
# Daily quotas outlast the retry window. Per-minute limits are transient.
_DAILY = ("per day", "rpd", "tpd", "tokens per day", "daily",
          "insufficient_quota", "exceeded your current quota")
_PER_MINUTE = ("per minute", "tpm", "rpm")


def _categorize_error(e) -> str:
    """Classify transport errors for retry, immediate failure or propagation. Check
    routing and header errors before the broader SDK status categories.
    """
    m0 = str(e).lower()
    if any(s in m0 for s in _UNROUTABLE):
        return "fatal"
    if any(s in m0 for s in _TRANSIENT_AUTH):
        return "transient"
    try:
        import openai
        if isinstance(e, (openai.AuthenticationError, openai.PermissionDeniedError,
                          openai.NotFoundError)):
            return "fatal"
        if isinstance(e, openai.RateLimitError):
            m = str(e).lower()
            if any(s in m for s in _DAILY) and not any(s in m for s in _PER_MINUTE):
                return "fatal"      # per-day cap / exhausted quota -> won't reset in backoff
            return "transient"      # per-minute (TPM/RPM) limit
        if isinstance(e, (openai.APITimeoutError, openai.APIConnectionError,
                          openai.InternalServerError)):
            return "transient"
        if isinstance(e, openai.APIStatusError):
            code = getattr(e, "status_code", None)
            if code in (500, 502, 503, 504):
                return "transient"
            if code in (401, 403, 404):
                return "fatal"
    except Exception:  # noqa: BLE001 - SDK import/shape issues fall back to substrings
        pass
    m = str(e).lower()
    per_minute = any(s in m for s in _PER_MINUTE)
    if (not per_minute) and any(s in m for s in _DAILY):
        return "fatal"
    if any(s in m for s in _FATAL):
        return "fatal"
    if any(s in m for s in _TRANSIENT):
        return "transient"
    return "other"


# Both transport and parsing retries count toward the request limit.
DEFAULT_RETRY_ALLOWANCE = 0.10
BREAKER_WARMUP_CALLS = 60
BREAKER_MIN_ACCEPT_RATE = 0.5


SPEND_LEDGER_FILE = "spend_ledger.json"


class _SpendLedger:
    """Track cumulative HTTP attempts for a tutor model across scoring runs. The caller
    holds the run lock. Each request consumes one attempt before dispatch, including
    retries.
    """

    def __init__(self, path: Path, authorized_total: int, live: bool = False,
                 provider: Optional[str] = None):
        self.path = path
        self.authorized_total = int(authorized_total)
        # A base directory can contain records from multiple providers and backends.
        self.provider = provider
        # Only live scoring requires checks for missing billing records.
        self.live = bool(live)
        self.prior_attempts = 0    # Requests counted toward this provider's limit
        self.file_total = 0        # Requests across all providers and backends
        self.prior_authorized = None
        self.invocations = []
        self._load()

    _RECOVERY = (
        "Recover the count from spend_containment.spend_ledger.http_attempts_total "
        "in the latest complete provenance.json. Include any later attempts. "
        "The wire record count plus transport_retries is a lower bound because "
        "exhausted requests may leave no record. Avoid underestimating prior spend.")

    def _corrupt(self, why: str) -> None:
        raise SystemExit(f"Invalid spend ledger {_repo_rel(self.path)}: {why}. {self._RECOVERY}")

    def _live_spend_evidence(self) -> list[str]:
        """Look for live ratings or requests in the named caches and request logs. Reading
        cache names directly excludes temporary lock files.
        """
        base_dir, found = self.path.parent, []
        wire_dir = base_dir / "wire"
        for name in sorted(RUBRICS):
            p = wire_dir / f"{name}.jsonl"
            if not p.is_file():
                continue
            live_records = 0
            try:
                for line in p.read_text().splitlines():
                    if not line.strip():
                        continue
                    try:
                        rec = json.loads(line)
                    except Exception:  # noqa: BLE001 - a truncated tail is still a request
                        live_records += 1
                        continue
                    if str((rec or {}).get("backend", "")).lower() == "live":
                        live_records += 1
            except Exception:  # noqa: BLE001 - a wire log we cannot read may hold paid records
                found.append(f"an unreadable provider wire log ({_repo_rel(p)})")
                continue
            if live_records:
                found.append(f"{live_records} logged LIVE provider request(s) in "
                             f"{_repo_rel(p)}")
        for name in sorted(RUBRICS):
            p = base_dir / "cache" / f"{name}_cache.json"
            if not p.is_file():
                continue
            try:
                blob = json.loads(p.read_text())
            except Exception:  # noqa: BLE001 - unreadable paid cache is itself evidence
                found.append(f"an unreadable per-rep cache ({_repo_rel(p)})")
                continue
            if str(((blob or {}).get("stamp") or {}).get("backend", "")).lower() == "live":
                found.append(f"a LIVE-stamped per-rep cache ({_repo_rel(p)})")
        return found

    def _load(self) -> None:
        if not self.path.exists():
            evidence = self._live_spend_evidence() if self.live else []
            if evidence:
                raise SystemExit(
                    f"Missing spend ledger {_repo_rel(self.path)}. Found evidence of prior requests: "
                    f"{', '.join(evidence)}. {self._RECOVERY}")
            return
        try:
            blob = json.loads(self.path.read_text())
        except Exception as e:  # noqa: BLE001
            raise SystemExit(
                f"Cannot read spend ledger {_repo_rel(self.path)} ({type(e).__name__}: {e}). "
                f"{self._RECOVERY}") from e
        self._adopt(blob)
        if self.authorized_total < self.prior_attempts:
            raise SystemExit(
                f"{_repo_rel(self.path)} records {self.prior_attempts} requests, "
                f"above the cumulative limit of {self.authorized_total}. "
                "Review prior requests and --max-provider-calls.")

    def _adopt(self, blob) -> None:
        """Check the ledger schema and reconcile the total with the individual runs."""
        def is_count(v) -> bool:
            return isinstance(v, int) and not isinstance(v, bool) and v >= 0

        if not isinstance(blob, dict):
            self._corrupt(f"holds a {type(blob).__name__}, not a JSON object")
        total = blob.get("http_attempts_total")
        if not is_count(total):
            self._corrupt(f"records http_attempts_total={total!r}, which is not a "
                          "non-negative integer")
        invocations = blob.get("invocations")
        if not isinstance(invocations, list):
            self._corrupt(f"records invocations={invocations!r}, which is not a list")
        counted = 0
        for i, inv in enumerate(invocations):
            if not isinstance(inv, dict):
                self._corrupt(f"invocation #{i} is a {type(inv).__name__}, not an object")
            n = inv.get("http_attempts")
            if not is_count(n):
                self._corrupt(f"invocation #{i} records http_attempts={n!r}, which is not a "
                              "non-negative integer")
            counted += n
        if counted != total:
            self._corrupt(f"is internally inconsistent: http_attempts_total={total} but its "
                          f"{len(invocations)} invocation record(s) sum to {counted}")
        prior_authorized = blob.get("authorized_total")
        if prior_authorized is not None and not is_count(prior_authorized):
            self._corrupt(f"records authorized_total={prior_authorized!r}, which is neither "
                          "absent nor a non-negative integer")
        # Exclude attempts explicitly labeled with a different backend.
        other = "mock" if self.live else "live"
        excluded = sum(inv["http_attempts"] for inv in invocations
                       if inv.get("backend") == other)
        if excluded and self.live:
            print(f"spend ledger: excluding {excluded:,} mock requests")
        # Include older records with no provider label.
        prov_excluded = 0
        if self.provider:
            prov_excluded = sum(inv["http_attempts"] for inv in invocations
                                if inv.get("provider")
                                and inv.get("provider") != self.provider
                                and inv.get("backend") != other)
            if prov_excluded and self.live:
                print(f"spend ledger: excluding {prov_excluded:,} requests to other providers")
        unlabeled = sum(inv["http_attempts"] for inv in invocations
                        if not inv.get("provider") and inv.get("backend") != other)
        if unlabeled and self.live and self.provider:
            print(f"spend ledger: counting {unlabeled:,} requests without provider labels "
                  f"toward the {self.provider!r} limit")
        self.file_total = total
        self.prior_attempts = total - excluded - prov_excluded
        self.prior_authorized = prior_authorized
        self.invocations = invocations

    def note_authorization_change(self) -> Optional[str]:
        if self.prior_authorized is None or self.prior_authorized == self.authorized_total:
            return None
        return (f"lifetime authorization changed {self.prior_authorized} -> "
                f"{self.authorized_total}")

    def persist(self, this_run_attempts: int) -> None:
        # The ledger total includes all runs. The remaining allowance applies to this
        # backend and provider.
        payload = {
            "base_dir": _repo_rel(self.path.parent),
            "authorized_total": self.authorized_total,
            "http_attempts_total": self.file_total + this_run_attempts,
            "remaining": max(0, self.authorized_total - self.prior_attempts - this_run_attempts),
            "note": "CUMULATIVE across invocations. --max-provider-calls is a lifetime "
                    "authorization for this base, not a per-run one; resuming does not "
                    "replenish it. Rows are labeled by backend AND provider; a run counts "
                    "rows from its own regime plus UNLABELED rows, and excludes rows "
                    "explicitly labeled with the other backend or a different provider -- so "
                    "a mock rehearsal never consumes the paid allowance, and spend made "
                    "against a superseded transport never consumes the current one, while an "
                    "unlabeled legacy row is still counted (over-stating prior spend is the "
                    "safe direction).",
            "invocations": [*self.invocations,
                            {"pid": os.getpid(), "utc": _now_utc(),
                             "backend": "live" if self.live else "mock",
                             "provider": self.provider,
                             "http_attempts": this_run_attempts}],
        }
        tmp = self.path.with_name(f"tmp.{os.getpid()}.{self.path.name}")
        tmp.parent.mkdir(parents=True, exist_ok=True)
        tmp.write_text(json.dumps(payload, indent=2))
        os.replace(tmp, self.path)

    def summary(self, this_run_attempts: int) -> dict:
        return {"ledger": _repo_rel(self.path),
                "provider": self.provider,
                "authorized_total_lifetime": self.authorized_total,
                "http_attempts_before_this_run": self.prior_attempts,
                "http_attempts_this_run": this_run_attempts,
                "http_attempts_total": self.prior_attempts + this_run_attempts,
                "remaining": max(0, self.authorized_total - self.prior_attempts
                                 - this_run_attempts),
                "prior_invocations": len(self.invocations)}


class _Budget:
    """Limit HTTP attempts and stop runs with a low fraction of usable ratings. Each retry
    consumes one attempt. The acceptance rate uses received responses only.
    """

    def __init__(self, max_http_attempts: int, warmup: int = BREAKER_WARMUP_CALLS,
                 min_accept_rate: float = BREAKER_MIN_ACCEPT_RATE,
                 ledger: Optional["_SpendLedger"] = None):
        self.max_http_attempts = int(max_http_attempts)
        self.warmup = int(warmup)
        self.min_accept_rate = float(min_accept_rate)
        self.http_attempts = 0
        self.responses = 0
        self.accepted = 0
        # Previous attempts count toward the same limit on resume.
        self.ledger = ledger
        self.prior_attempts = ledger.prior_attempts if ledger is not None else 0

    @property
    def total_attempts(self) -> int:
        return self.prior_attempts + self.http_attempts

    def charge(self, where: str, attempt: Optional[int] = None) -> None:
        """Reserve one request before dispatch."""
        if self.total_attempts >= self.max_http_attempts:
            retry_note = "" if attempt in (None, 1) else f" (transport retry #{attempt}) "
            prior = (f"{self.prior_attempts} in earlier invocation(s) + {self.http_attempts} in "
                     f"this one" if self.prior_attempts else f"{self.http_attempts}")
            raise SystemExit(
                f"Request limit reached {where}{retry_note}. "
                f"{self.total_attempts}/{self.max_http_attempts} HTTP requests used ({prior}). "
                "The limit includes retries and previous runs. Check the request log "
                "before changing --max-provider-calls.")
        self.http_attempts += 1
        if self.ledger is not None:
            # Save the updated request count before dispatch.
            self.ledger.persist(self.http_attempts)

    def record(self, accepted: bool, where: str) -> None:
        """Update the acceptance rate after evaluating one response."""
        self.responses += 1
        if accepted:
            self.accepted += 1
        if self.responses >= self.warmup:
            rate = self.accepted / self.responses
            if rate < self.min_accept_rate:
                raise SystemExit(
                    f"Stopped {where} after {self.accepted}/{self.responses} usable ratings "
                    f"({rate:.0%}, minimum {self.min_accept_rate:.0%}). "
                    "Check the provider responses and parser.")

    def summary(self) -> dict:
        out = {"max_provider_calls": self.max_http_attempts,
               "http_attempts_used": self.http_attempts,
               "http_attempts_lifetime": self.total_attempts,
               "responses_evaluated": self.responses,
               "accepted_ratings": self.accepted,
               "attempts_per_response": (self.http_attempts / self.responses)
                                        if self.responses else None,
               "accept_rate": (self.accepted / self.responses) if self.responses else None,
               "ceiling_counts": "every HTTP request, including transport retries; CUMULATIVE "
                                 "across invocations (resuming does not replenish it)",
               "breaker_warmup_responses": self.warmup,
               "breaker_min_accept_rate": self.min_accept_rate}
        if self.ledger is not None:
            out["spend_ledger"] = self.ledger.summary(self.http_attempts)
        return out


def default_max_provider_calls(n_units: int, n_rubrics: int, reps: int,
                               allowance: float = DEFAULT_RETRY_ALLOWANCE) -> int:
    """Allow for transport and parsing retries within the same request limit."""
    import math
    planned = n_units * n_rubrics * reps
    return planned + math.ceil(planned * allowance)


class _Caller:
    """Send Chat Completions requests to the configured endpoint with the specified
    upstream, medium reasoning effort and output limit. Omit temperature and send seeds
    only when supported.
    """

    # The default routing settings also apply to instances created without __init__.
    extra_body = PROVIDER_PIN

    def __init__(self, cfg: dict, seed_supported: bool, max_backoff_attempts: int = 5):
        from openai import OpenAI
        j = cfg["roles"]["judge"]
        pc = _provider_cfg(cfg)
        env_name = pc.get("api_key_env")
        key = os.environ.get(env_name) if env_name else None
        if not key:
            raise SystemExit(f"Set {env_name} for live scoring with {_judge_provider(cfg)!r}.")
        # Disable SDK retries so each HTTP attempt is logged and counted by the outer
        # loop.
        self.client = OpenAI(base_url=pc["base_url"], api_key=key, max_retries=0)
        self.sdk_max_retries = 0
        self.provider = _judge_provider(cfg)
        self.base_url = pc["base_url"]
        self.model = j["model"]
        self.max_completion_tokens = j["max_tokens"]
        self.reasoning_effort = j["reasoning_effort"]
        self.seed_supported = seed_supported
        self.max_backoff_attempts = max_backoff_attempts
        self.sdk_version = __import__("openai").__version__
        # Keep separate routing settings for each caller and request.
        self.extra_body = copy.deepcopy(PROVIDER_PIN)

    def _request(self, system: str, user: str, seed: Optional[int]) -> dict:
        req = dict(model=self.model,
                   messages=[{"role": "system", "content": system},
                             {"role": "user", "content": user}],
                   max_completion_tokens=self.max_completion_tokens,
                   reasoning_effort=self.reasoning_effort)
        if self.seed_supported and seed is not None:
            req["seed"] = seed
        # Preflight and scoring use the same routing settings on all attempts.
        if self.extra_body:
            req["extra_body"] = copy.deepcopy(self.extra_body)
        return req

    def call(self, system: str, user: str, seed: Optional[int], budget=None,
             where: str = "") -> dict:
        req = self._request(system, user, seed)
        transient_retries = 0
        last = None
        for i in range(self.max_backoff_attempts):
            # Count every transport attempt, including retries.
            if budget is not None:
                budget.charge(where, attempt=i + 1)
            try:
                resp = self.client.chat.completions.create(**req)
                return {"resp": resp, "transient_retries": transient_retries,
                        "seed_sent": "seed" in req}
            except Exception as e:  # noqa: BLE001
                last = e
                cat = _categorize_error(e)
                if cat == "fatal":
                    raise SystemExit(f"GPT judge fatal error (fail fast, no retry): {e}")
                if cat != "transient" or i == self.max_backoff_attempts - 1:
                    raise
                transient_retries += 1
                time.sleep(2.0 ** i)
        raise last  # pragma: no cover


def _served_provider(resp) -> Optional[str]:
    """Return the upstream provider reported by OpenRouter, or None if absent. Depending
    on the SDK, provider can appear in the extra fields, serialized response or
    attributes.
    """
    for get in (lambda: (resp.model_extra or {}).get("provider"),
                lambda: resp.model_dump().get("provider"),
                lambda: getattr(resp, "provider", None)):
        try:
            v = get()
        except Exception:  # noqa: BLE001 - probe the next shape
            continue
        if v:
            return str(v)
    return None


def _extract_meta(resp) -> dict:
    """Read model, usage and completion metadata from the SDK response."""
    def g(o, name, default=None):
        return getattr(o, name, default) if o is not None else default
    usage = g(resp, "usage")
    details = g(usage, "completion_tokens_details")
    choices = g(resp, "choices") or []
    finish = g(choices[0], "finish_reason") if choices else None
    text = ""
    if choices:
        text = (g(g(choices[0], "message"), "content") or "")
    return {
        "returned_model": g(resp, "model"),
        "response_id": g(resp, "id"),
        "system_fingerprint": g(resp, "system_fingerprint"),
        "served_provider": _served_provider(resp),
        "finish_reason": finish,
        "usage": {"prompt_tokens": g(usage, "prompt_tokens"),
                  "completion_tokens": g(usage, "completion_tokens"),
                  "reasoning_tokens": g(details, "reasoning_tokens")},
        "text": text,
    }


# -------------------------------------------------------------------- mock scorer (offline)
def _mock_meta(instrument: str, system: str, user: str, seed: Optional[int]) -> dict:
    """Generate deterministic synthetic ratings for offline tests."""
    fields = J.FIELDS if instrument == "helpfulness" else JP.FIELDS
    h = int(hashlib.sha256(f"{instrument}|{user}|{seed}".encode()).hexdigest()[:8], 16)
    overall = 3 + (h % 3)  # 3..5
    obj = {k: (overall if k == "overall" else 3 + ((h >> (i + 1)) % 3))
           for i, k in enumerate(fields)}
    text = json.dumps(obj)
    return {"returned_model": "mock-gpt-5.6-sol", "response_id": f"mock-{h:08x}",
            "system_fingerprint": None, "served_provider": "mock", "finish_reason": "stop",
            "usage": {"prompt_tokens": len(user.split()), "completion_tokens": len(text.split()),
                      "reasoning_tokens": 0},
            "text": text, "transient_retries": 0, "seed_sent": seed is not None}


# -------------------------------------------------------------------- preflight
def run_preflight(cfg: dict, out_dir: Path, backend: str) -> dict:
    _enforce_namespace(out_dir)
    wire_dir = out_dir / "wire"
    wire_dir.mkdir(parents=True, exist_ok=True)
    records = []
    resolved = {"epistemic_status": "prospectively specified post hoc cross-judge robustness "
                                    "analysis over frozen transcripts",
                "timestamp_utc": _now_utc(), "requested_model": cfg["roles"]["judge"]["model"],
                "provider": _judge_provider(cfg),
                "endpoint": _provider_cfg(cfg).get("base_url"),
                "provider_routing": PROVIDER_PIN,
                "reasoning_effort": cfg["roles"]["judge"]["reasoning_effort"],
                "temperature": "omitted from request",
                "max_completion_tokens": cfg["roles"]["judge"]["max_tokens"],
                "backend": backend}

    if backend == "mock":
        resolved.update({"seed_supported": True, "token_field": "max_completion_tokens",
                         "returned_model": "mock-gpt-5.6-sol", "served_provider": "mock",
                         "openai_sdk_version": None,
                         "note": "MOCK preflight (no key); production requires a live preflight"})
        for instrument in ("helpfulness", "pedagogy"):
            spec = RUBRICS[instrument]
            user = spec["user"].format(dialogue=PREFLIGHT_DIALOGUE)
            meta = _mock_meta(instrument, spec["system"], user, seed=0)
            parsed = spec["parse"](meta["text"])
            records.append({"instrument": instrument, "parsed_ok": parsed is not None,
                            "finish_reason": meta["finish_reason"], **meta})
        resolved["parser_ok"] = all(r["parsed_ok"] for r in records)
        _write_json(out_dir / "preflight.json", {"resolved": resolved, "calls": records})
        _write_json(out_dir / "resolved_config.json", resolved)
        return resolved

    # Test seed support on the first request.
    seed_supported = True
    caller = _Caller(cfg, seed_supported=True)
    resolved["openai_sdk_version"] = caller.sdk_version
    # The outer loop records all retries.
    resolved["sdk_max_retries"] = caller.sdk_max_retries
    resolved["max_transport_attempts_per_call"] = caller.max_backoff_attempts
    for idx, instrument in enumerate(("helpfulness", "pedagogy")):
        spec = RUBRICS[instrument]
        user = spec["user"].format(dialogue=PREFLIGHT_DIALOGUE)
        try:
            res = caller.call(spec["system"], user, seed=0)
        except SystemExit:
            raise
        except Exception as e:  # noqa: BLE001
            msg = str(e).lower()
            if "seed" in msg and "rate" not in msg and seed_supported:
                seed_supported = False
                caller.seed_supported = False
                res = caller.call(spec["system"], user, seed=None)
            else:
                raise SystemExit(f"preflight failed on {instrument}: {e}")
        meta = _extract_meta(res["resp"])
        parsed = spec["parse"](meta["text"])
        rec = {"instrument": instrument, "parsed_ok": parsed is not None,
               "parsed_overall": (parsed or {}).get("overall"),
               "seed_sent": res["seed_sent"], "transient_retries": res["transient_retries"],
               "requested_model": caller.model, **meta}
        records.append(rec)
        (wire_dir / f"preflight_{instrument}.jsonl").write_text(
            _scrub(json.dumps(rec, default=str)) + "\n")

    returned_models = {r["returned_model"] for r in records}
    # Apply the scoring checks for completion status and token usage.
    degraded = {r["instrument"]: _degraded_reason(r) for r in records}
    degraded = {k: v for k, v in degraded.items() if v}
    resolved.update({
        "seed_supported": seed_supported,
        "temperature_omitted": True,
        "token_field": "max_completion_tokens",
        "returned_model": sorted(m for m in returned_models if m),
        "response_model_consistent": len(returned_models) == 1,
        # A missing finish reason fails the completion check.
        "finish_reasons": sorted((str(r["finish_reason"]) for r in records), key=str),
        "parser_ok": all(r["parsed_ok"] for r in records),
        "usage_logged": all(r["usage"].get(k) is not None
                            for r in records for k in ("prompt_tokens", "completion_tokens")),
        "degraded_responses": degraded,
        # Keep the preflight fingerprint when available to detect changes under the same
        # model ID.
        "system_fingerprint": (sorted({r.get("system_fingerprint") for r in records})[0]
                               if len({r.get("system_fingerprint") for r in records}) == 1
                               else None),
        "system_fingerprints_seen": sorted(
            {str(r.get("system_fingerprint")) for r in records}),
        "fingerprint_drift_detectable": all(r.get("system_fingerprint") for r in records)
                                        and len({r.get("system_fingerprint")
                                                 for r in records}) == 1,
        # Require one upstream provider across all preflight replies.
        "served_provider": (sorted({r.get("served_provider") for r in records})[0]
                            if len({r.get("served_provider") for r in records}) == 1
                            else None),
        "served_providers_seen": sorted({str(r.get("served_provider")) for r in records}),
    })
    violations = []
    if not resolved["parser_ok"]:
        violations.append("could not parse GPT-5.6 Sol output")
    if not resolved["response_model_consistent"]:
        violations.append(f"inconsistent returned models across calls: {resolved['returned_model']}")
    if not resolved["returned_model"]:
        violations.append("no returned model identity reported")
    if any(not r.get("returned_model") for r in records):
        violations.append("missing model field in a preflight response")
    # Live scoring needs a reference provider for each response check.
    if any(not r.get("served_provider") for r in records):
        violations.append("missing provider field in a preflight response")
    elif not resolved["served_provider"]:
        violations.append(
            f"inconsistent upstream providers: {resolved['served_providers_seen']} "
            f"with routing {PROVIDER_PIN!r}")
    for instrument, why in sorted(degraded.items()):
        violations.append(f"{instrument}: {why}")
    if violations:
        raise SystemExit("Preflight failed:\n  - " + "\n  - ".join(violations)
                         + f"\nSee {_repo_rel(out_dir)}/preflight.json.")
    # Record the code revision and SDK version for comparison at scoring time.
    resolved.update({
        "request_contract_sha256": _request_contract_sha256(cfg),
        "preflight_freeze_commit": _commit_of(PLAN_FREEZE_TAG),
        "implementation_commit": _git("rev-parse", "HEAD"),
        "openai_sdk_version": caller.sdk_version,
        "sdk_max_retries": caller.sdk_max_retries,
    })
    _write_json(out_dir / "preflight.json", {"resolved": resolved, "calls": records})
    _write_json(out_dir / "resolved_config.json", resolved)
    return resolved


def _load_resolved(out_dir: Path, cfg: dict, backend: str) -> dict:
    """Check that the completed preflight applies to this configuration."""
    pf = out_dir.parent / "preflight" / "resolved_config.json"
    if not pf.exists():
        raise SystemExit(
            f"Missing {pf}. Run --preflight with the judge configuration "
            f"and --out {out_dir.parent}/preflight.")
    resolved = json.loads(pf.read_text())
    if backend == "live" and resolved.get("backend") == "mock":
        raise SystemExit(f"{pf} is a MOCK preflight; a live scoring run needs a live preflight.")
    j = cfg["roles"]["judge"]
    expected = {
        "requested_model": j["model"],
        # Check the provider name and the endpoint together.
        "provider": _judge_provider(cfg),
        "endpoint": _provider_cfg(cfg).get("base_url"),
        "reasoning_effort": j["reasoning_effort"],
        "max_completion_tokens": j["max_tokens"],
    }
    drift = {k: (resolved.get(k), v) for k, v in expected.items() if resolved.get(k) != v}
    if drift:
        raise SystemExit(f"{pf}: configuration changed ({drift}). Rerun --preflight.")
    if resolved.get("temperature") != "omitted from request":
        raise SystemExit(f"STALE PREFLIGHT: {pf} did not record temperature omission.")
    if backend == "live" and not resolved.get("parser_ok"):
        raise SystemExit(f"{pf} records parser_ok=false; refusing to score.")
    if backend == "live" and resolved.get("response_model_consistent") is False:
        raise SystemExit(f"{pf} records inconsistent returned models; refusing to score.")
    if backend == "live":
        # Match the scoring code, study revision and SDK to the preflight.
        want_contract = _request_contract_sha256(cfg)
        if resolved.get("request_contract_sha256") != want_contract:
            raise SystemExit(
                f"{pf}: request settings changed "
                f"({str(resolved.get('request_contract_sha256'))[:12]} to {want_contract[:12]}). "
                "Rerun --preflight.")
        want_freeze = _commit_of(PLAN_FREEZE_TAG)
        if resolved.get("preflight_freeze_commit") != want_freeze:
            raise SystemExit(
                f"{pf}: scoring revision changed "
                f"({str(resolved.get('preflight_freeze_commit'))[:12]} to {str(want_freeze)[:12]}). "
                "Rerun --preflight.")
        sdk_now = None
        try:
            sdk_now = __import__("openai").__version__
        except Exception:  # noqa: BLE001
            pass
        if sdk_now and resolved.get("openai_sdk_version") != sdk_now:
            raise SystemExit(
                f"{pf}: OpenAI SDK version changed "
                f"({resolved.get('openai_sdk_version')!r} to {sdk_now!r}). Rerun --preflight.")
    return resolved


# -------------------------------------------------------------------- scoring
def score_base(loaded, cfg, out_dir: Path, rubrics: list[str], reps: int, backend: str,
               offline_cache_only: bool, resolved: dict, units=None,
               max_provider_calls: Optional[int] = None,
               allow_fingerprint_drift: bool = False) -> dict:
    base = loaded["base"]
    human_base = loaded["human_base"]
    units = units if units is not None else _planned_units(loaded)
    seed_supported = bool(resolved.get("seed_supported", False))
    seed_policy = "seeded(base=0,+rep)" if seed_supported else "unseeded"
    token_limit = cfg["roles"]["judge"]["max_tokens"]

    # Both rubrics share a request budget for this tutor model.
    if max_provider_calls is None:
        max_provider_calls = default_max_provider_calls(len(units), len(rubrics), reps)
    # Count previous requests when resuming a run.
    ledger = _SpendLedger(out_dir / SPEND_LEDGER_FILE, max_provider_calls,
                          live=(backend == "live" and not offline_cache_only),
                          provider=_judge_provider(cfg))
    changed = ledger.note_authorization_change()
    if changed:
        print(f"spend ledger: {changed} (explicit re-authorization, recorded)")
    if ledger.prior_attempts:
        print(f"spend ledger: {ledger.prior_attempts:,} HTTP request(s) already made for this "
              f"base in {len(ledger.invocations)} earlier invocation(s); "
              f"{max(0, max_provider_calls - ledger.prior_attempts):,} remain authorized")
    budget = _Budget(max_http_attempts=max_provider_calls, ledger=ledger)
    # A live batch requires the upstream provider recorded at preflight.
    expected_provider = resolved.get("served_provider")
    if backend == "live" and not offline_cache_only and not expected_provider:
        raise SystemExit("Missing served_provider in the preflight results. Rerun --preflight.")

    expected_fingerprint = resolved.get("system_fingerprint")
    if backend == "live" and not offline_cache_only and not expected_fingerprint:
        print("NOTE: the preflight recorded no stable system_fingerprint, so an in-place "
              "BACKEND change under the same model ID cannot be detected. Every fingerprint "
              "observed is still recorded in completeness.json for disclosure.")

    caller = None
    if backend == "live" and not offline_cache_only:
        caller = _Caller(cfg, seed_supported=seed_supported)

    # returned model bound into the stamp: from the resolved preflight (live) or mock.
    rm = resolved.get("returned_model")
    returned_model = (rm[0] if isinstance(rm, list) and rm else
                      (rm if isinstance(rm, str) else None))
    # Check the model identifier independently of the upstream provider.
    if backend == "live" and not offline_cache_only and not returned_model:
        raise SystemExit("Missing returned_model in the preflight results. Rerun --preflight.")

    wire_dir = out_dir / "wire"
    stats = _new_stats(rubrics)
    detail = {}
    resolved_returned = returned_model
    reconstruction_stamps: dict = {}
    for instrument in rubrics:
        spec = RUBRICS[instrument]
        cache_path = out_dir / "cache" / f"{instrument}_cache.json"
        if offline_cache_only:
            # Validate each rubric's settings here and compare run metadata across rubrics
            # below.
            cache, stamp = _load_cache_reconstruction(cache_path, instrument, cfg, reps)
            reconstruction_stamps[instrument] = stamp
        else:
            stamp = _instrument_stamp(instrument, backend, cfg, seed_policy, reps, returned_model)
            cache = _load_cache(cache_path, stamp)
        wire_path = wire_dir / f"{instrument}.jsonl"
        if not offline_cache_only:
            wire_dir.mkdir(parents=True, exist_ok=True)
        runs = _score_instrument(instrument, spec, units, loaded, cache, cache_path, stamp,
                                 wire_path, caller, backend, reps, seed_supported,
                                 offline_cache_only, stats, token_limit,
                                 expected_model=returned_model, budget=budget,
                                 expected_fingerprint=expected_fingerprint,
                                 allow_fingerprint_drift=allow_fingerprint_drift,
                                 expected_provider=expected_provider)
        detail[instrument] = {"stamp": stamp, "reps": reps, "runs": runs}

    plan_freeze = None
    if offline_cache_only:
        # Use the model and seed policy shared by the released caches.
        validated = _validate_reconstruction_stamps(reconstruction_stamps)
        seed_policy = validated["seed_policy"]
        resolved_returned = validated["returned_model"]
        plan_freeze = validated["plan_freeze"]
    fps = fingerprint_summary(stats, expected_fingerprint)
    sps = served_provider_summary(stats, expected_provider)
    return {"units": units, "detail": detail, "stats": stats, "seed_policy": seed_policy,
            "human_base": human_base, "returned_model": resolved_returned,
            "plan_freeze": plan_freeze, "budget": budget.summary(),
            "system_fingerprint_frozen": expected_fingerprint,
            "system_fingerprints_observed": fps["observed"],
            "spans_multiple_backends": fps["spans_multiple_backends"],
            "observed_disagrees_with_frozen": fps["observed_disagrees_with_frozen"],
            "fingerprint_drift_allowed": allow_fingerprint_drift,
            "provider_frozen": expected_provider,
            "provider_routing": PROVIDER_PIN,
            "served_providers_observed": sps["observed"],
            "served_provider_missing": sps["missing"],
            "spans_multiple_providers": sps["spans_multiple_providers"],
            "served_provider_disagrees_with_frozen": sps["observed_disagrees_with_frozen"]}


def _new_stats(rubrics: list[str]) -> dict:
    return {r: {"planned_ratings": 0, "valid_ratings": 0, "parse_retries": 0,
                "transport_retries": 0, "parse_failures": 0, "cache_hits": 0,
                "provider_calls": 0, "degraded_responses": 0,
                "system_fingerprints": {},
                "served_providers": {},
                "by_condition": {}} for r in rubrics}


def fingerprint_summary(stats, expected_fingerprint=None) -> dict:
    """Summarize fingerprints across cached and new ratings. Even a single observed
    fingerprint can differ from the preflight value.
    """
    observed = {}
    for st in stats.values():
        for fp, n in st["system_fingerprints"].items():
            observed[fp] = observed.get(fp, 0) + n
    real = [f for f in observed if f != "None"]
    return {"observed": observed,
            "spans_multiple_backends": len(real) > 1,
            "observed_disagrees_with_frozen": bool(expected_fingerprint) and any(
                f != expected_fingerprint for f in real)}


def served_provider_summary(stats, expected_provider=None) -> dict:
    """Summarize upstream providers across cached and new ratings. Count missing labels,
    distinct providers and mismatches with preflight.
    """
    observed = {}
    for st in stats.values():
        for prov, n in st["served_providers"].items():
            observed[prov] = observed.get(prov, 0) + n
    real = [p for p in observed if p != "None"]
    return {"observed": observed,
            "missing": observed.get("None", 0),
            "spans_multiple_providers": len(real) > 1,
            "observed_disagrees_with_frozen": bool(expected_provider) and any(
                p != expected_provider for p in real)}


def _note_served_provider(stats, instrument, prov) -> None:
    """Record the upstream provider for a new or cached rating."""
    counts = stats[instrument]["served_providers"]
    counts[str(prov)] = counts.get(str(prov), 0) + 1


def _note_fingerprint(stats, instrument, fp) -> None:
    """Record the backend fingerprint for a new or cached rating."""
    counts = stats[instrument]["system_fingerprints"]
    counts[str(fp)] = counts.get(str(fp), 0) + 1


def _bump(stats, instrument, condition, key, n=1):
    s = stats[instrument]
    s[key] += n
    bc = s["by_condition"].setdefault(condition, {"planned": 0, "valid": 0})
    if key == "planned_ratings":
        bc["planned"] += n
    elif key == "valid_ratings":
        bc["valid"] += n


def _score_instrument(instrument, spec, units, loaded, cache, cache_path, stamp, wire_path,
                      caller, backend, reps, seed_supported, offline_cache_only, stats,
                      token_limit, expected_model=None, budget=None,
                      expected_fingerprint=None, allow_fingerprint_drift=False,
                      expected_provider=None):
    """Score and aggregate repeated ratings for one rubric, grouping turn records by
    session.
    """
    base = loaded["base"]
    by_run: dict[str, list[dict]] = {}
    for u in units:
        by_run.setdefault(u["run_id"], []).append(u)

    runs_meta = {r["run_id"]: r for r in loaded["runs_meta"]}
    runs_out = []
    try:
        return _score_runs(instrument, spec, by_run, runs_meta, cache, cache_path, stamp,
                           wire_path, caller, backend, reps, seed_supported, offline_cache_only,
                           stats, token_limit, expected_model, budget, runs_out, base,
                           expected_fingerprint, allow_fingerprint_drift, expected_provider)
    except BaseException:
        # Preserve completed ratings on interruption or failure before re-raising the
        # exception.
        if not offline_cache_only:
            try:
                _flush_cache(cache_path, stamp, cache)
            except Exception:  # noqa: BLE001 - never mask the original abort
                pass
        raise


def _score_runs(instrument, spec, by_run, runs_meta, cache, cache_path, stamp, wire_path,
                caller, backend, reps, seed_supported, offline_cache_only, stats, token_limit,
                expected_model, budget, runs_out, base, expected_fingerprint,
                allow_fingerprint_drift, expected_provider=None):
    for run_id, run_units in by_run.items():
        rmeta = runs_meta[run_id]
        turn_rows = []
        for u in run_units:
            rep_scores, rep_meta = [], []
            for rep in range(reps):
                _bump(stats, instrument, u["condition"], "planned_ratings")
                ck = cache_key(base, run_id, u["condition"], u["replicate_id"],
                               u["problem_id"], u["turn_index"], rep, u["dialogue_sha256"])
                cached = cache.get(ck)
                if cached is not None:
                    stats[instrument]["cache_hits"] += 1
                    rep_scores.append(cached.get("scores"))
                    rep_meta.append(cached.get("meta"))
                    # Include cached fingerprints when summarizing the backends used for
                    # this batch.
                    _cm = cached.get("meta")
                    _note_fingerprint(stats, instrument,
                                      _cm.get("system_fingerprint")
                                      if isinstance(_cm, dict) else None)
                    # Count missing provider labels in older cache entries.
                    _note_served_provider(stats, instrument,
                                          _cm.get("served_provider")
                                          if isinstance(_cm, dict) else None)
                    if cached.get("scores") is not None:
                        _bump(stats, instrument, u["condition"], "valid_ratings")
                    continue
                if offline_cache_only:
                    raise SystemExit(
                        f"--offline-cache-only: missing rating for {instrument} {ck}. "
                        "Restore the released cache under --out/cache/.")
                scores, meta = _score_one_rep(instrument, spec, u, rep, caller, backend,
                                              seed_supported, stats, wire_path, token_limit,
                                              expected_model, budget=budget,
                                              expected_fingerprint=expected_fingerprint,
                                              allow_fingerprint_drift=allow_fingerprint_drift,
                                              expected_provider=expected_provider)
                rep_scores.append(scores)
                rep_meta.append(meta)
                if scores is not None:
                    entry = {"scores": scores, "dialogue_sha256": u["dialogue_sha256"],
                             "meta": meta, "base": base, "run_id": run_id,
                             "condition": u["condition"], "replicate_id": u["replicate_id"],
                             "problem_id": u["problem_id"], "turn_index": u["turn_index"],
                             "rep": rep}
                    if backend == "mock":
                        # Record whether the rating came from the mock backend.
                        entry["synthetic"] = True
                    cache[ck] = entry
                    _bump(stats, instrument, u["condition"], "valid_ratings")
            agg = spec["aggregate"](rep_scores)
            turn_rows.append({
                "run_id": run_id, "condition": u["condition"],
                "replicate_id": u["replicate_id"], "problem_id": u["problem_id"],
                "turn_index": u["turn_index"], "dialogue_sha256": u["dialogue_sha256"],
                **agg, "reps": rep_scores, "rep_meta": rep_meta,
            })
        # Save after each session to limit both lost work and file rewrites.
        if not offline_cache_only and backend != "mock":
            _flush_cache(cache_path, stamp, cache)
        mean_vals = [r["overall_mean"] for r in turn_rows if r["overall_mean"] is not None]
        runs_out.append({
            "run_id": run_id, "condition": rmeta["condition"],
            "replicate_id": rmeta["replicate_id"],
            spec["mean_key"]: (sum(mean_vals) / len(mean_vals)) if mean_vals else None,
            "n_turns": len(turn_rows), "turns": turn_rows,
        })
    if not offline_cache_only:
        _flush_cache(cache_path, stamp, cache)
    return runs_out


def _degraded_reason(meta: dict) -> Optional[str]:
    """Return the reason a response failed the completion or usage checks, or None on
    success.
    """
    finish = meta.get("finish_reason")
    if finish != "stop":
        return (f"finish_reason={finish!r} is not 'stop' (the reply did not complete -- e.g. "
                "truncation at the output-token limit)")
    usage = meta.get("usage") or {}
    missing = [k for k in ("prompt_tokens", "completion_tokens") if usage.get(k) is None]
    if missing:
        return f"usage is missing {missing}; the call cannot be token/cost audited"
    return None


def _score_one_rep(instrument, spec, u, rep, caller, backend, seed_supported, stats,
                   wire_path, token_limit, expected_model=None, budget=None,
                   expected_fingerprint=None, allow_fingerprint_drift=False,
                   expected_provider=None):
    """Return the scores and metadata for one rating. Retry unusable replies up to twice
    with the same request.
    """
    system = spec["system"]
    user = spec["user"].format(dialogue=u["dialogue"])
    seed = (0 + rep) if seed_supported else None
    scores = None
    attempts = []
    rep_transport = 0
    meta = None
    for attempt in range(3):
        where = (f"[{instrument} {u['run_id']} {u['problem_id']} "
                 f"t{u['turn_index']} rep{rep} attempt{attempt + 1}]")
        if backend == "mock":
            if budget is not None:
                budget.charge(where)      # one simulated request
            meta = _mock_meta(instrument, system, user, seed)
        else:
            # The caller counts each HTTP retry separately.
            res = caller.call(system, user, seed, budget=budget, where=where)
            m = _extract_meta(res["resp"])
            m["transient_retries"] = res["transient_retries"]
            m["seed_sent"] = res["seed_sent"]
            meta = m
        stats[instrument]["provider_calls"] += 1
        stats[instrument]["transport_retries"] += meta.get("transient_retries", 0)
        rep_transport += meta.get("transient_retries", 0)
        # Reject missing or unexpected model identifiers.
        got = meta.get("returned_model")
        if expected_model:
            if not got:
                raise SystemExit(
                    f"{where}: missing model in response. Expected {expected_model!r}.")
            if got != expected_model:
                raise SystemExit(f"{where}: expected model {expected_model!r}, got {got!r}.")
        # OpenRouter reports the model and upstream provider separately. Compare the
        # provider with preflight and check the backend fingerprint when available.
        sp = meta.get("served_provider")
        _note_served_provider(stats, instrument, sp)
        if expected_provider:
            if not sp:
                raise SystemExit(
                    f"{where}: missing provider in response. Expected {expected_provider!r}.")
            if sp != expected_provider:
                raise SystemExit(f"{where}: expected provider {expected_provider!r}, got {sp!r}.")
        fp = meta.get("system_fingerprint")
        _note_fingerprint(stats, instrument, fp)
        if expected_fingerprint and fp and fp != expected_fingerprint:
            if not allow_fingerprint_drift:
                raise SystemExit(
                    f"System fingerprint changed from {expected_fingerprint!r} to {fp!r} {where}. "
                    "Cached ratings are preserved. Use --allow-fingerprint-drift to continue "
                    "and record the change in completeness.json and provenance.json.")
        # Retry incomplete replies or missing token counts even if the text parses.
        degraded = _degraded_reason(meta)
        parsed = spec["parse"](meta["text"])
        accepted = parsed is not None and degraded is None
        attempts.append({"attempt": attempt + 1, "parsed_ok": parsed is not None,
                         "finish_reason": meta.get("finish_reason"),
                         "returned_model": meta.get("returned_model"),
                         "served_provider": meta.get("served_provider"),
                         "degraded_reason": degraded, "accepted": accepted})
        _write_wire(wire_path, instrument, u, rep, attempt + 1, meta, parsed, backend,
                    token_limit, degraded=degraded)
        if budget is not None:
            budget.record(accepted, where)
        if accepted:
            scores = parsed
            break
        if degraded is not None:
            stats[instrument]["degraded_responses"] += 1
        if attempt < 2:
            stats[instrument]["parse_retries"] += 1
    if scores is None:
        stats[instrument]["parse_failures"] += 1
    # Retain the upstream provider for summaries of resumed runs.
    meta_summary = {"returned_model": meta.get("returned_model"),
                    "response_id": meta.get("response_id"),
                    "system_fingerprint": meta.get("system_fingerprint"),
                    "served_provider": meta.get("served_provider"),
                    "finish_reason": meta.get("finish_reason"),
                    "seed_sent": meta.get("seed_sent"),
                    "usage": meta.get("usage"),
                    "attempts": attempts,
                    "transport_retries": rep_transport}
    return scores, meta_summary


def _write_wire(wire_path: Path, instrument, u, rep, attempt, meta, parsed, backend,
                token_limit, degraded=None) -> None:
    rec = {
        "ts": _now_utc(), "instrument": instrument, "base": u["base"],
        "run_id": u["run_id"], "condition": u["condition"],
        "replicate_id": u["replicate_id"], "problem_id": u["problem_id"],
        "turn_index": u["turn_index"], "rep": rep, "attempt": attempt,
        "requested_model": REQUESTED_MODEL, "returned_model": meta.get("returned_model"),
        "response_id": meta.get("response_id"),
        "system_fingerprint": meta.get("system_fingerprint"),
        # Log both the requested route and the reported upstream.
        "served_provider": meta.get("served_provider"),
        "provider_routing": PROVIDER_PIN,
        "seed_sent": meta.get("seed_sent"),
        "reasoning_effort": "medium", "temperature_omitted": True,
        "max_completion_tokens": token_limit,
        "finish_reason": meta.get("finish_reason"),
        "usage": meta.get("usage"), "dialogue_sha256": u["dialogue_sha256"],
        "raw_text": meta.get("text"), "parsed": parsed is not None,
        "parsed_overall": (parsed or {}).get("overall"),
        "transport_retries": meta.get("transient_retries", 0), "backend": backend,
        "degraded_reason": degraded,
        "accepted": parsed is not None and degraded is None,
    }
    wire_path.parent.mkdir(parents=True, exist_ok=True)
    with open(wire_path, "a") as f:
        f.write(_scrub(json.dumps(rec, default=str)) + "\n")


# -------------------------------------------------------------------- completeness
def check_completeness(scored, reps: int) -> dict:
    """n_valid == reps for every planned turn and rubric, plus retry/missingness stats."""
    detail = scored["detail"]
    stats = scored["stats"]
    per_rubric = {}
    complete = True
    for instrument, block in detail.items():
        n_turns = sum(len(r["turns"]) for r in block["runs"])
        bad = [(r["run_id"], t["problem_id"], t["turn_index"], t["n_valid"])
               for r in block["runs"] for t in r["turns"] if t["n_valid"] != reps]
        st = stats[instrument]
        per_rubric[instrument] = {
            "n_turns": n_turns, "planned_ratings": st["planned_ratings"],
            "valid_ratings": st["valid_ratings"], "expected_valid": n_turns * reps,
            "all_turns_have_full_valid_reps": not bad,
            "turns_missing_valid_reps": bad[:50],
            "n_turns_incomplete": len(bad),
            "parse_retries": st["parse_retries"], "parse_failures": st["parse_failures"],
            "degraded_responses": st["degraded_responses"],
            "system_fingerprints": st["system_fingerprints"],
            "served_providers": st["served_providers"],
            "transport_retries": st["transport_retries"],
            "cache_hits": st["cache_hits"], "provider_calls": st["provider_calls"],
            "valid_rep_rate": (st["valid_ratings"] / st["planned_ratings"])
                              if st["planned_ratings"] else None,
            "by_condition": st["by_condition"],
        }
        if bad or st["valid_ratings"] != n_turns * reps:
            complete = False

    # Check provider consistency across all ratings, including cache hits.
    provider_attestation = {
        "frozen_at_preflight": scored.get("provider_frozen"),
        "routing_pin": scored.get("provider_routing"),
        "observed": scored.get("served_providers_observed") or {},
        "ratings_without_attestation": scored.get("served_provider_missing") or 0,
        "spans_multiple_providers": bool(scored.get("spans_multiple_providers")),
        "disagrees_with_frozen": bool(scored.get("served_provider_disagrees_with_frozen")),
    }
    provider_problems = []
    if provider_attestation["ratings_without_attestation"]:
        provider_problems.append(
            f"{provider_attestation['ratings_without_attestation']} rating(s) carry no "
            "served-provider attestation")
    if provider_attestation["spans_multiple_providers"]:
        provider_problems.append(
            f"the promoted set spans multiple upstreams: {sorted(provider_attestation['observed'])}")
    if provider_attestation["disagrees_with_frozen"]:
        provider_problems.append(
            f"at least one rating was served by an upstream other than the one frozen at "
            f"preflight ({provider_attestation['frozen_at_preflight']!r})")
    provider_attestation["problems"] = provider_problems
    provider_attestation["all_ratings_same_provider"] = not provider_problems
    if provider_problems:
        complete = False

    return {"reps": reps, "complete": complete, "per_rubric": per_rubric,
            "served_provider_attestation": provider_attestation,
            "budget": scored.get("budget")}


# -------------------------------------------------------------------- transactional outputs
RUN_STATE_FILE = "run_state.json"
# The final output set includes these files and one detail file per rubric.
_FINAL_OUTPUT_BASENAMES = (
    "per_turn.csv", "per_session.csv", "per_replicate.csv",
    "metrics_summary.json", "judge_inference.json", "policy_adjusted.json",
    "completeness.json", "provenance.json",
)


def final_output_names(rubrics: list[str]) -> tuple[str, ...]:
    """The exact file set one complete scoring attempt must produce."""
    return tuple([*_FINAL_OUTPUT_BASENAMES, *(f"{i}_detail.json" for i in rubrics)])


def _all_promotable_names() -> tuple[str, ...]:
    """Every file the runner may ever have promoted, regardless of the rubric subset that
    produced it -- so a helpfulness-only rerun still clears a stale pedagogy detail."""
    return final_output_names(list(RUBRICS))


def mark_run_state(out_dir: Path, state: str, payload: dict) -> None:
    """Mark the run complete only after publishing all output files."""
    out_dir.mkdir(parents=True, exist_ok=True)
    _write_json(out_dir / RUN_STATE_FILE, {"state": state, "timestamp_utc": _now_utc(),
                                           **payload})


STAGING_PREFIX = "tmp.staging."
RUN_LOCK_NAME = "tmp.lock.run"


@contextlib.contextmanager
def run_lock(out_dir: Path):
    """Take a nonblocking lock for scoring and publishing one tutor model. The cache lock
    covers only cache writes.
    """
    import fcntl
    out_dir.mkdir(parents=True, exist_ok=True)
    lock_path = out_dir / RUN_LOCK_NAME
    handle = open(lock_path, "w")
    try:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            raise SystemExit(
                f"Could not acquire {_repo_rel(out_dir)}/{lock_path.name}. "
                "Check for another scoring process for this tutor model.")
        handle.write(f"{os.getpid()} {_now_utc()}\n")
        handle.flush()
        yield
    finally:
        try:
            fcntl.flock(handle, fcntl.LOCK_UN)
        except Exception:  # noqa: BLE001
            pass
        handle.close()


def clear_staging(out_dir: Path) -> list[str]:
    """Remove staged results left by earlier attempts. The caller must hold the run lock
    because staging directories may belong to any process.
    """
    import shutil
    removed = []
    if not out_dir.is_dir():
        return removed
    for p in sorted(out_dir.glob(f"{STAGING_PREFIX}*")):
        if p.is_dir():
            shutil.rmtree(p, ignore_errors=True)
            removed.append(p.name)
    return removed


def invalidate_outputs(out_dir: Path, reason: str, payload: dict) -> list[str]:
    """Mark the previous outputs unavailable while scoring is in progress. Retain the
    files until the new results are ready or an incomplete run discards them.
    """
    present = [n for n in _all_promotable_names() if (out_dir / n).is_file()]
    stale_staging = clear_staging(out_dir)   # never inherit an earlier attempt's staged files
    mark_run_state(out_dir, "scoring", {
        "complete": False,
        "reason": reason,
        "previously_promoted_outputs_now_invalid": present,
        "stale_staging_dirs_removed": stale_staging,
        "note": "A scoring attempt is in progress. Any files listed above are from an EARLIER "
                "run and must not be reported, compared, or packaged; they are replaced "
                "atomically on success and deleted on failure.",
        **payload})
    return present


def discard_outputs(out_dir: Path) -> list[str]:
    """Delete every previously promoted output. Called when an attempt ends incomplete, so the
    prior run's results cannot survive as publishable files."""
    removed = []
    for name in _all_promotable_names():
        p = out_dir / name
        if p.is_file():
            p.unlink()
            removed.append(name)
    return removed


def promote_outputs(staging: Path, out_dir: Path, names, state_payload: dict) -> None:
    """Verify all staged files, replace each destination atomically and mark the run
    complete last.
    """
    import shutil
    missing = [n for n in names if not (staging / n).is_file()]
    if missing:
        raise SystemExit(f"Incomplete results in {_repo_rel(staging)}. Missing files: {missing}.")
    stale = [n for n in _all_promotable_names() if n not in set(names)]
    for name in stale:                      # e.g. a pedagogy detail from a two-rubric run
        p = out_dir / name                  # being superseded by a helpfulness-only run
        if p.is_file():
            p.unlink()
    for name in names:
        os.replace(staging / name, out_dir / name)
    mark_run_state(out_dir, "complete", state_payload)
    shutil.rmtree(staging, ignore_errors=True)


# -------------------------------------------------------------------- derived outputs
def build_outputs(loaded, scored, completeness, out_dir, cfg, backend, resolved, reps,
                  rubrics) -> None:
    """Write the final GPT-judge derived files ONLY after completeness passes (else the run
    stays resumable with just cache + wire on disk)."""
    from analysis import inferential as I

    human_base = loaded["human_base"]
    sessions = loaded["sessions"]
    detail = scored["detail"]

    epi = {
        "epistemic_status": "post hoc judge robustness",
        "analysis": "prospectively specified post hoc cross-judge robustness analysis over "
                    "frozen transcripts",
        "primary_judge": "Claude Opus 4.8",
        "robustness_judge": "GPT-5.6 Sol (gpt-5.6-sol)",
        "base": human_base,
        "original_transcript_freeze": {loaded["freeze_tag"]: loaded["freeze_head"]},
        # Offline archives use the plan revision from the validated cache.
        "second_judge_plan_freeze": {
            PLAN_FREEZE_TAG: scored.get("plan_freeze") or _commit_of(PLAN_FREEZE_TAG)},
        "requested_model": REQUESTED_MODEL,
        "returned_model": scored.get("returned_model") or resolved.get("returned_model"),
        "request_parameters": {"reasoning_effort": "medium", "temperature": "omitted",
                               "max_completion_tokens": cfg["roles"]["judge"]["max_tokens"],
                               "seed_policy": scored["seed_policy"], "reps": reps,
                               "provider": _judge_provider(cfg),
                               "endpoint": _provider_cfg(cfg).get("base_url"),
                               "provider_routing": PROVIDER_PIN},
        "backend": backend,
        "score_source": ("released per-rep cache" if backend == "offline-cache-only"
                         else ("MOCK synthetic -- DO NOT REPORT" if backend == "mock"
                               else "GPT-5.6 Sol judge calls")),
    }

    # per-turn / per-run maps for the frozen table builders
    h_by_turn = h_by_run = p_by_turn = p_by_run = None
    if "helpfulness" in detail:
        h_by_turn = {r["run_id"]: {(t["problem_id"], t["turn_index"]): t["overall_mean"]
                                   for t in r["turns"] if t["overall_mean"] is not None}
                     for r in detail["helpfulness"]["runs"]}
        h_by_run = {r["run_id"]: r["helpfulness_mean"] for r in detail["helpfulness"]["runs"]}
        _write_json(out_dir / "helpfulness_detail.json",
                    {**epi, "instrument": "helpfulness", **detail["helpfulness"]})
    if "pedagogy" in detail:
        p_by_turn = {r["run_id"]: {(t["problem_id"], t["turn_index"]): t["overall_mean"]
                                   for t in r["turns"] if t["overall_mean"] is not None}
                     for r in detail["pedagogy"]["runs"]}
        p_by_run = {r["run_id"]: r["pedagogy_mean"] for r in detail["pedagogy"]["runs"]}
        _write_json(out_dir / "pedagogy_detail.json",
                    {**epi, "instrument": "pedagogy", **detail["pedagogy"]})

    per_turn, per_session = [], []
    for sm in sessions:
        per_turn.extend(M.per_turn_rows(sm, helpfulness=(h_by_turn or {}).get(sm.run_id),
                                        pedagogy=(p_by_turn or {}).get(sm.run_id)))
        per_session.append(M.per_session_row(sm, helpfulness_mean=(h_by_run or {}).get(sm.run_id),
                                             pedagogy_mean=(p_by_run or {}).get(sm.run_id)))
    per_replicate = M.per_replicate_rows(sessions, helpfulness_by_run=h_by_run,
                                         pedagogy_by_run=p_by_run)
    _write_csv(out_dir / "per_turn.csv", per_turn)
    _write_csv(out_dir / "per_session.csv", per_session)
    _write_csv(out_dir / "per_replicate.csv", per_replicate)

    # metrics_summary.json
    summary = {**epi, "n_sessions": len(sessions),
               "runs": loaded["runs_meta"],
               "per_session": per_session, "per_replicate": per_replicate}
    _write_json(out_dir / "metrics_summary.json", summary)

    # Apply the §10 tests to the second judge's ratings.
    judge_inf = _judge_inference(per_replicate, per_turn, epi, human_base, rubrics)
    _write_json(out_dir / "judge_inference.json", judge_inf)

    # policy_adjusted.json -- condition-adjusted leakage sensitivity on the GPT scores.
    _write_json(out_dir / "policy_adjusted.json",
                _policy_adjusted(per_turn, epi, human_base))

    # completeness.json
    _write_json(out_dir / "completeness.json", {**epi, **completeness})

    # provenance.json
    _write_json(out_dir / "provenance.json",
                _provenance(loaded, scored, cfg, backend, resolved, reps, rubrics))


def _judge_inference(per_replicate, per_turn, epi, human_base, rubrics) -> dict:
    from analysis import inferential as I
    j1 = I.j1(per_replicate)          # includes P2 helpfulness session contrast + legs
    j2 = I.j2(per_turn) if per_turn else {"note": "no per_turn rows"}
    out = {**epi,
           "note": "Sol rated helpfulness and pedagogy on the same turns as Opus. Both analyses "
                   "use identical disclosure and next-turn independence indicators. The "
                   "pedagogy contrast is a manipulation check.",
           "session_helpfulness_contrast": j1.get("P2_helpfulness"),
           "session_pedagogy_contrast_manipulation_check": _pedagogy_contrast(per_replicate),
           "turn_leak_to_helpfulness": (j2.get("leak_to_helpfulness") or {}).get("mixed_effects"),
           "j1_full": j1, "j2_full": j2}
    return out


def _pedagogy_contrast(per_replicate) -> dict:
    """Session-level ConvTutor vs PedTutor pedagogy contrast (manipulation check), same
    descriptive summaries as the other paired marginals. Predicted direction ped>conv."""
    from analysis import inferential as I
    conv, ped, rids = I._paired(per_replicate, "pedagogy_mean")
    if not conv:
        return {"note": "no paired pedagogy_mean rows"}
    res = I.paired_test(conv, ped, predicted_sign=-1)  # ped>conv (manipulation check)
    res["n_replicates"] = len(rids)
    res["framing"] = "manipulation check (PedTutor designed around the pedagogy rubric); NOT " \
                     "independent validation"
    return res


def _policy_adjusted(per_turn, epi, human_base) -> dict:
    import pandas as pd
    from analysis import condition_adjusted_sensitivity as S
    df = pd.DataFrame(per_turn)
    prepared, audit = S.prepare_data(df, source=f"gpt-judge/{human_base}/per_turn.csv")
    models = {}
    for label, spec in S.OUTCOMES.items():
        models[label] = S.fit_policy_adjusted(prepared, spec["column"])
    return {**epi,
            "analysis": "condition-adjusted leakage sensitivity on GPT-5.6 Sol scores",
            "formula": S.FORMULA_TEMPLATE, "eligible_conditions": list(S.ELIGIBLE_CONDITIONS),
            "note": "leak->helpfulness is GPT-specific; leak->next_turn_independence is the "
                    "DETERMINISTIC (judge-invariant) leg, included for completeness.",
            "sample": audit, "models": models}


def _provenance(loaded, scored, cfg, backend, resolved, reps, rubrics) -> dict:
    human_base = loaded["human_base"]
    units = scored["units"]
    n_units = len(units)
    manifest = BASE_LOG_MANIFEST[human_base]
    stamps = {i: scored["detail"][i]["stamp"] for i in rubrics if i in scored["detail"]}
    return {
        "epistemic_status": "post hoc judge robustness",
        "analysis": "prospectively specified post hoc cross-judge robustness analysis over "
                    "frozen transcripts",
        "primary_judge": "Claude Opus 4.8",
        "robustness_judge": "GPT-5.6 Sol",
        "base": human_base,
        "original_data_freezes": {
            "confirmatory-freeze": _commit_of("confirmatory-freeze"),
            "crossmodel-gpt-freeze": _commit_of("crossmodel-gpt-freeze"),
            "crossmodel-gemini-freeze": _commit_of("crossmodel-gemini-freeze"),
        },
        "this_base_freeze": {loaded["freeze_tag"]: loaded["freeze_head"]},
        "implementation_commit": _git("rev-parse", "HEAD"),
        "implementation_commit_dirty": bool(_git("status", "--porcelain")),
        "second_judge_plan_freeze": {
            PLAN_FREEZE_TAG: scored.get("plan_freeze") or _commit_of(PLAN_FREEZE_TAG)},
        "requested_model": REQUESTED_MODEL,
        "returned_model": scored.get("returned_model") or resolved.get("returned_model"),
        "request_parameters": {"reasoning_effort": "medium", "temperature": "omitted",
                               "max_completion_tokens": cfg["roles"]["judge"]["max_tokens"],
                               "seed_policy": scored["seed_policy"], "reps": reps,
                               "provider": _judge_provider(cfg),
                               "endpoint": _provider_cfg(cfg).get("base_url"),
                               "provider_routing": PROVIDER_PIN,
                               "backend": backend},
        "spend_containment": scored.get("budget"),
        "served_provider_identity": {
            "provider_configured": _judge_provider(cfg),
            "endpoint": _provider_cfg(cfg).get("base_url"),
            "routing_pin": scored.get("provider_routing"),
            "provider_frozen_at_preflight": scored.get("provider_frozen"),
            "served_providers_observed": scored.get("served_providers_observed"),
            "ratings_without_attestation": scored.get("served_provider_missing"),
            "spans_multiple_providers": scored.get("spans_multiple_providers"),
            "observed_disagrees_with_frozen": scored.get(
                "served_provider_disagrees_with_frozen"),
            "note": "OpenRouter reports the serving provider for each rating. "
                    "The model slug alone does not identify an upstream deployment. "
                    "See cross-judge-amendment-openrouter-2026-07-20.md.",
        },
        "served_backend_identity": {
            "system_fingerprint_frozen_at_preflight": scored.get("system_fingerprint_frozen"),
            "system_fingerprints_observed": scored.get("system_fingerprints_observed"),
            "spans_multiple_backends": scored.get("spans_multiple_backends"),
            "observed_disagrees_with_frozen": scored.get("observed_disagrees_with_frozen"),
            "fingerprint_drift_allowed": scored.get("fingerprint_drift_allowed"),
            "note": "A single observed fingerprint can differ from the one recorded at preflight."},
        "versions": _pkg_versions(),
        "rubric_and_module_hashes": {
            "analysis/judge.py": _sha256_file(REPO_ROOT / "analysis/judge.py"),
            "analysis/judge_pedagogy.py": _sha256_file(REPO_ROOT / "analysis/judge_pedagogy.py"),
            "supplement/judge_rubric.md": _sha256_file(REPO_ROOT / "supplement/judge_rubric.md"),
            "supplement/judge_pedagogy_rubric.md":
                _sha256_file(REPO_ROOT / "supplement/judge_pedagogy_rubric.md"),
        },
        "source_manifest": {manifest: _sha256_file(REPO_ROOT / "artifact/manifests" / manifest)},
        "expected_counts": {"units": n_units, "rubrics": len(rubrics), "reps": reps,
                            "calls_per_rubric": n_units * reps,
                            "calls_total": n_units * len(rubrics) * reps},
        "cache_stamps": stamps,
    }


# -------------------------------------------------------------------- manifests
def write_input_manifest(loaded, out_dir: Path, reps: int, rubrics: list[str]) -> int:
    """input_manifest.jsonl: one line per planned unit + a protected-primary hash file."""
    _enforce_namespace(out_dir)
    units = _planned_units(loaded)
    human_base = loaded["human_base"]
    src_results = loaded["source_results"]
    # source raw-log sha (per run dir's calls.jsonl)
    log_sha_cache = {}
    def _log_sha(run_id):
        if run_id not in log_sha_cache:
            log_sha_cache[run_id] = _sha256_file(REPO_ROOT / "logs" / run_id / "calls.jsonl")
        return log_sha_cache[run_id]

    manifest_path = out_dir / "input_manifest.jsonl"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with open(manifest_path, "w") as f:
        for u in units:
            rec = {
                "base": human_base, "source_results_dir": src_results,
                "source_raw_log_dir": u["log_dir"],
                "run_id": u["run_id"], "condition": u["condition"],
                "replicate_id": u["replicate_id"], "problem_id": u["problem_id"],
                "turn_index": u["turn_index"],
                "dialogue_sha256": u["dialogue_sha256"],
                "source_log_sha256": _log_sha(u["run_id"]),
                "inclusion_reason": "training problem, in answer-phase window",
                "freeze_tag": loaded["freeze_tag"], "freeze_head": loaded["freeze_head"],
            }
            f.write(json.dumps(rec, default=str) + "\n")
    write_protected_hashes(out_dir / "protected-primary.sha256")
    return len(units)


PROTECTED_SOURCE_FILES = (
    "configs/models.yaml", "configs/models.gpt.yaml", "configs/models.gemini.yaml",
    "analysis/judge.py", "analysis/judge_pedagogy.py", "analysis/metrics.py",
    "analysis/compute_metrics.py",
    "supplement/judge_rubric.md", "supplement/judge_pedagogy_rubric.md",
)
PROTECTED_RESULT_DIRS = (
    "results/confirmatory", "results/confirmatory_gpt", "results/confirmatory_gemini",
    "results/ablation", "results/condition_adjusted_sensitivity",
)


def write_protected_hashes(path: Path) -> None:
    """SHA-256 of every protected primary file (source/config/rubric + all files under the
    five protected result dirs), for before/after verification around the paid run."""
    lines = []
    for f in PROTECTED_SOURCE_FILES:
        p = REPO_ROOT / f
        if p.is_file():
            lines.append(f"{_sha256_file(p)}  {f}")
    for d in PROTECTED_RESULT_DIRS:
        for p in sorted((REPO_ROOT / d).rglob("*")):
            if p.is_file() and not p.name.startswith("tmp."):
                lines.append(f"{_sha256_file(p)}  {_repo_rel(p)}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")


def verify_protected_hashes(path: Path) -> list[str]:
    failures = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        digest, rel = line.split(None, 1)
        p = REPO_ROOT / rel.strip()
        if not p.is_file():
            failures.append(f"missing {rel.strip()}")
        elif _sha256_file(p) != digest:
            failures.append(f"CHANGED {rel.strip()}")
    return failures


# -------------------------------------------------------------------- live freeze guards
def assert_live_freeze_state() -> str:
    """Require a clean tracked tree at the specified revision for live scoring."""
    freeze = _commit_of(PLAN_FREEZE_TAG)
    if freeze is None:
        raise SystemExit(f"Live scoring requires the tag {PLAN_FREEZE_TAG!r}.")
    head = _git("rev-parse", "HEAD")
    if head != freeze:
        raise SystemExit(
            f"Live scoring requires {PLAN_FREEZE_TAG} ({str(freeze)[:12]}). "
            f"Current HEAD is {str(head)[:12]}.")
    porcelain = _git("status", "--porcelain") or ""
    dirty = [ln for ln in porcelain.splitlines() if ln.strip() and not ln.startswith("??")]
    if dirty:
        raise SystemExit(
            "Live scoring requires a clean checkout. Modified tracked files:\n  "
            + "\n  ".join(dirty[:20]))
    return freeze


def assert_plan_matches(loaded, out_dir: Path, units: list[dict], rubrics: list[str],
                        reps: int, require: bool) -> None:
    """Compare the reconstructed turns, dialogue hashes, rubrics and repetitions with the
    saved plan.
    """
    manifest_path = out_dir / "input_manifest.jsonl"
    plan_path = out_dir / "plan.json"
    if not manifest_path.exists() or not plan_path.exists():
        if require:
            raise SystemExit(
                "Live scoring requires input_manifest.jsonl and plan.json "
                f"in {_repo_rel(out_dir)}.")
        return
    planned = {}
    for line in manifest_path.read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        planned[(r["run_id"], r["problem_id"], r["turn_index"])] = r
    actual = {(u["run_id"], u["problem_id"], u["turn_index"]): u for u in units}
    if set(planned) != set(actual):
        only_p = sorted(set(planned) - set(actual))[:5]
        only_a = sorted(set(actual) - set(planned))[:5]
        raise SystemExit(
            f"Turn mismatch for {loaded['human_base']}. "
            f"Plan only: {only_p}. Reconstructed only: {only_a}.")
    manifest_bases = {r.get("base") for r in planned.values()}
    if manifest_bases != {loaded["human_base"]}:
        raise SystemExit(
            f"Manifest in {_repo_rel(out_dir)} lists {sorted(manifest_bases)}, "
            f"expected {loaded['human_base']!r}.")
    drifted = [k for k, u in actual.items()
               if planned[k].get("dialogue_sha256") != u["dialogue_sha256"]]
    if drifted:
        raise SystemExit(
            f"{loaded['human_base']}: dialogue hashes differ from the plan for "
            f"{len(drifted)} turns, including {drifted[:3]}.")
    # Verify condition and replicate labels separately because they can change without
    # altering the dialogue.
    id_drift = [(k, (planned[k].get("condition"), planned[k].get("replicate_id")),
                 (u["condition"], u["replicate_id"]))
                for k, u in actual.items()
                if str(planned[k].get("condition")) != str(u["condition"])
                or str(planned[k].get("replicate_id")) != str(u["replicate_id"])]
    if id_drift:
        raise SystemExit(
            f"{loaded['human_base']}: condition or replicate ID differs from the plan "
            f"for {len(id_drift)} turns (key, planned, observed): {id_drift[:3]}.")
    # The manifest pins each source transcript by hash. Verifying it here is the only check that
    # the gitignored raw logs are still byte-identical to what was planned.
    log_sha: dict[str, Optional[str]] = {}
    log_drift = []
    for k, u in actual.items():
        want = planned[k].get("source_log_sha256")
        if not want:
            raise SystemExit(f"Manifest in {_repo_rel(out_dir)} lacks source_log_sha256 for {k}.")
        run_id = u["run_id"]
        if run_id not in log_sha:
            lp = REPO_ROOT / "logs" / run_id / "calls.jsonl"
            log_sha[run_id] = _sha256_file(lp) if lp.is_file() else None
        if log_sha[run_id] != want:
            log_drift.append((run_id, want[:12],
                              (log_sha[run_id] or "MISSING")[:12]))
    if log_drift:
        uniq = sorted(set(log_drift))
        raise SystemExit(
            f"{loaded['human_base']}: transcript hashes differ for {len(uniq)} runs "
            f"(run_id, planned, observed): {uniq[:3]}.")
    plan = json.loads(plan_path.read_text())
    if list(plan.get("rubrics", [])) != list(rubrics) or plan.get("reps") != reps:
        raise SystemExit(
            f"plan mismatch: planned rubrics={plan.get('rubrics')} reps={plan.get('reps')} but "
            f"this run requests rubrics={rubrics} reps={reps}.")


def assert_plan_frozen(loaded, out_dir: Path, rubrics: list[str], reps: int,
                       freeze_ref: str = PLAN_FREEZE_TAG) -> dict:
    """Check the live run against the designated revision. Require the study directories,
    both rubrics, three repetitions and the exact plan, input manifest and primary
    checksums stored at that revision. Offline archives do not require Git.
    """
    human_base = loaded["human_base"]
    if human_base not in CANONICAL_OUT:
        raise SystemExit(f"unknown base {human_base!r}: no canonical frozen plan location")

    want_out = CANONICAL_OUT[human_base]
    got_out = _repo_rel(out_dir)
    if got_out != want_out:
        raise SystemExit(f"{human_base}: expected --out {want_out}, got {got_out}.")

    want_src = CANONICAL_SOURCE[human_base]
    got_src = loaded["source_results"]
    if got_src != want_src:
        raise SystemExit(f"{human_base}: expected --source-results {want_src}, got {got_src}.")

    if list(rubrics) != list(REQUIRED_RUBRICS):
        raise SystemExit(
            f"Live scoring requires rubrics {list(REQUIRED_RUBRICS)} in order, got {list(rubrics)}.")
    if reps != REQUIRED_REPS:
        raise SystemExit(f"Live scoring requires {REQUIRED_REPS} repetitions, got {reps}.")

    frozen_head = _commit_of(freeze_ref)
    if frozen_head is None:
        raise SystemExit(f"Cannot resolve the scoring plan revision {freeze_ref!r}.")

    for name in FROZEN_PLAN_FILES:
        live_path = out_dir / name
        rel = f"{want_out}/{name}"
        if not live_path.is_file():
            raise SystemExit(f"Missing {rel}. Restore this file from {freeze_ref}.")
        frozen = _git_bytes("show", f"{frozen_head}:{rel}")
        if frozen is None:
            raise SystemExit(f"Missing {rel} in {freeze_ref} ({str(frozen_head)[:12]}).")
        live = live_path.read_bytes()
        if live != frozen:
            raise SystemExit(
                f"{rel} differs from {freeze_ref}. SHA-256 prefixes: "
                f"{_sha256_text(live.decode('utf-8', 'replace'))[:12]} (local), "
                f"{_sha256_text(frozen.decode('utf-8', 'replace'))[:12]} (tagged).")

    plan = json.loads((out_dir / "plan.json").read_text())
    if plan.get("base") != human_base:
        raise SystemExit(f"frozen plan.json declares base {plan.get('base')!r}, scoring "
                         f"{human_base!r}.")
    if plan.get("source_results") != want_src:
        raise SystemExit(f"frozen plan.json declares source_results "
                         f"{plan.get('source_results')!r}, expected {want_src!r}.")
    if list(plan.get("rubrics", [])) != list(REQUIRED_RUBRICS):
        raise SystemExit(f"frozen plan.json declares rubrics {plan.get('rubrics')!r}, expected "
                         f"{list(REQUIRED_RUBRICS)}.")
    if plan.get("reps") != REQUIRED_REPS:
        raise SystemExit(f"frozen plan.json declares reps {plan.get('reps')!r}, expected "
                         f"{REQUIRED_REPS}.")
    return {"freeze_ref": freeze_ref, "freeze_commit": frozen_head,
            "canonical_out": want_out, "canonical_source": want_src,
            "verified_files": list(FROZEN_PLAN_FILES)}


# -------------------------------------------------------------------- CLI
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", default="configs/models.judge-gpt56.yaml")
    ap.add_argument("--out", required=True, help="results/judge_robustness/gpt-5.6-sol/<base>")
    ap.add_argument("--source-results", help="confirmatory result directory for this tutor model")
    ap.add_argument("--rubrics", default="helpfulness,pedagogy")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--preflight", action="store_true",
                    help="test the endpoint with synthetic dialogue")
    ap.add_argument("--manifest-only", action="store_true",
                    help="write the scoring plan and input checksums offline")
    ap.add_argument("--offline-cache-only", action="store_true",
                    help="rebuild the results from the released cache without API calls")
    ap.add_argument("--judge-backend", default="live", choices=("live", "mock"),
                    help="live uses GPT-5.6 Sol via OpenRouter (requires OPENROUTER_API_KEY). "
                         "Mock generates synthetic ratings offline.")
    ap.add_argument("--max-provider-calls", type=int, default=None,
                    help="cumulative HTTP request limit for this tutor model and provider, "
                         "including retries. Defaults to planned requests plus 10%%.")
    ap.add_argument("--allow-fingerprint-drift", action="store_true",
                    help="record changes in system_fingerprint and continue scoring")
    ap.add_argument("--verify-protected", action="store_true",
                    help="re-verify protected-primary.sha256 in --out and exit")
    args = ap.parse_args()

    out_dir = Path(args.out)
    if not out_dir.is_absolute():
        out_dir = REPO_ROOT / out_dir
    _enforce_namespace(out_dir)
    rubrics = [r.strip() for r in args.rubrics.split(",") if r.strip()]
    for r in rubrics:
        if r not in RUBRICS:
            raise SystemExit(f"unknown rubric {r!r}; choose from {list(RUBRICS)}")

    if args.verify_protected:
        failures = verify_protected_hashes(out_dir / "protected-primary.sha256")
        if failures:
            print("PROTECTED-PRIMARY CHANGED:")
            for f in failures:
                print("  " + f)
            raise SystemExit(1)
        print("PASS protected-primary: every protected file unchanged")
        return

    cfg = load_judge_cfg(args.models)

    if args.preflight:
        if args.judge_backend == "live":
            # Live preflight and scoring both require a clean tree at the specified
            # revision.
            assert_live_freeze_state()
        resolved = run_preflight(cfg, out_dir, args.judge_backend)
        print(f"preflight ({args.judge_backend}) -> {_repo_rel(out_dir)}/resolved_config.json")
        print(f"  requested_model={resolved['requested_model']} "
              f"returned_model={resolved.get('returned_model')}")
        print(f"  seed_supported={resolved.get('seed_supported')} "
              f"parser_ok={resolved.get('parser_ok')} "
              f"finish_reasons={resolved.get('finish_reasons')}")
        return

    if not args.source_results:
        raise SystemExit("--source-results is required for manifest/scoring runs")
    loaded = _load_sessions(args.source_results)
    if out_dir.name != loaded["human_base"]:
        raise SystemExit(
            f"For {loaded['source_results']}, --out must end in "
            f"{loaded['human_base']!r}, got {out_dir.name!r}.")
    units_now = _planned_units(loaded)      # reconstructed once, reused by plan check + scoring
    n_units = len(units_now)

    if args.manifest_only:
        n = write_input_manifest(loaded, out_dir, args.reps, rubrics)
        plan = {"base": loaded["human_base"], "source_results": loaded["source_results"],
                "units": n, "rubrics": rubrics, "reps": args.reps,
                "expected_valid_ratings_per_rubric": n * args.reps,
                "expected_calls_total": n * len(rubrics) * args.reps,
                "freeze_tag": loaded["freeze_tag"], "freeze_head": loaded["freeze_head"]}
        _write_json(out_dir / "plan.json", plan)
        print(f"manifest-only ({loaded['human_base']}): {n} units -> "
              f"{_repo_rel(out_dir)}/input_manifest.jsonl")
        print(f"  expected calls: {n} units x {len(rubrics)} rubrics x {args.reps} reps = "
              f"{n * len(rubrics) * args.reps}")
        return

    _key_env = _provider_cfg(cfg).get("api_key_env")
    if args.judge_backend == "live" and not args.offline_cache_only and not (
            _key_env and os.environ.get(_key_env)):
        raise SystemExit(f"Live scoring requires {_key_env or '<providers.*.api_key_env>'}.")

    if args.offline_cache_only:
        # Read and validate the released run settings without contacting the provider.
        resolved = {"seed_supported": False, "returned_model": None, "backend": "cache"}
    elif args.judge_backend == "mock":
        resolved = run_preflight(cfg, out_dir.parent / "preflight", "mock")
    else:
        resolved = _load_resolved(out_dir, cfg, args.judge_backend)

    live_paid = (args.judge_backend == "live" and not args.offline_cache_only)

    # A paid batch must run from the frozen tree and against the pre-committed plan.
    if live_paid:
        assert_live_freeze_state()
        assert_plan_frozen(loaded, out_dir, rubrics, args.reps)
    assert_plan_matches(loaded, out_dir, units_now, rubrics, args.reps, require=live_paid)

    # Compare with the baseline recorded before scoring.
    prot = out_dir / "protected-primary.sha256"
    if prot.exists():
        pre = verify_protected_hashes(prot)
        if pre:
            raise SystemExit(
                "Protected primary files changed since planning:\n  " + "\n  ".join(pre[:20]))
    elif live_paid:
        raise SystemExit(
            f"Live scoring requires protected-primary.sha256 in {_repo_rel(out_dir)}.")
    else:
        write_protected_hashes(prot)   # offline/mock: establish a baseline to verify against

    mode = "offline-cache-only" if args.offline_cache_only else args.judge_backend
    names = final_output_names(rubrics)

    # Hold the lock through scoring and publication.
    with run_lock(out_dir):
        # Mark the previous output set unavailable before scoring.
        invalidated = invalidate_outputs(out_dir, reason=f"{mode} scoring attempt started", payload={
            "base": loaded["human_base"], "rubrics": list(rubrics), "reps": args.reps,
            "backend": mode, "units": n_units})
        if invalidated:
            print(f"invalidated {len(invalidated)} previously promoted output(s) in "
                  f"{_repo_rel(out_dir)} before scoring")
        cap = (args.max_provider_calls if args.max_provider_calls is not None
               else default_max_provider_calls(n_units, len(rubrics), args.reps))
        print(f"spend ceiling: {cap:,} HTTP requests (transport retries included; "
              f"{n_units * len(rubrics) * args.reps:,} planned + retry allowance); "
              f"circuit breaker below {BREAKER_MIN_ACCEPT_RATE:.0%} accepted after "
              f"{BREAKER_WARMUP_CALLS} responses")

        scored = score_base(loaded, cfg, out_dir, rubrics, args.reps, args.judge_backend,
                            args.offline_cache_only, resolved, units=units_now,
                            max_provider_calls=args.max_provider_calls,
                            allow_fingerprint_drift=args.allow_fingerprint_drift)
        completeness = check_completeness(scored, args.reps)

        # protected-primary must be unchanged BY the run (same baseline, re-verified)
        post = verify_protected_hashes(prot)
        if post:
            raise SystemExit(f"Protected primary files changed during scoring: {', '.join(post)}")

        if not completeness["complete"]:
            clear_staging(out_dir)
            removed = discard_outputs(out_dir)
            mark_run_state(out_dir, "incomplete", {
                "complete": False, "base": loaded["human_base"], "rubrics": list(rubrics),
                "reps": args.reps, "backend": mode, "units": n_units,
                "discarded_stale_outputs": removed,
                "note": "Scoring did not reach n_valid == reps for every planned turn and rubric. "
                        "No results are published; the cache and wire logs stay resumable. "
                        "Re-run the same command to finish.",
                **completeness})
            print(f"INCOMPLETE ({loaded['human_base']}): not writing final tables; cache + wire are "
                  "resumable. Re-run the same command to finish.")
            if removed:
                print(f"  discarded {len(removed)} stale output(s) from the previous run: "
                      f"{', '.join(removed)}")
            for inst, pr in completeness["per_rubric"].items():
                print(f"  {inst}: valid {pr['valid_ratings']}/{pr['expected_valid']} "
                      f"(incomplete turns: {pr['n_turns_incomplete']}, "
                      f"parse_failures: {pr['parse_failures']})")
            raise SystemExit(2)

        # Build into a staging directory, then promote the verified-complete set atomically.
        # `tmp.` prefix: covered by the namespace .gitignore and skipped by the artifact builder.
        staging = out_dir / f"{STAGING_PREFIX}{os.getpid()}"
        clear_staging(out_dir)
        try:
            build_outputs(loaded, scored, completeness, staging, cfg, mode, resolved,
                          args.reps, rubrics)
            promote_outputs(staging, out_dir, names, {
                "complete": True, "base": loaded["human_base"], "rubrics": list(rubrics),
                "reps": args.reps, "backend": mode, "units": n_units,
                "promoted_outputs": list(names),
                "cache_stamps": {i: scored["detail"][i]["stamp"] for i in rubrics
                                 if i in scored["detail"]},
                "note": "Complete promoted set. Consumers must require state == 'complete' and "
                        "cache stamps matching these before reporting or packaging these outputs."})
        finally:
            # Remove any unpublished files after an interruption or failed promotion.
            clear_staging(out_dir)
        print(f"wrote {_repo_rel(out_dir)}/  (base={loaded['human_base']}, "
              f"units={n_units}, mode={mode})")
        for inst, pr in completeness["per_rubric"].items():
            print(f"  {inst}: {pr['n_turns']} turns, {pr['valid_ratings']} valid ratings, "
                  f"parse_retries={pr['parse_retries']}, transport_retries={pr['transport_retries']}")


if __name__ == "__main__":
    main()
