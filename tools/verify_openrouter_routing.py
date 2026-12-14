"""Check the OpenRouter route used for the second judge.

This live probe uses OPENROUTER_API_KEY and writes routing_verification.json
and routing_verification.log in the judge preflight directory.
"""
from __future__ import annotations

import datetime as _dt
import json
import os
import re
import sys
import time
from pathlib import Path

import openai

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "results/judge_robustness/gpt-5.6-sol/preflight"
OUT_JSON = OUT_DIR / "routing_verification.json"
OUT_LOG = OUT_DIR / "routing_verification.log"

BASE_URL = "https://openrouter.ai/api/v1"
SLUG = "openai/gpt-5.6-sol"
PACE = 1.5

# Compare against the route specified in the amendment.
FROZEN_PIN = {"provider": {"order": ["openai"], "allow_fallbacks": False}}

_lines: list[str] = []
_records: list[dict] = []


def say(s: str = "") -> None:
    print(s)
    _lines.append(s)


def _now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def ask(client, label, extra=None, prompt="Reply with the single word: ok", max_tok=16, effort=None, retry=True):
    """One probe call. Returns (served_provider, returned_model, usage, error)."""
    kw = dict(model=SLUG, messages=[{"role": "user", "content": prompt}],
              max_completion_tokens=max_tok)
    if extra:
        kw["extra_body"] = extra
    if effort:
        kw["reasoning_effort"] = effort
    rec = {"label": label, "utc": _now(), "extra_body": extra, "reasoning_effort": effort}
    try:
        r = client.chat.completions.create(**kw)
        d = r.model_dump()
        u = d.get("usage") or {}
        det = u.get("completion_tokens_details") or {}
        out = (d.get("provider"), d.get("model"),
               {"prompt": u.get("prompt_tokens"), "completion": u.get("completion_tokens"),
                "reasoning": det.get("reasoning_tokens")}, None)
        rec.update(served_provider=out[0], returned_model=out[1], usage=out[2],
                   response_id=d.get("id"), error=None)
    except openai.AuthenticationError as e:
        msg = _scrub(str(e))
        if retry and "missing authentication header" in msg.lower():
            rec.update(error=f"TRANSIENT-AUTH: {msg[:160]}")
            _records.append(rec)
            say(f"{label} returned an authentication error. Retrying once after 10 seconds.")
            time.sleep(10)
            return ask(client, label + " (retry)", extra, prompt, max_tok, effort, retry=False)
        say(f"Authentication failed during {label}: {msg[:160]}")
        _records.append(dict(rec, error=f"FATAL-AUTH: {msg[:200]}"))
        _flush()
        sys.exit(2)
    except Exception as e:  # noqa: BLE001
        out = (None, None, None, f"{type(e).__name__}: {_scrub(str(e))[:200]}")
        rec.update(served_provider=None, returned_model=None, usage=None, error=out[3],
                   status_code=getattr(e, "status_code", None))
    _records.append(rec)
    return out


_ACCOUNT_HANDLE = re.compile(
    r"\b(?:user|org|organization|account|proj|project|team)[-_][A-Za-z0-9]{12,}\b")


def _scrub(text: str) -> str:
    """Remove provider account identifiers from recorded errors."""
    return _ACCOUNT_HANDLE.sub("<redacted-account-handle>", text)


def _flush() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(
        {"purpose": "OpenRouter routing checks (cross-judge-amendment-openrouter-2026-07-20.md)",
         "utc": _now(), "base_url": BASE_URL, "model_slug": SLUG,
         "frozen_pin": FROZEN_PIN, "calls": _records, "verdicts": VERDICTS},
        indent=2) + "\n")
    OUT_LOG.write_text("\n".join(_lines) + "\n")


VERDICTS: dict[str, object] = {}


def verdict(name, ok, detail):
    VERDICTS[name] = {"pass": bool(ok), "detail": detail}
    say(f"  {'PASS' if ok else '**FAIL**'}  {name}: {detail}")


def main():
    _lines.clear()
    _records.clear()
    VERDICTS.clear()
    key = os.getenv("OPENROUTER_API_KEY", "").strip()
    if not key:
        sys.exit("OPENROUTER_API_KEY is not set")
    client = openai.OpenAI(base_url=BASE_URL, api_key=key, max_retries=0)

    say(f"OpenRouter routing verification {_now()} {SLUG}")
    default, _, _, error = ask(client, "precondition-unpinned")
    verdict("auth_precondition", error is None, error or f"default provider {default!r}")
    if error:
        _flush()
        sys.exit(1)

    def probe(label, route, **kwargs):
        time.sleep(PACE)
        return ask(client, label, route, **kwargs)

    providers = []
    for i in range(3):
        provider, _, _, error = probe(f"frozen-pin-{i+1}", FROZEN_PIN)
        providers.append(provider if not error else error)
    stable = providers == ["OpenAI"] * 3
    verdict("frozen_pin_stable", stable, f"OpenAI requests returned {providers}")

    azure, _, _, error = probe("positive-control-azure",
        {"provider": {"order": ["azure"], "allow_fallbacks": False}})
    verdict("order_selects_provider", stable and azure == "Azure",
            error or f"Azure request returned {azure!r}")

    invalid = ["definitely-not-a-provider"]
    _, _, _, error = probe("negative-control-bogus",
        {"provider": {"order": invalid, "allow_fallbacks": False}})
    refused = _records[-1].get("status_code") == 404
    verdict("bogus_tag_refused", refused, error or "Invalid provider accepted")

    provider, _, _, error = probe("miscase-OpenAI",
        {"provider": {"order": ["OpenAI"], "allow_fallbacks": False}})
    say(f"Mixed-case provider tag returned {error or provider!r}")

    provider, _, _, error = probe("bogus-with-fallbacks",
        {"provider": {"order": invalid, "allow_fallbacks": True}})
    verdict("allow_fallbacks_is_load_bearing", refused and bool(provider),
            error or f"Fallback provider {provider!r}")

    prompt = ("A rope burns unevenly in exactly 60 minutes. Using two such ropes and a lighter, "
              "measure exactly 45 minutes. Explain the reasoning step by step.")
    counts = {}
    for level in ("minimal", "high"):
        _, _, usage, error = probe(f"reasoning-{level}", FROZEN_PIN,
                                   prompt=prompt, max_tok=256, effort=level)
        counts[level] = (usage or {}).get("reasoning")
    increased = (all(isinstance(n, int) for n in counts.values())
                 and counts["high"] > counts["minimal"])
    verdict("reasoning_effort_honored", increased, f"Reasoning tokens {counts}")
    passed = sum(v["pass"] for v in VERDICTS.values())
    say(f"{passed}/{len(VERDICTS)} checks passed")
    _flush()


if __name__ == "__main__":
    main()
