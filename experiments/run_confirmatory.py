"""Collect paired algebra tutoring sessions for one tutor model.

Within each replicate the three conditions share a seed. Every model call records
its condition and replicate ID. A live run requires a clean checkout at the
specified revision. Completed sessions are skipped when the same command resumes.

Use --status to inspect progress without calling any models. See
experiments/RUN.md for preflight, provider credentials and scoring. Descriptive
ablations use separate condition names and the primary Sonnet configuration.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from agents.config import load_models_config  # noqa: E402
from agents.logging_utils import RunLogger  # noqa: E402
from agents.model_client import ModelClient  # noqa: E402
from protocol.full_session import run_full_session  # noqa: E402
from protocol.session import load_problems  # noqa: E402

CONDITIONS = ("cold", "conv", "ped")

# Sonnet ablations share the primary seed schedule. ConvTutor varies the prompt
# and PedTutor omits one node per variant.
ABLATION_SPECS = {
    "conv_socratic":        ("conv",    "configs/conv_socratic.yaml"),
    "conv_no_final_answer": ("conv",    "configs/conv_no_final_answer.yaml"),
    "ped_no_gate":          ("ped_var", "configs/ped_no_gate.yaml"),
    "ped_no_tracker":       ("ped_var", "configs/ped_no_tracker.yaml"),
    "ped_no_cascade":       ("ped_var", "configs/ped_no_cascade.yaml"),
}
ABLATION_CONDITIONS = tuple(ABLATION_SPECS)
ABLATION_FREEZE_TAG = "ablation-freeze"

LOGS_DIR = REPO_ROOT / "logs"


class TaggingClient(ModelClient):
    """Attach the run's condition, replicate and optional tutor model tag to each call."""

    def __init__(self, models_cfg, backend, logger, base_tags):
        super().__init__(models_cfg=models_cfg, backend=backend, logger=logger)
        self._base_tags = dict(base_tags)

    def complete(self, role, system, messages, seed, tags=None, mock_meta=None):
        merged = {**(tags or {}), **self._base_tags}
        return super().complete(role, system, messages, seed,
                                tags=merged, mock_meta=mock_meta)


def git_state(repo_root: Path) -> dict:
    """Record HEAD and all changes visible to git status, including untracked files."""
    def _git(*a):
        return subprocess.run(["git", "-C", str(repo_root), *a],
                              capture_output=True, text=True)

    head = _git("rev-parse", "HEAD")
    if head.returncode != 0:
        return {"head": None, "dirty": True, "porcelain": "(not a git repository)"}
    porc = _git("status", "--porcelain")
    out = porc.stdout
    return {"head": head.stdout.strip(), "dirty": bool(out.strip()), "porcelain": out}


def resolve_freeze_commit(arg_commit, repo_root: Path, default_tag: str = "confirmatory-freeze"):
    """Resolve the revision from the command line, FREEZE_COMMIT or the run's Git tag."""
    if arg_commit and arg_commit.strip():
        return arg_commit.strip()
    env = (os.environ.get("FREEZE_COMMIT") or "").strip()
    if env:
        return env
    tag = subprocess.run(["git", "-C", str(repo_root), "rev-parse", default_tag],
                         capture_output=True, text=True)
    if tag.returncode == 0 and tag.stdout.strip():
        return tag.stdout.strip()
    return None


def check_freeze(state: dict, expected_commit, enforce: bool) -> dict:
    """Record the Git revision and require a clean checkout at that revision for live runs."""
    head, dirty = state["head"], state["dirty"]
    # Accept abbreviated commit IDs with at least seven characters.
    matches = (expected_commit is not None and head is not None
               and len(expected_commit) >= 7
               and (head == expected_commit or head.startswith(expected_commit)))
    at_freeze = bool(matches) and not dirty
    meta = {"head": head, "dirty": dirty, "expected_commit": expected_commit,
            "at_freeze_commit": at_freeze, "enforced": enforce,
            "checked_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    if not enforce:
        return meta
    if dirty:
        raise SystemExit(
            "Live collection requires a clean working tree. Pending changes:\n"
            + state["porcelain"])
    if expected_commit is None:
        raise SystemExit(
            "No freeze commit found. Pass --freeze-commit <hash> or set FREEZE_COMMIT.")
    if not matches:
        raise SystemExit(
            f"Expected revision {expected_commit}, found HEAD {head}. "
            "Check out the specified revision before running the experiment.")
    return meta


def missing_provider_keys(models_cfg: dict, roles) -> list:
    """List each role, provider and missing API key variable."""
    out = []
    providers = models_cfg.get("providers") or {}
    for role in roles:
        spec = models_cfg["roles"][role]
        provider = spec.get("provider") or models_cfg.get("provider") or "anthropic"
        env = (providers.get(provider, {}).get("api_key_env")
               or ("ANTHROPIC_API_KEY" if provider == "anthropic" else ""))
        if env and not os.environ.get(env):
            out.append((role, provider, env))
    return out


PRIMARY_MODELS = "configs/models.yaml"


def tutor_only_drift(base_cfg: dict, primary_cfg: dict) -> list:
    """Check that changing the tutor preserves the student, judge and sampling budget."""
    drift = []
    broles, proles = base_cfg.get("roles", {}), primary_cfg.get("roles", {})
    for role in ("student", "judge"):
        if broles.get(role) != proles.get(role):
            drift.append(f"roles.{role} differs from the primary")
    bprov, pprov = base_cfg.get("providers") or {}, primary_cfg.get("providers") or {}
    for role in ("student", "judge"):
        name = (broles.get(role, {}).get("provider")
                or base_cfg.get("provider") or "anthropic")
        if bprov.get(name) != pprov.get(name):
            drift.append(f"providers.{name} (used by {role}) differs from the primary")
    bt, pt = broles.get("tutor", {}), proles.get("tutor", {})
    for k in ("temperature", "max_tokens"):
        if bt.get(k) != pt.get(k):
            drift.append(f"roles.tutor.{k} differs from the primary")
    if base_cfg.get("backend") != primary_cfg.get("backend"):
        drift.append("global backend differs from the primary")
    return drift


# Command-line options can change the protocol even at the same Git revision.
REGISTERED_PROTOCOL = {
    "domain": "domain/algebra/problems.yaml",
    "conditions": ["cold", "conv", "ped"],
    "replicates": 10,
    "base_seed": 0,
    "max_train_turns": 4,
}


def protocol_knob_drift(args, conds: list) -> list:
    """List deviations from the registered cross-model protocol."""
    drift = []
    if args.domain != REGISTERED_PROTOCOL["domain"]:
        drift.append(f"--domain {args.domain!r} != {REGISTERED_PROTOCOL['domain']!r}")
    if conds != REGISTERED_PROTOCOL["conditions"]:
        drift.append(f"--conditions {conds} != {REGISTERED_PROTOCOL['conditions']}")
    if args.replicates != REGISTERED_PROTOCOL["replicates"]:
        drift.append(f"--replicates {args.replicates} != {REGISTERED_PROTOCOL['replicates']}")
    if args.base_seed != REGISTERED_PROTOCOL["base_seed"]:
        drift.append(f"--base-seed {args.base_seed} != {REGISTERED_PROTOCOL['base_seed']}")
    if args.max_train_turns != REGISTERED_PROTOCOL["max_train_turns"]:
        drift.append(f"--max-train-turns {args.max_train_turns} != "
                     f"{REGISTERED_PROTOCOL['max_train_turns']}")
    return drift


def ablation_protocol_drift(args, conds: list) -> list:
    """Check the Sonnet variants against the primary configuration and seed schedule."""
    drift = []
    bad = [c for c in conds if c not in ABLATION_CONDITIONS]
    if bad:
        drift.append(f"conditions {bad} are not pre-registered ablation conditions "
                     f"({list(ABLATION_CONDITIONS)})")
    if args.models != PRIMARY_MODELS:
        drift.append(f"--models {args.models!r} != {PRIMARY_MODELS!r} (Sonnet ablations)")
    if args.domain != REGISTERED_PROTOCOL["domain"]:
        drift.append(f"--domain {args.domain!r} != {REGISTERED_PROTOCOL['domain']!r}")
    if args.replicates != REGISTERED_PROTOCOL["replicates"]:
        drift.append(f"--replicates {args.replicates} != {REGISTERED_PROTOCOL['replicates']}")
    if args.base_seed != REGISTERED_PROTOCOL["base_seed"]:
        drift.append(f"--base-seed {args.base_seed} != {REGISTERED_PROTOCOL['base_seed']}")
    if args.max_train_turns != REGISTERED_PROTOCOL["max_train_turns"]:
        drift.append(f"--max-train-turns {args.max_train_turns} != "
                     f"{REGISTERED_PROTOCOL['max_train_turns']}")
    return drift


def cell_meta_mismatch(d: Path, expected: dict, require_present=()) -> str | None:
    """Return the first mismatch between a saved session and the requested run.

    Cross-model runs require base and tutor_model. Older primary sessions omit both.
    """
    try:
        m = json.loads((d / "confirmatory_meta.json").read_text())
    except (ValueError, OSError):
        return "unreadable confirmatory_meta.json"
    for k in ("condition", "replicate_id", "seed", "backend", "max_train_turns",
              "models_config", "base", "tutor_model"):
        if k in expected and k not in m and k in require_present:
            return f"{k}: missing from recorded meta (expected {expected.get(k)!r})"
        if k in m and k in expected and m.get(k) != expected.get(k):
            return f"{k}: recorded {m.get(k)!r} != current {expected.get(k)!r}"
    rec_head = (m.get("freeze") or {}).get("head")
    want = expected.get("freeze_head")
    if want and rec_head and not (rec_head == want or rec_head.startswith(want)
                                  or want.startswith(rec_head)):
        return f"freeze head: recorded {rec_head!r} != current {want!r}"
    return None


def cell_run_id(base_seed: int, cond: str, r: int, base: str = "",
                ablation: bool = False) -> str:
    """Give each session a stable log directory across restarts."""
    if ablation:
        prefix = "abl-"
    else:
        prefix = f"conf-{base}-" if base else "conf-"
    return f"{prefix}s{base_seed}-{cond}-r{r}"


def cell_dir(base_seed: int, cond: str, r: int, base: str = "",
             ablation: bool = False) -> Path:
    return LOGS_DIR / cell_run_id(base_seed, cond, r, base, ablation)


def cell_complete(d: Path) -> bool:
    """Check the call log, session result and final metadata before skipping a session."""
    calls = d / "calls.jsonl"
    if not (calls.exists() and calls.stat().st_size > 0):
        return False
    if not (d / "full_session_result.json").exists():
        return False
    meta = d / "confirmatory_meta.json"
    if not meta.exists():
        return False
    try:
        m = json.loads(meta.read_text())
    except (ValueError, OSError):
        return False
    return bool(m.get("condition")) and m.get("replicate_id") is not None


def plan_cells(conds, replicates: int, base_seed: int, base: str = "",
               ablation: bool = False) -> list[dict]:
    """Pair conditions by assigning the same seed to each session in a replicate."""
    cells = []
    for r in range(replicates):
        for cond in conds:
            cells.append({"condition": cond, "replicate": r,
                          "seed": base_seed + r,
                          "run_id": cell_run_id(base_seed, cond, r, base, ablation)})
    return cells


def build_tutor(cond: str, client):
    """Load the selected policy. The cold condition needs no tutor dependencies."""
    if cond == "cold":
        return None
    if cond == "conv":
        from agents.conv_tutor import ConvTutor
        return ConvTutor(client)
    if cond == "ped":
        from agents.ped_tutor import PedTutor
        return PedTutor(client)
    spec = ABLATION_SPECS.get(cond)
    if spec is None:
        raise SystemExit(f"unknown condition {cond!r} "
                         f"(expected {'|'.join(CONDITIONS)} or an ablation: "
                         f"{'|'.join(ABLATION_CONDITIONS)})")
    kind, cfg = spec
    if kind == "conv":
        from agents.conv_tutor import ConvTutor
        return ConvTutor(client, config_path=cfg)
    if kind == "ped_var":
        from agents.ped_ablations import PedTutorVariant
        return PedTutorVariant(client, config_path=cfg)
    raise SystemExit(f"unknown ablation agent kind {kind!r} for condition {cond!r}")


def run_cell(cell: dict, problems, models_cfg, backend: str, max_train_turns: int,
             freeze_meta: dict, models_path: str, base: str = "") -> dict:
    """Run one session, replacing partial logs from any interrupted attempt."""
    cond, r, seed, run_id = (cell["condition"], cell["replicate"],
                             cell["seed"], cell["run_id"])
    d = LOGS_DIR / run_id
    if d.exists():
        shutil.rmtree(d)

    logger = RunLogger(run_id)
    base_tags = {"condition": cond, "replicate_id": r}
    if base:
        base_tags["base"] = base
    client = TaggingClient(models_cfg=models_cfg, backend=backend, logger=logger,
                           base_tags=base_tags)
    tutor = build_tutor(cond, client)

    res = run_full_session(problems, client, tutor=tutor, seed=seed,
                           condition=cond, max_train_turns=max_train_turns)
    logger.write_json("full_session_result.json", asdict(res))
    # cell_complete() checks this file, so write it only after the session result.
    meta = {
        "run_id": run_id, "condition": cond, "replicate_id": r, "seed": seed,
        "backend": backend, "max_train_turns": max_train_turns,
        "models_config": models_path, "freeze": freeze_meta,
        "written_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    if base:
        meta["base"] = base
        meta["tutor_model"] = (models_cfg.get("roles", {}).get("tutor", {}) or {}).get("model")
    logger.write_json("confirmatory_meta.json", meta)
    print(f"  {cond:5s} r{r:<2d} seed={seed} -> logs/{run_id}/  "
          f"items={len(res.items)} calls={logger._call_seq} "
          f"total_tokens={res.total_tokens} tutor_calls={res.n_model_calls}")
    return {"run_id": run_id, "calls": logger._call_seq, "total_tokens": res.total_tokens}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--replicates", type=int, default=10,
                    help="replicates per condition (default 10)")
    ap.add_argument("--base-seed", type=int, default=0,
                    help="replicate r uses base-seed + r for all conditions")
    ap.add_argument("--base", default="",
                    help="tutor model label for cross-model runs (e.g. gpt or gemini). "
                         "Omit for the primary Sonnet model.")
    ap.add_argument("--conditions", default="cold,conv,ped")
    ap.add_argument("--domain", default="domain/algebra/problems.yaml")
    ap.add_argument("--models", default="configs/models.yaml")
    ap.add_argument("--backend", default="live", choices=("live", "mock"),
                    help="live calls the providers at the specified revision. "
                         "mock generates synthetic sessions offline.")
    ap.add_argument("--max-train-turns", type=int, default=4,
                    help="visible tutor turns per training problem (default 4)")
    ap.add_argument("--freeze-commit", default=None,
                    help="Git revision required for live collection. Defaults to "
                         "FREEZE_COMMIT, then the confirmatory-freeze or ablation-freeze tag.")
    ap.add_argument("--status", action="store_true",
                    help="list completed and missing sessions without making model calls")
    ap.add_argument("--force", action="store_true",
                    help="replace existing sessions and their logs (mock runs only)")
    args = ap.parse_args()

    conds = [c.strip() for c in args.conditions.split(",") if c.strip()]
    # Ablations use separate logs and reuse the primary sessions as baselines.
    is_ablation = any(c in ABLATION_CONDITIONS for c in conds)
    known = set(CONDITIONS) | set(ABLATION_CONDITIONS)
    for c in conds:
        if c not in known:
            raise SystemExit(f"unknown condition {c!r} (expected {'|'.join(CONDITIONS)} "
                             f"or an ablation: {'|'.join(ABLATION_CONDITIONS)})")
    if is_ablation:
        non_abl = [c for c in conds if c not in ABLATION_CONDITIONS]
        if non_abl:
            raise SystemExit(
                f"Run primary conditions {non_abl} separately from ablation conditions.")
        if args.base:
            raise SystemExit(
                "Ablations use the primary Sonnet model. Omit --base.")
    # The model label becomes part of the log directory name.
    if args.base and not re.fullmatch(r"[a-z0-9]([a-z0-9-]*[a-z0-9])?", args.base):
        raise SystemExit(
            f"--base {args.base!r} must be a lowercase slug [a-z0-9-] starting and "
            "ending alphanumeric (e.g. 'gpt', 'gemini', 'gpt-4o').")
    cells = plan_cells(conds, args.replicates, args.base_seed, args.base, is_ablation)

    label = "ablation" if is_ablation else "confirmatory"
    done = [c for c in cells if cell_complete(LOGS_DIR / c["run_id"])]
    todo = cells if args.force else [c for c in cells if c not in done]

    if args.status:
        print(f"{label} grid: {len(conds)} conditions x {args.replicates} replicates "
              f"= {len(cells)} cells (base_seed={args.base_seed})")
        print(f"  complete: {len(done)}   missing: {len(cells) - len(done)}")
        for c in cells:
            mark = "done" if c in done else "missing"
            print(f"    [{mark:7s}] {c['run_id']}")
        return

    if args.force and args.backend == "live":
        raise SystemExit(
            "--force would overwrite completed live sessions. Omit it to resume collection.")

    state = git_state(REPO_ROOT)
    default_tag = ABLATION_FREEZE_TAG if is_ablation else "confirmatory-freeze"
    expected = resolve_freeze_commit(args.freeze_commit, REPO_ROOT, default_tag)
    enforce = (args.backend == "live")
    freeze_meta = check_freeze(state, expected, enforce=enforce)
    if not enforce:
        print("Mock run with synthetic replies. The Git revision is recorded but unrestricted.")
        print(f"    git: head={freeze_meta['head']} dirty={freeze_meta['dirty']} "
              f"at_freeze_commit={freeze_meta['at_freeze_commit']}")
    else:
        print(f"Verified clean checkout at {freeze_meta['head']}")

    models_cfg = load_models_config(args.models)
    if args.backend == "live":
        needs_tutor = any(c != "cold" for c in conds)
        roles = ["student"] + (["tutor"] if needs_tutor else [])
        miss = missing_provider_keys(models_cfg, roles)
        if miss:
            raise SystemExit(
                "Missing credentials for live collection. See experiments/RUN.md.\n"
                + "\n".join(f"  {r} ({p}) needs ${e}" for r, p, e in miss))

    tutor_model_now = (models_cfg.get("roles", {}).get("tutor", {}) or {}).get("model")
    if args.base:
        drift = tutor_only_drift(models_cfg, load_models_config(PRIMARY_MODELS))
        if drift:
            raise SystemExit(
                f"Cross-model settings in {args.models} differ from {PRIMARY_MODELS}:\n  - "
                + "\n  - ".join(drift))
        if enforce:
            kdrift = protocol_knob_drift(args, conds)
            if kdrift:
                raise SystemExit(
                    f"Settings differ from the registered protocol for {args.base}:\n  - "
                    + "\n  - ".join(kdrift))

    if is_ablation and enforce:
        adrift = ablation_protocol_drift(args, conds)
        if adrift:
            raise SystemExit(
                "Settings differ from the registered Sonnet ablation protocol:\n  - "
                + "\n  - ".join(adrift))

    # Check completed sessions before resuming a partially collected batch.
    expected_base = args.base or None
    require_present = ("base", "tutor_model") if args.base else ()
    stale = []
    for c in done:
        exp = {"condition": c["condition"], "replicate_id": c["replicate"], "seed": c["seed"],
               "backend": args.backend, "max_train_turns": args.max_train_turns,
               "models_config": args.models, "base": expected_base,
               "tutor_model": tutor_model_now}
        if enforce:
            exp["freeze_head"] = freeze_meta.get("head")
        reason = cell_meta_mismatch(LOGS_DIR / c["run_id"], exp, require_present=require_present)
        if reason:
            stale.append((c["run_id"], reason))
    if stale:
        raise SystemExit(
            "Cannot resume. The following sessions used different settings:\n"
            + "\n".join(f"  {rid}: {why}" for rid, why in stale))

    problems = load_problems(args.domain)

    print(f"{label}: {args.replicates} replicate(s) x {conds} "
          f"(models={args.models}, backend={args.backend}, "
          f"base={args.base or ('ablation' if is_ablation else '(primary)')}, "
          f"max_train_turns={args.max_train_turns})")
    if done and not args.force:
        print(f"Resuming with {len(done)} completed sessions and {len(todo)} remaining.")

    for cell in todo:
        run_cell(cell, problems, models_cfg, args.backend, args.max_train_turns,
                 freeze_meta, args.models, args.base)

    n_done = sum(1 for c in cells if cell_complete(LOGS_DIR / c["run_id"]))
    print(f"\ndone: {n_done}/{len(cells)} cells complete.")
    if not cells or n_done != len(cells):
        return

    judge_flags = "--judge-helpfulness --judge-pedagogy"
    if args.backend == "mock":
        judge_flags += " --judge-backend mock"
    if is_ablation:
        # The pooled turn-level analysis assumes only the primary policies.
        abl_globs = " ".join(f"logs/abl-s{args.base_seed}-{c}-r*" for c in conds)
        base_globs = " ".join(f"logs/conf-s{args.base_seed}-{c}-r*" for c in ("conv", "ped", "cold"))
        out = f"reproduced/{args.backend}-ablation"
        print("Compare the variants with the corresponding Sonnet baselines:")
        print(f"  python analysis/compute_metrics.py {abl_globs} {base_globs} "
              f"--out {out} {judge_flags}")
        print(f"  python analysis/ablation_analysis.py {out}")
    else:
        prefix = f"conf-{args.base}-" if args.base else "conf-"
        globs = " ".join(f"logs/{prefix}s{args.base_seed}-{c}-r*" for c in conds)
        out = f"reproduced/{args.backend}-{args.base or 'sonnet'}"
        print("Score the paired sessions:")
        print(f"  python analysis/compute_metrics.py {globs} --out {out} {judge_flags}")


if __name__ == "__main__":
    main()
