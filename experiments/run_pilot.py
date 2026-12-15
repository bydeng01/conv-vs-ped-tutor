"""Collect paired pilot sessions for the no-tutor, ConvTutor, and PedTutor conditions.

The three sessions in each replicate share a seed, which the metrics pipeline
uses for pairing. See experiments/PILOT.md for provider credentials, scoring,
and the descriptive measures used in the pilot.
"""
from __future__ import annotations

import argparse
import shlex
import sys
from dataclasses import asdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from agents.config import load_models_config  # noqa: E402
from agents.logging_utils import RunLogger, new_run_id  # noqa: E402
from agents.model_client import ModelClient  # noqa: E402
from protocol.full_session import run_full_session  # noqa: E402
from protocol.session import load_problems  # noqa: E402


def _tutor_cls(cond: str):
    """Load tutor dependencies only for conditions with a tutor."""
    if cond == "cold":
        return None
    if cond == "conv":
        from agents.conv_tutor import ConvTutor
        return ConvTutor
    if cond == "ped":
        from agents.ped_tutor import PedTutor
        return PedTutor
    raise SystemExit(f"unknown condition {cond!r} (expected cold|conv|ped)")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--replicates", type=int, default=1,
                    help="paired replicates (default 1)")
    ap.add_argument("--base-seed", type=int, default=0,
                    help="replicate r uses base-seed + r for all conditions")
    ap.add_argument("--conditions", default="cold,conv,ped")
    ap.add_argument("--domain", default="domain/algebra/problems.yaml")
    ap.add_argument("--models", default="configs/models.yaml")
    ap.add_argument("--backend", default="live", choices=("live", "mock"),
                    help="live calls the configured providers. mock generates synthetic sessions offline.")
    ap.add_argument("--max-train-turns", type=int, default=4)
    args = ap.parse_args()

    models_cfg = load_models_config(args.models)
    problems = load_problems(args.domain)
    conds = [c.strip() for c in args.conditions.split(",") if c.strip()]

    run_dirs = []
    if args.backend == "mock":
        print("Mock pilot with synthetic replies.")
    print(f"pilot: {args.replicates} replicate(s) x {conds}  (models={args.models})")

    for r in range(args.replicates):
        seed = args.base_seed + r
        print(f"\n=== replicate {r}  (seed / replicate_id = {seed}) ===")
        for cond in conds:
            TutorCls = _tutor_cls(cond)
            run_id = new_run_id(prefix=cond)
            logger = RunLogger(run_id)
            client = ModelClient(models_cfg=models_cfg, backend=args.backend, logger=logger)
            tutor = TutorCls(client) if TutorCls else None
            res = run_full_session(problems, client, tutor=tutor, seed=seed,
                                   condition=cond, max_train_turns=args.max_train_turns)
            logger.write_json("full_session_result.json", asdict(res))
            run_dirs.append(f"logs/{run_id}")
            print(f"  {cond:5s} -> logs/{run_id}/  items={len(res.items)} "
                  f"calls={logger._call_seq} total_tokens={res.total_tokens} "
                  f"tutor_calls={res.n_model_calls}")

    if run_dirs:
        out = "reproduced/pilot-mock" if args.backend == "mock" else "reproduced/pilot"
        command = ["python", "analysis/compute_metrics.py", *run_dirs, "--domain", args.domain,
                   "--out", out]
        if any(cond != "cold" for cond in conds):
            command.extend(["--judge-helpfulness", "--judge-backend", args.backend])
        print("\nScore these sessions with the following command")
        print(shlex.join(command))


if __name__ == "__main__":
    main()
