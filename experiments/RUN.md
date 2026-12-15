# Collect new Llama tutoring sessions

The original experiment paired three conditions by replicate seed. In the cold condition Llama worked without a tutor. ConvTutor responded to a general helpfulness instruction. PedTutor tracked the student's reasoning and selected a teaching response. Each base model served as both tutors in ten paired replicates. Start with the [repository README](../README.md) to analyze the recorded sessions offline.

## Models and access

Run the commands from the repository root in a clean checkout with the Python dependencies installed. Live collection and scoring incur provider charges. For a short offline check, run the [pilot](PILOT.md) with `--backend mock`.

| Tutor base | Configuration | Credentials for collection |
| --- | --- | --- |
| Claude Sonnet 4.6 | [models.yaml](../configs/models.yaml) | `ANTHROPIC_API_KEY`, `OPENROUTER_API_KEY` |
| GPT-5.5 | [models.gpt.yaml](../configs/models.gpt.yaml) | `OPENAI_API_KEY`, `OPENROUTER_API_KEY` |
| Gemini 3.1 Pro Preview | [models.gemini.yaml](../configs/models.gemini.yaml) | `GEMINI_API_KEY`, `OPENROUTER_API_KEY` |

All three configurations use Llama 3.1 8B through OpenRouter with Groq as the upstream provider. Scoring with Claude Opus also requires `ANTHROPIC_API_KEY`. Model availability and serving behavior can change. The within-base comparison holds the tutor model and serving configuration fixed.

## Sonnet

Use a checkout with an empty `logs/` directory for a new collection. Record the commit whose code and configurations you will run. The live runner checks that this commit is HEAD and the working tree is clean.

```bash
freeze_commit=$(git rev-parse HEAD)
python experiments/preflight.py --backend live
python experiments/run_confirmatory.py --replicates 10 --freeze-commit "$freeze_commit"
```

Continue to collection after preflight succeeds. Preflight tests whether isolated probe accuracy is at most 30%, at least 95% of the 19 responses contain a final-answer marker, ConvTutor reveals an answer on at least one training turn, and Groq serves the student. Its optional cost estimate uses pilot data when available. Each formal session carries the student's dialogue across all 19 problems.

Collection writes one directory per condition and seed. Add `--status` to inspect completed sessions without making calls. Repeat the original command after an interruption to resume. The following commands score the saved turns with both rubrics and estimate the paired policy differences and turn-level associations.

```bash
python analysis/compute_metrics.py logs/conf-s0-cold-r* logs/conf-s0-conv-r* logs/conf-s0-ped-r* \
  --out reproduced/live-sonnet --judge-helpfulness --judge-pedagogy
python analysis/run_inference.py reproduced/live-sonnet \
  --freeze-tag "$freeze_commit" --freeze-commit "$freeze_commit"
```

The new ratings are samples from the live judge. To recover the recorded ratings from an archive with the original score caches, use the [offline reconstruction instructions](../artifact/README.md).

## GPT and Gemini

The cross-model procedure changes the tutor configuration and repeats the three conditions for each base. Preflight records ConvTutor's leakage rate even if it is zero. The student accuracy, answer formatting, and provider checks still apply. The script uses the configuration filename as the base's model reference. Set `base=gpt` for GPT or `base=gemini` for Gemini and run the block once per base.

```bash
base=gpt
freeze_commit=$(git rev-parse HEAD)
python experiments/preflight.py --backend live --models "configs/models.${base}.yaml" \
  --leakage-advisory --pin-record-ref "configs/models.${base}.yaml" \
  --diagnostic-out "reproduced/preflight-${base}"
python experiments/run_confirmatory.py --base "$base" --models "configs/models.${base}.yaml" \
  --replicates 10 --freeze-commit "$freeze_commit"
python analysis/compute_metrics.py logs/conf-"${base}"-s0-*-r* \
  --out "reproduced/live-${base}" --judge-helpfulness --judge-pedagogy
python analysis/run_inference.py "reproduced/live-${base}" \
  --freeze-tag "$freeze_commit" --freeze-commit "$freeze_commit"
```

Each base has its own scores and verdicts. The mandatory reasoning settings also differ across vendors, which limits comparisons between tutor bases. The [study plan](../supplement/study-design/paper-plan.md) specifies the hypotheses and how to interpret each outcome.
