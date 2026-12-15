# Paired Llama pilot

The pilot measured how often the two tutoring policies revealed answers, how often the student showed a reasoning step, and how Claude Opus rated the tutors' helpfulness. Matching the replicate seed across conditions allowed a descriptive comparison before confirmatory collection.

Set `ANTHROPIC_API_KEY` and `OPENROUTER_API_KEY` and run the following command from the repository root. Live collection and scoring incur provider charges.

```bash
python experiments/run_pilot.py --backend live --replicates 1 --conditions cold,conv,ped
```

Run the scoring command printed at the end of collection. It lists only the session directories from this run. Claude Opus rates each eligible tutor turn three times using the [helpfulness rubric](../supplement/judge_rubric.md).

The live scores appear in `reproduced/pilot/`. The `per_session.csv` table reports answer disclosure, student reasoning, accuracy, helpfulness and token use. The `metrics_summary.json` file gives paired ConvTutor-minus-PedTutor differences. The [confirmatory experiment](RUN.md) tests the registered hypotheses with ten paired replicates.

For an offline test without keys, use `--backend mock` in place of `--backend live`. The printed scoring command also uses a mock judge and writes synthetic results to `reproduced/pilot-mock/`.
