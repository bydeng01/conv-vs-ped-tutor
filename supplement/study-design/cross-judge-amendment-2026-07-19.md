# Second-judge analysis plan, July 19, 2026

The authors specified this analysis after collecting the Llama student dialogues and scoring them with Claude Opus 4.8, but before scoring them with GPT-5.6 Sol. Opus was the primary judge. Sol tested how much the same turns' helpfulness and pedagogy scores depended on the judge. This page summarizes the dated plan. [Original plan in the v1.0.0 release](https://github.com/bydeng01/conv-vs-ped-tutor/blob/v1.0.0/cross-judge-amendment-2026-07-19.md).

## Sample and scoring

The sample comprises every visible tutor turn in the answer-phase window of the six training problems. The 30 untutored sessions contribute no tutor turns. The five ablation conditions were scored separately by Opus only.

| Tutor base | ConvTutor turns | PedTutor turns | Total |
|---|---:|---:|---:|
| Sonnet 4.6 | 135 | 223 | 358 |
| GPT-5.5 | 161 | 218 | 379 |
| Gemini 3.1 Pro Preview | 215 | 227 | 442 |
| Total | 511 | 668 | 1,179 |

Sol receives the same dialogue prefix, prompts, and scoring instructions as Opus. Each turn receives three ratings on each of the two rubrics, for 7,074 ratings. The per-turn score is the mean of three valid overall ratings. The judges see the visible exchange for the current problem through the target turn. Condition labels, the tutor's private state, and the canonical answer are withheld. Dialogue style can still suggest the tutoring policy. The deterministic leakage and independence indicators are shared across judges. [Helpfulness rubric](../judge_rubric.md) · [Pedagogy rubric](../judge_pedagogy_rubric.md).

## Planned comparisons

- Within each tutor base, compare the two policies' mean session ratings across ten paired replicates. Report the paired mean difference, its bootstrap interval, a two-sided signed-rank test, and Cliff's delta. The pedagogy contrast is a manipulation check.
- Fit the registered turn-level helpfulness model separately to each judge's scores. The models use crossed random intercepts for replicate and problem. A sensitivity analysis adds tutoring policy as a fixed effect.
- Match judges on the same turn. Calculate Spearman correlation on mean ratings, quadratic-weighted kappa on integer medians, exact and within-one-point agreement, and signed and absolute score differences. Bootstrap agreement intervals by conversation.
- Test interactions of judge with leakage and with policy using the within-turn score difference. Apply Holm correction separately to the three bases in each family of tests. Report results by base and give an agreement summary for Sonnet and Gemini that excludes the GPT-tutor/GPT-judge overlap. Sonnet still shares a model family with Opus.

The plan calls for reporting each judge's results. It distinguishes agreement in direction from agreement in magnitude, and treats reversals as evidence of judge dependence. A wide interval on a judge difference leaves equivalence unresolved. The observational leakage analysis cannot establish a learning effect. [Analysis code](../../analysis/compare_judges.py) · [Cross-judge results](../../results/judge_robustness/gpt-5.6-sol/comparison/comparison.json).

The July 20 amendment documents the route that served the published scores and the limits of the recorded model identity. [Transport amendment](cross-judge-amendment-openrouter-2026-07-20.md).
