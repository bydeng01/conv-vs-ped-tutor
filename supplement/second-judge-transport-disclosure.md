# Agreement between the two LLM judges

Claude Opus 4.8 and GPT-5.6 Sol rated the same 1,179 tutor turns. The authors specified the [comparison](study-design/cross-judge-amendment-2026-07-19.md) after Opus scoring and before Sol scoring. The [transport amendment](study-design/cross-judge-amendment-openrouter-2026-07-20.md) records the provider and request settings.

The agreement estimates below use the 800 Sonnet and Gemini turns. This excludes the GPT-tutor/GPT-judge pairing. Sonnet and Opus still share a model family.

| Rubric | Spearman correlation of mean ratings | Quadratic-weighted kappa of median ratings | Mean difference, Sol minus Opus |
|---|---:|---:|---:|
| Helpfulness | 0.484 | 0.338 | +0.103 |
| Pedagogy | 0.641 | 0.600 | +0.562 |

The judges agreed exactly on 90% of helpfulness medians, largely at the ceiling. Opus assigned a median of 5 to 695 of the 800 turns, Sol to 756. Pedagogy ratings varied more, and Sol gave higher scores on average (4.72 versus 4.16).

Both judges gave PedTutor higher mean pedagogy scores than ConvTutor on each base. The PedTutor advantage was smaller under Sol. On Sonnet it fell from 1.72 points with Opus to 1.24 with Sol, on GPT from 2.36 to 2.02, and on Gemini from 0.18 to 0.02. The paired bootstrap interval for the change excluded zero on Sonnet and GPT and included zero on Gemini. These comparisons concern two specified LLM judges on simulated dialogues. [Per-base comparisons, intervals, and agreement distributions](../results/judge_robustness/gpt-5.6-sol/comparison/comparison.json).
