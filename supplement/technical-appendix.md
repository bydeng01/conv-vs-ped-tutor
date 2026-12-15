# Technical appendix to the Llama student experiments

## Calibration and the cold baseline

The authors selected a simulated student that could perform arithmetic but struggled to set up the word problems. Haiku and GPT-OSS-20B solved every problem in their respective cold calibration batches. With Llama 3.1 8B served by Groq, isolated probe accuracy was about 11%. Each isolated problem began in a fresh context. In the continuous cold pilot, the Groq-hosted model answered eight of nine probes correctly after accumulating its own untutored attempts. DeepInfra's roughly 89% accuracy was also measured in a continuous pilot. These measurements cannot isolate an effect of quantization. [Calibration record](study-design/decisions-log.md).

The recorded ConvTutor leakage rates before confirmatory collection were about 52.5% for Sonnet, 62.5% for GPT-5.5 (15/24 turns), and 8.3% for Gemini (2/24). The first came from calibration and the other two from advisory checks. The raw diagnostic files are absent from the archive. Confirmatory mean session leakage was 43.0%, 76.6%, and 11.3%, respectively. [Calibration record](study-design/decisions-log.md) · [Sonnet](../results/confirmatory/inference.json) · [GPT](../results/confirmatory_gpt/inference.json) · [Gemini](../results/confirmatory_gemini/inference.json).

## Matched tutor-turn budget

For each Sonnet problem and replicate, the authors took the smaller number of eligible tutor turns in the two policies and kept that many turns from each. Five of 60 pairs contributed zero turns because the student committed before ConvTutor replied. These were training problems 4–6 in replicate 0 and 5–6 in replicate 3. The remaining pairs supplied 256 tutor turns in total, with only six leaky PedTutor turns. [Matched-budget results](../results/confirmatory/matched_budget.json).

## Leakage and the next student turn by policy

These descriptive contrasts compare the frequency of an explicit reasoning attempt after a leaky versus a nonleaky turn. Each estimate averages within-replicate differences among replicates with both kinds of turn. A negative difference means that an attempt occurred less often after disclosure. The analysis uses the seven Sonnet policies. [Ablation results](../results/ablation/ablation_analysis.json).

| Policy | Mean difference (leaky minus nonleaky) | Usable replicates | Leaky turns | Two-sided signed-rank p |
|---|---:|---:|---:|---:|
| ConvTutor | −0.181 | 10 | 52 | .31 |
| ConvTutor, withhold final answer | −0.495 | 7 | 32 | .031 |
| ConvTutor, Socratic | −0.517 | 3 | 4 | .50 |
| PedTutor | −0.626 | 6 | 14 | .031 |
| PedTutor, no hint cascade | −0.725 | 5 | 8 | .0625 |
| PedTutor, no deferral gate | −0.763 | 7 | 14 | .016 |
| PedTutor, no state tracker | −0.834 | 5 | 5 | .0625 |

With five usable replicates, .0625 is the smallest attainable two-sided exact signed-rank p-value. The observed association could reflect when a tutor reveals an answer or how much progress the student has already made.

## Post hoc adjustment for tutoring policy

The registered turn-level models pool ConvTutor and PedTutor within each base. A post hoc analysis of the Llama dialogues added a policy fixed effect to the leakage indicator, retaining crossed random intercepts for replicate and problem. The table gives leakage coefficients and model-based 95% intervals. Helpfulness is the primary judge's rating on a five-point scale. Next-turn independence is a binary indicator of an explicit reasoning attempt. [Analysis and uncertainty estimates](../results/condition_adjusted_sensitivity/analysis.json).

| Tutor base | Opus helpfulness | Next-turn independence |
|---|---:|---:|
| Sonnet | +0.500 [0.340, 0.661] | −0.302 [−0.433, −0.170] |
| GPT-5.5 | −0.041 [−0.178, 0.097] | −0.295 [−0.415, −0.174] |
| Gemini | +0.053 [−0.030, 0.136] | −0.604 [−0.735, −0.472] |

After adjustment, the GPT helpfulness interval spans zero. The independence association remains negative on all three bases. The student retained earlier exchanges in context, so these data measure behavior within the session. Testing durable learning would require assessment outside that context.

## Models and sampling

The same tutor model and sampling settings served both policies within each base. Each session used the same 19 authored problems in the same phase order, with six training, three immediate, four interference, three delayed, and three transfer problems. [Problem texts and canonical answers](../domain/algebra/problems.yaml).

| Role | Model | Temperature | Maximum output tokens | Other settings |
|---|---|---:|---:|---|
| Tutor, Sonnet | `claude-sonnet-4-6` | 0.4 | 1,024 | |
| Tutor, GPT | `gpt-5.5-2026-04-23` | 0.4 | 1,024 | Reasoning effort set to `none` |
| Tutor, Gemini | `models/gemini-3.1-pro-preview` | 0.4 | 1,024 | Reasoning effort set to `low` |
| Student | `meta-llama/llama-3.1-8b-instruct` | 0.8 | 512 | Groq via OpenRouter, fallback disabled |
| Primary judge | `claude-opus-4-8` | Provider default | 512 | Three ratings per turn and rubric |
| Second judge | `openai/gpt-5.6-sol` | Provider default | 2,048 | Medium reasoning effort requested, three ratings per turn and rubric |

A replicate shares its seed and replicate ID across all three conditions. The runner assigns the base seed plus the replicate index. Anthropic calls omit seeds, and new calls to hosted models may yield different text. Offline reconstruction instead uses the recorded transcripts and judge scores. [Runner](../experiments/run_confirmatory.py) · [Artifact instructions](../artifact/README.md).

The original analyses ran on an Apple M3 Pro with 18 GB of memory. The reference tables and the pinned Python 3.12.8 rerun used different versions of SciPy and statsmodels. The archive guide describes the comparison tolerances. [Recorded environment](../artifact/pinned-environment.json) · [Artifact instructions](../artifact/README.md).
