# Second-judge transport amendment, July 20, 2026

This amendment records how the authors obtained the GPT-5.6 Sol ratings for the Llama student dialogues. The scoring design is in the [July 19 analysis plan](cross-judge-amendment-2026-07-19.md). The full dated record is available in the [v1.0.0 release](https://github.com/bydeng01/conv-vs-ped-tutor/blob/v1.0.0/cross-judge-amendment-openrouter-2026-07-20.md).

The authors excluded the three ratings returned in six direct requests to OpenAI. They used OpenRouter for the full sample, with OpenAI as the sole upstream provider.

| Setting | Recorded value |
|---|---|
| Requested and returned model | `openai/gpt-5.6-sol` |
| Provider routing | `order: ["openai"]`, `allow_fallbacks: false` |
| Reasoning effort requested | `medium` |
| Completion budget | 2,048 tokens |
| Temperature | Omitted |
| Repetitions | Three per rubric per turn |

OpenRouter reported OpenAI on all 7,074 ratings. The response metadata identifies the model name but lacks a dated deployment identifier. A probe returned 166 reasoning tokens at minimal effort and 126 at high effort. One observation per setting leaves enforcement of the requested effort uncertain. [Scoring configuration](../../configs/models.judge-gpt56.yaml) · [Routing probes](../../results/judge_robustness/gpt-5.6-sol/preflight/routing_verification.json) · [Preflight response metadata](../../results/judge_robustness/gpt-5.6-sol/preflight/resolved_config.json).
