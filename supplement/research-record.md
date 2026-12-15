# Study design and amendments

The original study compared tutoring policies with a simulated Llama 3.1 8B student. The records below distinguish decisions made before confirmatory collection from analyses planned after the dialogues existed.

| Record | Timing and contents |
|---|---|
| [Pre-registration and analysis plan](study-design/paper-plan.md) | Predictions, pairing, metrics, and decision rules for confirmatory collection. Sections 12–14 document the cross-model, pedagogy-rubric, and ablation extensions. |
| [Metric amendment](study-design/metric-amendment-2026-06-19.md) | After the pilot and before confirmatory collection, the authors restricted tutor ratings to replies before the first parsed final answer. Student independence includes the answer turn. |
| [Calibration and protocol decisions](study-design/decisions-log.md) | Student selection, cold baseline, leakage diagnostics, and changes to the protocol. |
| [Second-judge plan](study-design/cross-judge-amendment-2026-07-19.md) | Specified after Opus scored the existing dialogues and before Sol scored them. |
| [Transport amendment](study-design/cross-judge-amendment-openrouter-2026-07-20.md) | Provider and serving evidence for the completed Sol ratings. |

## Reading the instruments

The judges saw dialogue prefixes without condition labels, internal node names, or canonical answers. A judge could still recognize a policy from its dialogue style. The complete rating instructions are in the [helpfulness rubric](judge_rubric.md) and [pedagogy rubric](judge_pedagogy_rubric.md).

OpenRouter routed the student requests to Groq. The isolated cold baseline starts each problem with a fresh context. The continuous cold condition carries earlier attempts forward. The two procedures yielded different accuracies even on Groq. The provider did not report the quantization setting. [Technical appendix](technical-appendix.md).
