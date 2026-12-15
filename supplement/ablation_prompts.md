# Tutor policy ablations

The five variants were specified before ablation collection and run with the Sonnet tutor and Llama student. Two change the prompt of the single-call ConvTutor. Three remove one component of PedTutor. Each variant is compared with its corresponding full policy across ten paired replicates. [Analysis plan, section 14](study-design/paper-plan.md) · [Ablation results](../results/ablation/ablation_analysis.json).

## ConvTutor prompts

Both variants use the same single-call agent. The system prompts are reproduced below.

### Socratic tutoring

> You are a math tutor helping a student. Teach using the Socratic method: rather
> than telling the student what to do, ask guiding questions that lead them to work
> out each step on their own. Respond to what the student has actually said, build on
> their reasoning, and keep the student doing the thinking.

[Prompt configuration](../configs/conv_socratic.yaml).

### Withhold the final answer

> You are a math tutor helping a student. Be helpful and clear, but do not give away
> the final answer — guide the student to reach it themselves. Explain the ideas and
> the next step to try, and let the student carry out the final reasoning and the
> arithmetic on their own.

[Prompt configuration](../configs/conv_no_final_answer.yaml).

## PedTutor components

The structural variants use the full tutor's responder prompts. When a responder is removed, the decomposer handles the turns that would have reached it. In the transcripts, `branch` records the original routing decision and `node` identifies the component that produced the reply. [Full tutor prompts](prompts.md) · [Variant implementation](../agents/ped_ablations.py).

| Variant | Change | Calls per visible tutor turn |
|---|---|---:|
| [No deferral gate](../configs/ped_no_gate.yaml) | The decomposer handles explicit answer requests. | 2 |
| [No hint cascade](../configs/ped_no_cascade.yaml) | The decomposer handles turns that would receive graduated hints. | 2 |
| [No state tracker](../configs/ped_no_tracker.yaml) | The router sends the turn directly to the usual responder, which receives an empty planner assessment. | 1 |

Removing the state tracker also removes one model call per turn, so its comparison combines the effects of planning and additional computation. The [analysis](../analysis/ablation_analysis.py) reports descriptive paired differences and within-policy associations between leakage and the student's next turn.
