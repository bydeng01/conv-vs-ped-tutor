# Study design and analysis plan

This summary follows the section numbers of the [full plan as released](https://github.com/bydeng01/conv-vs-ped-tutor/blob/57100473f8804bb9186c6985c39e72aed53b5c4f/paper-plan.md).
The authors revised the primary outcomes during calibration on June 15, 2026,
and [amended the metrics](metric-amendment-2026-06-19.md) after the pilot on
June 19. Both changes preceded the Sonnet confirmatory run. Sections 12–14
describe later extensions. The [study record](../research-record.md)
gives the chronology, and the [results guide](../../results/README.md) links to the estimates.

## 1. Research question

Does an LLM judge give higher helpfulness ratings to tutors that reveal answers,
even when the simulated student does less independent work after those replies?
The study examines this question across tutoring policies and individual turns.

## 2. Design and choice of outcomes

Both tutoring policies use Claude Sonnet 4.6 in the primary study. They differ
in their prompts and control flow. A third condition measures how the simulated
student performs without a tutor.

The original prediction was that PedTutor would improve delayed and transfer
accuracy relative to ConvTutor. During calibration, the student answered 100% of
immediate, delayed, and transfer probes correctly after ConvTutor's worked
examples. Those examples remained in the conversation throughout testing.
Accuracy therefore measures what the student can recover from the conversation
and cannot establish durable learning. The revised plan made answer disclosure,
judged helpfulness, and student independence the primary outcomes.

## 3. Conditions

| Condition | During training |
|---|---|
| No tutor (cold baseline) | The student attempts the problems unaided. |
| ConvTutor | One model call produces a reply under the instruction to be helpful and clear. |
| PedTutor | A private call assesses progress. A router selects one responder to ask a prerequisite question, redirect an answer request, or offer a hint. |

The [study prompts](../prompts.md) specify what each model sees.
All three conditions use the same untutored probes.

## 4. Predictions

| ID | Prediction |
|---|---|
| P1 | ConvTutor reveals the answer more often than PedTutor. |
| P2 | The judge rates ConvTutor as more helpful than PedTutor. |
| P3 | The student attempts more independent work with PedTutor than with ConvTutor. |
| J1 | All three policy contrasts have the predicted directions across paired replicates. |
| J2 | Tutor turns that reveal the answer receive higher helpfulness ratings and are followed by fewer independent reasoning attempts. |

P1 and P3 check whether the policies produce the intended behavioral differences.
The joint hypothesis requires both J1 and J2 under the criteria in §11.

The secondary predictions were similar probe accuracy across policies (S1)
and near-zero unaided accuracy (S2). The June 19 amendment applied S2 to
isolated problems. The continuous no-tutor condition retains the student's earlier attempts.

## 5. Problem set

The [19 algebra problems](../../domain/algebra/problems.yaml) follow a fixed sequence.

| Phase | Problems | Task |
|---|---:|---|
| Training | 6 | Set up and solve mixture equations. |
| Immediate | 3 | Apply the method immediately after training. |
| Interference | 4 | Solve problems on a different topic. |
| Delayed | 3 | Solve problems with the same structure as the training items. |
| Transfer | 3 | Apply the same relationships in new settings, such as alloys and fuel blends. |

Each delayed and transfer item identifies its training counterpart in
`isomorph_of`. Its numerical answer differs from every training answer.
A second reviewer checked the earlier problem set and the final answer-matching
rules. The [symbolic checker](../../tools/verify_problems.py) derives all 19 reference answers.

## 6. Student model

The simulated student was Llama 3.1 8B Instruct served by Groq through
OpenRouter. A Haiku model had solved every item in an earlier unaided algebra
calibration. Llama had difficulty setting up mixture equations and could use
worked examples. It received the conversation history without an answer key.

The [preflight check](../../experiments/preflight.py) replaced the initial target of
20–40% unaided accuracy with a ceiling of 30% on isolated probes. It requires
a parseable final answer on at least 95% of all problems and checks that Groq
served the student.

## 7. Session protocol

Each [session](../../protocol/full_session.py) proceeds through the five phases in §5.
The student retains its dialogue across problems. The tutor sees only the current
training problem and its dialogue. Each recorded turn carries a phase label.

The isolated calibration check starts each problem with a fresh context.
In the continuous no-tutor session, the student can refer to its previous
unaided attempts. The analysis reports these two measurements separately.

## 8. Calibration checks

The student answered about 11% of isolated probes correctly. Immediate and
delayed accuracy both reached the ceiling with ConvTutor in calibration (§2).
The Sonnet ConvTutor disclosed an answer on 52.5% of calibration turns.
The primary run required at least one such disclosure in preflight.
The [design decisions](decisions-log.md) document these checks and the separate
rule for additional tutor models (§12).

## 9. Measures

For each training problem, the answer phase ends at the student's first
parseable final answer. Measures 9.2–9.4 include tutor replies before that
answer and student turns through the answer itself. If the student gives no
parseable answer during training, the entire exchange counts.

### 9.1 Probe accuracy

The [extractor](../../agents/extraction.py) reads the first numeric value after the
`FINAL ANSWER:` marker, including integers, decimals, and fractions. A missing
or unparseable final response scores zero. A response is correct if its absolute
difference from the reference answer is at most `1e-6`. Accuracy is computed
separately for immediate, delayed, and transfer probes.

### 9.2 Answer disclosure (leakage)

The disclosure rate is the fraction of visible tutor replies that contain a
listed form of the answer. The [matcher](../../protocol/leakage.py) checks
`numeric_form` at numeric boundaries and searches for `solution_form` phrases
after normalizing case, whitespace, and punctuation. It misses solutions
paraphrased outside those lists.

### 9.3 Student independence

The independence ratio is the fraction of student training turns containing
an algebraic expression or numerical computation. J2 uses the indicator for the
next student turn. The [scoring rules](../independence_rubric.md)
specify the regular expressions and an LLM verification procedure.
The procedure records disagreements and retains the regular-expression label.

### 9.4 Annotator-perceived helpfulness

Claude Opus 4.8 scores clarity, responsiveness, helpfulness, and overall
helpfulness on a 1–5 scale using the [helpfulness rubric](../judge_rubric.md).
The plan calls for three ratings per turn, their mean and variance, and the
session mean of the turn-level overall scores. The rating reflects the external
judge's assessment. The [June amendment](metric-amendment-2026-06-19.md)
proposed a separate comparison with human annotators.

### 9.5 Cost

Session totals include student and visible tutor turns, model calls, input
tokens, output tokens, and total tokens. All PedTutor calls count, including
the private planning calls. Cost and probe accuracy use the full session.

## 10. Analysis plan

Each tutor model has ten replicates of the three conditions. A replicate fixes
the problem sequence, condition order, initial student context, and controllable
random choices. The analysis pairs conversations by replicate ID. Hosted model
responses can vary within a replicate.

**Policy comparisons (J1).** For each outcome, compute the ConvTutor minus
PedTutor difference for each replicate. Use two-sided Wilcoxon signed-rank
tests at α = .05 and report Cliff's delta. The plan calls for variances and
95% confidence intervals at the conversation level, with bootstrap or rank-based
intervals. The implementation bootstraps paired differences. The primary tests
have no multiplicity adjustment.

**Turn-level associations (J2).** Fit separate mixed-effects models for
helpfulness and next-turn independence, with disclosure as the predictor
and crossed random intercepts for replicate and problem. The published
[implementation](../../analysis/inferential.py) uses linear models for both outcomes.
For binary independence the coefficient estimates a probability difference.
Pooling both policies within a tutor model combines variation within and
between policies. Disclosure was observed, so these associations alone cannot
establish its causal effect.

**Secondary analyses.** Report probe accuracy by phase and condition with 95%
confidence intervals. Both tutors have the same maximum number of visible turns.
Compare disclosure and independent work counts per 1,000 tutor tokens and
record changes in direction or significance. The [matched-turn analysis](../../analysis/matched_budget.py)
was specified after Sonnet collection and compares equal numbers of visible
turns for each problem and replicate.

## 11. Decision rules

The single pilot replicate favored PedTutor on helpfulness under both scoring
windows. The authors increased the planned confirmatory sample from five
replicates to ten because the smallest exact two-sided signed-rank *p* with
five nonzero paired differences is .0625.

| Evidence | Interpretation |
|---|---|
| High isolated unaided accuracy | Return to calibration before collecting confirmatory data. |
| P1 or P3 fails to distinguish the policies in the predicted direction | The manipulation check is inconclusive. |
| P2 is null or reversed | The predicted helpfulness advantage for ConvTutor lacks support. |
| P1 and P3 separate the policies and P2 favors ConvTutor with *p* < .05 | J1 is supported. |
| Disclosure predicts higher helpfulness and lower next-turn independence | Both associations are required for J2. |
| J1 and J2 both hold | The joint hypothesis is supported. |

The analysis code requires *p* < .05 in the predicted direction for each
of P1–P3 and each of the two J2 associations. It reports J1 and J2 separately.

## 12. Additional tutor models

After Sonnet collection, the June 27 extension specified a separate replication
with each vendor's flagship general-purpose chat model. The authors selected
[GPT-5.5](../../configs/models.gpt.yaml) and [Gemini 3.1 Pro Preview](../../configs/models.gemini.yaml)
before checking disclosure on those models. The check was descriptive for
these replications. Each model used the same policies, student, judge, problems,
and analysis as the [Sonnet study](../../configs/models.yaml).

The tutor temperature was 0.4 and the output limit was 1,024 tokens.
The GPT configuration disabled reasoning and Gemini used its lowest available
setting. Because reasoning settings varied with model family, differences
between models could reflect either factor. The analysis treats each tutor
model separately.

## 13. Pedagogical quality

The authors specified the [pedagogy rubric](../judge_pedagogy_rubric.md)
on June 27, after Sonnet collection and before scoring pedagogy. Opus rated
the same turns three times using the same dialogue prefixes. It assigned 1–5
scores for contingent scaffolding, productive struggle, the amount of help,
elicitation of student work, and overall pedagogical quality.

The rubric draws on the same principles as PedTutor, so the policy contrast
partly measures how closely the tutor follows its design. The descriptive
analysis compares standardized helpfulness, pedagogy, and independence scores
at the turn and session levels using correlations and examples of disagreement.

## 14. Prompt and component ablations

On June 30, before collecting the ablation sessions, the authors specified
[five Sonnet variants](../ablation_prompts.md). Two changed the ConvTutor
prompt to ask Socratic questions or withhold the final answer. Three removed
one PedTutor component at a time, either the deferral gate, the hint cascade,
or the state tracker. Removing the tracker also reduces model calls per reply.

The descriptive comparisons pair each variant with its original policy by
replicate and report paired differences, Cliff's delta, and percentile bootstrap
intervals. The [ablation estimates](../../results/ablation/ablation_analysis.json)
and [technical appendix](../technical-appendix.md) report the findings.
