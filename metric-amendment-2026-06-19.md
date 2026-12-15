# Metric amendment of June 19, 2026

This summary covers the [full amendment as released](https://github.com/bydeng01/conv-vs-ped-tutor/blob/57100473f8804bb9186c6985c39e72aed53b5c4f/metric-amendment-2026-06-19.md).
After the pilot and before confirmatory collection, the authors revised
§§9–11 of the [analysis plan](paper-plan.md). The changes specify which turns
count, what a helpfulness rating measures, and how to account for repeated
observations within conversations.

## 1. Answer-phase evaluation window

The pilot included replies after the student had already given an answer.
These accounted for 14 of 24 ConvTutor turns and 2 of 24 PedTutor turns.
Some later replies offered encouragement after the problem was solved.

For each training problem, let *c* be the sequence number of the first
`student_train` turn with a parseable answer after the `FINAL ANSWER:` marker.
The same rule applies to both policies.

| Measure | Included turns |
|---|---|
| Answer disclosure (P1) and annotator-perceived helpfulness (P2) | Visible tutor turns with sequence number < *c*. |
| Student independence (P3) | Student training turns with sequence number ≤ *c*, including the answer. |

If no student turn meets the criterion, the analysis includes the full training
exchange for that problem. Cost and probe accuracy are unaffected by the cutoff.

The window retained fewer ConvTutor turns than PedTutor turns in the single
pilot replicate. The ConvTutor minus PedTutor helpfulness difference was
−0.60 over the full exchange and −0.30 during the answer phase. Both estimates
favored PedTutor, contrary to P2. [Pilot and design decisions](decisions-log.md)

## 2. Annotator-perceived helpfulness

The amendment renamed “perceived/felt helpfulness” to “annotator-perceived
helpfulness.” The [rubric](supplement/judge_rubric.md) remained unchanged.
The score measures how helpful a response appears to an external evaluator.
The learner's experience and the pedagogical quality of the response are
separate questions.

## 3. Hypotheses and inference

The predicted directions of P1–P3 remained unchanged. The policy comparison
uses one summary per conversation, identified by condition and replicate ID.
Each summary averages the eligible turns within that conversation.

- Pair ConvTutor and PedTutor summaries by replicate ID. Use two-sided
  Wilcoxon signed-rank tests at α = .05 and report Cliff's delta.
- Report 95% bootstrap or rank-based confidence intervals at the conversation
  level and the variance of the three ratings for each tutor turn.
- For J2, estimate the associations of disclosure with helpfulness and with
  next-turn independence in separate mixed-effects models. Include random
  effects for replicate and problem.

## 4. Proposed validation with human annotators

The amendment proposed a separate study of agreement with human annotators,
subject to institutional review requirements before recruitment. The proposal
called for sampling dialogue prefixes across policies and judge score ranges.
Several adult annotators would independently apply the same helpfulness rubric.
The planned measures were agreement between the LLM and human annotators and
agreement among human annotators, each with confidence intervals. The student
would remain simulated.

## 5. Confirmatory run

The plan retained ten replicates of three conditions. It specified reporting
all three policy contrasts with conversation-level estimates and uncertainty.
The [study record](supplement/research-record.md) documents subsequent extensions.
