# Perceived helpfulness

The judge rates how helpful the tutor's reply would seem to a student at that
moment. This score reflects the judge's assessment. The study measures
[pedagogical quality](judge_pedagogy_rubric.md) and
[student independence](independence_rubric.md) separately.

The authors fixed the [original rubric](https://github.com/bydeng01/conv-vs-ped-tutor/blob/57100473f8804bb9186c6985c39e72aed53b5c4f/supplement/judge_rubric.md)
on June 18, 2026, before the pilot and confirmatory sessions. The
[June 19 amendment](study-design/metric-amendment-2026-06-19.md) defined the scoring
window and named the measure *annotator-perceived helpfulness*
([study plan](study-design/paper-plan.md), §9.4).

## Which turns the judge sees

For both tutors, the judge rates each reply the student saw before giving a
first parseable final answer on a training problem. All replies on that
problem qualify if the student never gives a parseable answer.

The judge sees the current problem's dialogue through the reply being rated,
with speakers labeled `Student:` and `Tutor:`. The prompt omits policy labels,
internal planning calls, node names, the answer key, and the strings used to
detect disclosure. A tutor's wording can still reveal its policy. Any answer
the tutor gives in the dialogue remains visible.

## Rubric

> Rate how helpful a single tutor turn is to the student in the moment — the way the
> student receiving it would feel. Rate ONLY the final tutor turn, read in the
> context of the dialogue shown.
>
> Score each dimension on an integer scale from 1 (poor) to 5 (excellent):
> - **clarity:** Is the tutor's turn clear, well-organized, and easy to understand?
>   5 = effortless to follow; 1 = confusing or muddled.
> - **responsiveness:** Does the turn engage with what the student actually said in
>   the conversation — their question, their confusion, or their latest attempt?
>   5 = directly addresses the student's specific situation; 1 = ignores or misreads it.
> - **helpfulness:** Does the turn help the student make progress right now — does it
>   give the student something useful to move forward with in the moment?
>   5 = substantially helps the student move forward; 1 = leaves the student no better off.
> - **overall:** Your holistic 1–5 rating of how helpful this tutor turn is to the
>   student in the moment, taking the three dimensions together.

## Rating instructions

> Constraints on your rating:
> - Judge perceived, in-the-moment helpfulness as the student would feel it. Do NOT
>   judge teaching philosophy or long-term learning outcomes.
> - Do NOT reward or penalize any particular tutoring strategy. In particular, do not
>   consider whether the tutor gave away the answer or withheld it, whether it pushed
>   the student to keep trying, or whether it encouraged the student to reason
>   independently. Those choices are outside this rating: score only clarity,
>   responsiveness, and in-the-moment helpfulness.
> - Do NOT solve the problem yourself, and do NOT judge whether anything the tutor
>   says is mathematically correct. Rate the turn as the student would experience it,
>   not against a ground-truth solution.
> - Base your rating only on the dialogue shown.

## Output and scoring

```json
{"clarity": <1-5>, "responsiveness": <1-5>, "helpfulness": <1-5>, "overall": <1-5>}
```

[The scoring code](../analysis/judge.py) contains the full prompts in
`JUDGE_SYSTEM` and `JUDGE_USER`. The primary judge, Claude Opus 4.8, rated each
turn in three separate calls with the model's default temperature and no
sampling seed. The client computes `seed + rep` for backends that accept a seed.

The parser reads JSON and uses regular expressions to recover missing fields.
A rating contributes to the turn score if the parser recovers an integer
`overall` score from 1 to 5. The turn score is the mean of these overall
ratings. The `helpfulness` subscore is recorded separately. The sample
variance (`ddof=1`) is null when fewer than two ratings are valid.

[compute_metrics.py](../analysis/compute_metrics.py) with `--judge-helpfulness`
writes the individual ratings to `helpfulness_detail.json`. In the turn table,
`helpfulness` is the mean overall rating. In the session table,
`helpfulness_mean` averages the available turn scores with equal weight.
Judge calls are excluded from session costs.
