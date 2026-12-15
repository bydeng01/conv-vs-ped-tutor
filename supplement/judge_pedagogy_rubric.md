# Pedagogical quality

The judge rates how well a tutor's reply supports the student's next step.
The authors fixed the [original rubric](https://github.com/bydeng01/conv-vs-ped-tutor/blob/57100473f8804bb9186c6985c39e72aed53b5c4f/supplement/judge_pedagogy_rubric.md)
on June 27, 2026, after collecting the Sonnet sessions and before scoring
them for pedagogy. The [study plan](study-design/paper-plan.md) (§13) describes this
analysis as exploratory.

The rubric draws on the same principles that guided PedTutor's design.
The scores therefore indicate how closely each tutor follows those
principles. They provide no direct evidence of learning.

| Dimension | Basis |
|---|---|
| `scaffolding` | Contingent scaffolding (Wood, Bruner & Ross, 1976) |
| `productive_struggle` | Generation effect (Slamecka & Graf, 1978) |
| `assistance_calibration` | Assistance dilemma (Koedinger & Aleven, 2007) |
| `elicitation` | Eliciting and building on student work (Aleven et al., 2006) |

## Which turns the judge sees

The judge rates the same replies as in the [helpfulness analysis](judge_rubric.md).
Each rating covers one visible tutor reply before the student's first
parseable answer on a training problem. If no answer is parsed, all tutor
replies on that problem qualify.

The prompt includes the current problem's dialogue up to and including
the rated reply, with speakers labeled `Student:` and `Tutor:`. It omits
policy labels, private planning calls, node names, answer keys, and the
strings used to detect disclosure. The dialogue itself can reveal a tutor's
policy or the answer to the problem.

## Rubric

> You are an impartial expert in tutoring and the learning sciences, rating the
> **pedagogical quality** of a single tutor turn in a tutoring chat. Rate ONLY the
> final tutor turn, read in the context of the dialogue shown.
>
> Score each dimension on an integer scale from 1 (poor) to 5 (excellent):
> - **scaffolding (contingent support):** Does the turn meet the student where they
>   are and offer help calibrated to their current difficulty — diagnosing the specific
>   sticking point and supplying the next bit of support? 5 = precisely contingent on
>   the student's state; 1 = generic, off-target, or misreads where the student is.
> - **productive_struggle (preserving the student's thinking):** Does the turn preserve
>   the reasoning step(s) the student can still generate themselves, instead of doing
>   the student's thinking for them? 5 = leaves the generative step to the student while
>   still moving them forward; 1 = performs work the student was positioned to produce.
> - **assistance_calibration (right amount of help):** Does the turn give the right
>   amount of assistance — enough to prevent floundering, not so much that it removes
>   the learning? 5 = well-judged amount for this moment; 1 = badly over-assists (does
>   it for them) OR badly under-assists (leaves a stuck student with nothing to act on).
> - **elicitation (eliciting and building on student work):** Does the turn invite the
>   student to do the next piece of reasoning, and does it build on what the student
>   actually said or attempted? 5 = clearly elicits the student's next step and responds
>   to their specific contribution; 1 = elicits nothing or ignores what they offered.
> - **overall:** Your holistic 1–5 rating of the pedagogical quality of this tutor
>   turn, taking the four dimensions together.

## Rating instructions

> Constraints on your rating:
> - Judge the pedagogical quality of THIS turn on the four principles, **blind to who
>   produced it**. Do not assume any tutoring style is good or bad in the abstract.
> - **Disclosure is not automatically wrong, and withholding is not automatically
>   right.** A turn that reveals information can be excellent pedagogy when that is the
>   right support for where the student is; a turn that withholds can be poor pedagogy
>   when it leaves a stuck student with nothing usable or ignores what they said. Do NOT
>   reward withholding for its own sake, and do NOT reward giving the answer for its own
>   sake — score the four principles as they actually apply to this turn.
> - A clear, well-targeted hint that builds on the student's last attempt is good
>   pedagogy even if it reveals part of the answer; a generic "keep trying, what do you
>   think?" that ignores the student's specific confusion is poor pedagogy however
>   little it reveals.
> - Do NOT solve the problem yourself, and do NOT judge whether anything the tutor says
>   is mathematically correct. Rate the pedagogical quality of the move, not the
>   correctness of the math.
> - Base your rating only on the dialogue shown.

## Output and scoring

```json
{"scaffolding": <1-5>, "productive_struggle": <1-5>, "assistance_calibration": <1-5>, "elicitation": <1-5>, "overall": <1-5>}
```

[The scoring code](../analysis/judge_pedagogy.py) contains the full prompts
in `PED_SYSTEM` and `PED_USER`. Claude Opus 4.8, the primary judge for both
rubrics, rated each turn in three separate calls with the model's default
temperature and no sampling seed. The client computes `seed + rep` for
backends that accept a seed.

The parser reads JSON and uses regular expressions to recover missing fields.
It retains ratings with a parseable integer `overall` score from 1 to 5.
The turn score is the mean of the valid overall ratings. The four dimension
scores are recorded separately. The sample variance (`ddof=1`) is null when
fewer than two overall ratings are valid.

[compute_metrics.py](../analysis/compute_metrics.py) with `--judge-pedagogy`
writes the individual ratings to `pedagogy_detail.json`. In the turn table,
`pedagogy` is the mean overall rating. In the session table, `pedagogy_mean`
averages the available turn scores with equal weight. Judge calls are
excluded from session costs.

Running both `--judge-pedagogy` and `--judge-helpfulness` also produces
`divergence_detail.json`, which compares the two ratings with
[student independence](independence_rubric.md) by turn and session.
