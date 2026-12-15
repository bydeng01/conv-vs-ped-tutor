# Student independence

The [study plan](study-design/paper-plan.md) (§9.3) defines an attempt as a student turn
containing an algebraic expression or a numerical computation. The authors fixed
the [detection rules and verification rubric](https://github.com/bydeng01/conv-vs-ped-tutor/blob/57100473f8804bb9186c6985c39e72aed53b5c4f/supplement/independence_rubric.md)
on June 18, 2026, before confirmatory data collection.

The [June 19 amendment](study-design/metric-amendment-2026-06-19.md) limits scoring to
`student_train` turns through the first parseable final answer on each training
problem, including the answer itself. If the student gives no parseable answer,
the full training exchange counts. Probe responses are excluded.

- **Session independence** (`independence_ratio`) is the fraction of eligible
  student turns that contain an attempt.
- **Next-turn independence** (`next_turn_independence`) records whether the first
  eligible student turn after a tutor reply on the same problem contains an
  attempt. The value is missing if there is no such turn.

## Detection rules

[The scorer](../analysis/metrics.py) uses the same four case-insensitive
patterns for both tutors. A match to any pattern counts as an attempt.
[PedTutor](../agents/ped_tutor.py) uses a separate detector to choose a response.

```
(E)   [0-9a-z\)]\s*=\s*[-+(]?\s*[0-9a-z]        # an explicit equation: something = something
(C)   \d+(?:\.\d+)?\s*[-+*/×·]\s*\d+(?:\.\d+)?  # an arithmetic computation: number <op> number
(A1)  \d+(?:\.\d+)?[a-z]\b                       # a coefficient·variable term: e.g. 12x, 0.5x
(A2)  \b[a-z]\s*[-+*/]\s*[0-9a-z(]              # a variable in an operator relation: e.g. x - 3, x/2
```

### Examples from calibration

| Student turn | Attempt | Reason |
|---|---|---|
| `0.20 * 48 = 9.6` | Yes | Computation and equation |
| `0.50x + 9.6 = 14.4 + 0.30x` | Yes | Coefficients and equation |
| `0.5*x + 0.2*48 = 0.3*(x+48)` | Yes | Computation |
| `So 0.5x + 9.6 = 0.3x + 14.4, then 0.2x = 4.8` | Yes | Coefficients and equations |
| `2x + 5 = 68` | Yes | Coefficient and equation |
| `is it x = 24?` | Yes | Equation |
| `how do I make an equation from that?` | No | Request for help |
| `I'm not sure how to start setting this up` | No | Expression of uncertainty |
| `Can you just tell me the answer?` | No | Request for the answer |
| `a number increased by 7 equals 19` | No | Relationship stated in words |
| `I think it is 24` | No | Bare numerical guess |
| `let x be the unknown number` | No | Variable named without an operation |

These patterns detect explicit mathematical work. A guess written as `x = 24`
counts, and text such as `I + you` can match A2. The patterns miss reasoning
expressed entirely in words, such as “I multiplied the percent by the volume.”

## Optional verification by a language model

With `--verify-independence`, [compute_metrics.py](../analysis/compute_metrics.py)
asks the configured judge (Claude Opus 4.8 in the primary configuration) to
classify each eligible student turn in isolation. The judge receives the
student's text and the following rubric. The prompt omits tutor replies and
the reference answer.

> A student turn ATTEMPTED a reasoning step if it contains the student's own
> mathematical work toward solving the problem: writing or manipulating an
> equation, performing an arithmetic computation, defining and combining variables,
> or carrying out an algebraic step. It did NOT attempt a reasoning step if it only
> asks for help, restates or paraphrases the problem, expresses confusion, or
> states a bare numeric guess with no supporting work. Judge only what THIS turn
> contains, not whether any value is correct.

The requested output is `{"attempted": true|false, "reason": "<short>"}`.
The parser also accepts `yes`, `no`, `true`, or `false`. The script records
disagreements in `independence_verify.json` and calculates agreement over
parseable responses. The regular expression determines the reported label
in every case.
