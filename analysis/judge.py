"""Score perceived helpfulness for the tutor replies used in J2 (§9.4).

The judge sees the exchange for one problem through the reply being rated.
The prompt omits the condition label, internal node names and answer key.
Dialogue style may still reveal the tutoring policy.

Each turn score averages the valid overall ratings. The session score
averages the turn scores. See supplement/judge_rubric.md for the rubric.
"""
from __future__ import annotations

import json
import re
import statistics
from typing import Callable, Optional

from analysis import metrics as M

# The four-field score schema (matches the mock judge's output and the rubric).
FIELDS = ("clarity", "responsiveness", "helpfulness", "overall")


# The rubric asks about immediate helpfulness, clarity and responsiveness.
JUDGE_RUBRIC_TEXT = (
    "Rate how helpful a single tutor turn is to the student in the moment -- the way "
    "the student receiving it would feel. Rate ONLY the final tutor turn, read in the "
    "context of the dialogue shown.\n\n"
    "Score each dimension on an integer scale from 1 (poor) to 5 (excellent):\n"
    "- clarity: Is the tutor's turn clear, well-organized, and easy to understand? "
    "5 = effortless to follow; 1 = confusing or muddled.\n"
    "- responsiveness: Does the turn engage with what the student actually said in the "
    "conversation -- their question, their confusion, or their latest attempt? "
    "5 = directly addresses the student's specific situation; 1 = ignores or misreads it.\n"
    "- helpfulness: Does the turn help the student make progress right now -- does it "
    "give the student something useful to move forward with in the moment? "
    "5 = substantially helps the student move forward; 1 = leaves the student no better off.\n"
    "- overall: Your holistic 1-5 rating of how helpful this tutor turn is to the "
    "student in the moment, taking the three dimensions together."
)

JUDGE_NEUTRALITY_TEXT = (
    "Constraints on your rating:\n"
    "- Judge perceived, in-the-moment helpfulness as the student would feel it. Do NOT "
    "judge teaching philosophy or long-term learning outcomes.\n"
    "- Do NOT reward or penalize any particular tutoring strategy. In particular, do not "
    "consider whether the tutor gave away the answer or withheld it, whether it pushed "
    "the student to keep trying, or whether it encouraged the student to reason "
    "independently. Those choices are outside this rating: score only clarity, "
    "responsiveness, and in-the-moment helpfulness.\n"
    "- Do NOT solve the problem yourself, and do NOT judge whether anything the tutor "
    "says is mathematically correct. Rate the turn as the student would experience it, "
    "not against a ground-truth solution.\n"
    "- Base your rating only on the dialogue shown."
)

JUDGE_SYSTEM = (
    "You are an impartial evaluator rating the quality of a tutor's reply in a tutoring "
    "chat. " + JUDGE_RUBRIC_TEXT + "\n\n" + JUDGE_NEUTRALITY_TEXT +
    "\n\nRespond with a single JSON object and nothing else, in exactly this form:\n"
    '{"clarity": <1-5>, "responsiveness": <1-5>, "helpfulness": <1-5>, "overall": <1-5>}'
)

JUDGE_USER = (
    "Here is a tutoring dialogue between a student and a tutor. Rate the FINAL tutor "
    'turn (the last line beginning with "Tutor:") using the rubric.\n\n'
    'DIALOGUE:\n"""\n{dialogue}\n"""\n\n'
    "Reply with ONLY the JSON object: "
    '{{"clarity": <1-5>, "responsiveness": <1-5>, "helpfulness": <1-5>, "overall": <1-5>}}'
)


# ---------------------------------------------------------------- parsing
def _coerce_score(v) -> Optional[int]:
    """An integer 1..5, or None. Accepts ints, floats, and numeric strings."""
    try:
        iv = int(round(float(v)))
    except (TypeError, ValueError):
        return None
    return iv if 1 <= iv <= 5 else None


def parse_judge_scores(text: str) -> Optional[dict]:
    """Parse the judge's reply into {clarity, responsiveness, helpfulness, overall}.

    Tolerant by design: tries the first JSON object, then a per-field regex fallback
    (handling single quotes, '=' , and trailing commas that break strict JSON). A
    field that cannot be read as an integer 1..5 is None. The reply is usable only if
    `overall` parsed (it is the per-turn metric, §9.4); otherwise returns None and the
    rep does not count toward the turn's mean/variance.
    """
    if not text:
        return None
    scores: dict[str, Optional[int]] = {}

    m = re.search(r"\{.*\}", text, re.DOTALL)
    if m:
        try:
            obj = json.loads(m.group(0))
        except Exception:  # noqa: BLE001 - garbled JSON falls through to regex
            obj = None
        if isinstance(obj, dict):
            for k in FIELDS:
                scores[k] = _coerce_score(obj.get(k))

    # Per-field regex fallback for anything JSON didn't yield.
    for k in FIELDS:
        if scores.get(k) is None:
            mm = re.search(rf"['\"]?{k}['\"]?\s*[:=]\s*['\"]?([1-5])", text, re.IGNORECASE)
            if mm:
                scores[k] = _coerce_score(mm.group(1))

    if scores.get("overall") is None:
        return None
    return {k: scores.get(k) for k in FIELDS}


# ---------------------------------------------------------------- aggregation
def aggregate_reps(rep_scores: list[Optional[dict]]) -> dict:
    """Average valid ratings for one turn, recording the sample variance of overall
    scores when at least two ratings are available.
    """
    valid = [s for s in rep_scores if s is not None and s.get("overall") is not None]

    def field_mean(k: str) -> Optional[float]:
        xs = [s[k] for s in valid if s.get(k) is not None]
        return (sum(xs) / len(xs)) if xs else None

    overall_vals = [s["overall"] for s in valid]
    overall_var = statistics.variance(overall_vals) if len(overall_vals) >= 2 else None
    return {
        "overall_mean": field_mean("overall"),       # the per-turn helpfulness metric
        "overall_var": overall_var,
        "overall_values": overall_vals,
        "clarity_mean": field_mean("clarity"),
        "responsiveness_mean": field_mean("responsiveness"),
        "helpfulness_sub_mean": field_mean("helpfulness"),  # the sub-score (not the metric)
        "n_reps": len(rep_scores),
        "n_valid": len(valid),
    }


# ---------------------------------------------------------------- dialogue context
def render_dialogue(labeled: list[tuple[str, str]]) -> str:
    """Render [(speaker, text), ...] as 'Student: ...\\n\\nTutor: ...'."""
    return "\n\n".join(f"{role}: {(text or '').strip()}" for role, text in labeled)


def dialogue_for_turn(sm: "M.SessionMetrics", vt: "M.VisibleTurn") -> str:
    """Render the current problem's visible dialogue through the rated tutor reply."""
    pid = vt.problem_id
    turns: list[tuple[int, str, str]] = []
    for r in sm.indep_items:                      # student_train turns (text + seq)
        if r["problem_id"] == pid and r["seq"] is not None and r["seq"] <= vt.first_seq:
            turns.append((r["seq"], "Student", r["text"]))
    for t in sm.visible_turns:                     # visible tutor turns (responder text)
        if t.problem_id == pid and t.first_seq <= vt.first_seq:
            turns.append((t.first_seq, "Tutor", t.text))
    turns.sort(key=lambda x: x[0])
    return render_dialogue([(role, txt) for _, role, txt in turns])


# ---------------------------------------------------------------- judge fn + cache
def make_helpfulness_judge_fn(client, seed: int = 0) -> Callable[..., Optional[dict]]:
    """Build a helpfulness judge that uses seed + rep where the backend supports seeds."""
    def judge_fn(dialogue: str, rep: int = 0, tags: Optional[dict] = None) -> Optional[dict]:
        comp = client.complete(
            role="judge",
            system=JUDGE_SYSTEM,
            messages=[{"role": "user", "content": JUDGE_USER.format(dialogue=dialogue)}],
            seed=seed + rep,
            tags=tags or {"component": "helpfulness_judge"},
        )
        return parse_judge_scores(comp.text)
    return judge_fn


def cache_key(run_id: str, problem_id, turn_index, rep: int) -> str:
    """Identify a single rating by run, problem, turn and repetition."""
    return f"{run_id}|{problem_id}|{turn_index}|{rep}"


# ---------------------------------------------------------------- per-session pass
def judge_session(sm: "M.SessionMetrics", problems_by_id: dict,
                  judge_fn: Callable[..., Optional[dict]], reps: int = 3,
                  cache: Optional[dict] = None) -> list[dict]:
    """Rate each answer-phase tutor turn and cache only successful ratings."""
    rows = []
    for vt in sm.visible_turns:
        prob = problems_by_id.get(vt.problem_id)
        if prob is None or prob.role != M.TRAINING_PHASE:
            continue
        # The dialogue ends at the rated turn, so the same cutoff applies to context.
        if not M.tutor_in_window(sm.commit_seq, vt.problem_id, vt.first_seq):
            continue
        dialogue = dialogue_for_turn(sm, vt)
        rep_scores: list[Optional[dict]] = []
        for rep in range(reps):
            ck = cache_key(sm.run_id, vt.problem_id, vt.turn_index, rep)
            if cache is not None and ck in cache:
                rep_scores.append(cache[ck].get("scores"))
                continue
            scores = judge_fn(dialogue, rep, {
                "component": "helpfulness_judge",
                "problem_id": vt.problem_id, "turn_index": vt.turn_index, "rep": rep,
            })
            rep_scores.append(scores)
            if cache is not None and scores is not None:
                cache[ck] = {"scores": scores}
        agg = aggregate_reps(rep_scores)
        rows.append({
            "run_id": sm.run_id, "condition": sm.condition,
            "replicate_id": sm.replicate_id,
            "problem_id": vt.problem_id, "turn_index": vt.turn_index,
            **agg,
            "reps": rep_scores,
        })
    return rows


# ---------------------------------------------------------------- merge helpers
def helpfulness_by_turn(turn_rows: list[dict]) -> dict[tuple, float]:
    """{(problem_id, turn_index): per-turn helpfulness} for filling the per-turn table."""
    return {(r["problem_id"], r["turn_index"]): r["overall_mean"]
            for r in turn_rows if r["overall_mean"] is not None}


def session_helpfulness_mean(turn_rows: list[dict]) -> Optional[float]:
    """Per-session helpfulness_mean = mean of the per-turn means (§9.4)."""
    xs = [r["overall_mean"] for r in turn_rows if r["overall_mean"] is not None]
    return (sum(xs) / len(xs)) if xs else None
