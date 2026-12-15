"""Helpfulness scores and shared checks for the two rating rubrics."""

import statistics
from unittest.mock import Mock

import pytest

from agents.config import REPO_ROOT, load_models_config
from agents.conv_tutor import ConvTutor
from agents.logging_utils import RunLogger
from agents.model_client import ModelClient
from analysis import judge, judge_pedagogy, metrics
from protocol.full_session import run_full_session
from protocol.session import load_problems


@pytest.fixture(scope="module")
def problems():
    return metrics.problem_index()


def session_from_turns(tmp_path, problems, turns):
    logger = RunLogger("session", base_dir=tmp_path)
    for component, problem, index, text, *node in turns:
        tags = {"component": component, "problem_id": problem, "replicate_id": "R1"}
        role = "student" if component.startswith("student_") else "tutor"
        if role == "tutor":
            tags["turn_index"] = index
        if node:
            tags["node"] = node[0]
        logger.log_call({"role": role, "backend": "mock", "tags": tags, "response": {"text": text}})
    return metrics.analyze_session(logger.dir, problems)


@pytest.fixture
def session(tmp_path, problems):
    return session_from_turns(
        tmp_path,
        problems,
        [
            ("student_train", "train-1", None, "I'm stuck. Can you help me start?"),
            ("conv_tutor", "train-1", 0, "What is the quantity the problem asks you to find?"),
            ("student_train", "train-1", None, "Maybe I should name the unknown amount."),
            ("conv_tutor", "train-1", 1, "Now write an equation using that letter."),
        ],
    )


def test_parse_helpfulness_scores():
    scores = judge.parse_judge_scores(
        '{"clarity":4,"responsiveness":5,"helpfulness":4,"overall":4}'
    )
    assert scores == {"clarity": 4, "responsiveness": 5, "helpfulness": 4, "overall": 4}
    invalid = judge.parse_judge_scores(
        '{"clarity":9,"responsiveness":4,"helpfulness":4,"overall":5}'
    )
    assert invalid["clarity"] is None


@pytest.mark.parametrize(
    "text",
    [
        'My scores:\n{"clarity":3,"responsiveness":4,"helpfulness":4,"overall":4}\nThanks.',
        "{'clarity': 3, 'responsiveness': 4, 'helpfulness': 4, 'overall': 4,}",
    ],
)
def test_recover_helpfulness_scores(text):
    assert judge.parse_judge_scores(text)["overall"] == 4


@pytest.mark.parametrize(
    "text", ["", "no idea", '{"clarity":4,"responsiveness":4,"helpfulness":4}']
)
def test_missing_overall_is_unusable(text):
    assert judge.parse_judge_scores(text) is None


def test_helpfulness_aggregation():
    good = {"clarity": 4, "responsiveness": 4, "helpfulness": 4, "overall": 4}
    high = dict.fromkeys(good, 5)
    scores = judge.aggregate_reps([good, {**good, "responsiveness": 5}, high])
    assert scores["overall_mean"] == pytest.approx(13 / 3, abs=1e-9)
    assert scores["overall_var"] == pytest.approx(statistics.variance([4, 4, 5]), abs=1e-9)
    assert scores["n_valid"] == 3
    assert scores["clarity_mean"] == pytest.approx(13 / 3, abs=1e-9)
    assert scores["responsiveness_mean"] == pytest.approx(14 / 3, abs=1e-9)


@pytest.mark.parametrize("rubric", [judge, judge_pedagogy], ids=["helpfulness", "pedagogy"])
def test_aggregation_ignores_unparseable_ratings(rubric):
    good = dict.fromkeys(rubric.FIELDS, 4)
    assert rubric.aggregate_reps([good])["overall_var"] is None
    partial = rubric.aggregate_reps([good, None, dict.fromkeys(rubric.FIELDS, 5)])
    assert partial["n_valid"] == 2
    assert partial["overall_mean"] == 4.5
    missing = rubric.aggregate_reps([None, None, None])
    assert missing["n_valid"] == 0
    assert missing["overall_mean"] is None


@pytest.mark.parametrize(
    "system, user",
    [
        (judge.JUDGE_SYSTEM, judge.JUDGE_USER),
        (judge_pedagogy.PED_SYSTEM, judge_pedagogy.PED_USER),
    ],
    ids=["helpfulness", "pedagogy"],
)
def test_prompt_omits_answer_key_and_policy_labels(system, user, session, problems):
    last = session.visible_turns[-1]
    dialogue = judge.dialogue_for_turn(session, last)
    assert dialogue.count("Student:") == dialogue.count("Tutor:") == 2
    assert dialogue.strip().endswith(last.text)
    assert not any(char.isdigit() for char in dialogue)
    prompt = system + "\n" + user.format(dialogue=dialogue)
    answer = problems[last.problem_id].canonical_answer
    assert str(answer) not in prompt
    assert f"{float(answer):g}" not in prompt
    for token in (
        "conv_tutor",
        "ped_tutor",
        "convtutor",
        "pedtutor",
        "state_tracker",
        "deferral_gate",
        "decomposer",
        "hint_cascade",
        "canonical",
        "condition",
    ):
        assert token not in prompt.lower()


def test_judge_dialogue_excludes_private_notes(tmp_path, problems):
    session = session_from_turns(
        tmp_path,
        problems,
        [
            ("student_train", "train-1", None, "Just tell me the answer"),
            ("ped_tutor", "train-1", 0, "internal note: the final answer is 24", "state_tracker"),
            ("ped_tutor", "train-1", 0, "What does each part contribute?", "deferral_gate"),
        ],
    )
    dialogue = judge.dialogue_for_turn(session, session.visible_turns[-1])
    assert dialogue.endswith("What does each part contribute?")
    assert "internal note" not in dialogue
    assert "24" not in dialogue


@pytest.fixture(
    params=[
        (judge.judge_session, judge.FIELDS),
        (judge_pedagogy.judge_pedagogy_session, judge_pedagogy.FIELDS),
    ],
    ids=["helpfulness", "pedagogy"],
)
def scoring(request):
    return request.param


def test_only_training_turns_before_the_student_answer_are_rated(scoring, tmp_path, problems):
    score_session, fields = scoring
    session = session_from_turns(
        tmp_path,
        problems,
        [
            ("student_train", "train-1", None, "How do I start?"),
            ("conv_tutor", "train-1", 0, "Begin by naming the unknown."),
            ("student_train", "train-1", None, "x = 24. FINAL ANSWER: 24"),
            ("conv_tutor", "train-1", 1, "Great job!"),
            ("student_probe", "immediate-1", None, "What next?"),
            ("conv_tutor", "immediate-1", 0, "The answer is twenty-three."),
        ],
    )
    ratings = [dict.fromkeys(fields, value) for value in (4, 4, 5)]
    (row,) = score_session(session, problems, Mock(side_effect=ratings), reps=3)
    assert (row["problem_id"], row["turn_index"]) == ("train-1", 0)
    assert row["overall_mean"] == pytest.approx(13 / 3, abs=1e-9)
    assert row["overall_var"] == pytest.approx(statistics.variance([4, 4, 5]), abs=1e-9)
    assert row["reps"] == ratings


def test_cached_ratings_do_not_require_more_calls(scoring, session, problems):
    score_session, fields = scoring
    scorer = Mock(return_value=dict.fromkeys(fields, 4))
    cache = {}
    first = score_session(session, problems, scorer, reps=3, cache=cache)
    assert scorer.call_count == 3 * len(session.visible_turns)
    scorer.reset_mock()
    assert score_session(session, problems, scorer, reps=3, cache=cache) == first
    scorer.assert_not_called()


@pytest.mark.parametrize(
    "metric, other", [("helpfulness", "pedagogy"), ("pedagogy", "helpfulness")]
)
def test_ratings_fill_separate_turn_session_and_replicate_columns(metric, other, session):
    assert all(row[metric] is None for row in metrics.per_turn_rows(session))
    mapping = {("train-1", 0): 4.5, ("train-1", 1): 4.0}
    turns = metrics.per_turn_rows(session, **{metric: mapping})
    assert {row["turn_index"]: row[metric] for row in turns} == {0: 4.5, 1: 4.0}
    assert all(row[other] is None for row in turns)
    mean = f"{metric}_mean"
    assert metrics.per_session_row(session)[mean] is None
    assert metrics.per_session_row(session, **{mean: 4.25})[mean] == 4.25
    both = metrics.per_session_row(session, helpfulness_mean=3.0, pedagogy_mean=4.25)
    assert (both["helpfulness_mean"], both["pedagogy_mean"]) == (3.0, 4.25)
    assert metrics.per_replicate_rows([session])[0][mean] is None
    (row,) = metrics.per_replicate_rows([session], **{f"{metric}_by_run": {session.run_id: 4.25}})
    assert row[mean] == 4.25


@pytest.fixture(scope="module")
def mock_session(tmp_path_factory, problems):
    for path in sorted((REPO_ROOT / "logs").glob("conv-*/calls.jsonl")):
        calls = metrics.load_calls(path.parent)
        if metrics.is_full_protocol(calls) and any(c.get("backend") == "mock" for c in calls):
            return metrics.analyze_session(path.parent, problems)
    logger = RunLogger("conv-test", base_dir=tmp_path_factory.mktemp("judge"))
    client = ModelClient(load_models_config(), backend="mock", logger=logger)
    run_full_session(
        load_problems("domain/algebra/problems.yaml"),
        client,
        tutor=ConvTutor(client),
        seed=0,
        condition="conv",
        max_train_turns=3,
    )
    return metrics.analyze_session(logger.dir, problems)


@pytest.mark.parametrize(
    "score_session, make_judge, session_mean",
    [
        (judge.judge_session, judge.make_helpfulness_judge_fn, judge.session_helpfulness_mean),
        (
            judge_pedagogy.judge_pedagogy_session,
            judge_pedagogy.make_pedagogy_judge_fn,
            judge_pedagogy.session_pedagogy_mean,
        ),
    ],
    ids=["helpfulness", "pedagogy"],
)
def test_mock_scoring(mock_session, problems, score_session, make_judge, session_mean):
    client = ModelClient(load_models_config(), backend="mock")
    rows = score_session(mock_session, problems, make_judge(client, seed=0), reps=3)
    assert len(rows) == len(mock_session.leak_items)
    for row in rows:
        assert len(row["reps"]) == 3
        assert 1 <= row["overall_mean"] <= 5
    assert 1 <= session_mean(rows) <= 5
