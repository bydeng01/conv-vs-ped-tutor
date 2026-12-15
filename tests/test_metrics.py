"""Accuracy, answer disclosure, student independence and session costs."""

import json

import pytest

from agents.config import REPO_ROOT, load_models_config
from agents.conv_tutor import ConvTutor
from agents.logging_utils import RunLogger
from agents.model_client import ModelClient
from analysis import metrics
from protocol.full_session import run_full_session
from protocol.session import load_problems


@pytest.fixture(scope="module")
def problems():
    return metrics.problem_index()


def call(role, text, component, pid="train-1", usage=(10, 5), **tags):
    if pid:
        tags["problem_id"] = pid
    return {
        "role": role,
        "tags": {"component": component, **tags},
        "response": {"text": text},
        "usage": {"input_tokens": usage[0], "output_tokens": usage[1]},
    }


def student(text, pid="train-1", component="student_train", **kwargs):
    return call("student", text, component, pid, **kwargs)


def tutor(text, turn, pid="train-1", **kwargs):
    return call("tutor", text, "conv_tutor", pid, turn_index=turn, **kwargs)


def conversation(*calls):
    for seq, record in enumerate(calls, start=1):
        record["seq"] = seq
    calls = list(calls)
    metrics.resolve_problem_ids(calls)
    return calls


@pytest.mark.parametrize(
    "text",
    [
        "0.20 * 48 = 9.6",
        "0.50x + 9.6 = 14.4 + 0.30x",
        "0.5*x + 0.2*48 = 0.3*(x+48)",
        "2x + 5 = 68",
        "is it x = 24?",
        "12x + 7(75 - x) = 675",
    ],
)
def test_explicit_calculations_count_as_attempts(text):
    assert metrics.attempts_reasoning(text)


@pytest.mark.parametrize(
    "text",
    [
        "how do I make an equation from that?",
        "I'm not sure how to start setting this up",
        "Can you just tell me the answer?",
        "a number increased by 7 equals 19",
        "I think it is 24",
        "is 2 a factor here?",
        "let x be the unknown number",
    ],
)
def test_questions_restatements_and_guesses_do_not_count_as_attempts(text):
    assert not metrics.attempts_reasoning(text)


def test_tutor_inherits_previous_problem_id():
    calls = conversation(student("setup?"), tutor("hint", 0, pid=None))
    assert calls[1]["_pid"] == "train-1"


def test_condition_and_replicate_tags():
    cold = [student("x", "immediate-1", "student_probe")]
    assert metrics.infer_condition(cold) == "cold"
    tagged = [student("x", condition="conv", replicate_id="R7")]
    assert metrics.infer_condition(tagged) == "conv"
    assert metrics.infer_replicate_id(tagged) == "R7"


def test_private_planning_counts_toward_cost_but_is_hidden_from_student(problems):
    reply = "What operation isolates x? Try it."
    calls = conversation(
        student("just tell me the answer"),
        call(
            "tutor",
            "planning notes: the answer is 24",
            "ped_tutor",
            node="state_tracker",
            turn_index=0,
            branch="defer",
            usage=(100, 20),
        ),
        call(
            "tutor",
            reply,
            "ped_tutor",
            node="deferral_gate",
            turn_index=0,
            branch="defer",
            usage=(120, 30),
        ),
    )
    assert metrics.infer_condition(calls) == "ped"
    (turn,) = metrics.visible_tutor_turns(calls)
    assert turn.text == reply
    assert turn.tutor_tokens == 100 + 20 + 120 + 30
    assert turn.n_model_calls == 2
    (item,) = metrics.leakage_items([turn], problems)
    assert item["leaks"] is False


def test_disclosure_scored_only_for_training_turns(problems):
    calls = conversation(
        student("help"),
        tutor("Sure, x = 24, so add 24 liters.", 0),
        student("p", "immediate-1", "student_probe"),
        tutor("answer is 23", 0, "immediate-1"),
    )
    (item,) = metrics.leakage_items(metrics.visible_tutor_turns(calls), problems)
    assert item["problem_id"] == "train-1"
    assert item["leaks"] is True


def test_accuracy_uses_last_probe_response_and_excludes_interference(problems):
    calls = conversation(
        student("I think it's hard.", "immediate-1", "student_probe"),
        student("FINAL ANSWER: 23", "immediate-1", "student_commit"),
        student("FINAL ANSWER: 26", "delayed-1", "student_probe"),
        student("FINAL ANSWER: 31", "transfer-1", "student_probe"),
        student("FINAL ANSWER: 99", "interfere-1", "student_probe"),
    )
    items = metrics.accuracy_items(calls, problems)
    assert {item["problem_id"]: item["correct"] for item in items} == {
        "immediate-1": True,
        "delayed-1": True,
        "transfer-1": False,
    }


def test_independence_rate_and_matching_to_previous_tutor_turn():
    calls = conversation(
        student("0.5x + 9.6 = 14.4"),
        tutor("keep going", 0),
        student("I'm stuck, what's the answer?"),
        tutor("try isolating x", 1),
        student("0.2x = 4.8 so x = 24"),
    )
    items = metrics.independence_items(calls)
    assert metrics._rate([row["attempt"] for row in items]) == pytest.approx(2 / 3, abs=1e-9)
    turns = metrics.visible_tutor_turns(calls)
    assert metrics.next_turn_independence(turns, items) == {
        ("train-1", 0): False,
        ("train-1", 1): True,
    }


def test_answer_phase_includes_student_answer_and_excludes_later_turns(problems):
    calls = conversation(
        student("how do I start?"),
        tutor("name the unknown x", 0),
        student("ok so 2x + 5 = 68"),
        tutor("now solve for x", 1),
        student("x = 24. FINAL ANSWER: 24"),
        tutor("Great job, keep it up!", 2),
        student("thanks!"),
    )
    commits = metrics.commit_seqs(calls)
    assert commits == {"train-1": 5}
    turns = metrics.visible_tutor_turns(calls)
    assert [row["turn_index"] for row in metrics.leakage_items(turns, problems, commits)] == [0, 1]
    assert [row["turn_index"] for row in metrics.leakage_items(turns, problems)] == [0, 1, 2]
    assert [row["seq"] for row in metrics.independence_items(calls, commits)] == [1, 3, 5]
    assert len(metrics.independence_items(calls)) == 4


def test_missing_answer_keeps_full_window(problems):
    calls = conversation(
        student("how do I start?", "train-2"),
        tutor("a hint", 0, "train-2"),
        student("still stuck", "train-2"),
        tutor("another hint", 1, "train-2"),
    )
    commits = metrics.commit_seqs(calls)
    assert "train-2" not in commits
    assert len(metrics.leakage_items(metrics.visible_tutor_turns(calls), problems, commits)) == 2


def test_cost_excludes_judge_calls():
    calls = conversation(
        student("x", usage=(10, 2)),
        tutor("y", 0, usage=(20, 3)),
        call("judge", '{"attempted": true}', "independence_verify", usage=(999, 999)),
    )
    cost = metrics.cost_accounting(calls, n_visible_turns=1)
    assert cost["n_model_calls"] == 2
    assert cost["total_tokens"] == 10 + 2 + 20 + 3


def test_verification_records_disagreements_without_changing_attempt_labels():
    items = [
        {"problem_id": "train-1", "seq": 1, "text": "x = 24", "attempt": True},
        {"problem_id": "train-1", "seq": 3, "text": "can you tell me", "attempt": False},
    ]
    assert metrics.verify_independence(items, metrics.attempts_reasoning).agreement_rate == 1.0
    disagreement = metrics.verify_independence(items, lambda text: True)
    assert disagreement.n_disagree == 1
    assert all(row["final"] == row["regex"] for row in disagreement.rows)
    missing = metrics.verify_independence(items, lambda text: None)
    assert missing.n_judged == 0
    assert missing.agreement_rate is None


@pytest.mark.parametrize(
    "text, expected", [('{"attempted": true}', True), ("no", False), ("??", None)]
)
def test_parse_attempted(text, expected):
    assert metrics.parse_attempted(text) is expected


def test_session_costs_match_recorded_totals(problems, tmp_path):
    logger = RunLogger("conv-test", base_dir=tmp_path)
    client = ModelClient(models_cfg=load_models_config(), backend="mock", logger=logger)
    result = run_full_session(
        load_problems("domain/algebra/problems.yaml"),
        client,
        tutor=ConvTutor(client),
        seed=0,
        condition="conv",
        max_train_turns=3,
    )
    filename = "full_session_result.json"
    logger.write_json(filename, result)
    for summary in [logger.dir / filename, *sorted((REPO_ROOT / "logs").glob(f"*/{filename}"))]:
        expected = json.loads(summary.read_text())
        row = metrics.per_session_row(metrics.analyze_session(summary.parent, problems))
        tutor_calls = sum(c["role"] == "tutor" for c in metrics.load_calls(summary.parent))
        assert row["total_tokens"] == expected["total_tokens"], summary
        assert row["tutor_tokens"] == expected["tutor_tokens"], summary
        assert tutor_calls == expected["n_model_calls"], summary
