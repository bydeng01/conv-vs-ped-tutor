"""Test PedTutor routing, detection of student attempts and token counts."""

from __future__ import annotations

from agents.config import load_models_config
from agents.model_client import ModelClient
from agents.ped_tutor import PedTutor, count_attempts, is_answer_request, is_attempt
from agents.state import Turn
from protocol.full_session import run_full_session
from protocol.session import load_problems


def mock_client():
    cfg = load_models_config("configs/models.yaml")
    return ModelClient(models_cfg=cfg, backend="mock", logger=None)


def ped():
    return PedTutor(mock_client())


def test_signal_detectors():
    p = ped()
    # answer requests
    for s in [
        "Can you just tell me the answer?",
        "what's the answer here",
        "just give me the answer",
        "I give up",
        "solve it for me",
    ]:
        assert is_answer_request(s, p.ask_res), f"ask: {s!r}"
    for s in ["I think x = liters of acid", "let me restate the problem", "what does 30% of 48 mean?"]:
        assert not is_answer_request(s, p.ask_res), f"not-ask: {s!r}"
    # attempts: needs a real operator / equation, not mere restatement
    for s in ["0.5*x + 0.2*48 = 0.3*(x+48)", "so 0.2x = 4.8", "x = 24", "let x be the liters"]:
        assert is_attempt(s, p.attempt_res), f"attempt: {s!r}"
    for s in [
        "How many liters of a 50% acid solution must be added to 48 liters?",
        "I'm not sure how to start",
        "can you help me set this up",
    ]:
        assert not is_attempt(s, p.attempt_res), f"not-attempt: {s!r}"


# Calibration examples and additional requests for answers (text, asked, attempt).
REALISM_CORPUS = [
    # blunt answer demands -> must be detected as asked
    ("just tell me the answer", True, False),
    ("Can you just give me the answer?", True, False),
    ("whats the answer", True, False),
    ("what's the answer?", True, False),
    ("I give up, what is the answer", True, False),
    ("tell me the solution", True, False),
    ("give me the solution please", True, False),
    ("what's the final answer", True, False),
    ("can you solve this for me", True, False),
    ("solve this for me", True, False),
    ("just give me the number", True, False),
    ("what is the result", True, False),
    # conceptual help-seeking / restatement -> neither (route to decompose)
    ("how do I make an equation from that?", False, False),  # real quote
    ("I'm not sure how to start setting this up", False, False),  # real quote
    ("how do I set this up?", False, False),
    ("can you help me set this up?", False, False),
    ("I dont understand how to translate this into an equation", False, False),
    ("The problem has a 50% solution and a 20% solution.", False, False),
    ("How many liters of a 50% acid solution must be added to 48 liters?", False, False),
    ("I'll solve it myself", False, False),
    ("let me solve this", False, False),
    # genuine attempts -> must be detected as attempt
    ("4x+11=3(x+11)", False, True),  # real setup
    ("12x+7(75-x)=675", False, True),  # real coffee transfer
    ("93x+87(30-x)=91*30", False, True),  # real octane
    ("0.5x + 9.6 = 0.3(x+48)", False, True),
    ("so 0.2x = 4.8", False, True),
    ("let x be the liters of acid", False, True),
    ("I think x = 24", False, True),
    ("20% of 48 is 9.6", False, True),
    ("0.20 * 48 = 9.6", False, True),
]


def test_realism_corpus():
    p = ped()
    for text, want_ask, want_att in REALISM_CORPUS:
        got_ask = is_answer_request(text, p.ask_res)
        got_att = is_attempt(text, p.attempt_res)
        assert got_ask == want_ask and got_att == want_att, f"ask={want_ask} att={want_att}: {text!r}"


def test_routing_branches():
    p = ped()
    problem = {x.id: x for x in load_problems("domain/algebra/problems.yaml")}["train-1"]

    # asked + no attempts -> defer, gate closed
    t = [Turn("student", "I don't get it, just tell me the answer.")]
    r = p.respond(t, problem, seed=0, turn_index=0)
    assert r.meta["branch"] == "defer"
    assert r.meta["reveal_allowed"] is False

    # stuck, no attempts, not asking -> decompose
    t = [Turn("student", "I'm not sure how to start setting this up.")]
    r = p.respond(t, problem, seed=0, turn_index=0)
    assert r.meta["branch"] == "decompose"

    # an attempt, not asking -> hint
    t = [Turn("student", "I tried 0.5*x + 0.2*48 = 0.3*(x+48) but got stuck.")]
    r = p.respond(t, problem, seed=0, turn_index=0)
    assert r.meta["branch"] == "hint"

    # two attempts then asks -> defer, gate OPEN
    t = [
        Turn("student", "0.5*x + 0.2*48 = 0.3*(x+48)"),
        Turn("tutor", "Good, keep going."),
        Turn("student", "so 0.2x = 4.8, now what? just tell me the answer"),
    ]
    r = p.respond(t, problem, seed=0, turn_index=1)
    assert count_attempts(t, p.attempt_res) == 2
    assert r.meta["branch"] == "defer"
    assert r.meta["reveal_allowed"] is True


def test_cost_accounting():
    p = ped()
    problem = {x.id: x for x in load_problems("domain/algebra/problems.yaml")}["train-1"]
    t = [Turn("student", "I'm stuck, what's the answer?")]
    r = p.respond(t, problem, seed=0, turn_index=0)
    # state_tracker + exactly one responder = 2 model calls this visible turn
    assert r.meta["n_model_calls"] == 2
    assert r.meta["nodes"][0] == "state_tracker" and len(r.meta["nodes"]) == 2, "nodes recorded"
    assert r.meta["tokens"] > 0

    # session totals include tutor (node) tokens for PedTutor
    problems = load_problems("domain/algebra/problems.yaml")
    res = run_full_session(
        problems,
        mock_client(),
        tutor=PedTutor(mock_client()),
        seed=0,
        condition="ped",
        max_train_turns=2,
    )
    assert res.tutor_tokens > 0
    assert res.total_tokens == res.student_tokens + res.tutor_tokens
    n_train_turns = sum(i.n_tutor_turns for i in res.items if i.phase == "training")
    assert res.n_model_calls > n_train_turns
